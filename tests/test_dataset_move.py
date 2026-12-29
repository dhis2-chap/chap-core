"""The migration that moves datasets stored as observation rows over to files (CLIM-2155)."""

import pytest
from sqlmodel import Session, select

from chap_core.database import dataset_store
from chap_core.database.dataset_manager import DataSetManager
from chap_core.database.dataset_tables import DataSet, DataSetCreateInfo, DataSource, Observation
from chap_core.database.model_templates_and_config_tables import ConfiguredModelDB, ModelTemplateDB
from chap_core.database.tables import Backtest, BacktestSpecification
from tests.dataset_rows import move_all, move_revision


def _rows_dataset(session, rows, covariates, name="old"):
    """A dataset as an older Chap stored it: a row without files, and one observation row per value."""
    dataset = DataSet(
        name=name,
        covariates=covariates,
        observations=[
            Observation(org_unit=org_unit, period=period, feature_name=feature, value=value)
            for org_unit, period, feature, value in rows
        ],
    )
    session.add(dataset)
    session.commit()
    return dataset.id


def _dataset(session, dataset_id) -> DataSet:
    dataset = session.get(DataSet, dataset_id)
    assert dataset is not None
    return dataset


def _backtest_dataset_id(session, backtest_id) -> int:
    backtest = session.get(Backtest, backtest_id)
    assert backtest is not None
    return backtest.dataset_id


def _observations(session, dataset_id):
    return {(o.org_unit, o.period, o.feature_name): o.value for o in DataSetManager(session).observations(dataset_id)}


def test_a_moved_dataset_has_its_data_sources_in_the_file(engine, health_population_data, move_to_rows):
    info = DataSetCreateInfo(
        name="old", data_sources=[DataSource(covariate="disease_cases", data_element_id="DeCases0001")]
    )
    with Session(engine) as session:
        manager = DataSetManager(session)
        dataset_id = manager.save_dataset(info, health_population_data, None)
        before = manager.file_metadata(dataset_id)
        move_to_rows(session, dataset_id)

        assert move_all(session) == 1

        assert before.columns["disease_cases"].dhis2_data_element == "DeCases0001"
        assert manager.file_metadata(dataset_id) == before


def test_a_moved_dataset_keeps_its_id_and_the_backtests_that_point_at_it(engine, health_population_data, move_to_rows):
    with Session(engine) as session:
        manager = DataSetManager(session)
        dataset_id = manager.save_dataset(DataSetCreateInfo(name="old"), health_population_data, None)
        before = _observations(session, dataset_id)
        move_to_rows(session, dataset_id)
        template = ModelTemplateDB(name="tpl", version="1")
        session.add(template)
        session.commit()
        model = ConfiguredModelDB(name="cfg", model_template_id=template.id)
        session.add(model)
        session.commit()
        backtest = Backtest(
            dataset_id=dataset_id,
            model_id="cfg",
            model_db_id=model.id,
            specification=BacktestSpecification(dataset_id=dataset_id),
        )
        session.add(backtest)
        session.commit()
        backtest_id = backtest.id

        assert move_all(session) == 1

        dataset = _dataset(session, dataset_id)
        assert dataset is not None and dataset.storage_path is not None
        assert dataset_store.folder_of(dataset.storage_path).is_dir()
        assert _backtest_dataset_id(session, backtest_id) == dataset_id
        assert session.exec(select(Observation).where(Observation.dataset_id == dataset_id)).first() is None
        assert _observations(session, dataset_id) == before


def test_a_value_stored_twice_keeps_the_one_stored_last(engine, caplog):
    with Session(engine) as session:
        dataset_id = _rows_dataset(
            session,
            [
                ("A", "202401", "disease_cases", 1.0),
                ("A", "202401", "disease_cases", 2.0),
                ("A", "202402", "disease_cases", 3.0),
            ],
            ["disease_cases"],
        )
        with caplog.at_level("WARNING"):
            move_all(session)
        assert _observations(session, dataset_id) == {
            ("A", "202401", "disease_cases"): 2.0,
            ("A", "202402", "disease_cases"): 3.0,
        }
    assert f"Dataset {dataset_id} stores 1 value(s) more than once" in caplog.text


def test_rows_move_as_they_are_without_the_checks_an_import_runs(engine):
    """A gap in the periods, a missing value and a feature that is not a covariate all move unchanged."""
    rows = [
        ("A", "202401", "disease_cases", 1.0),
        ("A", "202403", "disease_cases", None),
        ("B", "202401", "disease_cases", 4.0),
        ("B", "202401", "rainfall", 9.0),
    ]
    with Session(engine) as session:
        dataset_id = _rows_dataset(session, rows, ["disease_cases"])
        move_all(session)
        assert _observations(session, dataset_id) == {
            ("A", "202401", "disease_cases"): 1.0,
            ("A", "202401", "rainfall"): None,
            ("A", "202403", "disease_cases"): None,
            ("A", "202403", "rainfall"): None,
            ("B", "202401", "disease_cases"): 4.0,
            ("B", "202401", "rainfall"): 9.0,
        }


def test_a_row_without_a_feature_is_dropped_and_logged(engine, caplog):
    with Session(engine) as session:
        dataset_id = _rows_dataset(
            session, [("A", "202401", "disease_cases", 1.0), ("A", "202401", None, 5.0)], ["disease_cases"]
        )
        with caplog.at_level("WARNING"):
            move_all(session)
        assert _observations(session, dataset_id) == {("A", "202401", "disease_cases"): 1.0}
    assert f"Dataset {dataset_id} has 1 observation row(s) without a location, period or feature" in caplog.text


def test_a_dataset_without_observations_moves_to_an_empty_file(engine):
    with Session(engine) as session:
        dataset_id = _rows_dataset(session, [], ["disease_cases"])
        move_all(session)
        assert _dataset(session, dataset_id).storage_path is not None
        assert DataSetManager(session).observations(dataset_id) == []
        # The key columns are text even with no rows, so a read filtered on them answers nothing.
        assert DataSetManager(session).feature_values(dataset_id, "disease_cases", org_units=["A"]) == []


def test_a_dataset_that_fails_leaves_every_dataset_as_rows_and_no_folder(engine):
    with Session(engine) as session:
        good_id = _rows_dataset(session, [("A", "202401", "disease_cases", 2.0)], ["disease_cases"], "good")
        broken_id = _rows_dataset(session, [("A", "202401", "disease_cases", 1.0)], ["disease_cases"], "broken")
        _dataset(session, broken_id).geojson = "not geojson"
        session.commit()

        with pytest.raises(move_revision().DatasetMoveError, match=f"dataset {broken_id}"):
            move_all(session)
        session.rollback()

        for dataset_id in (good_id, broken_id):
            assert _dataset(session, dataset_id).storage_path is None
            assert session.exec(select(Observation).where(Observation.dataset_id == dataset_id)).first() is not None
    assert not list(dataset_store.datasets_dir().glob("*"))


def test_running_the_move_again_moves_nothing(engine):
    with Session(engine) as session:
        dataset_id = _rows_dataset(session, [("A", "202401", "disease_cases", 1.0)], ["disease_cases"])
        assert move_all(session) == 1
        storage_path = _dataset(session, dataset_id).storage_path

        assert move_all(session) == 0
        assert _dataset(session, dataset_id).storage_path == storage_path


@pytest.mark.slow
def test_a_dataset_moves_on_postgres(postgres_engine, health_population_data, move_to_rows):
    with Session(postgres_engine) as session:
        dataset_id = DataSetManager(session).save_dataset(DataSetCreateInfo(name="pg"), health_population_data, None)
        before = _observations(session, dataset_id)
        move_to_rows(session, dataset_id)
        assert move_all(session) >= 1
        assert _observations(session, dataset_id) == before
        assert session.exec(select(Observation).where(Observation.dataset_id == dataset_id)).first() is None

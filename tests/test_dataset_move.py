"""Moving datasets stored as observation rows over to files at startup (CLIM-2155)."""

import pytest
from sqlmodel import Session, select

from chap_core.database import dataset_move, dataset_store
from chap_core.database.dataset_manager import DataSetManager
from chap_core.database.dataset_tables import DataSet, DataSetCreateInfo, Observation
from chap_core.database.model_templates_and_config_tables import ConfiguredModelDB, ModelTemplateDB
from chap_core.database.tables import Backtest, BacktestSpecification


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

        assert dataset_move.move_all(session) == 1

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
            dataset_move.move_all(session)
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
        dataset_move.move_all(session)
        assert _observations(session, dataset_id) == {
            ("A", "202401", "disease_cases"): 1.0,
            ("A", "202401", "rainfall"): None,
            ("A", "202403", "disease_cases"): None,
            ("A", "202403", "rainfall"): None,
            ("B", "202401", "disease_cases"): 4.0,
            ("B", "202401", "rainfall"): 9.0,
        }


def test_a_dataset_without_observations_moves_to_an_empty_file(engine):
    with Session(engine) as session:
        dataset_id = _rows_dataset(session, [], ["disease_cases"])
        dataset_move.move_all(session)
        assert _dataset(session, dataset_id).storage_path is not None
        assert DataSetManager(session).observations(dataset_id) == []


def test_a_dataset_that_fails_stops_startup_but_not_the_others(engine, monkeypatch):
    with Session(engine) as session:
        broken_id = _rows_dataset(session, [("A", "202401", "disease_cases", 1.0)], ["disease_cases"], "broken")
        good_id = _rows_dataset(session, [("A", "202401", "disease_cases", 2.0)], ["disease_cases"], "good")
        _dataset(session, broken_id).geojson = "not geojson"
        session.commit()

        with pytest.raises(dataset_move.DatasetMoveError, match=f"dataset {broken_id}"):
            dataset_move.move_all(session)

        assert _dataset(session, broken_id).storage_path is None
        assert session.exec(select(Observation).where(Observation.dataset_id == broken_id)).first() is not None
        assert _dataset(session, good_id).storage_path is not None
        assert dataset_move.datasets_to_move(session) == [broken_id]


def test_a_move_stopped_halfway_finishes_on_the_next_start(engine, monkeypatch):
    with Session(engine) as session:
        first = _rows_dataset(session, [("A", "202401", "disease_cases", 1.0)], ["disease_cases"], "first")
        second = _rows_dataset(session, [("A", "202401", "disease_cases", 2.0)], ["disease_cases"], "second")
        dataset_move.move_dataset(session, first)
        first_path = _dataset(session, first).storage_path

        assert dataset_move.move_all(session) == 1
        assert _dataset(session, first).storage_path == first_path
        assert _observations(session, second) == {("A", "202401", "disease_cases"): 2.0}
        assert dataset_move.move_all(session) == 0


@pytest.mark.slow
def test_a_dataset_moves_on_postgres(postgres_engine, health_population_data, move_to_rows):
    with Session(postgres_engine) as session:
        dataset_id = DataSetManager(session).save_dataset(DataSetCreateInfo(name="pg"), health_population_data, None)
        before = _observations(session, dataset_id)
        move_to_rows(session, dataset_id)
        assert dataset_move.move_all(session) >= 1
        assert _observations(session, dataset_id) == before
        assert session.exec(select(Observation).where(Observation.dataset_id == dataset_id)).first() is None

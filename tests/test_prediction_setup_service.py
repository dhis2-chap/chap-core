"""Unit tests for chap_core.services.prediction_setup_service.

Uses an in-memory SQLite engine with foreign-key enforcement enabled so the
DB-level cascade and unique-constraint semantics are real, not mocked. These
tests cover the service in isolation; the HTTP-layer wiring is verified
separately by the FastAPI integration tests.
"""

from __future__ import annotations

import pytest
from sqlmodel import Session, select

from tests.stored_datasets import dataset_with, store_datasets
from chap_core.database.dataset_tables import DataSet, ObservationBase
from chap_core.database.model_templates_and_config_tables import ConfiguredModelDB, ModelTemplateDB
from chap_core.database.tables import (
    Backtest,
    BacktestSpecification,
    Prediction,
    PredictionSetup,
    PredictionSetupObservation,
    QuantileTarget,
)
from chap_core.services.prediction_setup_service import (
    BacktestNotFoundError,
    DuplicateSetupError,
    InvalidSetupError,
    PredictionSetupNotFoundError,
    create_prediction_setup,
    delete_prediction_setup,
    get_prediction_setup,
    list_prediction_setups,
    update_prediction_setup,
)


def _make_parents(session: Session) -> tuple[int, int, int]:
    template = ModelTemplateDB(name="tpl", version="1.0.0")
    session.add(template)
    session.commit()
    assert template.id is not None

    model = ConfiguredModelDB(name="cfg", model_template_id=template.id)
    session.add(model)
    dataset = DataSet(name="ds")
    session.add(dataset)
    session.commit()
    assert model.id is not None
    assert dataset.id is not None

    specification = BacktestSpecification(dataset_id=dataset.id)
    session.add(specification)
    session.commit()
    backtest = Backtest(
        dataset_id=dataset.id, model_id="cfg", name="bt", model_db_id=model.id, specification=specification
    )
    session.add(backtest)
    session.commit()
    assert backtest.id is not None
    # As at startup: every dataset is stored as files, also one without observations.
    store_datasets(session)
    return backtest.id, model.id, dataset.id


def _create_default_setup(session: Session, backtest_id: int) -> PredictionSetup:
    return create_prediction_setup(
        session,
        backtest_id=backtest_id,
        name="setup",
        schedule_cron_expression="0 6 * * 1",
        schedule_enabled=True,
        quantile_targets=[QuantileTarget(quantile="median", data_element_id="DE_MED")],
    )


def test_create_happy_path_snapshots_backtest_dataset(engine):
    with Session(engine) as session:
        backtest_id, model_id, _ = _make_parents(session)
        setup = _create_default_setup(session, backtest_id)

        assert setup.id is not None
        assert setup.backtest_id == backtest_id
        assert setup.configured_model_id == model_id
        assert setup.schedule_cron_expression == "0 6 * * 1"
        assert setup.schedule_enabled is True
        assert len(setup.quantile_targets) == 1
        assert setup.quantile_targets[0].quantile == "median"


def test_create_with_missing_backtest_raises_not_found(engine):
    with Session(engine) as session:
        with pytest.raises(BacktestNotFoundError):
            create_prediction_setup(
                session,
                backtest_id=99999,
                name="ghost",
                schedule_cron_expression=None,
                schedule_enabled=False,
                quantile_targets=[],
            )


def test_create_with_empty_name_raises_invalid(engine):
    with Session(engine) as session:
        backtest_id, _, _ = _make_parents(session)
        with pytest.raises(InvalidSetupError, match="name"):
            create_prediction_setup(
                session,
                backtest_id=backtest_id,
                name="",
                schedule_cron_expression=None,
                schedule_enabled=False,
                quantile_targets=[],
            )


def test_create_with_invalid_cron_raises_invalid(engine):
    with Session(engine) as session:
        backtest_id, _, _ = _make_parents(session)
        with pytest.raises(InvalidSetupError, match="cron"):
            create_prediction_setup(
                session,
                backtest_id=backtest_id,
                name="setup",
                schedule_cron_expression="not a cron expression",
                schedule_enabled=False,
                quantile_targets=[],
            )


def test_create_with_enabled_but_no_expression_raises_invalid(engine):
    with Session(engine) as session:
        backtest_id, _, _ = _make_parents(session)
        with pytest.raises(InvalidSetupError, match="Enabled schedules require"):
            create_prediction_setup(
                session,
                backtest_id=backtest_id,
                name="setup",
                schedule_cron_expression=None,
                schedule_enabled=True,
                quantile_targets=[],
            )


def test_create_with_no_schedule_is_allowed(engine):
    with Session(engine) as session:
        backtest_id, _, _ = _make_parents(session)
        setup = create_prediction_setup(
            session,
            backtest_id=backtest_id,
            name="no-schedule",
            schedule_cron_expression=None,
            schedule_enabled=False,
            quantile_targets=[],
        )
        assert setup.schedule_cron_expression is None
        assert setup.schedule_enabled is False


def test_create_twice_on_same_backtest_raises_duplicate(engine):
    with Session(engine) as session:
        backtest_id, _, _ = _make_parents(session)
        _create_default_setup(session, backtest_id)
        with pytest.raises(DuplicateSetupError):
            _create_default_setup(session, backtest_id)


def test_get_returns_setup(engine):
    with Session(engine) as session:
        backtest_id, _, _ = _make_parents(session)
        created = _create_default_setup(session, backtest_id)

    with Session(engine) as session:
        assert created.id is not None
        fetched = get_prediction_setup(session, created.id)
        assert fetched.id == created.id
        assert fetched.name == "setup"


def test_get_with_missing_id_raises_not_found(engine):
    with Session(engine) as session:
        with pytest.raises(PredictionSetupNotFoundError):
            get_prediction_setup(session, 99999)


def test_list_returns_all_setups(engine):
    with Session(engine) as session:
        backtest_id, _, _ = _make_parents(session)
        _create_default_setup(session, backtest_id)

    with Session(engine) as session:
        setups = list_prediction_setups(session)
        assert len(setups) == 1
        assert setups[0].backtest_id == backtest_id


def test_update_name_only(engine):
    with Session(engine) as session:
        backtest_id, _, _ = _make_parents(session)
        setup = _create_default_setup(session, backtest_id)
        assert setup.id is not None
        updated = update_prediction_setup(session, setup.id, {"name": "renamed"})
        assert updated.name == "renamed"
        assert updated.schedule_cron_expression == "0 6 * * 1"


def test_update_schedule_clears_expression_when_disabling(engine):
    with Session(engine) as session:
        backtest_id, _, _ = _make_parents(session)
        setup = _create_default_setup(session, backtest_id)
        assert setup.id is not None
        updated = update_prediction_setup(
            session,
            setup.id,
            {"schedule_cron_expression": None, "schedule_enabled": False},
        )
        assert updated.schedule_cron_expression is None
        assert updated.schedule_enabled is False


def test_update_quantile_targets_replaces_list(engine):
    with Session(engine) as session:
        backtest_id, _, _ = _make_parents(session)
        setup = _create_default_setup(session, backtest_id)
        assert setup.id is not None
        updated = update_prediction_setup(
            session,
            setup.id,
            {"quantile_targets": [QuantileTarget(quantile="p90", data_element_id="DE_P90")]},
        )
        assert len(updated.quantile_targets) == 1
        assert updated.quantile_targets[0].quantile == "p90"


def test_update_with_immutable_field_raises_invalid(engine):
    with Session(engine) as session:
        backtest_id, _, _ = _make_parents(session)
        setup = _create_default_setup(session, backtest_id)
        assert setup.id is not None
        with pytest.raises(InvalidSetupError, match="immutable"):
            update_prediction_setup(session, setup.id, {"backtest_id": 999})


def test_update_with_null_name_raises_invalid(engine):
    with Session(engine) as session:
        backtest_id, _, _ = _make_parents(session)
        setup = _create_default_setup(session, backtest_id)
        assert setup.id is not None
        with pytest.raises(InvalidSetupError, match="name"):
            update_prediction_setup(session, setup.id, {"name": None})


def test_update_enabling_without_expression_raises_invalid(engine):
    with Session(engine) as session:
        backtest_id, _, _ = _make_parents(session)
        setup = create_prediction_setup(
            session,
            backtest_id=backtest_id,
            name="setup",
            schedule_cron_expression=None,
            schedule_enabled=False,
            quantile_targets=[],
        )
        assert setup.id is not None
        with pytest.raises(InvalidSetupError, match="Enabled schedules require"):
            update_prediction_setup(session, setup.id, {"schedule_enabled": True})


def test_update_with_invalid_new_cron_raises_invalid(engine):
    with Session(engine) as session:
        backtest_id, _, _ = _make_parents(session)
        setup = create_prediction_setup(
            session,
            backtest_id=backtest_id,
            name="setup",
            schedule_cron_expression="0 6 * * 1",
            schedule_enabled=True,
            quantile_targets=[],
        )
        assert setup.id is not None
        with pytest.raises(InvalidSetupError, match="cron"):
            update_prediction_setup(session, setup.id, {"schedule_cron_expression": "not a cron expression"})


def test_update_with_missing_id_raises_not_found(engine):
    with Session(engine) as session:
        with pytest.raises(PredictionSetupNotFoundError):
            update_prediction_setup(session, 99999, {"name": "ghost"})


def test_delete_removes_setup_and_keeps_predictions(engine):
    with Session(engine) as session:
        backtest_id, model_id, dataset_id = _make_parents(session)
        setup = _create_default_setup(session, backtest_id)
        assert setup.id is not None
        setup_id = setup.id

        import datetime as _dt

        prediction = Prediction(
            dataset_id=dataset_id,
            model_id="cfg",
            n_periods=3,
            name="pred",
            created=_dt.datetime.now(),
            model_db_id=model_id,
            prediction_setup_id=setup_id,
        )
        session.add(prediction)
        session.commit()
        assert prediction.id is not None
        prediction_id = prediction.id

    with Session(engine) as session:
        delete_prediction_setup(session, setup_id)

    with Session(engine) as session:
        assert session.exec(select(PredictionSetup).where(PredictionSetup.id == setup_id)).first() is None
        surviving = session.exec(select(Prediction).where(Prediction.id == prediction_id)).one()
        assert surviving.prediction_setup_id is None


def test_delete_with_missing_id_raises_not_found(engine):
    with Session(engine) as session:
        with pytest.raises(PredictionSetupNotFoundError):
            delete_prediction_setup(session, 99999)


def test_session_wrapper_add_predictions_links_to_setup(engine):
    """SessionWrapper.add_predictions wires prediction_setup_id through to the Prediction row.

    Worker callers (run_prediction, predict_pipeline_from_composite_dataset) pass this id
    through; the test verifies the plumbing without exercising the full forecasting pipeline.
    """
    from types import SimpleNamespace

    import numpy as np

    from chap_core.database.database import SessionWrapper

    with Session(engine) as session:
        backtest_id, configured_model_id, dataset_id = _make_parents(session)
        setup = _create_default_setup(session, backtest_id)
        assert setup.id is not None
        setup_id = setup.id

    class _Forecast:
        def __init__(self, periods, samples):
            self.time_period = periods
            self.samples = samples

        def __len__(self):
            return len(self.time_period)

    fake_period = SimpleNamespace(id="2024-01")
    predictions = {"loc_1": _Forecast([fake_period], [np.array([1.0, 2.0, 3.0])])}

    with SessionWrapper(engine) as wrapper:
        prediction_id = wrapper.add_predictions(
            predictions,
            dataset_id,
            "cfg",
            "wired",
            configured_model_id,
            prediction_setup_id=setup_id,
        )

    with Session(engine) as session:
        prediction = session.exec(select(Prediction).where(Prediction.id == prediction_id)).one()
        assert prediction.prediction_setup_id == setup_id


def test_session_wrapper_add_predictions_upserts_setup_observations(engine):
    """Each setup prediction records its dataset's disease cases on the setup; a later run's value wins."""
    from types import SimpleNamespace

    import numpy as np

    from chap_core.database.database import SessionWrapper

    with Session(engine) as session:
        backtest_id, configured_model_id, _ = _make_parents(session)
        setup = _create_default_setup(session, backtest_id)
        assert setup.id is not None
        setup_id = setup.id
        dataset_ids = []
        for cases in (1.0, 2.0):
            dataset = dataset_with(
                [
                    ObservationBase(org_unit="loc_1", period="2024-01", feature_name="disease_cases", value=cases),
                    ObservationBase(org_unit="loc_1", period="2024-01", feature_name="rainfall", value=10.0),
                ],
                name=f"run with {cases}",
            )
            session.add(dataset)
            session.commit()
            store_datasets(session)
            dataset_ids.append(dataset.id)

    class _Forecast:
        def __init__(self, periods, samples):
            self.time_period = periods
            self.samples = samples

        def __len__(self):
            return len(self.time_period)

    predictions = {"loc_1": _Forecast([SimpleNamespace(id="2024-02")], [np.array([1.0, 2.0, 3.0])])}
    with SessionWrapper(engine) as wrapper:
        for dataset_id in dataset_ids:
            wrapper.add_predictions(
                predictions, dataset_id, "cfg", "run", configured_model_id, prediction_setup_id=setup_id
            )

    with Session(engine) as session:
        rows = session.exec(select(PredictionSetupObservation)).all()
        assert [(row.prediction_setup_id, row.org_unit, row.period, row.disease_cases) for row in rows] == [
            (setup_id, "loc_1", "2024-01", 2.0)
        ]


def test_session_wrapper_add_predictions_keeps_prediction_when_concurrent_run_inserts_observations(file_engine):
    """A concurrent run inserting the same observation rows first must not fail the prediction."""
    from types import SimpleNamespace

    import numpy as np
    from sqlalchemy import event

    from chap_core.database.database import SessionWrapper

    with Session(file_engine) as session:
        backtest_id, configured_model_id, _ = _make_parents(session)
        setup = _create_default_setup(session, backtest_id)
        assert setup.id is not None
        setup_id = setup.id
        dataset = dataset_with(
            [ObservationBase(org_unit="loc_1", period="2024-01", feature_name="disease_cases", value=5.0)],
            name="run",
        )
        session.add(dataset)
        session.commit()
        store_datasets(session)
        dataset_id = dataset.id

    class _Forecast:
        def __init__(self, periods, samples):
            self.time_period = periods
            self.samples = samples

        def __len__(self):
            return len(self.time_period)

    predictions = {"loc_1": _Forecast([SimpleNamespace(id="2024-02")], [np.array([1.0, 2.0, 3.0])])}
    with SessionWrapper(file_engine) as wrapper:
        concurrent_run_done = False

        def insert_from_concurrent_run(session, _flush_context, _instances):
            nonlocal concurrent_run_done
            if concurrent_run_done or not any(isinstance(obj, PredictionSetupObservation) for obj in session.new):
                return
            concurrent_run_done = True
            with Session(file_engine) as other:
                other.add(
                    PredictionSetupObservation(
                        prediction_setup_id=setup_id, org_unit="loc_1", period="2024-01", disease_cases=1.0
                    )
                )
                other.commit()

        event.listen(wrapper.session, "before_flush", insert_from_concurrent_run)
        prediction_id = wrapper.add_predictions(
            predictions, dataset_id, "cfg", "run", configured_model_id, prediction_setup_id=setup_id
        )

    assert concurrent_run_done
    with Session(file_engine) as session:
        assert session.get(Prediction, prediction_id) is not None
        rows = session.exec(select(PredictionSetupObservation)).all()
        assert [(row.org_unit, row.period, row.disease_cases) for row in rows] == [("loc_1", "2024-01", 5.0)]


def test_session_wrapper_add_predictions_records_the_dataset_target_column(engine):
    """A setup whose dataset targets another column records that column, not disease_cases."""
    from types import SimpleNamespace

    import numpy as np

    from chap_core.database.database import SessionWrapper

    with Session(engine) as session:
        backtest_id, configured_model_id, _ = _make_parents(session)
        setup = _create_default_setup(session, backtest_id)
        assert setup.id is not None
        setup_id = setup.id
        dataset = dataset_with(
            [
                ObservationBase(org_unit="loc_1", period="2024-01", feature_name="disease_cases", value=1.0),
                ObservationBase(org_unit="loc_1", period="2024-01", feature_name="confirmed_cases", value=7.0),
            ],
            name="confirmed cases",
            target_column="confirmed_cases",
        )
        session.add(dataset)
        session.commit()
        store_datasets(session)
        dataset_id = dataset.id

    class _Forecast:
        def __init__(self, periods, samples):
            self.time_period = periods
            self.samples = samples

        def __len__(self):
            return len(self.time_period)

    predictions = {"loc_1": _Forecast([SimpleNamespace(id="2024-02")], [np.array([1.0, 2.0, 3.0])])}
    with SessionWrapper(engine) as wrapper:
        wrapper.add_predictions(
            predictions, dataset_id, "cfg", "run", configured_model_id, prediction_setup_id=setup_id
        )

    with Session(engine) as session:
        rows = session.exec(select(PredictionSetupObservation)).all()
        assert [(row.org_unit, row.period, row.disease_cases) for row in rows] == [("loc_1", "2024-01", 7.0)]

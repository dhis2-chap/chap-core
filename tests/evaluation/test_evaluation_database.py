"""Storing an evaluation's forecasts as rows, and reading a stored backtest back with column queries."""

import pandas as pd
import pytest
from sqlalchemy import inspect
from sqlmodel import Session

from tests.stored_datasets import dataset_with, store_datasets
from chap_core.assessment.evaluation import Evaluation
from chap_core.database.database import SessionWrapper
from chap_core.database.dataset_tables import ObservationBase, attached_observations
from chap_core.database.tables import Backtest, BacktestSpecification


def _sorted(df, keys):
    return pd.DataFrame(df).sort_values(keys).reset_index(drop=True)


def _store(engine, evaluation, observations):
    """Store the dataset, a specification and the evaluation's backtest; return the backtest id."""
    with Session(engine) as session:
        dataset = dataset_with(observations, name="stored")
        session.add(dataset)
        session.commit()
        store_datasets(session)
        specification = BacktestSpecification(dataset_id=dataset.id)
        session.add(specification)
        session.commit()
        backtest = Backtest(
            name="stored",
            dataset_id=dataset.id,
            specification_id=specification.id,
            model_id="model",
            model_db_id=1,
            org_units=evaluation.get_org_units(),
            split_periods=evaluation.get_split_periods(),
        )
        SessionWrapper(session=session).add_backtest(backtest, forecast_rows=evaluation.forecast_rows())
        return backtest.id


def test_stored_forecast_rows_read_back_through_from_backtest(file_engine, backtest, tmp_path):
    original = Evaluation.from_backtest(backtest)
    path = tmp_path / "evaluation.nc"
    original.to_file(path)
    evaluation = Evaluation.from_file(path)
    observations = [
        ObservationBase(period=o.period, org_unit=o.org_unit, feature_name=o.feature_name, value=o.value)
        for o in attached_observations(backtest.dataset)
    ] + [ObservationBase(period="2022-01", org_unit="OrgUnit1", feature_name="rainfall", value=99.0)]

    backtest_id = _store(file_engine, evaluation, observations)

    with Session(file_engine) as session:
        stored = session.get(Backtest, backtest_id)
        flat = Evaluation.from_backtest(stored).to_flat()
        # Read with column queries, not by loading the relationships.
        state = inspect(stored)
        assert state is not None
        assert {"forecasts", "dataset"} <= state.unloaded

    forecast_keys = ["location", "time_period", "horizon_distance", "sample"]
    expected = original.to_flat()
    pd.testing.assert_frame_equal(_sorted(flat.forecasts, forecast_keys), _sorted(expected.forecasts, forecast_keys))
    observation_keys = ["location", "time_period"]
    pd.testing.assert_frame_equal(
        _sorted(flat.observations, observation_keys), _sorted(expected.observations, observation_keys)
    )


def test_forecast_rows_match_the_backtest_forecasts(backtest, tmp_path):
    path = tmp_path / "evaluation.nc"
    Evaluation.from_backtest(backtest).to_file(path)

    rows = Evaluation.from_file(path).forecast_rows()
    forecasts = Evaluation.from_file(path).to_backtest().forecasts

    as_rows = [
        {
            "org_unit": f.org_unit,
            "period": f.period,
            "last_train_period": f.last_train_period,
            "last_seen_period": f.last_seen_period,
            "values": f.values,
        }
        for f in forecasts
    ]
    assert rows == as_rows
    assert len(rows) == len(backtest.forecasts)


def test_metrics_of_a_stored_backtest_match_the_flat_tables(file_engine, backtest, tmp_path):
    from chap_core.assessment.metrics import available_metrics, compute_all_aggregated_metrics

    path = tmp_path / "evaluation.nc"
    Evaluation.from_backtest(backtest).to_file(path)
    observations = [
        ObservationBase(period=o.period, org_unit=o.org_unit, feature_name=o.feature_name, value=o.value)
        for o in attached_observations(backtest.dataset)
    ]
    backtest_id = _store(file_engine, Evaluation.from_file(path), observations)

    with Session(file_engine) as session:
        stored = session.get(Backtest, backtest_id)
        from_cells = compute_all_aggregated_metrics(Evaluation.from_backtest(stored))
        flat = Evaluation.from_backtest(stored).to_flat()

    for metric_id, value in from_cells.items():
        expected = available_metrics[metric_id]().get_global_metric(flat.observations, flat.forecasts)
        assert value == pytest.approx(float(expected["metric"].iloc[0])), metric_id
    assert from_cells


def _count_queries(engine, action) -> int:
    from sqlalchemy import event

    statements = []

    def record(*args):
        statements.append(args[2])

    event.listen(engine, "before_cursor_execute", record)
    try:
        action()
    finally:
        event.remove(engine, "before_cursor_execute", record)
    return len(statements)


def test_stored_evaluation_metadata_costs_no_extra_queries(file_engine, backtest, tmp_path):
    """Reading a stored evaluation's metadata uses the backtest's columns: it loads no model
    rows, and adds no queries to reading the evaluation's tables."""
    path = tmp_path / "evaluation.nc"
    Evaluation.from_backtest(backtest).to_file(path)
    evaluation = Evaluation.from_file(path)
    backtest_id = _store(file_engine, evaluation, attached_observations(backtest.dataset))

    def read(with_metadata: bool) -> None:
        with Session(file_engine) as session:
            stored = session.get(Backtest, backtest_id)
            loaded = Evaluation.from_backtest(stored)
            loaded.to_flat()
            if with_metadata:
                assert loaded.metadata.model is not None
                assert loaded.metadata.model.name == "model"
                assert loaded.future_weather_provider
                state = inspect(stored)
                assert state is not None
                assert "configured_model" in state.unloaded

    assert _count_queries(file_engine, lambda: read(True)) == _count_queries(file_engine, lambda: read(False))

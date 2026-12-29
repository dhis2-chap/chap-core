import datetime
import json
import shutil
import typing

import fakeredis
import numpy as np
import pandas as pd
import pytest
from geojson_pydantic import Point
from sqlmodel import select, Session

from chap_core.database.dataset_manager import DataSetManager
from chap_core.database.database import SessionWrapper
from chap_core.rest_api.job_registry import job_name_for, json_args, json_kwargs, resolve_job
from tests.stored_datasets import dataset_with, store_datasets
from chap_core.api_types import FeatureCollectionModel, FeatureModel
from chap_core.database.dataset_tables import DataSet, ObservationBase, DataSource
from chap_core.database.tables import (
    Prediction,
    Backtest,
    BacktestForecast,
    BacktestMetric,
    BacktestSpecification,
    PredictionSamplesEntry,
)
from chap_core.rest_api import baseline_runs, celery_tasks
from chap_core.rest_api.app import app
from chap_core.rest_api.v1 import jobs
from chap_core.rest_api.v1.routers import crud
from chap_core.rest_api.v1.routers.analytics import BacktestParams
from chap_core.rest_api.services.orchestrator import Orchestrator
from chap_core.rest_api.v1.routers.dependencies import get_session


@pytest.fixture
def fake_redis():
    return fakeredis.FakeRedis()


@pytest.fixture
def test_orchestrator(fake_redis):
    return Orchestrator(redis_client=fake_redis)


@pytest.fixture
def sample_registration():
    return {
        "url": "http://model-service:8080",
        "info": {
            "id": "test-model",
            "display_name": "Test Model",
            "model_metadata": {"author": "Test Author"},
            "period_type": "monthly",
        },
    }


@pytest.fixture
def request_store(monkeypatch):
    """Job metadata and request bodies in a fake Redis instead of a real one."""
    store = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(celery_tasks, "r", store)
    monkeypatch.setattr(jobs, "redis", store)
    monkeypatch.setattr(crud, "redis", store)
    monkeypatch.delenv("CHAP_API_TOKEN", raising=False)
    return store


class RecordingWorker:
    """Records queued jobs instead of sending them to Celery."""

    def __init__(self):
        self.queued: list[tuple] = []

    def queue_db(self, func, *args, **kwargs):
        self.queued.append((func, args, kwargs))

        class _Job:
            id = f"job-{len(self.queued)}"

        return _Job()


@pytest.fixture(autouse=True)
def baseline_worker(monkeypatch):
    """Baseline runs queued by any endpoint or backtest are recorded here, never sent to Celery."""
    worker = RecordingWorker()
    monkeypatch.setattr(baseline_runs, "worker", worker)
    return worker


@pytest.fixture
def feature_names():
    return ["mean_temperature", "rainfall", "population"]


@pytest.fixture
def seen_periods():
    return [f"{year}-{month:02d}" for year in range(2020, 2023) for month in range(1, 13)]


@pytest.fixture
def future_periods():
    return [f"2023-{month:02d}" for month in range(1, 3)]


@pytest.fixture
def org_units():
    return ["loc_1", "loc_2", "loc_3"]


@pytest.fixture
def backtest_params():
    return BacktestParams(n_periods=3, n_splits=2, stride=1)


@pytest.fixture
def geojson(org_units) -> FeatureCollectionModel:
    return FeatureCollectionModel(
        type="FeatureCollection",
        features=[
            FeatureModel(
                type="Feature",
                id=ou,
                properties={"name": ou},
                geometry=Point(type="Point", coordinates=[0.0, 0.0]),
            )
            for ou in org_units
        ],
    )


@pytest.fixture
def endemic_channel_observations() -> pd.DataFrame:
    """Malaria-like monthly case counts over five complete years that vary from year to year.

    ``dataset_observations`` derives its values from ``sin(t % 12)``, which repeats the same
    value for a given month in every year, so its within-season variance is exactly zero and
    it cannot exercise a percentile at all. These counts vary across years, which is what
    both percentile and mean + k*std thresholds need to be distinguishable.
    """
    seasonal_profile = [2100, 1800, 1500, 1300, 1200, 1400, 1900, 2400, 2600, 2500, 2300, 2200]
    year_factor = [1.0, 1.15, 1.08, 1.25, 1.04]
    base = {"loc_1": 1.0, "loc_2": 0.25}
    rows = [
        {
            "location": location,
            "time_period": f"{year}-{month:02d}",
            "disease_cases": float(round(seasonal_profile[month - 1] * factor * scale)),
        }
        for location, scale in base.items()
        for year, factor in zip(range(2018, 2023), year_factor)
        for month in range(1, 13)
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def endemic_channel_observations_partial_year(endemic_channel_observations) -> pd.DataFrame:
    """The endemic channel data plus an in-progress final year with only January and February."""
    partial = endemic_channel_observations[endemic_channel_observations["time_period"].isin(["2022-01", "2022-02"])]
    partial = partial.assign(time_period=partial["time_period"].str.replace("2022", "2023"))
    return pd.concat([endemic_channel_observations, partial], ignore_index=True)


@pytest.fixture
def seen_periods_weekly():
    # 2020 has 53 weeks (leap year starting on Wednesday), 2021 and 2022 have 52 weeks
    import datetime

    periods = []
    for year in range(2020, 2023):
        # Check how many weeks the year has using ISO calendar
        last_day = datetime.date(year, 12, 31)
        max_week = last_day.isocalendar()[1]
        # If Dec 31 is in week 1 of next year, then max_week should be obtained from Dec 28
        if max_week == 1:
            max_week = datetime.date(year, 12, 28).isocalendar()[1]
        periods.extend([f"{year}W{week:02d}" for week in range(1, max_week + 1)])
    return periods


@pytest.fixture
def dataset_observations(
    feature_names: list[str], org_units: list[str], seen_periods: list[str]
) -> list[ObservationBase]:
    return _generate_observations(feature_names, org_units, seen_periods)


def _generate_observations(
    feature_names: list[str], org_units: list[str], seen_periods: list[str]
) -> list[ObservationBase]:
    observations = [
        ObservationBase(org_unit=ou, feature_name=fn, period=tp, value=float(ou_id + np.sin(t % 12) / 2))
        for ou_id, ou in enumerate(org_units)
        for fn in (feature_names + ["disease_cases"])
        for t, tp in enumerate(seen_periods)
    ]
    return observations


@pytest.fixture
def dataset_observations_weekly(
    feature_names: list[str], org_units: list[str], seen_periods_weekly: list[str]
) -> list[ObservationBase]:
    observations = [
        ObservationBase(org_unit=ou, feature_name=fn, period=tp, value=float(ou_id + np.sin(t % 52) / 2))
        for ou_id, ou in enumerate(org_units)
        for fn in (feature_names + ["disease_cases"])
        for t, tp in enumerate(seen_periods_weekly)
    ]
    return observations


@pytest.fixture
def dataset(org_units, feature_names, seen_periods, dataset_observations, geojson):
    return _make_dataset(dataset_observations, feature_names, geojson, org_units, seen_periods)


def _make_dataset(
    dataset_observations: list[ObservationBase],
    feature_names: list[str],
    geojson: FeatureCollectionModel,
    org_units: list[str],
    seen_periods: list[str],
    name="testing dataset",
) -> DataSet:
    return dataset_with(
        dataset_observations,
        name=name,
        type="evaluation",
        geojson=geojson.model_dump_json(),
        covariates=feature_names + ["disease_cases"],
        created=datetime.datetime.now(),
        data_sources=[DataSource(covariate=fn, data_element_id=f"de_{i}") for i, fn in enumerate(feature_names)],
        first_period=seen_periods[0],
        last_period=seen_periods[-1],
        org_units=org_units,
        period_type="month",
    )


@pytest.fixture
def dataset_with_nans(org_units, feature_names, seen_periods, geojson):
    dataset_observations = _generate_observations(feature_names, org_units, seen_periods)
    dc = [obs for obs in dataset_observations if obs.feature_name == "disease_cases"]
    assert len(dc)
    for obs in dc[3:]:
        obs.value = float(np.nan)

    ds = _make_dataset(
        dataset_observations,
        feature_names,
        geojson,
        org_units,
        seen_periods,
        name="dataset_with_nans",
    )
    # Introduce some NaN values
    return ds


@pytest.fixture
def dataset_wo_meta_observations(
    feature_names: list[str], org_units: list[str], seen_periods: list[str]
) -> list[ObservationBase]:
    observations = [
        ObservationBase(org_unit=ou, feature_name=fn, period=tp, value=float(ou_id + np.sin(t % 12) / 2))
        for ou_id, ou in enumerate(org_units)
        for fn in (feature_names + ["disease_cases"])
        for t, tp in enumerate(seen_periods)
    ]
    return observations


@pytest.fixture
def dataset_wo_meta(org_units, feature_names, seen_periods, dataset_wo_meta_observations, geojson):
    return dataset_with(
        dataset_wo_meta_observations,
        name="incomplete_dataset",
        type="evaluation",
        geojson=geojson.model_dump_json(),
        covariates=feature_names + ["disease_cases"],
        created=datetime.datetime.now(),
        first_period=seen_periods[0],
        last_period=seen_periods[-1],
    )


@pytest.fixture
def predictions(future_periods, org_units):
    return [
        PredictionSamplesEntry(
            period=tp, org_unit=ou, values=[float(tp_id + 0.1 * s) for s in range(10)], prediction_id=1
        )
        for tp_id, tp in enumerate(future_periods)
        for ou in org_units
    ]


@pytest.fixture
def prediction(dataset, predictions):
    return Prediction(
        model_id="naive_model",
        model_db_id=1,
        dataset_id=1,
        n_periods=3,
        name="test prediction",
        created=datetime.datetime.now(),
        forecasts=predictions,
        dataset=dataset,
    )


@pytest.fixture
def forecasts(seen_periods, org_units, backtest_params):
    forecasts = _generate_forecasts(backtest_params, org_units, seen_periods)
    return forecasts


@pytest.fixture
def forecasts_2(seen_periods, org_units, backtest_params):
    forecasts = _generate_forecasts(backtest_params, org_units, seen_periods)
    return forecasts


def _generate_forecasts(
    backtest_params: BacktestParams, org_units: list[str], seen_periods: list[str], backtest_id: int = 1
) -> list[typing.Any]:
    start_split = len(seen_periods) - backtest_params.n_splits - backtest_params.n_periods
    forecasts = []
    for start in range(start_split, start_split + backtest_params.n_splits):
        forecasts.extend(
            [
                BacktestForecast(
                    org_unit=ou,
                    last_train_period=seen_periods[start],
                    last_seen_period=seen_periods[start],
                    period=seen_periods[start + t],
                    values=[float(t + 0.1 * p) for p in range(10)],
                    backtest_id=backtest_id,
                )
                for t in range(backtest_params.n_periods)
                for ou in org_units
            ]
        )
    true_forecasts = backtest_params.n_splits * backtest_params.n_periods * len(org_units)
    assert len(forecasts) == true_forecasts, f"Expected {true_forecasts} forecasts, got {len(forecasts)}"
    return forecasts


@pytest.fixture
def backtest_specification(dataset, org_units, backtest_params):
    return BacktestSpecification(dataset=dataset, org_units=org_units, **backtest_params.model_dump())


@pytest.fixture
def backtest(dataset, forecasts, backtest_specification):
    return Backtest(
        name="test backtest",
        dataset_id=1,
        dataset=dataset,
        specification=backtest_specification,
        forecasts=forecasts,
        model_id="naive_model",
        aggregate_metrics={"MAE": 1.5},
        model_db_id=1,
    )


@pytest.fixture
def backtest_with_nans(dataset_with_nans, forecasts_2, org_units, backtest_params):
    return Backtest(
        name="test_backtest_with_nans",
        dataset_id=1,
        dataset=dataset_with_nans,
        # A distinct dataset, so a distinct specification even though the parameters match.
        specification=BacktestSpecification(
            dataset=dataset_with_nans, org_units=org_units, **backtest_params.model_dump()
        ),
        forecasts=forecasts_2,
        model_id="naive_model",
        aggregate_metrics={"MAE": 1.5},
        model_db_id=1,
    )


# Database fixtures
@pytest.fixture
def seeded_database_url(tmp_path):
    db_path = tmp_path / "seeded_db.sqlite"
    return f"sqlite:///{db_path}"


@pytest.fixture(scope="session")
def seeded_template_path(tmp_path_factory, _cache_github_fetches):
    """A database file with the schema and the seeded models, built once per test worker.

    Seeding fetches model configurations through the GitHub cache, so the cache has to be set up first.
    """
    from sqlalchemy import create_engine
    from sqlmodel import SQLModel

    from chap_core.database.model_template_seed import seed_configured_models_from_config_dir

    path = tmp_path_factory.mktemp("seeded_template") / "template.sqlite"
    engine = create_engine(f"sqlite:///{path}")
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        seed_configured_models_from_config_dir(session, skip_chapkit_models=True)
    engine.dispose()
    return path


@pytest.fixture
def base_engine(seeded_database_url, seeded_template_path):
    """An engine on the test's own copy of the seeded template. Copying is much faster than seeding again."""
    from sqlalchemy import create_engine, event

    shutil.copy(seeded_template_path, seeded_database_url.removeprefix("sqlite:///"))
    engine = create_engine(seeded_database_url, connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, _record):
        connection.execute("PRAGMA foreign_keys=ON")

    return engine


@pytest.fixture
def p_seeded_engine(
    base_engine,
    prediction,
    backtest,
    dataset_wo_meta,
    dataset,
    dataset_observations,
    dataset_with_nans,
    backtest_with_nans,
):
    from sqlmodel import Session

    with Session(base_engine) as session:
        session.add(prediction)
        session.add(backtest)
        session.add(dataset)
        session.add(dataset_wo_meta)
        session.add(dataset_with_nans)
        session.add(backtest_with_nans)
        session.commit()
        store_datasets(session)
        session.refresh(prediction)
        manager = DataSetManager(session)
        dataset_id = session.exec(select(DataSet.id).where(DataSet.name == "testing dataset")).one()
        assert manager.observations(dataset_id)
        backtest_dataset_id = session.exec(select(Backtest.dataset_id).where(Backtest.name == "test backtest")).one()
        assert manager.observations(backtest_dataset_id)
        nan_dataset_id = session.exec(
            select(Backtest.dataset_id).where(Backtest.name == "test_backtest_with_nans")
        ).one()
        assert any(obs.value is None for obs in manager.observations(nan_dataset_id)), (
            "No NaN observations found in dataset_with_nans"
        )

    return base_engine


@pytest.fixture
def seeded_session(p_seeded_engine):
    from sqlmodel import Session

    with Session(p_seeded_engine) as session:
        yield session


@pytest.fixture
def override_session(p_seeded_engine):
    def get_test_session():
        with Session(p_seeded_engine) as session:
            yield session

    app.dependency_overrides[get_session] = get_test_session
    yield
    app.dependency_overrides.clear()


@pytest.fixture
def backend_settings_payload():
    from chap_core.database.settings import default_settings

    return default_settings().model_dump(by_alias=True)


@pytest.fixture
def analytics_worker(monkeypatch):
    from chap_core.rest_api.v1.routers import analytics

    worker = RecordingWorker()
    monkeypatch.setattr(analytics, "worker", worker)
    return worker


@pytest.fixture
def weekly_dataset_id(
    seeded_session, dataset_observations_weekly, feature_names, geojson, org_units, seen_periods_weekly
):
    dataset = _make_dataset(
        dataset_observations_weekly, feature_names, geojson, org_units, seen_periods_weekly, name="weekly settings test"
    )
    dataset.period_type = "week"
    seeded_session.add(dataset)
    seeded_session.commit()
    store_datasets(seeded_session)
    return dataset.id


class InProcessWorker:
    """Runs a queued import job at once, in this process, the way the Celery worker runs it."""

    def __init__(self, engine):
        self.engine = engine
        self.results: list = []

    def queue_db(self, func, *args, **kwargs):
        # Through the JSON the broker carries, so the job gets what a real worker gets.
        kwargs = {key: value for key, value in json_kwargs(kwargs).items() if not key.startswith("__")}
        func, args, kwargs = resolve_job(job_name_for(func), json.loads(json.dumps(json_args(args))), kwargs)
        with SessionWrapper(self.engine) as session:
            self.results.append(func(*args, **kwargs | {"session": session}))

        class Job:
            id = f"job-{len(self.results)}"

        return Job()


@pytest.fixture
def import_worker(clean_engine, dependency_overrides, monkeypatch):
    """Runs the job of ``make-dataset`` at once. ``results`` holds the id of each dataset it stored."""
    from chap_core.rest_api.v1.routers import analytics

    worker = InProcessWorker(clean_engine)
    monkeypatch.setattr(analytics, "worker", worker)
    return worker

import hashlib
import json
import logging
import os
import shutil
from pathlib import Path
from unittest.mock import patch

# ignore showing plots in tests
import matplotlib.pyplot as plt
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlmodel import SQLModel

from tests.dataset_rows import move_all
from chap_core import util
from chap_core.api_types import RequestV1
from chap_core.assessment.dataset_splitting import train_test_generator
from chap_core.database.dataset_tables import ObservationBase
from chap_core.datatypes import FullData, HealthPopulationData
from chap_core.geometry import Polygons
from chap_core.rest_api import celery_tasks
from chap_core.rest_api.data_models import DatasetCreate, MakePredictionRequest
from chap_core.rest_api.worker_functions import WorkerConfig

from .data_fixtures import *

# Don't use pytest-celery if on windows
IS_WINDOWS = os.name == "nt"

# logger
logger = logging.getLogger(__name__)

# Each xdist process runs its own in-process Celery worker against its own database, so it
# gets its own queue too. Otherwise one process's worker could pick up another's job and run
# it against the wrong database. Set before the first send, when Celery builds its queues.
CELERY_TEST_QUEUE = f"celery-{os.environ.get('PYTEST_XDIST_WORKER', 'main')}"
celery_tasks.app.conf.task_default_queue = CELERY_TEST_QUEUE


@pytest.fixture(scope="session")
def redis_available():
    if not util.redis_available():
        pytest.skip("Redis not available")


pytest_plugins = ("celery.contrib.pytest",)


@pytest.fixture(scope="session")
def celery_config(database_url):
    """Overrides the default redis broker for all celery worker tests based on env vars"""
    logger.debug(f"Using celery database_url: {database_url}")
    host = os.getenv("REDIS_HOST", "localhost")  # default to localhost for backwards compatibility
    port = os.getenv("REDIS_PORT", "6379")
    logger.debug(f"Using redis host: {host}:{port}")
    return {
        "broker_url": f"redis://{host}:{port}",  # /0",
        "result_backend": f"redis://{host}:{port}",  # /1",
        "task_serializer": "json",
        "accept_content": ["json"],
        "result_serializer": "json",
        "result_accept_content": ["json"],
        "task_default_queue": CELERY_TEST_QUEUE,
        "database_url": database_url,
    }


@pytest.fixture(scope="session")
def celery_session_worker(redis_available, celery_session_worker):
    return celery_session_worker


@pytest.fixture(scope="session")
def celery_worker_pool():
    return "solo"


# if not IS_WINDOWS:
#
# else:
#     @pytest.fixture(scope='session')
#     def celery_session_worker():
#         pytest.skip("pytest-celery not available on Windows")

plt.ion()


def pytest_addoption(parser):
    parser.addoption("--run-slow", action="store_true", default=False, help="Run slow tests")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: mark a test as a slow test.")
    config.addinivalue_line("markers", "redis: the test needs Redis. Set on every test that uses redis_available.")


# tryfirst so the redis marker is set before pytest applies -m.
@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    skip_slow = None if config.getoption("--run-slow") else pytest.mark.skip(reason="need --run-slow option to run")
    for item in items:
        if "redis_available" in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.redis)
        if skip_slow and "slow" in item.keywords:
            item.add_marker(skip_slow)


GITHUB_CACHE_DIR = Path(__file__).parent / ".github_cache"
CHAP_CORE_MASTER_URL = "https://raw.githubusercontent.com/dhis2-chap/chap-core/master/"


def _cache_key(url: str) -> str:
    return hashlib.sha256(url.encode()).hexdigest()[:16]


@pytest.fixture(autouse=True, scope="session")
def _cache_github_fetches():
    """Cache GitHub network calls (MLproject fetches, git clones, pooch downloads) across test runs."""
    mlproject_cache = GITHUB_CACHE_DIR / "mlproject"
    mlproject_cache.mkdir(parents=True, exist_ok=True)
    clone_cache = GITHUB_CACHE_DIR / "clones"
    clone_cache.mkdir(parents=True, exist_ok=True)
    pooch_cache = GITHUB_CACHE_DIR / "pooch"
    pooch_cache.mkdir(parents=True, exist_ok=True)

    from chap_core.external.github import fetch_mlproject_content as original_fetch
    from chap_core.models.utils import (
        _get_model_code_base as original_get_code_base,
        _get_working_dir,
    )

    import pooch as _pooch

    original_pooch_retrieve = _pooch.retrieve

    def cached_fetch_mlproject_content(github_url: str) -> str:
        key = _cache_key(github_url)
        cache_file = mlproject_cache / f"{key}.yaml"
        if cache_file.exists():
            logger.info(f"Cache hit for MLproject: {github_url}")
            return cache_file.read_text()
        result = original_fetch(github_url)
        if result:
            cache_file.write_text(result)
        return result

    def cached_get_model_code_base(model_path, base_working_dir, run_dir_type):
        original_model_path = model_path
        if not (isinstance(model_path, str) and model_path.startswith("https://github.com")):
            return original_get_code_base(model_path, base_working_dir, run_dir_type)

        key = _cache_key(original_model_path)
        cached = clone_cache / key
        if cached.exists():
            logger.info(f"Cache hit for clone: {original_model_path}")
            # Replicate the URL parsing from _get_model_code_base
            dir_name = model_path.split("/")[-1].replace(".git", "")
            model_name = dir_name
            if "@" in model_path:
                model_path, _ = model_path.split("@")
            _, working_dir = _get_working_dir(model_path, base_working_dir, run_dir_type, model_name)
            shutil.copytree(cached, working_dir, dirs_exist_ok=True)
            return working_dir

        working_dir = original_get_code_base(original_model_path, base_working_dir, run_dir_type)
        shutil.copytree(working_dir, cached, ignore=shutil.ignore_patterns(".git"))
        return working_dir

    def cached_pooch_retrieve(url, known_hash, **kwargs):
        if not (isinstance(url, str) and "github" in url):
            return original_pooch_retrieve(url, known_hash, **kwargs)
        # A file of this repo is in the checkout, so the tests do not need GitHub for it.
        if url.startswith(CHAP_CORE_MASTER_URL):
            return str(Path(__file__).parent.parent / url.removeprefix(CHAP_CORE_MASTER_URL))

        key = _cache_key(url)
        # Preserve the original filename extension
        url_path = url.split("/")[-1].split("?")[0]
        cache_file = pooch_cache / f"{key}_{url_path}"
        if cache_file.exists():
            logger.info(f"Cache hit for pooch: {url}")
            return str(cache_file)
        result = original_pooch_retrieve(url, known_hash, **kwargs)
        shutil.copy2(result, cache_file)
        return str(cache_file)

    with (
        patch("chap_core.external.github.fetch_mlproject_content", cached_fetch_mlproject_content),
        patch("chap_core.models.model_template.fetch_mlproject_content", cached_fetch_mlproject_content),
        patch("chap_core.models.utils._get_model_code_base", cached_get_model_code_base),
        patch("pooch.retrieve", cached_pooch_retrieve),
    ):
        yield


@pytest.fixture
def data_path():
    return Path(__file__).parent.parent / "example_data"


@pytest.fixture
def observations_frame() -> pd.DataFrame:
    """A minimal observations file as a frame: one location, two months, one value missing."""
    return pd.DataFrame({"location": ["a", "a"], "time_period": ["202401", "202402"], "disease_cases": [3.0, None]})


@pytest.fixture
def output_path():
    path = Path(__file__).parent.parent / "target" / "test_outputs"
    path.mkdir(parents=True, exist_ok=True)
    return path


@pytest.fixture
def models_path():
    return Path(__file__).parent / "fixture_models"


@pytest.fixture
def tests_path():
    return Path(__file__).parent


@pytest.fixture()
def health_population_data(data_path):
    file_name = (data_path / "health_population_data").with_suffix(".csv")
    return DataSet.from_pandas(pd.read_csv(file_name), HealthPopulationData)


@pytest.fixture(autouse=True)
def dataset_file_storage(tmp_path, monkeypatch):
    """Every test stores its datasets in a data directory of its own. Returns the data directory."""
    data_dir = tmp_path / "data"
    monkeypatch.setenv("CHAP_DATA", str(data_dir))
    return data_dir


@pytest.fixture
def edit_stored_dataset():
    """Rewrite a stored dataset's files after an edit of its wide observations frame.

    Tests use it where they would once have edited observation rows: ``edit`` takes the frame
    (``location``, ``time_period`` and one column per feature) and returns the frame to store.
    """
    import pyarrow.parquet as pq

    from chap_core.database import dataset_store
    from chap_core.database.dataset_tables import DataSet as DataSetRow
    from chap_core.file_io.dataset_files import DatasetInfo

    def edit_dataset(session, dataset_id, edit):
        dataset = session.get(DataSetRow, dataset_id)
        old_path = dataset.storage_path
        frame = pq.read_table(dataset_store.observations_file(old_path)).to_pandas()
        folder = dataset_store.folder_of(old_path)
        polygons = None
        if dataset.geojson:
            from chap_core.api_types import FeatureCollectionModel

            polygons = FeatureCollectionModel.model_validate_json(dataset.geojson)
        stored = dataset_store.write_frame_folder(
            edit(frame), polygons, DatasetInfo(name=dataset.name, target_column=dataset.target_column)
        )
        dataset.storage_path, dataset.sha256 = stored.storage_path, stored.sha256
        session.add(dataset)
        session.commit()
        dataset_store.remove_dataset_folder(old_path)
        assert not folder.exists()

    return edit_dataset


@pytest.fixture
def mixed_location_properties():
    """GeoJSON whose name, parent and level mix JSON types between locations, and the rows to store for it.

    The rows are ``(name, parent, level)`` per location, in the order of the features.
    """
    cases = [
        ("Oslo", "parent", 2, ("Oslo", "parent", 2)),
        (101, {"id": "abc"}, "2", ("101", '{"id": "abc"}', 2)),
        (None, {}, 2.5, (None, None, None)),
        (True, ["a", "b"], True, ("true", '["a", "b"]', None)),
        ("", [], 10**400, ("", None, None)),
        ({"nb": "Tromsø"}, 7, "district", ('{"nb": "Tromsø"}', "7", None)),
    ]
    features = [
        {
            "type": "Feature",
            "id": f"loc{number}",
            "geometry": {"type": "Point", "coordinates": [10.0, 60.0 + number]},
            "properties": {"name": name, "parent": parent, "level": level},
        }
        for number, (name, parent, level, _) in enumerate(cases)
    ]
    return json.dumps({"type": "FeatureCollection", "features": features}), [case[-1] for case in cases]


@pytest.fixture
def move_to_rows():
    """Turn a saved dataset into one stored as observation rows, as datasets were before file storage.

    Its values are written as rows and its folder removed. Run ``tests.dataset_rows.move_all`` after
    it, as upgrading does, to test the move.
    """
    from chap_core.database import dataset_store
    from chap_core.database.dataset_manager import DataSetManager
    from chap_core.database.dataset_tables import DataSet as DataSetRow
    from chap_core.database.dataset_tables import Observation

    def move(session, dataset_id):
        observations = DataSetManager(session).observations(dataset_id)
        dataset = session.get(DataSetRow, dataset_id)
        storage_path = dataset.storage_path
        dataset.storage_path = dataset.sha256 = dataset.spec_version = None
        session.add_all(Observation(dataset_id=dataset_id, **obs.model_dump()) for obs in observations)
        session.commit()
        dataset_store.remove_dataset_folder(storage_path)
        return dataset_id

    return move


@pytest.fixture
def moved_from_rows(move_to_rows):
    """Turn a saved dataset into observation rows, then move it back to files as upgrading does."""
    from tests.dataset_rows import move_all

    def moved(session, dataset_id):
        move_to_rows(session, dataset_id)
        move_all(session)
        return dataset_id

    return moved


@pytest.fixture
def laos_csv(data_path):
    """Monthly data for three provinces, 2010-01 to 2012-12, with a sibling .geojson."""
    return data_path / "laos_subset.csv"


@pytest.fixture
def laos_dataset_files(laos_csv, tmp_path):
    """Write `laos_csv` as Parquet dataset files and return the observations path.

    Call it with the observations file's ``chap.*`` settings and, optionally, columns to rename
    ({old: new}). The files are ``laos_observations.parquet`` and ``laos_locations.parquet``.
    """
    import pyarrow.parquet as pq

    from chap_core.cli_endpoints._common import load_dataset_from_csv
    from chap_core.file_io.dataset_files import DatasetFileMetadata, write_dataset_files

    def write(metadata: "DatasetFileMetadata | None" = None, rename: dict[str, str] | None = None):
        directory = tmp_path / "dataset_files"
        dataset = load_dataset_from_csv(laos_csv, laos_csv.with_suffix(".geojson"))
        observations, locations = write_dataset_files(dataset, directory, metadata)
        if rename:
            table = pq.read_table(observations)
            renamed = table.rename_columns([rename.get(name, name) for name in table.column_names])
            pq.write_table(renamed.replace_schema_metadata(table.schema.metadata), observations)
        locations.rename(directory / "laos_locations.parquet")
        return observations.rename(directory / "laos_observations.parquet")

    return write


@pytest.fixture
def nicaragua_path(data_path):
    return (data_path / "nicaragua_weekly_data").with_suffix(".csv")


@pytest.fixture()
def weekly_full_data(nicaragua_path):
    file_name = nicaragua_path
    return DataSet.from_pandas(pd.read_csv(file_name), FullData)


@pytest.fixture
def dumped_weekly_data_paths(weekly_full_data, tmp_path):
    train, tests = train_test_generator(weekly_full_data, prediction_length=12)
    training_path = tmp_path / "training_data.csv"
    train.to_csv(training_path)
    historic, masked, _ = next(iter(tests))
    historic_path = tmp_path / "historic_data.csv"
    historic.to_csv(historic_path)
    future_path = tmp_path / "future_data.csv"
    masked.to_csv(future_path)
    return training_path, historic_path, future_path


@pytest.fixture
def csv_with_sibling_geojson_id_in_properties(tmp_path):
    """CSV path whose sibling .geojson stores feature id under properties.id
    (no top-level id). Exercises the DataSet.from_csv autodiscovery path."""
    csv_path = tmp_path / "data.csv"
    pd.DataFrame(
        {
            "time_period": ["2020-01", "2020-02", "2020-01", "2020-02"],
            "location": ["A", "A", "B", "B"],
            "disease_cases": [1, 2, 3, 4],
        }
    ).to_csv(csv_path, index=False)
    (tmp_path / "data.geojson").write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"id": "A"},
                        "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]},
                    },
                    {
                        "type": "Feature",
                        "properties": {"id": "B"},
                        "geometry": {"type": "Polygon", "coordinates": [[[1, 0], [2, 0], [2, 1], [1, 1], [1, 0]]]},
                    },
                ],
            }
        )
    )
    return csv_path


@pytest.fixture
def request_json(data_path):
    return open(data_path / "v1_api/request.json", "r").read()


@pytest.fixture
def big_request_json(data_path):
    filepath = data_path / "anonymous_chap_request.json"
    assert os.path.exists(filepath)
    if not os.path.exists(filepath):
        pytest.skip()
    with open(filepath, "r") as f:
        return f.read()


@pytest.fixture
def dataset_create(big_request_json):
    data = RequestV1.model_validate_json(big_request_json)
    return DatasetCreate(
        name="test",
        type="evaluation",
        geojson=data.orgUnitsGeoJson,
        observations=[
            ObservationBase(
                feature_name=f.featureId if f.featureId != "diseases" else "disease_cases",
                period=d.pe,
                org_unit=d.ou,
                value=d.value,
            )
            for f in data.features
            for d in f.data
        ],
    )


@pytest.fixture()
def example_polygons(data_path):
    return Polygons.from_file(data_path / "example_polygons.geojson").data


@pytest.fixture
def make_prediction_request(dataset_create):
    return MakePredictionRequest(model_id="naive_model", meta_data={"test": "test2"}, **dataset_create.model_dump())


# @pytest.fixture
# def celery_app():
#     app = Celery(
#         broker="memory://",
#         backend="cache+memory://",
#         include=['chap_core.rest_api.celery_tasks']
#     )
#     #app.conf.task_always_eager = True  # Run tasks synchronously
#     #app.conf.result_backend = "cache+memory://"
#     app.conf.update(
#         task_always_eager=True,
#         task_eager_propagates=True,
#         task_serializer="pickle",
#         accept_content=["pickle"],  # Allow pickle serialization
#         result_serializer="pickle",
#     )
#     return app


@pytest.fixture(scope="session")
def database_url():
    # Use target directory for test database
    project_root = Path(__file__).parent.parent
    db_dir = project_root / "target"
    db_dir.mkdir(exist_ok=True)
    # One file per xdist worker so parallel processes do not drop each other's tables
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    name = f"test_{worker}.db" if worker else "test.db"
    return f"sqlite:///{db_dir}/{name}"


@pytest.fixture(scope="session")
def clean_engine(database_url):
    # TODO: rename clean_engine_with_models?
    # TODO: maybe use the on_startup function instead of manually setting up things?
    engine = create_engine(database_url, connect_args={"check_same_thread": False})
    SQLModel.metadata.drop_all(engine)
    SQLModel.metadata.create_all(engine)
    from sqlmodel import Session

    from chap_core.database.model_template_seed import seed_configured_models_from_config_dir

    with Session(engine) as session:
        seed_configured_models_from_config_dir(session, skip_chapkit_models=True)
    return engine


@pytest.fixture
def engine():
    from sqlalchemy import event

    eng = create_engine("sqlite://")

    @event.listens_for(eng, "connect")
    def _enable_fk(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    SQLModel.metadata.create_all(eng)
    return eng


@pytest.fixture(scope="module")
def postgres_container():
    """A PostgreSQL testcontainer, for code paths that only run on Postgres. Skips without Docker."""
    try:
        from testcontainers.postgres import PostgresContainer
    except ImportError:
        pytest.skip("testcontainers[postgres] not installed")
    try:
        container = PostgresContainer("postgres:17-alpine")
        container.start()
    except Exception as e:
        pytest.skip(f"Docker not available: {e}")
    yield container
    container.stop()


@pytest.fixture(scope="module")
def postgres_engine(postgres_container):
    """An engine on an empty Postgres database with the current schema."""
    eng = create_engine(postgres_container.get_connection_url())
    SQLModel.metadata.create_all(eng)
    yield eng
    eng.dispose()


@pytest.fixture
def file_engine(tmp_path):
    """A file-backed SQLite engine, so separate sessions get separate connections (e.g. to simulate concurrent runs)."""
    eng = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    SQLModel.metadata.create_all(eng)
    return eng


@pytest.fixture
def test_config():
    return WorkerConfig(is_test=True)


@pytest.fixture
def make_test_df():
    """Factory for minimal CHAP-compatible DataFrames.

    Returns a callable _make(locations, periods, extra_col_val=1.0) that
    produces a DataFrame with columns: location, time_period, rainfall,
    disease_cases.
    """

    def _make(locations, periods, extra_col_val=1.0):
        rows = [
            {"location": loc, "time_period": p, "rainfall": extra_col_val, "disease_cases": 0.0}
            for loc in locations
            for p in periods
        ]
        return pd.DataFrame(rows)

    return _make


@pytest.fixture
def make_row_df():
    """Factory for DataFrames with explicit per-row values.

    Returns a callable _make(rows, columns=(...)) that builds a DataFrame from a list of row
    tuples, one tuple per row, in the given column order.
    """

    def _make(rows, columns=("location", "time_period", "rainfall")):
        return pd.DataFrame(rows, columns=list(columns))

    return _make


@pytest.fixture
def level_response_actions():
    return {
        "level_1": "Review surveillance data.\nCheck reporting completeness.",
        "level_2": "Notify the response team and investigate.",
    }


@pytest.fixture
def signal_prediction():
    """Stored forecast with two years of 10/20 cases: median 15 for each month."""
    import datetime

    from sqlalchemy import event
    from sqlmodel import Session

    from chap_core.assessment.thresholds.params import PercentileParams
    from chap_core.database.signal_tables import SignalLevel, SignalPolicy
    from chap_core.database.database import SessionWrapper
    from chap_core.database.model_template_seed import seed_builtin_models
    from chap_core.database.dataset_tables import DataSet, Observation
    from chap_core.database.model_templates_and_config_tables import ConfiguredModelDB, ModelTemplateDB
    from chap_core.database.tables import (
        Backtest,
        BacktestSpecification,
        Prediction,
        PredictionSamplesEntry,
        PredictionSetup,
    )

    engine = create_engine("sqlite://")

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, _record):
        connection.execute("PRAGMA foreign_keys=ON")

    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        template = ModelTemplateDB(name="signal-model", version="1")
        dataset = DataSet(
            name="signal-history",
            covariates=["disease_cases"],
            observations=[
                Observation(period=f"{year}-{month:02d}", org_unit=location, value=value, feature_name="disease_cases")
                for location in ["A", "B"]
                for year, value in [(2022, 10.0), (2023, 20.0)]
                for month in range(1, 13)
            ],
        )
        policy = SignalPolicy(
            name="signal-policy",
            levels=[
                SignalLevel(
                    name="level_1",
                    output_code="1",
                    threshold_params=PercentileParams(type="percentile", quantile=0.5),
                    alarm_threshold=0.5,
                ),
                SignalLevel(
                    name="level_2",
                    output_code="2",
                    threshold_params=PercentileParams(type="percentile", quantile=1.0),
                    alarm_threshold=0.75,
                ),
            ],
        )
        session.add_all([template, dataset, policy])
        session.flush()
        model = ConfiguredModelDB(name="signal-model", model_template_id=template.id)
        session.add(model)
        session.flush()
        backtest = Backtest(
            dataset_id=dataset.id,
            model_id=model.name,
            model_db_id=model.id,
            specification=BacktestSpecification(dataset_id=dataset.id),
        )
        session.add(backtest)
        session.flush()
        setup = PredictionSetup(
            name="signal-setup", backtest_id=backtest.id, configured_model_id=model.id, signal_policy=policy
        )
        prediction = Prediction(
            dataset_id=dataset.id,
            model_id=model.name,
            model_db_id=model.id,
            prediction_setup=setup,
            signal_policy_id=policy.id,
            n_periods=2,
            name="signal-prediction",
            created=datetime.datetime.now(),
            forecasts=[
                PredictionSamplesEntry(org_unit="A", period="2024-01", values=[15.0, 16.0]),
                PredictionSamplesEntry(org_unit="A", period="2024-02", values=[21.0, 21.0]),
                PredictionSamplesEntry(org_unit="B", period="2024-01", values=[0.0, 15.0]),
            ],
        )
        session.add(prediction)
        session.commit()
        move_all(session)
        # Setup runs also forecast with the default baseline model.
        seed_builtin_models(SessionWrapper(session=session))
        yield session, prediction
    engine.dispose()


@pytest.fixture
def french_catalog(tmp_path, monkeypatch):
    from babel.messages.catalog import Catalog
    from babel.messages.pofile import write_po

    from chap_core import i18n

    messages = {
        "Sensitivity": "Sensibilité",
        "Share of outbreaks that were signaled: TP / (TP + FN).": "Part des épidémies ayant déclenché une alerte : TP / (TP + FN).",
        "Global median": "Médiane globale",
        "Baseline that uses all observed values for the same location as forecast samples for every period, without smoothing or model fitting.": "Modèle de référence utilisant les observations du même lieu, sans ajustement.",
        "Evaluation Plot": "Graphique d'évaluation",
        "Seasonality Comparison Plot": "Comparaison de la saisonnalité",
        "Horizon Plot": "Graphique par horizon",
        "Shows truth vs predictions over time with uncertainty bands and historical context.": "Compare les observations et les prévisions avec leurs intervalles d'incertitude.",
        "Backtest Forecasts with Observations": "Prévisions rétrospectives et observations",
        "CRPS Normalized": "CRPS normalisé",
        "Forecast periods": "Périodes de prévision",
        "overall": "ensemble",
        "Mean Absolute Error - measures average absolute prediction error": "Erreur absolue moyenne - mesure l'erreur absolue moyenne des prévisions",
        "Relative improvement over the reference: 0.2 means 20% better, -0.5 means 50% worse.": "Amélioration relative par rapport à la référence : 0,2 signifie 20 % de mieux, -0,5 signifie 50 % de moins.",
    }
    catalog = Catalog(locale="fr")
    for source, translated in messages.items():
        catalog.add(source, translated)
    catalog.add("RMSE", "Unreviewed translation", flags=["fuzzy"])
    catalog.add("hz {hz}", "hz {horizon}")
    with (tmp_path / "fr.po").open("wb") as output:
        write_po(output, catalog)
    monkeypatch.setattr(i18n, "LOCALES_DIR", tmp_path)
    i18n.load_translations.cache_clear()
    yield messages
    i18n.load_translations.cache_clear()


@pytest.fixture
def legacy_signal_database(engine, signal_prediction):
    """A pre-rename PostgreSQL database with all release states and linked forecasts."""
    from alembic import command
    from alembic.config import Config
    import sqlalchemy as sa

    from chap_core.database.signal_tables import Signal, SignalReleaseStatus

    source, prediction = signal_prediction
    policy = prediction.signal_policy
    # These are user-defined names in old deployments and must not be rewritten.
    policy.levels = [
        level.model_copy(update={"name": name})
        for level, name in zip(policy.levels, ["monitor", "action"], strict=True)
    ]
    source.add(policy)
    for forecast, status in zip(prediction.forecasts, SignalReleaseStatus, strict=True):
        source.add(
            Signal(
                signal_policy_id=policy.id,
                prediction_id=prediction.id,
                org_unit=forecast.org_unit,
                time_period=forecast.period,
                level=policy.levels[-1].name,
                created=prediction.created,
                release_status=status,
                reviewed_by=None if status is SignalReleaseStatus.PENDING else "reviewer",
                reviewed_at=None if status is SignalReleaseStatus.PENDING else prediction.created,
            )
        )
    source.commit()

    with engine.begin() as conn:
        conn.execute(sa.text("DROP SCHEMA public CASCADE"))
        conn.execute(sa.text("CREATE SCHEMA public"))
    SQLModel.metadata.create_all(engine)
    with engine.begin() as conn:
        for table in SQLModel.metadata.sorted_tables:
            rows = source.execute(sa.select(table)).mappings().all()
            if rows:
                conn.execute(table.insert(), [dict(row) for row in rows])
    tables = [SQLModel.metadata.tables[name] for name in ("signal", "signalpolicy", "prediction", "predictionsetup")]
    with engine.connect() as conn:
        expected = {
            table.name: conn.execute(sa.select(table).order_by(table.c.id)).mappings().all() for table in tables
        }
    cfg = Config(str(Path(__file__).parent.parent / "alembic.ini"))
    cfg.attributes["connection"] = engine
    command.stamp(cfg, "head")
    # The dataset only comes along for the ride, and the move to files refuses a downgrade while one is stored.
    with engine.begin() as conn:
        conn.execute(sa.text("UPDATE dataset SET storage_path = NULL"))
    command.downgrade(cfg, "c7d8e9f0a1b2")
    return cfg, tables, expected

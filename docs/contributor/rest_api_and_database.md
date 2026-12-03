# REST API and database architecture

This guide explains how the CHAP Core REST API and database layers are structured,
how they connect, and how to work with them. It is aimed at developers who are new
to the codebase.

## High-level overview

```mermaid
flowchart TB
    App["FastAPI app<br/>rest_api/app.py"]
    Common["common_routes<br/>health, system info"]
    V1["/v1 router"]
    V2["/v2 router"]

    Crud["crud.py<br/>/v1/crud"]
    Analytics["analytics.py<br/>/v1/analytics"]
    Jobs["jobs.py<br/>/v1/jobs"]
    Viz["visualization.py<br/>/v1/visualization"]
    Settings["settings.py<br/>/v1/settings"]
    Services["services.py<br/>chapkit registry<br/>/v2/services"]

    App --> Common
    App --> V1
    App --> V2
    V1 --> Crud
    V1 --> Analytics
    V1 --> Jobs
    V1 --> Viz
    V1 --> Settings
    V2 --> Services
```

The application is a **FastAPI** server defined in `rest_api/app.py`.
It mounts three groups of routes:

- **Common routes** (`common_routes.py`) -- health check and system info at the root level.
- **v1** (`rest_api/v1/`) -- the main API used by the Modeling App frontend.
- **v2** (`rest_api/v2/`) -- the service registry for chapkit model services.

Long-running operations (backtests, predictions, dataset imports) are executed
asynchronously via **Celery** with a **Redis** broker. The REST endpoints return a
job ID that clients poll via the `/v1/jobs` endpoints.

Persistent data is stored in **PostgreSQL** using **SQLModel** (which builds on
SQLAlchemy and Pydantic).


## Infrastructure components

| Component   | Role                                       | Config env var        |
|-------------|--------------------------------------------|-----------------------|
| PostgreSQL  | Persistent storage for all domain data     | `CHAP_DATABASE_URL`   |
| Redis       | Celery broker/backend + v2 service registry| `CELERY_BROKER`       |
| Celery      | Async task execution                       | (uses Redis URL)      |


## The v1 API

The v1 router (`rest_api/v1/rest_api.py`) includes five sub-routers:

### crud.py (`/v1/crud/...`)

Standard CRUD endpoints for the core domain objects:

- **Backtests** -- list (filterable by `specificationId` and `datasetId`), get, create, update, delete evaluations.
- **Backtest specifications** -- list the evaluation setups backtests ran under, filterable by dataset and every `BacktestParams` field, and get one with every backtest under it (the benchmark leaderboard).
- **Predictions** -- list, get, delete predictions.
- **Datasets** -- list, get, create (JSON or CSV), export as CSV/DataFrame, delete.
- **Model templates** -- list all templates (also triggers chapkit sync).
- **Configured models** -- list, create, soft-delete configured models.
- **Debug** -- create and get debug entries.

Creating a backtest (`POST /v1/analytics/create-backtest`) queues a Celery job and returns a
`JobResponse` with the task ID. The actual work happens in `db_worker_functions.py`,
executed by the Celery worker.

### analytics.py (`/v1/analytics/...`)

Higher-level endpoints used by the Modeling App:

- `POST /make-dataset` -- validate, harmonize and import a dataset. Supports a `dryRun` query param for validation only.
- `POST /create-backtest` -- create a backtest from an existing dataset.
- `POST /create-backtests` -- run several configured models on an existing dataset under one specification; returns the specification id and one job id per model.
- `POST /create-backtest-with-data/` -- deprecated. Validate data, create dataset, then run backtest; kept for older clients. Use `make-dataset` then `create-backtests` instead. Supports a `dryRun` query param for validation only.
- `POST /make-prediction` -- validate data and run a prediction.
- `GET /evaluation-entry` -- return quantile-based forecast data for a backtest.
- `GET /prediction-entry/{id}` -- return quantile-based forecast data for a prediction.
- `GET /actualCases/{id}` -- return observed disease cases for a backtest's dataset.
- `GET /compatible-backtests/{id}` -- find backtests compatible for comparison.
- `GET /backtest-overlap/{id1}/{id2}` -- find overlapping org units and periods.
- `GET /data-sources` -- return the list of available climate data sources.
- `GET /covariate-names` -- suggest covariate names (standard names plus what live model templates require).

### jobs.py (`/v1/jobs/...`)

Monitor and manage async Celery jobs:

- `GET /v1/jobs` -- list all jobs, with optional filters for IDs, status, and type.
- `GET /v1/jobs/{id}` -- get one job, including its status (PENDING, STARTED, SUCCESS, FAILURE, REVOKED).
- `DELETE /v1/jobs/{id}` -- delete a completed job's metadata.
- `POST /v1/jobs/{id}/cancel` -- cancel a running job.
- `GET /v1/jobs/{id}/logs` -- get the tail of a job's complete log.
- `GET /v1/jobs/{id}/database_result` -- get the database ID produced by a completed job.
- `GET /v1/jobs/{id}/prediction_result` -- get prediction results.
- `GET /v1/jobs/{id}/evaluation_result` -- get evaluation results.

### visualization.py (`/v1/visualization/...`)

Generates plots and metrics charts from backtest results.

### settings.py (`/v1/settings`)

`GET /v1/settings` reads the installation-wide defaults; `PUT /v1/settings` replaces
the complete record. The `backendsettings` table holds only the values an admin
changed; reads layer them over the code defaults, so a release that changes a default
reaches every installation that has not overridden it. Routers access the settings
through `SettingsManager` (`database/settings.py`):

- `metricSortOrder`: metric ids in display and ranking order. Metrics omitted from
  this list are appended in their default order.
- `selectedMetrics`: the subset shown by default, returned in `metricSortOrder` order.
- `defaultBaselineModel`: the built-in baseline's name, initially `seasonal_shift_persistence`.
  A name follows new model versions without changing the settings.
- `weeklyBacktestParams` and `monthlyBacktestParams`: the `BacktestParams` fields.
  Initially both use 7 splits, one training run and `climatology` for future weather.
  Weekly data forecasts 12 periods with stride 4; monthly data forecasts 3 with stride 1.

`DEFAULT_METRIC_ORDER` in `database/settings.py` sets the default order. The first six,
selected by default, are CRPS (log1p), Winkler 25–75 (log1p), MAE, RMSE, MAPE and
Coverage 10–90. Reads drop metric ids that no longer exist and fall back to
`seasonal_shift_persistence` for a missing baseline, so renaming either never breaks the API. A record
that is invalid for any other reason is logged and replaced by the defaults. The
leaderboard and metric catalogue return every metric in the saved order with `sortOrder` and
`isSelected`. The leaderboard also returns `defaultBaselineModel` so clients can
choose that baseline's comparison values. Its backtest rows remain newest first;
the frontend uses the selected metrics in order to rank them, respecting each
metric's direction or target.

`GET /v1/analytics/backtest-parameters?periodType=week` (or `month`, the default)
returns the saved parameter defaults with their existing display metadata. All
three backtest creation endpoints resolve omitted parameters against the dataset's
period type before validating and queueing the work. Explicit parameters override
the saved defaults, and existing specifications are unchanged. Standalone CLI
runs continue to use `BacktestParams` defaults without a database.


## The v2 API

The v2 API currently only contains the **service registry** for chapkit model services.

### Service lifecycle

1. A chapkit container starts and calls `POST /v2/services/$register` with its URL and model info.
2. The orchestrator stores the registration in Redis with a TTL (default 30 seconds).
3. The chapkit container sends periodic `PUT /v2/services/{id}/$ping` requests to stay registered.
4. If pings stop, Redis automatically expires the registration.

The registration endpoint also eagerly stores the service's model template (from its own
info and config schema) if no template is stored under its version yet, and reports a
revision mismatch in its response. Registration creates no configured models: the reviewed
configurations come from the marketplace entry through `chap-admin install`.

### Authentication

Registration and ping endpoints require a service key via the `verify_service_key`
dependency.


## Database layer

### Engine and session setup

The database engine is created at module import time in `database/database.py`.
It reads `CHAP_DATABASE_URL` from the environment and retries connections up to 30
times (to handle container startup ordering in Docker Compose).

If the environment variable is not set, the engine is `None` and database operations
will not work. This is intentional -- CLI commands that don't need the database can
still import the module.

### Session management

There are two session patterns used in the codebase:

1. **FastAPI dependency injection** -- `get_session()` in `dependencies.py` yields a
   plain `sqlmodel.Session`. Used by most REST endpoints.

2. **SessionWrapper** -- a context manager that wraps a `Session` and adds higher-level
   data access methods (model templates, configured models, backtests, predictions, etc.).
   Used by the Celery worker (`celery_run_with_session`) and by some REST endpoints that
   need complex operations. Dataset reads/writes are not here -- use
   `DataSetManager(session)` (`database/dataset_manager.py`) for those.

### Database tables

All table models inherit from `DBModel` (defined in `base_tables.py`), which extends
`SQLModel` with automatic **camelCase aliasing** via Pydantic's `alias_generator`.
This means snake_case field names in Python are automatically converted to camelCase
in JSON API responses.

A class becomes a database table when it has `table=True` in its class definition.

The tables are spread across several files:

| File | Tables | Purpose |
|------|--------|---------|
| `base_tables.py` | `DBModel` (base) | Base class with camelCase config |
| `dataset_tables.py` | `DataSet`, `Observation` | Imported health/climate datasets |
| `tables.py` | `Backtest`, `Prediction`, `BacktestForecast`, `PredictionSamplesEntry`, `BacktestMetric` | Evaluation and prediction results |
| `model_templates_and_config_tables.py` | `ModelTemplateDB`, `ConfiguredModelDB` | Model definitions and configurations |
| `model_spec_tables.py` | `ModelSpecRead` | Read model for backwards-compatible API responses |

### Key relationships

```mermaid
erDiagram
    ModelTemplateDB ||--o{ ConfiguredModelDB : configurations
    DataSet ||--o{ Observation : observations
    DataSet ||--o{ Backtest : backtests
    DataSet ||--o{ Prediction : predictions
    ConfiguredModelDB ||--o{ Backtest : runs
    ConfiguredModelDB ||--o{ Prediction : runs
    Backtest ||--o{ BacktestForecast : forecasts
    Backtest ||--o{ BacktestMetric : metrics
    Prediction ||--o{ PredictionSamplesEntry : samples
```

### Read models and response types

The codebase uses a pattern where table models have companion "read" classes for API
responses. For example:

- `Backtest` (table) -> `BacktestRead` (API response, includes nested dataset/model info)
- `Prediction` (table) -> `PredictionInfo` (API response)
- `DataSet` (table) -> `DataSetInfo` (list response), `DataSetWithObservations` (detail response)

These read models are defined near their table models and often use inheritance.
The `DBModel.get_read_class()` and `get_create_class()` methods can auto-generate
simple read/create variants, but most models define their read classes explicitly.

### Database migrations

The system uses a hybrid migration approach:

1. **Generic migration** (`_run_generic_migration`) -- scans SQLModel metadata for
   missing columns and adds them with appropriate defaults. Handles simple schema
   evolution automatically.
2. **Alembic** (`_run_alembic_migrations`) -- runs standard Alembic migrations for
   more complex schema changes. Config is in `alembic.ini` at the project root.

Both run during `create_db_and_tables()`, which is called at application startup.

### Model seeding

After migrations, `seed_configured_models_from_config_dir()` seeds the database with
model templates and configured models from YAML config files.


## Async job processing (Celery)

### How it works

1. A REST endpoint calls `worker.queue_db(func, *args, **kwargs)` on a `CeleryPool`.
2. This sends the function's registered name and its arguments as JSON to the Redis
   broker via `celery_run_with_session.delay()`. Pydantic arguments are sent as dicts.
3. The Celery worker picks up the task, looks the function up by name, rebuilds the
   pydantic arguments from its type hints, creates a `SessionWrapper` with a fresh DB
   engine, and calls the function with the session injected.

Celery accepts JSON only, never pickle, so a message on the broker can call nothing
but a registered job function. To queue a new function, decorate it with
`@job_function` from `chap_core/rest_api/job_registry.py`, in a module listed in the
Celery app's `imports` setting (`celery_tasks.py`), so the worker registers it at
startup. Queuing an unregistered function raises `ValueError`.
4. Job metadata (status, timestamps, results) is stored in Redis hashes (`job_meta:{task_id}`).

### TrackedTask

The `TrackedTask` base class (`celery_tasks.py`) adds:

- Per-task **log files** (both debug and user-facing status logs).
- **Redis metadata** updates on task start, success, and failure.
- Traceback capture on failure.

### Job types

The `JobType` enum defines the canonical job types:

- `EVALUATION_LEGACY` ("create_backtest") -- backtest from existing dataset
- `EVALUATION` ("create_backtest_from_data") -- backtest with inline data
- `PREDICTION` ("create_prediction") -- prediction
- `DATASET` ("create_dataset") -- dataset import
- `BASELINE` ("run_baseline") -- a baseline model run on a backtest specification, queued by CHAP itself

These string values are the contract with the Modeling App frontend.

### Worker functions

The actual business logic for async jobs lives in `db_worker_functions.py`. These
functions receive a `SessionWrapper` (injected by `celery_run_with_session`) and
perform the database operations.


## Chapkit service integration

Chapkit is an external model service framework. The integration works as follows:

1. `chap-admin install` writes the service into the deployment's Compose overlay and
   starts it.
2. Chapkit containers register via `POST /v2/services/$register`.
3. The `Orchestrator` stores registrations in Redis with TTL-based expiration.
4. Once the service is registered with the pinned commit, `chap-admin install` stores
   its template through `POST /v1/crud/model-templates/from-service` (from the service's
   info and config schema) and adds the marketplace entry's verified configurations
   through `POST /v1/crud/configured-models`. It also passes the entry's `role`, so a
   model flagged `role: comparison` in the marketplace is stored as a comparison model.
   The entry's `benchmarking` flag is passed the same way. Chap stores and returns it for
   the benchmarking server, which runs only models that opt in; nothing in Chap acts on it.
5. When `GET /v1/crud/model-templates` is called, `_sync_live_chapkit_services()`
   queries the orchestrator, stores a template for every registered service that has
   none under its version yet, and reports each stored template's `health_status`. It
   creates no configured models, and a new version it discovers is listed once it has one.
6. `chap-admin uninstall` archives the template and its configured models through
   `DELETE /v1/crud/model-templates/{id}`; nothing is archived because a service went away.
7. When running a backtest or prediction with a chapkit model, `SessionWrapper.get_configured_model_with_code()` resolves the live service URL from the
   orchestrator (Redis) and falls back to the stored `source_url` if the service has not
   registered.


## camelCase conversion

All `DBModel` subclasses use `alias_generator=to_camel` via Pydantic's `ConfigDict`.
This means:

- Python code uses `snake_case` field names.
- JSON serialization uses `camelCase` (because `response_model_by_alias=True` on endpoints).
- API consumers receive camelCase. Path/query parameters that correspond to camelCase
  fields use explicit `alias="camelCase"` annotations in endpoint signatures.

The crud router uses a `router_get = partial(router.get, response_model_by_alias=True)`
shortcut to apply this to all GET endpoints.


## How to add a new endpoint

1. Decide which router it belongs to (crud, analytics, visualization, jobs).
2. Define Pydantic request/response models. Extend `DBModel` if you want camelCase
   aliases.
3. Add the endpoint function to the appropriate router file.
4. If the operation is long-running, queue it as a Celery task via `worker.queue_db()`
   and return a `JobResponse`.
5. For new database operations, add methods to the relevant manager
   (`DataSetManager` for datasets, or a new `DbManager` subclass following
   `database/manager.py`), to `SessionWrapper`, or work with the `Session`
   directly in the endpoint.


## How to add a new database table

1. Define the table model in the appropriate file under `database/`, inheriting from
   `DBModel` with `table=True`.
2. Define relationships using SQLModel's `Relationship()`.
3. Optionally define companion read/create models for the API.
4. The generic migration system will automatically add the new table on startup.
   For column additions to existing tables, it also handles those. For more complex
   changes (renaming, type changes), create an Alembic migration.


## File reference

| File | Description |
|------|-------------|
| `rest_api/app.py` | FastAPI app, CORS, global exception handler, router mounting |
| `rest_api/common_routes.py` | `/health`, `/system/info` endpoints |
| `rest_api/v1/rest_api.py` | v1 router aggregation |
| `rest_api/v1/routers/crud.py` | CRUD endpoints + chapkit sync logic |
| `rest_api/v1/routers/analytics.py` | Dataset/backtest/prediction creation endpoints |
| `rest_api/v1/routers/visualization.py` | Plot and chart generation |
| `rest_api/v1/routers/dependencies.py` | FastAPI dependency injection (session, settings) |
| `rest_api/v1/jobs.py` | Job monitoring and management endpoints |
| `rest_api/v2/routers/services.py` | Chapkit service registration/discovery |
| `rest_api/v2/dependencies.py` | v2 dependency injection (orchestrator, Redis) |
| `rest_api/services/orchestrator.py` | Redis-backed service registry |
| `rest_api/services/schemas.py` | Pydantic schemas for service registration |
| `rest_api/celery_tasks.py` | Celery app, TrackedTask, CeleryPool, job metadata |
| `rest_api/data_models.py` | Shared Pydantic request/response models |
| `rest_api/db_worker_functions.py` | Business logic for async Celery jobs |
| `rest_api/worker_functions.py` | `WorkerConfig`, the worker settings injected into job functions |
| `database/database.py` | Engine creation, SessionWrapper, migrations |
| `database/manager.py` | `DbManager[ModelT]` generic data-access base |
| `database/dataset_manager.py` | `DataSetManager` dataset reads/writes + filtering |
| `database/base_tables.py` | DBModel base class with camelCase config |
| `database/tables.py` | Backtest, Prediction, forecast tables |
| `database/dataset_tables.py` | DataSet, Observation tables |
| `database/model_templates_and_config_tables.py` | ModelTemplateDB, ConfiguredModelDB |
| `database/model_spec_tables.py` | ModelSpecRead (backwards-compatible read model) |

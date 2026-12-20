import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, TypeVar, cast
from urllib.parse import urlsplit

import celery
from celery import Celery, Task, shared_task, signals
from celery.exceptions import WorkerLostError
from celery.result import AsyncResult
from celery.utils.log import get_task_logger
from pydantic import BaseModel, Field
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from ..auth.context import current_principal_id, principal_scope
from ..database.database import SessionWrapper, wait_for_migrated_database
from ..log_config import CHAP_LOGS_DIR, get_status_logger
from ..settings import get_settings, load_dotenv_file
from ..util import load_redis
from .job_registry import job_function, job_name_for, json_args, json_kwargs, resolve_job
from .worker_folders import check_worker_folders

ReturnType = TypeVar("ReturnType")


class JobType(StrEnum):
    """Canonical job type strings surfaced to the UI and the /v1/jobs filter.

    Values are the public contract with the modeling app frontend (see
    `apps/modeling-app/src/hooks/useJobs.ts:JOB_TYPES`). The string values
    look legacy/verbose because they match the FE's existing keys. Do not
    rename the values in isolation -- coordinate a synchronized release
    with the frontend before changing them. Rename the enum members
    freely; only the string values are load-bearing.
    """

    EVALUATION_LEGACY = "create_backtest"  # /v1/analytics/create-backtest
    EVALUATION = "create_backtest_from_data"  # /v1/analytics/create-backtest-with-data/
    PREDICTION = "create_prediction"  # /v1/analytics/make-prediction
    DATASET = "create_dataset"  # /v1/analytics/make-dataset
    BASELINE = "run_baseline"  # queued by chap_core.rest_api.baseline_runs, not by a request


# We use get_task_logger to ensure we get the Celery-friendly logger
# but you could also just use logging.getLogger(__name__) if you prefer.
logger = get_task_logger(__name__)
logger.setLevel(logging.INFO)


JOB_ERROR_MAX_CHARS = 1000


# Send database url in function queue call. Have a dict in module of database url to engines. Look up engine in dict
class JobDescription(BaseModel):
    """Public job metadata surfaced by the `/v1/jobs` endpoints — what the UI shows in a job list."""

    id: str = Field(description="Identifier of the job (matches the underlying Celery task id).")
    type: str = Field(
        description="Canonical job-type string from `JobType` (e.g. `create_backtest`, `create_prediction`)."
    )
    name: str = Field(description="Human-friendly name for the job, set by the caller at enqueue time.")
    status: str = Field(description="Current job status (`PENDING`, `STARTED`, `SUCCESS`, `FAILURE`, ...).")
    start_time: str | None = Field(description="ISO timestamp when the job started running; `None` while still queued.")
    end_time: str | None = Field(description="ISO timestamp when the job completed; `None` while still running.")
    result: str | None = Field(description="Result blob produced by the job (JSON string); `None` unless it succeeded.")
    error: str | None = Field(
        default=None,
        description=f"Why the job failed: the exception message, cut to {JOB_ERROR_MAX_CHARS} characters. "
        "`None` unless it failed. `GET /v1/jobs/{id}/logs` has the full traceback.",
    )
    prediction_setup_id: int | None = Field(
        default=None, description="`PredictionSetup.id` this job belongs to, when applicable."
    )
    created_by: str | None = Field(
        default=None, description="The principal that started the job; empty while authentication is off."
    )

    model_id: int | None = Field(default=None, description="Configured model primary key captured at enqueue time.")
    model_version: str | None = Field(default=None, description="Model template version captured at enqueue time.")
    dataset_id: int | None = Field(
        default=None, description="Input dataset primary key; None when the job creates its dataset."
    )
    parameters: dict[str, Any] = Field(default_factory=dict, description="Run parameters, including defaults.")


def read_environment_variables():
    load_dotenv_file()
    return get_settings().celery_broker


def broker_host(url: str) -> str:
    """Return host:port of a broker URL, leaving out credentials so it is safe to log."""
    parts = urlsplit(url)
    try:
        port = parts.port
    except ValueError:
        # Not a plain integer port, e.g. kombu's ";"-separated failover URLs. This runs at import, so never raise.
        port = None
    return f"{parts.hostname}:{port}" if port else str(parts.hostname)


# Setup celery
url = read_environment_variables()
logger.info(f"Connecting to Celery broker at {broker_host(url)}")
app = Celery("worker", broker=url, backend=url)
app.conf.update(
    # JSON only: a pickled message would let anyone who can write to the broker run code on the worker.
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    result_accept_content=["json"],
    # Modules defining @job_function, imported by the worker so the registry is full before it takes a task.
    imports=["chap_core.rest_api.db_worker_functions", "chap_core.rest_api.baseline_runs"],
    # Enables tracking of job lifecycle
    task_track_started=True,
    task_send_sent_event=True,
    worker_send_task_events=True,
    # A prefork child keeps the memory its first job allocated (about 240 MiB) for as long as it lives,
    # so replace it after every job. Jobs run for minutes, so the fork is cheap by comparison.
    worker_max_tasks_per_child=1,
)


# Setup Redis connection (for job metadata)
r = load_redis(db=2, decode_responses=True)

# The per-task log grows for as long as the job runs and the frontend polls it
# repeatedly, so the logs endpoint only ever returns this much of it.
LOG_TAIL_BYTES = 256 * 1024


# logger.warning("No database URL set")
# This is hacky, but defaults to using the test database. Should be synched with what is setup in conftest
# engine = create_engine("sqlite:///test.db", connect_args={"check_same_thread": False})


class TrackedTask(Task):
    def __call__(self, *args, **kwargs):
        # Extract the current task id
        task_id = self.request.id

        # Ensure logs directory exists
        CHAP_LOGS_DIR.mkdir(parents=True, exist_ok=True)

        # Create the per-task log file handler. It captures everything the worker and the
        # libraries it calls log, and is what GET /v1/jobs/{id}/logs serves.
        debug_file_handler = logging.FileHandler(CHAP_LOGS_DIR / f"task_{task_id}.debug.txt")
        debug_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        debug_file_handler.setFormatter(debug_formatter)

        # Remember old handlers so we can restore them later.
        # Note: We use handler replacement rather than a dedicated child logger because
        # log calls throughout the codebase use this module's logger directly. The
        # try/finally pattern ensures handlers are always restored even if the task fails.
        # The loggers mutated here are process-global, so this relies on the prefork pool
        # running one task per process; a thread or gevent pool would mix tasks' output.
        old_handlers = logger.handlers[:]

        # Also add debug handler to the root-logger, so that logging done by other packages is also logged
        root_logger = logging.getLogger()
        old_root_handlers = root_logger.handlers[:]
        root_logger.addHandler(debug_file_handler)

        # Replace the logger handlers with our per-task debug file handler
        logger.handlers = [debug_file_handler]
        # Also add stdout handler so logs appear in container logs (docker logs) for debugging
        logger.addHandler(logging.StreamHandler())

        # The status logger does not propagate to the root logger, so it needs the
        # handler too for progress messages to be interleaved with the rest of the log.
        status_logger = get_status_logger()
        old_status_handlers = status_logger.handlers[:]
        status_logger.handlers = [debug_file_handler]
        status_logger.setLevel(logging.INFO)

        try:
            # Mark as started when the task is actually executing
            r.hset(
                f"job_meta:{task_id}",
                mapping={
                    "status": "STARTED",
                    # "start_time": datetime.now(UTC).isoformat(), # update the start time
                },
            )
            # Execute the actual task
            # The job runs as the principal that queued it, so what it creates names that principal.
            with principal_scope(self.request.get(CREATED_BY_HEADER)):
                return super().__call__(*args, **kwargs)

        finally:
            # Close the file handlers and restore old handlers after the task is done.
            # This cleanup runs even if the task raises an exception.
            debug_file_handler.close()
            logger.handlers = old_handlers
            root_logger.handlers = old_root_handlers
            status_logger.handlers = old_status_handlers

    def apply_async(self, args=None, kwargs=None, **options):
        # print('apply async', args, kwargs, options)
        kwargs = kwargs or {}
        job_name = kwargs.pop(JOB_NAME_KW, None) or "Unnamed"
        job_type = kwargs.pop(JOB_TYPE_KW, None) or "Unspecified"
        # Read (don't pop) — the worker function also needs prediction_setup_id when present.
        prediction_setup_id = kwargs.get(PREDICTION_SETUP_ID_JOB_META_KEY)
        original_request = kwargs.pop(JOB_REQUEST_KW, None)
        metadata = kwargs.pop(JOB_METADATA_KW, {})
        created_by = current_principal_id()
        if created_by is not None:
            # A header rather than a kwarg, so a worker still on older code ignores it instead of
            # passing it to the job function.
            options["headers"] = {**(options.get("headers") or {}), CREATED_BY_HEADER: created_by}
        result = super().apply_async(args=args, kwargs=kwargs, **options)

        job_meta: dict[str, str] = {
            "job_name": job_name,
            "job_type": job_type,
            "status": "PENDING",
            "start_time": datetime.now(UTC).isoformat(),
        }
        if prediction_setup_id is not None:
            job_meta[PREDICTION_SETUP_ID_JOB_META_KEY] = str(prediction_setup_id)
        if created_by is not None:
            job_meta["created_by"] = created_by

        for key, value in metadata.items():
            if value is not None:
                job_meta[key] = json.dumps(value) if isinstance(value, dict) else str(value)

        r.hset(
            f"job_meta:{result.id}",
            mapping=job_meta,
        )
        # Separate key so hgetall on job_meta stays cheap. The job is already queued, so a failed
        # write must not fail the request; the download endpoint returns 404 instead.
        if original_request is not None:
            try:
                r.set(f"job_request:{result.id}", json.dumps(original_request), ex=JOB_REQUEST_TTL_SECONDS)
            except Exception:
                logger.warning("Failed to store request body for job %s", result.id, exc_info=True)

        return result

    def on_success(self, retval, task_id, args, kwargs):
        logger.info("Task %s succeeded", task_id)
        # start = float(r.hget(f"job_meta:{task_id}", "start_time") or time.time())
        # duration = time.time() - start
        try:
            retval = json.dumps(retval)
        except TypeError:
            logger.error("RETVAL: Could not serialize return value to JSON")
            logger.error(str(retval))
            r.hset(
                f"job_meta:{task_id}",
                mapping={
                    "status": "FAILURE",
                    # "duration": duration,
                    "error": "Could not serialize return value to JSON",
                    "end_time": datetime.now(UTC).isoformat(),
                },
            )
            raise Exception("Could not serialize return value to JSON. Return value is:" + str(retval)) from None

        r.hset(
            f"job_meta:{task_id}",
            mapping={
                "status": "SUCCESS",
                # "duration": duration,
                "result": retval,
                "end_time": datetime.now(UTC).isoformat(),
            },
        )

    def on_failure(self, exc, task_id, args, kwargs, einfo):
        logger.error("Task %s failed: %s", task_id, exc)
        # start = float(r.hget(f"job_meta:{task_id}", "start_time") or time.time())
        # duration = time.time() - start

        r.hset(
            f"job_meta:{task_id}",
            mapping={
                "status": "FAILURE",
                # "duration": duration,
                # A job list shows this, so it is bounded. The traceback keeps the full text.
                "error": str(exc)[:JOB_ERROR_MAX_CHARS],
                "traceback": str(einfo.traceback),
                "end_time": datetime.now(UTC).isoformat(),
            },
        )


@signals.celeryd_init.connect
def wait_for_database_migrations(**_kwargs):
    """Take no job until the API has migrated the database, which after an upgrade includes moving datasets to files.

    Only `celery worker` sends this signal, so workers that tests start in process do not wait. It first
    stops the worker if it cannot write its folders, which is what an older compose file leaves after an
    upgrade.
    """
    check_worker_folders()
    database_url = get_settings().database_url
    if database_url:
        wait_for_migrated_database(database_url)


@signals.task_failure.connect
def record_lost_worker(sender=None, task_id=None, exception=None, **_kwargs):
    """Mark a job as failed when the worker process running it dies.

    `TrackedTask.on_failure` runs inside the worker process, so it never runs when that process is
    killed (out of memory, a signal). Celery's main worker process then reports `WorkerLostError`
    through this signal. Without this the job stays STARTED forever.
    """
    if not isinstance(exception, WorkerLostError):
        return
    key = f"job_meta:{task_id}"
    # Only a job chap tracks, and only one that has not already finished.
    if r.hget(key, "status") not in ("PENDING", "STARTED"):
        return
    r.hset(
        key,
        mapping={
            "status": "FAILURE",
            "error": (
                f"The worker process running this job was killed ({exception}). It may have run out of "
                "memory: try with less data, or ask an administrator to check the worker's memory limit."
            )[:JOB_ERROR_MAX_CHARS],
            # The job's log ends where the process died; the logs endpoint appends this to say why.
            "traceback": f"{type(exception).__name__}: {exception}",
            "end_time": datetime.now(UTC).isoformat(),
        },
    )


@shared_task(name="celery.ping")
def ping():
    return "pong"


@shared_task(name="chap.db_roundtrip")
def db_roundtrip() -> str:
    """End-to-end probe: worker-side `SELECT 1` against the DB engine.

    Dispatched by `/health/probe`. Returns "ok" if the worker can reach the
    database; raises if the worker has no engine configured (which propagates
    back via the result backend as a task failure).
    """
    from sqlalchemy import text

    from chap_core.database.database import get_engine

    engine = get_engine()

    if engine is None:
        raise RuntimeError("Worker database engine not configured")
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    return "ok"


@job_function
def add_numbers(a: int, b: int):
    logger.info(f"Adding {a} + {b}")
    return a + b


# set base to TrackedTask to enable per-task logging
@app.task(base=TrackedTask)
def celery_run(func_name: str, *args, **kwargs):
    func, args, kwargs = resolve_job(func_name, args, kwargs)
    return func(*args, **kwargs)


ENGINES_CACHE: dict[str, Engine] = {}


def worker_database_url() -> str:
    """The database the worker runs jobs against, from its own environment."""
    database_url = get_settings().database_url
    if not database_url:
        raise RuntimeError("CHAP_DATABASE_URL is not set on the worker")
    return database_url


@app.task(base=TrackedTask)
def celery_run_with_session(func_name: str, *args, **kwargs):
    # Older versions put a database URL in the message. It stays ignored: anyone who can write to the
    # broker could otherwise point the worker at a database holding a model that runs their code.
    kwargs.pop("database_url", None)
    database_url = worker_database_url()
    if database_url not in ENGINES_CACHE:
        ENGINES_CACHE[database_url] = create_engine(database_url)
    engine = ENGINES_CACHE[database_url]

    func, args, kwargs = resolve_job(func_name, args, kwargs)
    logger.info(f"Running {func_name}")
    with SessionWrapper(engine) as session:
        ret = func(*args, **kwargs | {"session": session})
        return ret


JOB_TYPE_KW = "__job_type__"
JOB_NAME_KW = "__job_name__"
JOB_METADATA_KW = "__job_metadata__"
JOB_REQUEST_KW = "__job_request__"
CREATED_BY_HEADER = "chap_created_by"
# Request bodies can be several MB of inline data, so they expire instead of living as long as job_meta.
JOB_REQUEST_TTL_SECONDS = 7 * 24 * 60 * 60
PREDICTION_SETUP_ID_JOB_META_KEY = "prediction_setup_id"


def _parse_prediction_setup_id(value: str | None) -> int | None:
    return int(value) if value is not None else None


def job_description(task_id: str, meta: dict[str, str]) -> JobDescription:
    """Build a JobDescription from a job's Redis metadata."""
    return JobDescription(
        id=task_id,
        type=meta.get("job_type", "Unspecified"),
        name=meta.get("job_name", "Unnamed"),
        status=meta["status"],
        start_time=meta.get("start_time"),
        end_time=meta.get("end_time"),
        result=meta.get("result"),
        error=meta.get("error"),
        model_id=int(meta["model_id"]) if "model_id" in meta else None,
        model_version=meta.get("model_version"),
        dataset_id=int(meta["dataset_id"]) if "dataset_id" in meta else None,
        parameters=json.loads(meta.get("parameters", "{}")),
        prediction_setup_id=_parse_prediction_setup_id(meta.get(PREDICTION_SETUP_ID_JOB_META_KEY)),
        created_by=meta.get("created_by"),
    )


class CeleryJob[ReturnType]:
    """Wrapper for a Celery Job"""

    def __init__(self, job: celery.Task, app: Celery):
        self._job = job
        self._app = app

    @property
    def _result(self) -> AsyncResult:
        return AsyncResult(self._job.id, app=self._app)

    @property
    def status(self) -> str:
        return cast("str", self._result.state)

    @property
    def result(self) -> ReturnType:
        return cast("ReturnType", self._result.result)

    @property
    def progress(self) -> float:
        return 0

    def cancel(self):
        self._result.revoke(terminate=True)

        # Update Redis metadata to reflect the cancellation
        r.hset(
            f"job_meta:{self._job.id}",
            mapping={
                "status": "REVOKED",
                "end_time": datetime.now(UTC).isoformat(),
            },
        )

    @property
    def id(self):
        return self._job.id

    @property
    def is_finished(self) -> bool:
        return self._result.state in ("SUCCESS", "FAILURE", "REVOKED")

    @property
    def exception_info(self) -> str:
        return str(self._result.traceback or "")

    def get_log_tail(self) -> tuple[str, bool]:
        """Read captured output and its truncation flag, without appending a traceback."""
        log_file = CHAP_LOGS_DIR / f"task_{self.id}.debug.txt"
        if not log_file.exists():
            return "", False
        return _read_tail(log_file, LOG_TAIL_BYTES)

    def get_logs(self) -> str:
        """Get the tail of the complete log for this job.

        Returns the last LOG_TAIL_BYTES of the per-task log file, which holds everything
        the worker and the libraries it calls logged, with the user-facing progress
        messages interleaved. Falls back to the traceback when the file is not there.
        """
        log_file = CHAP_LOGS_DIR / f"task_{self._job.id}.debug.txt"
        if not log_file.exists():
            logger.warning("Log file %s not found, falling back to traceback", log_file)
            return self.exception_info
        logs, _ = self.get_log_tail()
        job_meta = get_job_meta(self.id)
        if job_meta and job_meta.get("status") == "FAILURE":
            logs += "\n" + str(job_meta.get("traceback", ""))
        return logs


def _read_tail(path: Path, max_bytes: int) -> tuple[str, bool]:
    """Return the last max_bytes of path, cut to a line boundary and marked when truncated."""
    size = path.stat().st_size
    if size <= max_bytes:
        return path.read_text(), False
    with path.open("rb") as f:
        f.seek(size - max_bytes)
        tail = f.read().decode("utf-8", errors="replace")
    _, _, tail = tail.partition("\n")
    return f"[... earlier log output truncated ...]\n{tail}", True


class CeleryPool[ReturnType]:
    """Simple abstraction for a Celery Worker"""

    def __init__(self, celery: Celery = None):
        assert celery is None
        self._celery = app

    def queue(self, func: Callable[..., ReturnType], *args, **kwargs) -> CeleryJob[ReturnType]:
        job = celery_run.delay(job_name_for(func), *json_args(args), **json_kwargs(kwargs))
        return CeleryJob(job, app=self._celery)

    def queue_db(self, func: Callable[..., ReturnType], *args, **kwargs) -> CeleryJob[ReturnType]:
        job = celery_run_with_session.delay(job_name_for(func), *json_args(args), **json_kwargs(kwargs))
        return CeleryJob(job, app=self._celery)

    def get_job(self, task_id: str) -> CeleryJob[ReturnType]:
        return CeleryJob(AsyncResult(task_id, app=self._celery), app=self._celery)

    # def _describe_job(self, job_info: dict) -> str:
    #    func, *args = job_info["args"]
    #    func_name = func.__name__
    #    return f"{func_name}({', '.join(map(str, args))})"

    # def list_jobs(self) -> List[JobDescription]:
    #     all_jobs = {'active': self._celery.control.inspect().active(),}
    #                 #'scheduled': self._celery.control.inspect().scheduled(),
    #                 #'reserved': self._celery.control.inspect().reserved()}
    #     print(all_jobs)

    #     return [JobDescription(id=info['id'],
    #                            description=self._describe_job(info),
    #                            status=status,
    #                            start_time=datetime.fromtimestamp(info["time_start"]),
    #                            hostname=hostname,
    #                            type=self._get_job_type(info))
    #             for status, host_dict in all_jobs.items() for hostname, jobs in host_dict.items() for info in jobs]

    def list_jobs(self, status: str | None = None) -> list[JobDescription]:
        """List all tracked jobs stored by Redis. Optional filter by status: PENDING, STARTED, SUCCESS, FAILURE, REVOKED"""
        keys: list[str] = r.keys("job_meta:*")  # type: ignore[assignment]
        jobs: list[dict[str, str]] = []

        for key in keys:
            task_id = key.split(":")[1]
            meta: dict[str, str] = r.hgetall(key)  # type: ignore[assignment]
            meta["task_id"] = task_id
            if status is None or meta.get("status") == status:
                jobs.append(meta)

        return [
            job_description(meta["task_id"], meta)
            for meta in sorted(jobs, key=lambda x: x.get("start_time", datetime(1900, 1, 1).isoformat()), reverse=True)
        ]


def get_job_meta(task_id: str):
    """Fetch Redis metadata for a job by task ID."""
    key = f"job_meta:{task_id}"
    if not r.exists(key):
        return None
    return r.hgetall(key)

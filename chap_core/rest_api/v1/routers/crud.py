"""
This module contains rest api endpoints for CRUDish operations on the database
Create/Post endpoints will either return the database id of the created object or a job id
that can later be used to retrieve the database id of the created object.

List endpoints will return a list of objects in the database without full data

Get endpoints will return a single object with full data

We try to make the returned objects look as much as possible like the objects in the database
This is achieved by subclassing common basemodels in the read objects and database table objects

Returned objects come out camelCase while internal objects stay snake_case because DBModel sets
alias_generator=to_camel and FastAPI's response_model_by_alias defaults to True.

"""

import dataclasses
import hashlib
import json
import logging
import zipfile
from io import BytesIO
from pathlib import PurePosixPath
from typing import Annotated, Any, Final, Literal

import numpy as np
import pandas as pd
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    Path,
    Query,
    Request,
    UploadFile,
)
from pandas.api.types import is_numeric_dtype
from pydantic import ValidationError as PydanticValidationError
from redis.exceptions import RedisError
from sqlalchemy import func
from sqlalchemy.orm import selectinload
from sqlmodel import Session, col, select
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.responses import Response, StreamingResponse
from starlette.types import Message

import chap_core.rest_api.db_worker_functions as wf
from chap_core.api_types import BacktestParams, FeatureCollectionModel
from chap_core.assessment.evaluation import Evaluation
from chap_core.assessment.metrics import compare_aggregated_metrics, compute_all_detailed_metrics
from chap_core.assessment.weather_providers import resolve_weather_provider
from chap_core.auth.permissions import Permission
from chap_core.data import DataSet as InMemoryDataSet
from chap_core.database.database import SessionWrapper
from chap_core.database.dataset_manager import DataSetInUseError, DataSetManager, file_metadata_of
from chap_core.database.dataset_tables import (
    DataSet,
    DataSetCreateInfo,
    DataSetInfo,
    DataSetWithObservations,
    DataSource,
)
from chap_core.database.model_spec_tables import ModelSpecRead
from chap_core.database.model_templates_and_config_tables import (
    ConfiguredModelDB,
    ModelConfiguration,
    ModelTemplateDB,
    ModelTemplateRole,
    chapkit_revision_conflict,
)
from chap_core.database.settings import SettingsManager
from chap_core.database.signal_tables import Signal, SignalPolicyRead, SignalRead, SignalReleaseStatus
from chap_core.database.tables import (
    Backtest,
    BacktestRead,
    BacktestSpecification,
    Prediction,
    PredictionInfo,
    PredictionSetup,
    PredictionSetupMonitoring,
    PredictionSetupRead,
    PredictionSetupReadWithPredictions,
    SpecificationBaseline,
    SpecificationBaselineStatus,
    is_not_archived_model_backtest,
    is_not_baseline_backtest,
)
from chap_core.datatypes import HealthPopulationData, create_tsdataclass
from chap_core.exceptions import BaselineTemplateConflict, ModelTemplateRevisionConflict
from chap_core.file_io.dataset_files import (
    MAX_FILE_BYTES,
    MAX_UPLOAD_BYTES,
    DatasetFileError,
    observations_with_metadata,
    read_locations,
    read_observations,
)
from chap_core.geometry import Polygons
from chap_core.rest_api.authorization import ensure, require
from chap_core.rest_api.baseline_runs import request_baselines_after_response
from chap_core.rest_api.celery_tasks import (
    JOB_METADATA_KW,
    JOB_NAME_KW,
    JOB_REQUEST_KW,
    JOB_TYPE_KW,
    PREDICTION_SETUP_ID_JOB_META_KEY,
    CeleryPool,
    JobType,
)
from chap_core.rest_api.celery_tasks import r as redis
from chap_core.rest_api.experimental import api_experimental
from chap_core.rest_api.services.orchestrator import Orchestrator, ServiceNotFoundError
from chap_core.rest_api.services.schemas import MLServiceInfo
from chap_core.rest_api.v2.dependencies import get_orchestrator, get_registry_reader
from chap_core.services import (
    prediction_monitoring_service,
    prediction_setup_service,
    selection_bias_service,
    signal_policy_service,
    signal_service,
)
from chap_core.services.selection_bias_service import SelectionBias
from chap_core.spatio_temporal_data.converters import observations_to_dataset

from ...data_models import (
    BacktestSpecificationFilter,
    BacktestSpecificationSummary,
    BacktestUpdate,
    ConfiguredModelInfoRead,
    DataBaseResponse,
    DatasetCreate,
    DatasetMakeRequest,
    ImportSummaryResponse,
    JobResponse,
    ModelConfigurationCreate,
    ModelTemplateFromService,
    ModelTemplateRead,
    ObservationColumns,
    PredictionParams,
    PredictionSetupCreate,
    PredictionSetupUpdate,
    RunPredictionSetupRequest,
    SignalIdsResponse,
    SignalPolicyCodesUpdate,
    SignalPolicyCreate,
    SignalReleaseStatusRequest,
    SignalsCreate,
)
from ...leaderboard_models import (
    BacktestSpecificationRead,
    LeaderboardBacktestRead,
    ReferenceComparison,
    ReferenceModelResult,
    list_metric_info,
)
from .analytics import read_dataset_to_import, validate_full_dataset
from .dependencies import (
    check_masked_ranges_match,
    get_job_request,
    get_session,
    get_settings_manager,
    model_job_metadata,
    reject_mask_indicator_input,
    require_target_column,
    within_model_horizon,
)

logger = logging.getLogger(__name__)


LIVE: Final = "live"
REVISION_MISMATCH: Final = "revision_mismatch"


def _registered_chapkit_revision_conflict(
    session: Session, info: MLServiceInfo
) -> ModelTemplateRevisionConflict | None:
    """The conflict between a registered service and the template stored under its version, if any.

    Computed on every read instead of persisted, because the service can change after a
    sync and a redeploy of the right image should clear the state without cleanup.
    """
    template = session.exec(
        select(ModelTemplateDB).where(ModelTemplateDB.name == info.id, ModelTemplateDB.version == info.version)
    ).first()
    if template is not None:
        return chapkit_revision_conflict(template, info.git_revision)
    if info.git_revision is None:
        # Not stored: a row with no digest could never run, and the label would be burnt
        # for the build that does report a revision.
        return ModelTemplateRevisionConflict(
            info.id,
            info.version,
            None,
            None,
            "build the image with the GIT_REVISION build arg and register it again. The version "
            "label is not stored yet, so it can be kept.",
        )
    return None


def _sync_live_chapkit_services(
    session: Session, orchestrator=None
) -> dict[tuple[str, str], ModelTemplateRevisionConflict | None]:
    """Sync the live chapkit services in the v2 registry into stored model templates.

    A registered service that has no stored template under its version gets one,
    from its own info and config schema. Registration creates no configured models:
    the reviewed configurations of a model come from its marketplace entry, through
    ``chap-admin install``. A template whose service is gone is left as it is;
    ``chap-admin uninstall`` retires it.

    Callers that already hold an orchestrator should pass it in. Building a
    fresh one here reaches around FastAPI's dependency overrides and opens a
    second redis connection, which costs a full connect timeout whenever
    redis is unreachable.

    Returns the revision conflict per registered (template name, version), or None when
    the service runs the stored source revision. Silently returns nothing if Redis is
    unavailable.
    """
    try:
        if orchestrator is None:
            from chap_core.rest_api.v2.dependencies import get_registry_reader

            orchestrator = get_registry_reader()
        service_list = orchestrator.get_all()
    except RedisError:
        logger.debug("Could not reach service registry, skipping chapkit sync")
        return {}
    except Exception:
        logger.warning("Could not read service registry, skipping chapkit sync", exc_info=True)
        return {}

    conflicts: dict[tuple[str, str], ModelTemplateRevisionConflict | None] = {}
    for service in service_list.services:
        conflict = _registered_chapkit_revision_conflict(session, service.info)
        conflicts[(service.info.id, service.info.version)] = conflict
        if conflict is not None:
            logger.warning(str(conflict))
            continue
        stored = _stored_template(session, service.info)
        if stored is not None:
            _revive_stale_archived_template(session, stored)
            continue
        try:
            add_model_template_from_registered_service(session, service)
        except BaselineTemplateConflict as conflict:
            logger.warning(str(conflict))
        except Exception:
            # Roll back so a failed database write does not poison the session for the
            # remaining services. A template version is write-once, so nothing incomplete
            # is persisted while the service's config schema is unavailable.
            session.rollback()
            logger.warning("Could not fetch config schema from %s, will retry next sync", service.url, exc_info=True)
    return conflicts


def _revive_stale_archived_template(session: Session, template: ModelTemplateDB) -> None:
    """Show again a template that an earlier CHAP archived because its service had gone away.

    Earlier versions archived a chapkit template whenever its service dropped out of the
    registry, and left its configured models as they were. Such a row is archived but
    still has configured models that are not, which retiring a template never leaves
    behind, so a deliberate retire stays in place.
    """
    if not template.archived:
        return
    live_configuration = session.exec(
        select(ConfiguredModelDB.id).where(
            ConfiguredModelDB.model_template_id == template.id, col(ConfiguredModelDB.archived).is_(False)
        )
    ).first()
    if live_configuration is None:
        return
    template.archived = False
    session.add(template)
    session.commit()


def _stored_template(session: Session, info: MLServiceInfo) -> ModelTemplateDB | None:
    return session.exec(
        select(ModelTemplateDB).where(ModelTemplateDB.name == info.id, ModelTemplateDB.version == info.version)
    ).first()


def _is_baseline_name(session: Session, name: str) -> bool:
    return (
        session.exec(
            select(ModelTemplateDB.id).where(
                ModelTemplateDB.name == name, ModelTemplateDB.role == ModelTemplateRole.baseline
            )
        ).first()
        is not None
    )


def _fetch_user_options(service_url: str) -> dict:
    from chap_core.models.chapkit_rest_api_wrapper import CHAPKitRestAPIWrapper
    from chap_core.models.external_chapkit_model import _parse_user_options_from_config_schema

    client = CHAPKitRestAPIWrapper(service_url, timeout=5)
    try:
        return _parse_user_options_from_config_schema(client.get_config_schema())
    finally:
        client.close()


def add_model_template_from_registered_service(session: Session, service) -> int:
    """Store the template a registered chapkit service describes, from its live info and config schema.

    What discovery does for a registered service; also an endpoint, so a service whose
    schema was unreachable when it was discovered can be stored on demand. The service
    must report a git revision, since a template without a digest could never run, and
    a stored version must be the revision the service reports. A service cannot use the
    name of a built-in baseline, whatever its version.
    """
    from chap_core.models.external_chapkit_model import ml_service_info_to_model_template_config

    if _is_baseline_name(session, service.info.id):
        raise BaselineTemplateConflict(service.info.id)
    conflict = _registered_chapkit_revision_conflict(session, service.info)
    if conflict is not None:
        raise conflict
    config = ml_service_info_to_model_template_config(service.info, service.url, _fetch_user_options(service.url))
    wrapper = SessionWrapper(session=session)
    template_id = wrapper.add_model_template_from_yaml_config(config, source_digest=service.info.git_revision)
    # Which version is live follows the usual rule: a new version takes over from the
    # previous live one once it has a configured model, so a service that comes up at a
    # version nobody has configured yet does not hide the version people can run.
    template = wrapper.get_model_template(template_id)
    template.uses_chapkit = True
    session.add(template)
    session.commit()
    return template_id


router = APIRouter(prefix="/crud")

worker: CeleryPool[Any] = CeleryPool()


###########
# backtests


@router.get(
    "/backtests",
    dependencies=[require(Permission.READ_BACKTESTS)],
    response_model=list[BacktestRead],
    tags=["Backtests"],
    summary="Browse stored evaluation runs",
)  # This should be called list
def get_backtests(
    specification_id: Annotated[int | None, Query(alias="specificationId")] = None,
    dataset_id: Annotated[int | None, Query(alias="datasetId")] = None,
    session: Session = Depends(get_session),
):
    """List stored backtests so you can pick one to view, compare against another, plot metrics from, or promote into a saved prediction setup.

    Each entry carries enough metadata to identify it at a glance (dataset, model,
    periods, regions) but not the raw forecasts — fetch those via
    ``/backtests/{id}/full`` only when you actually need them. Filter by
    ``specificationId`` to get the backtests that are comparable with each other, or by
    ``datasetId`` for everything run against one dataset. Backtests of built-in baseline
    models are reference results and are not listed.
    """
    query = select(Backtest).where(is_not_baseline_backtest()).options(*_backtest_read_loads())
    if specification_id is not None:
        query = query.where(Backtest.specification_id == specification_id)
    if dataset_id is not None:
        query = query.where(Backtest.dataset_id == dataset_id)
    return session.exec(query).all()


def _backtest_read_loads():
    """Eager loads for everything `BacktestRead` reads off a `Backtest` row."""
    return (
        selectinload(Backtest.specification),  # type: ignore[arg-type]
        selectinload(Backtest.dataset).defer(DataSet.geojson),  # type: ignore[arg-type]
        selectinload(Backtest.configured_model).selectinload(ConfiguredModelDB.model_template),  # type: ignore[arg-type]
        selectinload(Backtest.prediction_setup),  # type: ignore[arg-type]
    )


@router.get(
    "/backtest-specifications",
    dependencies=[require(Permission.READ_BACKTESTS)],
    response_model=list[BacktestSpecificationSummary],
    tags=["Backtests"],
    summary="List the evaluation setups backtests have run under",
)
def get_backtest_specifications(
    filters: Annotated[BacktestSpecificationFilter, Query()],
    session: Session = Depends(get_session),
):
    """List backtest specifications: a dataset plus the parameters that make backtests under it comparable.

    A specification with several backtests under it is a benchmark. Filter by
    ``datasetId``, ``targetColumn`` and any of the ``BacktestParams`` fields; the full tuple identifies at
    most one specification, which is how an external system finds a benchmark again
    without storing the specification id. Rows carry counts only; fetch
    ``/backtest-specifications/{id}`` for the backtests themselves. The counts leave out
    backtests of baseline models and of archived models, like the leaderboard.
    """
    backtest_counts = (
        select(Backtest.specification_id, func.count(col(Backtest.id)).label("backtest_count"))
        .where(is_not_baseline_backtest(), is_not_archived_model_backtest())
        .group_by(col(Backtest.specification_id))
        .subquery()
    )
    query = (
        select(BacktestSpecification, func.coalesce(backtest_counts.c.backtest_count, 0))
        .outerjoin(backtest_counts, backtest_counts.c.specification_id == BacktestSpecification.id)
        .options(selectinload(BacktestSpecification.dataset).defer(DataSet.geojson))  # type: ignore[arg-type]
        .order_by(col(BacktestSpecification.id))
    )
    for name, value in filters.model_dump(exclude_none=True).items():
        query = query.where(getattr(BacktestSpecification, name) == value)
    return [
        BacktestSpecificationSummary(
            id=specification.id,
            dataset=specification.dataset,
            org_unit_count=len(specification.org_units),
            backtest_count=backtest_count,
            **_specification_params(specification),
        )
        for specification, backtest_count in session.exec(query).all()
    ]


@router.get(
    "/backtest-specifications/{specificationId}",
    dependencies=[require(Permission.READ_BACKTESTS)],
    response_model=BacktestSpecificationRead,
    tags=["Backtests"],
    summary="Fetch a specification with every backtest under it",
)
def get_backtest_specification(
    specification_id: Annotated[int, Path(alias="specificationId")],
    background_tasks: BackgroundTasks,
    include_comparison_models: Annotated[bool, Query(alias="includeComparisonModels")] = False,
    include_archived_models: Annotated[bool, Query(alias="includeArchivedModels")] = False,
    session: Session = Depends(get_session),
    settings_manager: SettingsManager = Depends(get_settings_manager),
):
    """Read one specification together with every backtest that ran under it, newest first, in a single response.

    This is the benchmark leaderboard: each backtest row is the ``BacktestRead`` shape
    with aggregate metrics, the configured model and its template, so a client can rank
    models without a request per backtest. Forecasts and per-org-unit metrics are not
    included, and neither are backtests of built-in baseline models, nor of archived
    models unless ``includeArchivedModels`` is set. Baselines are listed under
    ``baselines`` with their status and scores instead, and each backtest row
    carries the comparison of its scores with every baseline that is done. With
    ``includeComparisonModels``, the newest backtest of each comparison model on the
    specification is listed and compared with the same way, except that a
    backtest is never compared with a run of its own model. Baselines that have not run on
    the specification yet are queued after the response is sent. ``metrics`` describes every
    metric the scores and comparisons are keyed by, including what its comparison value means.
    404 if the id is unknown.
    """
    specification = session.exec(
        select(BacktestSpecification)
        .where(BacktestSpecification.id == specification_id)
        .options(selectinload(BacktestSpecification.dataset).defer(DataSet.geojson))  # type: ignore[arg-type]
    ).first()
    if specification is None:
        raise HTTPException(status_code=404, detail="Backtest specification not found")
    background_tasks.add_task(request_baselines_after_response, session.get_bind(), specification_id)
    conditions = [Backtest.specification_id == specification_id, is_not_baseline_backtest()]
    if not include_archived_models:
        conditions.append(is_not_archived_model_backtest())
    backtests = session.exec(
        select(Backtest)
        .where(*conditions)
        .order_by(col(Backtest.created).desc().nulls_last(), col(Backtest.id).desc())
        .options(*_backtest_read_loads())
    ).all()
    baselines = _baseline_results(session, specification_id)
    settings = settings_manager.get()
    comparison_models = _comparison_model_results(session, specification_id) if include_comparison_models else None
    references = [
        reference
        for reference in baselines + (comparison_models or [])
        if reference.status == SpecificationBaselineStatus.done
    ]
    return BacktestSpecificationRead(
        id=specification_id,
        dataset=specification.dataset,
        org_units=specification.org_units,
        backtests=[
            LeaderboardBacktestRead.model_validate(
                backtest, update={"comparisons": _reference_comparisons(backtest, references)}
            )
            for backtest in backtests
        ],
        baselines=baselines,
        comparison_models=comparison_models,
        metrics=list_metric_info(settings),
        default_baseline_model=settings.default_baseline_model,
        **_specification_params(specification),
    )


@router.get(
    "/backtest-specifications/{specificationId}/selection-bias",
    dependencies=[require(Permission.READ_BACKTESTS)],
    response_model=SelectionBias,
    tags=["Backtests"],
    summary="Estimate how much picking the best model on a specification flatters it",
)
def get_backtest_specification_selection_bias(
    specification_id: Annotated[int, Path(alias="specificationId")],
    metric: Annotated[
        str,
        Query(description="Id of a mean-aggregated metric with a comparison operator, e.g. 'crps_log1p'."),
    ] = "crps_log1p",
    baseline: Annotated[
        str | None,
        Query(description="Name of the baseline model to compare with. Defaults to the installation's default."),
    ] = None,
    horizon_distance: Annotated[
        int | None,
        Query(
            alias="horizonDistance",
            ge=1,
            description="Score only this horizon distance. By default every horizon distance is scored, as on "
            "the leaderboard.",
        ),
    ] = None,
    session: Session = Depends(get_session),
):
    """Estimate the selection bias of the model with the best comparison with the baseline over all split points.

    Runs a bootstrap over the specification's own split points, after BBC-CV (Tsamardinos,
    Greasidou and Borboudakis 2018). No model is run again and nothing is fitted. Each draw takes
    split points with replacement, in blocks of ``blockSize`` consecutive ones, and picks its best
    model. On the split points the draw left out, that pick is compared with the final model, the
    one picked on all split points. The gap (final model's value minus the pick's value) is zero
    when the draw picks the final model, and the estimated bias is the mean gap over the draws. A
    model that wins every draw has no selection bias. ``nDrawsPicked`` of each candidate says how
    often the draws pick it.

    Candidates are the newest backtest of each model on the leaderboard, scored on the
    forecasts all of them and the baseline made, at every horizon distance unless
    ``horizonDistance`` picks one. With several horizon distances, a left-out split point is only
    scored when it is more than ``gapSplits`` (largest minus smallest horizon distance) splits from
    every drawn one, so the two share no target period. That takes more split points: 20 with
    three horizon distances and 9 with two, against 4 with one.

    The estimate of one specification is rough, and it is too low when models do well or badly
    together for longer stretches than a block. 404 if the specification is unknown, 422 if the
    metric or baseline is unknown or unsuitable, the baseline has not run, there are fewer than
    two models, or fewer than half of the draws leave out a split point to score.
    """
    try:
        return selection_bias_service.get_selection_bias(session, specification_id, metric, baseline, horizon_distance)
    except selection_bias_service.SpecificationNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except selection_bias_service.SelectionBiasError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


def _baseline_results(session: Session, specification_id: int) -> list[ReferenceModelResult]:
    """The current version of each baseline on the specification. One that has no run yet is pending."""
    runs: dict[int, tuple[SpecificationBaseline, Backtest | None]] = {
        run.configured_model_id: (run, backtest)
        for run, backtest in session.exec(
            select(SpecificationBaseline, Backtest)
            .outerjoin(Backtest, col(Backtest.id) == SpecificationBaseline.backtest_id)
            .where(SpecificationBaseline.specification_id == specification_id)
        ).all()
    }
    results = []
    for model in SessionWrapper(session=session).get_baseline_models():
        assert model.id is not None
        if model.id not in runs:
            results.append(ReferenceModelResult(configured_model=model, status=SpecificationBaselineStatus.pending))
            continue
        run, backtest = runs[model.id]
        results.append(
            ReferenceModelResult(
                configured_model=model,
                status=run.status,
                message=run.message,
                backtest_id=backtest.id if backtest else None,
                aggregate_metrics=backtest.aggregate_metrics if backtest else {},
            )
        )
    return results


def _comparison_model_results(session: Session, specification_id: int) -> list[ReferenceModelResult]:
    """The newest backtest of each comparison model on the specification. Archived models are left out."""
    backtests = session.exec(
        select(Backtest)
        .join(ConfiguredModelDB, col(ConfiguredModelDB.id) == Backtest.model_db_id)
        .join(ModelTemplateDB)
        .where(
            Backtest.specification_id == specification_id,
            ModelTemplateDB.role == ModelTemplateRole.comparison,
            col(ModelTemplateDB.archived).is_(False),
            col(ConfiguredModelDB.archived).is_(False),
        )
        .order_by(col(Backtest.created).desc().nulls_last(), col(Backtest.id).desc())
        .options(selectinload(Backtest.configured_model).selectinload(ConfiguredModelDB.model_template))  # type: ignore[arg-type]
    ).all()
    newest: dict[int, Backtest] = {}
    for backtest in backtests:
        newest.setdefault(backtest.model_db_id, backtest)
    return [
        ReferenceModelResult(
            configured_model=backtest.configured_model,
            status=SpecificationBaselineStatus.done,
            backtest_id=backtest.id,
            aggregate_metrics=backtest.aggregate_metrics,
        )
        for backtest in newest.values()
    ]


def _reference_comparisons(backtest: Backtest, references: list[ReferenceModelResult]) -> list[ReferenceComparison]:
    """Compare a backtest with each reference, except a run of its own model."""
    return [
        ReferenceComparison(
            configured_model_id=reference.configured_model.id,
            values=compare_aggregated_metrics(backtest.aggregate_metrics, reference.aggregate_metrics),
        )
        for reference in references
        if reference.configured_model.id != backtest.model_db_id
    ]


def _specification_params(specification: BacktestSpecification) -> dict[str, Any]:
    return {name: getattr(specification, name) for name in (*BacktestParams.model_fields, "target_column")}


@router.get(
    "/backtests/{backtestId}/full",
    dependencies=[require(Permission.READ_BACKTESTS)],
    response_model=Backtest,
    tags=["Backtests"],
    summary="Fetch a backtest with every forecast inline",
)
def get_backtest(backtest_id: Annotated[int, Path(alias="backtestId")], session: Session = Depends(get_session)):
    """Load the complete backtest payload — every forecast row and the dataset's GeoJSON — in a single response.

    Use this when a client genuinely needs the whole evaluation (e.g. exporting it,
    rebuilding it offline). For listings or UI summaries, the cheaper ``/info`` or
    ``/backtests/{id}`` variants are usually what you want. 404 if the id is unknown.
    """
    backtest = session.get(Backtest, backtest_id)
    if backtest is None:
        raise HTTPException(status_code=404, detail="Backtest not found")
    return backtest


@router.get(
    "/backtests/{backtestId}/info",
    dependencies=[require(Permission.READ_BACKTESTS)],
    response_model=BacktestRead,
    tags=["Backtests"],
    summary="View one backtest's metadata",
)
@router.get(
    "/backtests/{backtestId}",
    dependencies=[require(Permission.READ_BACKTESTS)],
    response_model=BacktestRead,
    tags=["Backtests"],
    summary="View one backtest's metadata (alias of /info)",
)
def get_backtest_info(backtest_id: Annotated[int, Path(alias="backtestId")], session: Session = Depends(get_session)):
    """Read a single backtest's identifying information — name, dataset, configured model + template, the periods and regions it covers — without paying for the forecast payload.

    Use this for detail panes, breadcrumb headers, or anywhere a UI needs to render
    "what is this backtest" without scrolling through forecasts. Both
    ``/backtests/{id}`` and ``/backtests/{id}/info`` resolve to this same operation;
    fetch ``/full`` if you also want the forecasts. 404 if the id is unknown.
    """
    backtest = session.exec(
        select(Backtest)
        .where(Backtest.id == backtest_id)
        .options(
            selectinload(Backtest.specification),  # type: ignore[arg-type]
            selectinload(Backtest.dataset).defer(DataSet.geojson),  # type: ignore[arg-type]
            selectinload(Backtest.configured_model).selectinload(ConfiguredModelDB.model_template),  # type: ignore[arg-type]
            selectinload(Backtest.prediction_setup),  # type: ignore[arg-type]
        )
    ).first()
    if backtest is None:
        raise HTTPException(status_code=404, detail="Backtest not found")
    return backtest


@router.get(
    "/metric/csv",
    dependencies=[require(Permission.READ_BACKTESTS)],
    tags=["Metrics"],
    summary="Export backtest metrics for offline analysis",
)
def get_metrics_csv(
    backtest_id: Annotated[int, Query(alias="backtestId")],
    session: Session = Depends(get_session),
):
    """Download every scoring metric computed for a backtest as a CSV, broken down by region, time period, and forecast horizon.

    Use this when you want to pull metrics into pandas, Excel, or BI tooling for
    analysis the built-in plots don't cover — for example comparing several backtests
    side by side, or weighting locations differently. The path is scoped to ``/metric/``
    so it can be extended to multi-backtest exports later without breaking callers.
    404 if the backtest is unknown.
    """
    backtest = session.get(Backtest, backtest_id)
    if backtest is None:
        raise HTTPException(status_code=404, detail="Backtest not found")

    evaluation = Evaluation.from_backtest(backtest)
    df = compute_all_detailed_metrics(evaluation)
    df["time_period"] = df["time_period"].astype(str)

    csv_content = df.to_csv(index=False)
    return StreamingResponse(
        iter([csv_content]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=backtest_{backtest_id}_metrics.csv"},
    )


@router.delete(
    "/backtests/{backtestId}",
    dependencies=[require(Permission.DELETE_BACKTESTS)],
    tags=["Backtests"],
    summary="Remove an evaluation run",
)
def delete_backtest(backtest_id: Annotated[int, Path(alias="backtestId")], session: Session = Depends(get_session)):
    """Permanently delete a backtest and every forecast attached to it.

    Use this to clean up failed runs or evaluations that should no longer appear in the
    listing. Returns 404 if the id is unknown.
    """
    backtest = session.get(Backtest, backtest_id)
    if backtest is None:
        raise HTTPException(status_code=404, detail="Backtest not found")
    session.delete(backtest)
    session.commit()
    return {"message": "deleted"}


@router.patch(
    "/backtests/{backtestId}",
    dependencies=[require(Permission.WRITE_BACKTESTS)],
    response_model=BacktestRead,
    tags=["Backtests"],
    summary="Edit a backtest's editable fields",
)
def update_backtest(
    backtest_id: Annotated[int, Path(alias="backtestId")],
    backtest_update: BacktestUpdate,
    session: Session = Depends(get_session),
):
    """Rename a backtest or update its mutable metadata without re-running the evaluation.

    Only the fields you send are touched (semantically: ``exclude_unset``), so it is
    safe to PATCH a single attribute. Returns the refreshed metadata. 404 if the id is
    unknown.
    """
    db_backtest = session.get(Backtest, backtest_id)
    if not db_backtest:
        raise HTTPException(status_code=404, detail="Backtest not found")

    update_data = backtest_update.model_dump(exclude_unset=True)
    for key, value in update_data.items():
        setattr(db_backtest, key, value)

    session.add(db_backtest)
    session.commit()

    # Reload with eager loading to avoid lazy-load issues
    db_backtest = session.exec(
        select(Backtest)
        .where(Backtest.id == backtest_id)
        .options(
            selectinload(Backtest.specification),  # type: ignore[arg-type]
            selectinload(Backtest.dataset).defer(DataSet.geojson),  # type: ignore[arg-type]
            selectinload(Backtest.configured_model).selectinload(ConfiguredModelDB.model_template),  # type: ignore[arg-type]
            selectinload(Backtest.prediction_setup),  # type: ignore[arg-type]
        )
    ).first()
    return db_backtest


@router.delete(
    "/backtests",
    dependencies=[require(Permission.DELETE_BACKTESTS)],
    tags=["Backtests"],
    summary="Bulk-remove several evaluation runs",
)
def delete_backtest_batch(ids: Annotated[str, Query(alias="ids")], session: Session = Depends(get_session)):
    """Permanently delete several backtests in one round-trip — pass their ids as a comma-separated ``ids`` query string.

    Useful for bulk cleanup from a UI's multi-select. Unknown ids are silently skipped;
    the response only reports how many rows actually went away. 400 if ``ids`` is empty
    or contains a non-integer segment.
    """
    deleted_count = 0
    backtest_ids_list = []

    if not ids:
        raise HTTPException(status_code=400, detail="No backtest IDs provided.")
    raw_id_parts = ids.split(",")
    if not any(part.strip() for part in raw_id_parts):
        raise HTTPException(
            status_code=400, detail="No valid IDs provided. Input consists of only commas or whitespace."
        )
    for id_str_part in raw_id_parts:
        stripped_id_str = id_str_part.strip()
        if not stripped_id_str:
            # Handle empty segments from inputs like "1,,2" or "1,"
            raise HTTPException(
                status_code=400,
                detail=f"Invalid ID format: found empty ID segment in '{ids}'. IDs must be non-empty, comma-separated integers.",
            )
        try:
            backtest_ids_list.append(int(stripped_id_str))
        except ValueError:
            raise HTTPException(
                status_code=400, detail=f"Invalid ID format: '{stripped_id_str}' is not a valid integer in '{ids}'."
            ) from None

    for backtest_id in backtest_ids_list:
        backtest = session.get(Backtest, backtest_id)
        if backtest is not None:
            session.delete(backtest)
            deleted_count += 1
    session.commit()
    return {"message": f"Deleted {deleted_count} backtests"}


###########
# predictions


@router.get(
    "/predictions",
    dependencies=[require(Permission.READ_PREDICTIONS)],
    response_model=list[PredictionInfo],
    tags=["Predictions"],
    summary="Browse stored forecasts",
)
def get_predictions(session: Session = Depends(get_session)):
    """List every prediction whose configured model row still exists in the database, so you can pick a forecast to inspect, plot, push back into DHIS2, or delete.

    Predictions whose configured model has been deleted outright are filtered out;
    predictions whose configured model has only been archived (soft-deleted) still
    appear, since the row is still resolvable. Baseline forecasts stored alongside
    prediction setup runs for monitoring are left out.
    """
    session_wrapper = SessionWrapper(session=session)
    return [
        prediction
        for prediction in session_wrapper.list_all(Prediction)
        if prediction.configured_model is not None and prediction.baseline_for_prediction_id is None
    ]


@router.get(
    "/predictions/{predictionId}",
    dependencies=[require(Permission.READ_PREDICTIONS)],
    response_model=PredictionInfo,
    tags=["Predictions"],
    summary="View one forecast's metadata",
)
def get_prediction(prediction_id: Annotated[int, Path(alias="predictionId")], session: Session = Depends(get_session)):
    """Read the identifying information for a single prediction — the model and dataset behind it, when it ran, what periods it covers — without pulling the forecast values themselves.

    Use ``GET /v1/analytics/prediction-entry/{id}`` once you actually need quantiles to
    plot. 404 if the id is unknown.
    """
    prediction = session.get(Prediction, prediction_id)
    if prediction is None:
        raise HTTPException(status_code=404, detail="Prediction not found")
    return prediction


@router.delete(
    "/predictions/{predictionId}",
    dependencies=[require(Permission.DELETE_PREDICTIONS)],
    tags=["Predictions"],
    summary="Remove a forecast",
)
def delete_prediction(
    prediction_id: Annotated[int, Path(alias="predictionId")], session: Session = Depends(get_session)
):
    """Permanently delete a prediction and every forecast row it contains. Use this to clean up obsolete or test forecasts from the listing.

    Refused with 409 while signals raised from this prediction still exist: a signal
    only means something alongside the forecast that justified it, so the signals have
    to go first. 404 if the id is unknown.
    """
    prediction = session.get(Prediction, prediction_id)
    if prediction is None:
        raise HTTPException(status_code=404, detail="Prediction not found")
    signals = signal_service.list_signals(session, prediction_id=prediction_id)
    if signals:
        raise HTTPException(
            status_code=409,
            detail=f"Prediction {prediction_id} has {len(signals)} signal(s) raised from it; delete those first",
        )
    session.delete(prediction)
    session.commit()
    return {"message": "deleted"}


###########
# datasets


@router.get(
    "/datasets",
    dependencies=[require(Permission.READ_DATASETS)],
    response_model=list[DataSetInfo],
    tags=["Datasets"],
    summary="Browse imported datasets",
)
def get_datasets(session: Session = Depends(get_session)):
    """List every imported dataset so you can pick one to back a backtest, run a prediction, or inspect its contents — metadata only, no observations inline."""
    datasets = session.exec(select(DataSet)).all()
    return datasets


@router.get(
    "/datasets/{datasetId}",
    dependencies=[require(Permission.EXPORT_DATASETS)],
    response_model=DataSetWithObservations,
    tags=["Datasets"],
    summary="Inspect a dataset's observations",
)
def get_dataset(dataset_id: Annotated[int, Path(alias="datasetId")], session: Session = Depends(get_session)):
    """Load a dataset together with every observation it contains, so you can audit what was imported or re-export it.

    NaN/inf values are coerced to JSON ``null`` so the response is always parseable.
    ``provenance`` is what an uploaded file said about where the data came from, and empty otherwise.
    Heavier than the listing — for casual browsing, prefer ``/datasets``. 404 if the id
    is unknown.
    """
    dataset = session.get(DataSet, dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    manager = DataSetManager(session)
    observations = manager.observations(dataset_id)
    for obs in observations:
        obs.value = obs.value if obs.value is None or np.isfinite(obs.value) else None
    provenance = manager.file_metadata(dataset_id).provenance
    return DataSetWithObservations.model_validate(
        dataset.model_dump() | {"observations": observations, "provenance": provenance}
    )


@router.post(
    "/datasets",
    dependencies=[require(Permission.WRITE_DATASETS)],
    tags=["Datasets"],
    summary="Import a health-only dataset",
)
def create_dataset(
    data: DatasetCreate,
    original_request: dict = Depends(get_job_request),
) -> JobResponse:
    """Import a dataset that carries just disease cases and population (no climate covariates inline), with polygons attached.

    Climate or other covariates are layered on later by the modelling pipeline.
    Importing runs in the background; you get a job id and poll ``/v1/jobs/{id}``
    (or ``/v1/jobs/{id}/database_result`` once finished) for the resulting dataset id.
    For a dataset that ships its own covariates, use ``POST /v1/analytics/make-dataset``
    instead.

    ``maskedRanges`` deletes data: ``disease_cases`` inside the ranges is stored as empty
    and the submitted values are not kept. They cannot be recovered or unmasked later.
    ``targetColumn`` must be one of the kept fields and present in the observations.
    """
    # The import keeps only the HealthPopulationData fields, so check before an indicator or the
    # target is silently dropped.
    submitted = [obs.feature_name for obs in data.observations]
    reject_mask_indicator_input(submitted)
    kept = {field.name for field in dataclasses.fields(HealthPopulationData)}  # type: ignore[arg-type]
    require_target_column(data.target_column, [name for name in submitted if name in kept])
    health_data = observations_to_dataset(HealthPopulationData, data.observations, fill_missing=True)
    health_data.set_polygons(FeatureCollectionModel.model_validate(data.geojson))
    check_masked_ranges_match(data.masked_ranges, health_data, data.target_column)
    job = worker.queue_db(
        wf.harmonize_and_add_health_dataset,
        health_data.model_dump(),
        data.name,
        masked_ranges=data.masked_ranges,
        target_column=data.target_column,
        **{JOB_REQUEST_KW: original_request},
    )
    return JobResponse(id=job.id)


DATASET_FILE_PARTS: Final = ("observations", "locations")


@router.post(
    "/datasets/files",
    dependencies=[require(Permission.WRITE_DATASETS)],
    response_model=ImportSummaryResponse,
    tags=["Datasets"],
    summary="Import a dataset from Parquet files",
)
async def create_dataset_from_files(
    request: Request,
    dry_run: bool = Query(
        False, description="If True, only run validation and do not import the dataset", alias="dryRun"
    ),
    session: Session = Depends(get_session),
) -> ImportSummaryResponse:
    """Import a dataset from two uploaded files: ``observations`` (Parquet) and ``locations`` (GeoParquet or GeoJSON).

    Send them as a multipart form with exactly those two file parts. The observations file has a
    ``location`` and a ``time_period`` column and one numeric column per feature. The locations
    file has one row (or feature) per location, keyed by ``location``.

    Dataset settings come from the observations file's ``chap.*`` Parquet metadata: the name,
    target column (default ``disease_cases``), masked ranges, a DHIS2 data element per column, and
    the provenance. Without a name, the file name is used. Validation, the rejection summary and ``dryRun``
    work as in ``POST /v1/analytics/make-dataset``.

    The dataset is stored before the answer, which holds its id in ``datasetId``. There is no job:
    ``id`` is ``null``.
    """
    uploads = await _read_dataset_file_parts(request)
    return await run_in_threadpool(_import_dataset_files, uploads, dry_run, session)


async def _read_dataset_file_parts(request: Request) -> dict[str, tuple[str, bytes]]:
    """Read the observations and locations file parts by name.

    A DHIS2 route forwards each file twice (DHIS2-22596, in 2.40.10+, 2.41.7+, 2.42.3+ and 2.43):
    first as a form field without a filename, then as the file. The field copies are allowed up to
    the file size limit and dropped, so uploads work through a route until DHIS2 is fixed.

    Starlette limits only text fields; file parts are spooled to disk whatever their size. So the
    body is counted as it arrives and the upload stops with 413 once it passes ``MAX_UPLOAD_BYTES``,
    also when a DHIS2 route sends it chunked, without a Content-Length.
    """
    too_large = HTTPException(status_code=413, detail=f"The upload is larger than {MAX_UPLOAD_BYTES} bytes")
    if int(request.headers.get("content-length") or 0) > MAX_UPLOAD_BYTES:
        raise too_large
    received = 0

    async def counted_receive() -> Message:
        nonlocal received
        message = await request.receive()
        received += len(message.get("body", b""))
        if received > MAX_UPLOAD_BYTES:
            raise too_large
        return message

    form = await Request(request.scope, counted_receive).form(
        max_files=2 * len(DATASET_FILE_PARTS),
        max_fields=2 * len(DATASET_FILE_PARTS),
        max_part_size=MAX_FILE_BYTES,
    )
    try:
        unknown = sorted({name for name, _ in form.multi_items()} - set(DATASET_FILE_PARTS))
        if unknown:
            raise HTTPException(
                status_code=422, detail=f"Unknown form parts: {', '.join(unknown)}. Send observations and locations."
            )
        uploads = {}
        for name in DATASET_FILE_PARTS:
            files = [value for value in form.getlist(name) if isinstance(value, StarletteUploadFile)]
            if len(files) != 1:
                raise HTTPException(status_code=422, detail=f"Send one {name} file as a file part")
            if files[0].size is not None and files[0].size > MAX_FILE_BYTES:
                raise HTTPException(status_code=413, detail=f"{name} is larger than {MAX_FILE_BYTES} bytes")
            uploads[name] = (files[0].filename or name, await files[0].read())
        return uploads
    finally:
        await form.close()


def _import_dataset_files(
    uploads: dict[str, tuple[str, bytes]], dry_run: bool, session: Session
) -> ImportSummaryResponse:
    """Read both files, check them as a make-dataset request, and store the dataset unless this is a dry run."""
    observations_name = uploads["observations"][0]
    try:
        frame, metadata = read_observations(uploads["observations"][1])
        geojson = read_locations(uploads["locations"][1])
    except DatasetFileError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    # The raw bytes are no longer needed; free them before the values become Python lists.
    uploads.clear()
    features = [name for name in frame.columns if name not in ("location", "time_period")]
    try:
        make_request = DatasetMakeRequest(
            name=metadata.dataset.name or PurePosixPath(observations_name).stem,
            target_column=metadata.dataset.target_column,
            masked_ranges=metadata.dataset.masked_ranges,
            data_sources=[
                DataSource(covariate=name, data_element_id=info.dhis2_data_element)
                for name, info in metadata.columns.items()
                if info.dhis2_data_element
            ],
            geojson=geojson,
            provided_data_columns=ObservationColumns(
                org_unit=frame["location"].tolist(),
                period=frame["time_period"].tolist(),
                values={
                    name: frame[name].astype(object).where(frame[name].notna(), None).tolist() for name in features
                },
            ),
        )
    except PydanticValidationError as e:
        raise HTTPException(status_code=422, detail=json.loads(e.json(include_url=False))) from e
    _, dataset, rejected = read_dataset_to_import(make_request, dry_run)
    summary = ImportSummaryResponse(id=None, imported_count=len(list(dataset.locations())), rejected=rejected)
    if not dry_run:
        make_request.type = "evaluation"
        summary.dataset_id = DataSetManager(session).save_dataset(
            DataSetCreateInfo(**make_request.model_dump(include=set(DataSetCreateInfo.model_fields))),
            dataset,
            polygons=geojson,
            created_manually=True,
            file_metadata=metadata,
        )
    return summary


@router.post(
    "/datasets/csvFile",
    dependencies=[require(Permission.WRITE_DATASETS)],
    tags=["Datasets"],
    summary="Import a dataset from a CSV + geojson upload",
)
def create_dataset_csv(
    csv_file: UploadFile = File(...),
    geojson_file: UploadFile = File(...),
    target_column: str = Form("disease_cases", alias="targetColumn"),
    session: Session = Depends(get_session),
) -> DataBaseResponse:
    """Upload a CSV of observations together with the matching GeoJSON polygons (``NAME_1`` keyed) and persist it as a dataset synchronously.

    Use this when you have the files on disk and do not want to round-trip them
    through DHIS2 or the JSON import endpoints. Inserts inline — no background job —
    and returns the new dataset id immediately. The dataset has no masked ranges;
    a CSV with a ``target_masked`` column gets a 422. Every numeric column besides
    ``time_period`` and ``location`` is stored; text columns such as ``parent`` are ignored.
    The optional ``targetColumn`` form field selects the target (default ``disease_cases``)
    and must name a stored column.
    """
    frame = pd.read_csv(csv_file.file)
    reject_mask_indicator_input(frame.columns.tolist())
    text_columns = [
        name for name in frame.columns if name not in ("time_period", "location") and not is_numeric_dtype(frame[name])
    ]
    dataset: InMemoryDataSet = InMemoryDataSet.from_pandas(frame.drop(columns=text_columns))
    require_target_column(target_column, dataset.field_names())
    features = Polygons.from_geojson(json.load(geojson_file.file), id_property="NAME_1").feature_collection()
    dataset_id = DataSetManager(session).save_dataset(
        DataSetCreateInfo(name="csv_file", target_column=target_column),
        dataset,
        features.model_dump_json(),
        created_manually=True,
    )
    return DataBaseResponse(id=dataset_id)


def _dataset_frame(session: Session, dataset_id: int) -> pd.DataFrame:
    """A dataset with one row per region and time period, the periods as text. No rows if it has no observations."""
    dataset = session.get(DataSet, dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    manager = DataSetManager(session)
    if manager.any_period(dataset_id) is None:
        return pd.DataFrame(columns=["time_period", *dataset.covariates, "parent", "location"])
    df = manager.to_dataset(dataset_id).to_pandas()
    df["time_period"] = df["time_period"].astype(str)
    return df


@router.get(
    "/datasets/{datasetId}/df",
    dependencies=[require(Permission.EXPORT_DATASETS)],
    tags=["Datasets"],
    summary="Read a dataset as tabular JSON rows",
)
def get_dataset_df(dataset_id: Annotated[int, Path(alias="datasetId")], session: Session = Depends(get_session)):
    """Get a dataset shaped as a list of JSON rows (one row per region and time period), in the form pandas, Observable, or any tabular tool can consume directly.

    Use this when a UI needs to render the dataset as a table, or when a notebook
    consumer wants to drop the result into ``pd.DataFrame``. Non-finite values come
    through as JSON ``null``. 404 if the dataset id is unknown.
    """
    df = _dataset_frame(session, dataset_id)
    records = df.to_dict(orient="records")
    # NaN floats are not JSON-serialisable; surface them as JSON null instead.
    # Done after to_dict because reassigning None into a float column re-casts it to NaN.
    for record in records:
        for key, value in record.items():
            if isinstance(value, float) and not np.isfinite(value):
                record[key] = None
    return records


@router.get(
    "/datasets/{datasetId}/csv",
    dependencies=[require(Permission.EXPORT_DATASETS)],
    tags=["Datasets"],
    summary="Export a dataset as a CSV download",
)
def get_dataset_csv(dataset_id: Annotated[int, Path(alias="datasetId")], session: Session = Depends(get_session)):
    """Download a dataset as a CSV file — one row per region and time period.

    Use this when a user wants to pull the imported data out for use in Excel, R,
    pandas, or any other offline tool. 404 if the dataset id is unknown.
    """
    df = _dataset_frame(session, dataset_id)
    csv_content = df.to_csv(index=False)
    return StreamingResponse(
        iter([csv_content]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=dataset_{dataset_id}.csv"},
    )


def _matches_etag(if_none_match: str | None, version: str) -> bool:
    """Whether an ``If-None-Match`` header, ``*`` or a list of weak or strong tags, names ``version``."""
    tags = [tag.strip().removeprefix("W/") for tag in (if_none_match or "").split(",")]
    return "*" in tags or f'"{version}"' in tags


@router.get(
    "/datasets/{datasetId}/files",
    dependencies=[require(Permission.EXPORT_DATASETS)],
    tags=["Datasets"],
    summary="Export a dataset as a zip of Parquet files",
)
def get_dataset_files(
    dataset_id: Annotated[int, Path(alias="datasetId")],
    file_format: Literal["parquet"] = Query("parquet", alias="format", description="Format of the files in the zip."),
    if_none_match: str | None = Header(None, description="The `ETag` of a download the client already has."),
    session: Session = Depends(get_session),
) -> Response:
    """Download a dataset as ``dataset_{id}_parquet.zip``, holding ``observations.parquet`` and ``locations.parquet``.

    The files are in the format ``POST /v1/crud/datasets/files`` imports, with the dataset's name,
    target column, masked ranges, data sources and provenance in the observations file's ``chap.*`` metadata,
    so the two files import back to the same dataset when they are within the upload's limits.
    The import refuses a dataset with no observations, and rejects locations without a polygon.
    404 if the dataset id is unknown.

    The files are the stored ones, sent as they are. The answer has an ``ETag``; send it back in
    ``If-None-Match`` to get 304 without the files when the dataset has not changed.
    """
    stored = session.get(DataSet, dataset_id)
    if stored is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    manager = DataSetManager(session)
    observations, locations = manager.stored_files(dataset_id)
    stored_metadata = manager.file_metadata(dataset_id)
    metadata = file_metadata_of(stored, stored_metadata)
    # A file stored by an older version may lack settings that are on the dataset's row, such as the data sources.
    outdated = metadata != stored_metadata
    headers = {"Content-Disposition": f"attachment; filename=dataset_{dataset_id}_{file_format}.zip"}
    if stored.sha256:
        version = stored.sha256
        if outdated:
            version = hashlib.sha256(f"{version}{metadata.model_dump_json()}".encode()).hexdigest()
        # Weak, because the zip around the same files can differ, for example in the times it records.
        headers["ETag"] = f'W/"{version}"'
        if _matches_etag(if_none_match, version):
            return Response(status_code=304, headers={"ETag": headers["ETag"]})
    buffer = BytesIO()
    # The Parquet files are already compressed, so the zip only stores them.
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        if outdated:
            archive.writestr(observations.name, observations_with_metadata(observations, metadata))
        else:
            archive.write(observations, arcname=observations.name)
        archive.write(locations, arcname=locations.name)
    return Response(
        content=buffer.getvalue(),
        media_type="application/zip",
        headers=headers,
    )


@router.delete(
    "/datasets/{datasetId}",
    dependencies=[require(Permission.DELETE_DATASETS)],
    tags=["Datasets"],
    summary="Remove an imported dataset",
)
def delete_dataset(dataset_id: Annotated[int, Path(alias="datasetId")], session: Session = Depends(get_session)):
    """Permanently delete a dataset and every observation in it. Use this to clean up obsolete imports.

    Refused with 409 while a backtest or a prediction still uses the dataset. The baseline
    backtests that every backtest queues count too, although backtest listings hide them,
    so the error names every backtest and prediction to delete first. 404 if the id is unknown.
    """
    if session.get(DataSet, dataset_id) is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    try:
        DataSetManager(session).delete_by_id(dataset_id)
    except DataSetInUseError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    return {"message": "deleted"}


###########
# model templates


@router.get(
    "/model-templates",
    dependencies=[require(Permission.READ_MODELS)],
    response_model=list[ModelTemplateRead],
    tags=["Models"],
    summary="Browse available model templates",
)
def list_model_templates(session: Session = Depends(get_session)):
    """List every live model template that can be configured into a runnable model — one per template name; superseded versions keep their rows but are not listed.

    Acts as the discovery endpoint: registered CHAPKit services without a stored
    template get one here, and a template's ``health_status`` reflects whether the
    backing CHAPKit service is currently registered (``"live"``) and still runs the
    stored source revision (``"revision_mismatch"`` otherwise). Discovery creates no
    configured models; those come from the marketplace entry through
    ``chap-admin install``. A newly discovered version of a stored template is listed
    once it has a configured model.
    """
    conflicts = _sync_live_chapkit_services(session)
    model_templates = session.exec(select(ModelTemplateDB).where(ModelTemplateDB.is_live == True)).all()

    results = []
    for t in model_templates:
        read = ModelTemplateRead.model_validate(t)
        if (t.name, t.version) in conflicts:
            read.health_status = LIVE if conflicts[(t.name, t.version)] is None else REVISION_MISMATCH
        results.append(read)
    return results


@router.post(
    "/model-templates/from-service",
    dependencies=[require(Permission.WRITE_MODELS)],
    response_model=ModelTemplateRead,
    tags=["Models"],
    summary="Store a model template from a registered CHAPKit service",
)
def add_model_template_from_service(
    request: ModelTemplateFromService,
    session: Session = Depends(get_session),
    orchestrator: Orchestrator = Depends(get_orchestrator),
):
    """Store the template a live CHAPKit service describes, read from its own info and config schema.

    This is how ``chap-admin install`` registers a model once its service is up, and how
    a custom image without a marketplace entry becomes a model in CHAP. A version is
    write-once, so repeating the call returns the stored row (and shows it again if it
    was retired). The ``role`` and ``benchmarking`` flag from the model's marketplace entry
    are set on the stored template on every call. The service must be registered in the v2 service registry and
    reachable. 404 if it is not registered, 409 if it reports no git revision or another
    revision than the one stored under its version, or uses the name of a built-in
    baseline, 502 if it cannot be read.
    """
    try:
        service = orchestrator.get(request.service_id)
    except ServiceNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    try:
        template_id = add_model_template_from_registered_service(session, service)
    except (ModelTemplateRevisionConflict, BaselineTemplateConflict) as conflict:
        raise HTTPException(status_code=409, detail=str(conflict)) from conflict
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Could not read the service at {service.url}: {error}") from error
    template = SessionWrapper(session=session).get_model_template(template_id)
    template.role = request.role
    template.benchmarking = request.benchmarking
    session.add(template)
    session.commit()
    return ModelTemplateRead.model_validate(template)


@router.delete(
    "/model-templates/{modelTemplateId}",
    dependencies=[require(Permission.DELETE_MODELS)],
    tags=["Models"],
    summary="Retire a model template",
)
def delete_model_template(
    model_template_id: Annotated[int, Path(alias="modelTemplateId")],
    all_versions: Annotated[bool, Query(alias="allVersions")] = False,
    session: Session = Depends(get_session),
):
    """Hide a model template and its configured models from pickers, keeping the rows so historical backtests still resolve.

    Retiring the live version makes the newest earlier version that can run live again.
    With ``allVersions=true`` every version of the template's name is retired instead,
    which is what ``chap-admin uninstall`` does. Storing the same name and version again
    shows that version again. 404 if the id is unknown.
    """
    try:
        SessionWrapper(session=session).archive_model_template(model_template_id, all_versions=all_versions)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return {"message": "deleted"}


###########
# configured models


@router.get(
    "/configured-models",
    dependencies=[require(Permission.READ_MODELS)],
    response_model=list[ModelSpecRead],
    tags=["Models"],
    summary="Browse configured (ready-to-run) models",
)
def list_configured_models(
    session: Session = Depends(get_session), orchestrator: Orchestrator = Depends(get_registry_reader)
):
    """List every configured model — a template + user-chosen options bundled into something you can actually run.

    Use this to populate model pickers in backtest / prediction creation flows. Each
    entry carries the configuration values along with template metadata so you can
    surface "Model X (CRPS-tuned, 12 lags, ERA5)" or similar in a UI.
    Health is read from the service registry without syncing or archiving templates.
    """
    template_health: dict[tuple[str, str | None], Literal["live", "revision_mismatch"]] = {}
    try:
        services = orchestrator.get_all().services
    except RedisError:
        logger.debug("Could not reach service registry, configured model health is unknown")
    except Exception:
        logger.warning("Could not read service registry, configured model health is unknown", exc_info=True)
    else:
        for service in services:
            conflict = _registered_chapkit_revision_conflict(session, service.info)
            template_health[(service.info.id, service.info.version)] = LIVE if conflict is None else REVISION_MISMATCH

    return SessionWrapper(session=session).get_configured_models(template_health=template_health)


@router.get(
    "/configured-models/{configuredModelId}",
    dependencies=[require(Permission.READ_MODELS)],
    response_model=ConfiguredModelInfoRead,
    tags=["Models"],
    summary="View one configured model with its template",
)
@api_experimental
def get_configured_model_info(
    configured_model_id: Annotated[int, Path(alias="configuredModelId")],
    session: Session = Depends(get_session),
):
    """Look up a configured model together with the template it came from — the data you need to render a model detail pane (name, configuration values, covariates, version, ...).

    404 if the id is unknown.
    """
    configured_model = session.exec(
        select(ConfiguredModelDB)
        .where(ConfiguredModelDB.id == configured_model_id)
        .options(selectinload(ConfiguredModelDB.model_template))  # type: ignore[arg-type]
    ).first()
    if configured_model is None:
        raise HTTPException(status_code=404, detail="Configured model not found")
    return configured_model


@router.post(
    "/configured-models",
    dependencies=[require(Permission.WRITE_MODELS)],
    response_model=ConfiguredModelDB,
    tags=["Models"],
    summary="Configure a template into a runnable model",
)
def add_configured_model(
    model_configuration: ModelConfigurationCreate,
    session: Session = Depends(get_session),
):
    """Bind a model template together with user-chosen option values into a new, named configured model — the unit that backtests and predictions actually reference.

    Use this when an operator has filled out the configuration form for a template
    (lags, precision, extra covariates, ...) and wants to save it. The new row
    inherits whether the template originated from a CHAPKit service. Returns 404 if
    the template id is unknown, and 422 if the option values do not match the template's
    options or set ``prediction_periods`` or ``additional_continuous_covariates``, which
    Chap sets itself.
    """
    session_wrapper = SessionWrapper(session=session)
    model_template_id = model_configuration.model_template_id
    configuration_name = model_configuration.name
    # Inherit uses_chapkit from parent template so the model loads correctly at runtime
    template = session.exec(select(ModelTemplateDB).where(ModelTemplateDB.id == model_template_id)).first()
    if template is None:
        raise HTTPException(status_code=404, detail="Model template not found")
    uses_chapkit = template.uses_chapkit
    try:
        db_id = session_wrapper.add_configured_model(
            model_template_id,
            ModelConfiguration(
                user_option_values=model_configuration.user_option_values,
                additional_continuous_covariates=model_configuration.additional_continuous_covariates,
            ),
            configuration_name,
            uses_chapkit=uses_chapkit,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return session.get(ConfiguredModelDB, db_id)


@router.delete(
    "/configured-models/{configuredModelId}",
    dependencies=[require(Permission.DELETE_MODELS)],
    tags=["Models"],
    summary="Retire a configured model",
)
def delete_configured_model(
    configured_model_id: Annotated[int, Path(alias="configuredModelId")], session: Session = Depends(get_session)
):
    """Soft-delete a configured model so pickers can hide it, while keeping the underlying row intact so historical backtests / predictions that reference it still resolve.

    The row stays in the database with ``archived=True`` and is still listed by
    ``GET /v1/crud/configured-models`` with that flag, so clients can name old runs. New
    backtests and predictions on it are rejected with 409. 404 if the id is unknown.
    """
    configured_model = session.get(ConfiguredModelDB, configured_model_id)
    if configured_model is None:
        raise HTTPException(status_code=404, detail="Configured model not found")
    configured_model.archived = True
    session.add(configured_model)
    session.commit()
    return {"message": "deleted"}


###########
# signals


@router.post(
    "/signals",
    dependencies=[require(Permission.WRITE_SIGNALS)],
    response_model=SignalIdsResponse,
    tags=["Signals"],
    summary="Record signals raised against a policy",
)
@api_experimental
def create_signals(request: SignalsCreate, session: Session = Depends(get_session)):
    """Record a batch of signals — one run raises many at once, so they are written together.

    Every signal names a level its policy actually defines; a level name only means
    something against its policy. Signals land in the `pending` state, waiting for a
    reviewer to clear them for dissemination. The batch is validated before anything is
    written, so it fails whole. A prediction raises at most one signal per org unit and
    period, carrying the most severe level breached. 422 if a policy, level or
    prediction is unknown, or the prediction already has a signal for that org unit and
    period.
    """
    # SignalCreate and Signal share SignalBase, so the row is the create body plus the
    # server-owned fields the service fills in.
    signals = [Signal(**entry.model_dump()) for entry in request.signals]
    try:
        created = signal_service.create_signals(session, signals)
    except signal_service.InvalidSignalError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    return SignalIdsResponse(ids=[signal.id for signal in created if signal.id is not None])


@router.get(
    "/signals",
    dependencies=[require(Permission.READ_SIGNALS)],
    response_model=list[SignalRead],
    tags=["Signals"],
    summary="Browse signals, or pull the review queue",
)
@api_experimental
def list_signals(
    signal_policy_id: Annotated[int | None, Query(alias="signalPolicyId")] = None,
    prediction_id: Annotated[int | None, Query(alias="predictionId")] = None,
    org_unit: Annotated[str | None, Query(alias="orgUnit")] = None,
    release_status: Annotated[SignalReleaseStatus | None, Query(alias="releaseStatus")] = None,
    session: Session = Depends(get_session),
):
    """List signals, narrowed by whichever filters you pass.

    `releaseStatus=pending` is the review queue: everything nobody has decided on yet.
    `releaseStatus=released` is what dissemination should be sending.
    """
    return signal_service.list_signals(
        session,
        signal_policy_id=signal_policy_id,
        prediction_id=prediction_id,
        org_unit=org_unit,
        release_status=release_status,
    )


@router.get(
    "/signals/{signalId}",
    dependencies=[require(Permission.READ_SIGNALS)],
    response_model=SignalRead,
    tags=["Signals"],
    summary="View one signal",
)
@api_experimental
def get_signal(
    signal_id: Annotated[int, Path(alias="signalId")],
    session: Session = Depends(get_session),
):
    """Read a single signal, including where it stands in the release gate. 404 if the id is unknown."""
    try:
        return signal_service.get_signal(session, signal_id)
    except signal_service.SignalNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@router.delete(
    "/signals/{signalId}",
    dependencies=[require(Permission.DELETE_SIGNALS)],
    tags=["Signals"],
    summary="Remove a signal",
)
@api_experimental
def delete_signal(
    signal_id: Annotated[int, Path(alias="signalId")],
    session: Session = Depends(get_session),
):
    """Delete a signal, e.g. one raised by a bad run, so its prediction or policy can be deleted.

    Refused with 409 once the signal is released: it has been cleared for dissemination
    and stays on record. 404 if the id is unknown.
    """
    try:
        signal_service.delete_signal(session, signal_id)
    except signal_service.SignalNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except signal_service.SignalReleasedError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    return {"message": "deleted"}


@router.post(
    "/signals/$set-release-status",
    dependencies=[require(Permission.APPROVE_SIGNALS)],
    response_model=list[SignalRead],
    tags=["Signals"],
    summary="Clear a set of signals for release, or withhold them",
)
@api_experimental
def set_signal_release_status(request: SignalReleaseStatusRequest, session: Session = Depends(get_session)):
    """Move a set of signals through the release gate in one go.

    Reviewers work through a queue and decide on several signals at a time, so the whole
    set is applied atomically — if any id is unknown, nothing is written and you get
    a 404. `released` clears them for dissemination; `withheld` records a deliberate
    decision not to release, so they do not come back around for another release review.

    This gate is about dissemination, not epidemiology: it says a human cleared the
    signal to go out, not that the outbreak turned out to be real.
    """
    try:
        return signal_service.set_release_status(
            session,
            signal_ids=request.signal_ids,
            release_status=request.release_status,
            reviewed_by=request.reviewed_by,
        )
    except signal_service.SignalNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except signal_service.InvalidSignalError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


# signal policies


@router.post(
    "/signal-policies",
    dependencies=[require(Permission.WRITE_SIGNALS)],
    response_model=DataBaseResponse,
    tags=["Signal Policies"],
    summary="Define the tiers at which forecasts raise signals",
)
@api_experimental
def create_signal_policy(request: SignalPolicyCreate, session: Session = Depends(get_session)):
    """Create a named ladder of signal levels — `level_1` and `level_2`, for example — that a prediction setup can be pointed at.

    Each level pairs an outbreak threshold (the same strategy and parameters
    `POST /v1/analytics/thresholds` takes, with a single threshold line) with the
    alarm threshold, the probability at or above which that tier fires, so one policy expresses a
    whole escalation ladder. Levels are ordered from least to most severe. 422 if the
    policy has no levels, an unnamed level, a level with more than one threshold line,
    or two levels sharing a name. Output codes must be non-empty and unique across
    all levels and the no-signal state. Codes do not affect severity ordering.
    Omitted level codes default to `1`, `2`, etc. in level order; no signal defaults to `0`.
    Each level may include a free-text `responseAction` describing what to do when it fires.
    """
    try:
        policy = signal_policy_service.create_signal_policy(
            session, name=request.name, levels=request.levels, no_signal_output_code=request.no_signal_output_code
        )
    except signal_policy_service.InvalidSignalPolicyError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    if policy.id is None:
        raise HTTPException(status_code=500, detail="SignalPolicy creation produced no id")
    return DataBaseResponse(id=policy.id)


@router.get(
    "/signal-policies",
    dependencies=[require(Permission.READ_SIGNALS)],
    response_model=list[SignalPolicyRead],
    tags=["Signal Policies"],
    summary="Browse saved signal policies",
)
@api_experimental
def list_signal_policies(session: Session = Depends(get_session)):
    """List every signal policy, so a UI can offer them when configuring a prediction setup."""
    return signal_policy_service.list_signal_policies(session)


@router.get(
    "/signal-policies/{signalPolicyId}",
    dependencies=[require(Permission.READ_SIGNALS)],
    response_model=SignalPolicyRead,
    tags=["Signal Policies"],
    summary="View one signal policy and its levels",
)
@api_experimental
def get_signal_policy(
    signal_policy_id: Annotated[int, Path(alias="signalPolicyId")],
    session: Session = Depends(get_session),
):
    """Read a policy's levels, including their current response actions.

    Resolve a signal's action using its `signalPolicyId` and `level` name.
    404 if the id is unknown.
    """
    try:
        return signal_policy_service.get_signal_policy(session, signal_policy_id)
    except signal_policy_service.SignalPolicyNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@router.patch(
    "/signal-policies/{signalPolicyId}",
    dependencies=[require(Permission.WRITE_SIGNALS)],
    response_model=SignalPolicyRead,
    tags=["Signal Policies"],
    summary="Update a policy's output codes and response actions",
)
@api_experimental
def update_signal_policy_codes(
    signal_policy_id: Annotated[int, Path(alias="signalPolicyId")],
    request: SignalPolicyCodesUpdate,
    session: Session = Depends(get_session),
):
    """Update codes and response actions by level name. Existing signals resolve to the current values through their policy.

    Omitted actions stay unchanged; null clears an action.

    Names, order and thresholds cannot change. The resulting codes must be non-empty
    and unique, including unchanged codes and no signal. 404 for an unknown policy;
    422 for unknown levels or invalid codes. Invalid updates leave the policy unchanged.
    """
    try:
        return signal_policy_service.update_signal_policy_codes(
            session,
            signal_policy_id,
            request.level_output_codes,
            request.level_response_actions,
            request.no_signal_output_code,
        )
    except signal_policy_service.SignalPolicyNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except signal_policy_service.InvalidSignalPolicyError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


@router.delete(
    "/signal-policies/{signalPolicyId}",
    dependencies=[require(Permission.DELETE_SIGNALS)],
    tags=["Signal Policies"],
    summary="Remove a signal policy",
)
@api_experimental
def delete_signal_policy(
    signal_policy_id: Annotated[int, Path(alias="signalPolicyId")],
    session: Session = Depends(get_session),
):
    """Delete a policy no prediction setup points at.

    Refused with 409 while a setup still references it, so a running forecast cannot
    lose the definition of what counts as a signal. 404 if the id is unknown.
    """
    try:
        signal_policy_service.delete_signal_policy(session, signal_policy_id)
    except signal_policy_service.SignalPolicyNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except signal_policy_service.SignalPolicyInUseError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    return {"message": "deleted"}


# prediction setups


@router.post(
    "/prediction-setups",
    dependencies=[require(Permission.WRITE_PREDICTION_SETUPS)],
    response_model=DataBaseResponse,
    tags=["Prediction Setups"],
    summary="Promote a backtest into a reusable prediction config",
)
def create_prediction_setup(
    request: PredictionSetupCreate, http_request: Request, session: Session = Depends(get_session)
):
    """Save a backtest as a prediction setup — a named configuration you can rerun on fresh data, either ad-hoc via ``/run`` or on a cron schedule.

    Use this after evaluating a model on historical data and deciding it's good enough
    to operationalise. A backtest can back at most one setup (1-to-1 link). 404 if the
    backtest is missing, 409 if it already has a setup, 422 if the cron expression or
    quantile targets are malformed.
    """
    if request.signal_policy_id is not None:
        ensure(http_request, Permission.WRITE_SIGNALS, "attaches a signal policy")
    try:
        setup = prediction_setup_service.create_prediction_setup(
            session,
            backtest_id=request.backtest_id,
            name=request.name,
            schedule_cron_expression=request.schedule_cron_expression,
            schedule_enabled=request.schedule_enabled,
            quantile_targets=request.quantile_targets,
            signal_policy_id=request.signal_policy_id,
        )
    except prediction_setup_service.BacktestNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except prediction_setup_service.SignalPolicyNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except prediction_setup_service.DuplicateSetupError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except prediction_setup_service.InvalidSetupError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    if setup.id is None:
        raise HTTPException(status_code=500, detail="PredictionSetup creation produced no id")
    return DataBaseResponse(id=setup.id)


@router.get(
    "/prediction-setups",
    dependencies=[require(Permission.READ_PREDICTION_SETUPS)],
    response_model=list[PredictionSetupRead],
    tags=["Prediction Setups"],
    summary="Browse saved prediction setups",
)
def list_prediction_setups(session: Session = Depends(get_session)):
    """List every prediction setup so you can manage them, run them ad-hoc, or check which backtests have been promoted into a recurring forecast.

    Lightweight listing: each entry carries the setup's schedule, target backtest, and
    quantile config, but not the predictions it has produced. Fetch a single setup by
    id to get those.
    """
    return prediction_setup_service.list_prediction_setups(session)


@router.get(
    "/prediction-setups/{predictionSetupId}",
    dependencies=[require(Permission.READ_PREDICTION_SETUPS)],
    response_model=PredictionSetupReadWithPredictions,
    tags=["Prediction Setups"],
    summary="View a prediction setup with its forecast history",
)
def get_prediction_setup(
    prediction_setup_id: Annotated[int, Path(alias="predictionSetupId")],
    session: Session = Depends(get_session),
):
    """Read a setup's configuration alongside every prediction it has produced, so a UI can show "what does this setup do" and "what has it actually forecast" on the same page.

    404 if the id is unknown.
    """
    try:
        return prediction_setup_service.get_prediction_setup(session, prediction_setup_id, include_predictions=True)
    except prediction_setup_service.PredictionSetupNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@router.get(
    "/prediction-setups/{predictionSetupId}/monitoring",
    dependencies=[require(Permission.READ_PREDICTION_SETUPS)],
    response_model=PredictionSetupMonitoring,
    tags=["Prediction Setups"],
    summary="Compare a prediction setup's live and backtest performance with a baseline model",
)
def get_prediction_setup_monitoring(
    prediction_setup_id: Annotated[int, Path(alias="predictionSetupId")],
    metric: Annotated[
        str, Query(description="Id of a metric with a comparison operator, as listed by the metrics endpoint.")
    ],
    baseline: Annotated[
        str | None,
        Query(
            description="Name of the baseline model to compare with, e.g. 'seasonal_shift_persistence'. Defaults to the "
            "installation's default baseline model."
        ),
    ] = None,
    session: Session = Depends(get_session),
):
    """Compare the setup's model with a baseline model on one metric, run by run, for both its backtest splits and its stored predictions.

    Every built-in baseline forecasts alongside each setup run, so any of them can be
    compared with. Each value is the metric's comparison with the baseline over the forecasts both
    models made, positive meaning better than the baseline. Backtest splits are compared
    with the baseline's backtest on the same specification, and each stored prediction
    with the baseline forecast made in the same run. Observed cases come from the setup's
    later runs, so a prediction is scored once a run after it has uploaded the observed
    values. Org units and horizons are pooled. Each point has the comparison for that run
    and the running comparison over all runs of the same source up to it. 404 if the
    setup is unknown, 422 if the metric is unknown, has no comparison operator, or cannot
    be computed for the setup's data, or if the baseline is not a built-in baseline model.
    """
    try:
        return prediction_monitoring_service.get_prediction_setup_monitoring(
            session, prediction_setup_id, metric, baseline
        )
    except prediction_setup_service.PredictionSetupNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except (prediction_monitoring_service.InvalidMetricError, prediction_monitoring_service.InvalidBaselineError) as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


@router.patch(
    "/prediction-setups/{predictionSetupId}",
    dependencies=[require(Permission.WRITE_PREDICTION_SETUPS)],
    response_model=PredictionSetupRead,
    tags=["Prediction Setups"],
    summary="Tweak a prediction setup's schedule or targets",
)
def update_prediction_setup(
    prediction_setup_id: Annotated[int, Path(alias="predictionSetupId")],
    request: PredictionSetupUpdate,
    http_request: Request,
    session: Session = Depends(get_session),
):
    """Adjust a setup without recreating it — pause or resume the schedule, change the cron expression, swap quantile targets, rename it.

    Only the fields you actually send are touched, so partial updates are safe. 404 if
    the id is unknown, 422 if the new values are malformed.
    """
    update_data = request.model_dump(exclude_unset=True, by_alias=False)
    if "signal_policy_id" in update_data:
        ensure(http_request, Permission.WRITE_SIGNALS, "changes the signal policy")
    try:
        return prediction_setup_service.update_prediction_setup(session, prediction_setup_id, update_data)
    except prediction_setup_service.PredictionSetupNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except prediction_setup_service.SignalPolicyNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except prediction_setup_service.InvalidSetupError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


def _cancel_jobs_for_prediction_setup(prediction_setup_id: int) -> None:
    """Cancel in-flight celery jobs tagged with this setup id and clear their Redis metadata.

    Called before deleting a PredictionSetup so a still-running job doesn't try to write
    `Prediction.prediction_setup_id=<deleted_id>` and fail the FK insert. Fails the delete
    with 503 if Redis is unreachable (we cannot guarantee the FK invariant otherwise); one
    stuck per-job cancel does not block the sweep.
    """
    try:
        keys: list[str] = redis.keys("job_meta:*")  # type: ignore[assignment]
    except Exception as e:
        logger.warning("Failed to sweep job metadata for prediction setup %d", prediction_setup_id, exc_info=True)
        raise HTTPException(
            status_code=503,
            detail="Cannot delete PredictionSetup: job-metadata store unavailable, retry later",
        ) from e
    for key in keys:
        meta: dict[str, str] = redis.hgetall(key)  # type: ignore[assignment]
        if meta.get(PREDICTION_SETUP_ID_JOB_META_KEY) != str(prediction_setup_id):
            continue
        task_id = key.split(":", 1)[1]
        if meta.get("status", "").lower() in {"pending", "started", "running"}:
            try:
                worker.get_job(task_id).cancel()
            except Exception:
                logger.warning(
                    "Failed to cancel job %s for prediction setup %d", task_id, prediction_setup_id, exc_info=True
                )
        redis.delete(key, f"job_request:{task_id}")


@router.delete(
    "/prediction-setups/{predictionSetupId}",
    dependencies=[require(Permission.DELETE_PREDICTION_SETUPS)],
    tags=["Prediction Setups"],
    summary="Retire a prediction setup",
)
def delete_prediction_setup(
    prediction_setup_id: Annotated[int, Path(alias="predictionSetupId")],
    session: Session = Depends(get_session),
):
    """Stop a setup from ever running again — cancels any in-flight jobs it has launched, then removes the setup row.

    Use this when a forecast workflow is being decommissioned. Cancellation of running
    jobs is essential here: a still-running job would otherwise try to write a
    foreign-key link to a deleted setup and crash. 404 if the id is unknown; 503 if
    Redis is unreachable (we can't safely cancel jobs in that case so the delete is
    refused).
    """
    # Verify existence first so a 404 doesn't waste a Redis sweep, then cancel in-flight
    # jobs BEFORE the DB delete — otherwise a still-running job would try to write
    # Prediction.prediction_setup_id=<deleted_id> and fail the FK insert.
    try:
        prediction_setup_service.get_prediction_setup(session, prediction_setup_id)
    except prediction_setup_service.PredictionSetupNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    _cancel_jobs_for_prediction_setup(prediction_setup_id)
    prediction_setup_service.delete_prediction_setup(session, prediction_setup_id)
    return {"message": "deleted"}


def _setup_horizon(setup: PredictionSetup) -> int:
    """The horizon of the setup's backtest, kept within the range the model supports."""
    return within_model_horizon(setup.backtest.specification.n_periods, setup.configured_model.model_template)


@router.post(
    "/prediction-setups/{predictionSetupId}/run",
    dependencies=[require(Permission.RUN_PREDICTIONS)],
    response_model=JobResponse,
    tags=["Prediction Setups"],
    summary="Run a prediction setup against fresh observations",
)
def run_prediction_setup(
    prediction_setup_id: Annotated[int, Path(alias="predictionSetupId")],
    request: RunPredictionSetupRequest,
    http_request: Request,
    original_request: dict = Depends(get_job_request),
    session: Session = Depends(get_session),
):
    """Run a forecast from a saved setup using observations supplied directly in the request body — the manual equivalent of what the cron schedule does automatically.

    Use this when you want to forecast ahead of the schedule (a new data drop has
    arrived, a model investigation, etc.). Returns a job id; track it via
    ``/v1/jobs/{id}`` or filter the jobs list with ``predictionSetupId`` to see every
    job this setup has launched. Returns 404 if the setup is unknown, 409 if its
    configured model has been archived, 422 if ``provided_data`` is empty, missing
    the backtest's target column, or of a different period type than the backtest
    dataset's masked ranges. Forecasts use the same target, future-weather provider and
    masked ranges as the backtest: the ranges are copied onto the run's new dataset.
    Without ``nPeriods``, they also use the backtest's horizon, kept within the range the
    model supports.
    """
    ensure(http_request, Permission.WRITE_DATASETS, "stores the observations as a dataset")
    try:
        setup = prediction_setup_service.get_prediction_setup(session, prediction_setup_id)
    except prediction_setup_service.PredictionSetupNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e

    if setup.configured_model is None:
        # Defensive: the schema makes configured_model NOT NULL via FK, so this should not happen
        # outside of a manually-corrupted DB. Translating to a 500 keeps the contract honest.
        raise HTTPException(status_code=500, detail="PredictionSetup has no configured_model")
    if setup.configured_model.archived:
        raise HTTPException(
            status_code=409,
            detail=f"Configured model '{setup.configured_model.name}' is archived",
        )
    model_id = setup.configured_model.name

    if not request.provided_data:
        raise HTTPException(status_code=422, detail="provided_data cannot be empty")

    target_column = setup.backtest.specification.target_column
    feature_names = list({entry.feature_name for entry in request.provided_data})
    reject_mask_indicator_input(feature_names)
    require_target_column(target_column, feature_names)
    dataclass = create_tsdataclass(feature_names)
    provided_data = observations_to_dataset(dataclass, request.provided_data, fill_missing=True)
    if "population" in feature_names:
        provided_data = provided_data.interpolate(["population"])
    provided_data, rejections = validate_full_dataset(feature_names, provided_data, target_column)
    if rejections:
        logger.warning(
            "%d observations rejected for prediction-setup %d",
            len(rejections),
            prediction_setup_id,
        )
    provided_data.set_polygons(FeatureCollectionModel.model_validate(request.geojson))

    # Inherit the backtest dataset's masked ranges, so predictions train under the same mask the
    # backtest was scored with. Only the ranges are copied; the observations are this run's own.
    masked_ranges = setup.backtest.dataset.masked_ranges or []
    check_masked_ranges_match(masked_ranges, provided_data, target_column)

    # Normalize dataset type server-side, matching analytics.make_prediction. Whatever the
    # client sent in `request.type` (e.g. chap-scheduler defaults to "forecasting") gets
    # overridden so the persisted dataset is consistently tagged "prediction" and shows
    # up in prediction-filtered UI/queries. Use a local instead of mutating the request.
    dataset_type = "prediction"
    dataset_info = DataSetCreateInfo(
        name=request.name, type=dataset_type, masked_ranges=masked_ranges, target_column=target_column
    ).model_dump()
    # Inherit the provider the setup's backtest was evaluated with, so a promoted
    # backtest predicts against the same future-weather source it was scored on.
    provider = setup.backtest.future_weather_provider
    if resolve_weather_provider(provider).leaks_future_data:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Prediction setup {prediction_setup_id} was evaluated with the '{provider}' future-weather "
                "provider, which reads the forecast window's own observations and so cannot forecast ahead. "
                "Re-run the backtest with a forecasting provider before running predictions from it."
            ),
        )
    prediction_params = PredictionParams(
        model_id=model_id,
        n_periods=_setup_horizon(setup) if request.n_periods is None else request.n_periods,
        future_weather_provider=provider,
    )
    job = worker.queue_db(
        wf.predict_pipeline_from_composite_dataset,
        feature_names,
        provided_data.model_dump(),
        request.name,
        dataset_create_info=dataset_info,
        prediction_params=prediction_params,
        prediction_setup_id=prediction_setup_id,
        configured_model_id=setup.configured_model_id,
        **{
            JOB_REQUEST_KW: original_request,
            JOB_TYPE_KW: JobType.PREDICTION,
            JOB_NAME_KW: request.name,
            JOB_METADATA_KW: model_job_metadata(
                setup.configured_model, prediction_params.model_dump(mode="json", exclude={"model_id"})
            ),
        },
    )
    return JobResponse(id=job.id)

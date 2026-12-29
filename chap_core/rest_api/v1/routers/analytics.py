import logging
from collections import defaultdict
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from pydantic import Field as PydanticField
from pydantic import ValidationError as PydanticValidationError
from pydantic_core import from_json, to_json
from sqlalchemy import String, cast
from sqlalchemy.orm import selectinload
from sqlmodel import Field, Session, col, select

import chap_core.rest_api.db_worker_functions as wf
from chap_core.api_types import (
    BacktestParams,
    BacktestParamsBase,
    DataList,
    EvaluationEntry,
    FeatureCollectionModel,
    PredictionEntry,
)
from chap_core.assessment.dataset_splitting import train_test_generator
from chap_core.assessment.flat_representations import DataDimension
from chap_core.assessment.outbreak_metrics import (
    OutbreakMetricKind,
    get_binary_outbreak_metrics,
    get_categorical_outbreak_metrics,
)
from chap_core.assessment.thresholds import list_threshold_strategies
from chap_core.assessment.thresholds.params import ThresholdParams
from chap_core.assessment.weather_providers import list_weather_providers
from chap_core.auth.permissions import Permission
from chap_core.database.base_tables import DBModel
from chap_core.database.database import SessionWrapper
from chap_core.database.dataset_manager import DataSetManager, period_type_of
from chap_core.database.dataset_tables import DataSet as DataSetTable
from chap_core.database.dataset_tables import DataSetCreateInfo, period_kind
from chap_core.database.model_templates_and_config_tables import ConfiguredModelDB, ModelTemplateDB
from chap_core.database.settings import Settings, SettingsManager
from chap_core.database.tables import (
    Backtest,
    BacktestForecast,
    BacktestRead,
    BacktestSpecification,
    Prediction,
    PredictionSamplesEntry,
    is_not_baseline_backtest,
)
from chap_core.datatypes import create_tsdataclass
from chap_core.hpo.search_space import search_space_errors, search_space_from_config
from chap_core.i18n import gettext
from chap_core.rest_api.authorization import ensure, require
from chap_core.services import threshold_service
from chap_core.services.dataset_validation import RESERVED_FIELDS
from chap_core.spatio_temporal_data.converters import observations_to_dataset
from chap_core.spatio_temporal_data.temporal_dataclass import DataSet
from chap_core.time_period import TimePeriod
from chap_core.time_period.date_util_wrapper import canonical_period_id

from ...celery_tasks import JOB_METADATA_KW, JOB_NAME_KW, JOB_REQUEST_KW, JOB_TYPE_KW, CeleryPool, JobType
from ...data_models import (
    BacktestCreate,
    BacktestDomain,
    BacktestJob,
    ChapDataSource,
    CovariateNameSuggestion,
    DatasetMakeRequest,
    ImportSummaryResponse,
    JobResponse,
    MakeBacktestRequest,
    MakeBacktestsRequest,
    MakeBacktestsResponse,
    MakeBacktestWithDataRequest,
    MakeHpoBacktestRequest,
    MakePredictionRequest,
    ObservationColumns,
    PredictionParams,
    ValidationError,
)
from .dependencies import (
    check_masked_ranges_match,
    get_job_model,
    get_job_request,
    get_session,
    get_settings_manager,
    model_job_metadata,
    reject_mask_indicator_input,
    require_dataset_target,
    require_target_column,
    within_model_horizon,
)

router = APIRouter(prefix="/analytics")

logger = logging.getLogger(__name__)
worker: CeleryPool[Any] = CeleryPool()


@router.post(
    "/make-dataset",
    dependencies=[require(Permission.WRITE_DATASETS)],
    response_model=ImportSummaryResponse,
    tags=["Datasets"],
    summary="Import observations as a reusable dataset",
)
def make_dataset(
    request: DatasetMakeRequest,
    original_request: dict = Depends(get_job_request),
    dry_run: bool = Query(
        False, description="If True, only run validation and do not import the dataset", alias="dryRun"
    ),
):
    """Persist observations (with polygons) as a named dataset you can reuse across backtests and predictions.

    Use this to turn a one-off batch of DHIS2 / file-based observations into something
    stored, so a single dataset can back multiple evaluations. Import happens in the
    background — the response gives you a job id plus a per-location rejection summary
    (validation runs synchronously, the harmonise-and-load step async). Poll
    ``/v1/jobs/{id}`` to know when the dataset is queryable. Pass ``dryRun=true`` to run
    validation only and get the rejection summary without queuing an import.

    ``targetColumn`` selects the column to predict (default ``disease_cases``). It is
    saved with the dataset and reused by its runs; a different target needs a new dataset.

    ``maskedRanges`` deletes data: ``disease_cases`` inside the ranges is stored as empty
    and the submitted values are not kept. They cannot be recovered or unmasked later.
    """
    return _queue_import(request, original_request, dry_run)


def read_dataset_to_import(
    request: DatasetMakeRequest, dry_run: bool
) -> tuple[list[str], DataSet, list[ValidationError]]:
    """The feature names, the dataset to store and the rejected locations of an import.

    Shared by make-dataset and the file upload, so both check and reject the same way.
    """
    feature_names, provided_data, rejections = _read_and_validate_dataset(request, dry_run)
    check_masked_ranges_match(request.masked_ranges, provided_data, request.target_column)
    if provided_data.locations():
        try:
            period_type_of(provided_data.period_range[0])
        except ValueError as e:
            raise HTTPException(status_code=422, detail=f"{e}. Use months or weeks.") from e
    return feature_names, provided_data, rejections


def _queue_import(request: DatasetMakeRequest, original_request: dict, dry_run: bool) -> ImportSummaryResponse:
    """Check the observations and polygons, then queue the import unless this is a dry run."""
    feature_names, provided_data, rejections = read_dataset_to_import(request, dry_run)
    imported_count = len(list(provided_data.locations()))
    if dry_run:
        return ImportSummaryResponse(id=None, imported_count=imported_count, rejected=rejections)
    request.type = "evaluation"

    job = worker.queue_db(
        wf.harmonize_and_add_dataset,
        feature_names,
        provided_data.model_dump(),
        request.name,
        request.type,
        data_sources=request.data_sources,
        masked_ranges=request.masked_ranges,
        target_column=request.target_column,
        **{
            JOB_REQUEST_KW: original_request,
            JOB_TYPE_KW: JobType.DATASET,
            JOB_NAME_KW: request.name,
            JOB_METADATA_KW: {
                "parameters": request.model_dump(
                    mode="json", exclude={"name", "geojson", "provided_data", "provided_data_columns"}
                )
            },
        },
    )

    return ImportSummaryResponse(id=job.id, imported_count=imported_count, rejected=rejections)


def _all_regions_rejected(rejections: list[ValidationError]) -> HTTPException:
    """A 400 in the same shape as `validate_full_dataset`'s, so clients can show the rejections."""
    return HTTPException(
        status_code=400,
        detail={
            "message": "All regions rejected. No data was imported.",
            "imported_count": 0,
            "rejected": [r.model_dump(by_alias=True) for r in rejections],
        },
    )


def _read_and_validate_dataset(request, dry_run: bool) -> tuple[list[str], DataSet, list[ValidationError]]:
    """Read the observations, drop locations with incomplete covariates, then drop locations without a polygon.

    Outside a dry run, an empty result raises. In a dry run, every rejection is returned instead
    (with an empty dataset) so the client can inspect the summary.
    """
    try:
        feature_names, provided_data = _read_dataset(request)
        provided_data, rejections = validate_full_dataset(feature_names, provided_data, request.target_column)
    except HTTPException as exc:
        if not dry_run or exc.status_code != 400:
            raise
        # Rejections, when present, were serialised by `validate_full_dataset` into
        # `exc.detail["rejected"]`. The empty-`provided_data` case in `_read_dataset`
        # raises with a plain-string detail and has no rejections to recover. If
        # either helper changes its detail shape, this branch must be updated.
        rejected: list = exc.detail.get("rejected", []) if isinstance(exc.detail, dict) else []
        return [], DataSet({}), [ValidationError.model_validate(r) for r in rejected]
    polygon_rejected = provided_data.set_polygons(FeatureCollectionModel.model_validate(request.geojson))
    rejections.extend(
        ValidationError(reason="Missing polygon in geojson", orgUnit=location, feature_name="polygon", time_periods=[])
        for location in polygon_rejected
    )
    if not dry_run and not provided_data.locations():
        raise _all_regions_rejected(rejections)
    return feature_names, provided_data, rejections


def _read_dataset(request):
    # Only make-dataset accepts columnar observations; create-backtest-with-data shares this reader.
    columns = getattr(request, "provided_data_columns", None)
    if not request.provided_data and (columns is None or not columns.org_unit):
        raise HTTPException(status_code=400, detail="No observation data provided.")
    if columns is not None:
        feature_names = list(columns.values)
    else:
        feature_names = list({entry.feature_name for entry in request.provided_data})
    reject_mask_indicator_input(feature_names)
    require_target_column(request.target_column, feature_names)
    dataclass = create_tsdataclass(feature_names)
    if columns is not None:
        provided_data = _columns_to_dataset(dataclass, columns)
    else:
        provided_data = observations_to_dataset(dataclass, request.provided_data, fill_missing=True)
    if "population" in feature_names:
        provided_data = provided_data.interpolate(["population"])
    return feature_names, provided_data


def _columns_to_dataset(dataclass, columns: ObservationColumns) -> DataSet:
    """Build the dataset straight from columnar observations, without one model per observation."""
    frame = pd.DataFrame(
        {
            "location": columns.org_unit,
            "time_period": columns.period,
            **{name: np.array(values, dtype=float) for name, values in columns.values.items()},
        }
    )
    # `2024W1`, `2024W01` and `2024-W01` are the same week, so compare periods in their parsed form.
    frame["time_period"] = frame["time_period"].map(
        {period: canonical_period_id(period) for period in set(columns.period)}
    )
    duplicated = frame.duplicated(["location", "time_period"])
    if duplicated.any():
        first = frame[duplicated].iloc[0]
        raise HTTPException(
            status_code=422,
            detail=f"providedDataColumns has more than one row for org unit {first.location!r}, "
            f"period {first.time_period!r}",
        )
    return DataSet.from_pandas(frame, dataclass, fill_missing=True)


def _find_locations_with_complete_covariates(
    dataset: DataSet, feature_names: list[str], target_name: str = "disease_cases"
) -> tuple[set[str], list[ValidationError]]:
    """Identify locations that have no NaN values in covariate features.

    Neither the target nor `disease_cases` is a covariate: runs replace `disease_cases` with the target.
    """
    locations_to_keep = set()
    rejected_list = []
    for location, data in dataset.items():
        for feature_name in feature_names:
            if feature_name in (target_name, "disease_cases"):
                continue
            isnan = np.isnan(getattr(data, feature_name))
            if np.any(isnan):
                isnan_ = [data.time_period[i].id for i in np.flatnonzero(isnan)]
                rejected_list.append(
                    ValidationError(
                        reason="Missing value for some/all time periods",
                        orgUnit=location,
                        feature_name=feature_name,
                        time_periods=isnan_,
                    )
                )
                break
        else:
            locations_to_keep.add(location)
    return locations_to_keep, rejected_list


def validate_full_dataset(
    feature_names, provided_data, target_name="disease_cases"
) -> tuple[DataSet, list[ValidationError]]:
    n_locations = len(provided_data.locations())
    locations_to_keep, rejected_list = _find_locations_with_complete_covariates(
        provided_data, feature_names, target_name
    )
    if not locations_to_keep:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "All regions rejected due to missing values",
                "imported_count": 0,
                "rejected": [r.model_dump(by_alias=True) for r in rejected_list],
            },
        )

    new_dataset = _filter_dataset_by_locations(provided_data, locations_to_keep)
    new_locations = list(new_dataset.locations())
    logger.info(
        f"Remaining dataset after validation: {len(new_locations)} (from {n_locations}) locations: {new_locations} "
    )
    assert len(new_locations), new_locations
    return new_dataset, rejected_list


def _find_locations_with_target_data(
    dataset: DataSet,
    target_name: str = "disease_cases",
) -> tuple[set[str], list[ValidationError]]:
    """Identify locations that have at least some non-NaN target data.

    Returns the set of locations to keep and validation errors for rejected ones.
    """
    locations_to_keep = set()
    rejected = []
    for location, data in dataset.items():
        target = getattr(data, target_name)
        if np.any(np.logical_not(np.isnan(target))):
            locations_to_keep.add(location)
        else:
            rejected.append(
                ValidationError(
                    reason="No disease data in the first training split",
                    orgUnit=location,
                    feature_name=target_name,
                    time_periods=[],
                )
            )
    return locations_to_keep, rejected


def _filter_dataset_by_locations(
    dataset: DataSet,
    locations_to_keep: set[str],
) -> DataSet:
    """Return a new dataset containing only the specified locations."""
    new_data = {location: data for location, data in dataset.items() if location in locations_to_keep}
    return dataset.__class__(new_data, polygons=dataset.polygons, metadata=dataset.metadata)


@router.get(
    "/compatible-backtests/{backtestId}",
    dependencies=[require(Permission.READ_BACKTESTS)],
    response_model=list[BacktestRead],
    tags=["Backtests"],
    summary="Find backtests that can be compared with this one",
)
def get_compatible_backtests(
    backtest_id: Annotated[int, Path(alias="backtestId")], session: Session = Depends(get_session)
):
    """Find every other backtest that shares at least one region and one split period with this one — i.e. backtests it makes sense to overlay or diff against in a plot.

    Use this to power a "compare to..." picker in the UI without offering choices that
    would produce empty intersections.
    """
    logger.info(f"Checking compatible backtests for {backtest_id}")
    backtest = session.get(Backtest, backtest_id)
    if backtest is None:
        raise HTTPException(status_code=404, detail="Backtest not found")
    org_units = set(backtest.org_units)
    split_periods = set(backtest.split_periods)
    res = session.exec(
        select(Backtest.id, Backtest.org_units, Backtest.split_periods)
        .join(BacktestSpecification)
        .where(
            Backtest.id != backtest_id,
            BacktestSpecification.target_column == backtest.specification.target_column,
            is_not_baseline_backtest(),
        )
    ).all()
    ids = [bt_id for bt_id, o, s in res if set(o) & org_units and set(s) & split_periods]
    backtests = session.exec(
        select(Backtest)
        .where(Backtest.id.in_(ids))  # type: ignore[union-attr, attr-defined]
        .options(
            selectinload(Backtest.specification),  # type: ignore[arg-type]
            selectinload(Backtest.dataset).defer(DataSetTable.geojson),  # type: ignore[arg-type]
            selectinload(Backtest.configured_model).selectinload(ConfiguredModelDB.model_template),  # type: ignore[arg-type]
        )
    ).all()
    return backtests


@router.get(
    "/backtest-overlap/{backtestId1}/{backtestId2}",
    dependencies=[require(Permission.READ_BACKTESTS)],
    response_model=BacktestDomain,
    tags=["Backtests"],
    summary="Inspect the shared regions and periods of two backtests",
)
def get_backtest_overlap(
    backtest_id1: Annotated[int, Path(alias="backtestId1")],
    backtest_id2: Annotated[int, Path(alias="backtestId2")],
    session: Session = Depends(get_session),
):
    """Get the regions and split periods two backtests have in common — the slice on which side-by-side comparison is even meaningful.

    Use this before building a side-by-side plot to know which axes are valid for both
    backtests. 404 if either id is unknown.
    """
    backtest1 = session.get(Backtest, backtest_id1)
    backtest2 = session.get(Backtest, backtest_id2)
    if backtest1 is None:
        raise HTTPException(status_code=404, detail=f"Backtest {backtest_id1} not found")
    if backtest2 is None:
        raise HTTPException(status_code=404, detail=f"Backtest {backtest_id2} not found")
    org_units1 = list(set(backtest1.org_units) & set(backtest2.org_units))
    split_periods1 = list(set(backtest1.split_periods) & set(backtest2.split_periods))
    return BacktestDomain(org_units=org_units1, split_periods=split_periods1)


@router.get(
    "/prediction-entry",
    dependencies=[require(Permission.READ_PREDICTIONS)],
    response_model=list[PredictionEntry],
    tags=["Predictions"],
    summary="Read forecast quantiles for a prediction (query parameter id)",
)
def get_prediction_entry(
    prediction_id: Annotated[int, Query(alias="predictionId")],
    quantiles: list[float] = Query(...),
    session: Session = Depends(get_session),
):
    """Pull the chosen quantiles (median, 10th and 90th percentile, ...) out of a prediction so they can be charted, exported, or fed back into DHIS2.

    Returns one entry per (period, region, quantile) tuple. Same response as
    ``GET /v1/analytics/prediction-entry/{predictionId}`` — only the parameter style
    differs; that variant takes the id in the path. 404 if the prediction id is unknown.
    """
    return _prediction_entries_response(session, prediction_id, quantiles)


def _forecast_quantiles(samples: list[list[float]], quantiles: list[float]) -> list[list[float]]:
    """Quantiles of each forecast's samples, one row per forecast.

    One ``np.quantile`` call per sample count instead of one per forecast and quantile:
    at facility scale that is 90,000 calls, which took several seconds.
    """
    result = np.empty((len(samples), len(quantiles)))
    rows_by_length: dict[int, list[int]] = defaultdict(list)
    for row, values in enumerate(samples):
        rows_by_length[len(values)].append(row)
    for rows in rows_by_length.values():
        stacked = np.array([samples[row] for row in rows], dtype=float)
        result[rows] = np.quantile(stacked, quantiles, axis=1).T
    return result.tolist()


def _decode_samples(texts: list[str]) -> list[list[float]]:
    """Parse the stored JSON sample lists in one call: per-row ``json.loads`` took 2.3 s for 126,000 forecasts, this 0.6 s."""
    return from_json("[" + ",".join(texts) + "]") if texts else []


def _prediction_entries_response(session: Session, prediction_id: int, quantiles: list[float]) -> Response:
    """The prediction-entry body, serialised in one step instead of one ``PredictionEntry`` per row."""
    if session.get(Prediction, prediction_id) is None:
        raise HTTPException(status_code=404, detail="Prediction not found")
    expr = (
        select(
            PredictionSamplesEntry.period,
            PredictionSamplesEntry.org_unit,
            cast(PredictionSamplesEntry.values, String),
        )
        .where(PredictionSamplesEntry.prediction_id == prediction_id)
        .order_by(col(PredictionSamplesEntry.id))
    )
    rows = session.connection().execute(expr).all()
    values = _forecast_quantiles(_decode_samples([samples for _, _, samples in rows]), quantiles)
    body = [
        {"orgUnit": org_unit, "period": period, "quantile": q, "value": value}
        for (period, org_unit, _), row_values in zip(rows, values, strict=True)
        for q, value in zip(quantiles, row_values, strict=True)
    ]
    return Response(content=to_json(body, inf_nan_mode="null"), media_type="application/json")


@router.get(
    "/evaluation-entry",
    dependencies=[require(Permission.READ_BACKTESTS)],
    response_model=list[EvaluationEntry],
    tags=["Backtests"],
    summary="Read forecast quantiles from a backtest",
)
def get_evaluation_entries(
    backtest_id: Annotated[int, Query(alias="backtestId")],
    quantiles: list[float] = Query(...),
    split_period: str = Query(None, alias="splitPeriod"),
    org_units: list[str] = Query(None, alias="orgUnits"),
    session: Session = Depends(get_session),
):
    """Pull the chosen quantiles from a backtest's forecasts so they can be charted, exported, or compared against actuals.

    Optionally narrow the slice with ``splitPeriod`` (a single training horizon) or
    ``orgUnits`` (specific regions). Passing ``orgUnits=["adm0"]`` collapses the result
    into one row per period — the sum over every region — which is what you want for
    national-level overlays. 404 if the backtest id is unknown.
    """
    return_summed = False
    if org_units is not None and len(org_units) == 1 and org_units[0] == "adm0":
        # returning sum of forecasts for all regions
        return_summed = True

    logger.info(
        f"Backtest ID: {backtest_id}, Quantiles: {quantiles}, Split Period: {split_period}, Org Units: {org_units} "
    )
    if backtest_id is not None:
        backtest = session.get(Backtest, backtest_id)
    if backtest is None:
        raise HTTPException(status_code=404, detail="Backtest not found")
    org_units_set: set[str] | None = None
    if org_units is not None:
        org_units_set = set(org_units)
        logger.info("Filtering evaluation entries to org_units: %s", org_units_set)

    cls = BacktestForecast
    expr = select(cls.period, cls.org_unit, cls.last_seen_period, cast(cls.values, String)).where(
        cls.backtest_id == backtest_id
    )
    if split_period:
        expr = expr.where(cls.last_seen_period == split_period)
    if org_units_set and not return_summed:
        expr = expr.where(col(cls.org_unit).in_(org_units_set))
    # Plain rows, not ORM objects: at facility scale the ORM load costs seconds.
    fetched = session.connection().execute(expr.order_by(col(cls.id))).all()
    decoded = _decode_samples([text for *_, text in fetched])
    rows: list[tuple[str, str, str, list[float]]] = [
        (period, org_unit, last_seen_period, samples)
        for (period, org_unit, last_seen_period, _), samples in zip(fetched, decoded, strict=True)
    ]

    if return_summed:
        # sum forecasts over all regions
        summed_forecasts: dict[tuple[str, str], Any] = {}
        for period, _, last_seen_period, values in rows:
            key = (period, last_seen_period)
            if key not in summed_forecasts:
                summed_forecasts[key] = np.zeros(len(values))
            summed_forecasts[key] += np.array(values)
        rows = [
            (period, "adm0", last_seen, summed.tolist()) for (period, last_seen), summed in summed_forecasts.items()
        ]

    quantile_values = _forecast_quantiles([samples for *_, samples in rows], quantiles)
    body = [
        {"orgUnit": org_unit, "period": period, "quantile": q, "value": value, "splitPeriod": last_seen_period}
        for (period, org_unit, last_seen_period, _), row_values in zip(rows, quantile_values, strict=True)
        for q, value in zip(quantiles, row_values, strict=True)
    ]
    return Response(content=to_json(body, inf_nan_mode="null"), media_type="application/json")


@router.post(
    "/create-backtest",
    dependencies=[require(Permission.RUN_BACKTESTS)],
    response_model=JobResponse,
    tags=["Backtests"],
    summary="Run a backtest against a stored dataset",
)
def create_backtest(
    request: MakeBacktestRequest,
    original_request: dict = Depends(get_job_request),
    session: Session = Depends(get_session),
    settings_manager: SettingsManager = Depends(get_settings_manager),
):
    """Train and evaluate a configured model on a dataset that's already been imported, producing a backtest you can score, plot, or promote into a prediction setup.

    Runs asynchronously; you get a job id and poll ``/v1/jobs/{id}`` (or
    ``/v1/jobs/{id}/evaluation_result`` once finished) to find the resulting backtest.
    Uses the dataset's saved target. A supplied targetColumn must match it, otherwise returns 422.
    Returns 404 if the referenced dataset does not exist, and 409 if the configured model has been deleted.
    """
    stored_dataset = session.get(DataSetTable, request.dataset_id)
    if stored_dataset is None:
        raise HTTPException(status_code=404, detail=f"Dataset {request.dataset_id} not found")
    target_column = require_dataset_target(stored_dataset, request.target_column)
    params = _resolve_backtest_params(settings_manager.get(), request, stored_dataset.period_type)
    if stored_dataset.masked_ranges:
        try:
            wf.check_backtest_on_masked_dataset(
                session,
                request.dataset_id,
                params.n_periods,
                params.n_splits,
                params.stride,
            )
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
    model = get_job_model(session, request.model_id)
    job = worker.queue_db(
        wf.run_backtest,
        BacktestCreate(name=request.name, dataset_id=request.dataset_id, model_id=model.id),
        **params.model_dump(),
        target_column=target_column,
        queue_baselines=True,
        **{
            JOB_REQUEST_KW: original_request,
            JOB_TYPE_KW: JobType.EVALUATION_LEGACY,
            JOB_NAME_KW: request.name,
            JOB_METADATA_KW: model_job_metadata(
                model,
                {**params.model_dump(mode="json"), "target_column": target_column},
                request.dataset_id,
            ),
        },
    )

    return JobResponse(id=job.id)


@router.post(
    "/create-hpo-backtest",
    dependencies=[require(Permission.RUN_BACKTESTS)],
    response_model=JobResponse,
    tags=["Backtests"],
    summary="Optimize a model and evaluate it against an existing backtest specification",
)
def create_hpo_backtest(
    request: MakeHpoBacktestRequest,
    original_request: dict = Depends(get_job_request),
    session: Session = Depends(get_session),
):
    template = session.get(ModelTemplateDB, request.model_template_id)
    if template is None:
        raise HTTPException(status_code=404, detail=f"Model template {request.model_template_id} not found")
    specification = session.get(BacktestSpecification, request.backtest_specification_id)
    if specification is None:
        raise HTTPException(
            status_code=404, detail=f"Backtest specification {request.backtest_specification_id} not found"
        )
    if template.archived:
        raise HTTPException(status_code=409, detail=f"Model template {request.model_template_id} is archived")
    if not template.hpo_search_space:
        raise HTTPException(
            status_code=422, detail=f"Model template {request.model_template_id} has no HPO search space"
        )
    try:
        errors = search_space_errors(search_space_from_config(template.hpo_search_space), template.user_options)
    except ValueError as e:
        errors = [str(e)]
    if errors:
        raise HTTPException(
            status_code=422,
            detail=f"HPO search space of model template {request.model_template_id} is invalid: " + "; ".join(errors),
        )
    if request.additional_continuous_covariates and not template.allow_free_additional_continuous_covariates:
        raise HTTPException(
            status_code=422,
            detail=f"Model template {request.model_template_id} does not allow additional continuous covariates",
        )
    stored_dataset = session.get(DataSetTable, specification.dataset_id)
    if stored_dataset is None:
        raise HTTPException(status_code=404, detail=f"Dataset {specification.dataset_id} not found")
    require_dataset_target(stored_dataset, specification.target_column)
    if stored_dataset.masked_ranges:
        try:
            wf.check_backtest_on_masked_dataset(
                session,
                specification.dataset_id,
                specification.n_periods,
                specification.n_splits,
                specification.stride,
            )
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
    job = worker.queue_db(
        wf.run_hpo_backtest,
        request,
        **{
            JOB_REQUEST_KW: original_request,
            JOB_TYPE_KW: JobType.EVALUATION_LEGACY,  # maybe change
            JOB_NAME_KW: request.name,
            JOB_METADATA_KW: {
                "model_version": template.version,
                "dataset_id": specification.dataset_id,
                "parameters": {
                    "model_template_id": template.id,
                    "backtest_specification_id": specification.id,
                    "target_column": specification.target_column,
                    "n_periods": specification.n_periods,
                    "n_splits": specification.n_splits,
                    "stride": specification.stride,
                    "n_retrain": specification.n_retrain,
                    "future_weather_provider": specification.future_weather_provider,
                    "n_trials": request.n_trials,
                    "additional_continuous_covariates": request.additional_continuous_covariates,
                },
            },
        },
    )

    return JobResponse(id=job.id)


@router.post(
    "/create-backtests",
    dependencies=[require(Permission.RUN_BACKTESTS)],
    response_model=MakeBacktestsResponse,
    tags=["Backtests"],
    summary="Run several configured models under one evaluation specification",
)
def create_backtests(
    request: MakeBacktestsRequest,
    original_request: dict = Depends(get_job_request),
    session: Session = Depends(get_session),
    settings_manager: SettingsManager = Depends(get_settings_manager),
):
    """Evaluate a set of configured models on one stored dataset with one set of parameters, so the resulting backtests are comparable by construction.

    The specification is resolved up front and one job is queued per model; a model
    failing does not affect the others. The response carries the specification id, under
    which every backtest of the run files, so the results can be fetched from
    ``GET /v1/crud/backtest-specifications/{id}`` without a second lookup, plus one job id
    per model to poll via ``/v1/jobs/{id}``. 404 if the dataset or a model does not exist,
    Uses the dataset's saved target. Returns 422 if a supplied targetColumn differs from it
    or no org unit has target data left to train on.
    """
    stored_dataset = session.get(DataSetTable, request.dataset_id)
    if stored_dataset is None:
        raise HTTPException(status_code=404, detail=f"Dataset {request.dataset_id} not found")
    wrapper = SessionWrapper(session=session)
    target_column = require_dataset_target(stored_dataset, request.target_column)
    params = _resolve_backtest_params(settings_manager.get(), request, stored_dataset.period_type)
    models = [get_job_model(session, model_id) for model_id in request.model_ids]
    try:
        dataset, _ = wf.load_masked_dataset(session, request.dataset_id)
        _, specification = wf.resolve_backtest_specification(
            wrapper, dataset, request.dataset_id, params, target_column=target_column
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    jobs = []
    for model in models:
        assert model.id is not None
        name = f"{request.name}/{model.name}"
        job = worker.queue_db(
            wf.run_backtest,
            BacktestCreate(name=name, dataset_id=request.dataset_id, model_id=model.id),
            **params.model_dump(),
            target_column=target_column,
            queue_baselines=True,
            **{
                JOB_REQUEST_KW: original_request,
                JOB_TYPE_KW: JobType.EVALUATION_LEGACY,
                JOB_NAME_KW: name,
                JOB_METADATA_KW: model_job_metadata(
                    model,
                    {**params.model_dump(mode="json"), "target_column": target_column},
                    request.dataset_id,
                ),
            },
        )
        jobs.append(BacktestJob(configured_model_id=model.id, job_id=job.id))
    assert specification.id is not None
    return MakeBacktestsResponse(specification_id=specification.id, jobs=jobs)


@router.post(
    "/make-prediction",
    dependencies=[require(Permission.RUN_PREDICTIONS)],
    response_model=JobResponse,
    tags=["Predictions"],
    deprecated=True,
    summary="Run a one-off forecast from inline data (deprecated, use prediction setups)",
)
def make_prediction(
    request: MakePredictionRequest,
    http_request: Request,
    original_request: dict = Depends(get_job_request),
    session: Session = Depends(get_session),
    settings_manager: SettingsManager = Depends(get_settings_manager),
):
    """Run a forecast against observations supplied directly in the request body — no stored dataset needed.

    Deprecated: use ``POST /v1/crud/prediction-setups/{predictionSetupId}/run`` instead.
    Predictions made here are not linked to a prediction setup, so they cannot be
    monitored against observed cases.

    Forecasting happens in the background; the response carries a job id you poll via
    ``/v1/jobs/{id}`` for the result. Without ``nPeriods``, the stored default
    for the data's period type is used, kept within the range the model supports.
    """
    ensure(http_request, Permission.WRITE_DATASETS, "stores the observations as a dataset")
    request.type = "prediction"
    feature_names = list({entry.feature_name for entry in request.provided_data})
    reject_mask_indicator_input(feature_names)
    require_target_column(request.target_column, feature_names)
    dataclass = create_tsdataclass(feature_names)
    provided_data = observations_to_dataset(dataclass, request.provided_data, fill_missing=True)
    if "population" in feature_names:
        provided_data = provided_data.interpolate(["population"])
    model = get_job_model(session, request.model_id)
    n_periods = request.n_periods
    if n_periods is None:
        try:
            period_type = period_type_of(provided_data.period_range[0])
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
        stored_default = settings_manager.get().backtest_params(period_type).n_periods
        n_periods = within_model_horizon(stored_default, model.model_template)
    provided_data, _rejections = validate_full_dataset(feature_names, provided_data, request.target_column)
    provided_data.set_polygons(FeatureCollectionModel.model_validate(request.geojson))
    dump = request.model_dump()
    dataset_info = DataSetCreateInfo(**dump).model_dump()
    prediction_params = PredictionParams(**(dump | {"n_periods": n_periods}))
    job = worker.queue_db(
        wf.predict_pipeline_from_composite_dataset,
        feature_names,
        provided_data.model_dump(),
        request.name,
        dataset_create_info=dataset_info,
        prediction_params=prediction_params,
        configured_model_id=model.id,
        **{
            JOB_REQUEST_KW: original_request,
            JOB_TYPE_KW: JobType.PREDICTION,
            JOB_NAME_KW: request.name,
            JOB_METADATA_KW: model_job_metadata(model, prediction_params.model_dump(mode="json", exclude={"model_id"})),
        },
    )
    return JobResponse(id=job.id)


@router.get(
    "/prediction-entry/{predictionId}",
    dependencies=[require(Permission.READ_PREDICTIONS)],
    response_model=list[PredictionEntry],
    tags=["Predictions"],
    summary="Read forecast quantiles for a prediction (path parameter id)",
)
def get_prediction_entries(
    prediction_id: Annotated[int, Path(alias="predictionId")],
    quantiles: list[float] = Query(...),
    session: Session = Depends(get_session),
):
    """Path-parameter variant of ``GET /v1/analytics/prediction-entry`` for callers that prefer the id in the URL.

    Same forecast-quantile response — pick whichever URL shape your client tooling
    handles more naturally. 404 if the prediction id is unknown.
    """
    return _prediction_entries_response(session, prediction_id, quantiles)


@router.get(
    "/actual-cases/{backtestId}",
    dependencies=[require(Permission.READ_BACKTESTS)],
    response_model=DataList,
    tags=["Backtests"],
    name="get_actual_cases_alias",
    summary="Read the observed disease cases a backtest was scored against",
)
@router.get(
    "/actualCases/{backtestId}",
    dependencies=[require(Permission.READ_BACKTESTS)],
    response_model=DataList,
    tags=["Backtests"],
    deprecated=True,
    summary="Deprecated camelCase alias of /actual-cases/{backtestId}",
    description=(
        "Deprecated camelCase alias of ``GET /v1/analytics/actual-cases/{backtestId}``. "
        "Behaviour is identical; new integrations should call the kebab-case path, which "
        "matches the rest of the API's URL style."
    ),
)
def get_actual_cases(
    backtest_id: Annotated[int, Path(alias="backtestId")],
    org_units: list[str] = Query(None, alias="orgUnits"),
    is_dataset_id: bool = Query(False, alias="isDatasetId"),
    start_period: str | None = Query(
        None,
        alias="startPeriod",
        description="First period to return, inclusive, such as `2023W01` or `202301`. Omit for no lower bound.",
    ),
    end_period: str | None = Query(
        None,
        alias="endPeriod",
        description="Last period to return, inclusive, of the same period type as the dataset. Omit for no upper bound.",
    ),
    session: Session = Depends(get_session),
):
    """Pull the actual target series from the dataset that backs a backtest, so a plot can show forecast vs. reality on the same axes.

    Filter to specific regions with ``orgUnits``, or pass ``orgUnits=["adm0"]`` to get
    one summed series across every region (useful for national-level views). Set
    ``isDatasetId=true`` to skip the backtest lookup and read directly from a dataset
    id. Limit the periods with ``startPeriod`` and ``endPeriod``, both inclusive and in
    the dataset's period type; a range with no observations returns an empty list.
    404 if the backtest, or with ``isDatasetId=true`` the dataset, is unknown, or if no
    range is given and the dataset has no observations of the target for the requested
    regions. 422 if a period cannot be parsed, is of another period type than the
    dataset's, or ``startPeriod`` is after ``endPeriod``.
    """
    if not is_dataset_id:
        backtest = session.get(Backtest, backtest_id)
        if backtest is None:
            raise HTTPException(status_code=404, detail="Backtest not found")
        dataset = backtest.dataset
        target_column = backtest.specification.target_column
    else:
        found = session.get(DataSetTable, backtest_id)
        if found is None:
            raise HTTPException(status_code=404, detail="Dataset not found")
        dataset = found
        target_column = dataset.target_column
    dataset_id = dataset.id
    assert dataset_id is not None
    manager = DataSetManager(session)
    has_range = start_period is not None or end_period is not None
    if has_range:
        start_period, end_period = _period_range_ids(manager, dataset, start_period, end_period)
    if org_units == ["adm0"]:
        # One series summed over every region, computed in the database (CLIM-1790).
        summed = manager.summed_feature_values(
            dataset_id, target_column, start_period=start_period, end_period=end_period
        )
        data = [{"pe": period, "ou": "adm0", "value": total} for period, total in summed]
    else:
        rows = manager.feature_values(
            dataset_id, target_column, org_units=org_units, start_period=start_period, end_period=end_period
        )
        data = [{"pe": period, "ou": org_unit, "value": value} for period, org_unit, value in rows]
    logger.info("Actual cases for dataset %s: %d values", dataset_id, len(data))
    if not data and not has_range:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} has no {target_column} observations")
    # Plain dicts serialised in one call instead of a DataElement per row: building the
    # models took over a second for a facility-scale dataset (CLIM-1876). NaN and infinity
    # become null, since JSON has no literal for them.
    body = {"featureId": target_column, "dhis2Id": target_column, "data": data}
    return Response(content=to_json(body, inf_nan_mode="null"), media_type="application/json")


def _period_range_ids(
    manager: DataSetManager, dataset: DataSetTable, start: str | None, end: str | None
) -> tuple[str | None, str | None]:
    """Turn requested range bounds into stored period ids, checked against the dataset's period type.

    The type comes from the dataset's ``first_period``, which tells Monday and Sunday weeks apart.
    Datasets saved before Chap v1.1.0 have none, so one stored observation is read instead (CLIM-1949).
    """
    assert dataset.id is not None
    stored = dataset.first_period or manager.any_period(dataset.id)
    dataset_kind = period_kind(TimePeriod.parse(stored)) if stored is not None else None
    parsed: list[TimePeriod | None] = []
    for name, value in (("startPeriod", start), ("endPeriod", end)):
        if value is None:
            parsed.append(None)
            continue
        try:
            period = TimePeriod.parse(value)
        except Exception as e:  # TimePeriod.parse raises several unrelated error types for bad input
            raise HTTPException(status_code=422, detail=f"{name} '{value}' is not a period id") from e
        if dataset_kind is not None and period_kind(period) != dataset_kind:
            raise HTTPException(
                status_code=422,
                detail=f"{name} '{value}' is a {period_kind(period)}, but the dataset has {dataset_kind} periods",
            )
        parsed.append(period)
    first, last = parsed
    if first is not None and last is not None and first > last:
        raise HTTPException(status_code=422, detail=f"startPeriod '{start}' is after endPeriod '{end}'")
    return (first.id if first else None, last.id if last else None)


data_sources = [
    ChapDataSource(
        name="mean_2m_air_temperature",
        display_name="Mean 2m Air Temperature",
        supported_features=["mean_temperature"],
        description="Average air temperature at 2m height (daily average)",
        dataset="era5",
    ),
    ChapDataSource(
        name="minimum_2m_air_temperature",
        display_name="Minimum 2m Air Temperature",
        supported_features=[""],
        description="Minimum air temperature at 2m height (daily minimum)",
        dataset="era5",
    ),
    ChapDataSource(
        name="maximum_2m_air_temperature",
        display_name="Maximum 2m Air Temperature",
        supported_features=[""],
        description="Maximum air temperature at 2m height (daily maximum)",
        dataset="era5",
    ),
    ChapDataSource(
        name="dewpoint_2m_temperature",
        display_name="Dewpoint 2m Temperature",
        supported_features=[""],
        description="Dewpoint temperature at 2m height (daily average)",
        dataset="era5",
    ),
    ChapDataSource(
        name="total_precipitation",
        display_name="Total Precipitation",
        supported_features=["rainfall"],
        description="Total precipitation (daily sums)",
        dataset="era5",
    ),
    ChapDataSource(
        name="surface_pressure",
        display_name="Surface Pressure",
        supported_features=["surface_pressure"],
        description="Surface pressure (daily average)",
        dataset="era5",
    ),
    ChapDataSource(
        name="mean_sea_level_pressure",
        display_name="Mean Sea Level Pressure",
        supported_features=["mean_sea_level_pressure"],
        description="Mean sea level pressure (daily average)",
        dataset="era5",
    ),
    ChapDataSource(
        name="u_component_of_wind_10m",
        display_name="U Component of Wind 10m",
        supported_features=["u_component_of_wind_10m"],
        description="10m u-component of wind (daily average)",
        dataset="era5",
    ),
    ChapDataSource(
        name="v_component_of_wind_10m",
        display_name="V Component of Wind 10m",
        supported_features=["v_component_of_wind_10m"],
        description="10m v-component of wind (daily average)",
        dataset="era5",
    ),
]


@router.get(
    "/data-sources",
    dependencies=[require(Permission.READ_SETTINGS)],
    response_model=list[ChapDataSource],
    tags=["Datasets"],
    summary="Discover which external data sources can feed a dataset",
)
def get_data_sources() -> list[ChapDataSource]:
    """List the external covariate sources CHAP knows about (ERA5 temperature, precipitation, ...) and the dataset features each one maps to.

    Use this to power a data-source picker when authoring a dataset or a prediction
    setup, so users can pick covariates by what they cover rather than by their internal
    identifier.
    """
    return data_sources


STANDARD_COVARIATE_NAMES = [
    "disease_cases",
    "rainfall",
    "mean_temperature",
    "population",
]


# Reserved columns that come from an observation's period / org-unit fields rather than
# being a named data column the user fills in. Unlike those, `disease_cases` is suggestable.
STRUCTURAL_FIELDS = RESERVED_FIELDS - {"disease_cases"}


@router.get(
    "/covariate-names",
    dependencies=[require(Permission.READ_SETTINGS)],
    response_model=list[CovariateNameSuggestion],
    tags=["Datasets"],
    summary="Suggest covariate names for a model-independent dataset",
)
def get_covariate_names(session: Session = Depends(get_session)) -> list[CovariateNameSuggestion]:
    """List covariate names to offer when naming the columns of a dataset that is not tied to a model.

    Models only run on a dataset whose covariate names match the names they ask for
    verbatim, so picking a suggested name is what makes a dataset reusable across models.
    The list is the union of three sources: CHAP's standard names; for every live model
    template, its required covariates plus the name of its target column (usually
    ``disease_cases``, but a template may call it something else); and for every live
    configured model, the extra continuous covariates its configuration adds on top of the
    template. ``requiredBy`` names the templates and configured models that need each
    name. Free-text names are still allowed when creating a dataset.
    """
    required_by: dict[str, set[str]] = {name: set() for name in STANDARD_COVARIATE_NAMES}
    templates = session.exec(select(ModelTemplateDB).where(ModelTemplateDB.is_live == True)).all()
    for template in templates:
        for name in [*template.required_covariates, template.target]:
            if name in STRUCTURAL_FIELDS:
                continue
            required_by.setdefault(name, set()).add(template.name)
    configured_models = session.exec(
        select(ConfiguredModelDB).where(ConfiguredModelDB.is_live == True, ConfiguredModelDB.archived == False)
    ).all()
    for configured_model in configured_models:
        for name in configured_model.additional_continuous_covariates:
            if name in STRUCTURAL_FIELDS:
                continue
            required_by.setdefault(name, set()).add(configured_model.name)
    return [
        CovariateNameSuggestion(name=name, standard=name in STANDARD_COVARIATE_NAMES, required_by=sorted(models))
        for name, models in required_by.items()
    ]


@router.post(
    "/create-backtest-with-data/",
    dependencies=[require(Permission.RUN_BACKTESTS)],
    response_model=ImportSummaryResponse,
    tags=["Backtests"],
    deprecated=True,
    summary="Run a backtest from inline data (deprecated, use make-dataset then create-backtests)",
)
def create_backtest_with_data(
    request: MakeBacktestWithDataRequest,
    http_request: Request,
    original_request: dict = Depends(get_job_request),
    dry_run: bool = Query(
        False, description="If True, only run validation and do not create a backtest", alias="dryRun"
    ),
    session: Session = Depends(get_session),
    settings_manager: SettingsManager = Depends(get_settings_manager),
):
    """Train and evaluate a model on observations supplied directly in the request body, without first creating a reusable dataset.

    Deprecated: import observations with ``POST /v1/analytics/make-dataset`` instead.
    For a real import, poll ``GET /v1/jobs/{id}`` until it succeeds, read the dataset id
    from ``GET /v1/jobs/{id}/database_result``, then pass it as ``datasetId`` to
    ``POST /v1/analytics/create-backtests``. Its ``dryRun=true`` option validates the
    observations only; it does not report regions the backtest would drop for having no
    target data in the training windows. Those regions are missing from ``orgUnits`` in
    ``GET /v1/crud/backtest-specifications/{id}``.

    This endpoint remains available for older clients and will be removed in a later release.
    Pass ``dryRun=true`` to validate only; a real run returns a job id to poll via ``/v1/jobs/{id}``.
    """
    if not dry_run:
        ensure(http_request, Permission.WRITE_DATASETS, "stores the observations as a dataset")
    feature_names, provided_data_processed, rejections = _read_and_validate_dataset(request, dry_run)
    if dry_run and not provided_data_processed.locations():
        return ImportSummaryResponse(id=None, imported_count=0, rejected=rejections)
    try:
        period_type = period_type_of(provided_data_processed.period_range[0])
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    backtest_params = _resolve_backtest_params(settings_manager.get(), request, period_type)
    train_set, _ = train_test_generator(
        provided_data_processed, backtest_params.n_periods, backtest_params.n_splits, stride=backtest_params.stride
    )
    locations_to_keep, target_rejections = _find_locations_with_target_data(train_set, request.target_column)
    provided_data_processed = _filter_dataset_by_locations(provided_data_processed, locations_to_keep)
    rejections.extend(target_rejections)
    imported_count = len(list(provided_data_processed.locations()))
    if dry_run:
        return ImportSummaryResponse(id=None, imported_count=imported_count, rejected=rejections)

    if imported_count == 0:
        raise _all_regions_rejected(rejections)

    logger.info(
        f"Creating backtest with data: {request.name}, model_id: {request.model_id} on {len(list(provided_data_processed.locations()))} locations"
    )
    model = get_job_model(session, request.model_id)
    bt_params = backtest_params.model_dump()
    dataset_create_info = DataSetCreateInfo(**request.model_dump()).model_dump()
    dataset_create_info["type"] = "evaluation"
    job = worker.queue_db(
        wf.run_backtest_from_dataset,
        feature_names=feature_names,
        provided_data_model_dump=provided_data_processed.model_dump(),
        dataset_info=dataset_create_info,
        backtest_name=request.name,
        model_id=model.id,
        backtest_params=bt_params,
        queue_baselines=True,
        **{
            JOB_REQUEST_KW: original_request,
            JOB_TYPE_KW: JobType.EVALUATION,
            JOB_NAME_KW: request.name,
            JOB_METADATA_KW: model_job_metadata(model, bt_params),
        },
    )
    job_id = job.id
    return ImportSummaryResponse(id=job_id, imported_count=imported_count, rejected=rejections)


class ThresholdRequest(DBModel):
    """Request body for computing thresholds (endemic channel) for a dataset."""

    dataset_id: int = Field(description="Primary key of the dataset to compute thresholds from.")
    period_ids: list[str] = Field(description='Periods to produce thresholds for, e.g. `["2024-01", "2024-02"]`.')
    locations: list[str] | None = Field(
        default=None,
        description="Optional locations to restrict the result to. When omitted or empty, every location in the dataset is returned.",
    )
    # pydantic's Field, not sqlmodel's: sqlmodel.Field drops the union's discriminator metadata
    params: ThresholdParams = PydanticField(
        description="Strategy-specific parameters; the `type` field selects the strategy."
    )


class ThresholdEntry(DBModel):
    """Computed threshold lines for a single (period, location)."""

    period: str = Field(description="Period the thresholds apply to.")
    location: str = Field(description="Location the thresholds apply to.")
    values: list[float | None] = Field(
        description="One threshold per line, in the same order as the response's `lines`. "
        "An element is `null` when that line could not be computed for this (period, location)."
    )


class ThresholdResponse(DBModel):
    """Threshold lines for every requested (period, location), with the resolved params echoed back."""

    params: ThresholdParams = PydanticField(
        description="The resolved parameters the thresholds were computed with, defaults applied."
    )
    lines: list[float] = Field(
        description="The line parameter value each threshold was computed from (a quantile, a std multiplier, ...), "
        "one per line, in the order of every entry's `values`. A scalar or default request yields one element."
    )
    entries: list[ThresholdEntry] = Field(
        description="One entry per requested (period, location), including combinations no threshold "
        "could be computed for, whose `values` are then `null`."
    )


class ThresholdStrategyInfo(DBModel):
    """Catalogue entry for one registered threshold strategy."""

    id: str = Field(description="Canonical strategy identifier used in request bodies.")
    display_name: str = Field(description="Human-friendly strategy name shown in pickers.")
    description: str = Field(default="", description="Short paragraph explaining what the strategy computes.")


def _resolve_backtest_params(
    settings: Settings, request: BacktestParamsBase, period_type: str | None
) -> BacktestParams:
    """Apply saved defaults only to omitted parameters, then validate the resolved combination."""
    defaults = settings.backtest_params(period_type).model_dump()
    explicit = request.model_dump(include=set(BacktestParams.model_fields), exclude_unset=True)
    try:
        return BacktestParams(**(defaults | explicit))
    except PydanticValidationError as e:
        raise RequestValidationError(
            [{**error, "loc": ("body", *error["loc"])} for error in e.errors(include_url=False)]
        ) from e


class BacktestParameterInfo(DBModel):
    """Default value and display metadata for one backtest parameter."""

    name: str = Field(description="CamelCase parameter name used in request bodies.")
    label: str = Field(description="Human-friendly label shown in forms.")
    description: str = Field(description="Short help text for the parameter.")
    default: int | str = Field(description="Value used when the parameter is omitted.")
    type: str = Field(description="JSON Schema type of the parameter.")
    minimum: int | None = Field(default=None, description="Inclusive lower bound, when applicable.")


@router.get(
    "/backtest-parameters",
    dependencies=[require(Permission.READ_SETTINGS)],
    response_model=list[BacktestParameterInfo],
    response_model_exclude_none=True,
    tags=["Backtests"],
    summary="Discover backtest parameter defaults and display metadata",
)
def list_backtest_parameters(
    period_type: Annotated[Literal["week", "month"], Query(alias="periodType")] = "month",
    settings_manager: SettingsManager = Depends(get_settings_manager),
):
    """Populate a backtest form from the same field definitions used to validate requests.

    Use `GET /v1/analytics/weather-providers` to populate the `futureWeatherProvider` picker.
    `periodType` selects the stored weekly or monthly defaults; omitted means monthly.
    """
    properties = BacktestParams.model_json_schema(by_alias=False)["properties"]
    defaults = settings_manager.get().backtest_params(period_type).model_dump()
    return [
        BacktestParameterInfo(
            name=field.alias or name,
            label=gettext(field.title or ""),
            description=field.description,
            default=defaults.get(name, field.default),
            type=properties[name]["type"],
            minimum=properties[name].get("minimum"),
        )
        for name, field in BacktestParams.model_fields.items()
    ]


class WeatherProviderInfo(DBModel):
    """One registered future-weather provider, for populating a picker."""

    id: str = Field(description="Registry id to pass as `future_weather_provider`.")
    display_name: str = Field(description="Human-friendly provider name shown in pickers.")
    description: str = Field(default="", description="Short paragraph explaining where the covariates come from.")
    leaks_future_data: bool = Field(
        description="True if the provider reads the forecast window's own observations. Such providers give "
        "look-ahead results that are not comparable to production performance, and cannot be used to predict ahead."
    )


@router.get(
    "/weather-providers",
    dependencies=[require(Permission.READ_SETTINGS)],
    response_model=list[WeatherProviderInfo],
    tags=["Backtests"],
    summary="Discover which future-weather providers are available",
)
def list_future_weather_providers():
    """List the registered future-weather providers, with a name, description and look-ahead flag for each.

    Use this to populate a picker before setting `future_weather_provider` on a backtest or
    prediction request.
    """
    return [
        WeatherProviderInfo(
            id=p["id"],
            display_name=p["name"],
            description=p["description"],
            leaks_future_data=p["leaks_future_data"],
        )
        for p in list_weather_providers()
    ]


@router.get(
    "/thresholds/strategies",
    dependencies=[require(Permission.READ_SETTINGS)],
    response_model=list[ThresholdStrategyInfo],
    tags=["Datasets"],
    summary="Discover which threshold strategies are available",
)
def list_threshold_strategy_types():
    """List the registered threshold strategies (seasonal mean + k*std, ...), with a name and description for each.

    Use this to populate a strategy picker before requesting a specific threshold via
    `POST /v1/analytics/thresholds`.
    """
    return [
        ThresholdStrategyInfo(id=s["id"], display_name=s["name"], description=s["description"])
        for s in list_threshold_strategies()
    ]


@router.post(
    "/thresholds",
    dependencies=[require(Permission.READ_DATASETS)],
    response_model=ThresholdResponse,
    tags=["Datasets"],
    summary="Compute thresholds (endemic channel) for a dataset",
)
def compute_thresholds(request: ThresholdRequest, session: Session = Depends(get_session)):
    """Compute outbreak threshold lines per (period, org unit) from a dataset's historical target values.

    The `type` field of `params` selects the strategy; the strategy's line parameter
    (`quantile`, `stdMultiplier`, ...) accepts a scalar or a list, and each entry's `values`
    array holds one threshold per requested line, in the order of `lines`. Every requested
    (period, location) gets an entry; cells no threshold could be computed for are `null`.
    404 if the dataset has
    no target observations. 400 if the requested periods do not match the dataset's
    frequency, or if the dataset has no complete year to compute a baseline from.
    """
    dataset = session.get(DataSetTable, request.dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    try:
        result = threshold_service.compute_thresholds(
            session,
            request.dataset_id,
            request.period_ids,
            request.params,
            request.locations,
            target_column=dataset.target_column,
        )
    except threshold_service.NoObservationsError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except threshold_service.UnknownStrategyError as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
    except threshold_service.InvalidThresholdInputError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    lines = request.params.lines
    locations = request.locations or list(result["location"].unique())
    thresholds = result["threshold"]
    # The service returns rows in period, location, then line order.
    values = thresholds.to_numpy(dtype=float).reshape(len(request.period_ids), len(locations), len(lines))
    entries = [
        ThresholdEntry(
            period=str(period),
            location=str(location),
            values=[None if np.isnan(value) else float(value) for value in row],
        )
        for period, per_location in zip(request.period_ids, values, strict=True)
        for location, row in zip(locations, per_location, strict=True)
    ]
    return ThresholdResponse(params=request.params, lines=lines, entries=entries)


class OutbreakMetricInfo(DBModel):
    """Catalogue entry for one registered outbreak metric."""

    id: str = Field(description="Metric identifier, the key it is reported under.")
    display_name: str = Field(description="Human-friendly metric name.")
    description: str = Field(default="", description="What the metric measures.")
    kind: OutbreakMetricKind = Field(
        description="`binary` metrics are reported per signal level; `categorical` metrics judge the policy as a whole."
    )


class LevelOutbreakMetrics(DBModel):
    """Binary metrics for one signal level."""

    level: str = Field(description="Name of the signal level.")
    metrics: dict[str, float | None] = Field(
        description="Value per binary metric id. `null` where undefined, e.g. sensitivity when no cell was an outbreak."
    )


class OutbreakMetricsRow(DBModel):
    """Outbreak metrics for one group of cells."""

    location: str | None = Field(default=None, description="Location of the group; `null` unless grouped by it.")
    time_period: str | None = Field(default=None, description="Period of the group; `null` unless grouped by it.")
    horizon_distance: int | None = Field(default=None, description="Horizon of the group; `null` unless grouped by it.")
    n_cells: int = Field(description="Number of (location, period, horizon) cells scored.")
    levels: list[LevelOutbreakMetrics] = Field(description="One entry per policy level, least to most severe.")
    categorical: dict[str, float | None] = Field(
        description="Value per categorical metric id, judging the most severe level breached. `null` where undefined."
    )


class OutbreakMetricsResponse(DBModel):
    """Outbreak-detection metrics of a backtest judged against a signal policy."""

    categories: list[str] = Field(
        description="Category names in severity order, as the categorical metrics see them: "
        "`none` followed by the level names."
    )
    rows: list[OutbreakMetricsRow] = Field(
        description="One row per group, in sorted group order; a single row when not grouped."
    )


@router.get(
    "/outbreak-metrics",
    dependencies=[require(Permission.READ_SETTINGS)],
    response_model=list[OutbreakMetricInfo],
    tags=["Metrics"],
    summary="Discover which outbreak metrics are available",
)
def list_outbreak_metrics():
    """List the registered outbreak metrics, binary ones (per signal level) and categorical ones (per policy).

    The ids are the keys the metrics are reported under by
    `GET /v1/analytics/backtests/{backtestId}/outbreak-metrics`.
    """
    specs = [*get_binary_outbreak_metrics().values(), *get_categorical_outbreak_metrics().values()]
    return [
        OutbreakMetricInfo(id=spec.id, display_name=spec.name, description=gettext(spec.description), kind=spec.kind)
        for spec in specs
    ]


@router.get(
    "/backtests/{backtestId}/outbreak-metrics",
    dependencies=[require(Permission.READ_BACKTESTS)],
    response_model=OutbreakMetricsResponse,
    tags=["Metrics"],
    summary="Score a backtest's outbreak signals against a signal policy",
)
def get_outbreak_metrics(
    backtest_id: Annotated[int, Path(alias="backtestId")],
    signal_policy_id: Annotated[int | None, Query(alias="signalPolicyId")] = None,
    group_by: Annotated[list[DataDimension] | None, Query(alias="groupBy")] = None,
    alert_policy_id: Annotated[
        int | None,
        Query(alias="alertPolicyId", deprecated=True, description="Deprecated alias for `signalPolicyId`."),
    ] = None,
    session: Session = Depends(get_session),
):
    """Judge how well a backtest's forecasts would have raised the signals of a signal policy.

    Each level's threshold is computed by its strategy, as in `POST /v1/analytics/thresholds`,
    per split from the observations before the split's first forecast period: what a live
    run with that history would have used. A cell (location, period, horizon) is an outbreak
    at a level when observed cases exceed the threshold, and is signaled when the share of
    forecast samples above it reaches the level's `alarmThreshold`. Every level gets the
    binary metrics; the levels together get the categorical metrics on the most severe level
    breached. See `GET /v1/analytics/outbreak-metrics` for the metrics.

    `groupBy` (repeatable: `location`, `time_period`, `horizon_distance`) splits the cells
    into one row per group; without it every cell is pooled into one row.

    404 if the backtest or policy is unknown; 400 if the policy has no levels, no threshold
    can be computed, or no cell has both an observation and a threshold at every level.
    """
    from chap_core.assessment.evaluation import Evaluation
    from chap_core.assessment.outbreak_metrics.scoring import label_cells, score
    from chap_core.database.signal_tables import SignalPolicy

    if signal_policy_id is None:
        signal_policy_id = alert_policy_id
    if signal_policy_id is None:
        raise HTTPException(status_code=422, detail="signalPolicyId is required")
    backtest = session.get(Backtest, backtest_id)
    if backtest is None:
        raise HTTPException(status_code=404, detail="Backtest not found")
    policy = session.get(SignalPolicy, signal_policy_id)
    if policy is None:
        raise HTTPException(status_code=404, detail="Signal policy not found")
    if not policy.levels:
        raise HTTPException(status_code=400, detail=f"Signal policy {signal_policy_id} has no levels")

    flat = Evaluation.from_backtest(backtest).to_flat()
    try:
        labelled = label_cells(pd.DataFrame(flat.observations), pd.DataFrame(flat.forecasts), policy.levels)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    if labelled.empty:
        raise HTTPException(
            status_code=400,
            detail="No cell to score: no forecast period has an observation and a threshold at every level",
        )

    dimensions = [str(dim) for dim in dict.fromkeys(group_by or [])]
    return OutbreakMetricsResponse(
        categories=["none", *(level.name for level in policy.levels)],
        rows=[
            OutbreakMetricsRow(
                **group.group,
                n_cells=group.n_cells,
                levels=[
                    LevelOutbreakMetrics(level=level.name, metrics=metrics)
                    for level, metrics in zip(policy.levels, group.levels, strict=True)
                ],
                categorical=group.categorical,
            )
            for group in score(labelled, len(policy.levels), dimensions)
        ],
    )

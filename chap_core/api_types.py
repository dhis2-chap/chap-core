from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import numpy as np
from geojson_pydantic import (
    Feature as _Feature,
)
from geojson_pydantic import (
    FeatureCollection as _FeatureCollection,
)
from geojson_pydantic import (
    LineString,
    MultiLineString,
    MultiPoint,
    MultiPolygon,
    Point,
    Polygon,
)
from pydantic import BaseModel, Field, field_validator, model_validator

from chap_core.assessment.weather_providers import DEFAULT_WEATHER_PROVIDER_ID, resolve_weather_provider
from chap_core.database.base_tables import DBModel
from chap_core.i18n import N_


class FeatureModel(_Feature):
    """GeoJSON `Feature` carrying one org-unit polygon plus DHIS2-style metadata.

    Loosens upstream `geojson_pydantic.Feature` so `id` may be omitted and
    `geometry` may be any geometry variant or `None`.
    """

    id: str | None = Field(default=None, description="External identifier of the org unit (DHIS2 id), if known.")  # type: ignore[assignment]
    properties: dict[str, Any] | None = Field(
        default_factory=dict, description="Free-form properties attached to the feature."
    )  # type: ignore[assignment]
    geometry: Point | MultiPoint | LineString | MultiLineString | Polygon | MultiPolygon | None = Field(
        default=None,
        description="GeoJSON geometry. Any of the standard variants, or `None` if unknown.",
    )  # type: ignore[assignment]


class FeatureCollectionModel(_FeatureCollection):
    """GeoJSON `FeatureCollection` of `FeatureModel`s — the polygon set for a dataset."""

    features: list[FeatureModel] = Field(description="One feature per org unit in the polygon set.")  # type: ignore[assignment]


class DataElement(BaseModel):
    """Single data point in a v1-format request: a value for one (period, org-unit) pair."""

    pe: str = Field(description="Period identifier (DHIS2-style, e.g. `202403`).")
    ou: str = Field(description="Org-unit identifier.")
    value: float | None = Field(description="Observed value; `None` is allowed for known-missing observations.")


class DataList(BaseModel):
    """Time-series of v1-format `DataElement`s for one feature on one DHIS2 data element."""

    featureId: str = Field(description="Canonical feature identifier (matching a `FeatureType.name`).")
    dhis2Id: str = Field(description="External DHIS2 data element id the values came from.")
    data: list[DataElement] = Field(..., min_length=1, description="At least one (period, org-unit, value) row.")


class DataElementV2(BaseModel):
    """Single data point in a v2-format request — same as `DataElement` but with verbose field names."""

    period: str = Field(description="Period identifier (e.g. `202403`).")
    orgUnit: str = Field(description="Org-unit identifier.")
    value: float | None = Field(description="Observed value; `None` is allowed for known-missing observations.")


class RequestV1(BaseModel):
    """V1 request body: GeoJSON polygons plus a list of feature time-series."""

    orgUnitsGeoJson: FeatureCollectionModel = Field(description="GeoJSON polygon set for the org units in the request.")
    features: list[DataList] = Field(description="One time-series per (feature, data-element) pair.")


class RequestV2(RequestV1):
    """V2 request body: a v1 request plus an explicit estimator id."""

    estimator_id: str = Field(default="chap_ewars_monthly", description="Configured-model name to run.")


class PredictionRequest(RequestV2):
    """Prediction request body: a v2 request plus a forecast horizon and a flag to echo back the input data."""

    n_periods: int = Field(default=3, description="Number of periods to forecast.")
    include_data: bool = Field(
        default=False, description="When True, the response echoes the request inputs alongside the predictions."
    )


class PredictionEntry(BaseModel):
    """One quantile-aware predicted value for a (period, org-unit) pair."""

    orgUnit: str = Field(description="Org-unit identifier the prediction is for.")
    period: str = Field(description="Period the prediction is for.")
    quantile: float = Field(description="Quantile of the predictive distribution this value represents (0.0 to 1.0).")
    value: float = Field(description="Predicted value at the given quantile.")


class EvaluationEntry(PredictionEntry):
    """Backtest evaluation entry: a prediction plus the split it was produced under."""

    splitPeriod: str = Field(description="Period at which the rolling split was advanced for this prediction.")


class BacktestParamsBase(DBModel):
    """Backtest parameter fields. API requests resolve omitted values from stored settings."""

    n_periods: int = Field(
        default=3, ge=1, title=N_("Forecast periods"), description="Number of periods to forecast at each split."
    )
    n_splits: int = Field(
        default=7, ge=1, title=N_("Number of splits"), description="Total number of rolling train/test splits."
    )
    stride: int = Field(
        default=1,
        ge=1,
        title=N_("Step between splits"),
        description="Number of periods to advance between successive splits.",
    )
    n_retrain: int = Field(
        default=1,
        ge=1,
        title=N_("Number of training runs"),
        description="Number of times the model is trained, evenly spaced across the splits. "
        "1 means train once. Cannot exceed the number of splits.",
    )
    future_weather_provider: str = Field(
        default=DEFAULT_WEATHER_PROVIDER_ID,
        title=N_("Future-weather provider"),
        description="Source of weather data for each forecast window. Use the same provider for backtesting "
        "and prediction so scores reflect production conditions.",
    )

    @field_validator("future_weather_provider")
    @classmethod
    def _check_weather_provider(cls, value: str) -> str:
        resolve_weather_provider(value)
        return value


class BacktestParams(BacktestParamsBase):
    """Resolved backtest parameters, including validation across fields."""

    @model_validator(mode="after")
    def _check_n_retrain(self) -> "BacktestParams":
        if self.n_retrain > self.n_splits:
            raise ValueError("n_retrain cannot exceed n_splits.")
        return self


class RunConfig(BaseModel):
    """Configuration for model execution environment."""

    ignore_environment: bool = Field(default=False, description="When True, skip the automatic environment setup step.")
    debug: bool = Field(default=False, description="When True, enable verbose debug logging.")
    log_file: str | None = Field(default=None, description="Path to write log output to; `None` means stdout only.")
    run_directory_type: Literal["latest", "timestamp", "use_existing"] = Field(
        default="timestamp",
        description="How to name the per-run subdirectory under `runs/`.",
    )
    is_chapkit_model: bool = Field(
        default=False,
        description="Set to True when the model is served via chapkit (REST) rather than an MLproject directory.",
    )
    as_chapkit: bool = Field(
        default=False,
        description="When True, serve an MLproject model with `chapkit mlproject run` for the duration of the run.",
    )
    track: bool = Field(default=False, description="When True, log params/metrics/artifacts to the tracking backend.")
    runs_dir: Path | None = Field(
        default=None,
        description="Directory for the per-run model working copies; `None` means CHAP_RUNS_DIR (default `runs/`).",
    )


class EvaluationResponse(BaseModel):
    """Backtest evaluation response: actual cases plus per-(period, org-unit, quantile) predictions."""

    actualCases: DataList = Field(description="Observed values for the evaluation window, used as the truth signal.")
    predictions: list[EvaluationEntry] = Field(
        description="Per-(period, org-unit, quantile) predictions from every split."
    )

    def model_dump(self, **kwargs):
        """Override to handle special types during serialization"""
        data = super().model_dump(**kwargs)
        return self._clean_for_json(data)

    def _clean_for_json(self, obj):
        """Recursively clean data for JSON serialization"""
        if isinstance(obj, dict):
            return {k: self._clean_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._clean_for_json(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        elif hasattr(obj, "id"):
            # Handle period objects with id attribute
            return obj.id
        elif obj is None or isinstance(obj, (str, int, float, bool)):
            return obj
        else:
            # Fallback to string representation
            return str(obj)


class PeriodObservation(BaseModel):
    """Single observation indexed by its period."""

    time_period: str = Field(description="Period identifier the observation is for.")


class EstimatorMode(StrEnum):
    """How the estimator should be run when training/evaluating a model."""

    NORMAL = "normal"
    HPO = "hpo"
    ENSEMBLE = "ensemble"


class SearcherType(StrEnum):
    GRID = "grid"
    RANDOM = "random"
    TPE = "tpe"


class EstimatorOptions(BaseModel):
    """Options controlling how the estimator runs (mode + metric)."""

    mode: EstimatorMode = Field(
        default=EstimatorMode.NORMAL,
        description="Estimator mode: 'normal' = normal run, 'hpo' = hyperparameter optimization, 'ensemble' = ensemble learning.",
    )
    search_space: Path | None = Field(
        default=None,
        description="YAML defining the HPO search space. If omitted, hpo_search_space from model's MLProject is used.",
    )
    metric: str | None = Field(
        default=None,
        description="Metric used for HPO or ensemble. HPO defaults to the first metric of the settings' metric sort order that can be an HPO objective. Ignored in normal mode.",
    )
    searcher: SearcherType | None = Field(
        default=None,
        description="Searcher used for HPO. If not provided, a default TPESearcher will be used. Ignored in normal and ensemble modes.",
    )
    max_trials: int | None = Field(
        default=None,
        gt=0,
        description="Maximum HPO trials. If omitted, grid search is exhaustive while random/TPE use the default HPO trial count.",
    )
    seed: int | None = Field(
        default=None,
        description="Random seed used by stochastic search strategies.",
    )

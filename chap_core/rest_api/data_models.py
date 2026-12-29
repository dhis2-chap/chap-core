from typing import TYPE_CHECKING, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    create_model,
    field_serializer,
    field_validator,
    model_validator,
)
from pydantic.alias_generators import to_camel

from chap_core.api_types import BacktestParams, BacktestParamsBase, FeatureCollectionModel
from chap_core.assessment.weather_providers import DEFAULT_WEATHER_PROVIDER_ID, resolve_weather_provider
from chap_core.database.base_tables import DBModel
from chap_core.database.dataset_tables import DataSetCreateInfo, DataSetCreateInfoBase, ObservationBase
from chap_core.database.model_templates_and_config_tables import (
    ModelTemplateInformation,
    ModelTemplateMetaData,
    ModelTemplateRole,
)
from chap_core.database.signal_tables import SignalBase, SignalLevel, SignalPolicyBase, SignalReleaseStatus
from chap_core.database.tables import (
    BacktestBase,
    DataSetMeta,
    QuantileTarget,
)
from chap_core.i18n import gettext


class PredictionBase(BaseModel):
    """Shared identifying triple for a single predicted value (org unit + period + which element)."""

    orgUnit: str = Field(description="Org-unit identifier the value is for.")
    dataElement: str = Field(description="External data element id the value belongs to.")
    period: str = Field(description="Period the value is for.")


class PredictionResponse(PredictionBase):
    """`PredictionBase` plus a single scalar value (used for non-sample-based predictions)."""

    value: float = Field(description="Predicted value.")


class ObservationPayload(DBModel):
    """Polygons and observations sent inline with a request."""

    geojson: FeatureCollectionModel = Field(description="GeoJSON polygon set for the dataset's org units.")
    provided_data: list[ObservationBase] = Field(description="Observations the caller is supplying directly.")


class ObservationColumns(DBModel):
    """Observations in wide, columnar form: position ``i`` of every list together makes one (org unit, period) row.

    Much smaller and faster to read than one object per observation, for facility-level datasets.
    """

    org_unit: list[str] = Field(description="Org unit of each row.")
    period: list[str] = Field(description="Period of each row, e.g. `2024W12` or `202403`.")
    values: dict[str, list[float | None]] = Field(
        description="Feature name to one value per row, in row order. `null` marks a missing value."
    )

    @model_validator(mode="after")
    def _check_columns(self) -> "ObservationColumns":
        # These are the names of the org unit and period columns once the rows are read into a table.
        reserved = sorted({"location", "time_period"} & set(self.values))
        if reserved:
            raise ValueError(f"values cannot have a feature named {', '.join(reserved)}")
        n_rows = len(self.org_unit)
        lengths = {"period": len(self.period)} | {name: len(column) for name, column in self.values.items()}
        uneven = {name: length for name, length in lengths.items() if length != n_rows}
        if uneven:
            raise ValueError(f"Every column must have {n_rows} rows, like orgUnit; got {uneven}")
        return self


class DatasetMakeRequest(DataSetCreateInfo, ObservationPayload):
    """Request body for building a dataset: metadata + polygons + observations.

    Send the observations either as ``providedData`` (one object per observation) or as
    ``providedDataColumns`` (columnar), not both.
    """

    provided_data: list[ObservationBase] = Field(
        default_factory=list, description="Observations, one object per (org unit, period, feature)."
    )
    provided_data_columns: ObservationColumns | None = Field(
        default=None, description="Observations in columnar form; use instead of `providedData` for large datasets."
    )

    @model_validator(mode="after")
    def _one_observation_format(self) -> "DatasetMakeRequest":
        if self.provided_data and self.provided_data_columns is not None:
            raise ValueError("Send observations as providedData or providedDataColumns, not both")
        return self


class InlineDataRequest(DataSetCreateInfoBase, ObservationPayload):
    """Inline observations for a one-off run. Masked ranges are not accepted: create a dataset with them first."""

    @model_validator(mode="before")
    @classmethod
    def _reject_masked_ranges(cls, data: Any) -> Any:
        if isinstance(data, dict) and (data.get("maskedRanges") or data.get("masked_ranges")):
            raise ValueError(
                "maskedRanges can only be set when a dataset is created (make-dataset or POST /v1/crud/datasets); "
                "create the dataset with its ranges and run on it by id"
            )
        return data


class JobResponse(BaseModel):
    """Response returned from any endpoint that enqueues background work."""

    id: str = Field(description="Identifier of the queued job; use it to poll status via the jobs endpoints.")


class PredictionParams(DBModel):
    """Shared prediction-side parameters embedded in request models."""

    model_id: str = Field(description="Canonical name of the configured model to run.")
    n_periods: int = Field(default=3, gt=0, description="Number of future periods to forecast.")
    future_weather_provider: str = Field(
        default=DEFAULT_WEATHER_PROVIDER_ID,
        description="Id of the registered future-weather provider supplying climate covariates for the "
        "forecast window. Should match the provider the model was backtested with. Providers that read "
        "the forecast window's own observations cannot be used here. "
        "See GET /v1/analytics/weather-providers.",
    )

    @field_validator("future_weather_provider")
    @classmethod
    def _check_weather_provider(cls, value: str) -> str:
        if resolve_weather_provider(value).leaks_future_data:
            raise ValueError(
                f"The '{value}' future-weather provider reads the forecast window's own observations "
                "and so cannot forecast ahead. Use a forecasting provider such as 'climatology'."
            )
        return value


class ValidationError(DBModel):
    """One row of structured validation feedback returned from CSV/JSON dataset imports."""

    reason: str = Field(description="Human-readable reason the row was rejected.")
    org_unit: str = Field(description="Org-unit identifier the rejected row referred to.")
    feature_name: str = Field(description="Canonical feature name the rejected row referred to.")
    time_periods: list[str] = Field(description="Affected periods (may be a single period or a range).")


class ImportSummaryResponse(DBModel):
    """Result of a dataset import: how many rows landed, how many were rejected, and why."""

    id: str | None = Field(
        description="Id of the job that stores the dataset; `None` for a dry run and when no job is needed."
    )
    dataset_id: int | None = Field(
        default=None,
        description="Id of the new dataset when it is already stored, as after an upload of files; otherwise `None`.",
    )
    imported_count: int = Field(description="Number of observations that were successfully imported.")
    rejected: list[ValidationError] = Field(description="One row per rejected observation, with the reason.")


class BacktestCreate(BacktestParams, BacktestBase):
    """Request body for creating a backtest row directly (DB-level — typically the long path goes via `MakeBacktestRequest`).

    Carries the evaluation parameters flat; `run_backtest` resolves them into the
    deduplicated `BacktestSpecification` the persisted row points at.
    """

    # Accept either the configured-model integer primary key or its string
    # name. The underlying DB column (`BacktestBase.model_id`) is a string;
    # `run_backtest` resolves an `int` to the corresponding name before
    # persisting so the column stays consistent.
    model_id: int | str = Field(  # type: ignore[assignment]
        description="Configured model to backtest: either the integer primary key or the canonical string name.",
    )


class BacktestSpecificationSummary(BacktestParams):
    """One row of the specification list: the setup plus how much has been run under it, without the backtests."""

    target_column: str = Field(default="disease_cases", description="Dataset column to evaluate as the target.")

    id: int = Field(description="Primary key of the specification.")
    dataset: DataSetMeta = Field(description="Slim summary of the dataset the specification evaluates against.")
    org_unit_count: int = Field(description="Number of org units the evaluation runs over.")
    backtest_count: int = Field(
        description="Number of backtests on this specification's leaderboard: those that ran under it, "
        "except backtests of baseline models and of archived models."
    )


# Derived from BacktestParams so a parameter added there is filterable without touching this
# module, the same way the specification's uniqueness key is derived. Every field is optional
# and has no default: an omitted parameter means "any value", never the parameter's default.
if TYPE_CHECKING:

    class BacktestSpecificationFilter(DBModel):
        """Query parameters of the specification list. Dataset id plus the fields of `BacktestParams`."""

        dataset_id: int | None
        target_column: str | None

else:
    _filter_fields: dict[str, Any] = {
        "dataset_id": (int | None, Field(default=None, description="Only specifications evaluating this dataset.")),
        "target_column": (str | None, Field(default=None, description="Only specifications evaluating this column.")),
    }
    for _name, _field in BacktestParams.model_fields.items():
        _filter_fields[_name] = (_field.annotation | None, Field(default=None, description=_field.description))
    BacktestSpecificationFilter = create_model(
        "BacktestSpecificationFilter",
        __base__=DBModel,
        __doc__="Query parameters of the specification list. Dataset id plus the fields of `BacktestParams`.",
        **_filter_fields,
    )


class BacktestDomain(DBModel):
    """The set of org units + split periods a backtest covers — used by the UI to filter visualisations."""

    org_units: list[str] = Field(description="Identifiers of every org unit the backtest scored predictions over.")
    split_periods: list[str] = Field(
        description="Periods at which the rolling backtest's train/test split was advanced."
    )


class ChapDataSource(DBModel):
    """Catalogue entry describing one registered data source (chap-side metadata, not the DB-table row)."""

    name: str = Field(description="Canonical identifier of the source.")
    display_name: str = Field(description="Human-friendly name shown in source pickers.")
    supported_features: list[str] = Field(description="Canonical feature names this source can deliver.")
    description: str = Field(description="Short paragraph describing what this source provides.")
    dataset: str = Field(description="Canonical name of the upstream dataset this source pulls from.")


class CovariateNameSuggestion(DBModel):
    """One suggested covariate name for a model-independent dataset, with where the suggestion comes from."""

    name: str = Field(description="Covariate name as it should appear in the dataset.")
    standard: bool = Field(
        description="True when the name comes from CHAP's built-in list of standard covariate names."
    )
    required_by: list[str] = Field(
        default_factory=list,
        description="Names of the live model templates and configured models that need this covariate.",
    )


class MakePredictionRequest(InlineDataRequest, PredictionParams):
    """Long-path request for kicking off a prediction: combines dataset construction + model parameters."""

    meta_data: dict = Field(
        default={}, description="Free-form metadata bag stored alongside the resulting prediction row."
    )
    n_periods: int | None = Field(  # type: ignore[assignment]
        default=None,
        gt=0,
        description="Number of future periods to forecast. Defaults to the stored default for the data's period type.",
    )


class MakeBacktestRequest(BacktestParamsBase):
    """Request to backtest an already-imported dataset against a configured model.

    Omitted backtest parameters use the stored defaults for the dataset's period type, not the schema defaults.
    """

    # `deprecated=` would warn on every access; the schema flag marks it for clients instead.
    target_column: str | None = Field(
        default=None,
        json_schema_extra={"deprecated": True},
        description="Deprecated. If supplied, must match the dataset's targetColumn.",
    )

    name: str = Field(description="Human-friendly name for the resulting backtest row.")
    model_id: int | str = Field(
        description="Configured model to backtest: either the integer primary key or the canonical string name.",
    )
    dataset_id: int = Field(description="Foreign key to the dataset the backtest evaluates against.")


class MakeHpoBacktestRequest(DBModel):  # or BaseModel
    """
    Run HPO and evaluate the selected configuration using an existing backtest specification.
    """

    name: str = Field(description="Human-friendly name for the resulting backtest row.")
    model_template_id: int
    backtest_specification_id: int
    additional_continuous_covariates: list[str] = Field(default_factory=list)
    n_trials: int = Field(default=20, ge=1)


class MakeBacktestsRequest(BacktestParamsBase):
    """Request to run several configured models on one dataset under one set of evaluation parameters.

    Omitted backtest parameters use the stored defaults for the dataset's period type, not the schema defaults.
    """

    target_column: str | None = Field(
        default=None,
        json_schema_extra={"deprecated": True},
        description="Deprecated. If supplied, must match the dataset's targetColumn.",
    )

    name: str = Field(description="Name of the run; each backtest is named `<name>/<configured model name>`.")
    model_ids: list[int | str] = Field(
        min_length=1,
        description="Configured models to backtest, each either the integer primary key or the canonical name.",
    )
    dataset_id: int = Field(description="Foreign key to the dataset the backtests evaluate against.")


class BacktestJob(DBModel):
    """One queued backtest job of a multi-model run."""

    configured_model_id: int = Field(description="Primary key of the configured model the job evaluates.")
    job_id: str = Field(description="Identifier of the queued job; poll it via the jobs endpoints.")


class MakeBacktestsResponse(DBModel):
    """Response of a multi-model run: where the results will land and how to follow each job."""

    specification_id: int = Field(
        description="Id of the `BacktestSpecification` every backtest of the run files under; fetch the results "
        "with `GET /v1/crud/backtest-specifications/{id}`."
    )
    jobs: list[BacktestJob] = Field(description="One queued job per requested model, in request order.")


class MakeBacktestWithDataRequest(InlineDataRequest, BacktestParamsBase):
    """Long-path request: build the dataset, then immediately backtest the configured model against it.

    Omitted backtest parameters use the stored defaults for the dataset's period type, not the schema defaults.
    """

    name: str = Field(description="Human-friendly name for the resulting backtest row.")
    model_id: str = Field(description="Canonical name of the configured model to backtest.")


class DataBaseResponse(DBModel):
    """Generic response that just echoes the created row's primary key."""

    id: int = Field(description="Primary key of the row that was created or affected.")


class DatasetCreate(DataSetCreateInfo):
    """Request body for creating a dataset directly from a fully-materialised observation list + polygons."""

    observations: list[ObservationBase] = Field(description="Every observation that should land in the new dataset.")
    geojson: FeatureCollectionModel = Field(description="GeoJSON polygon set for the dataset's org units.")


class ModelTemplateRead(DBModel, ModelTemplateInformation, ModelTemplateMetaData):
    """
    ModelTemplateRead is a read model for the ModelTemplateDB.
    It is used to return the model template in a readable format.
    """

    name: str = Field(description="Canonical unique identifier of the template.")
    id: int = Field(description="Primary key of the template.")
    user_options: dict | None = Field(
        default=None, description="JSON-schema-like dict describing the template's user-configurable options."
    )
    required_covariates: list[str] = Field(default=[], description="Covariate names the template must be given to run.")
    version: str | None = Field(default=None, description="Version label of this template.")
    source_digest: str | None = Field(
        default=None, description="The revision that this template came from, for example a Git commit SHA."
    )
    is_live: bool = Field(default=True, description="True for the version that CHAP serves for this template name.")
    archived: bool = Field(default=False, description="When True, the template is hidden from default pickers.")
    health_status: Literal["live", "revision_mismatch"] | None = Field(
        default=None,
        description=(
            "Health of the chapkit service behind the template: 'live' when it is registered and runs the "
            "stored source revision, 'revision_mismatch' when it reports another revision (or none) under "
            "the same version, so the template cannot run until the service bumps its version. None for "
            "templates that are not chapkit-hosted or whose service is not registered."
        ),
    )
    uses_chapkit: bool = Field(
        default=False, description="When True, the template is served by a chapkit REST endpoint."
    )
    role: ModelTemplateRole | None = Field(
        default=None,
        description=(
            "'baseline' for models built into chap-core that every model is compared against, "
            "'comparison' for marketplace models flagged to be compared against on request, "
            "null for ordinary models."
        ),
    )
    benchmarking: bool = Field(
        default=False,
        description="True when the model's marketplace entry opts it in to the marketplace benchmarks.",
    )

    @field_serializer("description", when_used="json")
    def translate_description(self, value: str) -> str:
        return gettext(value)

    # The horizon fields were renamed to match chapkit. Both spellings are served so a
    # client can move to `*PredictionPeriods` on its own schedule; drop these once none read them.
    # `deprecated=` is deliberately not used: it warns on every serialization, so each
    # response would log two warnings. The schema flag marks it for clients instead.
    @computed_field(  # type: ignore[prop-decorator]
        alias="minPredictionLength",
        description="Deprecated alias for `minPredictionPeriods`.",
        json_schema_extra={"deprecated": True},
    )
    @property
    def min_prediction_length(self) -> int | None:
        return self.min_prediction_periods

    @computed_field(  # type: ignore[prop-decorator]
        alias="maxPredictionLength",
        description="Deprecated alias for `maxPredictionPeriods`.",
        json_schema_extra={"deprecated": True},
    )
    @property
    def max_prediction_length(self) -> int | None:
        return self.max_prediction_periods


class ModelTemplateFromService(DBModel):
    """Request body for storing a model template from a registered chapkit service."""

    service_id: str = Field(description="Id the service registered under in the v2 service registry.")
    role: Literal[ModelTemplateRole.comparison] | None = Field(
        default=None,
        description=(
            "Role from the model's marketplace entry. 'comparison' flags the template as a comparison model; "
            "null makes it an ordinary model. Baselines are built into chap-core and cannot be set here."
        ),
    )
    benchmarking: bool = Field(
        default=False,
        description="Whether the model's marketplace entry opts it in to the marketplace benchmarks.",
    )


class ConfiguredModelInfoRead(DBModel):
    """Detailed read view for a single configured model.

    Exposes the stored configuration (user option values, additional
    covariates) alongside the parent model template, so the frontend can
    render the user-option schema (e.g. the ``n_lags`` dynamic list) next
    to the chosen values without stitching together multiple list calls.
    """

    id: int = Field(description="Primary key of the configured model.")
    name: str = Field(description="Canonical name of the configured model.")
    display_name: str = Field(
        description="Human-friendly name stitched from the template name and (optionally) a configuration stub."
    )
    model_template_id: int = Field(description="Foreign key to the parent `ModelTemplateDB`.")
    user_option_values: dict | None = Field(
        default=None, description="Configured values for the template's user-options."
    )
    additional_continuous_covariates: list[str] = Field(
        default=[], description="Extra continuous covariates passed beyond the template's required set."
    )
    archived: bool = Field(default=False, description="When True, the configured model is hidden from default pickers.")
    uses_chapkit: bool = Field(
        default=False, description="Inherited from the template; True for chapkit-hosted models."
    )
    model_template: ModelTemplateRead = Field(description="Parent template the configuration extends.")


class ModelConfigurationCreate(DBModel):
    """Request body for adding a new configured model on top of a template."""

    name: str = Field(
        description="Canonical name for the new configured model; conventionally `<template_name>:<config_stub>`."
    )
    model_template_id: int = Field(description="Foreign key to the parent `ModelTemplateDB`.")
    user_option_values: dict = Field(
        default_factory=dict, description="Values for the user-options declared by the parent template."
    )
    additional_continuous_covariates: list[str] = Field(
        default=[], description="Extra continuous covariates beyond the template's required set."
    )


class BacktestUpdate(DBModel):
    """Partial-update body for an existing backtest. Currently only the human-friendly name is mutable."""

    name: str | None = Field(default=None, description="New human-friendly name; `None` leaves it unchanged.")


class SignalPolicyCreate(SignalPolicyBase):
    """Request body for creating a signal policy.

    Redeclares `levels` as required with at least one entry, so an empty ladder is
    a schema error rather than something the service has to catch.
    """

    levels: list[SignalLevel] = Field(
        min_length=1,
        description="The tiers of this policy, e.g. a `level_1` level and a `level_2` level. "
        "Names must be unique within a policy. Omitted output codes default to `1`, `2`, etc. in level order.",
    )


class SignalPolicyCodesUpdate(DBModel):
    """Change output codes and response actions without changing the policy's ladder."""

    model_config = ConfigDict(extra="forbid")  # type: ignore[assignment]

    level_output_codes: dict[str, str] = Field(
        default_factory=dict,
        description="New output codes keyed by existing level name. Omitted levels keep their codes.",
    )
    level_response_actions: dict[str, str | None] = Field(
        default_factory=dict,
        description="Response actions keyed by existing level name. Omitted levels keep their actions; "
        "null clears an action. Existing signals use the updated text.",
    )
    no_signal_output_code: str | None = Field(
        default=None,
        min_length=1,
        description="New no-signal output code; omitted or null leaves it unchanged.",
    )


class SignalCreate(SignalBase):
    """One signal to record.

    Exactly :class:`~chap_core.database.signal_tables.SignalBase`: the release-gate
    fields are deliberately not settable, so every signal starts in `pending`.
    """


class SignalsCreate(DBModel):
    """Request body for recording a batch of signals. One run raises many at once."""

    signals: list[SignalCreate] = Field(min_length=1, description="The signals to record.")


class SignalReleaseStatusRequest(DBModel):
    """Request body for moving a set of signals through the release gate."""

    signal_ids: list[int] = Field(min_length=1, description="Signals to review, applied together.")
    release_status: SignalReleaseStatus = Field(
        description="New gate state. `released` clears the signals for dissemination; `withheld` records "
        "a deliberate decision not to release them, so they do not return to the queue."
    )
    reviewed_by: str = Field(description="Identifier of whoever reviewed them.")


class SignalIdsResponse(DBModel):
    """Ids of the signals a batch call created."""

    ids: list[int] = Field(description="Primary keys of the created signals, in request order.")


def _accept_alert_policy_id(data):
    """Read the deprecated `alertPolicyId` as `signalPolicyId`, for clients from before the rename to signals."""
    if isinstance(data, dict) and "alertPolicyId" in data and "signalPolicyId" not in data:
        data = dict(data)
        data["signalPolicyId"] = data.pop("alertPolicyId")
    return data


class PredictionSetupCreate(DBModel):
    """Request body for creating a recurring prediction setup attached to a backtest."""

    backtest_id: int = Field(description="Foreign key to the parent `Backtest` the setup will run forward in time.")
    name: str = Field(description="Human-friendly name for the setup.")
    signal_policy_id: int | None = Field(
        default=None,
        description="Foreign key to the `SignalPolicy` the setup raises signals against; `None` means no signaling. "
        "`alertPolicyId` is accepted as a deprecated alias.",
    )
    _alert_policy_id = model_validator(mode="before")(_accept_alert_policy_id)
    schedule_cron_expression: str | None = Field(
        default=None, description="Standard cron expression for when to run; `None` means manual-only."
    )
    schedule_enabled: bool = Field(
        default=False, description="When True, the scheduler executes the setup at every cron tick."
    )
    quantile_targets: list[QuantileTarget] = Field(
        default_factory=list,
        description="Where to push each quantile of the predictive distribution.",
    )


class PredictionSetupUpdate(DBModel):
    """Partial-update body for an existing prediction setup. Rejects unknown fields with HTTP 422."""

    # Reject unknown fields so clients trying to update immutable fields
    # (backtestId, configuredModelId, etc.) get a clear 422 instead of a silent no-op.
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid")  # type: ignore[assignment]

    name: str | None = Field(default=None, description="New human-friendly name; `None` leaves it unchanged.")
    schedule_cron_expression: str | None = Field(
        default=None, description="New cron expression; `None` leaves it unchanged."
    )
    schedule_enabled: bool | None = Field(default=None, description="New enabled flag; `None` leaves it unchanged.")
    quantile_targets: list[QuantileTarget] | None = Field(
        default=None, description="New full quantile-targets list; `None` leaves it unchanged."
    )
    signal_policy_id: int | None = Field(
        default=None,
        description="New signal policy to raise signals against. Omitted leaves it unchanged; "
        "an explicit null detaches the policy. `alertPolicyId` is accepted as a deprecated alias.",
    )
    _alert_policy_id = model_validator(mode="before")(_accept_alert_policy_id)


class RunPredictionSetupRequest(DBModel):
    """Request body for a one-shot run of a prediction setup. Rejects unknown fields with HTTP 422."""

    # Reject unknown fields so legacy clients still sending dataSources /
    # dataToBeFetched / configuredModelWithDataSourceId fail loud instead of
    # having those fields silently dropped.
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid")  # type: ignore[assignment]

    name: str = Field(description="Human-friendly name for the one-shot prediction run.")
    geojson: FeatureCollectionModel = Field(description="GeoJSON polygon set for the org units in the run.")
    provided_data: list[ObservationBase] = Field(description="Observations supplied directly by the caller.")
    type: str | None = Field(default=None, description="Free-form run-type marker stored alongside the prediction.")
    n_periods: int | None = Field(
        default=None,
        gt=0,
        description="Number of future periods to forecast. Defaults to the horizon of the setup's backtest, "
        "kept within the range the model supports.",
    )

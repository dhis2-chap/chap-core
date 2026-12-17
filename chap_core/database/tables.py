"""
todo: comment this file, make it clear which classes are central and being used
"""

from enum import StrEnum
from typing import Any, Optional

from pydantic import computed_field, field_serializer
from sqlalchemy import JSON, CheckConstraint, Column, Index, UniqueConstraint
from sqlalchemy import Enum as SAEnum
from sqlmodel import Field, Relationship, col, or_, select

from chap_core.api_types import BacktestParams
from chap_core.assessment.evaluation_setup import EvaluationSetup
from chap_core.database.base_tables import CREATED_BY_DESCRIPTION, DBModel, PeriodID, UtcDatetime, utc_now
from chap_core.database.dataset_tables import DataSet, DataSetInfo, DataSource, PydanticListType
from chap_core.database.model_templates_and_config_tables import (
    ConfiguredModelDB,
    ModelConfiguration,
    ModelTemplateDB,
    ModelTemplateRole,
)
from chap_core.database.signal_tables import AlertPolicyRead, ThresholdPolicy, ThresholdPolicyRead
from chap_core.i18n import gettext


class BackendSettings(DBModel, table=True):
    """One installation-wide record of the settings an admin changed. Access it through `SettingsManager`."""

    id: int = Field(default=1, primary_key=True)
    overrides: dict[str, Any] = Field(sa_column=Column(JSON, nullable=False))

    __table_args__ = (CheckConstraint("id = 1", name="ck_backendsettings_singleton"),)


class BacktestSpecification(BacktestParams, table=True):
    """The evaluation setup a backtest ran under: a dataset plus the parameters that decide what is scored.

    Rows are deduplicated on the dataset, target column and every `BacktestParams` field, and are
    immutable, so two backtests pointing at the same row are comparable by construction.
    Resolve one with `SessionWrapper.get_or_create_backtest_specification` rather than
    constructing it directly, or identical setups end up on separate rows.
    """

    id: int | None = Field(primary_key=True, default=None, description="Primary key.")  # type: ignore[assignment]
    # A specification outlives the backtests pointing at it, and a run that fails after
    # resolving one leaves it with no backtest at all, so it cascades from the dataset:
    # without that, those leftover rows would keep an otherwise-empty dataset undeletable.
    dataset_id: int = Field(
        foreign_key="dataset.id",
        ondelete="CASCADE",
        description="Foreign key to the `DataSet` the specification evaluates against.",
    )
    target_column: str = Field(default="disease_cases", description="Dataset column evaluated as the target.")
    dataset: DataSet = Relationship()
    org_units: list[str] = Field(
        default_factory=list,
        sa_column=Column(JSON),
        description=(
            "Org units the evaluation actually runs over: the dataset's units minus those the evaluation filter "
            "drops for having no target data left in the training window. Derived from the parameters above, so "
            "it is a resolved snapshot rather than part of the uniqueness key."
        ),
    )
    # Every field of BacktestParams is part of what makes two backtests comparable, so
    # the key is derived rather than listed: a parameter added there joins the key
    # instead of silently letting two different setups share a row. Adding one still
    # needs a migration to widen the constraint in the database.
    __table_args__ = (
        UniqueConstraint(
            "dataset_id", "target_column", *BacktestParams.model_fields, name="uq_backtestspecification_params"
        ),
    )

    @property
    def setup(self) -> EvaluationSetup:
        """The evaluation setup of this row, without its dataset and database identity."""
        return EvaluationSetup(
            params=BacktestParams.model_validate({name: getattr(self, name) for name in BacktestParams.model_fields}),
            target_column=self.target_column,
            org_units=self.org_units,
        )


class BacktestBase(DBModel):
    """Shared fields for every backtest shape (DB row, create request, read view).

    The evaluation parameters live on the linked `BacktestSpecification`, not here.
    """

    dataset_id: int = Field(
        foreign_key="dataset.id", description="Foreign key to the `DataSet` the backtest evaluates against."
    )
    model_id: str = Field(description="Name of the configured model that was backtested.")
    name: str | None = Field(default=None, description="Optional human-friendly name for the backtest.")
    created: UtcDatetime | None = Field(
        default=None, description="Server-side timestamp when the backtest row was created."
    )
    model_template_version: str | None = Field(
        default=None,
        description="Snapshot of the parent template's version at backtest-creation time (may differ from current template version).",
    )


class DataSetMeta(DataSetInfo):
    """Slim dataset summary embedded inside other read views (e.g. `BacktestRead`)."""

    id: int = Field(description="Primary key of the dataset.")
    # created: datetime.datetime
    # covariates: List[str]


class _BacktestRead(BacktestBase):
    """Internal base class for `Backtest` / `BacktestRead` carrying the JSON-stored org_units + split_periods."""

    id: int = Field(description="Primary key of the backtest.")
    org_units: list[str] = Field(
        default_factory=list,
        sa_column=Column(JSON),
        description="Identifiers of every org unit the backtest scored predictions over.",
    )
    split_periods: list[PeriodID] = Field(
        default_factory=list,
        sa_column=Column(JSON),
        description="Periods at which the rolling backtest's train/test split was advanced.",
    )
    max_horizon_distance: int | None = Field(
        default=None,
        description="Largest 1-based horizon distance scored in this backtest; horizon coordinates run 1..max_horizon_distance.",
    )
    chap_version: str | None = Field(
        default=None,
        description="Release version of chap-core that produced the backtest; null for dev checkouts and rows predating the column.",
    )


class Backtest(_BacktestRead, table=True):
    """Persisted backtest row. Owns its forecasts, metrics, and (optionally) a `PredictionSetup`."""

    id: int | None = Field(primary_key=True, default=None, description="Primary key.")  # type: ignore[assignment]
    created_by: str | None = Field(default=None, description=CREATED_BY_DESCRIPTION)
    specification_id: int = Field(
        foreign_key="backtestspecification.id",
        description="Foreign key to the `BacktestSpecification` this backtest ran under.",
    )
    specification: BacktestSpecification = Relationship()
    dataset: DataSet = Relationship()
    forecasts: list["BacktestForecast"] = Relationship(back_populates="backtest", cascade_delete=True)
    metrics: list["BacktestMetric"] = Relationship(back_populates="backtest", cascade_delete=True)
    aggregate_metrics: dict[str, float] = Field(
        default_factory=dict,
        sa_column=Column(JSON),
        description="Map of metric id to aggregated score across all splits / org units.",
    )
    model_db_id: int = Field(
        foreign_key="configuredmodeldb.id",
        description="Foreign key to the `ConfiguredModelDB` row used to run the backtest.",
    )
    configured_model: Optional["ConfiguredModelDB"] = Relationship()
    prediction_setup: Optional["PredictionSetup"] = Relationship(
        back_populates="backtest",
        sa_relationship_kwargs={"uselist": False},
        cascade_delete=True,
    )

    @computed_field(description=BacktestParams.model_fields["n_periods"].description)  # type: ignore[prop-decorator]
    @property
    def n_periods(self) -> int:
        return self.specification.n_periods

    @computed_field(description=BacktestParams.model_fields["n_splits"].description)  # type: ignore[prop-decorator]
    @property
    def n_splits(self) -> int:
        return self.specification.n_splits

    @computed_field(description=BacktestParams.model_fields["stride"].description)  # type: ignore[prop-decorator]
    @property
    def stride(self) -> int:
        return self.specification.stride

    @computed_field(description=BacktestParams.model_fields["n_retrain"].description)  # type: ignore[prop-decorator]
    @property
    def n_retrain(self) -> int:
        return self.specification.n_retrain

    @computed_field(description=BacktestParams.model_fields["future_weather_provider"].description)  # type: ignore[prop-decorator]
    @property
    def future_weather_provider(self) -> str:
        return self.specification.future_weather_provider

    @property
    def prediction_setup_id(self) -> int | None:
        # Exposed on BacktestRead so the UI can answer "does this backtest have a setup?"
        # without a second round-trip. Requires `prediction_setup` to be eager-loaded by
        # the caller (selectinload(Backtest.prediction_setup)) to avoid a lazy-load fail
        # in detached-session contexts.
        return self.prediction_setup.id if self.prediction_setup is not None else None


def is_not_baseline_backtest():
    """Where clause that leaves out backtests of built-in baseline models.

    A backtest has the role of its model template. Baseline backtests are reference
    results, so normal backtest listings hide them.
    """
    baseline_models = (
        select(ConfiguredModelDB.id).join(ModelTemplateDB).where(ModelTemplateDB.role == ModelTemplateRole.baseline)
    )
    return col(Backtest.model_db_id).not_in(baseline_models)


def is_not_archived_model_backtest():
    """Where clause that leaves out backtests of archived configured models or templates.

    Archiving retires a model, so benchmark leaderboards hide its backtests. That includes
    templates CHAP archives itself: built-in models no longer registered at startup, and
    marketplace services that are undeployed or rolled back. The rows are kept, the
    backtest listing still shows them, and the leaderboard shows them on request.
    """
    archived_models = (
        select(ConfiguredModelDB.id)
        .join(ModelTemplateDB)
        .where(or_(col(ConfiguredModelDB.archived).is_(True), col(ModelTemplateDB.archived).is_(True)))
    )
    return col(Backtest.model_db_id).not_in(archived_models)


class SpecificationBaselineStatus(StrEnum):
    pending = "pending"
    done = "done"
    not_applicable = "not_applicable"
    failed = "failed"


class SpecificationBaseline(DBModel, table=True):
    """The run of one baseline model version on one backtest specification.

    The row claims the run, so a baseline is queued once per specification however many
    triggers ask for it. A new baseline version is a new configured model and gets its
    own row. A baseline that rejects a specification's data, for example for too little
    history, is marked not applicable and not run again. A run that fails for another
    reason, or is lost, is run again a day after it was claimed.
    """

    id: int | None = Field(primary_key=True, default=None, description="Primary key.")
    specification_id: int = Field(
        foreign_key="backtestspecification.id",
        ondelete="CASCADE",
        description="Foreign key to the `BacktestSpecification` the baseline runs on.",
    )
    specification: BacktestSpecification = Relationship()
    configured_model_id: int = Field(
        foreign_key="configuredmodeldb.id", description="Foreign key to the baseline's `ConfiguredModelDB` row."
    )
    status: SpecificationBaselineStatus = Field(
        default=SpecificationBaselineStatus.pending,
        sa_column=Column(SAEnum(SpecificationBaselineStatus, native_enum=False, length=32), nullable=False),
        description="`pending` until the run finishes, then `done`, `not_applicable` or `failed`.",
    )
    # Deleting the baseline's backtest deletes this row, so the next trigger runs it again.
    backtest_id: int | None = Field(
        default=None,
        foreign_key="backtest.id",
        ondelete="CASCADE",
        description="Foreign key to the baseline's `Backtest` once it is done.",
    )
    message: str | None = Field(default=None, description="Why the baseline is not applicable, when it is not.")
    claimed_at: UtcDatetime = Field(
        default_factory=utc_now,
        description="When the run was last queued, or when it failed. A pending or failed run is queued again a day after this.",
    )
    __table_args__ = (
        UniqueConstraint("specification_id", "configured_model_id", name="uq_specificationbaseline_model"),
    )


class ConfiguredModelRead(ModelConfiguration, DBModel):
    """API read shape for a `ConfiguredModelDB` plus its parent template."""

    name: str = Field(description="Canonical name of the configured model.")
    id: int = Field(description="Primary key of the configured model.")
    configuration_digest: str = Field(
        description="Digest of the configuration contents; backtests with the same template and digest ran "
        "the same configuration."
    )
    model_template: ModelTemplateDB = Field(description="Parent template the configuration extends.")

    @field_serializer("model_template", mode="wrap", when_used="json")
    def translate_model_template(self, value, handler):
        # ModelTemplateDB is a table model, so it cannot carry its own serializer without
        # translating stored dumps too.
        data = handler(value)
        if "description" in data:
            data["description"] = gettext(data["description"])
        return data


class QuantileTarget(DBModel):
    """A `(quantile, data_element_id)` pair declaring where to push a quantile of the predictive distribution.

    Used inside `PredictionSetup.quantile_targets` to tell the scheduled run
    which DHIS2 data element receives which quantile (e.g. median → element
    A, 90th-percentile → element B).
    """

    quantile: str = Field(
        description="Quantile as a numeric string (`'0.5'` for median, `'0.9'` for the 90th percentile, ...)."
    )
    data_element_id: str = Field(description="External data element id the quantile value is pushed to.")


class PredictionSetup(DBModel, table=True):
    """Persisted prediction-setup row: a recurring forecast schedule attached to a backtest."""

    id: int | None = Field(primary_key=True, default=None, description="Primary key.")
    created_by: str | None = Field(default=None, description=CREATED_BY_DESCRIPTION)
    name: str = Field(description="Human-friendly name for the setup.")
    created: UtcDatetime | None = Field(default=None, description="Server-side timestamp when the setup was created.")
    backtest_id: int = Field(
        foreign_key="backtest.id",
        unique=True,
        description="Foreign key to the parent `Backtest` (one-to-one).",
    )
    backtest: "Backtest" = Relationship(back_populates="prediction_setup")
    configured_model_id: int = Field(
        foreign_key="configuredmodeldb.id",
        description="Foreign key to the configured model the setup will run.",
    )
    configured_model: "ConfiguredModelDB" = Relationship()
    start_period: PeriodID | None = Field(
        default=None, description="Period the recurring run starts forecasting from; `None` means run-time default."
    )
    org_units: list[str] = Field(
        default_factory=list,
        sa_column=Column(JSON),
        description="Identifiers of the org units the setup forecasts for.",
    )
    covariate_sources: list[DataSource] = Field(
        default_factory=list,
        sa_column=Column(PydanticListType(DataSource)),
        description="Mapping of covariate names to data element ids used to source the inputs.",
    )
    period_type: str | None = Field(
        default=None, description="Granularity of the forecast periods (`month`, `week`, ...)."
    )
    schedule_cron_expression: str | None = Field(
        default=None,
        description="Standard cron expression for when the setup runs; `None` means manual-only.",
    )
    schedule_enabled: bool = Field(
        default=False, description="When True, the scheduler executes the setup at every cron tick."
    )
    quantile_targets: list[QuantileTarget] = Field(
        default_factory=list,
        sa_column=Column(PydanticListType(QuantileTarget)),
        description="Where to push each quantile of the predictive distribution.",
    )
    threshold_policy_id: int | None = Field(
        default=None,
        foreign_key="thresholdpolicy.id",
        ondelete="RESTRICT",
        description="Foreign key to the `ThresholdPolicy` this setup raises signals against; `None` means no signaling.",
    )
    threshold_policy: ThresholdPolicy | None = Relationship()
    predictions: list["Prediction"] = Relationship(back_populates="prediction_setup")
    observations: list["PredictionSetupObservation"] = Relationship(cascade_delete=True)


class PredictionSetupObservation(DBModel, table=True):
    """Observed disease cases for one (org unit, period), as last uploaded by a run of a `PredictionSetup`.

    Each run upserts the cases in its dataset, so the setup's predictions can be scored
    against the observed values once later runs bring them in.
    """

    __table_args__ = (
        UniqueConstraint(
            "prediction_setup_id", "org_unit", "period", name="uq_predictionsetupobservation_setup_org_unit_period"
        ),
    )

    id: int | None = Field(primary_key=True, default=None, description="Primary key.")
    prediction_setup_id: int = Field(
        foreign_key="predictionsetup.id",
        ondelete="CASCADE",
        description="Foreign key to the `PredictionSetup` whose runs uploaded the value.",
    )
    org_unit: str = Field(description="Identifier of the org unit the value is for.")
    period: PeriodID = Field(description="Period the value is for.")
    disease_cases: float = Field(description="Observed disease cases.")


class PredictionSetupRead(DBModel):
    """API read shape for a `PredictionSetup`. Same fields as the DB row but with the configured-model joined."""

    id: int = Field(description="Primary key of the setup.")
    name: str = Field(description="Human-friendly name for the setup.")
    created: UtcDatetime | None = Field(description="Server-side timestamp when the setup was created.")
    backtest_id: int = Field(description="Foreign key to the parent `Backtest`.")
    configured_model: ConfiguredModelRead = Field(description="Configured model the setup will run.")
    start_period: PeriodID | None = Field(
        description="Period the recurring run starts forecasting from; `None` means run-time default."
    )
    org_units: list[str] = Field(description="Identifiers of the org units the setup forecasts for.")
    covariate_sources: list[DataSource] = Field(
        description="Mapping of covariate names to data element ids used to source the inputs."
    )
    period_type: str | None = Field(description="Granularity of the forecast periods (`month`, `week`, ...).")
    schedule_cron_expression: str | None = Field(
        description="Standard cron expression for when the setup runs; `None` means manual-only."
    )
    schedule_enabled: bool = Field(description="When True, the scheduler executes the setup at every cron tick.")
    quantile_targets: list[QuantileTarget] = Field(
        description="Where to push each quantile of the predictive distribution."
    )
    threshold_policy: ThresholdPolicyRead | None = Field(
        default=None, description="Threshold policy this setup raises signals against; `None` means no signaling."
    )

    # Served under its old name and shape too, so clients from before the rename to
    # signals keep working. The schema flag marks it deprecated without a warning per response.
    @computed_field(  # type: ignore[prop-decorator]
        alias="alertPolicy",
        description="Deprecated alias for `thresholdPolicy`, with the old field names.",
        json_schema_extra={"deprecated": True},
    )
    @property
    def alert_policy(self) -> AlertPolicyRead | None:
        if self.threshold_policy is None:
            return None
        return AlertPolicyRead.model_validate(self.threshold_policy.model_dump())


class MonitoringSource(StrEnum):
    """Where a monitoring point's forecasts come from."""

    evaluation = "evaluation"
    prediction = "prediction"


class MonitoringPoint(DBModel):
    """One run of a prediction setup, a backtest split or a live prediction, compared with the baseline model.

    Values come from the metric's comparison operator: positive means better than the
    baseline and zero means equal. They are null where the comparison is undefined, for
    example a skill ratio against a baseline score of 0.
    """

    period: str = Field(description="Last period the run had data for, i.e. the period it predicted from.")
    source: MonitoringSource = Field(
        description="`evaluation` for a backtest split, `prediction` for a live prediction of the setup."
    )
    value: float | None = Field(
        description="The run's metric compared with the baseline's, over the forecasts both made that have an "
        "observed value, pooled over org units and horizons."
    )
    running_value: float | None = Field(
        description="The same comparison over all runs of the same source up to and including this one."
    )
    n_observed: int = Field(
        description="Number of (org unit, period, horizon) forecasts scored; grows as later runs bring in observed cases."
    )


class PredictionSetupMonitoring(DBModel):
    """A prediction setup's live performance on one metric relative to a baseline model, next to its backtest's."""

    metric_id: str = Field(description="Id of the metric that was computed.")
    baseline_model: str = Field(description="Name of the baseline model the values are compared with.")
    comparison_description: str = Field(description="One-line description of what the comparison values mean.")
    evaluation_value: float | None = Field(
        description="The backtest's aggregate metric compared with the baseline's backtest on the same "
        "specification; `None` until the baseline's backtest is done, or when the comparison is undefined."
    )
    points: list[MonitoringPoint] = Field(
        description="One entry per scored run: evaluation points first, then prediction points, each in period "
        "order. Evaluation points are missing until the baseline's backtest is done, and predictions without a "
        "stored baseline forecast are left out."
    )


OldBacktestRead = _BacktestRead


class BacktestRead(BacktestParams, _BacktestRead):
    """API read shape for a `Backtest`. Same fields as the DB row plus the joined dataset / model / setup links.

    The `BacktestParams` fields are read off the linked `BacktestSpecification` through
    `Backtest`'s properties of the same name, so the wire shape is unchanged by the
    specification extraction. Callers must eager-load `Backtest.specification`.
    """

    dataset: DataSetMeta = Field(description="Slim dataset summary the backtest evaluated against.")
    specification_id: int = Field(
        description="Id of the `BacktestSpecification` this backtest ran under; backtests sharing it are comparable."
    )
    aggregate_metrics: dict[str, float] = Field(
        description="Map of metric id to aggregated score across all splits / org units."
    )
    configured_model: ConfiguredModelRead | None = Field(
        description="Configured model used for the backtest, joined for convenience."
    )
    prediction_setup_id: int | None = Field(
        default=None, description="Id of the attached `PredictionSetup`, if one exists."
    )


class ForecastBase(DBModel):
    """Shared shape for a single (period, org_unit) forecast carrying its sample values."""

    period: PeriodID = Field(description="Period the forecast is for.")
    org_unit: str = Field(description="Identifier of the org unit the forecast is for.")
    values: list[float] = Field(
        default_factory=list,
        sa_type=JSON,
        description="Posterior sample values for this (period, org_unit). Quantiles are derived from these at read time.",
    )


class ForecastRead(ForecastBase):
    """API read shape for a forecast — currently identical to `ForecastBase`."""


class PredictionBase(DBModel):
    """Shared fields for every prediction shape (DB row, read view, ...)."""

    dataset_id: int = Field(
        foreign_key="dataset.id", description="Foreign key to the `DataSet` the prediction was run against."
    )
    prediction_setup_id: int | None = Field(
        default=None,
        foreign_key="predictionsetup.id",
        nullable=True,
        description="Foreign key to the `PredictionSetup` that triggered the run, if any.",
    )
    threshold_policy_id: int | None = Field(
        default=None,
        foreign_key="thresholdpolicy.id",
        ondelete="RESTRICT",
        description="Threshold policy captured when the run started; `None` means no policy was recorded.",
    )
    model_id: str = Field(description="Name of the configured model that produced the prediction.")
    n_periods: int = Field(description="Number of periods the model was asked to forecast.")
    name: str = Field(description="Human-friendly name for the prediction run.")
    created: UtcDatetime = Field(description="Server-side timestamp when the prediction row was created.")
    meta_data: dict = Field(
        default_factory=dict,
        sa_column=Column(JSON),
        description="Free-form metadata bag attached to the prediction (e.g. provenance, scheduler context).",
    )
    org_units: list[str] = Field(
        default_factory=list,
        sa_column=Column(JSON),
        description="Identifiers of the org units the prediction was run for.",
    )


class Prediction(PredictionBase, table=True):
    """Persisted prediction row. Owns its per-period forecasts and optionally belongs to a `PredictionSetup`."""

    id: int | None = Field(primary_key=True, default=None, description="Primary key.")
    created_by: str | None = Field(default=None, description=CREATED_BY_DESCRIPTION)
    forecasts: list["PredictionSamplesEntry"] = Relationship(back_populates="prediction", cascade_delete=True)
    dataset: DataSet = Relationship()
    model_db_id: int = Field(
        foreign_key="configuredmodeldb.id",
        description="Foreign key to the `ConfiguredModelDB` row used to run the prediction.",
    )
    configured_model: Optional["ConfiguredModelDB"] = Relationship()
    prediction_setup: Optional["PredictionSetup"] = Relationship(back_populates="predictions")
    baseline_for_prediction_id: int | None = Field(
        default=None,
        foreign_key="prediction.id",
        ondelete="CASCADE",
        description="For a baseline model's forecast made alongside a setup prediction, the id of that prediction.",
    )
    baseline_predictions: list["Prediction"] = Relationship(
        cascade_delete=True,
        sa_relationship_kwargs={"foreign_keys": "[Prediction.baseline_for_prediction_id]"},
    )
    threshold_policy: ThresholdPolicy | None = Relationship()


class PredictionInfo(PredictionBase):
    """Summary read view for a prediction — fields + joined dataset/model, no per-period forecasts."""

    id: int = Field(description="Primary key of the prediction.")
    configured_model: ConfiguredModelDB | None = Field(
        description="Configured model used for the prediction, joined for convenience."
    )
    dataset: DataSetMeta = Field(description="Slim dataset summary the prediction was run against.")

    @computed_field(  # type: ignore[prop-decorator]
        alias="alertPolicyId",
        description="Deprecated alias for `thresholdPolicyId`.",
        json_schema_extra={"deprecated": True},
    )
    @property
    def alert_policy_id(self) -> int | None:
        return self.threshold_policy_id


# PredictionInfo = PredictionBase.get_read_class()


class PredictionSetupReadWithPredictions(PredictionSetupRead):
    """`PredictionSetupRead` augmented with the list of predictions the setup has produced so far."""

    predictions: list[PredictionInfo] = Field(
        default=[],
        description="Predictions produced by this setup so far, summary view only.",
    )


class PredictionSamplesEntry(ForecastBase, table=True):
    """Persisted forecast row that belongs to a `Prediction` (not a backtest)."""

    __table_args__ = (Index("ix_predictionsamplesentry_prediction", "prediction_id"),)

    id: int | None = Field(primary_key=True, default=None, description="Primary key.")
    prediction_id: int = Field(foreign_key="prediction.id", description="Foreign key to the owning `Prediction`.")
    prediction: "Prediction" = Relationship(back_populates="forecasts")


class BacktestForecast(ForecastBase, table=True):
    """Persisted forecast row that belongs to a `Backtest` — adds train/seen-period context."""

    # Evaluation entries and plots read one backtest's forecasts, often for some org units (CLIM-1791).
    __table_args__ = (Index("ix_backtestforecast_backtest_org_unit", "backtest_id", "org_unit"),)

    id: int | None = Field(primary_key=True, default=None, description="Primary key.")
    backtest_id: int = Field(foreign_key="backtest.id", description="Foreign key to the owning `Backtest`.")
    last_train_period: PeriodID = Field(
        description="Most recent period included in the training window for this forecast."
    )
    last_seen_period: PeriodID = Field(
        description="Most recent period whose actuals were visible when this forecast was generated."
    )
    backtest: Backtest = Relationship(back_populates="forecasts")


class BacktestMetric(DBModel, table=True):
    """
    This class has been used when computing metrics per location/time_point/split_point adhoc
    in database.py. This id depcrecated and not used in the new metric system.
    Can be removed when no references left to this class.
    """

    id: int | None = Field(primary_key=True, default=None, description="Primary key.")
    backtest_id: int = Field(foreign_key="backtest.id", description="Foreign key to the owning `Backtest`.")
    metric_id: str = Field(description="Canonical metric identifier (e.g. `crps`, `mae`).")
    period: PeriodID = Field(
        description="Period this metric value applies to (currently always populated; aggregates handled elsewhere)."
    )
    # Should this be optional and be null for aggregate metrics?
    org_unit: str = Field(
        description="Org unit this metric value applies to (currently always populated; aggregates handled elsewhere)."
    )
    # Should this be optional and be null for aggregate metrics?
    last_train_period: PeriodID = Field(
        description="Most recent period included in the training window for this score."
    )
    last_seen_period: PeriodID = Field(
        description="Most recent period whose actuals were visible when this score was computed."
    )
    value: float = Field(description="Computed metric value.")
    backtest: Backtest = Relationship(back_populates="metrics")


# def test():
#     engine = create_engine("sqlite://")
#     DBModel.metadata.create_all(engine)
#     with Session(engine) as session:
#         backtest = Backtest(dataset_id="dataset_id", model_id="model_id")
#         forecast = BacktestForecast(
#             period="202101",
#             org_unity="RegionA",
#             last_train_period="202012",
#             last_seen_period="202012",
#             values=[1.0, 2.0, 3.0],
#         )
#         metric = BacktestMetric(
#             metric_id="metric_id", period="202101", last_train_period="202012", last_seen_period="202012", value=0.5
#         )
#         backtest.forecasts.append(forecast)
#         backtest.metrics.append(metric)
#         session.add(backtest)
#         session.commit()
#         print(session.exec(select(BacktestForecast)).all())

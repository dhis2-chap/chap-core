import hashlib
import json
import logging
from enum import Enum, StrEnum

import jsonschema
from pydantic import AliasChoices, ConfigDict
from sqlalchemy import JSON, Column, UniqueConstraint, false
from sqlalchemy import Enum as SAEnum
from sqlmodel import Field, Relationship, SQLModel

from chap_core.database.base_tables import CREATED_BY_DESCRIPTION, DBModel
from chap_core.database.hpo_tables import HpoRunDB
from chap_core.exceptions import ModelTemplateRevisionConflict
from chap_core.model_spec import PeriodType

logger = logging.getLogger(__name__)


def user_option_errors(user_options: dict | None, values: dict | None) -> list[str]:
    """What is wrong with ``values`` for a model declaring ``user_options``, one message per option.

    Reports option names the model does not declare, and values that do not match their option's
    own schema. Options left out are not reported: the model falls back to its defaults, and a
    chapkit schema has no literal default for options built with ``default_factory``. An option whose
    schema has a ``$ref`` is skipped, since the definitions it points to are not stored here, and so is
    one whose declared schema is itself invalid, which is the model's mistake rather than the user's.
    """
    user_options = user_options or {}
    values = values or {}
    errors = [f"{name}: not an option of this model" for name in sorted(set(values) - set(user_options))]
    for name in sorted(set(values) & set(user_options)):
        schema = user_options[name]
        if "$ref" in json.dumps(schema):
            continue
        try:
            jsonschema.validate(instance=values[name], schema=schema)
        except jsonschema.ValidationError as e:
            errors.append(f"{name}: {e.message}")
        except jsonschema.SchemaError as e:
            logger.debug(f"Not checking option {name}: its declared schema is invalid: {e.message}")
    return errors


def _horizon_aliases(bound: str) -> tuple[str, ...]:
    """Names accepted for a prediction-horizon field, canonical first.

    The `_length` spellings are what CHAP called these fields before they were
    aligned with chapkit's `_periods`. MLproject files in model repositories are
    written against the old names and are parsed with `extra="forbid"`, so those
    names have to keep validating. The camelCase forms mirror the REST API, whose
    request bodies use the alias generator on `DBModel`.
    """
    return (
        f"{bound}_prediction_periods",
        f"{bound}PredictionPeriods",
        f"{bound}_prediction_length",
        f"{bound}PredictionLength",
    )


class AuthorAssessedStatus(Enum):
    """Author-declared maturity rating of a model template.

    Surfaced to operators in model pickers so users can tell experimental
    work apart from validated work. The colour scheme mirrors a traffic
    light from least to most trustworthy.
    """

    gray = "gray"  # Gray: Not intended for use, or deprecated/meant for legacy use only.
    red = "red"  # Red: Highly experimental prototype - not at all validated and only meant for early experimentation
    orange = "orange"  # Orange: Has seen promise on limited data, needs manual configuration and careful evaluation
    yellow = "yellow"  # Yellow: Ready for more rigorous testing
    green = "green"  # Green: Validated, ready for use


class ModelTemplateRole(StrEnum):
    """What a model template is used for as a reference. Ordinary models have no role."""

    # Built into chap-core and run on backtest specifications as the bar any model should beat.
    baseline = "baseline"
    # A marketplace model flagged in its marketplace entry, compared against on request.
    comparison = "comparison"


class ModelTemplateMetaData(SQLModel):
    """Human-facing metadata for a model template — what the model is, who wrote it, how to cite it."""

    display_name: str = Field(
        default="No Display Name yet", description="Human-friendly name shown in model pickers and plot titles."
    )
    description: str = Field(
        default="No Description yet", description="Short paragraph explaining what the model does."
    )
    author_note: str = Field(
        default="No Author note yet", description="Free-form note from the author (e.g. caveats, intended use cases)."
    )
    author_assessed_status: AuthorAssessedStatus = Field(
        default=AuthorAssessedStatus("red"),
        description="Author-declared maturity of the model (gray/red/orange/yellow/green).",
    )
    author: str = Field(default="Unknown Author", description="Person or team that authored the model.")
    organization: str | None = Field(default=None, description="Affiliated organisation, if any.")
    organization_logo_url: str | None = Field(
        default=None, description="URL of an organisation logo to render next to the model."
    )
    contact_email: str | None = Field(default=None, description="Contact email for the model author / maintainer.")
    citation_info: str | None = Field(
        default=None, description="How to cite the model in publications (e.g. DOI, BibTeX)."
    )
    documentation_url: str | None = Field(default=None, description="URL to the model's external documentation.")


class ModelTemplateInformation(SQLModel):
    """Technical capabilities of a model template — what inputs it expects and what it can produce."""

    supported_period_type: PeriodType = Field(
        default=PeriodType.any, description="Period granularity the template supports (`month`, `week`, or `any`)."
    )
    user_options: dict | None = Field(
        default_factory=dict,
        sa_column=Column(JSON),
        description="JSON-schema-like dict describing the user-configurable options the template exposes.",
    )
    hpo_search_space: dict | None = Field(
        default=None,
        sa_column=Column(JSON),
        description="Search space used by HPO when tuning this template in `hpo` mode.",
    )
    required_covariates: list[str] = Field(
        default_factory=list,
        sa_column=Column(JSON),
        description="Covariate names the template must be given to run.",
    )
    # SQLModel's Field stub types validation_alias as str, but it is handed straight to
    # pydantic, which takes AliasChoices. The aliases are covered by tests/test_tables.py.
    min_prediction_periods: int | None = Field(  # type: ignore[call-overload]
        default=None,
        validation_alias=AliasChoices(*_horizon_aliases("min")),
        description="Minimum forecast horizon (in periods) the template supports.",
    )
    max_prediction_periods: int | None = Field(  # type: ignore[call-overload]
        default=None,
        validation_alias=AliasChoices(*_horizon_aliases("max")),
        description="Maximum forecast horizon (in periods) the template supports.",
    )
    target: str = Field(default="disease_cases", description="Name of the variable the model predicts.")
    allow_free_additional_continuous_covariates: bool = Field(
        default=False,
        description="When True, callers can attach extra continuous covariates beyond `required_covariates`.",
    )
    requires_geo: bool = Field(
        default=False, description="When True, the template needs a GeoJSON polygon set for spatial features."
    )


class ModelTemplateDB(DBModel, ModelTemplateMetaData, ModelTemplateInformation, table=True):
    """Persisted model-template row. Flat composition of metadata + capability mixins.

    A version is immutable. A new version adds a row and the old row becomes not live.
    """

    __table_args__ = (UniqueConstraint("name", "version", name="uq_modeltemplatedb_name_version"),)

    name: str = Field(description="Canonical identifier of the template, unique together with `version`.")
    id: int | None = Field(primary_key=True, default=None, description="Primary key.")
    source_url: str | None = Field(
        default=None, description="URL where the template's source lives (e.g. a GitHub repo)."
    )
    configured_models: list["ConfiguredModelDB"] = Relationship(back_populates="model_template", cascade_delete=True)
    version: str = Field(description="Template version label, typically a git tag or a seeding-config key.")
    source_digest: str | None = Field(
        default=None,
        description="The revision that this version came from, for example a Git commit SHA. It cannot change.",
    )
    is_live: bool = Field(
        default=True,
        description="True for the version that CHAP serves for this name. Old versions stay available by id.",
    )
    archived: bool = Field(
        default=False, description="When True, the template is hidden from default pickers but still resolvable."
    )
    uses_chapkit: bool = Field(
        default=False,
        description="When True, the template is served by a chapkit REST endpoint rather than an MLproject directory.",
    )
    # Stored as a string column so adding a role needs no database enum type.
    role: ModelTemplateRole | None = Field(
        default=None,
        sa_column=Column(SAEnum(ModelTemplateRole, native_enum=False, length=32), nullable=True),
        description="'baseline' or 'comparison' for reference models, null for ordinary models.",
    )
    # CHAP stores and returns the flag for the benchmarking server; nothing in CHAP acts on it.
    benchmarking: bool = Field(
        default=False,
        sa_column_kwargs={"server_default": false()},
        description="True when the model's marketplace entry opts it in to the marketplace benchmarks.",
    )


# Identity and lifecycle fields. CHAP does not compare these fields for drift. The role and
# the benchmarking flag come from the marketplace entry, not from the template source.
_NON_CONTENT_TEMPLATE_FIELDS = frozenset(
    {
        "id",
        "name",
        "version",
        "source_digest",
        "source_url",
        "is_live",
        "archived",
        "uses_chapkit",
        "role",
        "benchmarking",
    }
)


def drifted_template_content_fields(existing: ModelTemplateDB, incoming: ModelTemplateDB) -> list[str]:
    """Content fields where a new template differs from the stored version.

    A version is write-once, so CHAP drops these differences and tells the operator.
    """
    return sorted(
        field
        for field in ModelTemplateDB.model_fields
        if field not in _NON_CONTENT_TEMPLATE_FIELDS
        and getattr(existing, field, None) != getattr(incoming, field, None)
    )


def chapkit_revision_conflict(
    template: "ModelTemplateDB", reported_digest: str | None
) -> ModelTemplateRevisionConflict | None:
    """The conflict between a stored chapkit template and the revision its service reports now, or None.

    A chapkit template must report a git revision to run, so an unknown revision on either
    side is a conflict too. A version bump in the service creates a new row.
    """
    if template.source_digest is not None and template.source_digest == reported_digest:
        return None
    if reported_digest is None:
        how_to_fix = "build the image with the GIT_REVISION build arg, set a new info.version and register it again."
    elif template.source_digest is None:
        how_to_fix = "set a new info.version in the chapkit service and register it again."
    else:
        how_to_fix = (
            "set a new info.version in the chapkit service (built with the GIT_REVISION build arg) "
            "and register it again."
        )
    return ModelTemplateRevisionConflict(
        template.name, template.version, template.source_digest, reported_digest, how_to_fix
    )


class ModelConfiguration(SQLModel):
    """A specific choice of user-option values + extra covariates layered on top of a model template."""

    model_config = ConfigDict(extra="forbid")  # type: ignore[assignment]

    user_option_values: dict | None = Field(
        sa_column=Column(JSON),
        default_factory=dict,
        description="Values for the user-options declared by the parent `ModelTemplateDB.user_options` schema.",
    )
    additional_continuous_covariates: list[str] = Field(
        default_factory=list,
        sa_column=Column(JSON),
        description="Extra continuous covariates to pass to the model beyond the template's required set.",
    )


def compute_configuration_digest(configuration: ModelConfiguration) -> str:
    """Digest of the configuration contents. It is part of the configuration identity.

    A backtest reads its option values from its `ConfiguredModelDB` row. The digest
    makes a changed configuration a new row, so the old row keeps its values.
    """
    payload = json.dumps(
        {
            "user_option_values": configuration.user_option_values or {},
            "additional_continuous_covariates": configuration.additional_continuous_covariates or [],
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


class ConfiguredModelDB(ModelConfiguration, DBModel, table=True):
    """Persisted configured-model row — a `ModelTemplateDB` together with a specific configuration."""

    # model_config = ConfigDict(protected_namespaces=())
    __table_args__ = (
        UniqueConstraint(
            "model_template_id",
            "name",
            "configuration_digest",
            name="uq_configuredmodeldb_template_name_digest",
        ),
    )

    name: str = Field(
        description="Canonical identifier; conventionally `<template_name>` or `<template_name>:<config_stub>`. "
        "Unique per template version and configuration digest.",
    )
    id: int | None = Field(primary_key=True, default=None, description="Primary key.")
    created_by: str | None = Field(default=None, description=CREATED_BY_DESCRIPTION)
    configuration_digest: str = Field(
        default="", description="Digest of the configuration contents, see `compute_configuration_digest`."
    )
    is_live: bool = Field(
        default=True,
        description="True for the configuration that CHAP serves for this name. Old ones stay available by id.",
    )
    model_template_id: int = Field(
        foreign_key="modeltemplatedb.id",
        ondelete="CASCADE",
        description="Foreign key to the parent `ModelTemplateDB`.",
    )
    model_template: ModelTemplateDB = Relationship(back_populates="configured_models")
    archived: bool = Field(default=False, description="When True, the configured model is hidden from default pickers.")
    uses_chapkit: bool = Field(
        default=False, description="Inherited from the template; True for chapkit-hosted models."
    )
    hpo_run_id: int | None = Field(
        default=None,
        foreign_key="hporundb.id",
        ondelete="SET NULL",
        description="HPO run that produced this configuration, if any.",
    )
    hpo_run: HpoRunDB | None = Relationship()

    @property
    def display_name(self) -> str:
        """Derived display name stitched from the template and (optionally) a configuration stub.

        Configured models whose name contains ``:`` were created as
        ``<template_name>:<configuration_name>`` (see ``SessionWrapper.add_configured_model``);
        default configurations reuse their template's name verbatim.
        """
        template_display_name = self.model_template.display_name
        if ":" not in self.name:
            return template_display_name
        configuration_stub = self.name.rsplit(":", 1)[-1]
        configuration_display_name = configuration_stub.replace("_", " ").capitalize()
        return f"{template_display_name} [{configuration_display_name}]"

    @classmethod
    def _validate_model_configuration(cls, user_options, user_option_values):
        logger.debug("Validating model configuration")
        logger.debug(f"User options keys: {list(user_options.keys()) if user_options else []}")
        logger.debug(f"User option values keys: {list(user_option_values.keys()) if user_option_values else []}")
        schema = {
            "type": "object",
            "properties": user_options,
            "required": list({key for key, value in user_options.items() if "default" not in value}),
            "additionalProperties": False,
        }
        jsonschema.validate(instance=user_option_values, schema=schema)

    # @model_validator(mode='after')
    def validate_user_options(self, model):
        try:
            self._validate_model_configuration(model.model_template.user_options, model.user_option_values)
        except jsonschema.ValidationError as e:
            logger.error(f"Validation error in model configuration: {e}")
            option = ".".join(str(part) for part in e.path)
            raise ValueError(f"Invalid user options: {f'{option}: ' if option else ''}{e.message}") from e
        return model

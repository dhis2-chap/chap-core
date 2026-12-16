"""Validation logic for CHAP datasets."""

import logging

import numpy as np
import pandas as pd
from pydantic import BaseModel

from chap_core.external.model_configuration import ModelTemplateConfigV2
from chap_core.model_spec import PeriodType
from chap_core.spatio_temporal_data.temporal_dataclass import DataSet
from chap_core.time_period import Month, Week

logger = logging.getLogger(__name__)


class ValidationIssue(BaseModel):
    level: str  # "error" or "warning"
    message: str
    location: str | None = None
    time_periods: list[str] | None = None


def validate_dataset(
    dataset: DataSet,
    raw_df: pd.DataFrame | None = None,
    model_template_config: ModelTemplateConfigV2 | None = None,
    additional_continuous_covariates: list[str] | None = None,
) -> list[ValidationIssue]:
    """Validate a dataset for CHAP compatibility.

    Parameters
    ----------
    dataset : DataSet
        The loaded dataset to validate.
    raw_df : pd.DataFrame | None
        The raw DataFrame before loading (used for location completeness check).
    model_template_config : ModelTemplateConfigV2 | None
        Optional model config to validate against.
    additional_continuous_covariates : list[str] | None
        Extra covariates explicitly configured by the user (from ModelConfiguration).
        Only relevant when model_template_config.allow_free_additional_continuous_covariates is True.

    Returns
    -------
    list[ValidationIssue]
        List of validation issues found.
    """
    issues: list[ValidationIssue] = []

    issues.extend(_check_nan_covariates(dataset))

    if raw_df is not None:
        issues.extend(_check_location_completeness(raw_df))

    if model_template_config is not None:
        issues.extend(check_model_requirements(dataset, model_template_config))
        issues.extend(check_unused_covariates(dataset, model_template_config, additional_continuous_covariates))

    return issues


def check_model_requirements(dataset: DataSet, config: ModelTemplateConfigV2) -> list[ValidationIssue]:
    """The checks a model's own requirements make: its required covariates and its period type.

    ``chap validate`` reports them, and ``chap eval`` refuses to run when one of them is an error.
    """
    return [*_check_required_covariates(dataset, config), *_check_period_type(dataset, config)]


# `target_masked` is added by masking (CLIM-1300) and is never part of input data.
RESERVED_FIELDS = {"time_period", "location", "location_name", "disease_cases", "target_masked"}


def _check_nan_covariates(dataset: DataSet) -> list[ValidationIssue]:
    """Check for NaN values in covariate columns (excluding disease_cases)."""
    issues: list[ValidationIssue] = []
    field_names = dataset.field_names()
    non_numeric_warned: set[str] = set()
    for location, data in dataset.items():
        for field_name in field_names:
            if field_name in RESERVED_FIELDS:
                continue
            values = getattr(data, field_name)
            if not np.issubdtype(values.dtype, np.number):
                if field_name not in non_numeric_warned:
                    non_numeric_warned.add(field_name)
                    issues.append(
                        ValidationIssue(
                            level="warning",
                            message=f"Column '{field_name}' is non-numeric and is passed to the model as-is",
                        )
                    )
                continue
            if not np.issubdtype(values.dtype, np.floating):
                continue
            invalid = ~np.isfinite(values)
            if np.any(invalid):
                invalid_periods = [data.time_period[i].to_string() for i in np.flatnonzero(invalid)]
                issues.append(
                    ValidationIssue(
                        level="error",
                        message=f"Missing or non-finite values in '{field_name}'",
                        location=location,
                        time_periods=invalid_periods,
                    )
                )
    return issues


def _check_location_completeness(raw_df: pd.DataFrame) -> list[ValidationIssue]:
    """Check that every location has the same set of time periods."""
    issues: list[ValidationIssue] = []
    periods_per_location = raw_df.groupby("location")["time_period"].apply(set)
    all_periods = set().union(*periods_per_location)
    for location, periods in periods_per_location.items():
        missing = all_periods - periods
        if missing:
            issues.append(
                ValidationIssue(
                    level="error",
                    message="Location has fewer time periods than others",
                    location=str(location),
                    time_periods=sorted(missing),
                )
            )
    return issues


def missing_covariates(dataset: DataSet, covariates: list[str]) -> list[str]:
    """The covariates that are not columns in the dataset, in the order given and without repeats.

    Generated (``gen:``-prefixed) covariates are skipped, since they are computed from the data.
    """
    from chap_core.feature_generators import GEN_PREFIX

    dataset_fields = set(dataset.field_names())
    return [c for c in dict.fromkeys(covariates) if not c.startswith(GEN_PREFIX) and c not in dataset_fields]


def _check_required_covariates(dataset: DataSet, config: ModelTemplateConfigV2) -> list[ValidationIssue]:
    """Check that all required covariates from the model config are present."""
    dataset_fields = set(dataset.field_names())
    issues = [
        ValidationIssue(
            level="error",
            message=f"Required covariate '{covariate}' not found in dataset. "
            f"Available fields: {sorted(dataset_fields)}",
        )
        for covariate in missing_covariates(dataset, config.required_covariates)
    ]
    sample = next(iter(dataset.values()))
    issues.extend(
        ValidationIssue(
            level="error",
            message=f"Required covariate '{covariate}' is non-numeric",
        )
        for covariate in config.required_covariates
        if covariate in dataset_fields and not np.issubdtype(getattr(sample, covariate).dtype, np.number)
    )
    issues.extend(_check_generated_features(config))
    return issues


def require_model_covariates(
    dataset: DataSet, required_covariates: list[str], additional_continuous_covariates: list[str]
) -> None:
    """Raise if a covariate the model is configured to use is not a column in the dataset."""
    missing = missing_covariates(dataset, required_covariates + additional_continuous_covariates)
    if missing:
        raise ValueError(
            f"Dataset is missing covariate(s) {missing} that the model is configured to use. "
            f"Available fields: {sorted(dataset.field_names())}"
        )


def _check_generated_features(config: ModelTemplateConfigV2) -> list[ValidationIssue]:
    """Verify that gen:-prefixed covariates reference registered generators."""
    from chap_core.feature_generators import GEN_PREFIX, get_feature_generator

    issues = []
    for covariate in config.required_covariates:
        if covariate.startswith(GEN_PREFIX):
            generator_id = covariate[len(GEN_PREFIX) :]
            if get_feature_generator(generator_id) is None:
                issues.append(
                    ValidationIssue(
                        level="error",
                        message=f"Unknown feature generator '{generator_id}' in '{covariate}'",
                    )
                )
    return issues


def check_unused_covariates(
    dataset: DataSet,
    config: ModelTemplateConfigV2,
    additional_continuous_covariates: list[str] | None = None,
    model_covariates: list[str] | None = None,
) -> list[ValidationIssue]:
    """Warn about dataset covariate columns not referenced by the model.

    ``model_covariates`` are covariates the model is known to receive, such as the list a
    chapkit service stored for the configuration (its own default when none was sent).
    They count as used whether or not the template allows free additional covariates.
    """
    from chap_core.feature_generators import GEN_PREFIX

    dataset_fields = set(dataset.field_names()) - RESERVED_FIELDS
    used = {rc for rc in config.required_covariates if not rc.startswith(GEN_PREFIX)}
    if config.allow_free_additional_continuous_covariates:
        used |= set(additional_continuous_covariates or [])
    used |= set(model_covariates or [])
    unused = dataset_fields - used

    return [
        ValidationIssue(
            level="warning",
            message=f"Column '{col}' is present in the dataset but not used by the model",
        )
        for col in sorted(unused)
    ]


def _check_period_type(dataset: DataSet, config: ModelTemplateConfigV2) -> list[ValidationIssue]:
    """Check that the dataset period type matches the model's supported period type."""
    issues: list[ValidationIssue] = []
    if config.supported_period_type == PeriodType.any:
        return issues

    first_period = dataset.period_range[0]
    if config.supported_period_type == PeriodType.month and not isinstance(first_period, Month):
        issues.append(
            ValidationIssue(
                level="error",
                message=f"Model requires monthly data but dataset has {type(first_period).__name__.lower()} periods",
            )
        )
    elif config.supported_period_type == PeriodType.week and not isinstance(first_period, Week):
        issues.append(
            ValidationIssue(
                level="error",
                message=f"Model requires weekly data but dataset has {type(first_period).__name__.lower()} periods",
            )
        )
    return issues

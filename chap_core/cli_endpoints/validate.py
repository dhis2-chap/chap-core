"""Validate commands for CHAP CLI."""

from __future__ import annotations

import itertools
import json
import logging
import sys
from typing import TYPE_CHECKING, Annotated

from cyclopts import Parameter

from chap_core.api_types import BacktestParams, RunConfig
from chap_core.cli_endpoints._args import (
    EVAL_DEFAULT_BACKTEST,
    DataConfigurationArg,
    DatasetCsvArg,
    DataSourceMappingArg,
    LocationsArg,
    RunConfigArg,
)
from chap_core.cli_endpoints._common import (
    discover_geojson,
    inspect_model_template,
    load_data_configuration,
    load_dataset_from_csv,
    read_dataset_table,
    resolve_csv_path,
)

if TYPE_CHECKING:
    import pandas as pd

    from chap_core.services.dataset_validation import ValidationIssue
    from chap_core.spatio_temporal_data.temporal_dataclass import DataSet

logger = logging.getLogger(__name__)


def validate_cmd(
    dataset_csv: DatasetCsvArg,
    model_name: Annotated[
        str | None,
        Parameter(help="Model path (local directory) or GitHub URL to validate dataset against"),
    ] = None,
    data_source_mapping: DataSourceMappingArg = None,
    data_configuration: DataConfigurationArg = None,
    run_config: RunConfigArg = RunConfig(),
    backtest_params: Annotated[
        BacktestParams | None,
        Parameter(
            help="Backtest settings whose evaluation window masked ranges must stay out of. Given here or by a "
            "Chap project, a masked range in the window is an error; otherwise it is a warning for the window "
            "of chap eval's defaults."
        ),
    ] = None,
    locations: LocationsArg = None,
):
    """Validate a dataset (CSV, or Parquet dataset files) for CHAP compatibility.

    Checks dataset structure and content, reporting any issues found.
    Optionally validates that the dataset meets a specific model's requirements.
    Masked ranges are checked against the evaluation window of a backtest. With --backtest-params, or
    in a Chap project (its eval settings), a masked range in the window is an error, as `chap eval`
    refuses it; without them, it is a warning for the window of `chap eval`'s defaults.

    Examples:
        # Basic validation
        chap validate --dataset-csv ./data/vietnam.csv

        # Validate against a model
        chap validate --dataset-csv ./data/vietnam.csv \\
            --model-name https://github.com/dhis2-chap/minimalist_example_r

        # Check that masked ranges fit the dataset
        chap validate --dataset-csv ./data/vietnam.csv --data-configuration ./data/vietnam.data.json

        # Validate Parquet dataset files (finds ./data/locations.parquet or .geojson)
        chap validate --dataset ./data/observations.parquet
    """

    from chap_core.services.dataset_validation import validate_dataset

    column_mapping = None
    if data_source_mapping is not None:
        logger.info(f"Loading column mapping from {data_source_mapping}")
        with open(data_source_mapping) as f:
            column_mapping = json.load(f)

    csv_path, url_geojson_path = resolve_csv_path(dataset_csv, find_locations=locations is None)
    try:
        raw_df, _ = read_dataset_table(csv_path, column_mapping)
    except ValueError as e:
        print(f"Error reading dataset: {e}")
        sys.exit(1)

    for required_col in ("time_period", "location"):
        if required_col not in raw_df.columns:
            print(f"Error: Required column '{required_col}' not found in CSV.")
            print(f"Available columns: {list(raw_df.columns)}")
            sys.exit(1)

    try:
        data_config = load_data_configuration(data_configuration)
    except ValueError as e:
        print(f"Error in data configuration {data_configuration}: {e}")
        sys.exit(1)

    try:
        geojson_path = locations or url_geojson_path or discover_geojson(csv_path)
        dataset = load_dataset_from_csv(csv_path, geojson_path, column_mapping, data_config)
    except ValueError as e:
        print(f"Error loading dataset: {e}")
        _report_period_gaps(raw_df)
        sys.exit(1)

    model_template_config = None
    if model_name is not None:
        with inspect_model_template(model_name, run_config) as template:
            model_template_config = template.model_template_config

    issues = validate_dataset(dataset, raw_df=raw_df, model_template_config=model_template_config)
    issues.extend(_check_masked_ranges(dataset, backtest_params))

    errors = [i for i in issues if i.level == "error"]
    warnings = [i for i in issues if i.level == "warning"]

    if warnings:
        print(f"\nWarnings ({len(warnings)}):")
        for issue in warnings:
            _print_issue(issue)

    if errors:
        print(f"\nErrors ({len(errors)}):")
        for issue in errors:
            _print_issue(issue)
        sys.exit(1)

    if not issues:
        print("Validation passed: no issues found.")


def _check_masked_ranges(dataset: DataSet, backtest_params: BacktestParams | None) -> list[ValidationIssue]:
    """The error `chap eval` would stop with when a masked range falls in its evaluation window.

    Without ``backtest_params``, the window of `chap eval`'s defaults is checked, as a warning, since
    the backtest that will be run is not known.
    """
    from chap_core.assessment.target_mask import check_mask_outside_evaluation_window
    from chap_core.services.dataset_validation import ValidationIssue

    params = backtest_params or EVAL_DEFAULT_BACKTEST
    try:
        check_mask_outside_evaluation_window(dataset, params.n_periods, params.n_splits, params.stride)
    except ValueError as e:
        if backtest_params is not None:
            return [ValidationIssue(level="error", message=str(e))]
        return [
            ValidationIssue(
                level="warning",
                message=f"{e} This is for chap eval's default backtest; give --backtest-params to check yours.",
            )
        ]
    return []


def _print_issue(issue: ValidationIssue):
    parts = [f"  - {issue.message}"]
    if issue.location:
        parts.append(f"    Location: {issue.location}")
    if issue.time_periods:
        parts.append(f"    Time periods: {_format_period_ranges(issue.time_periods)}")
    print("\n".join(parts))


def _format_period_ranges(periods: list[str]) -> str:
    """Group consecutive periods into ranges for compact display."""
    if not periods:
        return ""
    if len(periods) == 1:
        return periods[0]

    ranges = []
    range_start = 0
    for i in range(1, len(periods)):
        if not _is_adjacent(periods[i - 1], periods[i]):
            ranges.append((range_start, i - 1))
            range_start = i
    ranges.append((range_start, len(periods) - 1))

    parts = []
    for start_idx, end_idx in ranges:
        if start_idx == end_idx:
            parts.append(periods[start_idx])
        else:
            count = end_idx - start_idx + 1
            parts.append(f"{periods[start_idx]} to {periods[end_idx]} ({count} periods)")
    return ", ".join(parts)


def _is_adjacent(a: str, b: str) -> bool:
    """Check if two period strings are adjacent (e.g. 2008-01 and 2008-02)."""
    from chap_core.time_period import TimePeriod

    try:
        pa = TimePeriod.parse(a)
        pb = TimePeriod.parse(b)
        return bool(pb == pa + pa.time_delta)
    except Exception:
        return False


def _report_period_gaps(raw_df: pd.DataFrame):
    """Analyze and report per-location period gaps when dataset loading fails."""
    from chap_core.time_period import TimePeriod

    for location in sorted(raw_df["location"].unique()):
        loc_periods = sorted(raw_df[raw_df["location"] == location]["time_period"].unique())
        if len(loc_periods) < 2:
            continue

        try:
            parsed = [TimePeriod.parse(p) for p in loc_periods]
        except Exception:  # noqa: S112 — skip locations with unparseable periods
            continue

        delta = parsed[0].time_delta
        missing = []
        for p1, p2 in itertools.pairwise(parsed):
            expected = p1 + delta
            while expected != p2:
                missing.append(expected.to_string())
                expected = expected + delta
                if len(missing) > 1000:
                    break

        if missing:
            formatted = _format_period_ranges(missing)
            print(f"  Location '{location}': missing {formatted}")


def register_commands(app):
    """Register validate commands with the CLI app."""
    app.command(name="validate")(validate_cmd)

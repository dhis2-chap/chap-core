"""Causal counterfactual scenario comparison command."""

from __future__ import annotations

import logging
from pathlib import Path  # noqa: TC003 — used at runtime via cyclopts get_type_hints()
from typing import TYPE_CHECKING, Annotated

from cyclopts import Parameter

from chap_core.api_types import RunConfig
from chap_core.assessment.target_mask import as_future_data
from chap_core.cli_endpoints._args import (  # noqa: TC001 — used at runtime via cyclopts get_type_hints()
    DatasetCsvArg,
    ModelNameArg,
)
from chap_core.cli_endpoints._common import (
    discover_geojson,
    get_configuration,
    get_estimator,
    load_dataset_from_csv,
    read_dataset_table,
    resolve_csv_path,
    resolve_period_arg,
    warn_unused_covariates,
)

if TYPE_CHECKING:
    import pandas as pd

    from chap_core.file_io.dataset_files import DatasetFileMetadata

logger = logging.getLogger(__name__)


def _validate_datasets(original_df: pd.DataFrame, cf_df: pd.DataFrame, counterfactual_columns: list[str]) -> None:
    """Validate that two datasets are compatible for counterfactual comparison.

    Raises ValueError if any of the following conditions are not met:
    - Both datasets cover exactly the same (location, time_period) pairs.
    - Every column listed in counterfactual_columns is present in both datasets.
    - At least one value differs in each listed column between the two datasets.
    """
    # A CSV reader turns a period such as 201001 into a number, while Parquet keeps it as text.
    original_df = original_df.astype({"location": str, "time_period": str})
    cf_df = cf_df.astype({"location": str, "time_period": str})
    original_periods = set(zip(original_df["location"], original_df["time_period"], strict=False))
    cf_periods = set(zip(cf_df["location"], cf_df["time_period"], strict=False))
    if original_periods != cf_periods:
        raise ValueError("Datasets do not cover the same time periods and locations.")

    for col in counterfactual_columns:
        if col not in original_df.columns:
            raise ValueError(f"Column '{col}' not found in original dataset.")
        if col not in cf_df.columns:
            raise ValueError(f"Column '{col}' not found in counterfactual dataset.")

    key = ["location", "time_period"]
    original_aligned = original_df.set_index(key)[counterfactual_columns].sort_index()
    cf_aligned = cf_df.set_index(key)[counterfactual_columns].sort_index()
    identical_cols = [col for col in counterfactual_columns if _same_values(original_aligned[col], cf_aligned[col])]
    if identical_cols:
        raise ValueError(f"No differences found in counterfactual columns: {identical_cols}")


def _check_same_dataset_settings(
    original: DatasetFileMetadata | None, counterfactual: DatasetFileMetadata | None
) -> None:
    """Both files must load the same way: a Parquet file's target column and masked ranges change its columns."""

    def settings(metadata: DatasetFileMetadata | None) -> tuple[str, list]:
        if metadata is None:
            return "disease_cases", []
        return metadata.dataset.target_column, metadata.dataset.masked_ranges

    if settings(original) != settings(counterfactual):
        raise ValueError(
            "The dataset and the counterfactual must have the same target column and masked ranges. "
            f"The dataset has {settings(original)}, the counterfactual {settings(counterfactual)}; "
            "a CSV has disease_cases and no masked ranges."
        )


def _same_values(original: pd.Series, counterfactual: pd.Series) -> bool:
    """Compare values, not dtypes: a CSV may read a column as integers where Parquet has decimals."""
    from pandas.api.types import is_numeric_dtype

    if is_numeric_dtype(original) and is_numeric_dtype(counterfactual):
        return original.astype(float).equals(counterfactual.astype(float))
    return original.equals(counterfactual)


def causal_cmd(
    model_name: ModelNameArg,
    dataset_csv: DatasetCsvArg,
    counterfactual_csv: Annotated[str, Parameter(help="Path or URL to the counterfactual dataset CSV")],
    counterfactual_columns: Annotated[
        list[str],
        Parameter(
            help="Column names that hold counterfactual values",
            consume_multiple=True,
        ),
    ],
    split_period: Annotated[
        str,
        Parameter(
            help=(
                "Period where training ends and prediction begins (e.g. '2023-01' or '2023W01'). "
                "Also accepts a relative index: '+n' for the n-th period from the start, '-n' for "
                "the n-th period from the end of the dataset (both 1-based)."
            )
        ),
    ],
    output_file: Annotated[
        Path,
        Parameter(help="Path for original predictions NetCDF file; counterfactual saved to {stem}_cf.nc"),
    ],
    cf_start_period: Annotated[
        str | None,
        Parameter(
            help=(
                "Period where counterfactual values begin as historic context during prediction "
                "(must be before split_period). When set, periods from here up to split_period "
                "use counterfactual covariates instead of original values. Defaults to split_period. "
                "Also accepts a relative index: '+n' for the n-th period from the start, '-n' for "
                "the n-th period from the end of the dataset (both 1-based)."
            )
        ),
    ] = None,
    run_config: Annotated[
        RunConfig,
        Parameter(help="Model execution configuration"),
    ] = RunConfig(),
    model_configuration_yaml: Annotated[
        Path | None,
        Parameter(help="Path to YAML file with model-specific configuration parameters"),
    ] = None,
    plot: Annotated[
        bool,
        Parameter(help="Generate a side-by-side comparison plot (HTML) alongside the NetCDF output"),
    ] = False,
    plot_overlayed: Annotated[
        bool,
        Parameter(
            "--plot-overlayed",
            help=(
                "Generate a single overlaid original-vs-counterfactual plot (HTML); mutually "
                "exclusive with --plot. Observed cases are shown only up to the split period."
            ),
        ),
    ] = False,
    plot_title: Annotated[
        str | None,
        Parameter("--plot-title", help="Override the top-level chart title (both plot modes)"),
    ] = None,
    plot_x_label: Annotated[
        str | None,
        Parameter("--plot-x-label", help='X-axis title (both plot modes); defaults to "Time period"'),
    ] = None,
    plot_y_label: Annotated[
        str | None,
        Parameter("--plot-y-label", help='Y-axis title (both plot modes); defaults to "Disease cases"'),
    ] = None,
    original_label: Annotated[
        str,
        Parameter("--original-label", help="Display name for the original dataset in plots"),
    ] = "Original",
    counterfactual_label: Annotated[
        str,
        Parameter("--counterfactual-label", help="Display name for the counterfactual dataset in plots"),
    ] = "Counterfactual",
    confidence_intervals: Annotated[
        bool,
        Parameter(
            "--confidence-intervals",
            help="Draw forecast confidence-interval bands in plots (both plot modes)",
        ),
    ] = True,
):
    """Train a model on the original dataset up to split_period and predict on both datasets.

    Validates that the two datasets share the same time periods and locations, that the listed
    counterfactual columns are present in both, and that they actually differ. Then trains the
    model once on the original data up to (but not including) split_period and generates
    predictions from split_period to the end of the dataset for both the original and
    counterfactual inputs.

    When cf_start_period is given, the counterfactual prediction uses original historic data
    up to cf_start_period and counterfactual historic data from cf_start_period to split_period,
    rather than using only original data as historical context.

    Results are written to two NetCDF files: output_file (original) and
    output_file with a _cf suffix (counterfactual).

    split_period and cf_start_period also accept a relative period index instead of an exact
    period string: '+n' selects the n-th period from the start of the dataset, '-n' selects the
    n-th period from the end (both 1-based, e.g. '-1' is the dataset's last period).

    Pass --plot for a per-location side-by-side comparison plot, or --plot-overlayed for a single
    overlaid plot where the original and counterfactual forecasts share one set of axes and the
    observed cases are drawn only up to the split period. The two flags are mutually exclusive.
    --plot-title overrides the chart title, --plot-x-label / --plot-y-label override the default
    axis titles ("Time period" / "Disease cases"),
    --original-label / --counterfactual-label set the dataset display names (default
    "Original" / "Counterfactual") used for the subplot titles, legend entries, and the composed
    chart title, and --no-confidence-intervals hides the forecast uncertainty bands. All of these
    apply to both --plot and --plot-overlayed.

    Examples:
        # Train on original data up to 2023-01, predict on both scenarios
        chap causal --model-name https://github.com/dhis2-chap/minimalist_example_lag \\
            --dataset-csv ./data/original.csv \\
            --counterfactual-csv ./data/counterfactual.csv \\
            --counterfactual-columns rainfall \\
            --split-period 2023-01 \\
            --output-file ./results/causal.nc

        # Equivalent, using a relative index for split_period (3rd-to-last period)
        chap causal --model-name https://github.com/dhis2-chap/minimalist_example_lag \\
            --dataset-csv ./data/original.csv \\
            --counterfactual-csv ./data/counterfactual.csv \\
            --counterfactual-columns rainfall \\
            --split-period=-3 \\
            --output-file ./results/causal.nc

        # Overlaid plot with custom title and axis labels
        chap causal --model-name https://github.com/dhis2-chap/minimalist_example_lag \\
            --dataset-csv ./data/original.csv \\
            --counterfactual-csv ./data/counterfactual.csv \\
            --counterfactual-columns rainfall \\
            --split-period 2023-01 \\
            --output-file ./results/causal.nc \\
            --plot-overlayed --plot-title "Rainfall scenario" --plot-x-label Month --plot-y-label Cases

    """
    from chap_core.assessment.dataset_splitting import train_test_split
    from chap_core.assessment.evaluation import Evaluation
    from chap_core.assessment.evaluation_metadata import EvaluatedModel
    from chap_core.datatypes import SamplesWithTruth
    from chap_core.log_config import initialize_logging
    from chap_core.models.model_template import ModelTemplate
    from chap_core.models.utils import CHAP_RUNS_DIR
    from chap_core.time_period import TimePeriod

    initialize_logging(run_config.debug, run_config.log_file)

    if plot and plot_overlayed:
        raise ValueError("Specify only one of --plot and --plot-overlayed")

    original_csv_path, url_geojson_path = resolve_csv_path(dataset_csv)
    cf_csv_path, _ = resolve_csv_path(counterfactual_csv)
    geojson_path = url_geojson_path or discover_geojson(original_csv_path)

    original_df, original_metadata = read_dataset_table(original_csv_path)
    cf_df, cf_metadata = read_dataset_table(cf_csv_path)
    _check_same_dataset_settings(original_metadata, cf_metadata)
    _validate_datasets(original_df, cf_df, counterfactual_columns)

    available_periods = original_df["time_period"].apply(TimePeriod.parse)
    split_period_obj = resolve_period_arg(split_period, available_periods, "split_period")
    cf_start_period_obj = None
    if cf_start_period is not None:
        cf_start_period_obj = resolve_period_arg(cf_start_period, available_periods, "cf_start_period")
        if cf_start_period_obj >= split_period_obj:
            raise ValueError(
                f"cf_start_period ({cf_start_period}) must be strictly before split_period ({split_period})."
            )

    original_dataset = load_dataset_from_csv(original_csv_path, geojson_path)
    cf_dataset = load_dataset_from_csv(cf_csv_path, geojson_path)

    logger.info(f"Loading model template from {model_name}")
    template = ModelTemplate.from_directory_or_github_url(
        model_name,
        base_working_dir=run_config.runs_dir or CHAP_RUNS_DIR,
        ignore_env=run_config.ignore_environment,
        run_dir_type=run_config.run_directory_type,
        is_chapkit_model=run_config.is_chapkit_model,
        as_chapkit=run_config.as_chapkit,
    )

    with template:
        configuration = get_configuration(model_configuration_yaml)
        estimator = get_estimator(template, configuration)
        warn_unused_covariates(original_dataset, template.model_template_config, configuration, estimator)
        model_info = estimator.model_information

        train_data, original_test_data = train_test_split(original_dataset, split_period_obj)
        _, cf_test_data = train_test_split(cf_dataset, split_period_obj)

        logger.info(f"Training on original dataset up to {train_data.period_range[-1]}")
        predictor = estimator.train(train_data)

        logger.info("Predicting on original dataset")
        original_predictions = predictor.predict(train_data, as_future_data(original_test_data))

        logger.info("Predicting on counterfactual dataset")
        if cf_start_period_obj is not None:
            cf_historical_full, _ = train_test_split(cf_dataset, split_period_obj)
            cf_hist_from_start = cf_historical_full.restrict_time_period(slice(cf_start_period_obj, None))
            if cf_start_period_obj == train_data.period_range[0]:
                cf_historic_data = cf_hist_from_start
            else:
                original_pre_cf, _ = train_test_split(original_dataset, cf_start_period_obj)
                cf_historic_data = original_pre_cf.join_on_time(cf_hist_from_start)
        else:
            cf_historic_data = train_data

        cf_predictions = predictor.predict(cf_historic_data, as_future_data(cf_test_data))

        original_swt = original_test_data.merge(original_predictions, result_dataclass=SamplesWithTruth)
        cf_swt = cf_test_data.merge(cf_predictions, result_dataclass=SamplesWithTruth)

        model = EvaluatedModel.from_template(template, configuration, info=model_info, name=model_name)
        last_train_period = train_data.period_range[-1]

        historical_context_periods = Evaluation.calculate_periods_from_years(train_data, years=6)
        historical_observations = Evaluation.extract_historical_observations(
            train_data, last_train_period, historical_context_periods
        )

        eval_original = Evaluation.from_samples_with_truth(
            [original_swt],
            last_train_period,
            historical_observations=historical_observations,
            historical_context_periods=historical_context_periods,
        ).with_model(model)
        eval_cf = Evaluation.from_samples_with_truth(
            [cf_swt],
            last_train_period,
            historical_observations=historical_observations,
            historical_context_periods=historical_context_periods,
        ).with_model(model)

        cf_output_file = output_file.with_stem(output_file.stem + "_cf")
        logger.info(f"Saving original predictions to {output_file}")
        eval_original.to_file(output_file)

        logger.info(f"Saving counterfactual predictions to {cf_output_file}")
        eval_cf.to_file(cf_output_file)

        if plot or plot_overlayed:
            plot_path = output_file.with_suffix(".html")
            logger.info(f"Generating counterfactual plot to {plot_path}")
            if plot_overlayed:
                from chap_core.assessment.causal_plot import plot_counterfactual_overlayed

                chart = plot_counterfactual_overlayed(
                    eval_original,
                    eval_cf,
                    counterfactual_columns,
                    title=plot_title,
                    x_label=plot_x_label,
                    y_label=plot_y_label,
                    original_label=original_label,
                    counterfactual_label=counterfactual_label,
                    show_confidence_intervals=confidence_intervals,
                )
            else:
                from chap_core.assessment.causal_plot import plot_counterfactual

                chart = plot_counterfactual(
                    eval_original,
                    eval_cf,
                    counterfactual_columns,
                    title=plot_title,
                    x_label=plot_x_label,
                    y_label=plot_y_label,
                    original_label=original_label,
                    counterfactual_label=counterfactual_label,
                    show_confidence_intervals=confidence_intervals,
                )
            chart.save(str(plot_path))
            logger.info(f"Plot saved to {plot_path}")


def register_commands(app):
    from cyclopts import App

    from chap_core.cli_endpoints.build_counterfactual import build_counterfactual_cmd

    causal_app = App(name="causal", default_command=causal_cmd)
    causal_app.command(name="build-counterfactual")(build_counterfactual_cmd)
    app.command(causal_app)

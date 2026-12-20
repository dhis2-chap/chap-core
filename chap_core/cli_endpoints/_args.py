"""Reusable cyclopts argument annotations for CHAP CLI commands.

Defining the ``Annotated[..., Parameter(...)]`` blocks once here keeps help
strings in sync across commands and avoids duplication.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from cyclopts import Parameter

from chap_core.api_types import BacktestParams, RunConfig

ModelNameArg = Annotated[
    str,
    Parameter(
        help="Model path (local directory), GitHub URL, chapkit service URL, chapkit container image "
        "(docker://<image>, run for the duration of the command) or built-in model (builtin:<name>). "
        "Examples: /path/to/model, https://github.com/org/model, http://localhost:8000, "
        "docker://ghcr.io/chap-models/chapkit_ghr_model:sha-84fbe77"
    ),
]

DatasetCsvArg = Annotated[
    str,
    Parameter(
        name=["--dataset-csv", "--dataset"],
        help="Path or URL to the dataset: a CSV file with columns time_period, location, disease_cases "
        "and climate covariates (rainfall, temperature, etc.), with its polygons in a .geojson file of the "
        "same name; or a Parquet observations file as for the REST upload, with its chap.* settings, whose "
        "locations file is found by replacing 'observations' with 'locations' in the name "
        "(.parquet, then .geojson). See docs/webapi/dataset-files.md.",
    ),
]

LocationsArg = Annotated[
    Path | None,
    Parameter(
        help="Locations file for the dataset, GeoJSON or GeoParquet, for a CSV or a Parquet dataset. Without it, "
        "the file is found next to the dataset by name."
    ),
]

RunConfigArg = Annotated[
    RunConfig,
    Parameter(
        help="Model execution configuration. Use --run-config.is-chapkit-model for chapkit models, "
        "--run-config.debug for verbose logging, --run-config.ignore-environment to skip env setup"
    ),
]

# The backtest chap eval runs when no --backtest-params are given.
EVAL_DEFAULT_BACKTEST = BacktestParams(n_periods=3, n_splits=7, stride=1)

BacktestParamsArg = Annotated[
    BacktestParams,
    Parameter(
        help="Backtest configuration. Use --backtest-params.n-periods for forecast horizon, "
        "--backtest-params.n-splits for number of train/test splits, "
        "--backtest-params.stride for step size between splits, "
        "--backtest-params.n-retrain for number of retrains across the splits"
    ),
]

ModelConfigYamlArg = Annotated[
    Path | None,
    Parameter(help="Path to YAML file with model-specific configuration parameters"),
]

DataConfigurationArg = Annotated[
    Path | None,
    Parameter(
        help="Path to a JSON or YAML file with data settings, in the same shape as the REST dataset payload. "
        'Masks disease_cases in the given ranges for this run. Example: {"maskedRanges": '
        '[{"start": "2021-06", "end": "2021-08"}]}'
    ),
]

DataSourceMappingArg = Annotated[
    Path | None,
    Parameter(
        help="Path to JSON file mapping model covariate names to CSV column names. "
        'Format: {"model_name": "csv_column"}. Example: {"rainfall": "precipitation_mm"}'
    ),
]

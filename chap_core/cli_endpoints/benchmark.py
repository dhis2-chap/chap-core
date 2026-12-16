"""Benchmark commands for CHAP CLI."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

from cyclopts import Parameter

from chap_core.api_types import RunConfig
from chap_core.cli_endpoints._args import (
    EVAL_DEFAULT_BACKTEST,
    BacktestParamsArg,
    ModelConfigYamlArg,
    ModelNameArg,
    RunConfigArg,
)

logger = logging.getLogger(__name__)

BenchmarkDirArg = Annotated[Path, Parameter(help="The benchmark directory, which holds benchmark.yaml")]


def _load_dataset(dataset_csv: Path):
    from chap_core.cli_endpoints._common import discover_geojson, load_dataset_from_csv

    return load_dataset_from_csv(dataset_csv, discover_geojson(dataset_csv))


def init_cmd(
    directory: BenchmarkDirArg,
    dataset_csv: Annotated[
        Path,
        Parameter(help="CSV file with the data every model is evaluated on. It is not copied into the benchmark."),
    ],
    backtest_params: BacktestParamsArg = EVAL_DEFAULT_BACKTEST,
) -> None:
    """Create a benchmark: a dataset and backtest parameters that models are compared under.

    Writes benchmark.yaml to the directory, with the path and checksum of the dataset, the
    backtest parameters and the org units that are evaluated.
    """
    from chap_core.benchmark import BENCHMARK_FILE, Benchmark

    benchmark = Benchmark.create(directory, dataset_csv, _load_dataset(dataset_csv), backtest_params)
    logger.info(f"Created {benchmark.root / BENCHMARK_FILE}")


def run_cmd(
    directory: BenchmarkDirArg = Path(),
    *,
    model_name: ModelNameArg,
    run_config: RunConfigArg = RunConfig(),
    model_configuration_yaml: ModelConfigYamlArg = None,
) -> None:
    """Evaluate a model on a benchmark and register the evaluation.

    The model is run as by `chap eval`, on the benchmark's dataset with its backtest parameters.
    The result is written to evaluations/ in the benchmark directory and added to evaluations.jsonl.
    Stops before running the model if the dataset has changed since the benchmark was created.
    """
    from chap_core.benchmark import Benchmark
    from chap_core.cli_endpoints.evaluate import eval_cmd

    benchmark = Benchmark.load(directory)
    benchmark.check_dataset_unchanged()
    benchmark.evaluated_dataset(_load_dataset(benchmark.dataset_csv))
    evaluation_file = benchmark.new_evaluation_file(model_name)
    eval_cmd(
        model_name=model_name,
        dataset_csv=str(benchmark.dataset_csv),
        output_file=evaluation_file,
        backtest_params=benchmark.specification.backtest_params,
        run_config=run_config,
        model_configuration_yaml=model_configuration_yaml,
    )
    benchmark.register(evaluation_file)
    logger.info(f"Registered {evaluation_file} on the benchmark")


def show_cmd(directory: BenchmarkDirArg = Path()) -> None:
    """List the evaluations registered on a benchmark with their main metrics."""
    import pandas as pd

    from chap_core.benchmark import Benchmark
    from chap_core.database.settings import DEFAULT_METRIC_ORDER

    evaluations = Benchmark.load(directory).evaluations()
    if not evaluations:
        print("No evaluations are registered on the benchmark.")
        return
    rows = [
        {
            "model": evaluation.model.name if evaluation.model else None,
            "created": evaluation.created.strftime("%Y-%m-%d %H:%M") if evaluation.created else None,
            **{metric: evaluation.metrics.get(metric) for metric in DEFAULT_METRIC_ORDER[:6]},
        }
        for evaluation in evaluations
    ]
    print(pd.DataFrame(rows).to_string(index=False))


def selection_bias_cmd(
    directory: BenchmarkDirArg = Path(),
    *,
    baseline_model: Annotated[
        str,
        Parameter(help="The model the others are compared with, by the name it was given to chap benchmark run"),
    ],
    metric: Annotated[
        str,
        Parameter(help="Id of a mean-aggregated metric with a comparison operator, such as crps_log1p or mae"),
    ] = "crps_log1p",
    horizon_distance: Annotated[
        int | None,
        Parameter(help="Score only this horizon distance. By default every horizon distance is scored."),
    ] = None,
) -> None:
    """Estimate how much picking the best model on a benchmark flatters it.

    The best model is the one with the best comparison with the baseline over all split points.
    Part of its lead is luck. The estimate comes from a bootstrap over the benchmark's split
    points: each draw picks the best model on the drawn split points and is scored on the ones
    it left out. No model is run again. The newest evaluation of each model and configuration
    is used.
    """
    import pandas as pd

    from chap_core.benchmark import Benchmark

    candidates, analysis = Benchmark.load(directory).selection_bias(baseline_model, metric, horizon_distance)
    estimate = analysis.estimate
    validation_value = float(estimate.final_values[estimate.final_index])
    picked = candidates[estimate.final_index]
    assert picked.model is not None
    table = pd.DataFrame(
        {
            "model": [candidate.model.name if candidate.model else None for candidate in candidates],
            "file": [candidate.file for candidate in candidates],
            "validation_value": estimate.final_values,
            "draws_picked": estimate.n_draws_picked,
        }
    ).sort_values("validation_value", ascending=False, na_position="last")
    print(
        f"Metric: {metric}, compared with {baseline_model}\n"
        f"Split points: {len(analysis.split_periods)} ({analysis.split_periods[0]} to {analysis.split_periods[-1]}), "
        f"horizon distances: {', '.join(map(str, analysis.horizon_distances))}\n"
        f"Draws: {estimate.n_draws}, of which {estimate.n_draws_scored} scored, "
        f"in blocks of {estimate.block_size} split points\n\n"
        f"{table.to_string(index=False)}\n\n"
        f"Picked model:     {picked.model.name}\n"
        f"Validation value: {validation_value:.4f}\n"
        f"Estimated bias:   {estimate.estimated_bias:.4f}\n"
        f"Estimated value:  {validation_value - estimate.estimated_bias:.4f} on new data"
    )


def register_commands(app):
    """Register the benchmark commands with the CLI app."""
    from cyclopts import App

    benchmark_app = App(name="benchmark", help="Compare models under one evaluation setup.")
    benchmark_app.command(name="init")(init_cmd)
    benchmark_app.command(name="run")(run_cmd)
    benchmark_app.command(name="show")(show_cmd)
    benchmark_app.command(name="selection-bias")(selection_bias_cmd)
    app.command(benchmark_app)

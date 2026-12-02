import shutil

import pytest
import yaml

from chap_core.api_types import BacktestParams
from chap_core.benchmark import Benchmark
from chap_core.cli_endpoints.benchmark import init_cmd, run_cmd, show_cmd
from chap_core.exceptions import ChapBenchmarkError

PARAMS = BacktestParams(n_periods=3, n_splits=2)


@pytest.fixture
def benchmark_dir(tmp_path, laos_csv):
    """A benchmark on a copy of the Laos dataset, so tests can change the data."""
    dataset_csv = tmp_path / "data" / laos_csv.name
    dataset_csv.parent.mkdir()
    shutil.copy(laos_csv, dataset_csv)
    shutil.copy(laos_csv.with_suffix(".geojson"), dataset_csv.with_suffix(".geojson"))
    directory = tmp_path / "benchmark"
    init_cmd(directory, dataset_csv=dataset_csv, backtest_params=PARAMS)
    return directory


def test_init_writes_the_dataset_and_the_setup(benchmark_dir):
    written = yaml.safe_load((benchmark_dir / "benchmark.yaml").read_text())

    assert written["dataset_csv"] == "../data/laos_subset.csv"
    assert written["backtest_params"]["n_splits"] == 2
    assert len(written["org_units"]) == 3
    assert Benchmark.load(benchmark_dir).specification.setup.params == PARAMS


def test_init_refuses_an_existing_benchmark(benchmark_dir, laos_csv):
    with pytest.raises(ChapBenchmarkError, match="already exists"):
        init_cmd(benchmark_dir, dataset_csv=laos_csv, backtest_params=PARAMS)


def test_run_registers_every_evaluation(benchmark_dir, capsys):
    run_cmd(benchmark_dir, model_name="builtin:seasonal_median")
    run_cmd(benchmark_dir, model_name="builtin:global_median")

    benchmark = Benchmark.load(benchmark_dir)
    evaluations = benchmark.evaluations()
    assert [evaluation.model.name for evaluation in evaluations if evaluation.model] == [
        "builtin:seasonal_median",
        "builtin:global_median",
    ]
    assert all((benchmark.root / evaluation.file).is_file() for evaluation in evaluations)
    assert all("crps" in evaluation.metrics for evaluation in evaluations)

    show_cmd(benchmark_dir)
    shown = capsys.readouterr().out
    assert "builtin:seasonal_median" in shown
    assert "builtin:global_median" in shown


def test_run_refuses_a_changed_dataset(benchmark_dir):
    benchmark = Benchmark.load(benchmark_dir)
    with benchmark.dataset_csv.open("a") as file:
        file.write("\n")

    with pytest.raises(ChapBenchmarkError, match="has changed since the benchmark was created"):
        run_cmd(benchmark_dir, model_name="builtin:seasonal_median")
    assert benchmark.evaluations() == []

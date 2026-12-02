# Benchmarks

A benchmark is a directory that fixes a dataset and the backtest parameters, so that every model evaluated on it is scored on the same forecasts. It also keeps a list of every evaluation made on it.

A [Chap project](projects.md) is the place to work on one model. A benchmark is the place to compare several.

## Create a benchmark

```console
chap benchmark init laos-benchmark --dataset-csv ./example_data/laos_subset.csv --backtest-params.n-splits 12
```

This writes `laos-benchmark/benchmark.yaml`:

```yaml
dataset_csv: ../example_data/laos_subset.csv
dataset_sha256: 9f9db6714170f338cc1481dde66c606046034f0d81c51e3b3f65d17e5d6f012a
backtest_params:
  n_periods: 3
  n_splits: 12
  stride: 1
  n_retrain: 1
  future_weather_provider: climatology
org_units:
- Bokeo
- Savannakhet
- Vientiane[prefecture]
```

The dataset is not copied. A dataset inside the benchmark directory or next to it is stored relative to the directory, so the two can be moved together. A dataset further away is stored as an absolute path. `org_units` are the org units that are evaluated: the ones in the dataset with target data before the evaluation window.

`chap benchmark init` loads the dataset and checks that it can be evaluated with the backtest parameters. Nothing is written when the check fails, or when the directory already holds a `benchmark.yaml`.

## Evaluate a model on it

```console
chap benchmark run laos-benchmark --model-name builtin:seasonal_median
chap benchmark run laos-benchmark --model-name https://github.com/dhis2-chap/minimalist_example_uv
```

The model is run as by `chap eval`, with the benchmark's dataset and backtest parameters. `--model-configuration-yaml` and the `--run-config` options work as they do there. Each run writes a NetCDF file to `evaluations/` in the benchmark directory and adds a line to `evaluations.jsonl` with the file, the model, its version and configuration, the Chap version, the time and the aggregated metrics.

`chap benchmark run` stops before running the model if the dataset file is not the one the benchmark was created with, since the new evaluation would not be comparable with the earlier ones. Restore the file, or create a new benchmark for the new data.

`evaluations.jsonl` is the record of every model tried on the benchmark. Do not remove lines from it: an estimate of how much the best model's score is flattered by having been picked among many depends on all of them being there.

## See the evaluations

```console
chap benchmark show laos-benchmark
```

prints one row per evaluation with the model, the time and the main metrics. The NetCDF files in `evaluations/` work with the other commands, for example `chap export-metrics --input-files laos-benchmark/evaluations/*.nc --output-file metrics.csv`.

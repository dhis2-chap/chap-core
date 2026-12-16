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

`chap benchmark run`, `show` and `selection-bias` use the current directory when no benchmark directory is given, so inside the benchmark the same command is:

```console
cd laos-benchmark
chap benchmark run --model-name builtin:seasonal_median
```

Only the current directory is looked at, not its parents.

The model is run as by `chap eval`, with the benchmark's dataset and backtest parameters. `--model-configuration-yaml` and the `--run-config` options work as they do there. Each run writes a NetCDF file to `evaluations/` in the benchmark directory and adds a line to `evaluations.jsonl` with the file, the model, its version and configuration, the Chap version, the time and the aggregated metrics.

`chap benchmark run` stops before running the model if the dataset file is not the one the benchmark was created with, since the new evaluation would not be comparable with the earlier ones. Restore the file, or create a new benchmark for the new data.

`evaluations.jsonl` is the record of every model tried on the benchmark. Do not remove lines from it: the [selection bias](#selection-bias) estimate depends on all of them being there.

## See the evaluations

```console
chap benchmark show laos-benchmark
```

prints one row per evaluation with the model, the time and the main metrics. The NetCDF files in `evaluations/` work with the other commands, for example `chap export-metrics --input-files laos-benchmark/evaluations/*.nc --output-file metrics.csv`.

## Selection bias

The model with the best score on a benchmark is flattered by having been picked: part of its lead over the others is luck, and it is gone on new data. `chap benchmark selection-bias` estimates how much:

```console
chap benchmark run laos-benchmark --model-name builtin:global_median
chap benchmark selection-bias laos-benchmark --baseline-model builtin:global_median
```

Models are ranked on a metric compared with a baseline model, as on the leaderboard in the Modeling App, so the baseline must have been evaluated on the benchmark, along with at least two other models. `--baseline-model` takes the name the baseline was given to `chap benchmark run`. `--metric` chooses the metric (default `crps_log1p`). The newest evaluation of each model and configuration is used.

```text
Metric: crps_log1p, compared with builtin:global_median
Split points: 12 (201110 to 201209), horizon distances: 1
Draws: 2000, of which 1995 scored, in blocks of 3 split points

                  model                                                  file  validation_value  draws_picked
    builtin:persistence     evaluations/persistence-20261202-113845-7790c5.nc          0.528002          1983
builtin:seasonal_median evaluations/seasonal_median-20261202-104543-68604b.nc          0.102558            12

Picked model:     builtin:persistence
Validation value: 0.5280
Estimated bias:   0.0039
Estimated value:  0.5241 on new data
```

The validation value is the picked model's comparison with the baseline over all split points, and the estimated value is what to expect on new data: the validation value minus the estimated bias. The estimate comes from a bootstrap over the benchmark's split points. Each draw picks the best model on the split points it draws and is scored on the ones it left out. No model is run again. `draws_picked` shows how often each model was the pick: when one model wins every draw, the bias is zero.

The estimate needs enough split points. With several horizon distances, a left-out split point is only scored when it shares no target period with a drawn one, and a benchmark with `n_periods: 3` needs about 20 split points for that. With fewer, the command says so. `--horizon-distance 1` scores only the forecasts one period ahead, which works from 4 split points.

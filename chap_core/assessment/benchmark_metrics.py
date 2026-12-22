"""One metric of every model in `BenchmarkResults`, as an array over the forecast cells.

The metric of each forecast cell is held in an ``xr.DataArray`` with dimensions ``entry``,
``location``, ``split_period`` and ``horizon_distance``. An entry is one model's evaluation, in
the order of the results, with the coordinates ``model`` and ``is_baseline``: two entries can
have the same model name when the model was evaluated with different configurations. The split
period of a forecast is its origin, the last period its model had data for, as in
`BenchmarkResults.split_periods`, and the coordinate ``target_period`` on ``(split_period,
horizon_distance)`` is the period it forecast. A cell that a model did not forecast, or that has
no observation, is NaN.

``cut`` and ``truth`` split the array the way they split `BenchmarkResults`, so a protocol can
be evaluated on the metric without computing it again for every cutoff.

``to_netcdf`` saves the array with the backtest parameters and the metric's id, and
``from_netcdf`` reads it back. The entries' references and forecasts are not saved: a loaded
entry knows its model name and whether it is a baseline run, and its forecasts cannot be read.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import xarray as xr

from chap_core.api_types import BacktestParams
from chap_core.assessment.benchmark_results import (
    BenchmarkEntry,
    check_retrained_at_every_split,
    following_split_periods,
    period_offsets,
)
from chap_core.assessment.flat_representations import DataDimension, origin_periods
from chap_core.assessment.forecast_cells import CELL_KEYS
from chap_core.assessment.metrics import get_metric
from chap_core.time_period import TimePeriod

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from chap_core.assessment.benchmark_results import BenchmarkResults
    from chap_core.assessment.forecast_cells import ForecastCells
    from chap_core.assessment.metrics.base import Metric

DIMS = ("entry", "location", "split_period", "horizon_distance")
STRING_COORDS = ("model", "location", "split_period", "target_period")


class BenchmarkMetrics:
    """
    One metric of every model in benchmark results, per forecast cell.

    Attributes:
        data: The metric, on the dimensions ``entry``, ``location``, ``split_period`` and
            ``horizon_distance``, with the coordinates ``model``, ``is_baseline`` and ``target_period``
        params: The backtest parameters the models were evaluated with
        entries: The evaluations along ``entry``, for reporting results back
        metric: The metric the array holds
    """

    def __init__(self, data: xr.DataArray, params: BacktestParams, entries: Sequence[BenchmarkEntry], metric: Metric):
        if data.dims != DIMS:
            raise ValueError(f"The metric array must have the dimensions {DIMS}, not {data.dims}")
        if data.sizes["entry"] != len(entries):
            raise ValueError(f"The metric array has {data.sizes['entry']} entries, but {len(entries)} were given")
        self.data = data
        self.params = params
        self.entries = list(entries)
        self.metric = metric

    @classmethod
    def from_results(cls, results: BenchmarkResults, metric: Metric) -> BenchmarkMetrics:
        """
        Compute ``metric`` on every forecast cell of every entry in ``results``.

        Raises:
            ValueError: if the metric has no value per location, time period and horizon distance
        """
        missing = set(DataDimension) - set(metric.spec.output_dimensions)
        if missing:
            raise ValueError(
                f"Metric '{metric.spec.metric_id}' has no value per {', '.join(sorted(missing))}, "
                "so it cannot be held per forecast cell"
            )
        tables = [_detailed(metric, entry) for entry in results.entries]
        rows = pd.concat(tables) if tables else pd.DataFrame(columns=["location", "split_period", "horizon_distance"])
        locations = sorted(rows["location"].unique())
        splits = sorted(rows["split_period"].unique(), key=TimePeriod.parse)
        horizons = sorted(int(h) for h in rows["horizon_distance"].unique())

        values = np.full((len(tables), len(locations), len(splits), len(horizons)), np.nan)
        for i, table in enumerate(tables):
            codes = (
                pd.Index(locations).get_indexer(pd.Index(table["location"])),
                pd.Index(splits).get_indexer(pd.Index(table["split_period"])),
                pd.Index(horizons).get_indexer(pd.Index(table["horizon_distance"])),
            )
            values[i][codes] = table["metric"].to_numpy(dtype=float)

        data = xr.DataArray(
            values,
            dims=DIMS,
            coords={
                "model": ("entry", np.asarray([e.model for e in results.entries], dtype=object)),
                "is_baseline": ("entry", np.asarray([e.is_baseline for e in results.entries], dtype=bool)),
                "location": np.asarray(locations, dtype=object),
                "split_period": np.asarray(splits, dtype=object),
                "horizon_distance": np.asarray(horizons, dtype=np.int64),
                "target_period": (("split_period", "horizon_distance"), _target_periods(splits, horizons)),
            },
            name=metric.spec.metric_id,
        )
        return cls(data, results.params, results.entries, metric)

    def candidates(self, baseline: str) -> BenchmarkMetrics:
        """The entries to pick the best model from: no baseline runs, and not the model named ``baseline``."""
        keep = [i for i, entry in enumerate(self.entries) if not entry.is_baseline and entry.model != baseline]
        return self._with(self.data.isel(entry=keep), [self.entries[i] for i in keep])

    def baseline(self, name: str) -> xr.DataArray:
        """The metric of the baseline model ``name``, without the ``entry`` dimension. Raises ValueError if there is none."""
        matches = [i for i, entry in enumerate(self.entries) if entry.model == name]
        if not matches:
            raise ValueError(
                f"The baseline '{name}' has not been evaluated. Models evaluated: {sorted({e.model for e in self.entries})}"
            )
        return self.data.isel(entry=matches[-1])

    def split_periods(self) -> list[str]:
        """The split periods of the array, in order: the last period each forecast's model had data for."""
        return [str(p) for p in self.data.split_period.values]

    def cut(self, cutoff: str) -> BenchmarkMetrics:
        """
        What an analysis run at ``cutoff`` sees: the metric of the forecasts whose target period is before it.

        ``cutoff`` is the first period whose observation is not known yet. A cell whose target
        period is the cutoff or later is NaN, and a split period with no such cells is left out.
        Every horizon distance is kept, even one with no cell left.

        Raises:
            ValueError: if the models were not retrained at every split
        """
        check_retrained_at_every_split(self.params)
        target = self.data.target_period.values
        known = xr.DataArray(
            period_offsets(target.ravel(), cutoff).reshape(target.shape) < 0,
            dims=("split_period", "horizon_distance"),
        )
        kept = self.data.where(known).isel(split_period=known.any("horizon_distance").values)
        return self._with(kept, self.entries)

    def truth(self, cutoff: str, n_splits: int) -> BenchmarkMetrics:
        """
        The metric of the forecasts a model deployed at ``cutoff`` makes: those of the first
        ``n_splits`` split periods from the last period before ``cutoff`` on.

        Raises:
            ValueError: if the models were not retrained at every split, or fewer than ``n_splits``
                split periods follow the cutoff
        """
        check_retrained_at_every_split(self.params)
        selected = following_split_periods(self.split_periods(), cutoff, n_splits)
        return self._with(self.data.sel(split_period=selected), self.entries)

    def to_netcdf(self, path: str | Path) -> None:
        """Save the array, the backtest parameters and the metric's id to a netCDF file at ``path``."""
        data = self.data.assign_coords({name: self.data[name].astype(str) for name in STRING_COORDS})
        data.attrs = {"backtest_params": self.params.model_dump_json(), "metric_id": self.metric.spec.metric_id}
        data.to_netcdf(path)

    @classmethod
    def from_netcdf(cls, path: str | Path) -> BenchmarkMetrics:
        """
        Read metrics saved with ``to_netcdf``.

        The entries have their model name as reference, and their forecasts cannot be read.

        Raises:
            ValueError: if the file's metric is not a registered metric
        """
        with xr.open_dataarray(path) as opened:
            data = opened.load()
        metric_id = data.attrs.pop("metric_id")
        metric_cls = get_metric(metric_id)
        if metric_cls is None:
            raise ValueError(f"The metrics in {path} are of an unknown metric '{metric_id}'")
        params = BacktestParams.model_validate_json(data.attrs.pop("backtest_params"))
        data = data.assign_coords({name: data[name].astype(object) for name in STRING_COORDS})
        entries = [
            BenchmarkEntry(model=str(model), reference=str(model), load=_not_saved(str(model)), is_baseline=bool(flag))
            for model, flag in zip(data.model.values, data.is_baseline.values, strict=True)
        ]
        return cls(data, params, entries, metric_cls())

    def _with(self, data: xr.DataArray, entries: Sequence[BenchmarkEntry]) -> BenchmarkMetrics:
        return BenchmarkMetrics(data, self.params, entries, self.metric)


def _not_saved(model: str) -> Callable[[], ForecastCells]:
    def load() -> ForecastCells:
        raise ValueError(f"The forecasts of '{model}' were not saved with its metrics")

    return load


def _detailed(metric: Metric, entry: BenchmarkEntry) -> pd.DataFrame:
    """The metric of each cell of ``entry``, by location, split period and horizon distance. NaN without an observation."""
    cells = entry.cells()
    # The metric only has the observed cells. Keep the others, so that the split periods are those of the results.
    table = cells.keys.merge(metric.compute_detailed_from_cells(cells), on=CELL_KEYS, how="left")
    table = table.assign(time_period=[TimePeriod.parse(str(p)).id for p in table["time_period"]])
    return pd.DataFrame(
        {
            "location": table["location"].astype(str).to_numpy(),
            "split_period": origin_periods(table).to_numpy(dtype=object),
            "horizon_distance": table["horizon_distance"].astype(np.int64).to_numpy(),
            "metric": table["metric"].to_numpy(dtype=float),
        }
    )


def _target_periods(splits: list[str], horizons: list[int]) -> np.ndarray:
    """The period forecast from each split period at each horizon distance."""
    target = np.empty((len(splits), len(horizons)), dtype=object)
    for i, split in enumerate(splits):
        parsed = TimePeriod.parse(split)
        for j, horizon in enumerate(horizons):
            target[i, j] = (parsed + horizon * parsed.time_delta).id
    return target

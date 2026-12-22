"""The evaluations of several models under one evaluation setup, independent of where they are stored.

A backtest specification in the database and a benchmark directory both hold evaluations of
models on the same dataset under the same backtest parameters. Each builds `BenchmarkResults`
from its own storage, and analyses such as the selection bias of the best model take it from
there. The forecasts of an entry are only read when they are first needed.

When every model was retrained at every split (``n_retrain == n_splits``), each forecast was made
as it would be in deployment, by a model trained on the data before its origin. Then ``cut``
gives what an analysis run at an earlier cutoff would have seen, and ``truth`` the forecasts a
model deployed at that cutoff would have made next, without running a model again. That is
what evaluating a model-selection protocol needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from chap_core.assessment.flat_representations import horizon_diff, origin_periods
from chap_core.time_period import TimePeriod

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from chap_core.api_types import BacktestParams
    from chap_core.assessment.evaluation import Evaluation
    from chap_core.assessment.forecast_cells import ForecastCells


@dataclass
class BenchmarkEntry:
    """
    One model's evaluation in the results.

    Attributes:
        model: Name of the model
        reference: What the storage knows the evaluation by (a stored backtest, a line of a
            benchmark's evaluation list), for reporting results back. Analyses do not use it.
        load: Reads the forecast cells of the evaluation
        is_baseline: Whether the storage holds the evaluation as a baseline run rather than as a
            candidate model
    """

    model: str
    reference: Any
    load: Callable[[], ForecastCells]
    is_baseline: bool = False
    _cells: ForecastCells | None = field(default=None, init=False, repr=False)

    def cells(self) -> ForecastCells:
        """The forecast cells of the evaluation, read the first time they are asked for."""
        if self._cells is None:
            self._cells = self.load()
        return self._cells


class BenchmarkResults:
    """The evaluations of several models on one dataset under the same backtest parameters."""

    def __init__(self, params: BacktestParams, entries: Sequence[BenchmarkEntry]):
        self.params = params
        self.entries = list(entries)

    @classmethod
    def from_evaluations(cls, evaluations: Mapping[str, Evaluation], baseline: str | None = None) -> BenchmarkResults:
        """
        Results from evaluations in memory, by model name. ``baseline`` names the baseline run.

        Raises:
            ValueError: if there are no evaluations or they were run with different backtest parameters
        """
        if not evaluations:
            raise ValueError("Benchmark results need at least one evaluation")
        params = {name: evaluation.metadata.params for name, evaluation in evaluations.items()}
        if len({p.model_dump_json() for p in params.values()}) > 1:
            raise ValueError(f"The evaluations were run with different backtest parameters: {params}")
        return cls(
            next(iter(params.values())),
            [
                BenchmarkEntry(model=name, reference=name, load=evaluation.to_cells, is_baseline=name == baseline)
                for name, evaluation in evaluations.items()
            ],
        )

    def candidates(self, baseline: str) -> list[BenchmarkEntry]:
        """The entries to pick the best model from: no baseline runs, and not the model named ``baseline``."""
        return [entry for entry in self.entries if not entry.is_baseline and entry.model != baseline]

    def baseline(self, name: str) -> BenchmarkEntry:
        """The evaluation of the baseline model ``name``. Raises ValueError if there is none."""
        matches = [entry for entry in self.entries if entry.model == name]
        if not matches:
            raise ValueError(
                f"The baseline '{name}' has not been evaluated. Models evaluated: {sorted({e.model for e in self.entries})}"
            )
        return matches[-1]

    def split_periods(self) -> list[str]:
        """The origins of the forecasts of any entry, in order: the last period each forecast's model had data for."""
        return sorted({p for entry in self.entries for p in origin_periods(entry.cells().keys)}, key=TimePeriod.parse)

    def cut(self, cutoff: str) -> BenchmarkResults:
        """
        What an analysis run at ``cutoff`` sees: the forecasts whose target period is before it.

        ``cutoff`` is the first period whose observation is not known yet. A forecast made before
        it that targets it or a later period is left out, since it could not be scored yet.

        Raises:
            ValueError: if the models were not retrained at every split
        """
        check_retrained_at_every_split(self.params)
        return self._subset(lambda cells: period_offsets(cells.keys.time_period, cutoff) < 0)

    def truth(self, cutoff: str, n_splits: int) -> BenchmarkResults:
        """
        The forecasts a model deployed at ``cutoff`` makes: those of the first ``n_splits`` split
        periods from the last period before ``cutoff`` on.

        Raises:
            ValueError: if the models were not retrained at every split, or fewer than ``n_splits``
                split periods follow the cutoff
        """
        check_retrained_at_every_split(self.params)
        selected = set(following_split_periods(self.split_periods(), cutoff, n_splits))
        return self._subset(lambda cells: origin_periods(cells.keys).isin(selected).to_numpy())

    def _subset(self, keep: Callable[[ForecastCells], np.ndarray]) -> BenchmarkResults:
        def entry(original: BenchmarkEntry) -> BenchmarkEntry:
            def load() -> ForecastCells:
                cells = original.cells()
                return cells.subset(keep(cells))

            return BenchmarkEntry(original.model, original.reference, load, original.is_baseline)

        return BenchmarkResults(self.params, [entry(e) for e in self.entries])


def check_retrained_at_every_split(params: BacktestParams) -> None:
    """Raise ValueError unless the models were retrained at every split, as ``cut`` and ``truth`` need."""
    if params.n_retrain != params.n_splits:
        raise ValueError(
            f"The models were trained {params.n_retrain} times over {params.n_splits} splits. They must "
            "be retrained at every split (n_retrain == n_splits) for their forecasts to be the ones they would "
            "make in deployment."
        )


def following_split_periods(split_periods: Iterable[str], cutoff: str, n_splits: int) -> list[str]:
    """
    The first ``n_splits`` of ``split_periods`` from the last period before ``cutoff`` on, in order.

    Raises:
        ValueError: if fewer than ``n_splits`` of them follow the cutoff
    """
    periods = list(split_periods)
    following = [p for p, offset in zip(periods, period_offsets(periods, cutoff), strict=True) if offset >= -1]
    if len(following) < n_splits:
        raise ValueError(f"Only {len(following)} split periods follow {cutoff}, not {n_splits}")
    return sorted(following, key=TimePeriod.parse)[:n_splits]


def period_offsets(periods: Iterable[str], reference: str) -> np.ndarray:
    """How many periods each period is after ``reference`` (negative before it)."""
    return np.array([horizon_diff(str(p), reference) - 1 for p in periods], dtype=np.int64)

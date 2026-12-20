"""Selection bias of picking the best model on a backtest specification.

The estimate is described in `chap_core.assessment.selection_bias`. This module reads the
candidates and the baseline of a stored specification and gives the estimate as an API response.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from pydantic import Field
from sqlmodel import col, select

from chap_core.assessment.benchmark_results import BenchmarkEntry, BenchmarkResults
from chap_core.assessment.evaluation import Evaluation
from chap_core.assessment.metrics import get_comparison_description
from chap_core.assessment.selection_bias import SelectionBiasError, calculate_selection_bias, selection_bias_metric
from chap_core.database.base_tables import DBModel
from chap_core.database.database import SessionWrapper
from chap_core.database.settings import SettingsManager
from chap_core.database.tables import (
    Backtest,
    BacktestSpecification,
    SpecificationBaseline,
    SpecificationBaselineStatus,
    is_not_archived_model_backtest,
    is_not_baseline_backtest,
)

if TYPE_CHECKING:
    from sqlmodel import Session

__all__ = ["SelectionBias", "SelectionBiasError", "SpecificationNotFoundError", "get_selection_bias"]


class SpecificationNotFoundError(Exception):
    """Raised when the backtest specification does not exist."""


class SelectionBiasCandidate(DBModel):
    """A candidate model, its comparison with the baseline over all split points and how often the draws pick it."""

    backtest_id: int = Field(description="Id of the candidate's backtest.")
    configured_model_id: int = Field(description="Id of the candidate's configured model.")
    model_name: str = Field(description="Name of the candidate's configured model.")
    validation_value: float = Field(description="Comparison with the baseline over all split points.")
    n_draws_picked: int = Field(
        description="Number of scored draws in which this model was the best on the drawn split points."
    )


class SelectionBias(DBModel):
    """Estimated selection bias of the best model on a specification, from a bootstrap over its split points."""

    metric_id: str = Field(description="Id of the metric that was compared with the baseline.")
    baseline_model: str = Field(description="Name of the baseline model the values are compared with.")
    comparison_description: str = Field(description="One-line description of what the comparison values mean.")
    horizon_distances: list[int] = Field(description="Horizon distances whose forecasts were scored.")
    gap_splits: int = Field(
        description="A left-out split point is only scored when it is more than this many splits from every "
        "drawn one, so the two share no target period: the largest minus the smallest horizon distance scored."
    )
    split_periods: list[str] = Field(description="Split points used, in order: the periods each split predicted from.")
    candidates: list[SelectionBiasCandidate] = Field(description="Every candidate model, best first.")
    selected_backtest_id: int = Field(description="Backtest of the model picked on all split points.")
    validation_value: float = Field(
        description="The picked model's comparison with the baseline over all split points."
    )
    estimated_bias: float = Field(
        description="How much of the picked model's lead is expected to be luck: the mean, over the scored draws, "
        "of the picked model's value minus the draw's pick's value on the split points the draw left out. Zero "
        "when every draw picks the same model. Too low when models do well or badly for longer stretches than "
        "blockSize split points."
    )
    estimated_value: float = Field(description="Estimated comparison on new data: validationValue - estimatedBias.")
    block_size: int = Field(description="Number of consecutive split points drawn together.")
    n_draws: int = Field(description="Number of draws.")
    n_draws_scored: int = Field(
        description="Draws that left out a split point more than gapSplits from every drawn one. Only these are used."
    )


def _candidate_backtests(session: Session, specification_id: int) -> list[Backtest]:
    """The newest backtest of each model on the leaderboard: no baselines, no archived models."""
    backtests = session.exec(
        select(Backtest)
        .where(
            Backtest.specification_id == specification_id, is_not_baseline_backtest(), is_not_archived_model_backtest()
        )
        .order_by(col(Backtest.created).desc().nulls_last(), col(Backtest.id).desc())
    ).all()
    newest: dict[int, Backtest] = {}
    for backtest in backtests:
        newest.setdefault(backtest.model_db_id, backtest)
    return list(newest.values())


def _entry(backtest: Backtest, model: str, is_baseline: bool = False) -> BenchmarkEntry:
    return BenchmarkEntry(
        model=model,
        reference=backtest,
        load=lambda: Evaluation.from_backtest(backtest).to_cells(),
        is_baseline=is_baseline,
    )


def get_selection_bias(
    session: Session,
    specification_id: int,
    metric_id: str,
    baseline_name: str | None = None,
    horizon_distance: int | None = None,
) -> SelectionBias:
    """Estimate the selection bias of the best model on a specification from all its split points.

    Scores every horizon distance unless horizon_distance picks one.

    Raises:
        SpecificationNotFoundError: the specification does not exist.
        SelectionBiasError: unknown metric or baseline, metric without a mean aggregation or a comparison,
            the baseline has not run, fewer than two candidate models, or too few split points for the
            gap between drawn and left-out splits.
    """
    specification = session.get(BacktestSpecification, specification_id)
    if specification is None:
        raise SpecificationNotFoundError(f"Backtest specification {specification_id} not found")
    metric = selection_bias_metric(metric_id)
    comparison_op = metric.spec.comparison_op
    assert comparison_op is not None
    if baseline_name is None:
        baseline_name = SettingsManager(session).get().default_baseline_model
    baselines = {model.name: model for model in SessionWrapper(session=session).get_baseline_models()}
    if baseline_name not in baselines:
        raise SelectionBiasError(f"Unknown baseline model '{baseline_name}'. Available: {sorted(baselines)}")
    baseline_backtest = session.exec(
        select(Backtest)
        .join(SpecificationBaseline, col(SpecificationBaseline.backtest_id) == Backtest.id)
        .where(
            SpecificationBaseline.specification_id == specification_id,
            SpecificationBaseline.configured_model_id == baselines[baseline_name].id,
            SpecificationBaseline.status == SpecificationBaselineStatus.done,
        )
    ).first()
    if baseline_backtest is None:
        raise SelectionBiasError(f"The baseline '{baseline_name}' has not run on this specification yet")
    results = BenchmarkResults(
        specification.setup.params,
        [
            *(_entry(backtest, backtest.model_id) for backtest in _candidate_backtests(session, specification_id)),
            _entry(baseline_backtest, baseline_name, is_baseline=True),
        ],
    )

    entries, analysis = calculate_selection_bias(results, metric, baseline_name, horizon_distance)
    candidates: list[Backtest] = [entry.reference for entry in entries]
    estimate = analysis.estimate
    final = candidates[estimate.final_index]
    validation_value = float(estimate.final_values[estimate.final_index])
    ranked = sorted(
        zip(candidates, estimate.final_values, estimate.n_draws_picked, strict=True),
        key=lambda row: -np.nan_to_num(row[1], nan=-np.inf),
    )
    return SelectionBias(
        metric_id=metric_id,
        baseline_model=baseline_name,
        comparison_description=get_comparison_description(comparison_op),
        horizon_distances=analysis.horizon_distances,
        gap_splits=analysis.gap_splits,
        split_periods=analysis.split_periods,
        candidates=[
            SelectionBiasCandidate(
                backtest_id=backtest.id,
                configured_model_id=backtest.model_db_id,
                model_name=backtest.model_id,
                validation_value=float(value),
                n_draws_picked=int(n_picked),
            )
            for backtest, value, n_picked in ranked
        ],
        selected_backtest_id=final.id,
        validation_value=validation_value,
        estimated_bias=estimate.estimated_bias,
        estimated_value=validation_value - estimate.estimated_bias,
        block_size=estimate.block_size,
        n_draws=estimate.n_draws,
        n_draws_scored=estimate.n_draws_scored,
    )

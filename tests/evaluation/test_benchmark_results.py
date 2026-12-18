import numpy as np
import pytest

from chap_core.assessment.benchmark_results import BenchmarkResults
from chap_core.assessment.metrics.mae import MAEMetric
from chap_core.assessment.benchmark_metrics import BenchmarkMetrics
from chap_core.assessment.selection_bias import (
    SelectionBiasError,
    calculate_selection_bias,
    calculate_selection_bias_from_metrics,
)
from chap_core.time_period import TimePeriod


def _months(*months):
    return [TimePeriod.parse(m).id for m in months]


@pytest.fixture
def results(benchmark_evaluations):
    return BenchmarkResults.from_evaluations(benchmark_evaluations, baseline="baseline")


def test_candidates_leave_out_the_baseline(results):
    assert [entry.model for entry in results.candidates("baseline")] == ["good", "bad"]
    assert results.baseline("baseline").is_baseline


def test_a_missing_baseline_is_reported(results):
    with pytest.raises(ValueError, match="has not been evaluated"):
        results.baseline("other")


def test_split_periods_are_the_origins_of_the_forecasts(results):
    assert results.split_periods() == _months(*[f"2023-{m:02d}" for m in range(1, 13)])


def test_cut_holds_only_forecasts_of_periods_before_the_cutoff(results):
    cut = results.cut("2023-07")

    for entry in cut.entries:
        assert all(TimePeriod.parse(p) < TimePeriod.parse("2023-07") for p in entry.cells().keys.time_period)
    # The split from 2023-05 forecast 2023-06 and 2023-07; only its first period is known at the cutoff.
    assert cut.split_periods()[-1] == TimePeriod.parse("2023-05").id
    assert len(cut.baseline("baseline").cells()) == 9


def test_truth_holds_the_forecasts_made_from_the_cutoff_on(results):
    assert results.truth("2023-07", n_splits=3).split_periods() == _months("2023-06", "2023-07", "2023-08")


def test_truth_needs_enough_split_periods_after_the_cutoff(results):
    with pytest.raises(ValueError, match="follow"):
        results.truth("2023-11", n_splits=6)


def test_cut_needs_models_retrained_at_every_split(evaluation_trained_once):
    results = BenchmarkResults.from_evaluations({"once": evaluation_trained_once})

    with pytest.raises(ValueError, match="retrained at every split"):
        results.cut("2023-07")


def test_evaluations_must_share_their_backtest_parameters(benchmark_evaluations, evaluation_trained_once):
    with pytest.raises(ValueError, match="different backtest parameters"):
        BenchmarkResults.from_evaluations({**benchmark_evaluations, "once": evaluation_trained_once})


def test_selection_bias_of_results_and_of_a_cut(results):
    for analysed in (results, results.cut("2023-12")):
        candidates, analysis = calculate_selection_bias(analysed, MAEMetric(), "baseline", horizon_distance=1)

        assert [entry.model for entry in candidates] == ["good", "bad"]
        # "good" is the best at every split, so picking it is not luck.
        assert analysis.estimate.final_index == 0
        assert analysis.estimate.estimated_bias == 0


def test_selection_bias_needs_two_candidates(benchmark_evaluations):
    results = BenchmarkResults.from_evaluations(
        {name: benchmark_evaluations[name] for name in ("good", "baseline")}, baseline="baseline"
    )

    with pytest.raises(SelectionBiasError, match="at least 2"):
        calculate_selection_bias(results, MAEMetric(), "baseline")


@pytest.mark.parametrize(("cutoff", "horizon_distance"), [("2023-10", 1), ("2024-01", None)])
def test_selection_bias_from_the_cut_metric_is_that_of_the_cut_results(results, cutoff, horizon_distance):
    metrics = BenchmarkMetrics.from_results(results, MAEMetric())

    from_results = calculate_selection_bias(results.cut(cutoff), MAEMetric(), "baseline", horizon_distance)
    from_metrics = calculate_selection_bias_from_metrics(metrics.cut(cutoff), "baseline", horizon_distance)

    assert [e.model for e in from_metrics[0]] == [e.model for e in from_results[0]]
    assert from_metrics[1].split_periods == from_results[1].split_periods
    assert from_metrics[1].horizon_distances == from_results[1].horizon_distances
    np.testing.assert_allclose(from_metrics[1].estimate.final_values, from_results[1].estimate.final_values)
    assert from_metrics[1].estimate.estimated_bias == from_results[1].estimate.estimated_bias

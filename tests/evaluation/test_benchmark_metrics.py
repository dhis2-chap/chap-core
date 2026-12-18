import numpy as np
import pytest
import xarray as xr

from chap_core.assessment.benchmark_metrics import BenchmarkMetrics
from chap_core.assessment.benchmark_results import BenchmarkResults
from chap_core.assessment.metrics.mae import MAEMetric
from chap_core.assessment.metrics.org_unit_ranking import OrgUnitRankingMetric
from chap_core.time_period import TimePeriod


def _months(*months):
    return [TimePeriod.parse(m).id for m in months]


@pytest.fixture
def results(benchmark_evaluations):
    return BenchmarkResults.from_evaluations(benchmark_evaluations, baseline="baseline")


@pytest.fixture
def metrics(results):
    return BenchmarkMetrics.from_results(results, MAEMetric())


def test_the_array_holds_the_metric_of_every_cell(metrics):
    assert metrics.data.dims == ("entry", "location", "split_period", "horizon_distance")
    assert list(metrics.data.model.values) == ["good", "bad", "baseline"]
    assert metrics.data.sizes == {"entry": 3, "location": 1, "split_period": 12, "horizon_distance": 2}
    np.testing.assert_allclose(metrics.data.mean(["location", "split_period", "horizon_distance"]), [0.0, 3.0, 1.0])


def test_target_periods_follow_the_split_period_by_the_horizon(metrics):
    first_split = metrics.data.target_period.isel(split_period=0)
    assert list(first_split.values) == _months("2023-02", "2023-03")


def test_split_periods_match_those_of_the_results(results, metrics):
    assert metrics.split_periods() == results.split_periods()


def test_candidates_and_baseline_take_their_roles_from_the_results(metrics):
    assert list(metrics.candidates("baseline").data.model.values) == ["good", "bad"]
    assert [entry.model for entry in metrics.candidates("baseline").entries] == ["good", "bad"]
    baseline = metrics.baseline("baseline")
    assert "entry" not in baseline.dims
    np.testing.assert_allclose(baseline.values, 1.0)


def test_a_missing_baseline_is_reported(metrics):
    with pytest.raises(ValueError, match="has not been evaluated"):
        metrics.baseline("other")


@pytest.mark.parametrize("cutoff", ["2023-03", "2023-07", "2024-01"])
def test_cut_gives_the_metric_of_the_cut_results(results, metrics, cutoff):
    cut = metrics.cut(cutoff).data

    assert list(cut.horizon_distance.values) == [1, 2]
    xr.testing.assert_identical(
        cut.dropna("horizon_distance", how="all"),
        BenchmarkMetrics.from_results(results.cut(cutoff), MAEMetric()).data,
    )


def test_cut_masks_the_targets_not_known_at_the_cutoff(metrics):
    cut = metrics.cut("2023-07")

    assert cut.split_periods()[-1] == TimePeriod.parse("2023-05").id
    assert int(cut.baseline("baseline").notnull().sum()) == 9


def test_truth_gives_the_metric_of_the_truth_results(results, metrics):
    truth = metrics.truth("2023-07", n_splits=3)

    assert truth.split_periods() == _months("2023-06", "2023-07", "2023-08")
    xr.testing.assert_identical(
        truth.data, BenchmarkMetrics.from_results(results.truth("2023-07", 3), MAEMetric()).data
    )


def test_truth_needs_enough_split_periods_after_the_cutoff(metrics):
    with pytest.raises(ValueError, match="follow"):
        metrics.truth("2023-11", n_splits=6)


def test_cut_needs_models_retrained_at_every_split(evaluation_trained_once):
    metrics = BenchmarkMetrics.from_results(
        BenchmarkResults.from_evaluations({"once": evaluation_trained_once}), MAEMetric()
    )

    with pytest.raises(ValueError, match="retrained at every split"):
        metrics.cut("2023-07")


def test_a_metric_without_a_value_per_location_is_refused(results):
    with pytest.raises(ValueError, match="no value per location"):
        BenchmarkMetrics.from_results(results, OrgUnitRankingMetric())

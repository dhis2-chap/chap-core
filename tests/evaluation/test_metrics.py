import numpy as np

from chap_core.assessment.metrics import (
    RMSEMetric,
    MAEMetric,
    MAPEMetric,
    OrgUnitRankingMetric,
    CRPSMetric,
    CRPSLog1pMetric,
    CRPSNormMetric,
    RatioAboveTruthMetric,
    Coverage10_90Metric,
    Coverage25_75Metric,
    WinklerScore10_90Log1pMetric,
    WinklerScore10_90Metric,
    WinklerScore25_75Log1pMetric,
    WinklerScore25_75Metric,
    DataDimension,
    compute_all_aggregated_metrics,
    compute_all_detailed_metrics,
)
from chap_core.assessment.evaluation import Evaluation
from chap_core.assessment.flat_representations import FlatObserved
import pytest
import pandas as pd

from chap_core.assessment.metrics.crps import crps_matrix


# --- Parametrized tests for all metrics and all 3 methods ---

ALL_METRIC_FACTORIES = [
    RMSEMetric,
    MAEMetric,
    MAPEMetric,
    CRPSMetric,
    CRPSLog1pMetric,
    CRPSNormMetric,
    RatioAboveTruthMetric,
    Coverage10_90Metric,
    Coverage25_75Metric,
    WinklerScore10_90Metric,
    WinklerScore10_90Log1pMetric,
    WinklerScore25_75Metric,
    WinklerScore25_75Log1pMetric,
]


@pytest.mark.parametrize("metric_factory", ALL_METRIC_FACTORIES)
def test_get_global_metric_returns_single_row(metric_factory, flat_forecasts_multiple_samples, flat_observations):
    """Test that get_global_metric() returns a single-row DataFrame for all metrics."""
    metric = metric_factory()
    result = metric.get_global_metric(flat_observations, flat_forecasts_multiple_samples)

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 1
    assert "metric" in result.columns
    assert result.columns.tolist() == ["metric"]


@pytest.mark.parametrize("metric_factory", ALL_METRIC_FACTORIES)
def test_get_detailed_metric_returns_all_dimensions(metric_factory, flat_forecasts_multiple_samples, flat_observations):
    """Test that get_detailed_metric() returns DataFrame with all output dimensions."""
    metric = metric_factory()
    result = metric.get_detailed_metric(flat_observations, flat_forecasts_multiple_samples)

    assert isinstance(result, pd.DataFrame)
    assert "metric" in result.columns
    # Check that all output dimensions are present
    for dim in metric.spec.output_dimensions:
        assert dim.value in result.columns


@pytest.mark.parametrize("metric_factory", ALL_METRIC_FACTORIES)
def test_get_metric_with_location_dimension(metric_factory, flat_forecasts_multiple_samples, flat_observations):
    """Test that get_metric() with location dimension returns per-location results."""
    metric = metric_factory()
    result = metric.get_metric(flat_observations, flat_forecasts_multiple_samples, dimensions=(DataDimension.location,))

    assert isinstance(result, pd.DataFrame)
    assert "metric" in result.columns
    assert "location" in result.columns
    assert result.columns.tolist() == ["location", "metric"]
    # Should have one row per location
    assert len(result) == flat_observations["location"].nunique()


@pytest.mark.parametrize("metric_factory", ALL_METRIC_FACTORIES)
def test_get_metric_with_horizon_dimension(metric_factory, flat_forecasts_multiple_samples, flat_observations):
    """Test that get_metric() with horizon dimension returns per-horizon results."""
    metric = metric_factory()
    result = metric.get_metric(
        flat_observations, flat_forecasts_multiple_samples, dimensions=(DataDimension.horizon_distance,)
    )

    assert isinstance(result, pd.DataFrame)
    assert "metric" in result.columns
    assert "horizon_distance" in result.columns
    assert result.columns.tolist() == ["horizon_distance", "metric"]


@pytest.fixture
def test_flat_observed_with_nan():
    return FlatObserved(
        pd.DataFrame(
            {
                "location": ["loc1", "loc1", "loc2", "loc2"],
                "time_period": ["2023-W01", "2023-W02", "2023-W01", "2023-W02"],
                "disease_cases": [11.0, None, np.nan, 21.0],
            }
        )
    )


def test_rmse_per_location(flat_forecasts, flat_observations):
    """Test RMSEMetric with per-location dimension."""
    rmse = RMSEMetric()
    result = rmse.get_metric(flat_observations, flat_forecasts, dimensions=(DataDimension.location,))

    correct = pd.DataFrame({"location": ["loc1", "loc2"], "metric": [1.0, 2.0]})

    pd.testing.assert_frame_equal(
        result.sort_values("location").reset_index(drop=True), correct.sort_values("location").reset_index(drop=True)
    )


def test_rmse_detailed(flat_forecasts, flat_observations):
    """Test RMSEMetric at detailed level using get_detailed_metric()."""
    rmse = RMSEMetric()
    result = rmse.get_detailed_metric(flat_observations, flat_forecasts)

    correct = pd.DataFrame(
        {
            "location": ["loc1", "loc1", "loc2", "loc2"],
            "time_period": ["2023-W01", "2023-W02", "2023-W01", "2023-W02"],
            "horizon_distance": [1, 2, 1, 2],
            "metric": [1.0, 1.0, 2.0, 2.0],
        }
    )

    pd.testing.assert_frame_equal(
        result.sort_values(["location", "horizon_distance"]).reset_index(drop=True),
        correct.sort_values(["location", "horizon_distance"]).reset_index(drop=True),
    )


def test_rmse_aggregate(flat_forecasts, flat_observations):
    """Test RMSEMetric at global level computes a single value across all data."""
    rmse = RMSEMetric()
    result = rmse.get_global_metric(flat_observations, flat_forecasts)

    assert len(result) == 1
    assert "metric" in result.columns

    # Manually compute expected: errors are [1, 1, 2, 2], squared = [1, 1, 4, 4]
    # MSE = (1+1+4+4)/4 = 2.5, RMSE = sqrt(2.5) ~ 1.58
    expected_rmse = np.sqrt(2.5)
    np.testing.assert_almost_equal(result["metric"].iloc[0], expected_rmse, decimal=5)


def test_mae_aggregate(flat_forecasts, flat_observations):
    """Test MAEMetric at global level computes a single value across all data."""
    mae = MAEMetric()
    result = mae.get_global_metric(flat_observations, flat_forecasts)

    assert len(result) == 1
    assert "metric" in result.columns

    # Manually compute expected: errors are [1, 1, 2, 2]
    # MAE = (1+1+2+2)/4 = 1.5
    expected_mae = 1.5
    np.testing.assert_almost_equal(result["metric"].iloc[0], expected_mae, decimal=5)


def test_mape_aggregate(flat_forecasts, flat_observations):
    """Test MAPEMetric at global level computes a single value across all data."""
    mape = MAPEMetric()
    result = mape.get_global_metric(flat_observations, flat_forecasts)

    assert len(result) == 1
    assert "metric" in result.columns

    # Manually compute expected: errors are [1, 1, 2, 2]
    expected_mape = np.mean(
        [
            abs(11 - 10) / 11 * 100,
            abs(13 - 12) / 13 * 100,
            abs(19 - 21) / 19 * 100,
            abs(21 - 23) / 21 * 100,
        ]
    )
    np.testing.assert_almost_equal(result["metric"].iloc[0], expected_mape, decimal=5)


def test_compute_all_aggregated_metrics(backtest_weeks):
    """Test compute_all_aggregated_metrics returns expected metrics."""
    metrics = compute_all_aggregated_metrics(Evaluation.from_backtest(backtest_weeks))
    assert "crps" in metrics
    assert not {"sample_count", "example_metric"} & set(metrics)


def test_compute_all_detailed_metrics(backtest_weeks):
    """Test compute_all_detailed_metrics returns a long-format DataFrame."""
    evaluation = Evaluation.from_backtest(backtest_weeks)
    df = compute_all_detailed_metrics(evaluation)
    assert list(df.columns) == ["metric_id", "location", "time_period", "horizon_distance", "metric"]
    assert len(df) > 0
    assert "crps" in set(df["metric_id"])
    assert not {"sample_count", "example_metric"} & set(df["metric_id"])


def test_compute_all_detailed_metrics_skips_location_free_metrics(backtest_weeks):
    df = compute_all_detailed_metrics(Evaluation.from_backtest(backtest_weeks))
    assert "org_unit_ranking" not in set(df["metric_id"])


def test_compute_all_detailed_metrics_by_chosen_dimensions(backtest_weeks_with_population):
    dimensions = (DataDimension.time_period, DataDimension.horizon_distance)
    df = compute_all_detailed_metrics(Evaluation.from_backtest(backtest_weeks_with_population), dimensions)
    assert list(df.columns) == ["metric_id", "time_period", "horizon_distance", "metric"]
    assert {"org_unit_ranking", "crps"} <= set(df["metric_id"])
    assert not df.duplicated(["metric_id", "time_period", "horizon_distance"]).any()


def test_flat_observations_carry_population(backtest_weeks, backtest_weeks_with_population):
    assert "population" not in Evaluation.from_backtest(backtest_weeks).to_flat().observations.columns
    observations = Evaluation.from_backtest(backtest_weeks_with_population).to_flat().observations
    assert observations["population"].notna().all()


def test_org_unit_ranking_skipped_without_population(backtest_weeks):
    metrics = compute_all_aggregated_metrics(Evaluation.from_backtest(backtest_weeks))
    assert "org_unit_ranking" not in metrics


def test_org_unit_ranking_ranks_incidence_not_counts(
    flat_forecasts_multiple_samples, flat_observations_with_population
):
    result = OrgUnitRankingMetric().get_detailed_metric(
        flat_observations_with_population, flat_forecasts_multiple_samples
    )
    assert result.columns.tolist() == ["time_period", "horizon_distance", "metric"]
    by_period = dict(zip(result["time_period"], result["metric"], strict=True))
    assert by_period["2023-W01"] == pytest.approx(-1.0)
    assert by_period["2023-W02"] == pytest.approx(1.0)


def test_org_unit_ranking_global_is_mean_over_periods(
    flat_forecasts_multiple_samples, flat_observations_with_population
):
    result = OrgUnitRankingMetric().get_global_metric(
        flat_observations_with_population, flat_forecasts_multiple_samples
    )
    assert result["metric"].iloc[0] == pytest.approx(0.0)


def test_org_unit_ranking_per_horizon(flat_forecasts_multiple_samples, flat_observations_with_population):
    result = OrgUnitRankingMetric().get_metric(
        flat_observations_with_population,
        flat_forecasts_multiple_samples,
        dimensions=(DataDimension.horizon_distance,),
    )
    assert result.columns.tolist() == ["horizon_distance", "metric"]
    assert len(result) == 2


def test_org_unit_ranking_cannot_break_down_by_location(
    flat_forecasts_multiple_samples, flat_observations_with_population
):
    with pytest.raises(ValueError, match="location"):
        OrgUnitRankingMetric().get_metric(
            flat_observations_with_population,
            flat_forecasts_multiple_samples,
            dimensions=(DataDimension.location,),
        )


def test_org_unit_ranking_needs_population_for_two_org_units(flat_observations, flat_observations_with_population):
    single = flat_observations_with_population[flat_observations_with_population["location"] == "loc1"]
    assert OrgUnitRankingMetric().is_applicable(flat_observations_with_population)
    assert not OrgUnitRankingMetric().is_applicable(single)
    assert not OrgUnitRankingMetric().is_applicable(flat_observations)


def test_rmse_uses_median_of_samples(flat_forecasts_multiple_samples, flat_observations):
    """Test that RMSEMetric computes errors from median of samples, not per-sample."""
    rmse = RMSEMetric()
    result = rmse.get_metric(flat_observations, flat_forecasts_multiple_samples, dimensions=(DataDimension.location,))

    # Median forecasts: loc1=[10, 12], loc2=[21, 23]
    # Observations: loc1=[11, 13], loc2=[19, 21]
    # Errors: loc1=[1, 1], loc2=[2, 2]
    # Squared errors: loc1=[1, 1], loc2=[4, 4]
    # MSE per location: loc1=1, loc2=4
    # RMSE per location: loc1=1.0, loc2=2.0
    correct = pd.DataFrame({"location": ["loc1", "loc2"], "metric": [1.0, 2.0]})

    pd.testing.assert_frame_equal(
        result.sort_values("location").reset_index(drop=True), correct.sort_values("location").reset_index(drop=True)
    )


def test_rmse_aggregate_uses_median_of_samples(flat_forecasts_multiple_samples, flat_observations):
    """Test that RMSEMetric at global level computes errors from median of samples."""
    rmse = RMSEMetric()
    result = rmse.get_global_metric(flat_observations, flat_forecasts_multiple_samples)

    # Median forecasts: [10, 12, 21, 23]
    # Observations: [11, 13, 19, 21]
    # Errors: [1, 1, 2, 2]
    # Squared errors: [1, 1, 4, 4]
    # MSE = (1+1+4+4)/4 = 2.5
    # RMSE = sqrt(2.5)
    expected_rmse = np.sqrt(2.5)
    np.testing.assert_almost_equal(result["metric"].iloc[0], expected_rmse, decimal=5)


def test_detailed_rmse_uses_median_of_samples(flat_forecasts_multiple_samples, flat_observations):
    """Test that RMSEMetric at detailed level computes errors from median of samples."""
    rmse = RMSEMetric()
    result = rmse.get_detailed_metric(flat_observations, flat_forecasts_multiple_samples)

    # Median forecasts per loc/time/horizon: [10, 12, 21, 23]
    # Observations: [11, 13, 19, 21]
    # Errors: [1, 1, 2, 2]
    # RMSE (absolute error for single point): [1, 1, 2, 2]
    correct = pd.DataFrame(
        {
            "location": ["loc1", "loc1", "loc2", "loc2"],
            "time_period": ["2023-W01", "2023-W02", "2023-W01", "2023-W02"],
            "horizon_distance": [1, 2, 1, 2],
            "metric": [1.0, 1.0, 2.0, 2.0],
        }
    )

    pd.testing.assert_frame_equal(
        result.sort_values(["location", "horizon_distance"]).reset_index(drop=True),
        correct.sort_values(["location", "horizon_distance"]).reset_index(drop=True),
    )


def test_mae_uses_median_of_samples(flat_forecasts_multiple_samples, flat_observations):
    """Test that MAEMetric computes errors from median of samples."""
    mae = MAEMetric()
    result = mae.get_detailed_metric(flat_observations, flat_forecasts_multiple_samples)

    # Median forecasts: loc1=[10, 12] (horizons 1, 2), loc2=[21, 23] (horizons 1, 2)
    # Observations: loc1=[11, 13], loc2=[19, 21]
    # Absolute errors: loc1=[1, 1], loc2=[2, 2]
    correct = pd.DataFrame(
        {
            "location": ["loc1", "loc1", "loc2", "loc2"],
            "time_period": ["2023-W01", "2023-W02", "2023-W01", "2023-W02"],
            "horizon_distance": [1, 2, 1, 2],
            "metric": [1.0, 1.0, 2.0, 2.0],
        }
    )

    pd.testing.assert_frame_equal(
        result.sort_values(["location", "horizon_distance"]).reset_index(drop=True),
        correct.sort_values(["location", "horizon_distance"]).reset_index(drop=True),
    )


def test_mae_aggregate_uses_median_of_samples(flat_forecasts_multiple_samples, flat_observations):
    """Test that MAEMetric at global level computes errors from median of samples."""
    mae = MAEMetric()
    result = mae.get_global_metric(flat_observations, flat_forecasts_multiple_samples)

    # Median forecasts: [10, 12, 21, 23]
    # Observations: [11, 13, 19, 21]
    # Absolute errors: [1, 1, 2, 2]
    # MAE = (1+1+2+2)/4 = 1.5
    expected_mae = 1.5
    np.testing.assert_almost_equal(result["metric"].iloc[0], expected_mae, decimal=5)


def test_mape_uses_median_of_samples(flat_forecasts_multiple_samples, flat_observations):
    """Test that MAPEMetric computes errors from median of samples."""
    mape = MAPEMetric()
    result = mape.get_detailed_metric(flat_observations, flat_forecasts_multiple_samples)

    # Median forecasts: loc1=[10, 12] (horizons 1, 2), loc2=[21, 23] (horizons 1, 2)
    # Observations: loc1=[11, 13], loc2=[19, 21]
    # Absolute Percentage Errors: loc1=[1, 1], loc2=[2, 2]
    correct = pd.DataFrame(
        {
            "location": ["loc1", "loc1", "loc2", "loc2"],
            "time_period": ["2023-W01", "2023-W02", "2023-W01", "2023-W02"],
            "horizon_distance": [1, 2, 1, 2],
            "metric": [
                abs(11 - 10) / 11 * 100,
                abs(13 - 12) / 13 * 100,
                abs(19 - 21) / 19 * 100,
                abs(21 - 23) / 21 * 100,
            ],
        }
    )

    pd.testing.assert_frame_equal(
        result.sort_values(["location", "horizon_distance"]).reset_index(drop=True),
        correct.sort_values(["location", "horizon_distance"]).reset_index(drop=True),
    )


def test_mape_aggregate_uses_median_of_samples(flat_forecasts_multiple_samples, flat_observations):
    """Test that MAPEMetric at global level computes errors from median of samples."""
    mape = MAPEMetric()
    result = mape.get_global_metric(flat_observations, flat_forecasts_multiple_samples)

    # Median forecasts: [10, 12, 21, 23]
    # Observations: [11, 13, 19, 21]
    # Absolute errors: [1, 1, 2, 2]
    expected_mape = np.mean(
        [
            abs(11 - 10) / 11 * 100,
            abs(13 - 12) / 13 * 100,
            abs(19 - 21) / 19 * 100,
            abs(21 - 23) / 21 * 100,
        ]
    )
    np.testing.assert_almost_equal(result["metric"].iloc[0], expected_mape, decimal=5)


def test_mape_zero_observed_is_nan_and_excluded_from_global(flat_forecasts, flat_observations):
    """MAPE returns NaN for zero observations and excludes them from global mean."""
    mape = MAPEMetric()

    observations_with_zero = flat_observations.copy()
    observations_with_zero.loc[
        (observations_with_zero["location"] == "loc1") & (observations_with_zero["time_period"] == "2023-W01"),
        "disease_cases",
    ] = 0.0

    detailed = mape.get_detailed_metric(observations_with_zero, flat_forecasts)
    zero_case = detailed.loc[
        (detailed["location"] == "loc1")
        & (detailed["time_period"] == "2023-W01")
        & (detailed["horizon_distance"] == 1),
        "metric",
    ].iloc[0]
    assert np.isnan(zero_case)

    global_result = mape.get_global_metric(observations_with_zero, flat_forecasts)
    expected_global = np.mean(
        [
            abs(13 - 12) / 13 * 100,
            abs(19 - 21) / 19 * 100,
            abs(21 - 23) / 21 * 100,
        ]
    )
    np.testing.assert_almost_equal(global_result["metric"].iloc[0], expected_global, decimal=5)


def test_winkler_score_observation_inside_interval():
    """Test Winkler score when observation is inside the prediction interval."""
    samples = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0])
    observed = 50.0

    metric = WinklerScore25_75Metric()
    score = metric.compute_sample_metric(samples, observed)

    # 25th percentile = 25, 75th percentile = 75, interval width = 50
    # observation inside interval -> score = width = 50
    assert score == 50.0


def test_winkler_score_observation_below_interval():
    """Test Winkler score when observation falls below the prediction interval."""
    samples = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0])
    observed = 10.0

    metric = WinklerScore25_75Metric()
    score = metric.compute_sample_metric(samples, observed)

    # 25th percentile = 25, 75th percentile = 75, alpha = 0.5
    # score = 50 + (2/0.5) * (25 - 10) = 50 + 4 * 15 = 110
    assert score == 110.0


def test_winkler_score_observation_above_interval():
    """Test Winkler score when observation falls above the prediction interval."""
    samples = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0])
    observed = 90.0

    metric = WinklerScore25_75Metric()
    score = metric.compute_sample_metric(samples, observed)

    # 25th percentile = 25, 75th percentile = 75, alpha = 0.5
    # score = 50 + (2/0.5) * (90 - 75) = 50 + 4 * 15 = 110
    assert score == 110.0


def test_crps_closed_form_two_point_sample():
    """CRPS of a two-point sample has a simple closed form: |a-y|/2 + |b-y|/2 - (b-a)/4."""
    samples = np.array([0.0, 10.0])
    observed = 5.0

    score = CRPSMetric().compute_sample_metric(samples, observed)

    # term1 = (|0-5| + |10-5|) / 2 = 5, term2 = (10 - 0) / 4 = 2.5
    assert score == pytest.approx(2.5)


def test_crps_zero_when_samples_equal_observation():
    """CRPS is zero for a deterministic forecast that equals the observation."""
    samples = np.array([3.0, 3.0, 3.0, 3.0])
    observed = 3.0

    assert CRPSMetric().compute_sample_metric(samples, observed) == pytest.approx(0.0)


def _reference_crps_pairwise(samples: np.ndarray, observed: float) -> float:
    """Verbatim previous O(n^2) implementation, kept as an independent oracle.

    The order-statistic implementation must match this for every input.
    """
    term1 = np.mean(np.abs(samples - observed))
    term2 = 0.5 * np.mean(np.abs(samples[:, None] - samples[None, :]))
    return float(term1 - term2)


def _crps_oracle_cases() -> list[tuple[np.ndarray, float]]:
    """Edge cases plus random draws covering varied sizes, ties and observation positions."""
    cases: list[tuple[np.ndarray, float]] = [
        (np.array([5.0]), 5.0),  # single sample, observation on it
        (np.array([5.0]), 12.0),  # single sample, observation off it
        (np.array([3.0, 3.0, 3.0]), 3.0),  # all tied, on observation
        (np.array([2.0, 2.0, 8.0, 8.0]), 5.0),  # repeated values (ties)
        (np.array([1.0, 2.0, 3.0, 4.0]), -10.0),  # observation far below range
        (np.array([1.0, 2.0, 3.0, 4.0]), 100.0),  # observation far above range
        (np.array([-4.0, -1.0, 0.0, 7.0]), 0.0),  # negative samples
    ]
    rng = np.random.default_rng(0)
    for size in (2, 3, 17, 256, 999):
        samples = rng.normal(50.0, 20.0, size=size)
        cases.append((samples, float(rng.normal(50.0, 20.0))))
    return cases


@pytest.mark.parametrize("samples,observed", _crps_oracle_cases())
def test_crps_matches_pairwise_definition(samples, observed):
    """Order-statistic CRPS must equal the E[|X-y|] - 0.5*E[|X-X'|] pairwise definition."""
    score = CRPSMetric().compute_sample_metric(samples, observed)

    assert score == pytest.approx(_reference_crps_pairwise(samples, observed))


@pytest.mark.parametrize("metric_cls", [CRPSLog1pMetric, WinklerScore10_90Log1pMetric, WinklerScore25_75Log1pMetric])
def test_log1p_metrics_count_negative_samples_as_zero(metric_cls, caplog):
    """A sample at -1 or below has no log1p, so negative samples are scored as 0, with a warning, instead of giving NaN."""
    samples = np.array([[-3.0, -1.0, -0.5, 2.0, 5.0], [1.0, 2.0, 3.0, 4.0, 5.0]])
    observed = np.array([2.0, 3.0])
    metric = metric_cls()

    scores = metric.compute_cell_metrics(samples, observed)

    np.testing.assert_allclose(scores, metric.compute_cell_metrics(np.clip(samples, 0.0, None), observed))
    assert metric.compute_sample_metric(samples[0], 2.0) == pytest.approx(scores[0])
    assert "3/10 forecast samples were negative" in caplog.text


@pytest.mark.parametrize("samples,observed", _crps_oracle_cases())
def test_crps_log1p_matches_pairwise_definition_on_log_inputs(samples, observed):
    """CRPS (log1p) must equal the pairwise definition applied to log1p-transformed inputs."""
    # log1p requires inputs > -1; shift the negative-sample case into a valid range.
    samples = np.clip(samples, 0.0, None)
    observed = max(observed, 0.0)

    score = CRPSLog1pMetric().compute_sample_metric(samples, observed)
    expected = _reference_crps_pairwise(np.log1p(samples), float(np.log1p(observed)))

    assert score == pytest.approx(expected)


def test_crps_matrix_matches_rowwise_metric(crps_example_data):
    """The batch helper must agree with the per-row CRPS the metric reports."""
    observations, forecasts = crps_example_data
    metric = CRPSMetric()
    expected = np.mean([metric.compute_sample_metric(forecasts[i], observations[i]) for i in range(len(observations))])
    np.testing.assert_allclose(crps_matrix(observations, forecasts), expected)


def test_crps_matrix_matches_pairwise_definition(crps_example_data):
    """And with the pairwise definition the rest of this module locks in."""
    observations, forecasts = crps_example_data
    expected = np.mean([_reference_crps_pairwise(forecasts[i], observations[i]) for i in range(len(observations))])
    np.testing.assert_allclose(crps_matrix(observations, forecasts), expected)


def test_crps_matrix_rejects_shape_mismatch(crps_example_data):
    observations, forecasts = crps_example_data
    with pytest.raises(ValueError, match="does not match forecast rows"):
        crps_matrix(observations[:-1], forecasts)
    with pytest.raises(ValueError, match="must be 2D"):
        crps_matrix(observations, forecasts[0])


ROW_METRIC_FACTORIES = [
    CRPSMetric,
    CRPSLog1pMetric,
    RatioAboveTruthMetric,
    Coverage10_90Metric,
    Coverage25_75Metric,
    WinklerScore10_90Metric,
    WinklerScore10_90Log1pMetric,
    WinklerScore25_75Metric,
    WinklerScore25_75Log1pMetric,
]


@pytest.mark.parametrize("metric_factory", ROW_METRIC_FACTORIES)
def test_compute_sample_metric_rows_matches_compute_sample_metric(metric_factory):
    rng = np.random.default_rng(0)
    samples = rng.poisson(20, size=(50, 100)).astype(float)
    observed = rng.poisson(20, size=50).astype(float)
    observed[0] = np.nan
    metric = metric_factory()
    expected = [metric.compute_sample_metric(row, obs) for row, obs in zip(samples, observed)]
    np.testing.assert_allclose(metric.compute_sample_metric_rows(samples, observed), expected, rtol=1e-12)


@pytest.mark.parametrize("metric_factory", ROW_METRIC_FACTORIES)
def test_compute_detailed_gives_the_metric_of_each_group(
    metric_factory, flat_forecasts_multiple_samples, flat_observations
):
    metric = metric_factory()
    detailed = metric.compute_detailed(flat_observations, flat_forecasts_multiple_samples)
    merged = flat_forecasts_multiple_samples.merge(flat_observations, on=["location", "time_period"])
    for row in detailed.itertuples():
        group = merged[(merged.location == row.location) & (merged.time_period == row.time_period)]
        assert row.metric == pytest.approx(
            metric.compute_sample_metric(group.forecast.to_numpy(), group.disease_cases.iloc[0])
        )
    assert len(detailed) == len(merged.groupby(["location", "time_period", "horizon_distance"]))


@pytest.mark.parametrize("metric_factory", ROW_METRIC_FACTORIES)
def test_compute_detailed_is_empty_when_no_forecast_is_observed(metric_factory, flat_forecasts_multiple_samples):
    observations = pd.DataFrame({"location": ["loc1"], "time_period": ["2022-W01"], "disease_cases": [1.0]})

    detailed = metric_factory().compute_detailed(observations, flat_forecasts_multiple_samples)

    assert detailed.empty
    assert list(detailed.columns) == ["location", "time_period", "horizon_distance", "metric"]


@pytest.mark.parametrize("metric_factory", ROW_METRIC_FACTORIES)
def test_compute_detailed_leaves_out_forecasts_with_a_missing_key(
    metric_factory, flat_forecasts_multiple_samples, flat_observations
):
    with_missing = pd.concat(
        [flat_forecasts_multiple_samples, flat_forecasts_multiple_samples.head(3).assign(horizon_distance=np.nan)]
    )
    metric = metric_factory()

    detailed = metric.compute_detailed(flat_observations, with_missing)

    expected = metric.compute_detailed(flat_observations, flat_forecasts_multiple_samples)
    pd.testing.assert_frame_equal(detailed, expected, check_dtype=False)

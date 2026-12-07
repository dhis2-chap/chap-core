"""
Base classes for all metrics.
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import pandas as pd
import pandera.pandas as pa

from chap_core.assessment.flat_representations import (
    DIM_REGISTRY,
    DataDimension,
    FlatForecasts,
    FlatObserved,
)
from chap_core.assessment.forecast_cells import ForecastCells
from chap_core.i18n import gettext

logger = logging.getLogger(__name__)


def log1p_samples(samples: np.ndarray) -> np.ndarray:
    """log1p of forecast samples, with negative samples counted as 0 and a warning logged.

    Cases cannot be negative, and log1p is undefined at -1 and below. Without the cap a
    forecast with such a sample would get a NaN score and silently drop out of the mean.
    NaN samples are not handled here: they still give a NaN score.
    """
    n_negative = int(np.count_nonzero(samples < 0))
    if n_negative:
        logger.warning(
            "%d/%d forecast samples were negative; counting them as 0 before log1p", n_negative, np.size(samples)
        )
    return np.asarray(np.log1p(np.maximum(samples, 0.0)))


class AggregationOp(StrEnum):
    """
    Enum for aggregation operations.
    """

    MEAN = "mean"
    SUM = "sum"
    ROOT_MEAN_SQUARE = "root_mean_square"


# Default output dimensions for detailed metrics
DEFAULT_OUTPUT_DIMENSIONS: tuple[DataDimension, ...] = (
    DataDimension.location,
    DataDimension.time_period,
    DataDimension.horizon_distance,
)


class OptimizationDirection(StrEnum):
    MINIMIZE = "minimize"
    MAXIMIZE = "maximize"


class TargetBehavior(StrEnum):
    """How a score should be judged against the target."""

    # Deviating from the target in either direction is worse.
    CLOSEST = "closest"
    # Scores below the target are worse, scores above it are no worse than the target.
    AT_LEAST = "at_least"


@dataclass(frozen=True)
class MetricSpec:
    """
    Specification for a metric.
    """

    metric_id: str
    metric_name: str
    output_dimensions: tuple[DataDimension, ...] = DEFAULT_OUTPUT_DIMENSIONS
    aggregation_op: AggregationOp = AggregationOp.MEAN
    description: str = "No description provided"
    # Which way is better when reading a score. None means neither direction is better.
    optimization_direction: OptimizationDirection | None = None
    # Whether the metric is a proper scoring rule (a consistent scoring function for
    # point metrics), so that only honest forecasts optimize it. HPO objectives must be
    # proper; other metrics keep a direction for presentation only.
    proper_scoring_rule: bool = False
    # Display suffix for the raw score; None when no fixed unit applies.
    unit: str | None = None
    # Ideal value in raw score units for metrics where neither direction is better.
    target: float | None = None
    # How to judge a score against the target. Only meaningful when target is set.
    target_behavior: TargetBehavior = TargetBehavior.CLOSEST
    # Name of the comparison operator (see comparison.py) used to compare a score with a
    # reference model's score. None means the metric has no comparison.
    comparison_op: str | None = None


class Metric(ABC):
    """
    Base class for metrics that support multiple aggregation levels.

    Subclasses implement compute_detailed() which computes the metric at the
    finest resolution. Aggregation to other levels is handled automatically.
    """

    spec: MetricSpec

    def __init__(self, historical_observations: pd.DataFrame | None = None):
        self.historical_observations = historical_observations

    def get_global_metric(
        self,
        observations: pa.typing.DataFrame[FlatObserved],
        forecasts: pa.typing.DataFrame[FlatForecasts],
    ) -> pd.DataFrame:
        """
        Compute the metric as a single aggregated scalar value.

        Args:
            observations: Flat observations DataFrame
            forecasts: Flat forecasts DataFrame

        Returns:
            DataFrame with a single metric value
        """
        return self.get_metric(observations, forecasts, dimensions=())

    def get_detailed_metric(
        self,
        observations: pa.typing.DataFrame[FlatObserved],
        forecasts: pa.typing.DataFrame[FlatForecasts],
    ) -> pd.DataFrame:
        """
        Compute the metric at the finest resolution (from spec.output_dimensions).

        Args:
            observations: Flat observations DataFrame
            forecasts: Flat forecasts DataFrame

        Returns:
            DataFrame with metric values at the finest resolution
        """
        return self.get_metric(observations, forecasts, dimensions=self.spec.output_dimensions)

    def get_metric(
        self,
        observations: pa.typing.DataFrame[FlatObserved],
        forecasts: pa.typing.DataFrame[FlatForecasts],
        dimensions: tuple[DataDimension, ...] = (),
    ) -> pd.DataFrame:
        """
        Compute the metric, keeping the specified dimensions.

        Args:
            observations: Flat observations DataFrame
            forecasts: Flat forecasts DataFrame
            dimensions: Which dimensions to keep in the output. Empty tuple means
                       aggregate to a single scalar value.

        Returns:
            DataFrame with metric values at the specified level
        """
        return self.get_metric_from_cells(ForecastCells.from_flat(observations, forecasts), dimensions)

    def get_metric_from_cells(self, cells: ForecastCells, dimensions: tuple[DataDimension, ...] = ()) -> pd.DataFrame:
        """
        Compute the metric from forecast cells, keeping the specified dimensions.

        This is what ``get_metric`` does after turning the flat tables into cells, so
        callers that hold an evaluation can use ``Evaluation.to_cells()`` instead.

        Args:
            cells: The forecast cells with their samples and observations
            dimensions: Which dimensions to keep in the output. Empty tuple means
                       aggregate to a single scalar value.

        Returns:
            DataFrame with metric values at the specified level
        """
        detailed = self.compute_detailed_from_cells(cells)
        result = self._aggregate_to_dimensions(detailed, dimensions)
        return self._validate_output(result, dimensions)

    def get_global_metric_from_cells(self, cells: ForecastCells) -> pd.DataFrame:
        """The metric of forecast cells as a single aggregated value."""
        return self.get_metric_from_cells(cells, dimensions=())

    def get_detailed_metric_from_cells(self, cells: ForecastCells) -> pd.DataFrame:
        """The metric of forecast cells at the finest resolution (from spec.output_dimensions)."""
        return self.get_metric_from_cells(cells, dimensions=self.spec.output_dimensions)

    def compute_detailed(self, observations: pd.DataFrame, forecasts: pd.DataFrame) -> pd.DataFrame:
        """
        Compute the metric at the finest resolution (per location/time_period/horizon_distance).

        Args:
            observations: DataFrame with columns [location, time_period, disease_cases]
            forecasts: DataFrame with columns [location, time_period, horizon_distance, sample, forecast]

        Returns:
            DataFrame with columns [location, time_period, horizon_distance, metric]
        """
        return self.compute_detailed_from_cells(ForecastCells.from_flat(observations, forecasts))

    def compute_detailed_from_cells(self, cells: ForecastCells) -> pd.DataFrame:
        """The metric of each observed cell, as [location, time_period, horizon_distance, metric]."""
        scored = cells.observed_only()
        result = scored.keys.copy()
        result["metric"] = self.compute_cell_metrics(scored.samples, scored.observed) if len(scored) else np.empty(0)
        return result

    @abstractmethod
    def compute_cell_metrics(self, samples: np.ndarray, observed: np.ndarray) -> np.ndarray:
        """
        The metric of each forecast cell.

        Args:
            samples: The samples of each scored cell, shape (cells, samples)
            observed: The observed value of each scored cell, never NaN

        Returns:
            One metric value per cell
        """
        raise NotImplementedError

    def _aggregate_to_dimensions(self, detailed: pd.DataFrame, dimensions: tuple[DataDimension, ...]) -> pd.DataFrame:
        """Aggregate detailed results to keep only the specified dimensions."""
        # Check if dimensions match the detailed output (no aggregation needed)
        if dimensions == self.spec.output_dimensions:
            return detailed

        unsupported = [d.value for d in dimensions if d not in self.spec.output_dimensions]
        if unsupported:
            raise ValueError(f"{self.__class__.__name__} cannot be broken down by {unsupported}")

        group_cols = [d.value for d in dimensions]

        if not group_cols:
            # Full aggregate - no grouping
            return self._apply_aggregation(detailed["metric"])

        # Group by specified dimensions
        grouped = detailed.groupby(group_cols, as_index=False)["metric"]
        return self._apply_grouped_aggregation(grouped, group_cols)

    def _apply_aggregation(self, series: pd.Series) -> pd.DataFrame:
        """Apply aggregation operation to a series, returning a single-row DataFrame."""
        op = self.spec.aggregation_op
        if op == AggregationOp.MEAN:
            value = series.mean()
        elif op == AggregationOp.SUM:
            value = series.sum()
        elif op == AggregationOp.ROOT_MEAN_SQUARE:
            value = np.sqrt((series**2).mean())
        else:
            raise ValueError(f"Unknown aggregation operation: {op}")
        return pd.DataFrame({"metric": [value]})

    def _apply_grouped_aggregation(self, grouped, group_cols: list[str]) -> pd.DataFrame:
        """Apply aggregation operation to grouped data."""
        op = self.spec.aggregation_op
        if op == AggregationOp.MEAN:
            return pd.DataFrame(grouped.mean())
        elif op == AggregationOp.SUM:
            return pd.DataFrame(grouped.sum())
        elif op == AggregationOp.ROOT_MEAN_SQUARE:
            # For grouped RMS, we need to compute sqrt(mean(x^2)) per group
            # Use agg with a custom function to avoid column renaming issues
            result = grouped.agg(lambda x: np.sqrt((x**2).mean()))
            return pd.DataFrame(result)
        else:
            raise ValueError(f"Unknown aggregation operation: {op}")

    def _validate_output(self, result: pd.DataFrame, output_dimensions: tuple[DataDimension, ...]) -> pd.DataFrame:
        """Validate and coerce output DataFrame."""
        expected = [*(d.value for d in output_dimensions), "metric"]
        missing = [c for c in expected if c not in result.columns]
        extra = [c for c in result.columns if c not in expected]
        if missing or extra:
            raise ValueError(
                f"{self.__class__.__name__} produced wrong columns.\n"
                f"Expected: {expected}\nMissing: {missing}\nExtra: {extra}"
            )
        return self._make_schema(output_dimensions).validate(result, lazy=False)

    def _make_schema(self, output_dimensions: tuple[DataDimension, ...]) -> pa.DataFrameSchema:
        """Create a pandera schema for validation."""
        cols: dict[str, pa.Column] = {}
        for d in output_dimensions:
            dtype, chk = DIM_REGISTRY[d]
            cols[d.value] = pa.Column(dtype, chk) if chk else pa.Column(dtype)
        cols["metric"] = pa.Column(float, nullable=True)
        return pa.DataFrameSchema(cols, strict=True, coerce=True)

    def compare(self, score: float, reference_score: float) -> float | None:
        """Compare a score with a reference model's score, positive meaning better than the reference.

        Returns None when the metric has no comparison. Subclasses may override this
        when none of the registered comparison operators fits.
        """
        if self.spec.comparison_op is None:
            return None
        from chap_core.assessment.metrics.comparison import get_comparison_op

        return get_comparison_op(self.spec.comparison_op)(score, reference_score, self.spec)

    def get_comparison(
        self,
        observations: pa.typing.DataFrame[FlatObserved],
        forecasts: pa.typing.DataFrame[FlatForecasts],
        reference_forecasts: pa.typing.DataFrame[FlatForecasts],
        dimensions: tuple[DataDimension, ...] = (),
    ) -> pd.DataFrame:
        """Compare the model with a reference model at the requested level.

        Both are scored only on the forecast cells they have in common, then each
        is aggregated with the metric's own aggregation before comparing.

        Returns:
            DataFrame with the dimension columns plus ``metric``, ``reference_metric``
            and ``comparison`` (NaN when the metric has no comparison).
        """
        keys = ["location", "time_period", "horizon_distance"]
        shared = forecasts[keys].drop_duplicates().merge(reference_forecasts[keys].drop_duplicates(), on=keys)
        model = self.get_metric(observations, forecasts.merge(shared, on=keys), dimensions)
        reference = self.get_metric(observations, reference_forecasts.merge(shared, on=keys), dimensions)
        reference = reference.rename(columns={"metric": "reference_metric"})

        group_cols = [d.value for d in dimensions]
        if group_cols:
            result = model.merge(reference, on=group_cols, how="inner")
        else:
            result = pd.concat([model, reference], axis=1)
        comparisons = [self.compare(m, r) for m, r in zip(result["metric"], result["reference_metric"], strict=True)]
        result["comparison"] = [np.nan if c is None else c for c in comparisons]
        return result

    def is_applicable(self, observations: pa.typing.DataFrame[FlatObserved]) -> bool:
        """Check whether this metric can be computed for the given data.

        Subclasses may override to indicate they require specific data
        (e.g. historical observations or a particular time period format).
        Callers should skip metrics that return False.
        """
        return True

    def get_name(self) -> str:
        """Return the display name of the metric."""
        return self.spec.metric_name

    def get_id(self) -> str:
        """Return the metric ID."""
        return self.spec.metric_id

    def get_description(self) -> str:
        """Return the metric description."""
        return gettext(self.spec.description)


class DeterministicMetric(Metric):
    """
    Base class for deterministic metrics that operate on the median of samples.

    Subclasses implement compute_point_metric() which receives a forecast value
    and observed value and returns the metric value.
    """

    def compute_cell_metrics(self, samples: np.ndarray, observed: np.ndarray) -> np.ndarray:
        """The point metric of each cell's median forecast."""
        return self.compute_point_metric_rows(np.median(samples, axis=1), observed)

    def compute_point_metric_rows(self, forecast: np.ndarray, observed: np.ndarray) -> np.ndarray:
        """The point metric of each forecast against its observation.

        Override with a vectorised version; the default calls ``compute_point_metric`` once per row.
        """
        return np.array(
            [self.compute_point_metric(f, o) for f, o in zip(forecast.tolist(), observed.tolist(), strict=True)],
            dtype=float,
        )

    @abstractmethod
    def compute_point_metric(self, forecast: float, observed: float) -> float:
        """
        Compute the metric for a single forecast/observation pair.

        Args:
            forecast: The median forecast value
            observed: The observed value

        Returns:
            The metric value
        """
        raise NotImplementedError


class ProbabilisticMetric(Metric):
    """
    Base class for probabilistic metrics that need all samples.

    Subclasses implement compute_sample_metric() which receives all sample
    values and the observed value and returns the metric value.
    """

    def compute_cell_metrics(self, samples: np.ndarray, observed: np.ndarray) -> np.ndarray:
        """The sample metric of each cell."""
        return self.compute_sample_metric_rows(samples, observed)

    def compute_sample_metric_rows(self, samples: np.ndarray, observed: np.ndarray) -> np.ndarray:
        """The metric of each row of ``samples`` (rows x samples) against ``observed`` (one value per row).

        Override with a vectorised version; the default calls ``compute_sample_metric`` once per row.
        """
        return np.array([self.compute_sample_metric(row, obs) for row, obs in zip(samples, observed, strict=True)])

    @abstractmethod
    def compute_sample_metric(self, samples: np.ndarray, observed: float) -> float:
        """
        Compute the metric from all samples and the observation.

        Args:
            samples: Array of all forecast sample values
            observed: The observed value

        Returns:
            The metric value
        """
        raise NotImplementedError

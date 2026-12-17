"""Model evaluation through backtesting.

Provides functions for training a model and evaluating its predictions against
held-out test data using expanding window cross-validation. The main entry
points are ``backtest`` (yields per-split prediction results) and
``evaluate_model`` (runs a full evaluation with GluonTS metrics).
"""

import logging
from collections import defaultdict
from collections.abc import Iterable, Iterator
from typing import Protocol, TypeVar

import numpy as np
import pandas as pd
from gluonts.evaluation import Evaluator
from gluonts.model import Forecast, SampleForecast
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from chap_core import get_temp_dir
from chap_core.assessment.dataset_splitting import (
    train_test_generator,
)
from chap_core.assessment.weather_providers import DEFAULT_WEATHER_PROVIDER_ID
from chap_core.data.gluonts_adaptor.dataset import ForecastAdaptor
from chap_core.datatypes import Samples, SamplesWithTruth, TimeSeriesData
from chap_core.spatio_temporal_data.temporal_dataclass import DataSet
from chap_core.time_period import PeriodRange

plt.set_loglevel(level="WARNING")
logger = logging.getLogger(__name__)


FeatureType = TypeVar("FeatureType", bound=TimeSeriesData)


class Predictor(Protocol):
    def predict(
        self,
        historic_data: DataSet[FeatureType],
        future_data: DataSet[TimeSeriesData],
    ) -> DataSet[Samples]: ...


class Estimator(Protocol):
    def train(self, data: DataSet) -> Predictor: ...


class IncompleteBacktestError(ValueError):
    """Raised when a model does not forecast every org unit in every backtest split."""


_MAX_LISTED_LOCATIONS = 20


def _format_locations(locations: Iterable[str]) -> str:
    listed = sorted(locations)
    text = ", ".join(listed[:_MAX_LISTED_LOCATIONS])
    if len(listed) > _MAX_LISTED_LOCATIONS:
        text += f", ... and {len(listed) - _MAX_LISTED_LOCATIONS} more"
    return text


def _has_usable_samples(forecast: Samples) -> bool:
    samples = np.asarray(forecast.samples, dtype=float)
    return samples.size > 0 and bool(np.isfinite(samples).all())


def _format_periods(data: DataSet) -> str:
    periods = data.period_range
    if len(periods) == 0:
        return "no periods"
    return f"{periods[0].id}..{periods[-1].id}"


def validate_split_forecasts(
    forecasts: DataSet[Samples] | None,
    expected_locations: Iterable[str],
    split_index: int,
    n_test_sets: int,
) -> None:
    """Raise ``IncompleteBacktestError`` unless ``forecasts`` covers every expected location.

    A backtest is only valid if, for every split, the model returns a forecast
    for every org unit it was given, with non-empty and finite sample values.
    Silently accepting less lets a model that drops its hard-to-predict
    locations score better than one that covers all of them.
    """
    expected = set(expected_locations)
    split = f"split {split_index + 1} of {n_test_sets}"
    if forecasts is None:
        raise IncompleteBacktestError(f"Model returned no forecasts for {split} ({len(expected)} org units expected)")
    missing = expected - set(forecasts.locations())
    unusable = {location for location in expected - missing if not _has_usable_samples(forecasts[location])}
    if not missing and not unusable:
        return
    problems = []
    if missing:
        problems.append(f"missing {len(missing)} of {len(expected)} org units: {_format_locations(missing)}")
    if unusable:
        problems.append(
            f"empty or non-finite samples for {len(unusable)} of {len(expected)} org units: "
            f"{_format_locations(unusable)}"
        )
    raise IncompleteBacktestError(f"Model produced an incomplete forecast for {split}; " + "; ".join(problems))


def _retrain_split_indices(n_test_sets: int, n_retrain: int) -> set[int]:
    """Return the split indices at which the model is retrained.

    The ``n_retrain`` retrain points are evenly spaced across the
    ``n_test_sets`` splits and always include the first split (index 0). For
    example, ``n_test_sets=7, n_retrain=2`` retrains at splits ``{0, 3}``.
    """
    return {(j * n_test_sets) // n_retrain for j in range(n_retrain)}


def backtest(
    estimator: Estimator,
    train_set: DataSet,
    test_generator: Iterator[tuple[DataSet, DataSet, DataSet]],
    n_test_sets,
    n_retrain=1,
) -> Iterable[DataSet]:
    """Train a model and generate predictions for each test split.

    The estimator is (re)trained at ``n_retrain`` evenly spaced split
    points and the most recent predictor generates forecasts for each
    successive test window. With ``n_retrain=1`` (the default) the model is
    trained once on the initial training set, identical to the previous
    single-train backtest; with ``n_retrain=2`` it is also retrained halfway
    through the splits, using the expanding window of data available at that
    point. The split-0 training uses the dedicated training set returned by
    ``train_test_generator`` (which carries the ``_train_set`` metadata);
    subsequent retrains use that split's expanding historic window.

    Parameters
    ----------
    estimator
        Model estimator with a ``train`` method.
    train_set
        The training set.
    test_generator
        Iterator of (historic_data, masked_future_data, future_data) tuples.
    n_test_sets
        Number of expanding window test splits.
    n_retrain
        Number of times the model is retrained, evenly spaced across the
        splits. 1 means train once at the beginning.
    Raises
    ------
    IncompleteBacktestError
        If the model skips a split, or in any split omits an org unit or
        returns empty or non-finite samples for one.

    Yields
    ------
    DataSet[SamplesWithTruth]
        For each test split, a dataset mapping locations to
        ``SamplesWithTruth`` (predicted samples merged with observed values).
    """
    retrain_at = _retrain_split_indices(n_test_sets, n_retrain)
    predictor: Predictor | None = None
    n_yielded = 0
    for i, (historic_data, future_data, future_truth) in enumerate(test_generator):
        split = f"Split {i + 1}/{n_test_sets}"
        step = "starting"
        try:
            if i in retrain_at:
                # Split 0 trains on the dedicated train_set (preserving the single-train
                # behaviour exactly); later retrains use the expanding historic window.
                train_data = train_set if i == 0 else historic_data
                step = f"training on {_format_periods(train_data)}"
                logger.info(f"{split}: {step}")
                predictor = estimator.train(train_data)
            assert predictor is not None, "First split must trigger training"
            step = f"predicting {_format_periods(future_data)}"
            logger.info(f"{split}: {step}")
            r = predictor.predict(historic_data, future_data)
            # Checked before the merge, which would otherwise fail on a missing
            # location with an assertion that does not say which model or split.
            validate_split_forecasts(r, future_truth.locations(), i, n_test_sets)
        except Exception:
            logger.error(f"{split} failed while {step}")
            raise
        samples_with_truth = future_truth.merge(r, result_dataclass=SamplesWithTruth)  # type: ignore[arg-type]
        yield samples_with_truth
        n_yielded += 1
    if n_yielded != n_test_sets:
        raise IncompleteBacktestError(f"Model produced {n_yielded} of {n_test_sets} expected splits")


def evaluate_model(
    estimator: Estimator,
    data: DataSet,
    prediction_length=3,
    n_test_sets=4,
    report_filename=None,
    weather_provider: str = DEFAULT_WEATHER_PROVIDER_ID,
):
    """
    Evaluate a model on a dataset on a held out test set, making multiple predictions on the test set
    using the same trained model

    Parameters
    ----------
    estimator : Estimator
        The estimator to train and evaluate
    data : DataSet
        The data to train and evaluate on
    prediction_length : int
        The number of periods to predict ahead
    n_test_sets : int
        The number of test sets to evaluate on

    Returns
    -------
    tuple
        Summary and individual evaluation results
    """
    logger.info(f"Evaluating {estimator} with {n_test_sets} test sets for {prediction_length} periods ahead")
    train, _test_generator = train_test_generator(
        data, prediction_length, n_test_sets, future_weather_provider=weather_provider
    )
    predictor = estimator.train(train)
    truth_data = {
        location: pd.DataFrame(
            data[location].disease_cases,
            index=data[location].time_period.to_period_index(),
        )
        for location in data.keys()  # noqa: SIM118
    }

    # transformed = create_multiloc_timeseries(truth_data)
    if report_filename is None:
        report_filename = str(get_temp_dir() / "evaluation_report.pdf")

    if report_filename is not None:
        logger.info(f"Plotting forecasts to {report_filename}")
        _, plot_test_generatro = train_test_generator(
            data, prediction_length, n_test_sets, future_weather_provider=weather_provider
        )
        forecasts_and_truths_generator = plot_forecasts(predictor, plot_test_generatro, truth_data, report_filename)

    logger.info("Getting forecasts")
    # forecast_list, tss = _get_forecast_generators(predictor, test_generator, truth_data)
    forecast_list, tss = zip(*forecasts_and_truths_generator, strict=False)

    logger.info("Evaluating")
    evaluator = Evaluator(quantiles=[0.1, 0.5, 0.9], num_workers=None, allow_nan_forecast=True)
    results = evaluator(tss, forecast_list)
    logger.info("Finished Evaluating")
    return results


def create_multiloc_timeseries(truth_data):
    from chap_core.assessment.representations import MultiLocationDiseaseTimeSeries

    multi_location_disease_time_series = MultiLocationDiseaseTimeSeries()
    for location, df in truth_data.items():
        from chap_core.assessment.representations import DiseaseObservation, DiseaseTimeSeries

        disease_time_series = DiseaseTimeSeries(
            observations=[
                DiseaseObservation(time_period=period, disease_cases=cases)
                for period, cases in df.itertuples(index=True, name="Pandas")
            ]
        )
        multi_location_disease_time_series[location] = disease_time_series
    return multi_location_disease_time_series


def _get_forecast_generators(
    predictor: Predictor,
    test_generator: Iterable[tuple[DataSet, DataSet, DataSet]],
    truth_data: dict[str, pd.DataFrame],
) -> tuple[list[Forecast], list[pd.DataFrame]]:
    """
    Get the forecast and truth data for a predictor and test generator.
    One entry is a combination of prediction start period and location

    Parameters
    ----------
    predictor : Predictor
        The predictor to evaluate
    test_generator : Iterable[tuple[DataSet, DataSet, DataSet]]
        The test generator to generate test data
    truth_data : dict[str, pd.DataFrame]
        The truth data for the locations
    """
    tss = []
    forecast_list = []
    for historic_data, future_data, _ in test_generator:
        forecasts = predictor.predict(historic_data, future_data)
        for location, samples in forecasts.items():  # type: ignore[attr-defined]
            forecast = ForecastAdaptor.from_samples(samples)
            t = truth_data[location]
            tss.append(t)
            forecast_list.append(forecast)

    return forecast_list, tss


def _get_forecast_dict(predictor: Predictor, test_generator) -> dict[str, list[SampleForecast]]:
    forecast_dict = defaultdict(list)

    for historic_data, future_data, _ in test_generator:
        assert len(future_data.period_range) > 0, (
            f"Future data must have at least one period {historic_data.period_range}, {future_data.period_range}"
        )
        forecasts = predictor.predict(historic_data, future_data)
        for location, samples in forecasts.items():  # type: ignore[attr-defined]
            forecast_dict[location].append(ForecastAdaptor.from_samples(samples))
    return forecast_dict


def plot_forecasts(predictor, test_instance, truth, pdf_filename):
    forecast_dict = _get_forecast_dict(predictor, test_instance)
    with PdfPages(pdf_filename) as pdf:
        for location, forecasts in forecast_dict.items():
            try:
                _t = truth[location]
            except KeyError:
                location = str(location)
                try:
                    _t = truth[location]
                except KeyError:
                    logger.error(f"Location {location!r} not found in truth data which has locations {truth.keys()}")
                    raise
                logging.warning(
                    f"Had to convert location to string {location}, something has maybe gone wrong at some point with data types"
                )

            for forecast in forecasts:
                # logging.info(forecasts)
                if np.any(np.isnan(forecast.samples)):
                    logger.warning(f"Forecast {forecast} has NaN values: {forecast.samples}")

                plt.figure(figsize=(8, 4))  # Set the figure size
                t = _t[_t.index <= forecast.index[-1]]
                forecast.plot(show_label=True)
                plotting_context = 52 * 6
                plt.plot(t[-plotting_context:].to_timestamp())
                plt.title(location)
                plt.legend()
                pdf.savefig()
                plt.close()  # Close the figure
                yield forecast, t


def plot_predictions(predictions: DataSet[Samples], truth: DataSet, pdf_filename):
    truth_dict = {
        location: pd.DataFrame(
            truth[location].disease_cases,
            index=truth[location].time_period.to_period_index(),
        )
        for location in truth.keys()  # noqa: SIM118
    }
    with PdfPages(pdf_filename) as pdf:
        for location, prediction in predictions.items():
            prediction = ForecastAdaptor.from_samples(prediction)
            t = truth_dict[location]
            plt.figure(figsize=(8, 4))  # Set the figure size
            # t = _t[_t.index <= prediction.index[-1]]
            prediction.plot(show_label=True)
            context_length = 52 * 6
            plt.plot(t[-context_length:].to_timestamp())
            plt.title(location)
            plt.legend()
            pdf.savefig()
            plt.close()  # Close the figure


def generate_pdf_from_evaluation(evaluation, pdf_filename: str) -> None:
    """
    Generate old-style matplotlib PDF report from an Evaluation object.

    Creates a multi-page PDF with one page per location/split combination,
    showing historical observations and forecast distributions using GluonTS
    SampleForecast plotting.

    Args:
        evaluation: Evaluation object (from Evaluation.from_file or Evaluation.from_backtest)
        pdf_filename: Path to output PDF file
    """
    from chap_core.assessment.evaluation import split_period
    from chap_core.assessment.forecast_cells import check_sample_counts
    from chap_core.time_period import TimePeriod

    flat_data = evaluation.to_flat()

    # Build observations dict from test period observations
    obs_by_location: defaultdict[str, dict[str, float]] = defaultdict(dict)
    observed_df = pd.DataFrame(flat_data.observations)[["location", "time_period", "disease_cases"]]
    for location, period, value in observed_df.itertuples(index=False):
        obs_by_location[location][period] = value

    # Add historical observations if available
    if flat_data.historical_observations is not None:
        historical_df = pd.DataFrame(flat_data.historical_observations)[["location", "time_period", "disease_cases"]]
        for location, period, value in historical_df.itertuples(index=False):
            if value is not None and not np.isnan(value):
                obs_by_location[location][period] = value

    # One page per location and split, the split being the last seen period of the forecasts.
    forecasts_df = pd.DataFrame(flat_data.forecasts).sort_values("sample")
    split_by_cell: dict[tuple[str, int], str] = {}
    forecasts_by_loc_split: defaultdict[tuple[str, str], dict[str, list[float]]] = defaultdict(dict)
    for (location, period, horizon), group in forecasts_df.groupby(["location", "time_period", "horizon_distance"]):
        cell = (str(period), int(str(horizon)))
        if cell not in split_by_cell:
            split_by_cell[cell] = split_period(*cell)
        forecasts_by_loc_split[(str(location), split_by_cell[cell])][str(period)] = group["forecast"].tolist()

    with PdfPages(pdf_filename) as pdf:
        for (location, last_seen_period), period_forecasts in sorted(forecasts_by_loc_split.items()):
            if location not in obs_by_location:
                logger.warning(f"No observations found for location {location}, skipping")
                continue

            obs_dict = obs_by_location[location]
            obs_df = pd.DataFrame(
                {"disease_cases": list(obs_dict.values())},
                index=pd.PeriodIndex([TimePeriod.parse(p).topandas() for p in obs_dict]),
            )
            obs_df = obs_df.sort_index()

            sorted_periods = sorted(period_forecasts.keys())
            check_sample_counts(np.array([len(period_forecasts[p]) for p in sorted_periods]))
            samples_matrix = np.array([period_forecasts[p] for p in sorted_periods])

            forecast = ForecastAdaptor.from_samples(
                Samples(  # type: ignore[call-arg]
                    samples=samples_matrix,
                    time_period=PeriodRange.from_strings(sorted_periods),
                )
            )

            if np.any(np.isnan(forecast.samples)):
                logger.warning(f"Forecast for {location} at {last_seen_period} has NaN values")

            plt.figure(figsize=(8, 4))

            # Filter observations up to and including the forecast period
            obs_until_forecast_end = obs_df[obs_df.index <= forecast.index[-1]]

            forecast.plot(show_label=True)
            plt.plot(obs_until_forecast_end.to_timestamp(), label="Observed")

            plt.title(location)
            plt.legend()
            pdf.savefig()
            plt.close()

    logger.info(f"PDF report saved to {pdf_filename}")

from dataclasses import replace

import numpy as np
import pytest
from sqlmodel import Session, select

from chap_core.api_types import BacktestParams, RunConfig
from chap_core.assessment.dataset_splitting import train_test_generator
from chap_core.cli_endpoints.evaluate import eval_cmd
from chap_core.database.database import SessionWrapper
from chap_core.database.dataset_manager import DataSetManager
from chap_core.database.dataset_tables import DataSet, DataSetCreateInfo
from chap_core.database.model_template_seed import seed_builtin_models
from chap_core.database.model_templates_and_config_tables import (
    ModelConfiguration,
    ModelTemplateDB,
    ModelTemplateRole,
)
from chap_core.database.tables import Backtest
from chap_core.datatypes import FullData
from chap_core.external.ExtendedPredictor import ExtendedPredictor
from chap_core.file_io.example_data_set import datasets
from chap_core.models.builtin import (
    BaselineNotApplicable,
    BuiltinModelTemplate,
    builtin_model,
    builtin_template_config,
    get_builtin_model,
    get_builtin_models,
)
from chap_core.models.builtin.empirical import N_SAMPLES, even_samples, period_of_year, trailing_mean
from chap_core.models.builtin.seasonal_shift_persistence import SeasonalShifts
from chap_core.models.model_template import ModelTemplate
from chap_core.rest_api.data_models import BacktestCreate
from chap_core.rest_api.db_worker_functions import run_backtest, run_prediction
from chap_core.spatio_temporal_data.temporal_dataclass import DataSet as SpatioTemporalDataSet
from chap_core.testing.estimators import sanity_check_estimator

BUILTIN_NAMES = sorted(get_builtin_models())


@pytest.fixture
def engine_with_dataset(engine, weekly_full_data):
    with SessionWrapper(engine) as session:
        DataSetManager(session.session).save_dataset(DataSetCreateInfo(name="full_data"), weekly_full_data, None)
        seed_builtin_models(session)
    return engine


def _global_median():
    return ModelTemplate.from_directory_or_github_url("builtin:global_median").get_model()()


def test_registering_a_name_twice_fails():
    with pytest.raises(ValueError, match="global_median"):
        builtin_model()(get_builtin_model("global_median"))


def test_unknown_builtin_url_fails():
    with pytest.raises(ValueError, match="no_such_model"):
        ModelTemplate.from_directory_or_github_url("builtin:no_such_model")


def test_builtin_url_resolves_the_registered_version_only():
    version = get_builtin_model("global_median").spec.version
    assert ModelTemplate.from_directory_or_github_url(f"builtin:global_median@{version}").name == "global_median"
    with pytest.raises(ValueError, match="version '0' cannot be run"):
        ModelTemplate.from_directory_or_github_url("builtin:global_median@0")


MIDDLE = N_SAMPLES // 2


def test_global_median_samples_span_observations_of_the_same_location(health_population_data):
    train, test_generator = train_test_generator(health_population_data, prediction_length=3, n_test_sets=1)
    historic, future, _ = next(test_generator)

    forecasts = _global_median().train(train).predict(historic, future)
    repeated = _global_median().train(train).predict(historic, future)

    assert set(forecasts.keys()) == set(future.keys())
    for location, samples in forecasts.items():
        assert np.array_equal(samples.samples, repeated[location].samples)
        assert samples.samples.shape == (3, N_SAMPLES)
        observed = train[location].disease_cases
        observed = observed[np.isfinite(observed)]
        assert np.all(samples.samples[:, MIDDLE] == np.median(observed))
        assert np.all(np.isin(np.delete(samples.samples, MIDDLE, axis=1), observed))


@pytest.mark.parametrize("name", BUILTIN_NAMES)
def test_builtin_model_is_seeded_as_baseline(name, engine):
    with SessionWrapper(engine) as session:
        seed_builtin_models(session)
        seed_builtin_models(session)
        template = session.session.exec(select(ModelTemplateDB).where(ModelTemplateDB.name == name)).one()
        assert template.role == ModelTemplateRole.baseline
        assert template.source_url == f"builtin:{name}@{get_builtin_model(name).spec.version}"
        assert session.get_configured_model_by_name(name).model_template_id == template.id


def test_builtin_template_config_takes_the_author_from_the_spec():
    spec = replace(get_builtin_model("global_median").spec, author="A", organization="B", contact_email="c@d.e")
    meta_data = builtin_template_config(spec).meta_data
    assert (meta_data.author, meta_data.organization, meta_data.contact_email) == ("A", "B", "c@d.e")


def test_unregistered_builtin_template_is_archived(engine):
    with SessionWrapper(engine) as session:
        template_id = session.add_or_update_model_template(
            ModelTemplateDB(name="retired_builtin", version="1", source_url="builtin:retired_builtin")
        )
        seed_builtin_models(session)
        assert session.get_model_template(template_id).archived


@pytest.mark.parametrize("name", BUILTIN_NAMES)
def test_builtin_model_passes_sanity_check(name):
    with ModelTemplate.from_directory_or_github_url(f"builtin:{name}") as template:
        assert isinstance(template, BuiltinModelTemplate)
        sanity_check_estimator(template.get_model(), N_SAMPLES)


@pytest.mark.parametrize("name", BUILTIN_NAMES)
def test_builtin_model_runs_in_extended_predictor(name, weekly_full_data):
    model = ModelTemplate.from_directory_or_github_url(f"builtin:{name}").get_model()()
    model.model_information.max_prediction_periods = 1
    train, test_generator = train_test_generator(weekly_full_data, prediction_length=3, n_test_sets=1)
    historic, future, _ = next(test_generator)

    predictor = ExtendedPredictor(model, 3).train(train)
    forecasts = predictor.predict(historic, future)

    assert set(forecasts.keys()) == set(future.keys())
    assert all(len(samples) == 3 for samples in forecasts.values())


@pytest.mark.parametrize("name", BUILTIN_NAMES)
@pytest.mark.parametrize("dry_run", [False, True])
def test_builtin_model_runs_in_chap_eval(name, dry_run, tmp_path):
    csv_path = tmp_path / "data.csv"
    datasets["hydromet_5_filtered"].load().to_csv(csv_path)
    output_file = tmp_path / "evaluation.nc"

    eval_cmd(
        model_name=f"builtin:{name}",
        dataset_csv=csv_path,
        output_file=output_file,
        backtest_params=BacktestParams(n_periods=3, n_splits=2, stride=1),
        run_config=RunConfig(),
        dry_run=dry_run,
    )

    assert output_file.exists() != dry_run


@pytest.mark.parametrize("name", BUILTIN_NAMES)
def test_builtin_model_runs_backtest_and_prediction(name, engine_with_dataset):
    with SessionWrapper(engine_with_dataset) as session:
        dataset_id = session.session.exec(select(DataSet.id)).first()
        backtest_id = run_backtest(
            BacktestCreate(name="builtin", dataset_id=dataset_id, model_id=name),
            n_periods=3,
            n_splits=2,
            stride=1,
            session=session,
        )
        prediction_id = run_prediction(name, dataset_id, 3, name="builtin", session=session)

    with Session(engine_with_dataset) as session:
        backtest = session.get(Backtest, backtest_id)
        assert backtest is not None and backtest.forecasts
        assert prediction_id is not None


def test_backtest_and_prediction_fail_on_a_configured_covariate_missing_from_the_dataset(engine_with_dataset):
    with SessionWrapper(engine_with_dataset) as session:
        dataset_id = session.session.exec(select(DataSet.id)).first()
        template_id = session.session.exec(
            select(ModelTemplateDB.id).where(ModelTemplateDB.name == "global_median")
        ).one()
        session.add_configured_model(
            template_id, ModelConfiguration(additional_continuous_covariates=["RH"]), "with_rh"
        )
        with pytest.raises(ValueError, match="RH"):
            run_backtest(
                BacktestCreate(name="missing", dataset_id=dataset_id, model_id="global_median:with_rh"),
                n_periods=3,
                n_splits=2,
                stride=1,
                session=session,
            )
        with pytest.raises(ValueError, match="RH"):
            run_prediction("global_median:with_rh", dataset_id, 3, name="missing", session=session)


def test_chap_report_rejects_builtin_models(tmp_path):
    from chap_core.cli_endpoints.report import report

    csv_path = tmp_path / "data.csv"
    datasets["hydromet_5_filtered"].load().to_csv(csv_path)

    with pytest.raises(ValueError, match="built-in"):
        report(model_name="builtin:global_median", dataset_csv=csv_path, out_file=tmp_path / "report.pdf")


@pytest.fixture
def weekly_split(weekly_full_data):
    """The Nicaragua weekly data split into training data and four future weeks, 2022W41 to 2022W44."""
    train, test_generator = train_test_generator(weekly_full_data, prediction_length=4, n_test_sets=1)
    historic, future, _ = next(test_generator)
    return train, historic, future


def _forecast(name, train, historic, future):
    return (
        ModelTemplate.from_directory_or_github_url(f"builtin:{name}")
        .get_model()()
        .train(train)
        .predict(historic, future)
    )


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("global_median", [[0.0, 18.0, 200.0]] * 4),
        (
            "persistence",
            [
                [7.4167, 100.0, 1345.6667],
                [7.08, 100.0, 1110.0],
                [6.9737, 100.0, 1783.3333],
                [5.3125, 100.0, 1918.0],
            ],
        ),
        (
            "recent_mean",
            [
                [7.5655, 80.0, 578.6],
                [5.1722, 80.0, 734.0233],
                [3.7432, 80.0, 946.7],
                [3.769, 80.0, 1322.4029],
            ],
        ),
        (
            "seasonal_median",
            [
                [2.0, 25.5, 151.0],
                [2.0, 27.0, 163.0],
                [2.0, 42.5, 151.0],
                [2.0, 34.0, 180.0],
            ],
        ),
        (
            "seasonal_shift_persistence",
            [
                [55.1111, 109.9117, 217.8333],
                [50.6222, 99.0098, 251.5],
                [34.9111, 115.699, 792.5714],
                [14.7111, 126.6284, 1687.1429],
            ],
        ),
        (
            "seasonal_shift_recent_mean",
            [
                [43.0217, 94.7602, 280.3684],
                [44.7826, 81.7917, 382.6842],
                [47.2981, 96.4626, 476.3214],
                [20.1304, 100.6238, 1014.3929],
            ],
        ),
    ],
)
def test_baseline_fixed_output(name, expected, weekly_split):
    samples = _forecast(name, *weekly_split)["boaco"].samples
    assert samples.shape == (4, N_SAMPLES)
    # Lowest, middle (the median) and highest sample of each future week.
    np.testing.assert_allclose(samples[:, [0, MIDDLE, -1]], expected, atol=1e-4)


def _without_cases(data, missing):
    """The data with ``disease_cases`` missing in the rows where ``missing(dataframe)`` is true."""
    df = data.to_pandas()
    df.loc[missing(df), "disease_cases"] = np.nan
    return SpatioTemporalDataSet.from_pandas(df, FullData)


def _half_at_random(df):
    return np.random.default_rng(0).random(len(df)) < 0.5


def _every_other_period(df):
    return df.time_period.isin(df.time_period.unique()[::2])


def _last_five_periods_of_boaco(df):
    return (df.location == "boaco") & df.time_period.isin(df.time_period.unique()[-5:])


def _all_but_the_first_period_of_boaco(df):
    return (df.location == "boaco") & (df.time_period != df.time_period.min())


def _all_but_the_last_period(df):
    return df.time_period != df.time_period.max()


@pytest.mark.parametrize("name", BUILTIN_NAMES)
@pytest.mark.parametrize(
    "missing",
    [
        _half_at_random,
        _every_other_period,
        _last_five_periods_of_boaco,
        _all_but_the_first_period_of_boaco,
        _all_but_the_last_period,
    ],
)
@pytest.mark.parametrize("missing_in", ["training", "historic", "both"])
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_builtin_model_forecasts_with_missing_cases(name, missing, missing_in, weekly_split):
    train, historic, future = weekly_split
    if missing_in != "historic":
        train = _without_cases(train, missing)
    if missing_in != "training":
        historic = _without_cases(historic, missing)

    forecasts = _forecast(name, train, historic, future)

    assert set(forecasts.keys()) == set(future.keys())
    for samples in forecasts.values():
        assert samples.samples.shape == (4, N_SAMPLES)
        assert np.all(np.isfinite(samples.samples))
        assert np.all(samples.samples >= 0)


def _observations(data, locations):
    cases = np.concatenate([data[location].disease_cases for location in locations])
    return cases[np.isfinite(cases)]


def test_global_median_uses_other_locations_for_an_unseen_location(weekly_split):
    train, historic, future = weekly_split
    others = [location for location in train.keys() if location != "boaco"]

    samples = _forecast("global_median", train.filter_locations(others), historic, future)["boaco"].samples

    assert np.all(np.isin(samples, _observations(train, others)))
    assert np.all(np.diff(samples, axis=1) >= 0)


def test_global_median_uses_other_locations_for_a_location_without_observations(weekly_split):
    train, historic, future = weekly_split
    df = train.to_pandas()
    df.loc[df.location == "boaco", "disease_cases"] = np.nan
    unobserved = SpatioTemporalDataSet.from_pandas(df, FullData)
    others = [location for location in train.keys() if location != "boaco"]

    samples = _forecast("global_median", unobserved, historic, future)["boaco"].samples

    assert np.all(np.isin(samples, _observations(train, others)))


def test_global_median_is_not_applicable_without_any_observations(weekly_split):
    train, historic, future = weekly_split
    df = train.to_pandas()
    df["disease_cases"] = np.nan
    with pytest.raises(BaselineNotApplicable, match="any location"):
        _forecast("global_median", SpatioTemporalDataSet.from_pandas(df, FullData), historic, future)


def test_seasonal_median_uses_all_observations_of_the_same_week(weekly_split):
    train, historic, future = weekly_split
    forecasts = _forecast("seasonal_median", train, historic, future)
    for location, samples in forecasts.items():
        cases = train[location].disease_cases
        for week, row in zip(future[location].time_period.week, samples.samples, strict=True):
            same_week = cases[(train[location].time_period.week == week) & np.isfinite(cases)]
            assert row[MIDDLE] == np.median(same_week)
            np.testing.assert_array_equal(np.unique(np.delete(row, MIDDLE)), np.unique(same_week))


def test_seasonal_median_uses_the_global_median_for_an_unobserved_period_of_year(weekly_full_data):
    periods = weekly_full_data.period_range
    short_train = weekly_full_data.restrict_time_period(slice(periods[0], periods[9]))
    future = weekly_full_data.restrict_time_period(slice(periods[20], periods[22]))

    seasonal = _forecast("seasonal_median", short_train, short_train, future)

    for location, samples in seasonal.items():
        expected = even_samples(_observations(short_train, [location]))
        np.testing.assert_array_equal(samples.samples, np.tile(expected, (len(samples.samples), 1)))


def test_seasonal_median_uses_other_locations_for_an_unseen_location(weekly_split):
    train, historic, future = weekly_split
    others = [location for location in train.keys() if location != "boaco"]

    samples = _forecast("seasonal_median", train.filter_locations(others), historic, future)["boaco"].samples

    for row, week in zip(samples, period_of_year(future["boaco"].time_period)):
        same_week = np.concatenate(
            [train[other].disease_cases[period_of_year(train[other].time_period) == week] for other in others]
        )
        same_week = same_week[np.isfinite(same_week)]
        assert row[MIDDLE] == np.median(same_week)
        assert np.all(np.isin(np.delete(row, MIDDLE), same_week))


def test_persistence_median_is_the_last_historic_value(weekly_split):
    train, historic, future = weekly_split
    forecasts = _forecast("persistence", train, historic, future)

    for location, samples in forecasts.items():
        assert np.all(np.median(samples.samples, axis=1) == historic[location].disease_cases[-1])
        assert np.all(np.ptp(samples.samples, axis=1) > 0)


def test_persistence_uses_the_differences_of_all_locations_for_an_unseen_location(weekly_split):
    train, historic, future = weekly_split
    others = train.filter_locations([location for location in train.keys() if location != "boaco"])

    samples = _forecast("persistence", others, historic, future)["boaco"].samples

    assert np.all(np.median(samples, axis=1) == historic["boaco"].disease_cases[-1])
    assert np.all(np.ptp(samples, axis=1) > 0)


def test_persistence_forecasts_the_last_value_without_differences(weekly_full_data):
    periods = weekly_full_data.period_range
    single_period = weekly_full_data.restrict_time_period(slice(periods[0], periods[0]))
    future = weekly_full_data.restrict_time_period(slice(periods[1], periods[2]))

    forecasts = _forecast("persistence", single_period, single_period, future)

    for location, samples in forecasts.items():
        assert np.all(samples.samples == single_period[location].disease_cases[-1])


@pytest.mark.parametrize("name", ["persistence", "recent_mean"])
def test_persistence_is_not_applicable_without_a_historic_value(name, weekly_split):
    train, historic, future = weekly_split
    df = historic.to_pandas()
    df.loc[df.location == "boaco", "disease_cases"] = np.nan
    with pytest.raises(BaselineNotApplicable, match="boaco"):
        _forecast(name, train, SpatioTemporalDataSet.from_pandas(df, FullData), future)


def test_recent_mean_median_is_the_mean_of_the_last_three_historic_values(weekly_split):
    train, historic, future = weekly_split
    forecasts = _forecast("recent_mean", train, historic, future)

    for location, samples in forecasts.items():
        np.testing.assert_allclose(np.median(samples.samples, axis=1), np.mean(historic[location].disease_cases[-3:]))
        assert np.all(np.ptp(samples.samples, axis=1) > 0)


@pytest.mark.parametrize(
    ("missing_periods", "expected_periods"),
    [
        ([-2], [-3, -1]),
        ([-1], [-4, -3, -2]),
        ([-3, -1], [-4, -2]),
        ([-4, -3, -1], [-2]),
    ],
)
def test_recent_mean_leaves_missing_values_out_of_the_mean(missing_periods, expected_periods, weekly_split):
    train, historic, future = weekly_split
    periods = historic.to_pandas().time_period.unique()
    with_gaps = _without_cases(
        historic, lambda df: (df.location == "boaco") & df.time_period.isin(periods[missing_periods])
    )

    samples = _forecast("recent_mean", train, with_gaps, future)["boaco"].samples

    expected = np.mean(historic["boaco"].disease_cases[expected_periods])
    np.testing.assert_allclose(np.median(samples, axis=1), expected)


@pytest.mark.parametrize(
    ("window", "expected"),
    [
        (1, [1.0, np.nan, 3.0, 5.0, np.nan, np.nan, np.nan, 7.0]),
        (3, [1.0, np.nan, 2.0, 4.0, np.nan, np.nan, np.nan, 7.0]),
    ],
)
def test_trailing_mean_is_over_the_observed_values_in_the_window(window, expected):
    cases = np.array([1.0, np.nan, 3.0, 5.0, np.nan, np.nan, np.nan, 7.0])
    np.testing.assert_array_equal(trailing_mean(cases, window), expected)


def test_trailing_mean_of_no_periods_is_empty():
    assert len(trailing_mean(np.array([]), 3)) == 0


def test_seasonal_shift_persistence_scales_the_last_historic_value(weekly_split):
    train, historic, future = weekly_split
    last_value = historic["boaco"].disease_cases[-1]
    df = historic.to_pandas()
    df.loc[(df.location == "boaco") & (df.time_period == df.time_period.max()), "disease_cases"] = 2 * last_value
    doubled = SpatioTemporalDataSet.from_pandas(df, FullData)

    median = np.median(_forecast("seasonal_shift_persistence", train, historic, future)["boaco"].samples, axis=1)
    doubled_median = np.median(_forecast("seasonal_shift_persistence", train, doubled, future)["boaco"].samples, axis=1)

    np.testing.assert_allclose(doubled_median + 1, (median + 1) * (2 * last_value + 1) / (last_value + 1))


def test_seasonal_shift_persistence_forecasts_beyond_a_short_history(weekly_full_data):
    periods = weekly_full_data.period_range
    short_train = weekly_full_data.restrict_time_period(slice(periods[0], periods[9]))
    future = weekly_full_data.restrict_time_period(slice(periods[10], periods[21]))

    forecasts = _forecast("seasonal_shift_persistence", short_train, short_train, future)

    assert set(forecasts.keys()) == set(future.keys())
    for samples in forecasts.values():
        assert np.all(np.isfinite(samples.samples))
        # Ten periods have one pair nine periods apart, so horizon 9 and later need all locations' ratios.
        assert np.all(np.ptp(samples.samples[8:], axis=1) > 0)


def test_seasonal_shift_persistence_forecasts_with_spread_more_than_a_year_after_the_last_value(weekly_split):
    train, historic, future = weekly_split
    df = historic.to_pandas()
    gap = df.time_period.isin(df.time_period.unique()[-60:])
    df.loc[(df.location == "boaco") & gap, "disease_cases"] = np.nan

    samples = _forecast("seasonal_shift_persistence", train, SpatioTemporalDataSet.from_pandas(df, FullData), future)[
        "boaco"
    ].samples

    assert np.all(np.ptp(samples, axis=1) > 0)


def test_seasonal_shift_persistence_uses_the_ratios_of_all_locations_for_an_unseen_location(weekly_split):
    train, historic, future = weekly_split
    others = train.filter_locations([location for location in train.keys() if location != "boaco"])
    pooled = SeasonalShifts.pooled(
        SeasonalShifts.from_cases(np.asarray(data.disease_cases, dtype=float), period_of_year(data.time_period), 52)
        for data in others.values()
    )

    samples = _forecast("seasonal_shift_persistence", others, historic, future)["boaco"].samples

    last_value = historic["boaco"].disease_cases[-1]
    first_week = period_of_year(future["boaco"].time_period)[0]
    expected = np.maximum((last_value + 1) * even_samples(pooled.ratios(first_week, 1)) - 1, 0)
    np.testing.assert_allclose(samples[0], expected)


def test_seasonal_shift_persistence_forecasts_the_last_value_without_any_ratios(weekly_full_data):
    periods = weekly_full_data.period_range
    single_period = weekly_full_data.restrict_time_period(slice(periods[0], periods[0]))
    future = weekly_full_data.restrict_time_period(slice(periods[1], periods[2]))

    forecasts = _forecast("seasonal_shift_persistence", single_period, single_period, future)

    for location, samples in forecasts.items():
        assert np.all(samples.samples == single_period[location].disease_cases[-1])


@pytest.mark.parametrize("name", ["seasonal_shift_persistence", "seasonal_shift_recent_mean"])
def test_seasonal_shift_persistence_is_not_applicable_without_a_historic_value(name, weekly_split):
    train, historic, future = weekly_split
    df = historic.to_pandas()
    df.loc[df.location == "boaco", "disease_cases"] = np.nan
    with pytest.raises(BaselineNotApplicable, match="boaco"):
        _forecast(name, train, SpatioTemporalDataSet.from_pandas(df, FullData), future)


def test_seasonal_shift_recent_mean_scales_the_mean_of_the_last_three_historic_values(weekly_split):
    train, historic, future = weekly_split
    last_values = historic["boaco"].disease_cases[-3:]
    df = historic.to_pandas()
    df.loc[(df.location == "boaco") & (df.time_period == df.time_period.max()), "disease_cases"] = 2 * last_values[-1]
    doubled = SpatioTemporalDataSet.from_pandas(df, FullData)

    median = np.median(_forecast("seasonal_shift_recent_mean", train, historic, future)["boaco"].samples, axis=1)
    doubled_median = np.median(_forecast("seasonal_shift_recent_mean", train, doubled, future)["boaco"].samples, axis=1)

    mean, doubled_mean = np.mean(last_values), np.mean([*last_values[:2], 2 * last_values[-1]])
    np.testing.assert_allclose(doubled_median + 1, (median + 1) * (doubled_mean + 1) / (mean + 1))


SHIFTS = SeasonalShifts({1: {2: np.array([1.0, 3.0]), 3: np.array([2.0]), 5: np.array([4.0]), 8: np.array([6.0])}})


@pytest.mark.parametrize(
    ("season", "expected"),
    [
        (3, [2.0]),
        (4, [2.0, 4.0]),
        (6, [4.0, 6.0]),
        (1, [1.0, 3.0, 2.0, 4.0, 6.0]),
        (9, [1.0, 3.0, 2.0, 4.0, 6.0]),
    ],
    ids=["observed", "one-missing", "several-missing", "nothing-earlier", "nothing-later"],
)
def test_seasonal_shifts_fall_back_to_the_nearest_periods_of_year(season, expected):
    np.testing.assert_array_equal(SHIFTS.ratios(season, horizon=1), expected)


def test_seasonal_shifts_have_no_ratios_for_an_unseen_horizon():
    assert SHIFTS.ratios(3, horizon=2) is None


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([7.0], [7.0] * 101),
        ([96.0, 26.0], [26.0] * 50 + [61.0] + [96.0] * 50),
        ([9.0, 2.0, 5.0], [2.0] * 33 + [5.0] * 35 + [9.0] * 33),
    ],
    ids=["single", "even", "odd"],
)
def test_even_samples_repeat_the_sorted_values_around_the_median(values, expected):
    np.testing.assert_array_equal(even_samples(np.array(values)), expected)


def test_even_samples_use_each_value_equally_often():
    samples = even_samples(np.array([5.0, 1.0, 4.0, 2.0, 3.0]))
    assert samples[MIDDLE] == 3.0
    np.testing.assert_array_equal(np.unique(np.delete(samples, MIDDLE), return_counts=True)[1], [20] * 5)


@pytest.mark.parametrize("n_values", [1, 2, 3, 4, 5, 99, 100, 101, 102, 365])
def test_even_samples_have_the_median_in_the_middle(n_values):
    values = np.arange(n_values, dtype=float) ** 2
    samples = even_samples(values)
    assert samples.shape == (N_SAMPLES,)
    assert samples[MIDDLE] == np.median(values) == np.median(samples)
    assert np.all(np.diff(samples) >= 0)
    assert np.all(np.isin(np.delete(samples, MIDDLE), values))

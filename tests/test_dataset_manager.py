"""Tests for DataSetManager observation filtering and the flat-frame converter."""

import dataclasses
import math
from pathlib import Path

import pytest
from sqlmodel import Session

from chap_core.database import dataset_manager
from chap_core.database.dataset_manager import DataSetManager
from chap_core.database.dataset_tables import DataSet, DataSetCreateInfo, Observation
from chap_core.datatypes import create_tsdataclass
from chap_core.spatio_temporal_data.converters import observations_to_dataframe, observations_to_dataset

EXAMPLE_DATA = Path(__file__).parent.parent / "example_data"


@pytest.fixture(params=["database", "files"])
def dataset_id(request, engine, health_population_data):
    """A saved dataset, stored once as observation rows and once as files."""
    if request.param == "files":
        request.getfixturevalue("dataset_file_storage")
    else:
        request.getfixturevalue("monkeypatch").setenv("CHAP_DATASET_STORAGE", "database")
    with Session(engine) as session:
        return DataSetManager(session).save_dataset(
            DataSetCreateInfo(name="health_population"), health_population_data, None
        )


@pytest.fixture
def manager(engine):
    with Session(engine) as session:
        yield DataSetManager(session)


def test_save_dataset_is_not_created_manually_by_default(manager, dataset_id):
    assert not manager.session.get(DataSet, dataset_id).created_manually


def test_save_dataset_stores_every_cell_across_insert_batches(engine, health_population_data, monkeypatch):
    monkeypatch.setattr(dataset_manager, "OBSERVATION_INSERT_BATCH_SIZE", 7)
    with Session(engine) as session:
        manager = DataSetManager(session)
        dataset_id = manager.save_dataset(DataSetCreateInfo(name="batched"), health_population_data, None)
        stored = {(o.org_unit, o.period, o.feature_name): o.value for o in manager.observations(dataset_id)}
    expected = {
        (location, period.id, field): None if math.isnan(value := float(getattr(data, field)[i])) else value
        for location, data in health_population_data.items()
        for i, period in enumerate(data.time_period)
        for field in ("disease_cases", "population")
    }
    assert stored == expected


@pytest.mark.slow
@pytest.mark.parametrize("org_units", [None, ["FRmrFTE63D0"]])
def test_feature_values_on_postgres_matches_stored_observations(postgres_engine, health_population_data, org_units):
    with Session(postgres_engine) as session:
        manager = DataSetManager(session)
        dataset_id = manager.save_dataset(DataSetCreateInfo(name="pg"), health_population_data, None)
        stored = manager.observations(dataset_id, feature_names=["disease_cases"], org_units=org_units)
        rows = manager.feature_values(dataset_id, "disease_cases", org_units=org_units)
    assert rows
    assert repr(rows) == repr([(obs.period, obs.org_unit, obs.value) for obs in stored])


def test_observations_come_in_stored_order_as_plain_observations(manager, dataset_id):
    observations = manager.observations(dataset_id, feature_names=["disease_cases"])
    assert not any(isinstance(obs, Observation) for obs in observations)
    rows = manager.feature_values(dataset_id, "disease_cases")
    assert [(obs.period, obs.org_unit, obs.value) for obs in observations] == rows


def test_missing_value_counts_counts_none_and_nan_per_feature(manager, dataset_id, health_population_data):
    expected = {
        field: count
        for field in ("disease_cases", "population")
        if (
            count := sum(
                math.isnan(float(value)) for data in health_population_data.values() for value in getattr(data, field)
            )
        )
    }
    assert expected
    assert manager.missing_value_counts(dataset_id) == expected


def _sorted_periods(observations):
    return sorted({obs.period for obs in observations})


def test_observations_no_filter_returns_all(manager, dataset_id):
    observations = manager.observations(dataset_id)
    assert len(observations) > 0
    assert {obs.feature_name for obs in observations} == {"disease_cases", "population"}


def test_observations_filters_by_period_list(manager, dataset_id):
    periods = _sorted_periods(manager.observations(dataset_id))
    wanted = periods[:2]
    filtered = manager.observations(dataset_id, periods=wanted)
    assert {obs.period for obs in filtered} == set(wanted)


def test_observations_filters_by_period_range(manager, dataset_id):
    periods = _sorted_periods(manager.observations(dataset_id))
    assert len(periods) >= 4
    start, end = periods[1], periods[-2]
    filtered = manager.observations(dataset_id, period_range=(start, end))
    returned = {obs.period for obs in filtered}
    assert returned == {p for p in periods if start <= p <= end}
    assert periods[0] not in returned
    assert periods[-1] not in returned


def test_observations_period_range_no_match_returns_empty(manager, dataset_id):
    assert manager.observations(dataset_id, period_range=("1800-01", "1800-12")) == []


def test_observations_periods_non_contiguous_list(manager, dataset_id):
    periods = _sorted_periods(manager.observations(dataset_id))
    assert len(periods) >= 3
    wanted = [periods[0], periods[2]]  # deliberately skip periods[1] -> a gap
    filtered = manager.observations(dataset_id, periods=wanted)
    assert {obs.period for obs in filtered} == set(wanted)


def test_observations_period_range_composes_with_org_unit(manager, dataset_id):
    periods = _sorted_periods(manager.observations(dataset_id))
    assert len(periods) >= 4
    start, end = periods[1], periods[-2]
    org_unit = sorted({obs.org_unit for obs in manager.observations(dataset_id)})[0]
    filtered = manager.observations(dataset_id, period_range=(start, end), org_units=[org_unit])
    assert filtered
    assert all(obs.org_unit == org_unit and start <= obs.period <= end for obs in filtered)


def test_observations_filters_by_org_units(manager, dataset_id):
    org_units = sorted({obs.org_unit for obs in manager.observations(dataset_id)})
    wanted = org_units[:1]
    filtered = manager.observations(dataset_id, org_units=wanted)
    assert {obs.org_unit for obs in filtered} == set(wanted)


def test_observations_filters_by_feature_names(manager, dataset_id):
    filtered = manager.observations(dataset_id, feature_names=["disease_cases"])
    assert {obs.feature_name for obs in filtered} == {"disease_cases"}


def test_observations_filters_compose(manager, dataset_id):
    org_unit = sorted({obs.org_unit for obs in manager.observations(dataset_id)})[0]
    filtered = manager.observations(dataset_id, org_units=[org_unit], feature_names=["disease_cases"])
    assert all(obs.org_unit == org_unit and obs.feature_name == "disease_cases" for obs in filtered)
    assert len(filtered) > 0


def test_observations_empty_match_returns_empty(manager, dataset_id):
    assert manager.observations(dataset_id, periods=["1899-01"]) == []


def test_observations_unknown_dataset_returns_empty(manager):
    assert manager.observations(999999) == []


def test_observations_to_dataframe_shape(manager, dataset_id):
    observations = manager.observations(dataset_id, feature_names=["disease_cases"])
    df = observations_to_dataframe(observations)
    assert list(df.columns) == ["location", "time_period", "feature_name", "value"]
    assert (df["feature_name"] == "disease_cases").all()
    assert len(df) == len(observations)


def test_find_by_id_returns_row_or_none(manager, dataset_id):
    row = manager.find_by_id(dataset_id)
    assert row is not None and row.id == dataset_id
    assert manager.find_by_id(999999) is None


def test_find_all_and_delete_by_id(manager, dataset_id):
    assert [d.id for d in manager.find_all()] == [dataset_id]
    manager.delete_by_id(dataset_id)
    assert manager.find_all() == []
    assert manager.find_by_id(dataset_id) is None
    assert manager.observations(dataset_id) == []  # observations cascade-deleted with the dataset


def test_delete_by_id_keeps_other_datasets_observations(manager, dataset_id, health_population_data):
    other_id = manager.save_dataset(DataSetCreateInfo(name="other"), health_population_data, None)
    other_before = manager.observations(other_id)
    manager.delete_by_id(dataset_id)
    assert manager.find_by_id(dataset_id) is None
    assert manager.observations(dataset_id) == []
    assert manager.observations(other_id) == other_before


def test_observations_to_dataframe_empty():
    df = observations_to_dataframe([])
    assert list(df.columns) == ["location", "time_period", "feature_name", "value"]
    assert df.empty


def test_to_dataset_feature_subset_narrows_dataclass(manager, dataset_id):
    dataset = manager.to_dataset(dataset_id, feature_names=["disease_cases"])
    _, data = next(iter(dataset.items()))
    field_names = {field.name for field in dataclasses.fields(data)}
    assert "disease_cases" in field_names
    assert "population" not in field_names


def test_to_dataset_empty_filter_raises(manager, dataset_id):
    with pytest.raises(ValueError, match="No observations"):
        manager.to_dataset(dataset_id, org_units=["does-not-exist"])


def test_to_dataset_unknown_id_raises(manager):
    with pytest.raises(ValueError, match="not found"):
        manager.to_dataset(999999)


def test_find_by_name_returns_row_or_none(manager, dataset_id):
    row = manager.find_by_name("health_population")
    assert row is not None and row.id == dataset_id
    assert manager.find_by_name("does-not-exist") is None


def test_to_dataset_org_unit_filter_roundtrips(manager, dataset_id):
    org_unit = sorted({obs.org_unit for obs in manager.observations(dataset_id)})[0]
    dataset = manager.to_dataset(dataset_id, org_units=[org_unit])
    assert list(dataset.locations()) == [org_unit]


def test_to_dataset_period_range_windows_the_series(manager, dataset_id):
    all_periods = _sorted_periods(manager.observations(dataset_id))
    assert len(all_periods) >= 4
    start, end = all_periods[1], all_periods[-2]
    expected = [p for p in all_periods if start <= p <= end]
    windowed = manager.to_dataset(dataset_id, period_range=(start, end))
    full = manager.to_dataset(dataset_id)
    # the window drops the first and last period and keeps a consecutive run in between
    assert len(windowed.period_range) == len(expected)
    assert len(windowed.period_range) < len(full.period_range)


def test_to_dataset_period_range_and_org_unit_compose(manager, dataset_id):
    all_periods = _sorted_periods(manager.observations(dataset_id))
    assert len(all_periods) >= 4
    start, end = all_periods[1], all_periods[-2]
    org_unit = sorted({obs.org_unit for obs in manager.observations(dataset_id)})[0]
    dataset = manager.to_dataset(dataset_id, period_range=(start, end), org_units=[org_unit])
    assert list(dataset.locations()) == [org_unit]
    assert len(dataset.period_range) == len([p for p in all_periods if start <= p <= end])


def test_save_dataset_from_csv_with_geojson_loads_polygons(manager):
    dataset_id = manager.save_dataset_from_csv(
        "vietnam", EXAMPLE_DATA / "vietnam_monthly.csv", EXAMPLE_DATA / "vietnam_monthly.geojson"
    )
    dataset = manager.to_dataset(dataset_id)
    assert len(list(dataset.locations())) > 0
    assert dataset.polygons is not None
    assert manager.find_by_name("vietnam").period_type == "month"


def test_save_dataset_from_csv_weekly_sets_period_type(manager):
    manager.save_dataset_from_csv("nicaragua", EXAMPLE_DATA / "nicaragua_weekly_data.csv")
    assert manager.find_by_name("nicaragua").period_type == "week"


def test_save_dataset_from_csv_is_created_manually(manager):
    manager.save_dataset_from_csv("nicaragua", EXAMPLE_DATA / "nicaragua_weekly_data.csv")
    assert manager.find_by_name("nicaragua").created_manually


def test_observations_to_dataset_large_frame_pivots_uniquely():
    """Canary for numpy/pandas corruption: pandas switches sort algorithm at 2^15
    rows in the pivot/unstack path, and a numpy source-built for an unsupported
    Python (e.g. numpy 2.1.x on 3.14) silently scrambles the result there."""
    n_locations, n_years, features = 42, 17, ["disease_cases", "rainfall", "mean_temperature", "population"]
    periods = [f"{2000 + y}{m:02d}" for y in range(n_years) for m in range(1, 13)]
    observations = [
        Observation(period=p, org_unit=f"loc_{i}", value=float(j), feature_name=f)
        for j, (i, p, f) in enumerate((i, p, f) for i in range(n_locations) for p in periods for f in features)
    ]
    assert len(observations) > 2**15
    dataset = observations_to_dataset(create_tsdataclass(features), observations)
    assert len(list(dataset.locations())) == n_locations
    assert len(dataset.period_range) == len(periods)
    # Shape alone would miss a corruption that permutes values across cells, so
    # spot-check corner values: value j maps to (location i, period p, feature f)
    # with j = (i * len(periods) + p) * len(features) + f.
    first, last = dataset["loc_0"], dataset[f"loc_{n_locations - 1}"]
    assert first.disease_cases[0] == 0.0
    assert first.population[0] == float(len(features) - 1)
    assert last.disease_cases[0] == float((n_locations - 1) * len(periods) * len(features))
    assert last.population[-1] == float(n_locations * len(periods) * len(features) - 1)

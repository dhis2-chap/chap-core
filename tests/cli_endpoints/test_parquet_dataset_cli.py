import numpy as np
import pytest

from chap_core.api_types import BacktestParams, RunConfig
from chap_core.cli import app
from chap_core.cli_endpoints._common import (
    discover_geojson,
    load_dataset_from_csv,
    locations_file_names,
)
from chap_core.cli_endpoints.evaluate import eval_cmd
from chap_core.cli_endpoints.validate import validate_cmd
from chap_core.database.dataset_tables import DataConfiguration, MaskedRange
from chap_core.file_io import dataset_files
from chap_core.file_io.dataset_files import DatasetFileMetadata, DatasetInfo


def _values(dataset, field):
    return {location: getattr(data, field).tolist() for location, data in dataset.items()}


def test_parquet_files_load_as_the_csv_does(laos_csv, laos_dataset_files):
    observations = laos_dataset_files(DatasetFileMetadata(dataset=DatasetInfo(name="laos")))
    from_csv = load_dataset_from_csv(laos_csv, laos_csv.with_suffix(".geojson"))
    from_parquet = load_dataset_from_csv(observations, discover_geojson(observations))
    assert from_parquet.metadata.name == "laos"
    assert sorted(from_parquet.field_names()) == sorted(from_csv.field_names())
    for field in from_csv.field_names():
        np.testing.assert_equal(_values(from_parquet, field), _values(from_csv, field))
    assert {feature.id for feature in from_parquet.polygons.features} == set(from_csv.locations())


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("laos_observations.parquet", ["laos_locations.parquet", "laos_locations.geojson"]),
        ("observations.parquet", ["locations.parquet", "locations.geojson"]),
        ("data.parquet", []),
    ],
)
def test_locations_file_names(name, expected):
    assert locations_file_names(name) == expected


def test_a_geojson_locations_file_is_found_when_there_is_no_geoparquet(laos_csv, laos_dataset_files):
    observations = laos_dataset_files()
    observations.with_name("laos_locations.parquet").unlink()
    geojson = observations.with_name("laos_locations.geojson")
    geojson.write_bytes(laos_csv.with_suffix(".geojson").read_bytes())
    assert discover_geojson(observations) == geojson


def test_dataset_is_an_alias_of_dataset_csv_and_locations_is_an_option(tmp_path):
    _, bound, _ = app.parse_args(
        ["eval", "--model-name", "m", "--dataset", "data.csv", "--output-file", "out.nc", "--locations", "my.geojson"],
        exit_on_error=False,
        print_error=False,
    )
    assert bound.arguments["dataset_csv"] == "data.csv"
    assert str(bound.arguments["locations"]) == "my.geojson"


def test_masked_ranges_from_the_file_mask_disease_cases(laos_dataset_files):
    mask = MaskedRange(start="2011-06", end="2011-08")
    observations = laos_dataset_files(DatasetFileMetadata(dataset=DatasetInfo(masked_ranges=[mask])))
    dataset = load_dataset_from_csv(observations, discover_geojson(observations))
    data = next(iter(dataset.values()))
    masked = [period.id for period, flag in zip(data.time_period, data.target_masked, strict=True) if flag]
    assert masked == ["201106", "201107", "201108"]
    assert np.isnan(data.disease_cases[data.target_masked == 1]).all()


def test_masked_ranges_in_the_file_and_the_data_configuration_are_an_error(laos_dataset_files):
    mask = MaskedRange(start="2011-06", end="2011-08")
    observations = laos_dataset_files(DatasetFileMetadata(dataset=DatasetInfo(masked_ranges=[mask])))
    with pytest.raises(ValueError, match="both in .* and in --data-configuration"):
        load_dataset_from_csv(observations, None, data_configuration=DataConfiguration(masked_ranges=[mask]))


def test_the_target_column_is_used_as_disease_cases(laos_csv, laos_dataset_files):
    observations = laos_dataset_files(
        DatasetFileMetadata(dataset=DatasetInfo(target_column="cases")), rename={"disease_cases": "cases"}
    )
    dataset = load_dataset_from_csv(observations, discover_geojson(observations))
    assert "cases" not in dataset.field_names()
    np.testing.assert_equal(
        _values(dataset, "disease_cases"), _values(load_dataset_from_csv(laos_csv), "disease_cases")
    )


def test_a_missing_target_column_is_an_error(laos_dataset_files):
    observations = laos_dataset_files(DatasetFileMetadata(dataset=DatasetInfo(target_column="cases")))
    with pytest.raises(ValueError, match="no target column 'cases'"):
        load_dataset_from_csv(observations, None)


def test_a_file_over_the_upload_limits_is_refused_with_the_reason(laos_dataset_files, monkeypatch):
    observations = laos_dataset_files()
    monkeypatch.setattr(dataset_files, "MAX_ROWS", 10)
    with pytest.raises(ValueError, match="limits of the REST upload.*A CSV file of the same data has no such limit"):
        load_dataset_from_csv(observations, None)


def test_duplicate_rows_are_an_error(laos_dataset_files):
    import pyarrow as pa
    import pyarrow.parquet as pq

    observations = laos_dataset_files()
    table = pq.read_table(observations)
    pq.write_table(pa.concat_tables([table, table.slice(0, 1)]), observations)
    with pytest.raises(ValueError, match="more than one row for location"):
        load_dataset_from_csv(observations, None)


def test_period_spellings_are_read_as_the_same_period(laos_csv, laos_dataset_files):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    observations = laos_dataset_files()
    table = pq.read_table(observations)
    index = table.schema.get_field_index("time_period")
    respelled = pc.replace_substring(table["time_period"], pattern="201002", replacement="2010-02")
    pq.write_table(table.set_column(index, "time_period", respelled), observations)
    np.testing.assert_equal(
        _values(load_dataset_from_csv(observations, None), "disease_cases"),
        _values(load_dataset_from_csv(laos_csv), "disease_cases"),
    )
    duplicate = pa.concat_tables([table, table.slice(0, 1).set_column(index, "time_period", pa.array(["2010-01"]))])
    pq.write_table(duplicate, observations)
    with pytest.raises(ValueError, match="more than one row for location"):
        load_dataset_from_csv(observations, None)


def test_gaps_in_population_are_interpolated(laos_dataset_files):
    import pyarrow as pa
    import pyarrow.parquet as pq

    observations = laos_dataset_files()
    table = pq.read_table(observations)
    index = table.schema.get_field_index("population")
    population = table["population"].to_pylist()
    population[1] = None
    pq.write_table(table.set_column(index, "population", pa.array(population, pa.float64())), observations)
    dataset = load_dataset_from_csv(observations, None)
    assert not np.isnan(next(iter(dataset.values())).population).any()


def test_overlapping_masked_ranges_in_the_file_are_an_error(laos_dataset_files):
    masks = [MaskedRange(start="2011-06", end="2011-08"), MaskedRange(start="2011-07", end="2011-09")]
    observations = laos_dataset_files(DatasetFileMetadata(dataset=DatasetInfo(masked_ranges=masks)))
    with pytest.raises(ValueError, match="invalid masked ranges.*overlap"):
        load_dataset_from_csv(observations, None)


def test_a_locations_file_over_the_upload_limit_is_refused(laos_csv, laos_dataset_files, monkeypatch):
    locations = laos_dataset_files().with_name("laos_locations.parquet")
    monkeypatch.setattr(dataset_files, "MAX_FILE_BYTES", locations.stat().st_size - 1)
    with pytest.raises(ValueError, match="laos_locations.parquet: the file is larger than"):
        load_dataset_from_csv(laos_csv, locations)


def test_a_parquet_named_file_that_is_not_parquet_is_an_error(laos_csv, tmp_path):
    observations = tmp_path / "observations.parquet"
    observations.write_bytes(laos_csv.read_bytes())
    with pytest.raises(ValueError, match="is not a Parquet file"):
        load_dataset_from_csv(observations, None)


def test_eval_and_validate_run_on_parquet_files(laos_dataset_files, models_path, tmp_path, capsys):
    observations = laos_dataset_files()
    output_file = tmp_path / "out.nc"
    eval_cmd(
        model_name=str(models_path / "naive_python_model_with_mlproject_file"),
        dataset_csv=str(observations),
        output_file=output_file,
        backtest_params=BacktestParams(n_periods=3, n_splits=2, stride=1),
        run_config=RunConfig(ignore_environment=True),
    )
    assert output_file.exists()
    validate_cmd(dataset_csv=str(observations))
    assert "Validation passed" in capsys.readouterr().out


def test_a_csv_reads_a_geoparquet_locations_file_given_with_locations(laos_csv, laos_dataset_files, capsys):
    locations = laos_dataset_files().with_name("laos_locations.parquet")
    validate_cmd(dataset_csv=str(laos_csv), locations=locations)
    assert "Validation passed" in capsys.readouterr().out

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


def _respell_february(frame):
    frame.loc[frame["time_period"] == "2010-02", "time_period"] = "201002"
    return frame


def _drop_march(frame):
    return frame[frame["time_period"] != "2010-03"]


def _population_gap(frame):
    frame.loc[1, "population"] = np.nan
    return frame


@pytest.mark.parametrize("change", [_respell_february, _drop_march, _population_gap])
def test_parquet_is_read_as_a_csv_of_the_same_data_is(laos_csv, tmp_path, change):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    frame = change(pd.read_csv(laos_csv, dtype={"time_period": str}))
    csv_path, parquet_path = tmp_path / "data.csv", tmp_path / "observations.parquet"
    frame.to_csv(csv_path, index=False)
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), parquet_path)

    def load(path):
        try:
            dataset = load_dataset_from_csv(path, None)
        except ValueError as e:
            return str(e)
        return {field: _values(dataset, field) for field in sorted(dataset.field_names())}

    from_csv, from_parquet = load(csv_path), load(parquet_path)
    if isinstance(from_csv, str):
        assert from_parquet == from_csv
    else:
        np.testing.assert_equal(from_parquet, from_csv)


def test_a_geojson_with_ids_in_properties_is_read_as_for_a_csv(laos_csv, laos_dataset_files, tmp_path):
    import json

    geojson = json.loads(laos_csv.with_suffix(".geojson").read_text())
    for feature in geojson["features"]:
        feature.setdefault("properties", {})["id"] = feature.pop("id")
    locations = tmp_path / "ids_in_properties.geojson"
    locations.write_text(json.dumps(geojson))
    from_parquet = load_dataset_from_csv(laos_dataset_files(), locations)
    from_csv = load_dataset_from_csv(laos_csv, locations)
    assert sorted(from_parquet.locations()) == sorted(from_csv.locations())
    assert len(from_parquet.polygons.features) == len(from_csv.polygons.features)


def test_duplicate_rows_name_the_row(laos_dataset_files):
    import pyarrow as pa
    import pyarrow.parquet as pq

    observations = laos_dataset_files()
    table = pq.read_table(observations)
    pq.write_table(pa.concat_tables([table, table.slice(0, 1)]), observations)
    with pytest.raises(ValueError, match="more than one row for location"):
        load_dataset_from_csv(observations, None)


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


@pytest.mark.parametrize("mapping", [{"disease_cases": "rainfall"}, {"incidence": "cases"}, {"cases": "rainfall"}])
def test_a_mapping_that_touches_the_target_column_is_an_error(laos_dataset_files, mapping):
    observations = laos_dataset_files(
        DatasetFileMetadata(dataset=DatasetInfo(target_column="cases")), rename={"disease_cases": "cases"}
    )
    with pytest.raises(ValueError, match="target column 'cases'.*--data-source-mapping"):
        load_dataset_from_csv(observations, None, column_mapping=mapping)


def test_causal_compares_a_parquet_dataset_with_a_csv_counterfactual(laos_dataset_files, tmp_path):
    from chap_core.cli_endpoints.causal import causal_cmd

    import pyarrow.parquet as pq

    observations = laos_dataset_files()
    counterfactual = tmp_path / "counterfactual.csv"
    pq.read_table(observations).to_pandas().to_csv(counterfactual, index=False)
    with pytest.raises(ValueError, match="No differences"):
        causal_cmd(
            model_name="nonexistent",
            dataset_csv=str(observations),
            counterfactual_csv=str(counterfactual),
            counterfactual_columns=["rainfall"],
            split_period="2012-01",
            output_file=tmp_path / "out.nc",
        )


def test_causal_refuses_a_counterfactual_with_other_dataset_settings(laos_dataset_files, tmp_path):
    import pyarrow.parquet as pq

    from chap_core.cli_endpoints.causal import causal_cmd

    observations = laos_dataset_files(
        DatasetFileMetadata(dataset=DatasetInfo(target_column="cases")), rename={"disease_cases": "cases"}
    )
    counterfactual = tmp_path / "counterfactual.csv"
    pq.read_table(observations).to_pandas().to_csv(counterfactual, index=False)
    with pytest.raises(ValueError, match="same target column and masked ranges"):
        causal_cmd(
            model_name="nonexistent",
            dataset_csv=str(observations),
            counterfactual_csv=str(counterfactual),
            counterfactual_columns=["rainfall"],
            split_period="2012-01",
            output_file=tmp_path / "out.nc",
        )

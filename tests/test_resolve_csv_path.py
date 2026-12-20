from pathlib import Path
from unittest.mock import patch

import pytest

from chap_core.cli_endpoints._common import resolve_csv_path


def test_resolve_csv_path_local_path():
    path, geojson = resolve_csv_path("/some/local/file.csv")
    assert path == Path("/some/local/file.csv")
    assert geojson is None


def test_resolve_csv_path_url(tmp_path, caplog):
    csv_file = tmp_path / "data.csv"
    csv_file.write_text("a,b\n1,2\n")

    with patch("pooch.retrieve") as mock_retrieve:
        mock_retrieve.side_effect = lambda url, **kwargs: (
            str(csv_file) if ".csv" in url else (_ for _ in ()).throw(Exception("not found"))
        )
        path, geojson = resolve_csv_path("https://example.com/data.csv")

    assert path == csv_file
    assert geojson is None
    assert mock_retrieve.call_count == 2
    assert "No locations file found" in caplog.text


def test_resolve_csv_path_url_with_geojson(tmp_path):
    csv_file = tmp_path / "data.csv"
    csv_file.write_text("a,b\n1,2\n")
    geojson_file = tmp_path / "data.geojson"
    geojson_file.write_text('{"type": "FeatureCollection", "features": []}')

    def mock_retrieve(url, **kwargs):
        if url.endswith(".csv"):
            return str(csv_file)
        if url.endswith(".geojson"):
            return str(geojson_file)
        raise Exception("not found")

    with patch("pooch.retrieve", side_effect=mock_retrieve):
        path, geojson = resolve_csv_path("https://example.com/data.csv")

    assert path == csv_file
    assert geojson == geojson_file


def test_resolve_csv_path_parquet_url_keeps_the_query_for_locations(tmp_path):
    observations = tmp_path / "observations.parquet"
    observations.write_bytes(b"PAR1")
    locations = tmp_path / "locations.parquet"
    locations.write_bytes(b"PAR1")
    requested = []

    def mock_retrieve(url, **kwargs):
        requested.append(url)
        return str(observations if "observations" in url else locations)

    with patch("pooch.retrieve", side_effect=mock_retrieve):
        path, found = resolve_csv_path("https://example.com/d/observations.parquet?token=abc")

    assert (path, found) == (observations, locations)
    assert requested[1] == "https://example.com/d/locations.parquet?token=abc"


def test_resolve_csv_path_url_without_finding_locations(tmp_path, caplog):
    csv_file = tmp_path / "data.csv"
    csv_file.write_text("a,b\n1,2\n")

    with patch("pooch.retrieve", return_value=str(csv_file)) as mock_retrieve:
        path, geojson = resolve_csv_path("https://example.com/data.csv", find_locations=False)

    assert (path, geojson) == (csv_file, None)
    assert mock_retrieve.call_count == 1
    assert "No locations file found" not in caplog.text

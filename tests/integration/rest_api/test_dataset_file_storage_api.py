"""chap-test-data uploads stored as files, followed from the upload to the folder on disk and back out of the API.

Each dataset is uploaded with ``POST /v1/crud/datasets/files`` and its import job run in this
process. The folder it lands in is checked against the uploaded files, and every dataset endpoint
is compared with the same upload stored as rows and moved to files, as at an upgrade.
"""

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from sqlmodel import Session, select

from chap_core.database.database import SessionWrapper
from chap_core.database.dataset_tables import DataSet, DataSource, Observation
from chap_core.file_io.dataset_files import read_metadata
from chap_core.rest_api.job_registry import job_name_for, json_args, json_kwargs, resolve_job
from chap_core.rest_api.v1.routers import analytics
from tests.dataset_rows import move_all
from tests.integration.rest_api.db_endpoint_helpers import client

SAMPLES = Path(__file__).parents[3] / "example_data" / "chap_test_data"
DATASETS = ["01-small-monthly", "07-masked-ranges"]


class InProcessWorker:
    """Runs a queued import job at once, in this process, the way the Celery worker runs it."""

    def __init__(self, engine):
        self.engine = engine
        self.results: list = []

    def queue_db(self, func, *args, **kwargs):
        # Through the JSON the broker carries, so the job gets what a real worker gets.
        kwargs = {key: value for key, value in json_kwargs(kwargs).items() if not key.startswith("__")}
        func, args, kwargs = resolve_job(job_name_for(func), json.loads(json.dumps(json_args(args))), kwargs)
        with SessionWrapper(self.engine) as session:
            self.results.append(func(*args, **kwargs | {"session": session}))

        class Job:
            id = f"job-{len(self.results)}"

        return Job()


@pytest.fixture
def import_worker(clean_engine, dependency_overrides, monkeypatch):
    worker = InProcessWorker(clean_engine)
    monkeypatch.setattr(analytics, "worker", worker)
    return worker


def _upload(worker, name: str) -> int:
    folder = SAMPLES / name
    files = {
        part: (f"{part}.parquet", (folder / f"{part}.parquet").read_bytes(), "application/vnd.apache.parquet")
        for part in ("observations", "locations")
    }
    response = client.post("/v1/crud/datasets/files", files=files)
    assert response.status_code == 200, response.text
    expected = json.loads((folder / "expected.json").read_text())
    assert response.json()["importedCount"] == expected["importedCount"]
    assert response.json()["rejected"] == []
    return worker.results[-1]


def _frame(path_or_buffer) -> pd.DataFrame:
    frame = pq.read_table(path_or_buffer).to_pandas()
    return frame.sort_values(["location", "time_period"]).reset_index(drop=True)


@pytest.mark.parametrize("name", DATASETS)
def test_an_upload_lands_in_its_own_folder_as_uploaded(import_worker, clean_engine, dataset_file_storage, name):
    dataset_id = _upload(import_worker, name)
    expected = json.loads((SAMPLES / name / "expected.json").read_text())
    with Session(clean_engine) as session:
        dataset = session.get(DataSet, dataset_id)
        assert dataset is not None and dataset.storage_path is not None
        assert session.exec(select(Observation).where(Observation.dataset_id == dataset_id)).first() is None
    folder = dataset_file_storage / dataset.storage_path
    assert folder.parent == dataset_file_storage / "datasets"
    assert sorted(path.name for path in folder.iterdir()) == [
        "locations.parquet",
        "manifest.json",
        "observations.parquet",
    ]
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["name"] == name
    assert manifest["files"]["observations.parquet"]["rows"] == expected["rows"]

    uploaded = _frame(SAMPLES / name / "observations.parquet")
    stored = _frame(folder / "observations.parquet")
    uploaded_metadata = read_metadata(pq.read_schema(SAMPLES / name / "observations.parquet").metadata)
    for masked in uploaded_metadata.dataset.masked_ranges:
        inside = uploaded["time_period"].between(masked.start, masked.end)
        assert inside.any()
        uploaded.loc[inside, "disease_cases"] = np.nan
    pd.testing.assert_frame_equal(stored, uploaded[stored.columns], check_dtype=False)
    stored_metadata = read_metadata(pq.read_schema(folder / "observations.parquet").metadata)
    assert stored_metadata == uploaded_metadata
    assert stored_metadata.provenance["license"] == "CC0-1.0"
    stored_locations = pq.read_table(folder / "locations.parquet").column("location").to_pylist()
    assert sorted(stored_locations) == sorted(set(uploaded["location"]))


def _zip_frames(content: bytes) -> dict[str, pd.DataFrame]:
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        return {
            name: pq.read_table(io.BytesIO(archive.read(name))).to_pandas().drop(columns="geometry", errors="ignore")
            for name in archive.namelist()
        }


ENDPOINTS = [
    "/v1/crud/datasets/{id}",
    "/v1/crud/datasets/{id}/df",
    "/v1/crud/datasets/{id}/csv",
    "/v1/crud/datasets/{id}/files",
    "/v1/analytics/actual-cases/{id}?isDatasetId=true",
    "/v1/analytics/actual-cases/{id}?isDatasetId=true&orgUnits=adm0",
    "/v1/analytics/actual-cases/{id}?isDatasetId=true&startPeriod=201705&endPeriod=201804",
]


@pytest.mark.parametrize("name", DATASETS)
def test_the_api_answers_the_same_for_an_upload_moved_from_rows(import_worker, clean_engine, moved_from_rows, name):
    with Session(clean_engine) as session:
        moved_id = moved_from_rows(session, _upload(import_worker, name))
    files_id = _upload(import_worker, name)

    expected = json.loads((SAMPLES / name / "expected.json").read_text())
    dataset = client.get(f"/v1/crud/datasets/{files_id}").json()
    assert dataset["provenance"] == {"from": "chap-test-data", "license": "CC0-1.0", "note": "synthetic"}
    assert len(dataset["observations"]) == expected["values"]
    assert len(dataset["orgUnits"]) == expected["importedCount"]

    for path in ENDPOINTS:
        moved = client.get(path.format(id=moved_id))
        from_files = client.get(path.format(id=files_id))
        assert moved.status_code == from_files.status_code == 200, path
        if path.endswith("/files"):
            moved_frames, files_frames = _zip_frames(moved.content), _zip_frames(from_files.content)
            assert moved_frames.keys() == files_frames.keys()
            for member in moved_frames:
                pd.testing.assert_frame_equal(files_frames[member], moved_frames[member])
        elif path.endswith("/csv"):
            assert from_files.text == moved.text, path
        else:
            body_moved, body_files = moved.json(), from_files.json()
            if isinstance(body_moved, dict):
                # Observation rows have no place for the provenance.
                for key in ("id", "created", "provenance"):
                    body_moved.pop(key, None)
                    body_files.pop(key, None)
            assert body_files == body_moved, path


def test_a_dataset_without_observations_downloads_as_files(clean_engine, dependency_overrides):
    with Session(clean_engine) as session:
        dataset = DataSet(name="empty", covariates=["disease_cases"])
        session.add(dataset)
        session.commit()
        move_all(session)
        dataset_id = dataset.id

    response = client.get(f"/v1/crud/datasets/{dataset_id}/files")

    assert response.status_code == 200, response.text
    observations = _zip_frames(response.content)["observations.parquet"]
    assert observations.empty
    assert list(observations.columns) == ["location", "time_period", "disease_cases"]


def test_the_download_holds_the_settings_and_the_data_sources(import_worker, clean_engine):
    dataset_id = _upload(import_worker, "07-masked-ranges")
    _set_data_sources(clean_engine, dataset_id, [DataSource(covariate="rainfall", data_element_id="de_rain")])

    response = client.get(f"/v1/crud/datasets/{dataset_id}/files")

    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        schema = pq.read_schema(io.BytesIO(archive.read("observations.parquet")))
    metadata = read_metadata(schema.metadata)
    uploaded = read_metadata(pq.read_schema(SAMPLES / "07-masked-ranges" / "observations.parquet").metadata)
    assert uploaded.dataset.masked_ranges
    assert metadata.dataset == uploaded.dataset
    assert metadata.provenance == uploaded.provenance
    # The dataset's row decides the data sources; the other column details are only in the file.
    elements = {name: column.dhis2_data_element for name, column in metadata.columns.items()}
    assert elements == {"disease_cases": None, "population": None, "rainfall": "de_rain", "mean_temperature": None}
    assert metadata.columns["rainfall"].unit == "mm"
    assert metadata.columns["rainfall"].source == "ERA5-Land"


def _set_data_sources(engine, dataset_id: int, data_sources: list[DataSource]) -> None:
    """Change the data sources on the row only, so the stored file lacks them like one from an older version."""
    with Session(engine) as session:
        dataset = session.get(DataSet, dataset_id)
        assert dataset is not None
        dataset.data_sources = data_sources
        session.add(dataset)
        session.commit()


@pytest.mark.parametrize("name", DATASETS)
def test_the_download_holds_the_stored_files_byte_for_byte(import_worker, clean_engine, dataset_file_storage, name):
    dataset_id = _upload(import_worker, name)
    with Session(clean_engine) as session:
        dataset = session.get(DataSet, dataset_id)
        assert dataset is not None and dataset.storage_path is not None
        folder = dataset_file_storage / dataset.storage_path

    response = client.get(f"/v1/crud/datasets/{dataset_id}/files")

    assert response.headers["etag"] == f'W/"{dataset.sha256}"'
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert sorted(archive.namelist()) == ["locations.parquet", "observations.parquet"]
        for member in archive.namelist():
            assert archive.read(member) == (folder / member).read_bytes()


@pytest.mark.parametrize("outdated", [False, True])
def test_a_download_the_client_already_has_answers_304(import_worker, clean_engine, outdated):
    dataset_id = _upload(import_worker, DATASETS[0])
    if outdated:
        _set_data_sources(clean_engine, dataset_id, [DataSource(covariate="rainfall", data_element_id="de_rain")])
    path = f"/v1/crud/datasets/{dataset_id}/files"
    etag = client.get(path).headers["etag"]

    for header in (etag, etag.removeprefix("W/"), f'"other", {etag}', "*"):
        response = client.get(path, headers={"If-None-Match": header})
        assert response.status_code == 304, header
        assert response.content == b""
        assert response.headers["etag"] == etag
    assert client.get(path, headers={"If-None-Match": '"other"'}).status_code == 200


def test_the_etag_changes_with_the_settings_in_the_download(import_worker, clean_engine):
    dataset_id = _upload(import_worker, DATASETS[0])
    path = f"/v1/crud/datasets/{dataset_id}/files"
    etags = [client.get(path).headers["etag"]]
    for element in ("de_rain", "de_rain_2"):
        _set_data_sources(clean_engine, dataset_id, [DataSource(covariate="rainfall", data_element_id=element)])
        response = client.get(path, headers={"If-None-Match": etags[-1]})
        assert response.status_code == 200
        etags.append(response.headers["etag"])

    assert len(set(etags)) == 3


def test_the_download_answers_410_when_the_locations_file_is_missing(import_worker, clean_engine, dataset_file_storage):
    dataset_id = _upload(import_worker, DATASETS[0])
    with Session(clean_engine) as session:
        dataset = session.get(DataSet, dataset_id)
        assert dataset is not None and dataset.storage_path is not None
        (dataset_file_storage / dataset.storage_path / "locations.parquet").unlink()

    response = client.get(f"/v1/crud/datasets/{dataset_id}/files")

    assert response.status_code == 410, response.text

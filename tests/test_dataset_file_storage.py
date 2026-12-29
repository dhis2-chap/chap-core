"""Datasets stored as Parquet files instead of observation rows (CLIM-2153)."""

import datetime
import json
import os
import time

import geopandas as gpd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from chap_core.database import dataset_store
from chap_core.database.database import check_dataset_folders
from chap_core.database.dataset_manager import DataSetFilesMissingError, DataSetManager, DataSetWithoutFilesError
from chap_core.database.dataset_tables import DataSet, DataSetCreateInfo, Observation
from chap_core.file_io.dataset_files import SPEC_VERSION
from chap_core.rest_api.app import app
from chap_core.rest_api.v1.routers.dependencies import get_session
from tests.dataset_rows import move_all


def _save(engine, data, name):
    with Session(engine) as session:
        return DataSetManager(session).save_dataset(DataSetCreateInfo(name=name), data, None)


def _storage_path(manager, dataset_id) -> str:
    dataset = manager.find_by_id(dataset_id)
    assert dataset is not None and dataset.storage_path is not None
    return dataset.storage_path


def _reads(manager, dataset_id):
    """Every read DataSetManager offers, with filters, for comparing the two storage modes."""
    periods = sorted({obs.period for obs in manager.observations(dataset_id)})
    org_unit = manager.observations(dataset_id)[0].org_unit
    return {
        "observations": manager.observations(dataset_id),
        "observations filtered": manager.observations(
            dataset_id, periods=periods[1:3], org_units=[org_unit], feature_names=["population"]
        ),
        "feature values": manager.feature_values(dataset_id, "disease_cases"),
        "feature values in range": manager.feature_values(
            dataset_id, "disease_cases", org_units=[org_unit], start_period=periods[2], end_period=periods[5]
        ),
        "summed": manager.summed_feature_values(dataset_id, "disease_cases"),
        "summed in range": manager.summed_feature_values(
            dataset_id, "disease_cases", start_period=periods[2], end_period=periods[5]
        ),
        "any period": manager.any_period(dataset_id),
        "missing": manager.missing_value_counts(dataset_id),
        "dataset": manager.to_dataset(dataset_id).to_pandas().to_dict("list"),
        "dataset filtered": manager.to_dataset(
            dataset_id, period_range=(periods[2], periods[5]), org_units=[org_unit], feature_names=["disease_cases"]
        )
        .to_pandas()
        .to_dict("list"),
    }


def _comparable(value):
    """NaN never equals NaN, so compare through JSON, where both become null."""

    def encode(obj):
        return obj.model_dump() if hasattr(obj, "model_dump") else str(obj)

    return json.loads(json.dumps(value, default=encode, allow_nan=True).replace("NaN", "null"))


def test_a_dataset_moved_from_rows_reads_the_same_as_one_saved_as_files(
    engine, health_population_data, moved_from_rows
):
    files_id = _save(engine, health_population_data, "files")
    with Session(engine) as session:
        moved_id = moved_from_rows(session, _save(engine, health_population_data, "moved"))
        manager = DataSetManager(session)
        moved, from_files = _reads(manager, moved_id), _reads(manager, files_id)
    for name in moved:
        assert _comparable(from_files[name]) == _comparable(moved[name]), name


@pytest.mark.parametrize("moved", [False, True])
@pytest.mark.parametrize("feature_names", [[], ["not_a_feature"]])
def test_no_known_feature_asked_for_is_an_error(engine, health_population_data, moved_from_rows, moved, feature_names):
    dataset_id = _save(engine, health_population_data, "dataset")
    with Session(engine) as session:
        if moved:
            moved_from_rows(session, dataset_id)
        with pytest.raises(ValueError, match="No observations"):
            DataSetManager(session).to_dataset(dataset_id, feature_names=feature_names)


def test_a_dataset_stored_as_files_has_a_folder_and_no_rows(engine, health_population_data, dataset_file_storage):
    dataset_id = _save(engine, health_population_data, "files")
    with Session(engine) as session:
        dataset = session.get(DataSet, dataset_id)
        assert dataset is not None and dataset.storage_path is not None
        assert session.exec(select(Observation).where(Observation.dataset_id == dataset_id)).first() is None
    assert dataset.storage_path.startswith("datasets/")
    assert dataset.spec_version == SPEC_VERSION
    folder = dataset_file_storage / dataset.storage_path
    assert sorted(path.name for path in folder.iterdir()) == [
        "locations.parquet",
        "manifest.json",
        "observations.parquet",
    ]
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["name"] == "files"
    assert manifest["files"]["observations.parquet"]["sha256"] == dataset.sha256
    rows = sum(len(data.time_period) for data in health_population_data.values())
    assert manifest["files"]["observations.parquet"]["rows"] == rows
    assert datetime.datetime.fromisoformat(manifest["created"]).utcoffset() == datetime.timedelta(0)


@pytest.mark.parametrize("moved", [False, True])
@pytest.mark.parametrize("only_the_empty_parent", [False, True])
def test_locations_with_properties_of_mixed_types_are_stored(
    engine, health_population_data, mixed_location_properties, moved, only_the_empty_parent
):
    """GeoJSON properties can hold any JSON, and one odd location must not stop an import or the whole move."""
    geojson, expected = mixed_location_properties
    if only_the_empty_parent:  # with no other parent, an empty object has no Parquet type at all
        features = json.loads(geojson)["features"][2:3]
        geojson, expected = json.dumps({"type": "FeatureCollection", "features": features}), expected[2:3]
    with Session(engine) as session:
        manager = DataSetManager(session)
        if moved:
            row = DataSet(
                name="old",
                covariates=["disease_cases"],
                geojson=geojson,
                observations=[Observation(org_unit="loc0", period="202401", feature_name="disease_cases", value=1.0)],
            )
            session.add(row)
            session.commit()
            dataset_id = row.id
            assert move_all(session) == 1
        else:
            dataset_id = manager.save_dataset(DataSetCreateInfo(name="new"), health_population_data, geojson)
        path = dataset_store.folder_of(_storage_path(manager, dataset_id)) / "locations.parquet"
        stored = manager.find_by_id(dataset_id)
        assert stored is not None and stored.geojson is not None
        assert (
            json.loads(stored.geojson)["features"][0]["properties"] == json.loads(geojson)["features"][0]["properties"]
        )

    table = pq.read_table(path)
    rows = table.select(["name", "parent", "level"]).to_pylist()
    assert [tuple(row.values()) for row in rows] == expected
    assert [table.schema.field(name).type for name in ("location", "name", "parent", "level")] == [
        pa.string(),
        pa.string(),
        pa.string(),
        pa.int64(),
    ]
    assert len(gpd.read_parquet(path)) == len(expected)


def test_a_failure_before_the_commit_leaves_no_folder(
    engine, health_population_data, dataset_file_storage, monkeypatch
):
    def fail(_):
        raise RuntimeError("bad row")

    with Session(engine) as session:
        monkeypatch.setattr(session, "add", fail)
        with pytest.raises(RuntimeError):
            DataSetManager(session).save_dataset(DataSetCreateInfo(name="files"), health_population_data, None)
    assert list((dataset_file_storage / "datasets").iterdir()) == []


def test_a_commit_that_fails_after_storing_the_row_keeps_its_folder(
    engine, health_population_data, dataset_file_storage, monkeypatch
):
    """The connection can drop after Postgres has committed, so a failed commit must not remove the files."""
    with Session(engine) as session:
        commit = session.commit

        def commit_then_fail():
            commit()
            raise RuntimeError("connection lost")

        monkeypatch.setattr(session, "commit", commit_then_fail)
        with pytest.raises(RuntimeError):
            DataSetManager(session).save_dataset(DataSetCreateInfo(name="files"), health_population_data, None)
    with Session(engine) as session:
        dataset = session.exec(select(DataSet).where(DataSet.name == "files")).one()
        assert dataset.storage_path is not None
        assert dataset_store.folder_of(dataset.storage_path).is_dir()


def test_deleting_a_dataset_removes_its_folder(engine, health_population_data, dataset_file_storage):
    dataset_id = _save(engine, health_population_data, "files")
    with Session(engine) as session:
        manager = DataSetManager(session)
        folder = dataset_store.folder_of(_storage_path(manager, dataset_id))
        manager.delete_by_id(dataset_id)
    assert not folder.exists()


def test_a_dataset_with_a_bad_storage_path_is_still_deleted(engine, health_population_data, caplog):
    dataset_id = _save(engine, health_population_data, "files")
    with Session(engine) as session:
        dataset = session.get(DataSet, dataset_id)
        assert dataset is not None
        dataset.storage_path = "../outside"
        session.commit()
        DataSetManager(session).delete_by_id(dataset_id)
        assert session.get(DataSet, dataset_id) is None
    assert "its storage path '../outside' is not one Chap removes" in caplog.text


def test_orphan_folders_are_reported_once_old_and_never_removed(engine, health_population_data, dataset_file_storage):
    kept_id = _save(engine, health_population_data, "kept")
    datasets = dataset_file_storage / "datasets"
    old_orphan, new_orphan = datasets / "old", datasets / ".tmp-new"
    old_orphan.mkdir()
    new_orphan.mkdir()
    an_hour_ago = time.time() - dataset_store.ORPHAN_AGE_SECONDS - 1
    os.utime(old_orphan, (an_hour_ago, an_hour_ago))
    with Session(engine) as session:
        manager = DataSetManager(session)
        kept = dataset_store.folder_of(_storage_path(manager, kept_id))
        os.utime(kept, (an_hour_ago, an_hour_ago))
        assert manager.orphan_dataset_folders() == [old_orphan]
    assert old_orphan.exists()
    assert kept.exists()
    assert new_orphan.exists()


def test_a_row_with_a_bad_storage_path_does_not_stop_the_orphan_report(
    engine, health_population_data, dataset_file_storage
):
    bad_id = _save(engine, health_population_data, "bad")
    with Session(engine) as session:
        dataset = session.get(DataSet, bad_id)
        assert dataset is not None
        folder = dataset_store.folder_of(_storage_path(DataSetManager(session), bad_id))
        dataset.storage_path = "s3://bucket/key"
        session.commit()
        an_hour_ago = time.time() - dataset_store.ORPHAN_AGE_SECONDS - 1
        os.utime(folder, (an_hour_ago, an_hour_ago))
        assert DataSetManager(session).orphan_dataset_folders() == [folder]


@pytest.mark.parametrize(
    "storage_path", ["datasets/../secrets", "/etc", "other/key", "datasets", "datasets/a/b", "s3://bucket/key"]
)
def test_a_storage_path_outside_the_datasets_folder_is_refused(dataset_file_storage, storage_path):
    with pytest.raises(ValueError):
        dataset_store.folder_of(storage_path)


@pytest.mark.parametrize(
    "path",
    [
        "/v1/crud/datasets/{id}",
        "/v1/crud/datasets/{id}/df",
        "/v1/crud/datasets/{id}/csv",
        "/v1/analytics/actual-cases/{id}?isDatasetId=true",
        "/v1/analytics/actual-cases/{id}?isDatasetId=true&orgUnits=adm0",
    ],
)
def test_dataset_endpoints_answer_the_same_for_a_moved_dataset(
    file_engine, health_population_data, moved_from_rows, path
):
    with Session(file_engine) as session:
        moved_id = moved_from_rows(session, _save(file_engine, health_population_data, "same"))
    files_id = _save(file_engine, health_population_data, "same")

    def get_test_session():
        with Session(file_engine) as session:
            yield session

    app.dependency_overrides[get_session] = get_test_session
    try:
        client = TestClient(app)
        moved = client.get(path.format(id=moved_id))
        from_files = client.get(path.format(id=files_id))
    finally:
        app.dependency_overrides.clear()
    assert moved.status_code == from_files.status_code == 200
    if path.endswith("/csv"):
        assert from_files.text == moved.text
        return
    body_moved, body_files = moved.json(), from_files.json()
    if isinstance(body_moved, dict):
        for key in ("id", "created"):
            body_moved.pop(key, None)
            body_files.pop(key, None)
    assert body_files == body_moved


def test_reading_a_dataset_whose_folder_is_missing_names_the_dataset(engine, health_population_data):
    dataset_id = _save(engine, health_population_data, "lost")
    with Session(engine) as session:
        manager = DataSetManager(session)
        storage_path = _storage_path(manager, dataset_id)
        dataset_store.remove_dataset_folder(storage_path)
        for read in (manager.observations, manager.to_dataset, manager.missing_value_counts):
            with pytest.raises(DataSetFilesMissingError, match=f"files of dataset {dataset_id} are missing") as error:
                read(dataset_id)
            assert error.value.storage_path == storage_path


def _get(engine, path):
    def get_test_session():
        with Session(engine) as session:
            yield session

    app.dependency_overrides[get_session] = get_test_session
    try:
        return TestClient(app).get(path)
    finally:
        app.dependency_overrides.clear()


DATASET_READ_PATHS = [
    "/v1/crud/datasets/{id}",
    "/v1/crud/datasets/{id}/df",
    "/v1/crud/datasets/{id}/csv",
    "/v1/crud/datasets/{id}/files",
    "/v1/analytics/actual-cases/{id}?isDatasetId=true",
]


@pytest.mark.parametrize("path", DATASET_READ_PATHS)
def test_dataset_endpoints_answer_410_when_the_folder_is_missing(file_engine, health_population_data, path):
    dataset_id = _save(file_engine, health_population_data, "lost")
    with Session(file_engine) as session:
        dataset_store.remove_dataset_folder(_storage_path(DataSetManager(session), dataset_id))

    response = _get(file_engine, path.format(id=dataset_id))

    assert response.status_code == 410, response.text
    assert response.json()["detail"].startswith(f"The files of dataset {dataset_id} are missing on the server.")


@pytest.mark.parametrize("path", DATASET_READ_PATHS)
def test_dataset_endpoints_answer_410_for_a_dataset_an_older_worker_saved(
    file_engine, health_population_data, move_to_rows, path
):
    dataset_id = _save(file_engine, health_population_data, "late")
    with Session(file_engine) as session:
        move_to_rows(session, dataset_id)

    response = _get(file_engine, path.format(id=dataset_id))

    assert response.status_code == 410, response.text
    detail = response.json()["detail"]
    assert detail.startswith(f"Dataset {dataset_id} has no files")
    assert detail.endswith("Import it again and delete this one.")


def test_the_write_check_creates_the_datasets_folder_and_leaves_it_empty(dataset_file_storage):
    dataset_store.check_writable()
    assert list((dataset_file_storage / "datasets").iterdir()) == []


def test_the_write_check_fails_when_the_datasets_folder_cannot_be_written(dataset_file_storage, monkeypatch):
    not_a_folder = dataset_file_storage.parent / "a-file"
    not_a_folder.write_text("")
    monkeypatch.setenv("CHAP_DATA", str(not_a_folder))
    with pytest.raises(OSError, match="cannot write"):
        dataset_store.check_writable()


def test_startup_logs_a_dataset_whose_folder_is_missing(engine, health_population_data, caplog):
    kept_id = _save(engine, health_population_data, "kept")
    lost_id = _save(engine, health_population_data, "lost")
    with Session(engine) as session:
        manager = DataSetManager(session)
        lost = _storage_path(manager, lost_id)
        dataset_store.remove_dataset_folder(lost)
        with caplog.at_level("ERROR"):
            check_dataset_folders(manager)
        assert dataset_store.missing_folders(manager.stored_paths()) == [lost]
        assert _storage_path(manager, kept_id) not in caplog.text
    assert "1 of 2 stored datasets have no folder" in caplog.text
    assert lost in caplog.text


def test_startup_logs_a_dataset_an_older_worker_saved_after_the_move(
    engine, health_population_data, move_to_rows, caplog
):
    kept_id = _save(engine, health_population_data, "kept")
    late_id = _save(engine, health_population_data, "late")
    with Session(engine) as session:
        manager = DataSetManager(session)
        with caplog.at_level("ERROR"):
            check_dataset_folders(manager)
        assert not caplog.records
        move_to_rows(session, late_id)

        with caplog.at_level("ERROR"):
            check_dataset_folders(manager)

        assert manager.datasets_without_files() == [late_id]
        assert f"1 dataset(s) have no files and cannot be read: {late_id}." in caplog.text
        with pytest.raises(DataSetWithoutFilesError, match=f"Dataset {late_id} has no files.*Import it again"):
            manager.observations(late_id)
        assert manager.observations(kept_id)


def test_startup_refuses_when_no_dataset_has_its_folder(engine, health_population_data, monkeypatch, tmp_path):
    _save(engine, health_population_data, "elsewhere")
    monkeypatch.setenv("CHAP_DATA", str(tmp_path / "another-data-directory"))
    with Session(engine) as session:
        with pytest.raises(RuntimeError, match="CHAP_DATA"):
            check_dataset_folders(DataSetManager(session))


def test_startup_accepts_a_database_with_no_stored_datasets(engine):
    with Session(engine) as session:
        check_dataset_folders(DataSetManager(session))

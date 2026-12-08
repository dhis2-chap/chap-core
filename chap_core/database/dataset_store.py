"""Datasets stored as files, one folder per dataset under ``<data directory>/datasets/`` (CLIM-2153).

A folder holds ``observations.parquet`` and ``locations.parquet`` in the format of
``docs/webapi/dataset-files.md``, and ``manifest.json``, which describes the folder without the
database: format version, the hash and row count of each file, the dataset's name and when it
was written.

The dataset row points at its folder with ``storage_uri``: ``file:`` and the folder relative to
the data directory, never an absolute path, so the store moves with the ``CHAP_DATA`` setting.
A folder is written under a temporary name and renamed when complete, and the row is committed
after that, so a dataset never points at a half-written folder.
"""

import datetime
import hashlib
import json
import logging
import shutil
import time
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

from chap_core.api_types import FeatureCollectionModel
from chap_core.file_io.dataset_files import (
    SPEC_VERSION,
    DatasetFileMetadata,
    DatasetInfo,
    write_dataset_files,
)
from chap_core.settings import get_settings
from chap_core.spatio_temporal_data.temporal_dataclass import DataSet as _DataSet

logger = logging.getLogger(__name__)

DATASETS_FOLDER = "datasets"
URI_SCHEME = "file:"
OBSERVATIONS_FILE = "observations.parquet"
LOCATIONS_FILE = "locations.parquet"
MANIFEST_FILE = "manifest.json"
TEMPORARY_PREFIX = ".tmp-"
# A folder no dataset row points at is reported only once it is this old, so an import that has
# written its folder but not yet committed its row is not reported.
ORPHAN_AGE_SECONDS = 60 * 60


@dataclass(frozen=True)
class StoredFiles:
    """Where a written dataset folder is, as recorded on the dataset row."""

    storage_uri: str
    sha256: str
    spec_version: str


def data_dir() -> Path:
    """The data directory every ``storage_uri`` is relative to."""
    return get_settings().data


def datasets_dir() -> Path:
    """The folder that holds one folder per stored dataset."""
    return data_dir() / DATASETS_FOLDER


def folder_of(storage_uri: str) -> Path:
    """The dataset folder a ``storage_uri`` points at.

    Raises:
        ValueError: the URI is not a ``file:`` URI of a folder in the datasets folder.
    """
    if not storage_uri.startswith(URI_SCHEME):
        raise ValueError(f"Unsupported dataset storage URI {storage_uri!r}")
    folder = (data_dir() / storage_uri.removeprefix(URI_SCHEME)).resolve()
    if folder.parent != datasets_dir().resolve():
        raise ValueError(f"Dataset storage URI {storage_uri!r} is outside the datasets folder")
    return folder


def observations_file(storage_uri: str) -> Path:
    """The observations file of a stored dataset."""
    return folder_of(storage_uri) / OBSERVATIONS_FILE


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_dataset_folder(dataset: _DataSet, polygons: FeatureCollectionModel | None, info: DatasetInfo) -> StoredFiles:
    """Write a dataset's files into a new folder and return what its row records.

    The files are written under a temporary name and the folder renamed once they are complete.
    """
    root = datasets_dir()
    root.mkdir(parents=True, exist_ok=True)
    key = uuid.uuid4().hex
    temporary = root / f"{TEMPORARY_PREFIX}{key}"
    try:
        paths = write_dataset_files(dataset, temporary, DatasetFileMetadata(dataset=info), polygons=polygons)
        files = {path.name: {"sha256": _sha256(path), "rows": pq.ParquetFile(path).metadata.num_rows} for path in paths}
        manifest = {
            "spec_version": SPEC_VERSION,
            "name": info.name,
            # With its offset, as the API writes times, so a reader never has to guess the zone.
            "created": datetime.datetime.now(datetime.UTC).isoformat(),
            "files": files,
        }
        (temporary / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2))
        temporary.rename(root / key)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return StoredFiles(
        storage_uri=f"{URI_SCHEME}{DATASETS_FOLDER}/{key}",
        sha256=files[OBSERVATIONS_FILE]["sha256"],
        spec_version=SPEC_VERSION,
    )


def remove_dataset_folder(storage_uri: str) -> None:
    """Remove a stored dataset's folder. A folder that is already gone is not an error."""
    shutil.rmtree(folder_of(storage_uri), ignore_errors=True)


def orphan_folders(storage_uris: Iterable[str], min_age_seconds: float = ORPHAN_AGE_SECONDS) -> list[Path]:
    """Folders in the datasets folder that no dataset row points at, oldest first. Nothing is removed.

    Such a folder can be left by a process that stopped between writing its files and committing
    its row, or by a delete that could not remove the files. It can also mean the database is not
    the one these files belong to (a wrong database URL, a restored backup), so these folders are
    never removed automatically. Folders younger than ``min_age_seconds`` are left out, so an
    import that is about to commit its row is not reported. A row whose ``storage_uri`` is not a
    folder in the datasets folder is logged and skipped, so a bad row does not stop the report.
    """
    root = datasets_dir()
    if not root.is_dir():
        return []
    claimed = set()
    for uri in storage_uris:
        try:
            claimed.add(folder_of(uri).name)
        except ValueError:
            logger.warning("A dataset row has storage URI %r, which is not a folder in %s", uri, root)
    cutoff = time.time() - min_age_seconds
    unclaimed = [
        folder
        for folder in root.iterdir()
        if folder.is_dir() and folder.name not in claimed and folder.stat().st_mtime <= cutoff
    ]
    return sorted(unclaimed, key=lambda folder: folder.stat().st_mtime)

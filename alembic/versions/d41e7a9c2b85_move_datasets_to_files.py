"""move_datasets_to_files

Move every dataset stored as observation rows over to Parquet files (CLIM-2155).

Each dataset keeps its row and its id, so backtests, predictions and prediction setups keep
pointing at it; only `storage_path`, `sha256` and `spec_version` are filled in, and its observation
rows are deleted. The rows are turned straight into the wide observations file, without the checks
an import runs, so a dataset that reads today moves as it is. A value stored twice for the same
location, period and feature keeps the one stored last, and a row without a location, period or
feature, which no read can show, is dropped; both are logged.

Every dataset's folder is written and checked before the database is changed. If any dataset
fails, every reason is logged, the folders are removed and the database is left as it was, so
starting again retries them all. The rows are then pointed at their folders and the observation
rows deleted in the migration's transaction. On Postgres, the table is then truncated once empty,
so the database gives back the rows' space, indexes included, at the upgrade rather than at the
next vacuum. The written folders are listed in the Alembic config's `attributes[WRITTEN_FOLDERS]`,
so a caller whose commit then fails can remove them. The downgrade refuses while any dataset is
stored as files: going back to an older version means restoring a backup.

This revision writes file format version 1 with its own copy of the writer, into
`<CHAP_DATA>/datasets` on disk, and reads the tables through plain SQL, so later changes to Chap's
models and storage code cannot change what it does. Keep it that way: installs of any older version
upgrade through it.

The rows are read in chunks with the text columns dictionary-encoded, so a dataset of ten million
values needs a few hundred MB rather than several GB.

Revision ID: d41e7a9c2b85
Revises: b197b5ecfd4a
Create Date: 2026-12-09

"""

import datetime
import hashlib
import json
import logging
import math
import shutil
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import sqlalchemy as sa
from shapely.geometry import shape

from alembic import context, op
from chap_core.settings import get_settings

revision: str = "d41e7a9c2b85"
down_revision: str | Sequence[str] | None = "b197b5ecfd4a"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# A child of the alembic logger, so the alembic command shows its progress too.
logger = logging.getLogger("alembic.dataset_move")

SPEC_VERSION = "1"
DATASETS_FOLDER = "datasets"
KEY = ["location", "time_period", "feature_name"]
CHUNK_ROWS = 100_000
LOCATION_PROPERTIES = ("name", "parent", "level")
# Stored GeoJSON can hold any JSON in these, and mix types between locations, which Parquet columns cannot.
LOCATION_TYPES = {"location": pa.string(), "name": pa.string(), "parent": pa.string(), "level": pa.int64()}
# The Alembic config attribute listing the storage paths of the folders the move wrote, for a caller whose
# commit fails to remove.
WRITTEN_FOLDERS = "chap.dataset_move.written_folders"

dataset_table = sa.table(
    "dataset",
    sa.column("id", sa.Integer),
    sa.column("name", sa.String),
    sa.column("covariates", sa.JSON),
    sa.column("geojson", sa.String),
    sa.column("target_column", sa.String),
    sa.column("masked_ranges", sa.JSON),
    sa.column("data_sources", sa.JSON),
    sa.column("storage_path", sa.String),
    sa.column("sha256", sa.String),
    sa.column("spec_version", sa.String),
)
observation_table = sa.table(
    "observation",
    sa.column("id", sa.Integer),
    sa.column("dataset_id", sa.Integer),
    sa.column("org_unit", sa.String),
    sa.column("period", sa.String),
    sa.column("feature_name", sa.String),
    sa.column("value", sa.Float),
)


class DatasetMoveError(RuntimeError):
    """One or more datasets could not be moved to files."""


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("Moving datasets to files needs a live database; it cannot be written as SQL")
    move_all(op.get_bind(), context.config.attributes.setdefault(WRITTEN_FOLDERS, []))


def downgrade() -> None:
    """Refuse while any dataset is stored as files: the rows come back only by restoring a backup.

    The revision before this one drops `storage_path`, so going on past here would leave every
    stored dataset without its observations and its folder unclaimed. A database without stored
    datasets has nothing to lose and is let through.
    """
    if context.is_offline_mode():
        raise RuntimeError("Downgrading past the move of datasets to files needs a live database")
    stored = op.get_bind().execute(
        sa.select(sa.func.count()).select_from(dataset_table).where(dataset_table.c.storage_path.is_not(None))
    )
    count = stored.scalar_one()
    if count:
        raise RuntimeError(
            f"{count} dataset(s) are stored as files, and downgrading would lose them: their observation "
            "rows were deleted when they moved. Restore the backup taken before the upgrade instead."
        )


def move_all(connection: sa.Connection, written_folders: list[str] | None = None) -> int:
    """Move every dataset still stored as rows and return how many moved; the caller commits.

    The storage paths of the folders written are added to ``written_folders``, for the caller to remove
    if its commit fails.

    Raises:
        DatasetMoveError: a dataset could not be moved; each one is named with its reason, and
            the folders written by this call are removed.
    """
    ids = list(
        connection.execute(
            sa.select(dataset_table.c.id).where(dataset_table.c.storage_path.is_(None)).order_by(dataset_table.c.id)
        ).scalars()
    )
    if not ids:
        return 0
    root = (get_settings().data / DATASETS_FOLDER).resolve()
    _check_writable(root)
    logger.info("Moving %d dataset(s) stored as observation rows to files in %s", len(ids), root)
    written: dict[int, tuple[Path, str]] = {}
    failures = []
    # Every folder first, so a dataset that fails leaves the database untouched.
    for number, dataset_id in enumerate(ids, start=1):
        logger.info("Moving dataset %d (%d of %d)", dataset_id, number, len(ids))
        try:
            written[dataset_id] = _write_dataset(connection, dataset_id, root)
        except Exception as error:
            logger.exception("Dataset %d could not be moved to files", dataset_id)
            failures.append(f"dataset {dataset_id}: {error}")
    try:
        if failures:
            raise DatasetMoveError(
                f"{len(failures)} of {len(ids)} dataset(s) could not be moved to files, so none were: "
                + "; ".join(failures)
            )
        for dataset_id, (folder, sha256) in written.items():
            connection.execute(
                sa.update(dataset_table)
                .where(dataset_table.c.id == dataset_id)
                .values(storage_path=f"{DATASETS_FOLDER}/{folder.name}", sha256=sha256, spec_version=SPEC_VERSION)
            )
            connection.execute(sa.delete(observation_table).where(observation_table.c.dataset_id == dataset_id))
        _give_back_space(connection)
    except BaseException:
        for folder, _ in written.values():
            shutil.rmtree(folder, ignore_errors=True)
        raise
    if written_folders is not None:
        written_folders.extend(f"{DATASETS_FOLDER}/{folder.name}" for folder, _ in written.values())
    logger.info("Moved %d dataset(s) to files", len(ids))
    return len(ids)


def _give_back_space(connection: sa.Connection) -> None:
    """Truncate the observation table once it holds no rows, so the database shrinks at the upgrade.

    Deleted rows keep their space until a vacuum, and the table's indexes keep theirs until the
    table is dropped. TRUNCATE gives all of it back, and rolls back with the migration on Postgres.
    """
    if connection.dialect.name != "postgresql":
        return
    if connection.execute(sa.select(observation_table.c.id).limit(1)).first() is not None:
        return
    connection.execute(sa.text("TRUNCATE TABLE observation"))
    logger.info("Truncated the empty observation table to give its space back")


def _write_dataset(connection: sa.Connection, dataset_id: int, root: Path) -> tuple[Path, str]:
    """Write one dataset's rows as its folder, check the file, and return the folder and the file's hash."""
    dataset = connection.execute(sa.select(dataset_table).where(dataset_table.c.id == dataset_id)).one()
    frame = _read_rows(connection, dataset_id)
    incomplete = frame[KEY].isna().any(axis=1)
    if incomplete.any():
        logger.warning(
            "Dataset %d has %d observation row(s) without a location, period or feature; they are dropped",
            dataset_id,
            int(incomplete.sum()),
        )
        frame = frame[~incomplete]
    duplicated = frame.duplicated(KEY, keep="last")
    if duplicated.any():
        logger.warning(
            "Dataset %d stores %d value(s) more than once for the same location, period and feature; "
            "the value stored last is kept",
            dataset_id,
            int(duplicated.sum()),
        )
        frame = frame[~duplicated]
    observations = _wide(frame, dataset.covariates or [])
    info = {
        "name": dataset.name,
        "target_column": dataset.target_column or "disease_cases",
        "masked_ranges": dataset.masked_ranges or [],
    }
    columns = {
        source["covariate"]: {"dhis2_data_element": source["data_element_id"]}
        for source in dataset.data_sources or []
        if isinstance(source, dict) and {"covariate", "data_element_id"} <= source.keys()
    }
    folder = root / uuid.uuid4().hex
    geojson = json.loads(dataset.geojson) if dataset.geojson else None
    sha256 = _write_folder(folder, observations, geojson, info, columns)
    try:
        _check_file(folder / "observations.parquet", observations, int(frame["value"].notna().sum()))
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return folder, sha256


def _read_rows(connection: sa.Connection, dataset_id: int) -> pd.DataFrame:
    """The dataset's observation rows in stored order, the text columns as categoricals."""
    result = connection.execute(
        sa.select(
            observation_table.c.org_unit,
            observation_table.c.period,
            observation_table.c.feature_name,
            observation_table.c.value,
        )
        .where(observation_table.c.dataset_id == dataset_id)
        .order_by(observation_table.c.id)
        .execution_options(stream_results=True)
    )
    chunks = []
    for rows in result.partitions(CHUNK_ROWS):
        columns = list(zip(*rows, strict=True))
        chunks.append(
            pa.table(
                {
                    **{
                        name: pa.array(values, pa.string()).dictionary_encode()
                        for name, values in zip(KEY, columns[:3], strict=True)
                    },
                    "value": pa.array(columns[3], pa.float64()),
                }
            )
        )
    if not chunks:
        return pd.DataFrame({**{name: pd.Series(dtype="category") for name in KEY}, "value": pd.Series(dtype=float)})
    return pa.concat_tables(chunks).to_pandas()


def _check_writable(root: Path) -> None:
    """Fail with a clear message unless a file can be written in ``root``."""
    try:
        root.mkdir(parents=True, exist_ok=True)
        probe = root / f".tmp-write-check-{uuid.uuid4().hex}"
        probe.write_bytes(b"")
        probe.unlink()
    except OSError as error:
        raise OSError(f"Chap stores datasets in {root}, which it cannot write to: {error}") from error


def _wide(frame: pd.DataFrame, covariates: list[str]) -> pd.DataFrame:
    """One row per location and period and one column per feature, the covariates first, in their stored order.

    ``frame`` has one row per value and categorical key columns; the pivot works on their codes.
    """
    present = {str(name) for name in frame["feature_name"].unique()}
    features = [*covariates, *sorted(present - set(covariates))]
    locations, periods = frame["location"].cat, frame["time_period"].cat
    period_count = len(periods.categories)
    pair = locations.codes.to_numpy(np.int64) * period_count + periods.codes.to_numpy(np.int64)
    pairs, row = np.unique(pair, return_inverse=True)
    column_of = {name: number for number, name in enumerate(features)}
    category_column = np.array(
        [column_of.get(str(name), -1) for name in frame["feature_name"].cat.categories], dtype=np.int64
    )
    values = np.full((len(pairs), len(features)), np.nan)
    values[row, category_column[frame["feature_name"].cat.codes.to_numpy()]] = frame["value"].to_numpy(float)
    return pd.DataFrame(
        {
            "location": np.asarray(locations.categories, dtype=object)[pairs // period_count],
            "time_period": np.asarray(periods.categories, dtype=object)[pairs % period_count],
            **{name: values[:, number] for number, name in enumerate(features)},
        }
    )


def _text_property(value: Any) -> str | None:
    """A location property as text. An object, list or number becomes its JSON text, and an empty one null."""
    if value is None or isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str) if value not in ({}, []) else None


def _level_property(value: Any) -> int | None:
    """A location's level as a whole number, or null when it is not one."""
    try:
        number = math.nan if isinstance(value, bool) else float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    # Above 2**53 a float, which pandas uses for a column with gaps, no longer holds every whole number.
    return int(number) if number.is_integer() and abs(number) <= 2**53 else None


def _typed_locations(table: pa.Table) -> pa.Table:
    """The locations table with the same column types whatever the values, also when a column is all null."""
    for name, column_type in LOCATION_TYPES.items():
        table = table.set_column(table.schema.get_field_index(name), name, table.column(name).cast(column_type))
    return table


def _write_folder(
    folder: Path, observations: pd.DataFrame, geojson: dict | None, info: dict, columns: dict[str, dict]
) -> str:
    """Write a version 1 dataset folder under a temporary name, rename it, and return the observations file's hash."""
    temporary = folder.with_name(f".tmp-{folder.name}")
    try:
        temporary.mkdir(parents=True)
        keys = {
            b"chap.spec_version": SPEC_VERSION.encode(),
            b"chap.dataset": json.dumps(info).encode(),
            b"chap.columns": json.dumps(columns).encode(),
            b"chap.provenance": b"{}",
        }
        observations = observations.sort_values(["location", "time_period"], kind="stable")
        # Explicit types: an empty dataset would otherwise get null-typed key columns, which filtered reads reject.
        schema = pa.schema(
            [
                pa.field("location", pa.string()),
                pa.field("time_period", pa.string()),
                *(pa.field(name, pa.float64()) for name in observations.columns[2:]),
            ]
        )
        table = pa.Table.from_pandas(observations, schema=schema, preserve_index=False)
        table = table.replace_schema_metadata({**(table.schema.metadata or {}), **keys})
        observations_path = temporary / "observations.parquet"
        pq.write_table(table, observations_path, compression="zstd", row_group_size=20_000, write_page_index=True)

        locations = []
        for feature in (geojson or {}).get("features", []):
            properties = feature.get("properties") or {}
            locations.append(
                {
                    "location": str(feature.get("id")),
                    "name": _text_property(properties.get("name")),
                    "parent": _text_property(properties.get("parent")),
                    "level": _level_property(properties.get("level")),
                    "geometry": None if feature.get("geometry") is None else shape(feature["geometry"]),
                }
            )
        locations_path = temporary / "locations.parquet"
        gpd.GeoDataFrame(
            locations, columns=["location", *LOCATION_PROPERTIES, "geometry"], geometry="geometry", crs=4326
        ).to_parquet(locations_path, index=False)
        table = _typed_locations(pq.read_table(locations_path))
        # As the writer of version 1 does: the locations file carries the default dataset settings and no columns.
        default_info = {"name": None, "target_column": "disease_cases", "masked_ranges": []}
        table = table.replace_schema_metadata(
            {**(table.schema.metadata or {}), **keys, b"chap.dataset": json.dumps(default_info).encode(), b"chap.columns": b"{}"}
        )
        pq.write_table(table, locations_path, compression="zstd")

        files = {
            path.name: {"sha256": _sha256(path), "rows": pq.ParquetFile(path).metadata.num_rows}
            for path in (observations_path, locations_path)
        }
        manifest = {
            "spec_version": SPEC_VERSION,
            "name": info["name"],
            "created": datetime.datetime.now(datetime.UTC).isoformat(),
            "files": files,
        }
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2))
        temporary.rename(folder)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return files["observations.parquet"]["sha256"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_file(path: Path, observations: pd.DataFrame, values: int) -> None:
    """Fail unless the written file holds every location and period, and as many values as the rows."""
    table = pq.read_table(path)
    features = [name for name in table.column_names if name not in ("location", "time_period")]
    written = sum(
        len(table) - table.column(name).null_count - int(pc.sum(pc.is_nan(table.column(name))).as_py() or 0)
        for name in features
    )
    if len(table) != len(observations) or written != values:
        raise ValueError(
            f"the written file holds {len(table)} rows and {written} values, "
            f"where the dataset has {len(observations)} rows and {values} values"
        )

"""Read and write a dataset as two Parquet files: observations and locations.

``observations.parquet`` is wide: a ``location`` and a ``time_period`` column, then one numeric
column per feature. ``locations.parquet`` is GeoParquet with one row per location: ``location``,
optional ``name``, ``parent`` and ``level``, and the geometry. GeoJSON is also accepted for the
locations.

Dataset settings travel in the files' own Parquet key-value metadata, under ``chap.*`` keys.
pandas drops that metadata, so it is always read from and written to the Arrow schema directly.
"""

import io
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import geopandas as gpd
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pydantic import BaseModel, Field
from pydantic import ValidationError as PydanticValidationError
from shapely.errors import GEOSException
from shapely.geometry import shape

from chap_core.api_types import FeatureCollectionModel
from chap_core.database.dataset_tables import DataSource, MaskedRange
from chap_core.spatio_temporal_data.temporal_dataclass import DataSet
from chap_core.time_period import PeriodRange

SPEC_VERSION = "1"
PARQUET_MAGIC = b"PAR1"
MAX_FILE_BYTES = 100 * 1024 * 1024
# Two files, each of which a DHIS2 route may send twice (DHIS2-22596), plus form overhead.
MAX_UPLOAD_BYTES = 4 * MAX_FILE_BYTES + 1024 * 1024
# Limits on what a file may take once read, so a small, highly compressed file cannot expand into
# more memory than the API process has: the row count is checked in the footer, the size in memory
# while text columns are still dictionary-encoded (see _parquet_table). Phase 1 imports through the same
# Python lists as make-dataset, about 550 bytes per row at the peak (400 MB measured for 730,000
# rows), so 1 million rows keeps one upload near 550 MB. Larger datasets wait for stored files.
MAX_ROWS = 1_000_000
MAX_DECODED_BYTES = 512 * 1024 * 1024
MAX_METADATA_BYTES = 64 * 1024
# Row groups of this size let readers skip to one org unit without reading the whole file.
ROW_GROUP_SIZE = 20_000

KEY_SPEC_VERSION = "chap.spec_version"
KEY_DATASET = "chap.dataset"
KEY_COLUMNS = "chap.columns"
KEY_PROVENANCE = "chap.provenance"
LOCATION_PROPERTIES = ("name", "parent", "level")
# GeoJSON properties can hold any JSON, and mix types between locations, which Parquet columns cannot.
LOCATION_TYPES = {"location": pa.string(), "name": pa.string(), "parent": pa.string(), "level": pa.int64()}


class DatasetFileError(ValueError):
    """A dataset file that cannot be read or does not follow the file format."""


class DatasetFileTooLargeError(DatasetFileError):
    """A dataset file over one of the size limits (``MAX_FILE_BYTES``, ``MAX_ROWS``, ``MAX_DECODED_BYTES``)."""


class ColumnInfo(BaseModel):
    """What one observation column holds."""

    description: str | None = None
    unit: str | None = None
    source: str | None = None
    dhis2_data_element: str | None = Field(default=None, description="DHIS2 data element the values came from.")


class DatasetInfo(BaseModel):
    """Dataset settings carried by the observations file."""

    name: str | None = None
    target_column: str = "disease_cases"
    masked_ranges: list[MaskedRange] = Field(default_factory=list)


class DatasetFileMetadata(BaseModel):
    """The ``chap.*`` keys of a dataset file."""

    dataset: DatasetInfo = Field(default_factory=DatasetInfo)
    columns: dict[str, ColumnInfo] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)


def columns_with_data_sources(
    columns: dict[str, ColumnInfo], data_sources: list[DataSource] | None
) -> dict[str, ColumnInfo]:
    """``columns`` with the DHIS2 data element of each one taken from ``data_sources`` and from nowhere else."""
    elements = {source.covariate: source.data_element_id for source in data_sources or []}
    return {
        name: columns.get(name, ColumnInfo()).model_copy(update={"dhis2_data_element": elements.get(name)})
        for name in [*columns, *(name for name in elements if name not in columns)]
    }


def read_metadata(
    schema_metadata: dict[bytes, bytes] | None, max_bytes: int | None = MAX_METADATA_BYTES
) -> DatasetFileMetadata:
    """Read the ``chap.*`` keys; a file without them gets the defaults. Other keys are left alone.

    ``max_bytes`` limits each key. Pass ``None`` for a file Chap wrote itself.
    """
    raw = {}
    for key, value in (schema_metadata or {}).items():
        if not key.startswith(b"chap."):
            continue
        name = key.decode(errors="replace")
        if max_bytes is not None and len(value) > max_bytes:
            raise DatasetFileError(f"{name} is larger than {max_bytes} bytes")
        try:
            raw[name] = value.decode()
        except UnicodeDecodeError as e:
            raise DatasetFileError(f"{name} is not UTF-8 text") from e
    version = raw.get(KEY_SPEC_VERSION)
    if version is not None and version != SPEC_VERSION:
        raise DatasetFileError(f"{KEY_SPEC_VERSION} is {version!r}; this Chap reads version {SPEC_VERSION!r}")
    try:
        metadata = DatasetFileMetadata(
            dataset=json.loads(raw.get(KEY_DATASET, "{}")),
            columns=json.loads(raw.get(KEY_COLUMNS, "{}")),
            provenance=json.loads(raw.get(KEY_PROVENANCE, "{}")),
        )
        # The metadata is stored and returned as JSON, so refuse what Python reads but cannot write back:
        # NaN and infinity, lone surrogates, and very deep nesting.
        metadata.model_dump_json()
        json.dumps(metadata.provenance, allow_nan=False)
    except (ValueError, RecursionError) as e:
        raise DatasetFileError(f"Invalid chap.* metadata: {e}") from e
    return metadata


def _compact_json(value: Any) -> str:
    """JSON without spaces or escaped letters, so a key read within the size limit is also written within it."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def metadata_keys(metadata: DatasetFileMetadata) -> dict[bytes, bytes]:
    """The ``chap.*`` keys for ``metadata``, ready to merge into an Arrow schema's metadata."""
    keys = {
        KEY_SPEC_VERSION: SPEC_VERSION,
        KEY_DATASET: metadata.dataset.model_dump_json(),
        KEY_COLUMNS: _compact_json(
            {name: info.model_dump(exclude_none=True) for name, info in metadata.columns.items()}
        ),
        KEY_PROVENANCE: _compact_json(metadata.provenance),
    }
    return {key.encode(): value.encode() for key, value in keys.items()}


def _expanded_bytes(table: pa.Table) -> int:
    """How much memory the table takes once its dictionary-encoded columns are written out in full.

    A dictionary column stores each distinct value once, so a 10 kB string repeated on a million rows
    costs 10 kB here and 10 GB once expanded. The size of each row's value is looked up from the
    dictionary, so the total is exact without expanding anything, and a file with a few large
    values (one very detailed boundary among many small ones) is counted as it is.
    """
    total = 0
    for column in table.columns:
        if not pa.types.is_dictionary(column.type):
            total += column.nbytes
            continue
        for chunk in column.chunks:
            sizes = pc.binary_length(chunk.dictionary)
            total += (pc.sum(pc.take(sizes, chunk.indices)).as_py() or 0) + 8 * len(chunk)  # values, offsets
    return total


def _parquet_table(data: bytes, what: str) -> pa.Table:
    """Read a Parquet file, refusing one that would take too much memory once read.

    The row count is checked in the footer before anything is decoded. Text and binary columns are
    then read dictionary-encoded, so a value repeated on many rows is held once, and the size the
    table would take once those columns are expanded is checked before anything expands them.
    """
    if not data.startswith(PARQUET_MAGIC):
        raise DatasetFileError(f"{what} is not a Parquet file")
    try:
        parquet = pq.ParquetFile(pa.BufferReader(data))
        footer = parquet.metadata
        if footer.num_rows > MAX_ROWS:
            raise DatasetFileTooLargeError(f"{what} has {footer.num_rows} rows; at most {MAX_ROWS} are accepted")
        decoded = sum(footer.row_group(i).total_byte_size for i in range(footer.num_row_groups))
        if decoded > MAX_DECODED_BYTES:
            raise DatasetFileTooLargeError(
                f"{what} decodes to {decoded} bytes; at most {MAX_DECODED_BYTES} are accepted"
            )
        text = [
            field.name
            for field in parquet.schema_arrow
            if pa.types.is_string(field.type)
            or pa.types.is_large_string(field.type)
            or pa.types.is_binary(field.type)
            or pa.types.is_large_binary(field.type)
        ]
        table = pq.ParquetFile(pa.BufferReader(data), read_dictionary=text).read()
    except pa.ArrowException as e:
        raise DatasetFileError(f"{what} is not a readable Parquet file: {e}") from e
    expanded = _expanded_bytes(table)
    if expanded > MAX_DECODED_BYTES:
        raise DatasetFileTooLargeError(
            f"{what} decodes to {expanded} bytes in memory; at most {MAX_DECODED_BYTES} are accepted"
        )
    # Within the limit, so expand the text columns back to plain ones, as the rest of the import expects.
    for index, column in enumerate(table.columns):
        if pa.types.is_dictionary(column.type):
            plain = pa.chunked_array([chunk.dictionary_decode() for chunk in column.chunks], column.type.value_type)
            table = table.set_column(index, table.schema.field(index).with_type(plain.type), plain)
    return table


def read_observations(data: bytes) -> tuple[pd.DataFrame, DatasetFileMetadata]:
    """Read an observations file into a frame of ``location``, ``time_period`` and float feature columns."""
    table = _parquet_table(data, "observations")
    metadata = read_metadata(table.schema.metadata)
    # pandas stores an unnamed index as a column of its own; it is not data.
    table = table.drop_columns([name for name in table.schema.names if name.startswith("__index_level_")])
    names = table.schema.names
    duplicated = sorted({name for name in names if names.count(name) > 1})
    if duplicated:
        raise DatasetFileError(f"observations has more than one column named {', '.join(duplicated)}")
    missing = [name for name in ("location", "time_period") if name not in names]
    if missing:
        raise DatasetFileError(f"observations has no {' or '.join(missing)} column")
    not_numeric = [
        field.name
        for field in table.schema
        if field.name not in ("location", "time_period")
        and not (pa.types.is_integer(field.type) or pa.types.is_floating(field.type))
    ]
    if not_numeric:
        raise DatasetFileError(f"observations columns must be numeric; not numeric: {', '.join(not_numeric)}")
    if len(names) == 2:
        raise DatasetFileError("observations has no value columns")
    # The file's own pandas metadata (an index, column types) is dropped: the columns are read as they are.
    kept = {key: value for key, value in (table.schema.metadata or {}).items() if key != b"pandas"}
    frame = table.replace_schema_metadata(kept).to_pandas()
    for key in ("location", "time_period"):
        if frame[key].isna().any():
            raise DatasetFileError(f"observations has rows without a {key}")
        frame[key] = frame[key].astype(str)
    features = [name for name in names if name not in ("location", "time_period")]
    frame[features] = frame[features].astype(float)
    return frame, metadata


def read_locations(data: bytes) -> FeatureCollectionModel:
    """Read a locations file, GeoParquet or GeoJSON, into a feature collection keyed by ``location``."""
    if not data.startswith(PARQUET_MAGIC):
        try:
            return FeatureCollectionModel.model_validate_json(data)
        except PydanticValidationError as e:
            raise DatasetFileError(f"locations is neither GeoParquet nor valid GeoJSON: {e}") from e
    _parquet_table(data, "locations")  # a clear error for a broken file before geopandas reads it
    try:
        # geopandas reads file objects too; its stubs only list paths.
        frame = gpd.read_parquet(cast("Any", io.BytesIO(data)))
    except (ValueError, TypeError, KeyError, GEOSException, pa.ArrowException) as e:
        raise DatasetFileError(f"locations is not GeoParquet with readable geometry: {e}") from e
    if "location" not in frame.columns:
        raise DatasetFileError("locations has no location column")
    if frame["location"].duplicated().any():
        raise DatasetFileError("locations has more than one row for the same location")
    if frame.crs is not None and frame.crs.to_epsg() != 4326:
        frame = frame.to_crs(4326)
    features = []
    for record in frame.to_dict("records"):
        geometry = record[frame.geometry.name]
        properties = {key: _json_value(record[key]) for key in LOCATION_PROPERTIES if key in frame.columns}
        features.append(
            {
                "type": "Feature",
                "id": str(record["location"]),
                "geometry": None if geometry is None else geometry.__geo_interface__,
                "properties": properties,
            }
        )
    try:
        return FeatureCollectionModel.model_validate({"type": "FeatureCollection", "features": features})
    except PydanticValidationError as e:
        raise DatasetFileError(f"locations has geometry Chap cannot use: {e}") from e


def _json_value(value: Any) -> Any:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return value.item() if hasattr(value, "item") else value


def write_dataset_files(
    dataset: DataSet,
    directory: Path,
    metadata: DatasetFileMetadata | None = None,
    polygons: FeatureCollectionModel | None = None,
) -> tuple[Path, Path]:
    """Write ``observations.parquet`` and ``locations.parquet`` for ``dataset`` into ``directory``.

    The locations come from ``polygons`` when given, and from the dataset's own polygons otherwise.
    """
    polygons = polygons if polygons is not None else dataset.polygons
    return write_frame_files(observations_frame(dataset), directory, metadata, polygons)


def _period_ids(periods: Any) -> Sequence[str]:
    # Every location usually has the same range, and a range computes its ids only once.
    return periods.ids if isinstance(periods, PeriodRange) else [period.id for period in periods]


def observations_frame(dataset: DataSet) -> pd.DataFrame:
    """The wide observations of ``dataset``: ``location``, ``time_period``, then one column per feature."""
    features = list(dataset.field_names())
    frames = [
        pd.DataFrame(
            {
                "location": location,
                "time_period": _period_ids(data.time_period),
                **{name: getattr(data, name) for name in features},
            }
        )
        for location, data in dataset.items()
    ]
    return pd.concat(frames, ignore_index=True)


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


def _write_observations(table: pa.Table, where: Path | io.BytesIO, metadata: DatasetFileMetadata) -> None:
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), **metadata_keys(metadata)})
    pq.write_table(table, where, compression="zstd", row_group_size=ROW_GROUP_SIZE, write_page_index=True)


def observations_with_metadata(path: Path, metadata: DatasetFileMetadata) -> bytes:
    """The observations file at ``path`` with its ``chap.*`` keys replaced by those of ``metadata``."""
    buffer = io.BytesIO()
    _write_observations(pq.read_table(path), buffer, metadata)
    return buffer.getvalue()


def write_frame_files(
    observations: pd.DataFrame,
    directory: Path,
    metadata: DatasetFileMetadata | None = None,
    polygons: FeatureCollectionModel | None = None,
) -> tuple[Path, Path]:
    """Write ``observations.parquet`` from a wide frame, and ``locations.parquet`` from ``polygons``, into ``directory``.

    ``observations`` has ``location``, ``time_period`` and one float column per feature. The file is
    sorted by location, then period.
    """
    metadata = metadata or DatasetFileMetadata()
    directory.mkdir(parents=True, exist_ok=True)
    observations = observations.sort_values(["location", "time_period"], kind="stable")
    table = pa.Table.from_pandas(observations, preserve_index=False)
    observations_path = directory / "observations.parquet"
    _write_observations(table, observations_path, metadata)

    locations_path = directory / "locations.parquet"
    rows = []
    for feature in polygons.features if polygons is not None else []:
        properties = feature.properties or {}
        rows.append(
            {
                "location": str(feature.id),
                "name": _text_property(properties.get("name")),
                "parent": _text_property(properties.get("parent")),
                "level": _level_property(properties.get("level")),
                "geometry": None if feature.geometry is None else shape(feature.geometry.model_dump()),
            }
        )
    frame = gpd.GeoDataFrame(
        rows, columns=["location", *LOCATION_PROPERTIES, "geometry"], geometry="geometry", crs=4326
    )
    # geopandas writes the `geo` key; Chap's keys are merged in afterwards so the file stays GeoParquet.
    frame.to_parquet(locations_path, index=False)
    table = _typed_locations(pq.read_table(locations_path))
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), **metadata_keys(DatasetFileMetadata(provenance=metadata.provenance))}
    )
    pq.write_table(table, locations_path, compression="zstd")
    return observations_path, locations_path

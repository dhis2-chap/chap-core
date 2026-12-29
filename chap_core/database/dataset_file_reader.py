"""Reads of a stored dataset's observations file, mirroring the SQL reads of ``DataSetManager``.

The file is wide: ``location``, ``time_period``, then one column per feature, written in location
and period order. Only the rows and columns a read asks for are loaded. A missing value is null
in the file and comes back as ``None``, or as NaN in a DataFrame.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from chap_core.file_io.dataset_files import DatasetFileMetadata, read_metadata

from .dataset_tables import ObservationBase

KEY_COLUMNS = ("location", "time_period")


def feature_columns(path: Path) -> list[str]:
    """The feature columns of an observations file, in file order."""
    return [name for name in pq.read_schema(path).names if name not in KEY_COLUMNS]


def file_metadata(path: Path) -> DatasetFileMetadata:
    """The ``chap.*`` metadata of an observations file, read from its footer."""
    return read_metadata(pq.read_schema(path).metadata, max_bytes=None)


def read_wide(
    path: Path,
    *,
    feature_names: list[str] | None = None,
    periods: list[str] | None = None,
    period_range: tuple[str, str] | None = None,
    start_period: str | None = None,
    end_period: str | None = None,
    org_units: list[str] | None = None,
) -> pd.DataFrame:
    """Read the rows and feature columns asked for, as a wide frame in file order.

    Features the file does not have are left out. Bounds and ranges are inclusive period ids,
    compared as strings, as the SQL reads do.
    """
    features = feature_columns(path)
    if feature_names is not None:
        wanted = set(feature_names)
        features = [name for name in features if name in wanted]
    filters: list[tuple] = []
    if period_range is not None:
        start_period, end_period = period_range
    if start_period is not None:
        filters.append(("time_period", ">=", start_period))
    if end_period is not None:
        filters.append(("time_period", "<=", end_period))
    empty = any(selection is not None and len(selection) == 0 for selection in (periods, org_units))
    if periods:
        filters.append(("time_period", "in", periods))
    if org_units:
        filters.append(("location", "in", org_units))
    table = pq.read_table(path, columns=[*KEY_COLUMNS, *features], filters=filters or None)
    if empty:
        table = table.slice(0, 0)
    frame: pd.DataFrame = table.to_pandas()
    frame[list(KEY_COLUMNS)] = frame[list(KEY_COLUMNS)].astype(str)
    for name in features:
        frame[name] = frame[name].astype(float)
    return frame


def _none_for_nan(values: np.ndarray) -> list[float | None]:
    return [None if np.isnan(value) else value for value in values.tolist()]


def observations(path: Path, **filters) -> list[ObservationBase]:
    """One observation per location, feature and period, ordered by location, then feature, then period.

    That is the order the SQL storage inserts them in.
    """
    wide = read_wide(path, **filters)
    result = []
    features = [name for name in wide.columns if name not in KEY_COLUMNS]
    for location, rows in wide.groupby("location", sort=False):
        periods = rows["time_period"].tolist()
        for feature in features:
            for period, value in zip(periods, _none_for_nan(rows[feature].to_numpy()), strict=True):
                result.append(
                    ObservationBase.model_construct(
                        period=period, org_unit=str(location), value=value, feature_name=feature
                    )
                )
    return result


def feature_values(path: Path, feature_name: str, **filters) -> list[tuple[str, str, float | None]]:
    """``(period, org_unit, value)`` rows of one feature, in location and period order."""
    wide = read_wide(path, feature_names=[feature_name], **filters)
    if feature_name not in wide.columns:
        return []
    values = _none_for_nan(wide[feature_name].to_numpy())
    return list(zip(wide["time_period"].tolist(), wide["location"].tolist(), values, strict=True))


def summed_feature_values(path: Path, feature_name: str, **filters) -> list[tuple[str, float]]:
    """One feature summed over every location per period, with missing values counted as 0.

    Periods come in the order they first appear in the file.
    """
    wide = read_wide(path, feature_names=[feature_name], **filters)
    if feature_name not in wide.columns:
        return []
    sums = wide.groupby("time_period", sort=False)[feature_name].sum(min_count=0)
    return [(str(period), float(total)) for period, total in sums.items()]


def any_period(path: Path) -> str | None:
    """The first period in the file, or ``None`` if it has no rows."""
    parquet = pq.ParquetFile(path)
    if parquet.metadata.num_rows == 0:
        return None
    first = parquet.read_row_group(0, columns=["time_period"]).column("time_period")
    return str(first[0].as_py())


def missing_value_counts(path: Path) -> dict[str, int]:
    """Count the missing (null or NaN) values of each feature; features without any are left out."""
    table = pq.read_table(path, columns=feature_columns(path))
    counts = {}
    for name in table.column_names:
        column = table.column(name)
        count = column.null_count
        if pa.types.is_floating(column.type):
            count += pc.sum(pc.is_nan(column)).as_py() or 0
        if count:
            counts[name] = count
    return counts

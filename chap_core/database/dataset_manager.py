"""Data-access operations for datasets and their observations.

Extracted from ``SessionWrapper`` so dataset reads/writes live in one place.
Construct ``DataSetManager(session)`` directly; ``SessionWrapper`` no longer
exposes dataset methods.
"""

import dataclasses
import json
import logging
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from sqlalchemy import delete, func, insert, or_
from sqlmodel import col, select

from chap_core.api_types import FeatureCollectionModel
from chap_core.assessment.target_mask import (
    MASK_INDICATOR_FIELD,
    check_target_column_allows_masking,
    without_mask_indicator,
)
from chap_core.database.base_tables import utc_now
from chap_core.datatypes import FullData, create_tsdataclass
from chap_core.file_io.dataset_files import DatasetInfo
from chap_core.geometry import Polygons
from chap_core.settings import get_settings
from chap_core.time_period import Month, TimePeriod, Week

from ..spatio_temporal_data.temporal_dataclass import DataSet as _DataSet
from . import dataset_file_reader, dataset_store
from .dataset_tables import (
    DataSet,
    DataSetCreateInfo,
    DataSetInfo,
    Observation,
    ObservationBase,
    check_masked_ranges_match_dataset,
)
from .manager import DbManager
from .tables import Backtest, Prediction

logger = logging.getLogger(__name__)

OBSERVATION_INSERT_BATCH_SIZE = 10_000


def _filtered_observation_query(
    dataset_id: int,
    *,
    periods: list[str] | None = None,
    period_range: tuple[str, str] | None = None,
    org_units: list[str] | None = None,
    feature_names: list[str] | None = None,
):
    """Build a ``select(Observation)`` query for one dataset with optional filters."""
    expr = select(Observation).where(Observation.dataset_id == dataset_id)
    if periods is not None:
        expr = expr.where(Observation.period.in_(periods))  # type: ignore[attr-defined]
    if period_range is not None:
        start, end = period_range
        expr = expr.where(Observation.period >= start).where(Observation.period <= end)
    if org_units is not None:
        expr = expr.where(Observation.org_unit.in_(org_units))  # type: ignore[attr-defined]
    if feature_names is not None:
        expr = expr.where(Observation.feature_name.in_(feature_names))  # type: ignore[union-attr]
    return expr


def _within_periods(expr, start_period: str | None, end_period: str | None):
    """Restrict an observation query to an inclusive range of stored period ids."""
    if start_period is not None:
        expr = expr.where(Observation.period >= start_period)
    if end_period is not None:
        expr = expr.where(Observation.period <= end_period)
    return expr


def period_type_of(period: TimePeriod) -> str:
    """Stored `DataSet.period_type` for a dataset whose periods are like ``period``."""
    if isinstance(period, Month):
        return "month"
    if isinstance(period, Week):
        return "week"
    raise ValueError(f"Unsupported period type: {type(period).__name__}")


class DataSetInUseError(Exception):
    """Raised when deleting a dataset that a backtest or a prediction still points at."""


class DataSetManager(DbManager[DataSet]):
    """Dataset data-access operations, backed by a SQLModel ``Session``."""

    model = DataSet

    def save_dataset_from_csv(self, name: str, csv_path: Path, geojson_path: Path | None = None):
        dataset = _DataSet.from_csv(csv_path, dataclass=FullData)
        geojson_content = open(geojson_path).read() if geojson_path else None
        features = None
        if geojson_content is not None:
            features = Polygons.from_geojson(json.loads(geojson_content), id_property="NAME_1").feature_collection()
            features = features.model_dump_json()

        return self.save_dataset(DataSetCreateInfo(name=name), dataset, features, created_manually=True)

    def save_dataset(
        self, dataset_info: DataSetCreateInfo, orig_dataset: _DataSet, polygons, created_manually: bool = False
    ):
        """
        Add a dataset to the database. The dataset is provided as a spatio-temporal dataclass.
        The polygons should be provided as a geojson feature collection.
        The dataset_info should contain information about the dataset, such as its name and data sources.
        The function sets some derived fields in the dataset_info, such as the first and last time period and the covariates.
        The function returns the id of the newly created dataset.
        """
        logger.info(
            f"Adding dataset {dataset_info.name} with {len(list(orig_dataset.locations()))} locations and {len(orig_dataset.period_range)} time periods"
        )
        field_names = [
            field.name
            for field in dataclasses.fields(next(iter(orig_dataset.values())))
            if field.name not in ["time_period", "location"]
        ]
        logger.info(f"Field names in dataset: {field_names}")
        if MASK_INDICATOR_FIELD in field_names:
            raise ValueError(f"{MASK_INDICATOR_FIELD!r} is added by masking for a run and is never stored")
        if dataset_info.target_column not in field_names:
            raise ValueError(f"Dataset has no target column {dataset_info.target_column!r}")
        check_target_column_allows_masking(dataset_info.masked_ranges, dataset_info.target_column)
        period_type = period_type_of(orig_dataset.period_range[0])
        check_masked_ranges_match_dataset(dataset_info.masked_ranges, orig_dataset.period_range[0])
        if dataset_info.masked_ranges:
            # Masked on save by design: `disease_cases` is stored as NaN inside the ranges and the
            # original values are not kept. The indicator is not stored; it is derived from the
            # stored ranges whenever the dataset is loaded for a run.
            orig_dataset = without_mask_indicator(orig_dataset.apply_masked_ranges(dataset_info.masked_ranges))
        full_info = DataSetInfo(
            first_period=orig_dataset.period_range[0].id,
            last_period=orig_dataset.period_range[-1].id,
            covariates=field_names,
            created=utc_now(),
            org_units=list(orig_dataset.locations()),
            period_type=period_type,
            created_manually=created_manually,
            **dataset_info.model_dump(),
        )
        if get_settings().dataset_storage == "file":
            return self._save_as_files(full_info, orig_dataset, polygons)
        dataset = DataSet(geojson=polygons, **full_info.model_dump())
        self.session.add(dataset)
        self.session.flush()
        assert dataset.id is not None
        self._bulk_insert_observations(dataset.id, orig_dataset)
        self.session.commit()
        assert (
            self.session.exec(select(Observation).where(Observation.dataset_id == dataset.id).limit(1)).first()
            is not None
        )
        return dataset.id

    def _save_as_files(self, full_info: DataSetInfo, orig_dataset: _DataSet, polygons: str | None) -> int:
        """Write the dataset's folder, then commit the row that points at it.

        If the row cannot be committed, the folder is removed again, so no dataset points at
        missing files and no files are left without a dataset.
        """
        stored = dataset_store.write_dataset_folder(
            orig_dataset,
            FeatureCollectionModel.model_validate_json(polygons) if polygons else None,
            DatasetInfo(
                name=full_info.name,
                target_column=full_info.target_column,
                masked_ranges=full_info.masked_ranges or [],
            ),
        )
        try:
            dataset = DataSet(
                geojson=polygons,
                storage_uri=stored.storage_uri,
                sha256=stored.sha256,
                spec_version=stored.spec_version,
                **full_info.model_dump(),
            )
            self.session.add(dataset)
        except BaseException:
            self.session.rollback()
            dataset_store.remove_dataset_folder(stored.storage_uri)
            raise
        try:
            self.session.commit()
        except BaseException:
            # The row may have committed before the error, so its folder stays. One that no row
            # points at is reported by orphan_dataset_folders, never removed.
            self.session.rollback()
            logger.warning("Saving a dataset failed at commit; its folder %s is kept", stored.storage_uri)
            raise
        assert dataset.id is not None
        return dataset.id

    def _observations_file(self, dataset_id: int) -> Path | None:
        """The observations file of a dataset stored as files, or ``None`` for one stored as rows or unknown."""
        storage_uri = self.session.exec(select(DataSet.storage_uri).where(DataSet.id == dataset_id)).first()
        return dataset_store.observations_file(storage_uri) if storage_uri else None

    def _bulk_insert_observations(self, dataset_id: int, orig_dataset: _DataSet) -> None:
        """Insert one row per (location, period, field) cell with batched bulk inserts.

        Building an ORM ``Observation`` per cell costs gigabytes and minutes for facility-level
        datasets, so rows go in as plain dicts, ``OBSERVATION_INSERT_BATCH_SIZE`` at a time.
        """
        batch: list[dict] = []
        for location, data in orig_dataset.items():
            field_names = [
                field.name for field in dataclasses.fields(data) if field.name not in ["time_period", "location"]
            ]
            periods = [period.id for period in data.time_period]
            for field in field_names:
                values = np.asarray(getattr(data, field), dtype=float).tolist()
                for period, value in zip(periods, values, strict=True):
                    batch.append(
                        {
                            "dataset_id": dataset_id,
                            "period": period,
                            "org_unit": location,
                            "value": value,
                            "feature_name": field,
                        }
                    )
                    if len(batch) >= OBSERVATION_INSERT_BATCH_SIZE:
                        self.session.execute(insert(Observation), batch)
                        batch = []
        if batch:
            self.session.execute(insert(Observation), batch)

    def observations(
        self,
        dataset_id: int,
        *,
        periods: list[str] | None = None,
        period_range: tuple[str, str] | None = None,
        org_units: list[str] | None = None,
        feature_names: list[str] | None = None,
    ) -> list[ObservationBase]:
        """Read raw observations for a dataset, optionally filtered, in the order they were stored.

        Unlike :meth:`to_dataset` this does not build a ``_DataSet`` domain object,
        so the selected periods do not need to be consecutive (an explicit, possibly
        non-contiguous ``periods`` list is allowed). Returns an empty list if the
        dataset does not exist or nothing matches the filters.

        Reads through the session's connection, so pending ORM changes are not
        autoflushed first, as in :meth:`feature_values`.
        """
        if path := self._observations_file(dataset_id):
            return dataset_file_reader.observations(
                path, periods=periods, period_range=period_range, org_units=org_units, feature_names=feature_names
            )
        expr = _filtered_observation_query(
            dataset_id,
            periods=periods,
            period_range=period_range,
            org_units=org_units,
            feature_names=feature_names,
        )
        columns = (Observation.period, Observation.org_unit, Observation.value, Observation.feature_name)
        expr = expr.with_only_columns(*columns).order_by(col(Observation.id))  # type: ignore[arg-type]
        # Plain columns, not ORM rows: facility-scale datasets have millions of observations (CLIM-1837).
        # The values come from the database as stored, so they are not validated again.
        return [
            ObservationBase.model_construct(period=period, org_unit=org_unit, value=value, feature_name=feature_name)
            for period, org_unit, value, feature_name in self.session.connection().execute(expr)
        ]

    def missing_value_counts(self, dataset_id: int) -> dict[str, int]:
        """Count the missing (``None`` or NaN) values of each feature, computed in the database.

        Features without a missing value are left out.
        """
        if path := self._observations_file(dataset_id):
            return dataset_file_reader.missing_value_counts(path)
        expr = (
            select(Observation.feature_name, func.count())
            .where(
                Observation.dataset_id == dataset_id,
                or_(col(Observation.value).is_(None), col(Observation.value) == float("nan")),
            )
            .group_by(Observation.feature_name)
        )
        return {name: count for name, count in self.session.exec(expr).all() if name is not None}

    def feature_values(
        self,
        dataset_id: int,
        feature_name: str,
        *,
        org_units: list[str] | None = None,
        start_period: str | None = None,
        end_period: str | None = None,
    ) -> list[tuple[str, str, float | None]]:
        """Read ``(period, org_unit, value)`` rows of one feature as plain tuples, without building ORM objects.

        ``start_period`` and ``end_period`` are inclusive period ids in the stored form (``2023W01``,
        ``202301``). Ids of one period type sort as strings, so the range is a string compare.
        """
        if path := self._observations_file(dataset_id):
            return dataset_file_reader.feature_values(
                path, feature_name, org_units=org_units, start_period=start_period, end_period=end_period
            )
        expr = (
            select(Observation.period, Observation.org_unit, Observation.value)
            .where(Observation.dataset_id == dataset_id)
            .where(Observation.feature_name == feature_name)
            .order_by(col(Observation.id))
        )
        if org_units is not None:
            expr = expr.where(col(Observation.org_unit).in_(org_units))
        expr = _within_periods(expr, start_period, end_period)
        connection = self.session.connection()
        if connection.dialect.name == "postgresql":
            # Facility-scale reads are hundreds of thousands of rows, and SQLAlchemy builds a Row
            # object for each one. A plain DBAPI cursor returns tuples directly (CLIM-1876).
            compiled = expr.compile(dialect=connection.dialect, compile_kwargs={"render_postcompile": True})
            dbapi_connection = connection.connection.dbapi_connection
            assert dbapi_connection is not None
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute(str(compiled), compiled.params)
                return cast("list[tuple[str, str, float | None]]", cursor.fetchall())
            finally:
                cursor.close()
        rows = connection.execute(expr)
        return [(period, org_unit, value) for period, org_unit, value in rows]

    def summed_feature_values(
        self,
        dataset_id: int,
        feature_name: str,
        *,
        start_period: str | None = None,
        end_period: str | None = None,
    ) -> list[tuple[str, float]]:
        """Sum one feature over all org units per period in the database.

        Missing and NaN values count as 0, so a period where every value is missing sums to 0.
        Periods come in the order they were stored. The optional inclusive period range is
        applied before summing, as in :meth:`feature_values`.
        """
        if path := self._observations_file(dataset_id):
            return dataset_file_reader.summed_feature_values(
                path, feature_name, start_period=start_period, end_period=end_period
            )
        value = func.nullif(Observation.value, float("nan"))
        expr = (
            select(Observation.period, func.coalesce(func.sum(value), 0.0))
            .where(Observation.dataset_id == dataset_id)
            .where(Observation.feature_name == feature_name)
        )
        expr = _within_periods(expr, start_period, end_period)
        expr = expr.group_by(Observation.period).order_by(func.min(Observation.id))
        return [(period, float(total)) for period, total in self.session.exec(expr).all()]

    def any_period(self, dataset_id: int) -> str | None:
        """One stored period id of the dataset, or None if it has no observations."""
        if path := self._observations_file(dataset_id):
            return dataset_file_reader.any_period(path)
        expr = select(Observation.period).where(Observation.dataset_id == dataset_id).limit(1)
        return self.session.exec(expr).first()

    def to_dataset(
        self,
        dataset_id: int,
        dataclass: type | None = None,
        *,
        period_range: tuple[str, str] | None = None,
        org_units: list[str] | None = None,
        feature_names: list[str] | None = None,
    ) -> _DataSet:
        """Build a dataset as a ``_DataSet`` domain object, optionally filtered.

        The filters are restricted to ones that keep each location's series
        consecutive (``period_range``, ``org_units``, ``feature_names``); use
        :meth:`observations` for arbitrary period subsets. When ``feature_names``
        is given and ``dataclass`` is inferred, the inferred dataclass is narrowed to
        the requested features.
        """
        dataset = self.find_by_id(dataset_id)
        if dataset is None:
            raise ValueError(f"Dataset with id {dataset_id} not found")
        if dataclass is None:
            logger.info(f"Getting dataset with covariates: {dataset.covariates} and name: {dataset.name}")
            field_names = dataset.covariates
            if feature_names is not None:
                requested = set(feature_names)
                field_names = [name for name in field_names if name in requested]
            dataclass = create_tsdataclass(field_names)
        if dataset.storage_uri:
            wide = dataset_file_reader.read_wide(
                dataset_store.observations_file(dataset.storage_uri),
                period_range=period_range,
                org_units=org_units,
                feature_names=feature_names,
            )
            # The key columns come back without any feature asked for, where the SQL read finds no rows.
            no_features = feature_names is not None and not set(feature_names) & set(wide.columns)
            if wide.empty or no_features:
                raise ValueError(f"No observations found for dataset {dataset_id} matching the given filters")
            return self._with_polygons(_DataSet.from_pandas(wide, dataclass), dataset)
        expr = _filtered_observation_query(
            dataset_id,
            period_range=period_range,
            org_units=org_units,
            feature_names=feature_names,
        )
        # Plain columns into a DataFrame: one ORM object per observation costs minutes and GBs at facility scale.
        columns = (Observation.org_unit, Observation.period, Observation.feature_name, Observation.value)
        # The session's connection: same transaction, without the ORM's per-row result processing.
        rows = self.session.connection().execute(expr.with_only_columns(*columns)).all()  # type: ignore[arg-type]
        if not rows:
            raise ValueError(f"No observations found for dataset {dataset_id} matching the given filters")
        frame = pd.DataFrame.from_records(
            cast("list[tuple]", rows), columns=["location", "time_period", "feature_name", "value"]
        )
        wide = frame.pivot(index=["location", "time_period"], columns="feature_name", values="value")
        return self._with_polygons(_DataSet.from_pandas(wide.astype(float).reset_index(), dataclass), dataset)

    @staticmethod
    def _with_polygons(new_dataset: _DataSet, dataset: DataSet) -> _DataSet:
        """Attach the dataset's polygons, which stay in the ``geojson`` column for now."""
        if dataset.geojson:
            logger.info(f"Loading polygons from geojson for dataset id {dataset.id}")
            new_dataset.set_polygons(Polygons.from_geojson(json.loads(dataset.geojson), id_property="district").data)
        return cast("_DataSet", new_dataset)

    def find_by_name(self, dataset_name: str) -> DataSet | None:
        dataset = self.session.exec(select(DataSet).where(DataSet.name == dataset_name)).first()
        return dataset

    def delete_by_id(self, item_id: int) -> None:
        """Delete a dataset and its observations or files, if it exists.

        Raises:
            DataSetInUseError: a backtest or a prediction still points at the dataset.
                Baseline backtests count too, although backtest listings hide them,
                so the error names every id the caller has to delete first.
        """
        backtest_ids = list(
            self.session.exec(
                select(Backtest.id).where(Backtest.dataset_id == item_id).order_by(col(Backtest.id))
            ).all()
        )
        prediction_ids = list(
            self.session.exec(
                select(Prediction.id).where(Prediction.dataset_id == item_id).order_by(col(Prediction.id))
            ).all()
        )
        if backtest_ids or prediction_ids:
            raise DataSetInUseError(
                f"Dataset {item_id} is still used by backtests {backtest_ids} "
                f"and predictions {prediction_ids}; delete those first"
            )
        storage_uri = self.session.exec(select(DataSet.storage_uri).where(DataSet.id == item_id)).first()
        # Bulk statements: session.delete would load every observation through the cascade (CLIM-2158).
        self.session.exec(delete(Observation).where(col(Observation.dataset_id) == item_id))
        self.session.exec(delete(DataSet).where(col(DataSet.id) == item_id))
        self.session.commit()
        # After the row is gone, so a dataset never points at removed files. A folder that cannot be
        # removed here is reported by orphan_dataset_folders at the next startup.
        if storage_uri:
            dataset_store.remove_dataset_folder(storage_uri)

    def orphan_dataset_folders(self) -> list[Path]:
        """Dataset folders that no dataset row points at; see ``dataset_store.orphan_folders``."""
        storage_uris = self.session.exec(select(DataSet.storage_uri).where(col(DataSet.storage_uri).is_not(None))).all()
        return dataset_store.orphan_folders(uri for uri in storage_uris if uri)

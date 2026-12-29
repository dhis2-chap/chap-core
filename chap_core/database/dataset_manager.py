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

from sqlalchemy import delete
from sqlmodel import col, select

from chap_core.api_types import FeatureCollectionModel
from chap_core.assessment.target_mask import (
    MASK_INDICATOR_FIELD,
    check_target_column_allows_masking,
    without_mask_indicator,
)
from chap_core.database.base_tables import utc_now
from chap_core.datatypes import FullData, create_tsdataclass
from chap_core.file_io.dataset_files import DatasetFileMetadata, DatasetInfo, columns_with_data_sources
from chap_core.geometry import Polygons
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


def period_type_of(period: TimePeriod) -> str:
    """Stored `DataSet.period_type` for a dataset whose periods are like ``period``."""
    if isinstance(period, Month):
        return "month"
    if isinstance(period, Week):
        return "week"
    raise ValueError(f"Unsupported period type: {type(period).__name__}")


class DataSetFilesMissingError(FileNotFoundError):
    """Raised when reading a stored dataset whose observations file is not in the data directory.

    The dataset's row is there but its folder is not: removed outside Chap, or not restored with
    the database. Restoring the folder makes the dataset readable again; deleting the dataset works too.
    """

    def __init__(self, dataset_id: int, storage_path: str):
        super().__init__(
            f"The files of dataset {dataset_id} are missing from the data directory ({storage_path}). "
            "Restore its folder from a backup, or delete the dataset."
        )
        self.dataset_id = dataset_id
        self.storage_path = storage_path


class DataSetWithoutFilesError(RuntimeError):
    """Raised when reading a stored dataset whose row points at no files; see ``DataSetManager.datasets_without_files``."""

    def __init__(self, dataset_id: int):
        super().__init__(
            f"Dataset {dataset_id} has no files: an older version of Chap saved it after the upgrade moved the "
            "datasets to files, or its file location was cleared. Import it again and delete this one."
        )
        self.dataset_id = dataset_id


def _observations_path(dataset_id: int, storage_path: str | None) -> Path:
    """A stored dataset's observations file.

    Raises:
        DataSetWithoutFilesError: the dataset is not stored as files.
        DataSetFilesMissingError: the file is not there.
    """
    if not storage_path:
        raise DataSetWithoutFilesError(dataset_id)
    path = dataset_store.observations_file(storage_path)
    if not path.is_file():
        raise DataSetFilesMissingError(dataset_id, storage_path)
    return path


def file_metadata_of(dataset: DataSetInfo, metadata: DatasetFileMetadata) -> DatasetFileMetadata:
    """The metadata a dataset's file must carry: the settings on its row, and the rest from ``metadata``.

    The row holds the name, target column, masked ranges and data sources. The other column details and
    the provenance are only in the file.
    """
    return DatasetFileMetadata(
        dataset=DatasetInfo(
            name=dataset.name, target_column=dataset.target_column, masked_ranges=dataset.masked_ranges or []
        ),
        columns=columns_with_data_sources(metadata.columns, dataset.data_sources),
        provenance=metadata.provenance,
    )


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
        self,
        dataset_info: DataSetCreateInfo,
        orig_dataset: _DataSet,
        polygons: str | FeatureCollectionModel | None,
        created_manually: bool = False,
        file_metadata: DatasetFileMetadata | None = None,
    ):
        """
        Add a dataset to the database. The dataset is provided as a spatio-temporal dataclass.
        The polygons should be provided as a geojson feature collection, as text or already parsed.
        The dataset_info should contain information about the dataset, such as its name and data sources.
        The file_metadata is that of an uploaded file; its column details and provenance are kept in the stored file.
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
        return self._save_as_files(full_info, orig_dataset, polygons, file_metadata or DatasetFileMetadata())

    def _save_as_files(
        self,
        full_info: DataSetInfo,
        orig_dataset: _DataSet,
        polygons: str | FeatureCollectionModel | None,
        file_metadata: DatasetFileMetadata,
    ) -> int:
        """Write the dataset's folder, then commit the row that points at it.

        A failure before the commit removes the folder again. A failed commit keeps it, since the
        row may have committed before the error; a folder no row points at is reported, never removed.
        """
        # Parsing the geometry of thousands of locations takes seconds, so parsed polygons are used as they are.
        geojson = polygons.model_dump_json() if isinstance(polygons, FeatureCollectionModel) else polygons
        if isinstance(polygons, str):
            polygons = FeatureCollectionModel.model_validate_json(polygons) if polygons else None
        stored = dataset_store.write_dataset_folder(
            orig_dataset,
            polygons,
            file_metadata_of(full_info, file_metadata),
        )
        try:
            dataset = DataSet(
                geojson=geojson,
                storage_path=stored.storage_path,
                sha256=stored.sha256,
                spec_version=stored.spec_version,
                **full_info.model_dump(),
            )
            self.session.add(dataset)
        except BaseException:
            self.session.rollback()
            dataset_store.remove_dataset_folder(stored.storage_path)
            raise
        try:
            self.session.commit()
        except BaseException:
            # The row may have committed before the error, so its folder stays. One that no row
            # points at is reported by orphan_dataset_folders, never removed.
            self.session.rollback()
            logger.warning("Saving a dataset failed at commit; its folder %s is kept", stored.storage_path)
            raise
        assert dataset.id is not None
        return dataset.id

    def _observations_file(self, dataset_id: int) -> Path | None:
        """The observations file of a dataset, or ``None`` for an unknown dataset.

        Raises:
            DataSetFilesMissingError: the dataset is known but its file is missing.
        """
        found = self.session.exec(select(DataSet.id, DataSet.storage_path).where(DataSet.id == dataset_id)).first()
        if found is None:
            return None
        return _observations_path(dataset_id, found[1])

    def file_metadata(self, dataset_id: int) -> DatasetFileMetadata:
        """The metadata in a stored dataset's observations file; the defaults for an unknown dataset.

        Raises:
            DataSetFilesMissingError: the dataset is known but its file is missing.
        """
        path = self._observations_file(dataset_id)
        return dataset_file_reader.file_metadata(path) if path else DatasetFileMetadata()

    def stored_files(self, dataset_id: int) -> tuple[Path, Path]:
        """The observations and the locations file of a stored dataset.

        Raises:
            ValueError: no dataset has this id.
            DataSetFilesMissingError: one of the files is missing.
        """
        dataset = self.find_by_id(dataset_id)
        if dataset is None:
            raise ValueError(f"Dataset with id {dataset_id} not found")
        observations = _observations_path(dataset_id, dataset.storage_path)
        locations = observations.with_name(dataset_store.LOCATIONS_FILE)
        if not locations.is_file():
            raise DataSetFilesMissingError(dataset_id, cast("str", dataset.storage_path))
        return observations, locations

    def observations(
        self,
        dataset_id: int,
        *,
        periods: list[str] | None = None,
        period_range: tuple[str, str] | None = None,
        org_units: list[str] | None = None,
        feature_names: list[str] | None = None,
    ) -> list[ObservationBase]:
        """Read raw observations for a dataset, optionally filtered, by location, then feature, then period.

        Unlike :meth:`to_dataset` this does not build a ``_DataSet`` domain object,
        so the selected periods do not need to be consecutive (an explicit, possibly
        non-contiguous ``periods`` list is allowed). Returns an empty list if the
        dataset does not exist or nothing matches the filters.
        """
        path = self._observations_file(dataset_id)
        if path is None:
            return []
        return dataset_file_reader.observations(
            path, periods=periods, period_range=period_range, org_units=org_units, feature_names=feature_names
        )

    def missing_value_counts(self, dataset_id: int) -> dict[str, int]:
        """Count the missing (``None`` or NaN) values of each feature.

        Features without a missing value are left out.
        """
        path = self._observations_file(dataset_id)
        return dataset_file_reader.missing_value_counts(path) if path else {}

    def feature_values(
        self,
        dataset_id: int,
        feature_name: str,
        *,
        org_units: list[str] | None = None,
        start_period: str | None = None,
        end_period: str | None = None,
    ) -> list[tuple[str, str, float | None]]:
        """Read ``(period, org_unit, value)`` rows of one feature as plain tuples, in location and period order.

        ``start_period`` and ``end_period`` are inclusive period ids in the stored form (``2023W01``,
        ``202301``). Ids of one period type sort as strings, so the range is a string compare.
        """
        path = self._observations_file(dataset_id)
        if path is None:
            return []
        return dataset_file_reader.feature_values(
            path, feature_name, org_units=org_units, start_period=start_period, end_period=end_period
        )

    def summed_feature_values(
        self,
        dataset_id: int,
        feature_name: str,
        *,
        start_period: str | None = None,
        end_period: str | None = None,
    ) -> list[tuple[str, float]]:
        """Sum one feature over all org units per period.

        Missing and NaN values count as 0, so a period where every value is missing sums to 0.
        Periods come in the order they first appear in the file. The optional inclusive period range is
        applied before summing, as in :meth:`feature_values`.
        """
        path = self._observations_file(dataset_id)
        if path is None:
            return []
        return dataset_file_reader.summed_feature_values(
            path, feature_name, start_period=start_period, end_period=end_period
        )

    def any_period(self, dataset_id: int) -> str | None:
        """One stored period id of the dataset, or None if it has no observations."""
        path = self._observations_file(dataset_id)
        return dataset_file_reader.any_period(path) if path else None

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
        wide = dataset_file_reader.read_wide(
            _observations_path(dataset_id, dataset.storage_path),
            period_range=period_range,
            org_units=org_units,
            feature_names=feature_names,
        )
        # The key columns come back even when no feature asked for is in the file.
        no_features = feature_names is not None and not set(feature_names) & set(wide.columns)
        if wide.empty or no_features:
            raise ValueError(f"No observations found for dataset {dataset_id} matching the given filters")
        return self._with_polygons(_DataSet.from_pandas(wide, dataclass), dataset)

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
        storage_path = self.session.exec(select(DataSet.storage_path).where(DataSet.id == item_id)).first()
        # Bulk statements: session.delete would load every observation through the cascade (CLIM-2158).
        self.session.exec(delete(Observation).where(col(Observation.dataset_id) == item_id))
        self.session.exec(delete(DataSet).where(col(DataSet.id) == item_id))
        self.session.commit()
        # After the row is gone, so a dataset never points at removed files. A folder that cannot be
        # removed here is reported by orphan_dataset_folders at the next startup.
        if storage_path:
            try:
                dataset_store.remove_dataset_folder(storage_path)
            except ValueError:
                # The delete has committed; a path outside the datasets folder is only logged.
                logger.exception(
                    "Dataset %d was deleted, but its storage path %r is not one Chap removes", item_id, storage_path
                )

    def stored_paths(self) -> list[str]:
        """The ``storage_path`` of every dataset stored as files."""
        paths = self.session.exec(select(DataSet.storage_path).where(col(DataSet.storage_path).is_not(None))).all()
        return [path for path in paths if path]

    def datasets_without_files(self) -> list[int]:
        """The ids of datasets whose row points at no files, so they cannot be read.

        The upgrade moves every dataset to files once. An older worker still running after that saves
        its datasets as observation rows, which nothing moves.
        """
        rows = self.session.exec(select(DataSet.id, DataSet.storage_path).order_by(col(DataSet.id))).all()
        return [dataset_id for dataset_id, path in rows if dataset_id is not None and not path]

    def orphan_dataset_folders(self) -> list[Path]:
        """Dataset folders that no dataset row points at; see ``dataset_store.orphan_folders``."""
        return dataset_store.orphan_folders(self.stored_paths())

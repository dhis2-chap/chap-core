"""Seed datasets in tests from a list of observations, in memory or stored as files."""

from collections.abc import Iterable

import pandas as pd
from sqlmodel import col, select

from chap_core.api_types import FeatureCollectionModel
from chap_core.database import dataset_store
from chap_core.database.dataset_manager import file_metadata_of
from chap_core.database.dataset_tables import DataSet, ObservationBase, attach_observations, attached_observations
from chap_core.file_io.dataset_files import DatasetFileMetadata


def dataset_with(observations: Iterable[ObservationBase], **fields) -> DataSet:
    """A dataset in memory that holds ``observations``; ``store_datasets`` writes them once its row is saved."""
    dataset = DataSet(**fields)
    attach_observations(dataset, observations)
    return dataset


def _wide(dataset: DataSet) -> pd.DataFrame:
    """The attached observations with one column per feature, the covariates first."""
    values = {(o.org_unit, o.period, o.feature_name): o.value for o in attached_observations(dataset)}
    features = list(dict.fromkeys([*dataset.covariates, *sorted({str(feature) for _, _, feature in values})]))
    rows = sorted({(location, period) for location, period, _ in values})
    frame = pd.DataFrame(rows, columns=["location", "time_period"]).astype("string")
    for feature in features:
        frame[feature] = pd.Series([values.get((*row, feature)) for row in rows], dtype=float)
    return frame


def store_datasets(session) -> None:
    """Write the files of every saved dataset that has none yet, and commit.

    A dataset without attached observations gets empty files.
    """
    for dataset in session.exec(select(DataSet).where(col(DataSet.storage_path).is_(None))).all():
        polygons = FeatureCollectionModel.model_validate_json(dataset.geojson) if dataset.geojson else None
        metadata = file_metadata_of(dataset, DatasetFileMetadata())
        stored = dataset_store.write_frame_folder(_wide(dataset), polygons, metadata)
        dataset.storage_path, dataset.sha256 = stored.storage_path, stored.sha256
        dataset.spec_version = stored.spec_version
        session.add(dataset)
    session.commit()

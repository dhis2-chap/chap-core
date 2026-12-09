"""Move datasets stored as observation rows over to files, when Chap starts after an upgrade (CLIM-2155).

Each dataset keeps its row and its id, so backtests, predictions and prediction setups keep
pointing at it; only ``storage_path``, ``sha256`` and ``spec_version`` are filled in. The rows are
turned straight into the wide observations file, without the checks an import runs, so a dataset
that reads today moves as it is. Its observation rows are deleted in the same transaction that
points the row at its files; going back to an older version means restoring a backup.
"""

import logging

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sqlalchemy import delete
from sqlmodel import Session, col, select

from chap_core.api_types import FeatureCollectionModel
from chap_core.file_io.dataset_files import DatasetInfo

from . import dataset_store
from .dataset_tables import DataSet, Observation

logger = logging.getLogger(__name__)

KEY = ["location", "time_period", "feature_name"]


class DatasetMoveError(RuntimeError):
    """One or more datasets could not be moved to files."""


def datasets_to_move(session: Session) -> list[int]:
    """Ids of the datasets still stored as observation rows, oldest first."""
    ids = session.exec(select(DataSet.id).where(col(DataSet.storage_path).is_(None)).order_by(col(DataSet.id)))
    return [dataset_id for dataset_id in ids if dataset_id is not None]


def move_all(session: Session) -> int:
    """Move every dataset still stored as rows, one at a time, and return how many moved.

    A dataset that fails does not stop the others. Once all have been tried, the failures are
    raised together, so Chap does not start with datasets it cannot read.

    Raises:
        DatasetMoveError: a dataset could not be moved; each one is named with its reason.
    """
    ids = datasets_to_move(session)
    if not ids:
        return 0
    logger.info(
        "Moving %d dataset(s) stored as observation rows to files in %s", len(ids), dataset_store.datasets_dir()
    )
    failures = []
    for number, dataset_id in enumerate(ids, start=1):
        logger.info("Moving dataset %d (%d of %d)", dataset_id, number, len(ids))
        try:
            move_dataset(session, dataset_id)
        except Exception as error:
            session.rollback()
            logger.exception("Dataset %d could not be moved to files", dataset_id)
            failures.append(f"dataset {dataset_id}: {error}")
    if failures:
        raise DatasetMoveError(
            f"{len(failures)} of {len(ids)} dataset(s) could not be moved to files: " + "; ".join(failures)
        )
    logger.info("Moved %d dataset(s) to files", len(ids))
    return len(ids)


def move_dataset(session: Session, dataset_id: int) -> None:
    """Write one dataset's rows as its folder, check the files, then point its row at them, delete the rows and commit.

    A value stored twice for the same location, period and feature keeps the one stored last, and
    is logged. A failed commit leaves the folder, which is reported as unclaimed, never removed.
    """
    dataset = session.get(DataSet, dataset_id)
    if dataset is None or dataset.storage_path:
        return
    rows = session.connection().execute(
        select(Observation.org_unit, Observation.period, Observation.feature_name, Observation.value)
        .where(Observation.dataset_id == dataset_id)
        .order_by(col(Observation.id))
    )
    frame = pd.DataFrame.from_records([tuple(row) for row in rows], columns=[*KEY, "value"])
    frame["value"] = frame["value"].astype(float)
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
    stored = dataset_store.write_frame_folder(
        observations,
        FeatureCollectionModel.model_validate_json(dataset.geojson) if dataset.geojson else None,
        DatasetInfo(name=dataset.name, target_column=dataset.target_column, masked_ranges=dataset.masked_ranges or []),
    )
    _check_folder(stored.storage_path, observations, int(frame["value"].notna().sum()))
    dataset.storage_path = stored.storage_path
    dataset.sha256 = stored.sha256
    dataset.spec_version = stored.spec_version
    session.add(dataset)
    session.exec(delete(Observation).where(col(Observation.dataset_id) == dataset_id))
    session.commit()


def _wide(frame: pd.DataFrame, covariates: list[str]) -> pd.DataFrame:
    """One row per location and period and one column per feature, the covariates first, in their stored order."""
    features = [*covariates, *sorted(set(frame["feature_name"]) - set(covariates))]
    if frame.empty:
        return pd.DataFrame({"location": [], "time_period": [], **{name: pd.Series(dtype=float) for name in features}})
    wide = frame.pivot(index=["location", "time_period"], columns="feature_name", values="value")
    wide = wide.reindex(columns=features).astype(float).reset_index()
    wide.columns.name = None
    return wide


def _check_folder(storage_path: str, observations: pd.DataFrame, values: int) -> None:
    """Fail unless the written file holds every location and period, and as many values as the rows."""
    table = pq.read_table(dataset_store.observations_file(storage_path))
    features = [name for name in table.column_names if name not in ("location", "time_period")]
    written = sum(
        len(table) - table.column(name).null_count - int(pc.sum(pc.is_nan(table.column(name))).as_py() or 0)
        for name in features
    )
    if len(table) != len(observations) or written != values:
        dataset_store.remove_dataset_folder(storage_path)
        raise ValueError(
            f"the written file holds {len(table)} rows and {written} values, "
            f"where the dataset has {len(observations)} rows and {values} values"
        )

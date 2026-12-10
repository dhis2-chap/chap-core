"""The evaluation setup of a backtest, independent of where the dataset and the results are stored."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from chap_core.api_types import BacktestParams
from chap_core.assessment.target_mask import check_mask_outside_evaluation_window
from chap_core.datatypes import create_tsdataclass
from chap_core.spatio_temporal_data.temporal_dataclass import DataSet

if TYPE_CHECKING:
    from typing import Self

logger = logging.getLogger(__name__)

DEFAULT_TARGET_COLUMN = "disease_cases"


def check_target_column(dataset: DataSet, column: str) -> None:
    """Raise if the dataset has no `column` to use as the target."""
    if column not in dataset.field_names():
        raise ValueError(f"Dataset has no target column {column!r}")


def use_as_disease_cases(dataset: DataSet, column: str) -> DataSet:
    """Expose `column` as `disease_cases` for models and scoring, dropping the original one."""
    if column == DEFAULT_TARGET_COLUMN:
        return dataset
    fields = {name: name for name in dataset.field_names() if name not in (column, DEFAULT_TARGET_COLUMN)}
    fields[DEFAULT_TARGET_COLUMN] = column
    data_class = create_tsdataclass(list(fields))
    return DataSet(
        {
            location: data_class(data.time_period, **{new: getattr(data, old) for new, old in fields.items()})
            for location, data in dataset.items()
        },
        polygons=dataset.polygons,
        metadata=dataset.metadata,
    )


def validate_and_filter_dataset_for_evaluation(
    dataset: DataSet, target_name: str, n_periods: int, n_splits: int, stride: int
) -> DataSet:
    """Drop the org units with no target data before the evaluation window, which no model can train on."""
    evaluation_length = n_periods + (n_splits - 1) * stride
    new_data: dict = {}
    rejected: list[str] = []
    for location, data in dataset.items():
        training_target = getattr(data, target_name)[:-evaluation_length]
        if np.any(np.logical_not(np.isnan(training_target))):
            new_data[location] = data
        else:
            rejected.append(location)

    if rejected:
        logger.warning(f"Rejected regions: {rejected} due to missing target values for the whole training period")
    logger.info(f"Remaining regions: {list(new_data.keys())} with {len(new_data)} entries")

    return DataSet(new_data, metadata=dataset.metadata, polygons=dataset.polygons)


def _evaluated_dataset(dataset: DataSet, params: BacktestParams, target_column: str) -> DataSet:
    check_target_column(dataset, target_column)
    check_mask_outside_evaluation_window(dataset, params.n_periods, params.n_splits, params.stride)
    dataset = validate_and_filter_dataset_for_evaluation(
        dataset,
        target_name=target_column,
        n_periods=params.n_periods,
        n_splits=params.n_splits,
        stride=params.stride,
    )
    if not list(dataset.locations()):
        raise ValueError(
            "No org unit has target data left to train on: the evaluation window "
            f"(n_periods={params.n_periods}, n_splits={params.n_splits}, stride={params.stride}) "
            "covers the whole dataset."
        )
    return dataset


class EvaluationSetup(BaseModel):
    """What a backtest scores on a dataset: the parameters, the target and the org units evaluated.

    Two evaluations of the same dataset under equal setups are comparable. Which dataset it is
    belongs to the storage: a database id on `BacktestSpecification`, a file for the CLI.
    """

    model_config = ConfigDict(frozen=True)

    params: BacktestParams = Field(default_factory=BacktestParams)
    target_column: str = DEFAULT_TARGET_COLUMN
    org_units: list[str] = Field(
        description="Org units evaluated: the dataset's units minus those with no target data to train on."
    )

    @classmethod
    def resolve(
        cls, dataset: DataSet, params: BacktestParams, target_column: str = DEFAULT_TARGET_COLUMN
    ) -> tuple[DataSet, Self]:
        """Check `dataset` against the parameters and return the dataset to evaluate with its setup.

        Raises ValueError if the target column is missing, a masked period falls in the evaluation
        window, or no org unit has target data left to train on.
        """
        dataset = _evaluated_dataset(dataset, params, target_column)
        return dataset, cls(params=params, target_column=target_column, org_units=list(dataset.locations()))

    def apply(self, dataset: DataSet) -> DataSet:
        """Return the dataset to evaluate under this setup.

        Raises ValueError as `resolve` does, and if the dataset no longer gives the setup's org units.
        """
        dataset = _evaluated_dataset(dataset, self.params, self.target_column)
        evaluated = set(dataset.locations())
        expected = set(self.org_units)
        if evaluated != expected:
            differences = [
                f"{label}: {sorted(org_units)}"
                for label, org_units in (
                    ("in the setup but not evaluated in the dataset", expected - evaluated),
                    ("evaluated in the dataset but not in the setup", evaluated - expected),
                )
                if org_units
            ]
            raise ValueError("Dataset org units do not match the evaluation setup. " + "; ".join(differences))
        return dataset

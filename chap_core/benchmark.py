"""Benchmarks: a directory with a ``benchmark.yaml`` naming a dataset and the evaluation setup models are compared under.

``chap benchmark init`` creates one. Every ``chap benchmark run`` evaluates a model under the setup,
writes the result to ``evaluations/`` and adds a line to ``evaluations.jsonl``, so the file lists
every evaluation made on the benchmark.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from chap_core.api_types import BacktestParams  # noqa: TC001  (pydantic resolves the annotation at runtime)
from chap_core.assessment.evaluation_metadata import EvaluatedModel  # noqa: TC001  (pydantic resolves the annotation at runtime)
from chap_core.assessment.evaluation_setup import EvaluationSetup
from chap_core.database.base_tables import UtcDatetime  # noqa: TC001  (pydantic resolves the annotation at runtime)
from chap_core.exceptions import ChapBenchmarkError
from chap_core.project import model_label

if TYPE_CHECKING:
    from chap_core.assessment.benchmark_results import BenchmarkResults
    from chap_core.assessment.selection_bias import SelectionBiasAnalysis
    from chap_core.spatio_temporal_data.temporal_dataclass import DataSet

BENCHMARK_FILE = "benchmark.yaml"
EVALUATIONS_FILE = "evaluations.jsonl"
EVALUATIONS_DIR = "evaluations"


class BenchmarkSpecification(BaseModel):
    """The contents of ``benchmark.yaml``: the dataset and the evaluation setup every model is run under."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_csv: str = Field(
        description="Path to the dataset CSV. A relative path is relative to the benchmark directory."
    )
    dataset_sha256: str = Field(description="SHA-256 of the dataset CSV when the benchmark was created.")
    backtest_params: BacktestParams
    org_units: list[str] = Field(description="Org units evaluated, as resolved when the benchmark was created.")

    @property
    def setup(self) -> EvaluationSetup:
        return EvaluationSetup(params=self.backtest_params, org_units=self.org_units)


class BenchmarkEvaluation(BaseModel):
    """One line of ``evaluations.jsonl``: an evaluation made on the benchmark."""

    file: str = Field(description="Path to the evaluation NetCDF file, relative to the benchmark directory.")
    model: EvaluatedModel | None = None
    chap_version: str | None = None
    created: UtcDatetime | None = None
    metrics: dict[str, float] = Field(default_factory=dict, description="Aggregated value of each metric.")


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _stored_path(path: Path, root: Path) -> str:
    """A file inside or next to the benchmark directory relative to it, so the two can be moved together."""
    if path.is_relative_to(root.parent):
        return Path(os.path.relpath(path, root)).as_posix()
    return str(path)


@dataclass(frozen=True)
class Benchmark:
    """A benchmark directory and the specification read from its ``benchmark.yaml``."""

    root: Path
    specification: BenchmarkSpecification

    @classmethod
    def create(cls, root: Path, dataset_csv: Path, dataset: DataSet, backtest_params: BacktestParams) -> Benchmark:
        """Write ``benchmark.yaml`` in ``root`` for ``dataset``, which is ``dataset_csv`` loaded.

        Raises ChapBenchmarkError if ``root`` already holds a benchmark or the dataset cannot be
        evaluated with the parameters.
        """
        root = root.resolve()
        if (root / BENCHMARK_FILE).exists():
            raise ChapBenchmarkError(f"{root / BENCHMARK_FILE} already exists")
        try:
            _, setup = EvaluationSetup.resolve(dataset, backtest_params)
        except ValueError as e:
            raise ChapBenchmarkError(str(e)) from e
        specification = BenchmarkSpecification(
            dataset_csv=_stored_path(dataset_csv.resolve(), root),
            dataset_sha256=file_sha256(dataset_csv),
            backtest_params=setup.params,
            org_units=setup.org_units,
        )
        root.mkdir(parents=True, exist_ok=True)
        (root / BENCHMARK_FILE).write_text(
            yaml.safe_dump(specification.model_dump(), sort_keys=False), encoding="utf-8"
        )
        return cls(root=root, specification=specification)

    @classmethod
    def load(cls, root: Path) -> Benchmark:
        """Read ``benchmark.yaml`` in ``root``. Raises ChapBenchmarkError when it cannot be read or is not valid."""
        path = root / BENCHMARK_FILE
        if not path.is_file():
            raise ChapBenchmarkError(f"{root.resolve()} is not a benchmark directory: it has no {BENCHMARK_FILE}")
        try:
            specification = BenchmarkSpecification.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        except (OSError, yaml.YAMLError, ValidationError) as e:
            raise ChapBenchmarkError(f"Could not read {path}: {e}") from e
        return cls(root=root.resolve(), specification=specification)

    @property
    def dataset_csv(self) -> Path:
        return self.root / self.specification.dataset_csv

    def check_dataset_unchanged(self) -> None:
        """Raise ChapBenchmarkError if the dataset CSV is missing or is not the file the benchmark was created with."""
        if not self.dataset_csv.is_file():
            raise ChapBenchmarkError(f"The benchmark's dataset {self.dataset_csv} does not exist")
        if file_sha256(self.dataset_csv) != self.specification.dataset_sha256:
            raise ChapBenchmarkError(
                f"{self.dataset_csv} has changed since the benchmark was created, so new evaluations would not be "
                "comparable with the ones made so far. Restore the file, or create a new benchmark for the new data."
            )

    def evaluated_dataset(self, dataset: DataSet) -> DataSet:
        """The part of ``dataset`` the benchmark evaluates. Raises ChapBenchmarkError if it does not fit the setup."""
        try:
            return self.specification.setup.apply(dataset)
        except ValueError as e:
            raise ChapBenchmarkError(str(e)) from e

    def new_evaluation_file(self, model_name: str) -> Path:
        """A new path in ``evaluations/`` for an evaluation of ``model_name``."""
        # The random part keeps two runs started in the same second from writing the same file.
        stamp = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        return self.root / EVALUATIONS_DIR / f"{model_label(model_name)}-{stamp}.nc"

    def register(self, evaluation_file: Path) -> BenchmarkEvaluation:
        """Add the evaluation in ``evaluation_file`` to ``evaluations.jsonl``."""
        from chap_core.assessment.evaluation import Evaluation
        from chap_core.assessment.metrics import compute_all_aggregated_metrics

        evaluation = Evaluation.from_file(evaluation_file)
        metadata = evaluation.metadata
        entry = BenchmarkEvaluation(
            file=evaluation_file.resolve().relative_to(self.root).as_posix(),
            # The model information is for model cards and stays in the NetCDF file.
            model=metadata.model.model_copy(update={"info": None}) if metadata.model else None,
            chap_version=metadata.chap_version,
            created=metadata.created,
            metrics=compute_all_aggregated_metrics(evaluation),
        )
        with (self.root / EVALUATIONS_FILE).open("a", encoding="utf-8") as file:
            file.write(entry.model_dump_json() + "\n")
        return entry

    def evaluations(self) -> list[BenchmarkEvaluation]:
        """Every evaluation registered on the benchmark, oldest first."""
        path = self.root / EVALUATIONS_FILE
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
        return [BenchmarkEvaluation.model_validate_json(line) for line in lines if line.strip()]

    def results(self) -> BenchmarkResults:
        """The newest evaluation of each model and configuration on the benchmark, as results to analyse."""
        from chap_core.assessment.benchmark_results import BenchmarkEntry, BenchmarkResults
        from chap_core.assessment.evaluation import Evaluation

        newest: dict[tuple[str, str], BenchmarkEvaluation] = {}
        for evaluation in self.evaluations():
            if evaluation.model is not None:
                key = (evaluation.model.name, json.dumps(evaluation.model.configuration, sort_keys=True))
                newest[key] = evaluation

        def entry(name: str, evaluation: BenchmarkEvaluation) -> BenchmarkEntry:
            path = self.root / evaluation.file
            return BenchmarkEntry(model=name, reference=evaluation, load=lambda: Evaluation.from_file(path).to_cells())

        return BenchmarkResults(
            self.specification.backtest_params, [entry(name, evaluation) for (name, _), evaluation in newest.items()]
        )

    def selection_bias(
        self, baseline_model: str, metric_id: str, horizon_distance: int | None = None
    ) -> tuple[list[BenchmarkEvaluation], SelectionBiasAnalysis]:
        """Estimate how much picking the best model on the benchmark flatters it.

        The candidates are the newest evaluation of each model and configuration, except the
        baseline's. Returns them with the analysis, whose indices follow the candidates.

        Raises ChapBenchmarkError if the baseline has not been evaluated on the benchmark, fewer than
        two other models have, or the estimate cannot be made on the benchmark's split points.
        """
        from chap_core.assessment.selection_bias import (
            SelectionBiasError,
            calculate_selection_bias,
            selection_bias_metric,
        )

        results = self.results()
        evaluated = sorted({entry.model for entry in results.entries})
        if baseline_model not in evaluated:
            raise ChapBenchmarkError(
                f"The baseline '{baseline_model}' has not been evaluated on the benchmark. Models evaluated: {evaluated}"
            )
        if len(results.candidates(baseline_model)) < 2:
            raise ChapBenchmarkError(
                f"Need at least 2 models on the benchmark besides the baseline, found "
                f"{len(results.candidates(baseline_model))}"
            )
        try:
            entries, analysis = calculate_selection_bias(
                results, selection_bias_metric(metric_id), baseline_model, horizon_distance
            )
        except SelectionBiasError as e:
            raise ChapBenchmarkError(str(e)) from e
        return [entry.reference for entry in entries], analysis

"""Common helper functions shared across CLI commands."""

from __future__ import annotations

import logging
import re
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Iterator

    import pandas as pd

    from chap_core.api_types import RunConfig
    from chap_core.database.dataset_tables import DataConfiguration
    from chap_core.database.model_templates_and_config_tables import ModelConfiguration
    from chap_core.external.model_configuration import ModelTemplateConfigV2
    from chap_core.file_io.dataset_files import DatasetFileMetadata
    from chap_core.models.external_model import ExternalModel
    from chap_core.models.model_template import ModelTemplate
    from chap_core.spatio_temporal_data.temporal_dataclass import DataSet
    from chap_core.time_period import TimePeriod

logger = logging.getLogger(__name__)

_RELATIVE_PERIOD_RE = re.compile(r"[+-]\d+")


def resolve_period_arg(value: str, available_periods: Any, arg_name: str) -> TimePeriod:
    """Resolve a period CLI argument to a TimePeriod.

    `value` is either an exact period string (e.g. "2023-01", "2023W01", "2023"), or a relative
    index into the sorted unique periods in `available_periods`:
      - "-n": the n-th period from the end (n >= 1; "-1" is the last period).
      - "+n": the n-th period from the start (n >= 1; "+1" is the first period).

    Logs the resolved period at INFO level.
    """
    from typing import cast

    from chap_core.time_period import TimePeriod

    stripped = value.strip()
    if _RELATIVE_PERIOD_RE.fullmatch(stripped):
        sign, n = stripped[0], int(stripped[1:])
        if n < 1:
            raise ValueError(f"{arg_name}: relative period index must be at least 1 (got '{value}')")
        all_periods = sorted(available_periods)
        sorted_periods = [p for i, p in enumerate(all_periods) if i == 0 or p != all_periods[i - 1]]
        if not sorted_periods:
            raise ValueError(f"{arg_name}: no periods available in dataset to resolve '{value}' against")
        if n > len(sorted_periods):
            raise ValueError(
                f"{arg_name}: only {len(sorted_periods)} distinct periods in dataset, cannot resolve '{value}'"
            )
        resolved: TimePeriod = sorted_periods[-n] if sign == "-" else sorted_periods[n - 1]
        logger.info("%s: resolved relative period '%s' to %s", arg_name, value, resolved)
        return resolved

    resolved = cast("TimePeriod", TimePeriod.parse(stripped))
    logger.info("%s: resolved to period %s", arg_name, resolved)
    return resolved


def get_model(
    configuration: str | None,
    ignore_environment: bool,
    is_chapkit_model: bool,
    name: str,
    run_directory_type: Literal["latest", "timestamp", "use_existing"] | None,
) -> Any:
    from chap_core.models.model_template import ModelTemplate
    from chap_core.models.utils import CHAP_RUNS_DIR

    template = ModelTemplate.from_directory_or_github_url(
        name,
        base_working_dir=CHAP_RUNS_DIR,
        ignore_env=ignore_environment,
        run_dir_type=run_directory_type,
        is_chapkit_model=is_chapkit_model,
    )
    logger.info(f"Model template loaded: {template}")
    model_config = get_configuration(Path(configuration) if configuration is not None else None)

    model = template.get_model(model_config)  # type: ignore[arg-type]
    model = model()
    return model


def save_results(report_filename: str, results_dict: dict[Any, Any]) -> None:
    import pandas as pd

    data: list[list[Any]] = []
    full_data: dict[Any, pd.DataFrame] = {}
    first_model = True
    for key, value in results_dict.items():
        aggregate_metric_dist = value[0]
        row: list[Any] = [key, *aggregate_metric_dist.values()]
        if first_model:
            data.append(["Model", *list(aggregate_metric_dist.keys())])
            first_model = False
        data.append(row)
        full_data[key] = pd.DataFrame(value[1])

    dataframe = pd.DataFrame(data)
    csvname = Path(report_filename).with_suffix(".csv")
    for i, (model_name, results) in enumerate(full_data.items()):
        csvname_full = Path(report_filename).with_suffix(f".{i}.csv")
        results.to_csv(csvname_full, index=False)
        logger.info(f"Wrote detailed results for {model_name} to {csvname_full}")

    dataframe.to_csv(csvname, index=False, header=False)
    logger.info(f"Evaluation complete. Results saved to {csvname}")


def create_model_lists(model_configuration_yaml: str | None, model_name: str) -> tuple[list[str | None], list[str]]:
    model_configuration_yaml_list: list[str | None]
    if "," in model_name:
        model_list = model_name.split(",")
        model_configuration_yaml_list = [None for _ in model_list]
        if model_configuration_yaml is not None:
            model_configuration_yaml_list = list(model_configuration_yaml.split(","))
            assert len(model_list) == len(model_configuration_yaml_list), (
                "Number of model configurations does not match number of models"
            )
    else:
        model_list = [model_name]
        model_configuration_yaml_list = [model_configuration_yaml]
    return model_configuration_yaml_list, model_list


def is_parquet_file(path: Path) -> bool:
    """Whether `path` is a Parquet file, recognised by its first bytes as the upload endpoint does.

    Raises ValueError for a file named ``.parquet`` that is not Parquet, rather than reading it as a CSV.
    """
    from chap_core.file_io.dataset_files import PARQUET_MAGIC

    with open(path, "rb") as f:
        found = f.read(len(PARQUET_MAGIC)) == PARQUET_MAGIC
    if not found and path.suffix.lower() == ".parquet":
        raise ValueError(f"{path} is not a Parquet file: it does not start with the bytes {PARQUET_MAGIC!r}")
    return found


def locations_file_names(observations_name: str) -> list[str]:
    """The names a Parquet observations file's locations file may have, most preferred first.

    The last ``observations`` in the file name is replaced by ``locations``, with a ``.parquet``
    (GeoParquet) or ``.geojson`` extension: ``laos_observations.parquet`` pairs with
    ``laos_locations.parquet`` or ``laos_locations.geojson``. A name without ``observations`` has none.
    """
    stem = Path(observations_name).stem
    head, found, tail = stem.rpartition("observations")
    if not found:
        return []
    return [f"{head}locations{tail}{suffix}" for suffix in (".parquet", ".geojson")]


def resolve_csv_path(dataset_csv: str | Path, find_locations: bool = True) -> tuple[Path, Path | None]:
    """If dataset_csv is a URL, download it and return local path + optional locations path.

    With `find_locations` False (the locations file is given separately), only the dataset is downloaded.

    For local paths, returns the path unchanged with no locations path.
    For URLs, downloads the file using pooch and also attempts to download its locations: for a
    CSV, a companion .geojson file from the same URL with the extension replaced; for a Parquet
    observations file, the names from `locations_file_names` next to it.
    """
    dataset_csv = str(dataset_csv)
    if not dataset_csv.startswith(("http://", "https://")):
        return Path(dataset_csv), None

    import pooch

    logger.info(f"Downloading dataset from URL: {dataset_csv}")
    local_path = Path(pooch.retrieve(dataset_csv, known_hash=None))
    if not find_locations:
        return local_path, None

    if is_parquet_file(local_path):
        # Keep the query string, as the CSV branch does, for URLs that carry a token in it.
        path, separator, query = dataset_csv.partition("?")
        base, _, name = path.rpartition("/")
        candidates = [f"{base}/{candidate}{separator}{query}" for candidate in locations_file_names(name)]
    else:
        candidates = [dataset_csv.replace(".csv", ".geojson")]
    for url in candidates:
        try:
            locations_path = Path(pooch.retrieve(url, known_hash=None))
        except Exception:
            logger.debug(f"No companion locations file found at: {url}")
            continue
        logger.info(f"Downloaded companion locations file from: {url}")
        return local_path, locations_path
    logger.warning(
        f"No locations file found next to {dataset_csv}, so the dataset has no polygons. "
        "Download it and pass it with --locations if it is elsewhere or needs its own signed link."
    )
    return local_path, None


def discover_geojson(csv_path: Path) -> Path | None:
    """
    Discover the locations file alongside a dataset file.

    For a CSV, looks for a file with the same name but with .geojson extension. For a Parquet
    observations file, looks for the names from `locations_file_names` in the same directory.

    Args:
        csv_path: Path to the CSV or Parquet observations file

    Returns:
        Path to the locations file if it exists, None otherwise
    """
    if csv_path.exists() and is_parquet_file(csv_path):
        candidates = [csv_path.with_name(name) for name in locations_file_names(csv_path.name)]
    else:
        candidates = [Path(str(csv_path).replace(".csv", ".geojson"))]
    return next((path for path in candidates if path.exists()), None)


def load_data_configuration(path: Path | None) -> DataConfiguration | None:
    """Read a `--data-configuration` file (JSON or YAML) with the dataset's data settings, such as masked ranges.

    Raises ValueError when the file cannot be read or parsed, or its content is invalid.
    """
    if path is None:
        return None
    import json

    import yaml

    from chap_core.database.dataset_tables import DataConfiguration

    logger.info(f"Loading data configuration from {path}")
    try:
        with open(path) as f:
            # JSON allows tab indentation, which YAML rejects, so .json files go through the JSON parser.
            content = json.load(f) if Path(path).suffix.lower() == ".json" else yaml.safe_load(f)
    except (OSError, yaml.YAMLError) as e:
        raise ValueError(f"Could not read {path}: {e}") from e
    return DataConfiguration.model_validate(content or {})


def _dataset_file_error(path: Path, error: Exception) -> ValueError:
    """A ValueError for a dataset file Chap cannot read, explaining the size limits."""
    from chap_core.file_io.dataset_files import DatasetFileTooLargeError

    message = f"{path}: {error}"
    if isinstance(error, DatasetFileTooLargeError):
        message += (
            ". Parquet datasets and their locations files are read with the limits of the REST upload "
            "(POST /v1/crud/datasets/files), "
            "so a dataset that works on the command line can also be uploaded. "
            "A CSV file of the same data has no such limit."
        )
    return ValueError(message)


def _read_dataset_file(path: Path, read: Any) -> Any:
    """Read a dataset file with `read` (a reader from `dataset_files`), within the upload's file size limit."""
    from chap_core.file_io.dataset_files import MAX_FILE_BYTES, DatasetFileError, DatasetFileTooLargeError

    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            raise DatasetFileTooLargeError(f"the file is larger than {MAX_FILE_BYTES} bytes")
        return read(path.read_bytes())
    except DatasetFileError as e:
        raise _dataset_file_error(path, e) from e


def read_dataset_table(
    path: Path, column_mapping: dict[str, str] | None = None
) -> tuple[pd.DataFrame, DatasetFileMetadata | None]:
    """Read a dataset file as it is: a CSV, or a Parquet observations file with its ``chap.*`` settings.

    A Parquet file is read as the upload endpoint reads it, with the same checks and limits. The
    settings are None for a CSV. Columns are renamed with `column_mapping` ({target: source}).
    Raises ValueError for a Parquet file Chap cannot read.
    """
    import pandas as pd

    metadata = None
    if is_parquet_file(path):
        from chap_core.file_io.dataset_files import read_observations

        frame, metadata = _read_dataset_file(path, read_observations)
    else:
        frame = pd.read_csv(path)
    if column_mapping is not None:
        logging.info(f"Applying column mapping: {column_mapping}")
        frame = frame.rename(columns={v: k for k, v in column_mapping.items()})
    return frame, metadata


def _set_locations(dataset: DataSet, locations_path: Path) -> None:
    """Set the polygons in `locations_path` on `dataset`, the same way for a CSV and a Parquet dataset.

    GeoJSON is read as the command line always has (a feature's id may be in its ``id`` property).
    GeoParquet is read as the upload reads it, within the upload's size limit.
    """
    from chap_core.geometry import Polygons

    logging.info(f"Loading polygons from {locations_path}")
    polygons: Any
    if is_parquet_file(locations_path):
        from chap_core.file_io.dataset_files import read_locations

        polygons = Polygons(_read_dataset_file(locations_path, read_locations))
    else:
        polygons = Polygons.from_file(locations_path, id_property="id")
    dataset.set_polygons(polygons.data)


def _load_dataset_from_parquet(
    path: Path,
    locations_path: Path | None,
    column_mapping: dict[str, str] | None,
    data_configuration: DataConfiguration | None,
) -> DataSet:
    """Load a Parquet observations file and its locations file with the settings in its ``chap.*`` metadata.

    The values become a dataset exactly as a CSV of the same data does, so replacing a CSV with
    Parquet changes nothing in how it is read: mixed period spellings and missing periods are
    errors, and gaps stay as they are. What the format adds are its ``chap.*`` settings: the
    target column is used as `disease_cases`, and the file's masked ranges mask it.
    """
    from chap_core.assessment.evaluation_setup import (
        DEFAULT_TARGET_COLUMN,
        check_target_column,
        use_as_disease_cases,
    )
    from chap_core.assessment.target_mask import MASK_INDICATOR_FIELD, check_target_column_allows_masking
    from chap_core.database.dataset_tables import check_masked_ranges
    from chap_core.spatio_temporal_data.temporal_dataclass import DataSet, DataSetMetaData

    frame, metadata = read_dataset_table(path, column_mapping)
    assert metadata is not None
    settings = metadata.dataset
    target = settings.target_column
    if column_mapping and target != DEFAULT_TARGET_COLUMN:
        clashing = {
            f"{name}: {source}"
            for name, source in column_mapping.items()
            if target in (name, source) or name == DEFAULT_TARGET_COLUMN
        }
        if clashing:
            raise ValueError(
                f"{path} sets the target column {target!r} in its chap.dataset metadata, so --data-source-mapping "
                f"cannot rename it or produce {target!r} or {DEFAULT_TARGET_COLUMN!r} ({', '.join(sorted(clashing))}). "
                "Set the target in one place."
            )
    if MASK_INDICATOR_FIELD in frame.columns:
        raise ValueError(
            f"{path} has a {MASK_INDICATOR_FIELD!r} column, which is reserved: it is added by masking. "
            "Use masked ranges in the file's chap.dataset metadata instead."
        )
    configured = data_configuration.masked_ranges if data_configuration is not None else []
    if settings.masked_ranges and configured:
        raise ValueError(
            f"Masked ranges are set both in {path} (chap.dataset metadata) and in --data-configuration. "
            "Set them in one place."
        )
    try:
        check_masked_ranges(settings.masked_ranges)
    except ValueError as e:
        raise ValueError(f"{path}: invalid masked ranges in chap.dataset metadata: {e}") from e
    masked_ranges = settings.masked_ranges or configured

    # A CSV with duplicate rows fails too, but deep inside the dataset; name the row instead.
    duplicated = frame.duplicated(["location", "time_period"])
    if duplicated.any():
        first = frame[duplicated].iloc[0]
        raise ValueError(f"{path} has more than one row for location {first.location!r}, period {first.time_period!r}")
    dataset: DataSet = DataSet.from_pandas(frame)
    dataset.metadata = DataSetMetaData(name=settings.name or path.stem, filename=str(path))
    if locations_path is not None:
        _set_locations(dataset, locations_path)

    check_target_column(dataset, settings.target_column)
    check_target_column_allows_masking(masked_ranges, settings.target_column)
    dataset = use_as_disease_cases(dataset, settings.target_column)
    return dataset.apply_masked_ranges(masked_ranges)


def load_dataset_from_csv(
    csv_path: Path,
    geojson_path: Path | None = None,
    column_mapping: dict[str, str] | None = None,
    data_configuration: DataConfiguration | None = None,
) -> DataSet:
    """
    Load dataset from a CSV file with optional GeoJSON polygons, or from Parquet dataset files.

    A Parquet observations file (recognised by its content) becomes the same dataset as a CSV of
    the same data, with its ``chap.*`` settings applied (see docs/webapi/dataset-files.md): the
    target column is used as `disease_cases`. For either, `geojson_path` is the locations file,
    GeoJSON or GeoParquet.

    Args:
        csv_path: Path to CSV file with disease data, or to a Parquet observations file
        geojson_path: Optional path to GeoJSON file with polygon boundaries (or the locations file)
        column_mapping: Optional mapping from covariate names (keys) to CSV column names (values).
            If provided, columns will be renamed before creating the DataSet.
        data_configuration: Optional data settings; its masked ranges mask `disease_cases` in the
            loaded dataset (CLIM-1300).

    Returns:
        DataSet loaded from the file with polygons if provided
    """
    if is_parquet_file(csv_path):
        logging.info(f"Loading dataset from Parquet file {csv_path}")
        return _load_dataset_from_parquet(csv_path, geojson_path, column_mapping, data_configuration)

    import pandas as pd

    from chap_core.spatio_temporal_data.temporal_dataclass import DataSet, DataSetMetaData

    logging.info(f"Loading dataset from {csv_path}")

    dataset: DataSet
    if column_mapping is not None:
        logging.info(f"Applying column mapping: {column_mapping}")
        df = pd.read_csv(csv_path)
        # Rename columns: mapping is {target_name: source_name}, so swap for rename
        df.rename(columns={v: k for k, v in column_mapping.items()}, inplace=True)
        dataset = DataSet.from_pandas(df)
        dataset.metadata = DataSetMetaData(name=str(Path(csv_path).stem), filename=str(csv_path))
    else:
        dataset = DataSet.from_csv(csv_path)

    if geojson_path is not None:
        _set_locations(dataset, geojson_path)

    from chap_core.assessment.target_mask import MASK_INDICATOR_FIELD

    if MASK_INDICATOR_FIELD in dataset.field_names():
        raise ValueError(
            f"{csv_path} has a {MASK_INDICATOR_FIELD!r} column, which is reserved: it is added by masking. "
            "Use masked ranges in --data-configuration instead."
        )
    if data_configuration is not None:
        dataset = dataset.apply_masked_ranges(data_configuration.masked_ranges)
    return dataset


def load_dataset(
    dataset_country: str | None,
    dataset_csv: Path | None,
    dataset_name: Any | None,
    polygons_id_field: str | None,
    polygons_json: Path | None,
) -> DataSet:
    from chap_core.file_io.example_data_set import datasets
    from chap_core.geometry import Polygons
    from chap_core.spatio_temporal_data.multi_country_dataset import MultiCountryDataSet
    from chap_core.spatio_temporal_data.temporal_dataclass import DataSet

    dataset: DataSet
    if dataset_name is None:
        assert dataset_csv is not None, "Must specify a dataset name or a dataset csv file"
        logging.info(f"Loading dataset from {dataset_csv}")
        dataset = DataSet.from_csv(dataset_csv)
        if polygons_json is not None:
            logging.info(f"Loading polygons from {polygons_json}")
            polygons = Polygons.from_file(polygons_json, id_property=polygons_id_field)
            polygons.filter_locations(dataset.locations())
            dataset.set_polygons(polygons.data)
    else:
        logger.info(f"Evaluating model on dataset {dataset_name}")
        example_ds = datasets[dataset_name]
        dataset = example_ds.load()

        if isinstance(dataset, MultiCountryDataSet):
            assert dataset_country is not None, "Must specify a country for multi country datasets"
            assert dataset_country in dataset.countries, (
                f"Country {dataset_country} not found in dataset. Countries: {dataset.countries}"
            )
            dataset = dataset[dataset_country]  # type: ignore[assignment]
    return dataset


def get_configuration(
    model_configuration_yaml: Path | None,
) -> ModelConfiguration | None:
    """Parse a model configuration YAML file, or return None if no path is given."""
    if model_configuration_yaml is None:
        return None
    import yaml

    from chap_core.database.model_templates_and_config_tables import ModelConfiguration

    logger.info(f"Loading model configuration from {model_configuration_yaml}")
    return ModelConfiguration.model_validate(yaml.safe_load(open(model_configuration_yaml)))


def load_dataset_and_template(
    model_name: str,
    dataset_csv: str,
    model_configuration_yaml: Path | None,
    run_config: RunConfig,
) -> tuple[DataSet, ModelTemplate, ModelConfiguration | None]:
    """Load the dataset, model configuration and model template shared by ``report`` and ``simulate``."""
    from chap_core.models.model_template import ModelTemplate

    csv_path, url_geojson_path = resolve_csv_path(dataset_csv)
    geojson_path = url_geojson_path or discover_geojson(csv_path)
    dataset = load_dataset_from_csv(csv_path, geojson_path)
    configuration = get_configuration(model_configuration_yaml)

    logger.info(f"Loading model template from {model_name}")
    template = ModelTemplate.from_directory_or_github_url(
        model_name,
        base_working_dir=run_config.runs_dir,
        ignore_env=run_config.ignore_environment,
        run_dir_type=run_config.run_directory_type,
    )
    return dataset, template, configuration


@contextmanager
def inspect_model_template(model_name: str, run_config: RunConfig) -> Iterator[ModelTemplate]:
    """Load a model template only to read its configuration, and clean up afterwards.

    The model is copied into a temporary working directory that is removed on exit, and its
    environment is not set up. A chapkit model in a local directory is started for the duration
    and stopped on exit. A model run with ``as_chapkit`` is read from its MLproject file directly.
    """
    import tempfile

    from chap_core.models.model_template import ModelTemplate
    from chap_core.models.utils import check_run_options

    check_run_options(model_name, is_chapkit_model=run_config.is_chapkit_model, as_chapkit=run_config.as_chapkit)
    logger.info(f"Loading model template from {model_name}")
    with tempfile.TemporaryDirectory(prefix="chap-model-") as working_dir:
        template = ModelTemplate.from_directory_or_github_url(
            model_name,
            base_working_dir=Path(working_dir),
            ignore_env=True,
            dry_run=True,
            is_chapkit_model=run_config.is_chapkit_model,
        )
        if run_config.as_chapkit and not run_config.ignore_environment:
            from chap_core.models.mlproject_chapkit import check_servable_as_chapkit

            check_servable_as_chapkit(template.model_template_config.model_dump())
        with template:
            yield template


def check_model_configuration(
    configuration: ModelConfiguration | None,
    template_config: ModelTemplateConfigV2,
    source: object,
    strict: bool = True,
) -> None:
    """Report options in the model configuration from ``source`` that the model does not have,
    and values that do not match the option's declared schema.

    A misspelled option is otherwise ignored and the model runs with its default. With ``strict``,
    raises ValueError; otherwise logs a warning.
    """
    if configuration is None:
        return
    import jsonschema

    user_options = template_config.user_options or {}
    values = configuration.user_option_values or {}
    unknown = sorted(set(values) - set(user_options))
    if unknown:
        options = ", ".join(sorted(user_options)) or "none"
        _report(f"{source} sets options the model does not have: {', '.join(unknown)}. Its options: {options}", strict)
    errors = []
    for name in sorted(set(values) & set(user_options)):
        schema = user_options[name]
        # A $ref points into $defs we do not have (chapkit schemas); the service validates those itself.
        if "$ref" in str(schema):
            continue
        try:
            jsonschema.validate(instance=values[name], schema=schema)
        except jsonschema.ValidationError as e:
            errors.append(f"{name}: {e.message}")
        except jsonschema.SchemaError as e:
            # The model declares the option with an invalid schema (e.g. `type: float`); that is not the user's error.
            logger.debug(f"Not checking option {name}: its declared schema is invalid: {e.message}")
    if errors:
        _report(f"{source} sets invalid option values:\n  - " + "\n  - ".join(errors), strict)


def check_dataset_for_model(
    dataset: DataSet,
    template_config: ModelTemplateConfigV2,
    strict: bool = True,
    configuration: ModelConfiguration | None = None,
) -> None:
    """Report where the dataset does not meet the model's requirements, as ``chap validate`` does.

    Covariates the ``configuration`` adds must be in the dataset too.
    With ``strict``, raises ValueError; otherwise logs a warning.
    """
    from chap_core.services.dataset_validation import check_model_requirements, missing_covariates

    errors = [issue.message for issue in check_model_requirements(dataset, template_config) if issue.level == "error"]
    additional = configuration.additional_continuous_covariates if configuration is not None else []
    errors.extend(
        f"Configured covariate '{covariate}' not found in dataset. Available fields: {sorted(dataset.field_names())}"
        for covariate in missing_covariates(dataset, additional)
    )
    if errors:
        _report(
            "The dataset does not meet the model's requirements:\n  - "
            + "\n  - ".join(errors)
            + "\nRun `chap validate` for a full report.",
            strict,
        )


def _report(message: str, strict: bool) -> None:
    if strict:
        raise ValueError(message)
    logger.warning(f"{message}\nThe command continues; use --strict to stop on this instead.")


def get_estimator(
    template: ModelTemplate,
    configuration: ModelConfiguration | None,
    prediction_length: int | None = None,
) -> ExternalModel:
    """Build a plain estimator from a model template and optional configuration.

    ``prediction_length`` is the forecast horizon the estimator will be asked for.
    Models that need it before predicting, such as chapkit services that resolve the
    horizon when training, get it through the template.
    """
    model = template.get_model(configuration, prediction_length=prediction_length)  # type: ignore[arg-type]
    estimator: ExternalModel = model()  # type: ignore[assignment]
    return estimator


def warn_unused_covariates(
    dataset: DataSet,
    template_config: ModelTemplateConfigV2,
    configuration: ModelConfiguration | None = None,
    estimator: object | None = None,
) -> None:
    """Check for unused dataset columns and log each one as a warning.

    Calls check_unused_covariates directly; does not run other validation checks.
    Does not raise; callers continue regardless of issues.

    Parameters
    ----------
    dataset : DataSet
        The loaded dataset to validate.
    template_config : ModelTemplateConfigV2
        Model template configuration declaring required covariates and whether free
        additional covariates are allowed.
    configuration : ModelConfiguration | None
        Optional per-run model configuration. When present, its
        additional_continuous_covariates are forwarded to the validation so explicitly
        configured extra columns are not flagged as unused.
    estimator : object | None
        Optional estimator built from the configuration. For a chapkit model, the
        covariates its service stored are counted as used, since a service fills in its
        own default when the configuration lists none.
    """
    from chap_core.models.external_chapkit_model import ExternalChapkitModel
    from chap_core.services.dataset_validation import check_unused_covariates

    additional = configuration.additional_continuous_covariates if configuration is not None else None
    model_covariates = (
        estimator.additional_continuous_covariates if isinstance(estimator, ExternalChapkitModel) else None
    )
    issues = check_unused_covariates(dataset, template_config, additional, model_covariates)
    for issue in issues:
        logger.warning(issue.message)

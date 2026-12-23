import logging
import math
import threading
import time
from pathlib import Path
from typing import Literal, cast

import psycopg2
import sqlalchemy
from sqlalchemy import Engine, insert
from sqlalchemy.orm import selectinload
from sqlalchemy.pool import NullPool
from sqlmodel import Session, SQLModel, col, create_engine, select
from sqlmodel.sql.expression import SelectOfScalar

from chap_core.assessment.evaluation_setup import EvaluationSetup
from chap_core.database.base_tables import utc_now
from chap_core.log_config import is_debug_mode
from chap_core.models.builtin import BUILTIN_SOURCE_PREFIX
from chap_core.predictor.naive_estimator import NaiveEstimator
from chap_core.settings import get_settings

from ..external.model_configuration import ModelTemplateConfigV2
from ..models import ModelTemplate
from ..models.configured_model import ConfiguredModel
from ..models.external_chapkit_model import ExternalChapkitModelTemplate
from ..services.model_marketplace import RESERVED_CONFIG_KEYS
from . import dataset_store
from .dataset_manager import DataSetManager
from .dataset_tables import DataSet
from .model_spec_tables import ModelSpecRead
from .model_templates_and_config_tables import (
    ConfiguredModelDB,
    ModelConfiguration,
    ModelTemplateDB,
    ModelTemplateRole,
    chapkit_revision_conflict,
    compute_configuration_digest,
    drifted_template_content_fields,
    user_option_errors,
)
from .tables import (
    Backtest,
    BacktestForecast,
    BacktestSpecification,
    Prediction,
    PredictionSamplesEntry,
    PredictionSetupObservation,
)

logger = logging.getLogger(__name__)
# The generic migration plus create_all() already provide the schema through
# this revision for databases that predate Alembic. The following revision must
# still run because it contains data backfills and constraint replacements.
_GENERIC_SCHEMA_ALEMBIC_REVISION = "a7b8c9d0e1f2"

_ALEMBIC_INI_PATH = Path(__file__).parent.parent.parent / "alembic.ini"
# The Alembic config attribute in which the dataset move revision (d41e7a9c2b85) lists the folders it wrote.
_DATASET_MOVE_WRITTEN_FOLDERS = "chap.dataset_move.written_folders"

# Forecast rows inserted per statement when storing a backtest; each carries its samples.
FORECAST_INSERT_BATCH_SIZE = 5_000

# Connections per process. The API caps its threadpool at DB_POOL_CONNECTIONS, so a request
# waits for a thread rather than timing out on the pool. Workers x DB_POOL_CONNECTIONS must
# stay below Postgres max_connections.
DB_POOL_SIZE = 5
DB_MAX_OVERFLOW = 10
DB_POOL_CONNECTIONS = DB_POOL_SIZE + DB_MAX_OVERFLOW

engine: Engine | None = None
# The first requests reach get_engine() from several threadpool threads at once. Without the
# lock each could build an engine, and all but one pool would leak past DB_POOL_CONNECTIONS.
_engine_lock = threading.Lock()


def get_engine() -> Engine | None:
    """The process's database engine, created on first use. None when no database is configured."""
    if engine is not None:
        return engine
    with _engine_lock:
        return engine if engine is not None else _create_engine()


def _create_engine() -> Engine | None:
    global engine
    database_url = get_settings().database_url
    if database_url is None:
        # info, not warning: CLI commands import this module transitively but don't need a database
        logger.info("Database url not set. Database operations will not work")
        return None
    # Log database URL with credentials masked for security
    masked_url = database_url.split("@")[-1] if "@" in database_url else database_url
    logger.info(f"Database host: {masked_url}")
    n = 0
    while n < 30:
        try:
            engine = create_engine(
                database_url, echo=is_debug_mode(), pool_size=DB_POOL_SIZE, max_overflow=DB_MAX_OVERFLOW
            )
            break
        except sqlalchemy.exc.OperationalError as e:
            logger.error(f"Failed to connect to database: {e}. Trying again")
            n += 1
            time.sleep(1)
        except psycopg2.OperationalError as e:
            logger.error(f"Failed to connect to database: {e}. Trying again")
            n += 1
            time.sleep(1)
    else:
        raise ValueError("Failed to connect to database")
    return engine


def _check_template_identity(template_db: ModelTemplateDB, loaded_config: ModelTemplateConfigV2) -> None:
    if loaded_config.name != template_db.name or loaded_config.version != template_db.version:
        raise ValueError(
            "Executable model template does not match the stored template identity: "
            f"expected {template_db.name}: {template_db.version}, got {loaded_config.name}: {loaded_config.version}"
        )


class SessionWrapper:
    """
    This is a wrapper around data access operations.
    This class handles cases when putting things in/out of db requires
    more than just adding/getting a row, e.g. transforming data etc.

    Dataset reads/writes are not here: use ``DataSetManager(session)``
    (``chap_core.database.dataset_manager``) for those.
    """

    def __init__(self, local_engine=None, session=None):
        self.engine = local_engine  #  or engine
        self._session: Session | None = session

    @property
    def session(self) -> Session:
        """Get the session, asserting it's not None."""
        assert self._session is not None, "Session not initialized - use context manager or pass session to __init__"
        return self._session

    def __enter__(self):
        self._session = Session(self.engine)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.session.close()
        return False

    def list_all(self, model):
        return self.session.exec(select(model)).all()

    def _if_exists(self, model_name: str, version: str) -> ModelTemplateDB | None:
        # check if this version of the model template already exists
        existing_template = self.session.exec(
            select(ModelTemplateDB).where(ModelTemplateDB.name == model_name, ModelTemplateDB.version == version)
        ).first()
        return existing_template

    def find_existing_git_model_template(
        self, version: str, *, name: str | None = None, github_url: str | None = None
    ) -> ModelTemplateDB | None:
        if name:
            return self._if_exists(name, version)
        if github_url is None:
            return None
        repo_url = github_url.partition("@")[0]
        templates = self.session.exec(select(ModelTemplateDB).where(ModelTemplateDB.version == version)).all()
        matches = [
            template
            for template in templates
            if template.source_url is not None and template.source_url.partition("@")[0] == repo_url
        ]
        return matches[0] if len(matches) == 1 else None

    def _return_model_template_id(self, model_name: str, existing_template: ModelTemplateDB) -> int:
        logger.info(f"Model template with name {model_name} already exists. Returning existing id")
        return cast("int", existing_template.id)

    def _add_model_template(self, model_template: ModelTemplateDB) -> int:
        # add db entry
        logger.info(f"Adding model template: {model_template}")
        model_template.is_live = False
        self.session.add(model_template)
        try:
            self.session.commit()
        except sqlalchemy.exc.IntegrityError:
            # Concurrent chapkit registrations can insert the same version between the
            # existence check and this commit. Losing that race re-reads the winner's row.
            self.session.rollback()
            existing_template = self._if_exists(model_template.name, model_template.version)
            if existing_template is None:
                raise
            return self._return_model_template_id(model_template.name, existing_template)
        # return id
        return cast("int", model_template.id)

    def _make_live_template_version(self, model_name: str, model_template_id: int, *, commit: bool = True) -> None:
        # Only one version is live. The other versions keep their rows and their ids.
        # Stay on the previous live version until this one has a configured model,
        # except when no version is live yet — then this one is live immediately
        # so the template stays discoverable and configurable.
        templates = self.session.exec(select(ModelTemplateDB).where(ModelTemplateDB.name == model_name)).all()
        has_configured_model = self.session.exec(
            select(ConfiguredModelDB.id).where(ConfiguredModelDB.model_template_id == model_template_id)
        ).first()
        if has_configured_model is None and any(template.is_live for template in templates):
            return
        for template in templates:
            template.is_live = template.id == model_template_id
        if commit:
            self.session.commit()
        else:
            self.session.flush()

    def add_or_update_model_template(self, model_template: ModelTemplateDB) -> int:
        model_name = model_template.name
        existing_template = self._if_exists(model_name, model_template.version)
        if existing_template:
            # The digest is never written to an existing row. The git seed and the service
            # registry check the revision before they get here; a chapkit template seeded
            # from a config file is only checked when it is loaded to run.
            drifted = drifted_template_content_fields(existing_template, model_template)
            if drifted:
                logger.warning(
                    f"Model template {model_name!r} version {model_template.version!r} is already stored with "
                    f"different {', '.join(drifted)}. A version is write-once, so CHAP ignores the new "
                    "values. Use a new version label."
                )
            # A version is write-once, so keep the stored row.
            template_id = self._return_model_template_id(model_name, existing_template)
            # Show the template again, but do not change its contents.
            if existing_template.archived:
                existing_template.archived = False
                self.session.commit()
        else:
            # Git templates always give a digest. Chapkit services give one only when they
            # report git_revision. The naive model and ad hoc templates give None.
            template_id = self._add_model_template(model_template)
        self._make_live_template_version(model_name, template_id)
        return template_id

    def archive_model_template(self, model_template_id: int, all_versions: bool = False) -> None:
        """Hide a template and its configured models from pickers. Rows stay, as backtests reference them.

        With ``all_versions``, every version of the template's name is retired, which is
        what taking a model out of a deployment means. Otherwise only this version is, and
        retiring the live version hands live status back to the newest version that is not
        retired and can run, so that undoing a failed update leaves the model as it was.
        """
        model_template = self.get_model_template(model_template_id)
        if all_versions:
            retired = list(
                self.session.exec(select(ModelTemplateDB).where(ModelTemplateDB.name == model_template.name)).all()
            )
        else:
            retired = [model_template]
        for template in retired:
            template.archived = True
            for configured_model in template.configured_models:
                configured_model.archived = True
            self.session.add(template)
        self.session.commit()
        if all_versions or not model_template.is_live:
            return
        # Archived configured models still count on purpose: a version without an active one
        # only needs a new configuration, which is better than leaving no version live.
        runnable = self.session.exec(
            select(ModelTemplateDB)
            .join(ConfiguredModelDB, col(ConfiguredModelDB.model_template_id) == col(ModelTemplateDB.id))
            .where(ModelTemplateDB.name == model_template.name, col(ModelTemplateDB.archived).is_(False))
            .order_by(col(ModelTemplateDB.id).desc())
        ).first()
        if runnable is not None:
            model_template.is_live = False
            runnable.is_live = True
            self.session.commit()

    def add_model_template_from_yaml_config(
        self, model_template_config: ModelTemplateConfigV2, source_digest: str | None = None
    ) -> int:
        d = model_template_config.model_dump()
        info = d.pop("meta_data")
        d = d | info
        # The version is part of the identity, so it cannot be empty.
        if not d["version"]:
            raise ValueError(f"Model template {d['name']!r} must declare a version")
        model_template = ModelTemplateDB(**d)
        model_template.source_digest = source_digest
        return self.add_or_update_model_template(model_template)

    def add_configured_model(
        self,
        model_template_id: int,
        configuration: ModelConfiguration,
        configuration_name="default",
        uses_chapkit=False,
        *,
        commit: bool = True,
        promote_template: bool = True,
    ) -> int:
        # get model template name
        model_template = self.session.exec(
            select(ModelTemplateDB).where(ModelTemplateDB.id == model_template_id)
        ).first()
        if model_template is None:
            raise ValueError(f"Model template with id {model_template_id} not found")
        template_name = model_template.name

        # set configured name
        if configuration_name == "default":
            # default configurations just use the name of their model template (for backwards compatibility)
            name = template_name
        else:
            # combine model template with configuration name to make the name unique
            name = f"{template_name}:{configuration_name}"

        # chap-core sets these per run, so a value stored here would be ignored without a word.
        # Checked before the reuse below, so a configuration stored with one before is refused too.
        if uses_chapkit:
            reserved = [key for key in RESERVED_CONFIG_KEYS if key in (configuration.user_option_values or {})]
            if reserved:
                raise ValueError(
                    f"Invalid user options: {', '.join(reserved)} cannot be set as a user option; "
                    "chap-core sets the prediction length per run, and additional covariates go in "
                    "additional_continuous_covariates"
                )
            # The service accepts unknown keys and checks types only once a run starts, so check them here.
            errors = user_option_errors(model_template.user_options, configuration.user_option_values)
            if errors:
                raise ValueError("Invalid user options: " + "; ".join(errors))

        # check if this exact configuration already exists
        digest = compute_configuration_digest(configuration)
        identical_configured_model = self._identical_configured_model(model_template_id, name, digest)
        if identical_configured_model:
            return self._reuse_configured_model(
                identical_configured_model, template_name, commit=commit, promote_template=promote_template
            )

        # create and add db entry
        configured_model = ConfiguredModelDB(
            name=name,
            model_template_id=model_template_id,
            **configuration.model_dump(),
            configuration_digest=digest,
            model_template=model_template,
            uses_chapkit=uses_chapkit,
        )
        # Chapkit owns its config schema and validates server-side; chap-core
        # stores user_option_values={} as a "use chapkit defaults" sentinel.
        # The local heuristic-based validator wrongly flags any default_factory
        # field as required (no literal "default" key in the schema), so skip it.
        if not uses_chapkit:
            configured_model.validate_user_options(configured_model)
        # configured_model.validate_user_options(model_template)
        logger.info(f"Adding configured model: {configured_model}")
        self.session.add(configured_model)
        if commit:
            try:
                self.session.commit()
            except sqlalchemy.exc.IntegrityError:
                # A concurrent request can insert the same configuration between the existence
                # check and this commit. Losing that race re-reads the winner's row.
                self.session.rollback()
                identical_configured_model = self._identical_configured_model(model_template_id, name, digest)
                if identical_configured_model is None:
                    raise
                return self._reuse_configured_model(
                    identical_configured_model, template_name, commit=commit, promote_template=promote_template
                )
        else:
            self.session.flush()
        configured_model_id = cast("int", configured_model.id)

        self._make_live_configured_model(model_template_id, name, configured_model_id, commit=commit)
        if promote_template:
            self._make_live_template_version(template_name, model_template_id, commit=commit)
        return configured_model_id

    def _identical_configured_model(self, model_template_id: int, name: str, digest: str) -> ConfiguredModelDB | None:
        return self.session.exec(
            select(ConfiguredModelDB).where(
                ConfiguredModelDB.model_template_id == model_template_id,
                ConfiguredModelDB.name == name,
                ConfiguredModelDB.configuration_digest == digest,
            )
        ).first()

    def _reuse_configured_model(
        self,
        configured_model: ConfiguredModelDB,
        template_name: str,
        *,
        commit: bool = True,
        promote_template: bool = True,
    ) -> int:
        logger.info(
            f"Configured model {configured_model.name} with an identical configuration already exists. "
            "Returning existing id"
        )
        configured_model_id = cast("int", configured_model.id)
        # Re-adding an archived configuration shows it again.
        configured_model.archived = False
        # Still flip is_live so that re-adding a previous configuration makes it live again.
        self._make_live_configured_model(
            configured_model.model_template_id, configured_model.name, configured_model_id, commit=commit
        )
        if promote_template:
            self._make_live_template_version(template_name, configured_model.model_template_id, commit=commit)
        return configured_model_id

    def _make_live_configured_model(
        self, model_template_id: int, name: str, configured_model_id: int, *, commit: bool = True
    ) -> None:
        # Only one configuration per name is live. The others keep their rows and their ids.
        configured_models = self.session.exec(
            select(ConfiguredModelDB).where(
                ConfiguredModelDB.model_template_id == model_template_id, ConfiguredModelDB.name == name
            )
        ).all()
        for configured_model in configured_models:
            configured_model.is_live = configured_model.id == configured_model_id
        if commit:
            self.session.commit()
        else:
            self.session.flush()

    def _select_live_configured_models(self) -> SelectOfScalar[ConfiguredModelDB]:
        # Names are not unique, so a name can only find the live rows.
        return (
            select(ConfiguredModelDB)
            .join(ModelTemplateDB)
            .where(ConfiguredModelDB.is_live == True, ModelTemplateDB.is_live == True)
        )

    def get_baseline_models(self) -> list[ConfiguredModelDB]:
        """The live configured models of baseline templates, one per baseline at its current version."""
        return list(
            self.session.exec(
                self._select_live_configured_models().where(
                    ModelTemplateDB.role == ModelTemplateRole.baseline,
                    col(ModelTemplateDB.archived).is_(False),
                    col(ConfiguredModelDB.archived).is_(False),
                )
            ).all()
        )

    def get_configured_models(
        self,
        template_health: dict[tuple[str, str | None], Literal["live", "revision_mismatch"]] | None = None,
    ) -> list[ModelSpecRead]:
        # TODO: using ModelSpecRead for backwards compatibility, should in future return ConfiguredModelDB?

        # get configured models from db, excluding those with archived templates
        configured_models = self.session.exec(
            self._select_live_configured_models()
            .options(selectinload(ConfiguredModelDB.model_template))  # type: ignore[arg-type]
            .where(ModelTemplateDB.archived == False)
        ).all()

        # serialize to json and combine configured model with model template
        configured_models_data = []
        for configured_model in configured_models:
            # get configured model and model template json data
            try:
                configured_data = configured_model.model_dump(mode="json")
                template_data = configured_model.model_template.model_dump(mode="json")

                # Debug logging for enum handling
                logger.debug(f"Processing configured model {configured_model.id}: {configured_model.name}")
                logger.debug(f"Template supported_period_type: {configured_model.model_template.supported_period_type}")

            except Exception as e:
                logger.error(
                    f"Error dumping model data for configured_model id={configured_model.id}, name={configured_model.name}"
                )
                logger.error(
                    f"Template id={configured_model.model_template.id if configured_model.model_template else 'None'}"
                )
                logger.error(f"Exception: {type(e).__name__}: {e!s}")
                logger.error("Full traceback:", exc_info=True)
                raise

            # add display name for configuration (not stored in db)
            configured_data["display_name"] = configured_model.display_name

            # merge json data and add to results
            # NOTE: the sequence is important, starting with template data and add/overwrite with configured model data
            # ...in case of conflicting attrs, eg id and name
            merged_data = {**template_data, **configured_data}
            if template_health is not None and configured_model.model_template.uses_chapkit:
                template = configured_model.model_template
                merged_data["health_status"] = template_health.get((template.name, template.version))
            configured_models_data.append(merged_data)

        # debug
        # import json
        # for m in configured_models_data:
        #    logger.info('list model data: ' + json.dumps(m, indent=4))

        # temp: convert to ModelSpecRead to preserve existing results
        # TODO: remove ModelSpecRead and return directly as ConfiguredModelDB
        for model in configured_models_data:
            # convert single target value to target dict
            model["target"] = {
                "name": model["target"],
                "displayName": model["target"].replace("_", " ").capitalize(),
                "description": model["target"].replace("_", " ").capitalize(),
            }
            # convert list of required covarate strings to list of covariate dicts
            model["covariates"] = [
                {
                    "name": cov,
                    "displayName": cov.replace("_", " ").capitalize(),
                    "description": cov.replace("_", " ").capitalize(),
                }
                for cov in model["required_covariates"]
            ]
            # add list of additional covariate strings to list of covariate dicts
            # Use .get() with default empty list for backwards compatibility with v1.0.17
            # Extract existing covariate names to avoid dict comparison issues
            existing_cov_names = [c["name"] for c in model["covariates"]]
            model["covariates"] += [
                {
                    "name": cov,
                    "displayName": cov.replace("_", " ").capitalize(),
                    "description": cov.replace("_", " ").capitalize(),
                }
                for cov in model.get("additional_continuous_covariates", [])
                if cov not in existing_cov_names
            ]
            model["archived"] = model.get("archived", False)
            model["uses_chapkit"] = model.get("uses_chapkit", False)
        # for m in configured_models_data:
        #    logger.info('converted list model data: ' + json.dumps(m, indent=4))
        configured_models_read = [ModelSpecRead.model_validate(m) for m in configured_models_data]
        # for m in configured_models_read:
        #    logger.info('read list model data: ' + json.dumps(m.model_dump(mode='json'), indent=4))

        # return
        return configured_models_read

    def get_configured_model_by_name(self, configured_model_name: str) -> ConfiguredModelDB:
        configured_model = self.session.exec(
            self._select_live_configured_models().where(ConfiguredModelDB.name == configured_model_name)
        ).one_or_none()
        if configured_model is None:
            available_names = [model.name for model in self.session.exec(self._select_live_configured_models()).all()]
            raise ValueError(
                f"Configured model with name {configured_model_name} not found. Available names: {available_names}"
            )

        return configured_model

    def get_configured_model_by_id_or_name(self, configured_model_id_or_name: int | str) -> ConfiguredModelDB:
        """Resolve a configured model from either its integer primary key or its name.

        Exists so the public API can accept either shape on `POST /v1/analytics/create-backtest`
        without forcing callers to know that the DB column stores the name string.
        Integer ids raise ValueError if not found to stay consistent with the
        name-based lookup above.
        """
        if isinstance(configured_model_id_or_name, int):
            configured_model = self.session.get(ConfiguredModelDB, configured_model_id_or_name)
            if configured_model is None:
                raise ValueError(f"Configured model with id {configured_model_id_or_name} not found")
            return configured_model
        return self.get_configured_model_by_name(configured_model_id_or_name)

    def _resolve_chapkit_live_source_url(
        self,
        *,
        service_id: str,
        stored_source_url: str | None,
        template: ModelTemplateDB,
    ) -> str | None:
        """Prefer the live chapkit URL from the v2 service registry over the DB row.

        Container recreations change the auto-detected docker hostname each time,
        and the lazy `_sync_live_chapkit_services` hook only fires on
        `GET /v1/crud/model-templates`. Without this the celery worker can grab
        a stale `source_url` and fail with `httpx.ConnectError: Name or service
        not known` as soon as a chapkit container has been recreated since the
        last template list.

        Looks up the Orchestrator (Redis) by `service_id` (= template name, which
        is the chapkit service id). If the live URL differs from the stored one,
        writes the fresh value back onto the template row so subsequent lookups
        are consistent. Falls back to `stored_source_url` on any failure so we
        preserve the existing behaviour for non-registry code paths (tests,
        environments without Redis, etc.).
        """
        try:
            from chap_core.rest_api.services.orchestrator import Orchestrator, ServiceNotFoundError
            from chap_core.rest_api.v2.dependencies import get_redis
        except ImportError:
            return stored_source_url

        try:
            live = Orchestrator(redis_client=get_redis()).get(service_id)
        except ServiceNotFoundError:
            logger.warning(
                "Chapkit service %s not in v2 registry; falling back to stored source_url %s",
                service_id,
                stored_source_url,
            )
            return stored_source_url
        except Exception:
            logger.debug(
                "Live orchestrator lookup failed for chapkit service %s",
                service_id,
                exc_info=True,
            )
            return stored_source_url

        live_url = getattr(live, "url", None)
        if not live_url:
            return stored_source_url

        if live_url != stored_source_url:
            logger.info(
                "Refreshing stale chapkit source_url for %s: %s -> %s",
                service_id,
                stored_source_url,
                live_url,
            )
            template.source_url = live_url
            self.session.commit()
        return cast("str", live_url)

    def get_configured_model_with_code(
        self, configured_model_id: int, prediction_length: int | None = None
    ) -> ConfiguredModel:
        logger.info(f"Getting configured model with id {configured_model_id}")
        configured_model = self.session.get(ConfiguredModelDB, configured_model_id)
        if configured_model is None:
            raise ValueError(f"Configured model with id {configured_model_id} not found")
        if configured_model.name == "naive_model":
            return NaiveEstimator()  # type: ignore[return-value]
        logger.info(f"Configured model: {configured_model}, template: {configured_model.model_template}")
        # The configured model's own flag decides: templates seeded from a config directory do not carry it.
        template = self._load_model_template_code(
            configured_model.model_template, uses_chapkit=configured_model.uses_chapkit, check_identity=False
        )
        return cast(
            "ConfiguredModel",
            template.get_model(configured_model, prediction_length=prediction_length),  # type: ignore[arg-type]
        )

    def get_model_template(self, model_template_id: int) -> ModelTemplateDB:
        model_template = self.session.get(ModelTemplateDB, model_template_id)
        if model_template is None:
            raise ValueError(f"Model template with id {model_template_id} not found")
        return model_template

    def get_model_template_with_code(self, model_template_id: int) -> ModelTemplate | ExternalChapkitModelTemplate:
        """Load the executable implementation of a stored model template.

        The caller must close the Chapkit client when finished. Git-backed
        template names and versions may be overridden by seeding, whereas
        Chapkit and built-in template identities are authoritative.
        """
        logger.info(f"Getting model template with id {model_template_id}")
        template_db = self.get_model_template(model_template_id)
        if template_db.name == "naive_model":
            raise ValueError("The naive model has no executable template; use get_configured_model_with_code() instead")
        return self._load_model_template_code(template_db, uses_chapkit=template_db.uses_chapkit, check_identity=True)

    def _load_model_template_code(
        self, template_db: ModelTemplateDB, *, uses_chapkit: bool, check_identity: bool
    ) -> ModelTemplate | ExternalChapkitModelTemplate:
        """Load the code of a stored template, refusing a chapkit service that reports another revision.

        With ``check_identity``, the name and version the code reports must also be the stored ones
        for chapkit and built-in templates.
        """
        if uses_chapkit:
            source_url = self._resolve_chapkit_live_source_url(
                service_id=template_db.name,
                stored_source_url=template_db.source_url,
                template=template_db,
            )
            if not source_url:
                raise ValueError(f"Model template {template_db.id} has no source URL")
            logger.info("Loading Chapkit template at %s", source_url)
            chapkit_template = ExternalChapkitModelTemplate(source_url)
            try:
                # The service can change its code while CHAP runs, so check the revision it
                # reports now against the one this template was stored from.
                if check_identity:
                    loaded_config, reported_digest = chapkit_template.get_model_template_config_with_digest()
                else:
                    loaded_config, reported_digest = None, chapkit_template.get_reported_source_digest()
                conflict = chapkit_revision_conflict(template_db, reported_digest)
                if conflict is not None:
                    raise conflict
                if loaded_config is not None:
                    _check_template_identity(template_db, loaded_config)
            except Exception:
                chapkit_template.close()
                raise
            return chapkit_template

        source_url = template_db.source_url
        if not source_url:
            raise ValueError(f"Model template {template_db.id} has no source URL")
        logger.info(f"Loading model template from {source_url}")
        template = ModelTemplate.from_directory_or_github_url(source_url)
        # Built-in models have fixed names and versions.
        # Git models can override both, but use a pinned commit.
        if check_identity and source_url.startswith(BUILTIN_SOURCE_PREFIX):
            _check_template_identity(template_db, template.model_template_config)
        return template

    def add_backtest(self, backtest: Backtest, forecast_rows: list[dict] | None = None, *, commit: bool = True) -> None:
        """Store a backtest, with its forecasts inserted from plain rows if given.

        The rows are inserted in batches in the same transaction as the backtest, instead of
        building a ``BacktestForecast`` object per row, which costs minutes for facility-level
        backtests (CLIM-1837).
        """
        self.session.add(backtest)
        if forecast_rows:
            self.session.flush()
            for start in range(0, len(forecast_rows), FORECAST_INSERT_BATCH_SIZE):
                batch = forecast_rows[start : start + FORECAST_INSERT_BATCH_SIZE]
                self.session.execute(insert(BacktestForecast), [row | {"backtest_id": backtest.id} for row in batch])
        if commit:
            self.session.commit()
        else:
            self.session.flush()

    def get_or_create_backtest_specification(self, dataset_id: int, setup: EvaluationSetup) -> BacktestSpecification:
        """Resolve the single specification row for this setup on the dataset, creating it if it is new.

        Specifications are deduplicated so that backtests sharing one are comparable.
        Concurrent backtest jobs can reach this at the same time, so losing the race on
        the unique constraint is expected and re-reads the winner's row rather than
        failing the backtest.
        """
        params_by_name = {**setup.params.model_dump(), "target_column": setup.target_column}

        def existing() -> BacktestSpecification | None:
            query = select(BacktestSpecification).where(BacktestSpecification.dataset_id == dataset_id)
            for name, value in params_by_name.items():
                query = query.where(getattr(BacktestSpecification, name) == value)
            return self.session.exec(query).first()

        found = existing()
        if found is not None:
            return found

        specification = BacktestSpecification(dataset_id=dataset_id, org_units=setup.org_units, **params_by_name)
        self.session.add(specification)
        try:
            self.session.commit()
        except sqlalchemy.exc.IntegrityError:
            self.session.rollback()
            found = existing()
            if found is None:
                raise
            return found
        self.session.refresh(specification)
        return specification

    def add_predictions(
        self,
        predictions,
        dataset_id,
        model_id,
        name,
        configured_model_id: int,
        metadata: dict | None = None,
        prediction_setup_id: int | None = None,
        baseline_for_prediction_id: int | None = None,
        signal_policy_id: int | None = None,
    ):
        if metadata is None:
            metadata = {}
        n_periods = len(next(iter(predictions.values())))
        samples_ = [
            PredictionSamplesEntry(period=period.id, org_unit=location, values=value.tolist())
            for location, data in predictions.items()
            for period, value in zip(data.time_period, data.samples, strict=False)
        ]
        org_units = list(predictions.keys())

        prediction = Prediction(
            dataset_id=dataset_id,
            model_id=model_id,
            name=name,
            created=utc_now(),
            n_periods=n_periods,
            meta_data=metadata,
            forecasts=samples_,
            org_units=org_units,
            model_db_id=configured_model_id,
            prediction_setup_id=prediction_setup_id,
            baseline_for_prediction_id=baseline_for_prediction_id,
            signal_policy_id=signal_policy_id,
        )
        self.session.add(prediction)
        self.session.commit()
        if prediction_setup_id is not None:
            try:
                self._upsert_prediction_setup_observations(prediction_setup_id, dataset_id)
                self.session.commit()
            except sqlalchemy.exc.IntegrityError:
                # A concurrent run of the same setup inserted some of the rows first; they now exist, so retrying updates them.
                self.session.rollback()
                self._upsert_prediction_setup_observations(prediction_setup_id, dataset_id)
                self.session.commit()
        return prediction.id

    def _upsert_prediction_setup_observations(self, prediction_setup_id: int, dataset_id: int) -> None:
        """Record the dataset's target values against the setup, overwriting values from earlier runs."""
        target_column = self.session.exec(select(DataSet.target_column).where(DataSet.id == dataset_id)).one()
        existing = {
            (row.org_unit, row.period): row
            for row in self.session.exec(
                select(PredictionSetupObservation).where(
                    PredictionSetupObservation.prediction_setup_id == prediction_setup_id
                )
            )
        }
        for period, org_unit, stored in DataSetManager(self.session).feature_values(dataset_id, target_column):
            if stored is None or math.isnan(stored):
                continue
            value = float(stored)
            row = existing.get((org_unit, period))
            if row is None:
                row = PredictionSetupObservation(
                    prediction_setup_id=prediction_setup_id,
                    org_unit=org_unit,
                    period=period,
                    disease_cases=value,
                )
            else:
                row.disease_cases = value
            self.session.add(row)


def _run_alembic_migrations(engine, uncommitted_folders: list[str] | None = None):
    """
    Run Alembic migrations programmatically.
    This is called after the custom migration system to apply any Alembic-managed schema changes.

    When the migrations fail after the dataset move wrote its folders, those folders are removed, and
    the ones that cannot be checked yet are added to ``uncommitted_folders`` for the next attempt.
    """
    from alembic.config import Config
    from alembic.migration import MigrationContext
    from alembic.script import ScriptDirectory

    from alembic import command

    logger.info("Running Alembic migrations")

    try:
        alembic_ini_path = _ALEMBIC_INI_PATH

        if not alembic_ini_path.exists():
            logger.warning(f"Alembic config not found at {alembic_ini_path}. Skipping Alembic migrations.")
            return

        # Create Alembic config
        alembic_cfg = Config(str(alembic_ini_path))
        alembic_cfg.attributes["configure_logger"] = False

        # Pass the engine connection to Alembic for programmatic usage
        with engine.connect() as connection:
            alembic_cfg.attributes["connection"] = connection

            migration_context = MigrationContext.configure(connection)
            current_revision = migration_context.get_current_revision()
            if current_revision is None:
                existing_tables = set(sqlalchemy.inspect(connection).get_table_names())
                if "modeltemplatedb" in existing_tables:
                    command.stamp(alembic_cfg, _GENERIC_SCHEMA_ALEMBIC_REVISION)
                    connection.commit()
            else:
                known_revisions = {
                    script.revision for script in ScriptDirectory.from_config(alembic_cfg).walk_revisions()
                }
                if current_revision not in known_revisions:
                    # A newer release migrated this database and the image was rolled back. Its
                    # schema is a superset of this release's, so start without migrating.
                    logger.warning(
                        f"Database is at Alembic revision {current_revision}, which this release does not know. "
                        "Skipping Alembic migrations."
                    )
                    return

            try:
                command.upgrade(alembic_cfg, "head")
                # The revision check above autobegins a transaction on this connection, and
                # Alembic does not commit a transaction it did not start.
                connection.commit()
            except BaseException:
                if uncommitted_folders is not None:
                    uncommitted_folders.extend(alembic_cfg.attributes.get(_DATASET_MOVE_WRITTEN_FOLDERS, []))
                raise

        logger.info("Completed Alembic migrations successfully")

    except Exception as e:
        # Continuing on a partially migrated schema leaves alembic_version stalled and
        # every later revision skipped, so startup has to fail here.
        logger.error(f"Error during Alembic migrations: {e}", exc_info=True)
        # After the connection above has rolled back, so the check does not wait on the migration's locks.
        if uncommitted_folders:
            _remove_unclaimed_dataset_folders(engine, uncommitted_folders)
        raise


def _remove_unclaimed_dataset_folders(engine: Engine, storage_paths: list[str]) -> None:
    """Remove the folders a dataset move wrote but did not commit, and take them off ``storage_paths``.

    A commit that raised may still have gone through, so a folder that a dataset points at is kept.
    Alembic runs every revision in one transaction, so a failed upgrade from before the storage
    columns rolls the ``storage_path`` column back too; then no dataset can point at a folder.
    When the database cannot be asked, every folder stays on the list for the next attempt.
    """
    if not storage_paths:
        return
    try:
        with Session(engine) as session:
            columns = {column["name"] for column in sqlalchemy.inspect(session.connection()).get_columns("dataset")}
            claimed = (
                set(
                    session.exec(select(DataSet.storage_path).where(col(DataSet.storage_path).in_(storage_paths))).all()
                )
                if "storage_path" in columns
                else set()
            )
    except sqlalchemy.exc.SQLAlchemyError:
        logger.warning("Could not check the dataset folders of a move that failed; checking again on retry")
        return
    unclaimed = [path for path in storage_paths if path not in claimed]
    for path in unclaimed:
        dataset_store.remove_dataset_folder(path)
    if unclaimed:
        logger.warning("Removed %d dataset folder(s) written by a move that was not committed", len(unclaimed))
    storage_paths.clear()


def database_is_migrated(engine: Engine) -> bool:
    """Whether the API has migrated the database for this release.

    True at this release's newest Alembic revision, and at a revision this release does not know,
    which a newer release wrote before the image was rolled back (see ``_run_alembic_migrations``).
    """
    from alembic.config import Config
    from alembic.migration import MigrationContext
    from alembic.script import ScriptDirectory

    with engine.connect() as connection:
        current = MigrationContext.configure(connection).get_current_revision()
    if current is None:
        return False
    script = ScriptDirectory.from_config(Config(str(_ALEMBIC_INI_PATH)))
    return current in script.get_heads() or current not in {revision.revision for revision in script.walk_revisions()}


def wait_for_migrated_database(database_url: str, poll_seconds: float = 5.0, report_seconds: float = 60.0) -> None:
    """Block until the API has migrated the database, however long its upgrade takes.

    There is no time limit, since moving a large database to files can take long. The wait is
    logged every ``report_seconds``, so a migration that keeps failing shows in the worker's log.
    """
    probe = create_engine(database_url, poolclass=NullPool)
    try:
        started = time.monotonic()
        next_report = started
        while True:
            reason = "the database is not at this release's revision yet"
            try:
                if database_is_migrated(probe):
                    return
            except sqlalchemy.exc.OperationalError as error:
                reason = f"cannot reach the database: {error.orig}"
            now = time.monotonic()
            if now >= next_report:
                # A warning: Celery sets up logging only after this runs, and Python shows only warnings until then.
                logger.warning(
                    "Waiting for the API to migrate the database before taking jobs (%d s so far): %s. "
                    "If this goes on, check the API's log.",
                    now - started,
                    reason,
                )
                next_report = now + report_seconds
            time.sleep(poll_seconds)
    finally:
        probe.dispose()


def dispose_engine_after_fork() -> None:
    """Give a forked process its own database connections (CLIM-1808).

    gunicorn runs `create_db_and_tables` in its main process and then forks the API
    workers, which inherit the engine's pool and its open connections. Two processes on
    one Postgres connection corrupt each other's protocol state (`lost synchronization
    with server`). `close=False` drops the inherited pool without closing those
    connections, which still belong to the main process.
    """
    if engine is not None:
        engine.dispose(close=False)


def create_db_and_tables():
    # TODO: Read config for options on how to create the database migrate/update/seed/seed_and_update
    engine = get_engine()
    if engine is not None:
        logger.info("Engine set. Creating tables")
        n = 0
        # Folders a failed attempt's dataset move wrote, which could not be checked and removed then.
        uncommitted_folders: list[str] = []
        while n < 30:
            try:
                _remove_unclaimed_dataset_folders(engine, uncommitted_folders)

                # Step 1: Run custom migrations for backward compatibility (v1.0.17, etc.)
                _run_generic_migration(engine)

                # Step 2: Create any new tables that don't exist yet
                SQLModel.metadata.create_all(engine)

                # Step 3: Run Alembic migrations for future schema changes
                _run_alembic_migrations(engine, uncommitted_folders)

                logger.info("Table created and migrations completed")
                break
            except sqlalchemy.exc.OperationalError as e:
                logger.error(f"Failed to create tables: {e}. Trying again")
                n += 1
                time.sleep(1)
                if n >= 20:
                    raise e
        with SessionWrapper(engine) as session:
            from .model_template_seed import seed_configured_models_from_config_dir

            seed_configured_models_from_config_dir(session.session)
            dataset_store.check_writable()
            check_dataset_folders(DataSetManager(session.session))
            _report_orphan_dataset_folders(DataSetManager(session.session))
            # seed_example_datasets(session)
    else:
        logger.warning("Engine not set. Tables not created")


def check_dataset_folders(manager: DataSetManager) -> None:
    """Log the datasets without files or whose folder is missing, and refuse to start when every folder is.

    Every folder missing almost always means the data directory is not the one these datasets were
    written to: a relative ``CHAP_DATA`` read from another folder, or a volume that is not mounted.
    Serving then would answer every dataset with an error, so Chap stops instead.
    """
    without_files = manager.datasets_without_files()
    if without_files:
        logger.error(
            "%d dataset(s) have no files and cannot be read: %s. An older version of Chap saved them after the "
            "upgrade moved the datasets to files, or their file location was cleared. Import them again and delete these.",
            len(without_files),
            ", ".join(map(str, without_files)),
        )
    stored = manager.stored_paths()
    missing = dataset_store.missing_folders(stored)
    if not missing:
        return
    root = dataset_store.datasets_dir().resolve()
    if len(missing) == len(stored):
        raise RuntimeError(
            f"None of the {len(stored)} stored datasets has its folder in {root}. "
            "Check that CHAP_DATA points at the data directory they were written to."
        )
    logger.error(
        "%d of %d stored datasets have no folder in %s and cannot be read: %s",
        len(missing),
        len(stored),
        root,
        ", ".join(missing),
    )


def _report_orphan_dataset_folders(manager: DataSetManager) -> None:
    """Log dataset folders that no dataset points at. They are never removed automatically.

    Removing them would delete every stored dataset if the API were started against the wrong
    database, so an operator checks and removes them by hand.
    """
    try:
        folders = manager.orphan_dataset_folders()
    except OSError:
        logger.exception("Could not list the dataset folders")
        return
    if folders:
        logger.warning(
            "%d dataset folder(s) in %s belong to no dataset in this database and were left in place. "
            "Check that Chap is connected to the right database before removing them: %s",
            len(folders),
            folders[0].parent,
            ", ".join(folder.name for folder in folders),
        )


def _run_v1_0_17_migrations(conn, engine):
    """
    Specific migrations needed when upgrading from v1.0.17 to current version.
    This handles data type conversions and corrections that the generic migration cannot handle.
    """
    logger.info("Running v1.0.17 specific migrations")

    inspector = sqlalchemy.inspect(engine)
    existing_tables = inspector.get_table_names()

    try:
        # Fix: Check if modeltemplatedb table exists and has corrupted data
        if "modeltemplatedb" in existing_tables:
            logger.info("Checking for corrupted PeriodType enum values in modeltemplatedb")

            # Check if there are any rows with invalid enum values (like '1' instead of 'week', 'month', etc.)
            check_sql = """
                SELECT COUNT(*) as count
                FROM modeltemplatedb
                WHERE supported_period_type NOT IN ('week', 'month', 'any', 'year')
            """
            result = conn.execute(sqlalchemy.text(check_sql)).fetchone()

            if result and result[0] > 0:
                logger.warning(f"Found {result[0]} rows with corrupted PeriodType enum values, fixing...")

                # Map common corrupted values to correct enum values
                # If the value is '1', we'll default to 'any' as it's the most permissive
                fix_sql = """
                    UPDATE modeltemplatedb
                    SET supported_period_type = 'any'::periodtype
                    WHERE supported_period_type NOT IN ('week', 'month', 'any', 'year')
                """
                conn.execute(sqlalchemy.text(fix_sql))
                conn.commit()
                logger.info("Fixed corrupted PeriodType enum values")

        # Fix: Ensure JSON columns that should be arrays are arrays, not objects
        if "dataset" in existing_tables:
            columns = {col["name"] for col in inspector.get_columns("dataset")}

            # Fix data_sources if it exists and contains objects instead of arrays
            if "data_sources" in columns:
                logger.info("Fixing data_sources column in dataset table")
                fix_sql = """
                    UPDATE dataset
                    SET data_sources = '[]'::json
                    WHERE data_sources IS NULL OR data_sources::text = '{}'
                """
                conn.execute(sqlalchemy.text(fix_sql))
                conn.commit()

            # Fix org_units if it exists and contains objects instead of arrays
            if "org_units" in columns:
                logger.info("Fixing org_units column in dataset table")
                fix_sql = """
                    UPDATE dataset
                    SET org_units = '[]'::json
                    WHERE org_units IS NULL OR org_units::text = '{}'
                """
                conn.execute(sqlalchemy.text(fix_sql))
                conn.commit()

            # Fix covariates if it contains objects instead of arrays
            if "covariates" in columns:
                logger.info("Fixing covariates column in dataset table")
                fix_sql = """
                    UPDATE dataset
                    SET covariates = '[]'::json
                    WHERE covariates IS NULL OR covariates::text = '{}'
                """
                conn.execute(sqlalchemy.text(fix_sql))
                conn.commit()

        # Fix backtest table JSON columns
        if "backtest" in existing_tables:
            columns = {col["name"] for col in inspector.get_columns("backtest")}

            if "org_units" in columns:
                logger.info("Fixing org_units column in backtest table")
                fix_sql = """
                    UPDATE backtest
                    SET org_units = '[]'::json
                    WHERE org_units IS NULL OR org_units::text = '{}'
                """
                conn.execute(sqlalchemy.text(fix_sql))
                conn.commit()

            if "split_periods" in columns:
                logger.info("Fixing split_periods column in backtest table")
                fix_sql = """
                    UPDATE backtest
                    SET split_periods = '[]'::json
                    WHERE split_periods IS NULL OR split_periods::text = '{}'
                """
                conn.execute(sqlalchemy.text(fix_sql))
                conn.commit()

        # Fix configuredmodeldb table JSON columns
        if "configuredmodeldb" in existing_tables:
            columns = {col["name"] for col in inspector.get_columns("configuredmodeldb")}

            if "user_option_values" in columns:
                logger.info("Fixing user_option_values column in configuredmodeldb table")
                # This one should actually be an object {}, not an array
                fix_sql = """
                    UPDATE configuredmodeldb
                    SET user_option_values = '{}'::json
                    WHERE user_option_values IS NULL
                """
                conn.execute(sqlalchemy.text(fix_sql))
                conn.commit()

            if "additional_continuous_covariates" in columns:
                logger.info("Fixing additional_continuous_covariates column in configuredmodeldb table")
                fix_sql = """
                    UPDATE configuredmodeldb
                    SET additional_continuous_covariates = '[]'::json
                    WHERE additional_continuous_covariates IS NULL OR additional_continuous_covariates::text = '{}'
                """
                conn.execute(sqlalchemy.text(fix_sql))
                conn.commit()

        logger.info("Completed v1.0.17 specific migrations successfully")

    except Exception as e:
        logger.error(f"Error during v1.0.17 migrations: {e}")
        conn.rollback()
        raise


def _schema_managed_by_alembic(engine) -> bool:
    """Whether Alembic alone owns this database's schema (CLIM-1868).

    True when the stored revision is _GENERIC_SCHEMA_ALEMBIC_REVISION or later, or one
    this release does not know (a newer release migrated it). Columns added from model
    metadata there would pre-empt the Alembic revisions that add them.
    """
    from alembic.config import Config
    from alembic.migration import MigrationContext
    from alembic.script import ScriptDirectory

    if not _ALEMBIC_INI_PATH.exists():
        return False
    with engine.connect() as connection:
        current_revision = MigrationContext.configure(connection).get_current_revision()
    if current_revision is None:
        return False
    script = ScriptDirectory.from_config(Config(str(_ALEMBIC_INI_PATH)))
    known_revisions = {revision.revision for revision in script.walk_revisions()}
    managed_revisions = {
        revision.revision
        for revision in script.iterate_revisions("heads", _GENERIC_SCHEMA_ALEMBIC_REVISION, inclusive=True)
    }
    return current_revision in managed_revisions or current_revision not in known_revisions


def _run_generic_migration(engine):
    """
    Generic migration function that adds missing columns to existing tables
    and sets default values for new columns in existing records.

    Only databases from before _GENERIC_SCHEMA_ALEMBIC_REVISION need it; on later
    ones Alembic adds every column.
    """
    if _schema_managed_by_alembic(engine):
        logger.info("Database schema is managed by Alembic, skipping generic migration")
        return

    logger.info("Running generic migration for missing columns")

    with engine.connect() as conn:
        # Run v1.0.17 specific migrations first
        # _run_v1_0_17_migrations(conn, engine)

        # Get current database schema
        inspector = sqlalchemy.inspect(engine)
        existing_tables = inspector.get_table_names()

        for table_name, table in SQLModel.metadata.tables.items():
            if table_name not in existing_tables:
                logger.info(f"Table {table_name} doesn't exist yet, will be created")
                continue

            # Get existing columns in the database
            existing_columns = {col["name"] for col in inspector.get_columns(table_name)}

            # Check for missing columns
            for column in table.columns:
                if column.name not in existing_columns:
                    logger.info(f"Adding missing column {column.name} to table {table_name}")

                    # Add the column
                    column_type = column.type.compile(dialect=engine.dialect)
                    add_column_sql = f"ALTER TABLE {table_name} ADD COLUMN {column.name} {column_type}"

                    try:
                        conn.execute(sqlalchemy.text(add_column_sql))

                        # Set default value based on column type and properties
                        default_value = _get_column_default_value(column)
                        if default_value is not None:
                            update_sql = (
                                f"UPDATE {table_name} SET {column.name} = :default_val WHERE {column.name} IS NULL"  # noqa: S608 — names come from SQLModel metadata
                            )
                            conn.execute(sqlalchemy.text(update_sql), {"default_val": default_value})
                            logger.info(f"Set default value for {column.name} in existing records")

                        conn.commit()
                        logger.info(f"Successfully added column {column.name} to {table_name}")

                    except Exception as e:
                        logger.error(f"Failed to add column {column.name} to {table_name}: {e}")
                        conn.rollback()


def _get_column_default_value(column):
    """
    Determine appropriate default value for a column based on its type and properties.
    """
    # Check if column has a default value defined
    if column.default is not None and hasattr(column.default, "arg") and column.default.arg is not None:
        # Check if it's a factory function (like list or dict)
        if callable(column.default.arg):
            try:
                result = column.default.arg()
                if isinstance(result, list):
                    return "[]"
                elif isinstance(result, dict):
                    return "{}"
            except Exception:  # noqa: S110 — fall back to the raw default
                pass
        return column.default.arg

    # Check column type and provide appropriate defaults
    column_type = str(column.type).lower()

    if "json" in column_type or "pydanticlisttype" in column_type:
        # For JSON columns, only default to [] if there's a default_factory set
        # If there's no explicit default, use NULL (safer for Optional[dict] fields)
        # Most list JSON columns have default_factory=list which is handled above
        return None
    elif "varchar" in column_type or "text" in column_type:
        return ""  # Empty string for text columns
    elif "integer" in column_type or "numeric" in column_type:
        return 0  # Zero for numeric columns
    elif "boolean" in column_type:
        return False  # False for boolean columns
    elif "timestamp" in column_type or "datetime" in column_type:
        return None  # Let NULL remain for timestamps

    return None  # Default to NULL for unknown types

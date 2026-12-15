import logging
from collections.abc import Collection
from typing import cast

from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import col, or_, select

from chap_core.exceptions import ModelTemplateRevisionConflict
from chap_core.model_spec import PeriodType
from chap_core.models.builtin import BUILTIN_SOURCE_PREFIX, builtin_template_config, get_builtin_models
from chap_core.models.external_chapkit_model import ExternalChapkitModelTemplate
from chap_core.models.local_configuration import parse_local_model_config_from_directory

from ..external.github import resolve_commit_sha
from ..file_io.file_paths import get_config_path
from ..models.model_template import ExternalModelTemplate
from .database import SessionWrapper
from .model_templates_and_config_tables import ModelConfiguration, ModelTemplateDB, chapkit_revision_conflict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def add_model_template(model_template: ModelTemplateDB, session_wrapper: SessionWrapper) -> int:
    template_id = session_wrapper.add_or_update_model_template(model_template)
    return template_id


def add_model_template_from_url(
    url: str, session_wrapper: SessionWrapper, version: str, name_override: str | None = None
) -> int:
    # A full sha resolves without a network call, which is what the config files hold.
    source_digest = resolve_commit_sha(url)
    existing = session_wrapper.find_existing_git_model_template(version, name=name_override, github_url=url)
    if existing is None:
        # A git template must point to one revision, so an unknown ref is an error.
        if source_digest is None:
            raise ValueError(f"Could not resolve an immutable source digest for model template URL {url!r}")
        # Read the same revision that CHAP records, because a branch can move.
        source_url = f"{url.partition('@')[0]}@{source_digest}"
        model_template_config = ExternalModelTemplate.fetch_config_from_github_url(source_url)
        model_template_config.version = version
        if name_override is not None:
            model_template_config.name = name_override
        # The name comes from the MLProject, so the version may be stored under it already.
        existing = session_wrapper.find_existing_git_model_template(version, name=model_template_config.name)
        if existing is None:
            return session_wrapper.add_model_template_from_yaml_config(
                model_template_config, source_digest=source_digest
            )
    # The label guards the stored revision. A row seeded before digests were recorded
    # has nothing to compare against and keeps serving its stored source.
    if existing.source_digest is not None and source_digest != existing.source_digest:
        if source_digest is None:
            how_to_fix = f"pin {url!r} to a commit sha, or check that GitHub can be reached, and seed again."
        else:
            how_to_fix = f"add a new version entry for {url.partition('@')[0]} in config/configured_models."
        raise ModelTemplateRevisionConflict(existing.name, version, existing.source_digest, source_digest, how_to_fix)
    return session_wrapper.add_or_update_model_template(existing)


def add_configured_model(
    model_template_id,
    configuration: ModelConfiguration,
    configuration_name: str,
    session_wrapper: SessionWrapper,
    uses_chapkit: bool = False,
) -> int:
    """
    Add a configured model to the database.

    Parameters
    ----------
    model_template_id : int
        The ID of the model template.
    configuration : dict
        The configuration for the model.
    session_wrapper : SessionWrapper
        The session wrapper for database operations.

    Returns
    -------
    int
        The ID of the added model.
    """
    return session_wrapper.add_configured_model(
        model_template_id, configuration, configuration_name, uses_chapkit=uses_chapkit
    )


def get_naive_model_template():
    model_template = ModelTemplateDB(
        name="naive_model",
        version="1",
        display_name="Naive model used for testing",
        required_covariates=["rainfall", "mean_temperature"],
        description="A simple naive model only to be used for testing purposes.",
        supported_period_type=PeriodType.any,
        author="CHAP team",
        author_assessed_status="gray",
        organization="HISP Centre, University of Oslo",
        organization_logo_url="https://landportal.org/sites/default/files/2024-03/university_of_oslo_logo.png",
        source_url="NA",
        contact_email="chap@dhis2.org",
        citation_info='Climate Health Analytics Platform. 2025. "Naive model used for testing". HISP Centre, University of Oslo. https://dhis2-chap.github.io/chap-core/external_models/overview_of_supported_models.html',
    )
    return model_template


def seed_builtin_models(wrapper: SessionWrapper) -> None:
    """Store a template and a default configured model for every registered built-in model.

    Built-in templates that are no longer registered are archived. Their rows stay, so
    backtests that reference them still resolve.
    """
    registered = get_builtin_models()
    for model_class in registered.values():
        spec = model_class.spec
        template_id = wrapper.add_model_template_from_yaml_config(builtin_template_config(spec))
        # The role is not content of the version, so the stored row follows the code.
        wrapper.get_model_template(template_id).role = spec.role
        add_configured_model(
            template_id,
            ModelConfiguration(additional_continuous_covariates=[], user_option_values={}),
            "default",
            wrapper,
        )
    retired = wrapper.session.exec(
        select(ModelTemplateDB).where(
            col(ModelTemplateDB.archived).is_(False),
            col(ModelTemplateDB.source_url).startswith(BUILTIN_SOURCE_PREFIX),
            col(ModelTemplateDB.name).not_in(list(registered)),
        )
    ).all()
    for template in retired:
        if not template.archived:
            wrapper.archive_model_template(cast("int", template.id), all_versions=True)
    wrapper.session.commit()


# These ran in the worker's own R-INLA, which the worker image no longer has.
RETIRED_GIT_TEMPLATE_URLS = (
    "https://github.com/dhis2-chap/chap_auto_ewars",
    "https://github.com/dhis2-chap/chap_auto_ewars_weekly",
    "https://github.com/dhis2-chap/ewars_template",
)


def archive_retired_git_templates(wrapper: SessionWrapper, configured_urls: Collection[str] = ()) -> None:
    """Archive the retired templates in a database that was seeded while they were still configured.

    They are matched on the repository they were seeded from, so a template that reuses
    one of their names from another source is left alone. A repository in ``configured_urls``
    is one the deployment still lists in its own config, so its templates are kept.
    """
    urls = [url for url in RETIRED_GIT_TEMPLATE_URLS if url not in configured_urls]
    if not urls:
        return
    retired = wrapper.session.exec(
        select(ModelTemplateDB).where(
            col(ModelTemplateDB.archived).is_(False),
            or_(*(col(ModelTemplateDB.source_url).startswith(f"{url}@") for url in urls)),
        )
    ).all()
    for template in retired:
        wrapper.archive_model_template(cast("int", template.id))


def seed_configured_models_from_config_dir(
    session, directory=get_config_path() / "configured_models", skip_chapkit_models=False
):
    wrapper = SessionWrapper(session=session)
    configured_models = parse_local_model_config_from_directory(directory)
    archive_retired_git_templates(wrapper, {config.url.removesuffix("/") for config in configured_models})
    for config in configured_models:
        if config.uses_chapkit:
            if skip_chapkit_models:
                continue
            # local model via rest api (chapkit)
            # todo: ignoring versions for now, find out if we want to support or care about versions for chapkit models
            logger.info("Adding chapkit model template from url: {config.url}")
            try:
                with ExternalChapkitModelTemplate(config.url) as template:
                    template.wait_for_healthy(timeout=30)
                    model_template_config, source_digest = template.get_model_template_config_with_digest()
                # A template without a digest could never run, and would burn the version label.
                if source_digest is None:
                    raise ValueError(
                        f"chapkit service at {config.url} reports no git revision. "
                        "Build the image with the GIT_REVISION build arg."
                    )
                logger.info(f"Model template config from chapkit model at {config.url}: {model_template_config}")
                template_id = wrapper.add_model_template_from_yaml_config(
                    model_template_config, source_digest=source_digest
                )
                # A seeded service is not in the registry, so this is the only early warning
                # before a run against a mismatched version is refused.
                conflict = chapkit_revision_conflict(wrapper.get_model_template(template_id), source_digest)
                if conflict is not None:
                    logger.warning(str(conflict))

                logger.info(f"Model has {len(config.configurations)} configured models")
                assert len(config.configurations) > 0, "No configured models found for chapkit model"

                for config_name, configured_model_configuration in config.configurations.items():
                    logger.info(f"Adding configured model {config_name} for chapkit model {config.url}")
                    add_configured_model(
                        template_id, configured_model_configuration, config_name, wrapper, uses_chapkit=True
                    )
            except Exception as e:
                # A failed flush leaves the session unusable until it is rolled back.
                session.rollback()
                if isinstance(e, SQLAlchemyError):
                    raise
                logger.error(
                    f"Could not seed chapkit model at {config.url}: {e}. Skipping this model when seeding the database."
                )
                continue
        else:
            try:
                # for every version, add one for each configured model configuration
                # find latest version in yaml, add that as a model template before for loop
                version, version_commit_or_branch = list(config.versions.items())[-1]
                version_commit_or_branch = version_commit_or_branch.strip("@")
                config.url = config.url.removesuffix("/")

                version_url = f"{config.url}@{version_commit_or_branch}"
                template_id = add_model_template_from_url(version_url, wrapper, version, name_override=config.name)

                for config_name, configured_model_configuration in config.configurations.items():
                    add_configured_model(template_id, configured_model_configuration, config_name, wrapper)
            except Exception as e:
                # A failed flush leaves the session unusable until it is rolled back.
                session.rollback()
                # A relabelled revision is a configuration error that must stop startup.
                if isinstance(e, SQLAlchemyError | ModelTemplateRevisionConflict):
                    raise
                logger.error(
                    f"Could not seed git model at {config.url}: {e}. Skipping this model when seeding the database."
                )
                continue

    # add naive model template
    try:
        naive_template = get_naive_model_template()
        naive_template_id = add_model_template(naive_template, wrapper)
        # and naive configured model
        add_configured_model(
            naive_template_id,
            ModelConfiguration(additional_continuous_covariates=[], user_option_values={}),
            "default",
            wrapper,
        )
        session.commit()
    except Exception as e:
        # Startup must continue without the naive model rather than abort the API.
        session.rollback()
        if isinstance(e, SQLAlchemyError):
            raise
        logger.error(f"Could not seed the naive model: {e}")

    try:
        seed_builtin_models(wrapper)
    except Exception as e:
        # Startup must continue without the built-in models rather than abort the API.
        session.rollback()
        if isinstance(e, SQLAlchemyError):
            raise
        logger.error(f"Could not seed the built-in models: {e}")

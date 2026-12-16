from sqlmodel import Session, select

from chap_core.database.model_templates_and_config_tables import ModelTemplateDB
from chap_core.database.model_spec_tables import ModelSpecRead
from chap_core.rest_api.data_models import (
    ConfiguredModelInfoRead,
    ModelConfigurationCreate,
    ModelTemplateRead,
)
from tests.integration.rest_api.db_endpoint_helpers import (
    client,
    get_content,
    logger,
)


def test_list_models_alias_is_gone(clean_engine, dependency_overrides):
    """The /v1/crud/models alias was removed; /configured-models is the only path."""
    response = client.get("/v1/crud/models")
    assert response.status_code == 404, response.text


def test_list_configured_models(celery_session_worker, dependency_overrides):
    response = client.get("/v1/crud/configured-models")
    assert response.status_code == 200, response.json()
    assert isinstance(response.json(), list)
    for m in response.json():
        logger.info(m)
    assert len(response.json()) > 0
    assert "id" in response.json()[0]
    for attr_name in (
        "displayName",
        "id",
        "description",
        "version",
        "sourceDigest",
        "userOptionValues",
        "additionalContinuousCovariates",
    ):
        """Check these here to make sure camelCase in response"""
        assert attr_name in response.json()[0], response.json()[0].keys()
    models = [ModelSpecRead.model_validate(m) for m in response.json()]
    assert "auto_regressive_monthly" in (m.name for m in models)
    git_model = next(m for m in models if m.name == "auto_regressive_monthly")
    assert "population" in (f.name for f in git_model.covariates)
    assert git_model.source_url is not None
    assert git_model.source_url.startswith("https:/")
    assert git_model.version
    assert isinstance(git_model.additional_continuous_covariates, list)


def test_list_model_templates(dependency_overrides, french_catalog, clean_engine):
    response = client.get("/v1/crud/model-templates")
    assert response.status_code == 200, response.json()
    assert isinstance(response.json(), list)
    for m in response.json():
        logger.info(m)
    assert len(response.json()) > 0
    assert "id" in response.json()[0]
    for attr_name in ("displayName", "id", "description"):
        """Check these here to make sure camelCase in response"""
        assert attr_name in response.json()[0], response.json()[0].keys()
    models = [ModelTemplateRead.model_validate(m) for m in response.json()]
    assert "auto_regressive_monthly" in (m.name for m in models)
    git_model = next(m for m in models if m.name == "auto_regressive_monthly")
    assert "population" in [f for f in git_model.required_covariates], git_model.required_covariates

    english = next(m for m in response.json() if m["name"] == "global_median")
    headers = {"Accept-Language": "fr"}
    translated = client.get("/v1/crud/model-templates", headers=headers).json()
    french = next(m for m in translated if m["name"] == "global_median")
    # Model names stay as their author wrote them, even when the catalog has an entry.
    assert english["displayName"] in french_catalog
    assert french == {**english, "description": french_catalog[english["description"]]}
    configured = client.get("/v1/crud/configured-models", headers=headers).json()
    model = next(m for m in configured if m["name"] == "global_median")
    detail = client.get(f"/v1/crud/configured-models/{model['id']}", headers=headers).json()
    assert detail["modelTemplate"]["displayName"] == english["displayName"]
    assert detail["modelTemplate"]["description"] == french["description"]
    with Session(clean_engine) as session:
        stored = session.exec(select(ModelTemplateDB).where(ModelTemplateDB.name == "global_median")).first()
        assert stored is not None
        assert stored.display_name == english["displayName"]
        assert stored.description == english["description"]


def test_add_configured_model_flow(celery_session_worker, dependency_overrides):
    url = "/v1/crud/model-templates"
    content = get_content(url)
    assert isinstance(content, list)
    for m in content:
        logger.info(m)

    model = next(m for m in content if m["name"] == "auto_regressive_monthly_v2")
    template_id = model["id"]
    print(template_id)
    config = ModelConfigurationCreate(
        name="testing",
        model_template_id=template_id,
        additional_continuous_covariates=["rainfall"],
        user_option_values=dict(learning_rate=0.01, n_iter=3),
    )

    response = client.post("/v1/crud/configured-models", json=config.model_dump())
    assert response.status_code == 200, response.json()


def test_add_configured_model_unknown_template_returns_404(dependency_overrides):
    payload = {"name": "orphan", "modelTemplateId": 999999, "userOptionValues": {}}
    response = client.post("/v1/crud/configured-models", json=payload)
    assert response.status_code == 404, response.text


def test_add_configured_model_without_user_option_values(dependency_overrides):
    """Omitting userOptionValues should not 500; a template with no required user
    options should accept an empty configuration."""
    content = get_content("/v1/crud/model-templates")
    model = next(m for m in content if m["name"] == "naive_model")
    payload = {"name": "naive_without_options", "modelTemplateId": model["id"]}

    response = client.post("/v1/crud/configured-models", json=payload)
    assert response.status_code == 200, response.json()
    assert response.json()["userOptionValues"] == {}


def test_get_configured_model_info(celery_session_worker, dependency_overrides):
    configured = get_content("/v1/crud/configured-models")
    default = next(m for m in configured if m["name"] == "auto_regressive_monthly")

    response = client.get(f"/v1/crud/configured-models/{default['id']}")
    assert response.status_code == 200, response.json()
    body = response.json()
    for key in ("id", "name", "displayName", "modelTemplateId", "modelTemplate"):
        assert key in body, body.keys()
    info = ConfiguredModelInfoRead.model_validate(body)
    assert info.name == "auto_regressive_monthly"

    missing = client.get("/v1/crud/configured-models/999999")
    assert missing.status_code == 404, missing.json()


def _template_with_options_id():
    templates = get_content("/v1/crud/model-templates")
    return next(m for m in templates if m["name"] == "auto_regressive_monthly_v2")["id"]


def test_add_configured_model_with_unknown_option_returns_422(dependency_overrides):
    payload = {"name": "typo", "modelTemplateId": _template_with_options_id(), "userOptionValues": {"n_iterz": 3}}
    response = client.post("/v1/crud/configured-models", json=payload)
    assert response.status_code == 422, response.text
    assert "n_iterz" in response.json()["detail"]


def test_add_configured_model_with_wrong_option_type_returns_422(dependency_overrides):
    payload = {
        "name": "wrong_type",
        "modelTemplateId": _template_with_options_id(),
        "userOptionValues": {"n_iter": "three"},
    }
    response = client.post("/v1/crud/configured-models", json=payload)
    assert response.status_code == 422, response.text
    assert "n_iter: 'three' is not of type" in response.json()["detail"]

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from chap_core.rest_api.app import app
from chap_core.rest_api.auth import SERVICE_KEY_ENV_VAR
from chap_core.rest_api.v1.routers.dependencies import get_settings
from chap_core.rest_api.v2.dependencies import get_orchestrator
from chap_core.rest_api.worker_functions import WorkerConfig

TEST_SERVICE_KEY = "test-service-key"


@pytest.fixture
def client(test_orchestrator, monkeypatch):
    monkeypatch.setenv(SERVICE_KEY_ENV_VAR, TEST_SERVICE_KEY)

    app.dependency_overrides[get_orchestrator] = lambda: test_orchestrator
    app.dependency_overrides[get_settings] = lambda: WorkerConfig()
    yield TestClient(app, raise_server_exceptions=False)
    app.dependency_overrides.clear()


class TestCommonEndpoints:
    def test_root_health_endpoint(self, client):
        response = client.get("/health")

        assert response.status_code == 200
        assert response.json() == {"status": "success", "message": "healthy"}

    def test_readiness_all_ok(self, client, monkeypatch):
        from chap_core.rest_api import common_routes

        monkeypatch.setattr(common_routes, "_check_db", lambda: "ok")
        monkeypatch.setattr(common_routes, "_check_redis", lambda: "ok")
        monkeypatch.setattr(common_routes, "_check_celery", lambda: "ok")

        response = client.get("/health/ready")

        assert response.status_code == 200
        assert response.json() == {
            "status": "success",
            "checks": {"db": "ok", "redis": "ok", "celery": "ok"},
        }

    def test_readiness_returns_503_when_a_dependency_is_down(self, client, monkeypatch):
        from chap_core.rest_api import common_routes

        monkeypatch.setattr(common_routes, "_check_db", lambda: "ok")
        monkeypatch.setattr(common_routes, "_check_redis", lambda: "error: ConnectionError")
        monkeypatch.setattr(common_routes, "_check_celery", lambda: "ok")

        response = client.get("/health/ready")

        assert response.status_code == 503
        body = response.json()
        assert body["status"] == "unhealthy"
        assert body["checks"]["db"] == "ok"
        assert body["checks"]["redis"] == "error: ConnectionError"
        assert body["checks"]["celery"] == "ok"

    def test_probe_roundtrip_ok(self, client, monkeypatch):
        from chap_core.rest_api import common_routes

        monkeypatch.setattr(common_routes, "_check_celery_db_roundtrip", lambda: "ok")

        response = client.get("/health/probe")

        assert response.status_code == 200
        assert response.json() == {
            "status": "success",
            "checks": {"celery_db_roundtrip": "ok"},
        }

    def test_probe_returns_503_on_roundtrip_failure(self, client, monkeypatch):
        from chap_core.rest_api import common_routes

        monkeypatch.setattr(common_routes, "_check_celery_db_roundtrip", lambda: "error: TimeoutError")

        response = client.get("/health/probe")

        assert response.status_code == 503
        body = response.json()
        assert body["status"] == "unhealthy"
        assert body["checks"]["celery_db_roundtrip"] == "error: TimeoutError"

    @pytest.mark.parametrize("redis_is_up", [False, True])
    def test_probe_returns_503_when_its_task_cannot_be_sent(self, client, monkeypatch, redis_is_up):
        from chap_core.rest_api import common_routes

        sent = []

        def ping():
            if not redis_is_up:
                raise ConnectionError

        def send_task(name):
            sent.append(name)
            raise RuntimeError("Retry limit exceeded")

        monkeypatch.setattr(common_routes, "load_redis", lambda: SimpleNamespace(ping=ping))
        monkeypatch.setattr(common_routes.celery_app, "send_task", send_task)

        response = client.get("/health/probe")

        assert response.status_code == 503
        error = "error: RuntimeError" if redis_is_up else "error: ConnectionError"
        assert response.json() == {"status": "unhealthy", "checks": {"celery_db_roundtrip": error}}
        assert bool(sent) == redis_is_up, "without Redis, sending the task takes about 20 seconds to fail"

    def test_root_system_info_endpoint(self, client):
        response = client.get("/system/info")

        assert response.status_code == 200
        data = response.json()
        assert "chap_core_version" in data
        assert "python_version" in data
        assert "server_date" in data
        assert "server_time_zone_id" in data
        assert "revision" in data

    def test_system_info_server_date_is_recent(self, client):
        before = datetime.now(timezone.utc)
        response = client.get("/system/info")
        after = datetime.now(timezone.utc)

        server_date = datetime.fromisoformat(response.json()["server_date"])
        assert before <= server_date <= after


class TestV2Mounting:
    def test_v2_services_endpoint(self, client):
        response = client.get("/v2/services")

        assert response.status_code == 200
        data = response.json()
        assert "count" in data
        assert "services" in data

    def test_v2_register_endpoint(self, client):
        payload = {
            "url": "http://model-service:8080",
            "info": {
                "id": "test-model",
                "display_name": "Test Model",
                "model_metadata": {"author": "Test Author"},
                "period_type": "monthly",
            },
        }

        response = client.post(
            "/v2/services/$register",
            json=payload,
            headers={"X-Service-Key": TEST_SERVICE_KEY},
        )

        assert response.status_code == 200
        assert response.json()["status"] == "registered"


class TestOpenAPITags:
    def test_openapi_tags_present_and_ordered(self, client):
        response = client.get("/openapi.json")
        assert response.status_code == 200
        schema = response.json()
        tag_names = [tag["name"] for tag in schema["tags"]]
        expected = [
            "System",
            "Backtests",
            "Metrics",
            "Predictions",
            "Datasets",
            "Models",
            "Prediction Setups",
            "Signals",
            "Signal Policies",
            "Alerts (deprecated)",
            "Visualizations",
            "Jobs",
            "Services",
        ]
        assert tag_names == expected

    def test_no_untagged_endpoints(self, client):
        response = client.get("/openapi.json")
        schema = response.json()
        defined_tags = {tag["name"] for tag in schema["tags"]}
        for path, methods in schema["paths"].items():
            for method, details in methods.items():
                if method in ("get", "post", "put", "patch", "delete"):
                    endpoint_tags = details.get("tags", [])
                    assert endpoint_tags, f"{method.upper()} {path} has no tags"
                    for tag in endpoint_tags:
                        assert tag in defined_tags, f"{method.upper()} {path} uses undefined tag '{tag}'"


class TestOpenAPIOperationIds:
    """A duplicate operationId silently breaks generated clients, so lock uniqueness in."""

    HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

    def _operations(self, schema):
        for path, methods in schema["paths"].items():
            for method, details in methods.items():
                if method in self.HTTP_METHODS:
                    yield path, method, details

    def test_operation_ids_are_unique(self, client):
        response = client.get("/openapi.json")
        assert response.status_code == 200
        schema = response.json()

        seen = {}
        for path, method, details in self._operations(schema):
            operation_id = details["operationId"]
            assert operation_id not in seen, (
                f"{method.upper()} {path} reuses operationId '{operation_id}' from {seen[operation_id]}"
            )
            seen[operation_id] = f"{method.upper()} {path}"

    def test_proxy_route_is_not_in_the_schema(self, client):
        """A pass-through proxy has no describable schema, so it stays out of the generated client."""
        schema = client.get("/openapi.json").json()

        assert "/v2/services/{service_id}/run/{path}" not in schema["paths"]

    def test_make_prediction_is_deprecated(self, client):
        schema = client.get("/openapi.json").json()

        assert schema["paths"]["/v1/analytics/make-prediction"]["post"]["deprecated"] is True

    def test_inline_backtest_is_deprecated_in_favour_of_dataset_import(self, client):
        schema = client.get("/openapi.json").json()
        operation = schema["paths"]["/v1/analytics/create-backtest-with-data/"]["post"]

        assert operation["deprecated"] is True
        for path in ("/v1/analytics/make-dataset", "/v1/analytics/create-backtests"):
            assert path in operation["description"]
            assert not schema["paths"][path]["post"].get("deprecated", False)


class TestDocs:
    def test_docs_accessible(self, client):
        response = client.get("/docs")

        assert response.status_code == 200

    def test_redoc_accessible(self, client):
        response = client.get("/redoc")

        assert response.status_code == 200

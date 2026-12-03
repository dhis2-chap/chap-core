import logging
import subprocess
from types import SimpleNamespace

import httpx
import pytest
import yaml

from chap_core.admin_cli import app as admin_app
from chap_core.cli import app
from chap_core.cli_endpoints import marketplace
from chap_core.cli_endpoints.marketplace import install, install_all, uninstall, update, update_all
from chap_core.services.model_marketplace import configured_model_requests, list_models, resolve_model
from tests.cli_endpoints.conftest import CUSTOM_SERVICE_INFO


def test_resolves_stable_not_latest(marketplace_model, marketplace_http):
    marketplace_model["channels"]["latest"] = "99.0.0"
    marketplace_model["versions"].insert(
        0, {**marketplace_model["versions"][0], "version": "99.0.0", "status": "unstable"}
    )
    pin = resolve_model(marketplace_model["id"])
    assert pin.version == "0.1.0"
    digest = marketplace_model["versions"][1]["image_digest"]
    assert pin.image == f"{marketplace_model['source']['image']}:sha-57eeb78@{digest}"
    assert pin.commit == marketplace_model["versions"][1]["commit"]
    assert len(marketplace_http) == 2


@pytest.mark.parametrize("status", ["unstable", "deprecated", "yanked"])
def test_refuses_unverified_stable(marketplace_model, marketplace_http, status):
    marketplace_model["versions"][0]["status"] = status
    with pytest.raises(ValueError, match="no verified stable"):
        resolve_model(marketplace_model["id"])


def test_refuses_missing_stable(marketplace_model, marketplace_http):
    marketplace_model["channels"]["stable"] = "missing"
    with pytest.raises(ValueError, match="no verified stable"):
        resolve_model(marketplace_model["id"])


@pytest.mark.parametrize("tag", ["latest", "main", "v1", "sha-0000000", "sha-", "sha-57eeb"])
def test_refuses_invalid_pin(marketplace_model, marketplace_http, tag):
    marketplace_model["versions"][0]["image_tag"] = tag
    with pytest.raises(ValueError, match="invalid stable image pin"):
        resolve_model(marketplace_model["id"])


def test_refuses_stable_version_without_digest(marketplace_model, marketplace_http):
    del marketplace_model["versions"][0]["image_digest"]
    with pytest.raises(ValueError, match="no image digest"):
        resolve_model(marketplace_model["id"])


@pytest.mark.parametrize("digest", ["sha256:abc", "md5:" + "0" * 64, "sha256:" + "G" * 64])
def test_rejects_malformed_digest(marketplace_model, marketplace_http, digest):
    marketplace_model["versions"][0]["image_digest"] = digest
    with pytest.raises(ValueError, match="image_digest"):
        resolve_model(marketplace_model["id"])


def test_refuses_starter(marketplace_model, marketplace_http):
    marketplace_model["kind"] = "starter"
    with pytest.raises(ValueError, match="starter"):
        resolve_model(marketplace_model["id"])


def test_custom_registry_url_is_used(marketplace_model, marketplace_http, monkeypatch):
    monkeypatch.setenv("CHAP_MARKETPLACE_URL", "https://models.example.org/registry/")
    resolve_model(marketplace_model["id"])
    assert marketplace_http == [
        "https://models.example.org/registry/registry.yaml",
        f"https://models.example.org/registry/models/{marketplace_model['id']}.yaml",
    ]


def test_custom_registry_requires_risk_acceptance(marketplace_model, marketplace_http, model_deployment, monkeypatch):
    monkeypatch.setenv("CHAP_MARKETPLACE_URL", "https://models.example.org/registry")
    with pytest.raises(SystemExit):
        install(marketplace_model["id"])
    model_deployment.runner.assert_not_called()
    install(marketplace_model["id"], accept_risk=True)
    config = yaml.safe_load(model_deployment.overlay.read_text())
    assert config["services"][f"marketplace-{marketplace_model['service_id']}"]["x-chap-custom"] is False


def test_accepts_full_length_sha_tag(marketplace_model, marketplace_http):
    commit = marketplace_model["versions"][0]["commit"]
    marketplace_model["versions"][0]["image_tag"] = f"sha-{commit}"
    assert f":sha-{commit}@sha256:" in resolve_model(marketplace_model["id"]).image


def test_unknown_model_never_fetches_arbitrary_path(marketplace_http):
    with pytest.raises(ValueError, match="not listed"):
        resolve_model("../../custom")
    assert len(marketplace_http) == 1


def test_list_models_fetches_every_listed_entry(marketplace_model, marketplace_http):
    entries, invalid = list_models()
    assert [entry.id for entry in entries] == [marketplace_model["id"]]
    assert invalid == {}
    assert len(marketplace_http) == 2


def test_list_models_reports_an_invalid_entry_instead_of_failing(marketplace_model, marketplace_http):
    marketplace_model["schema_version"] = 999
    entries, invalid = list_models()
    assert entries == []
    assert list(invalid) == [f"models/{marketplace_model['id']}.yaml"]


def test_configured_model_requests_split_out_the_reserved_config_keys(marketplace_model, marketplace_http):
    pin = resolve_model(marketplace_model["id"])
    requests = configured_model_requests(pin, 7)
    assert [r["name"] for r in requests] == ["monthly_climate", "monthly_selfhistory"]
    assert all(r["model_template_id"] == 7 for r in requests)
    climate, selfhistory = requests
    assert climate["additional_continuous_covariates"] == ["rainfall", "mean_temperature", "mean_relative_humidity"]
    assert selfhistory["additional_continuous_covariates"] == []
    assert climate["user_option_values"] == {
        "n_target_lags": 6,
        "n_samples": 100,
        "rf_max_depth": 10,
        "rf_min_samples_leaf": 5,
    }


def test_configured_model_without_covariates_gets_the_registry_defaults(marketplace_model, marketplace_http):
    del marketplace_model["configurations"]["monthly_climate"]["config"]["additional_continuous_covariates"]
    request = configured_model_requests(resolve_model(marketplace_model["id"]), 1)[0]
    assert request["additional_continuous_covariates"] == marketplace_model["covariates"]["defaults"]


def test_install_and_update_register_the_model_and_preserve_settings_and_data(
    marketplace_model, marketplace_http, model_deployment
):
    model = marketplace_model["id"]
    chap = model_deployment.chap
    admin_app(["install", model], result_action="return_value")
    installed = yaml.safe_load(model_deployment.overlay.read_text())
    service_name = f"marketplace-{marketplace_model['service_id']}"
    service = installed["services"][service_name]
    assert service["image"].endswith(f":sha-57eeb78@{marketplace_model['versions'][0]['image_digest']}")
    assert service["environment"]["SERVICEKIT_ORCHESTRATOR_URL"].endswith("/$$register")
    assert service["environment"]["SERVICEKIT_HOST"] == service_name
    assert service["x-chap-template"] == marketplace_model["service_id"]
    # chapkit writes its database under data/ in the image's working directory.
    assert service["volumes"][0] == f"{service_name}-data:/app/data"
    assert "ports" not in service
    # The template is what the started service reports, and the configurations are the entry's.
    assert [(t["name"], t["version"], t["sourceDigest"]) for t in chap.templates] == [
        (marketplace_model["service_id"], "0.1.0", marketplace_model["versions"][0]["commit"])
    ]
    assert (
        "POST",
        "/v1/crud/model-templates/from-service",
        {"service_id": marketplace_model["service_id"], "role": None, "benchmarking": False},
    ) in chap.requests
    assert [(m["name"], m["modelTemplateId"]) for m in chap.configured_models] == [
        ("monthly_climate", 1),
        ("monthly_selfhistory", 1),
    ]
    service["cpus"] = 2
    model_deployment.overlay.write_text(yaml.safe_dump(installed))

    marketplace_model["versions"][0].update(
        version="0.2.0", commit="a" * 40, image_tag="sha-aaaaaaa", image_digest="sha256:" + "a" * 64
    )
    marketplace_model["channels"]["stable"] = "0.2.0"
    admin_app(["update", model], result_action="return_value")
    updated = yaml.safe_load(model_deployment.overlay.read_text())
    assert updated["services"][service_name]["image"].endswith(":sha-aaaaaaa@sha256:" + "a" * 64)
    assert updated["services"][service_name]["cpus"] == 2
    assert updated["services"][service_name]["volumes"] == service["volumes"]
    assert updated["volumes"] == installed["volumes"]
    # A digest-pinned previous image cannot move, so no image ID is kept for a rollback.
    assert model_deployment.runner.call_count == 5
    assert "--no-deps" in model_deployment.runner.call_args.args[0]
    # The new version is a new template row with its own configurations; the old row stays.
    assert [(t["version"], t["isLive"]) for t in chap.templates] == [("0.1.0", False), ("0.2.0", True)]
    assert [m["modelTemplateId"] for m in chap.configured_models] == [1, 1, 2, 2]


def test_install_registers_nothing_when_the_service_does_not_start(marketplace_model, model_deployment, caplog):
    model = marketplace_model["id"]
    chap = model_deployment.chap
    run = model_deployment.runner.side_effect

    def fail_start(command, **kwargs):
        if "up" in command:
            raise subprocess.CalledProcessError(1, command)
        return run(command, **kwargs)

    model_deployment.runner.side_effect = fail_start
    with pytest.raises(SystemExit):
        install(model)
    assert chap.templates == [] and chap.configured_models == []
    assert not model_deployment.overlay.exists()
    assert "removing the model service" in caplog.text
    commands = [call.args[0] for call in model_deployment.runner.call_args_list]
    assert commands[-1][-4:] == ["rm", "--stop", "--force", f"marketplace-{marketplace_model['service_id']}"]

    model_deployment.runner.side_effect = run
    install(model)
    assert len(chap.templates) == 1 and len(chap.configured_models) == 2
    assert model_deployment.overlay.exists()


def test_install_can_be_repeated_after_a_failed_configuration(marketplace_model, model_deployment):
    """A template stored before the configurations failed is reused, not refused, on the retry."""
    model = marketplace_model["id"]
    chap = model_deployment.chap
    handle = chap.handle

    def refuse_configurations(request):
        if request.url.path == "/v1/crud/configured-models":
            return httpx.Response(500, json={"detail": "database down"})
        return handle(request)

    chap.handle = refuse_configurations
    with pytest.raises(SystemExit):
        install(model)
    assert [t["archived"] for t in chap.templates] == [True] and chap.configured_models == []
    assert not model_deployment.overlay.exists()

    chap.handle = handle
    install(model)
    assert [t["archived"] for t in chap.templates] == [False] and len(chap.configured_models) == 2
    assert model_deployment.overlay.exists()


def test_failed_configuration_during_update_retires_the_new_version_and_restores_the_old(
    marketplace_model, model_deployment
):
    model = marketplace_model["id"]
    chap = model_deployment.chap
    install(model)
    previous = model_deployment.overlay.read_text()
    marketplace_model["versions"].append(
        {**marketplace_model["versions"][0], "version": "0.2.0", "commit": "a" * 40, "image_tag": "sha-aaaaaaa"}
    )
    marketplace_model["channels"]["stable"] = "0.2.0"
    handle = chap.handle

    def refuse_second_configuration(request):
        if request.url.path == "/v1/crud/configured-models" and len(chap.configured_models) == 3:
            return httpx.Response(500, json={"detail": "database down"})
        return handle(request)

    chap.handle = refuse_second_configuration
    with pytest.raises(SystemExit):
        update(model)
    assert model_deployment.overlay.read_text() == previous
    # CHAP is back on the old version, which the restored container runs.
    assert [(t["version"], t["isLive"], t["archived"]) for t in chap.templates] == [
        ("0.1.0", True, False),
        ("0.2.0", False, True),
    ]
    assert [(m["modelTemplateId"], m["archived"]) for m in chap.configured_models] == [
        (1, False),
        (1, False),
        (2, True),
    ]
    assert ("DELETE", "/v1/crud/model-templates/2", None) in chap.requests
    assert chap.services[-1]["info"]["version"] == "0.1.0"


def test_entry_without_configurations_gets_a_default_one(marketplace_model, marketplace_http, model_deployment):
    del marketplace_model["configurations"]
    requests = configured_model_requests(resolve_model(marketplace_model["id"]), 3)
    assert requests == [
        {
            "name": "default",
            "model_template_id": 3,
            "user_option_values": {},
            "additional_continuous_covariates": marketplace_model["covariates"]["defaults"],
        }
    ]
    install(marketplace_model["id"])
    assert [m["name"] for m in model_deployment.chap.configured_models] == ["default"]


def test_install_passes_the_comparison_role_from_the_entry(marketplace_model, model_deployment):
    marketplace_model["role"] = "comparison"
    install(marketplace_model["id"])
    assert (
        "POST",
        "/v1/crud/model-templates/from-service",
        {"service_id": marketplace_model["service_id"], "role": "comparison", "benchmarking": False},
    ) in model_deployment.chap.requests


def test_install_passes_the_benchmarking_flag_from_the_entry(marketplace_model, model_deployment):
    marketplace_model["benchmarking"] = True
    install(marketplace_model["id"])
    assert (
        "POST",
        "/v1/crud/model-templates/from-service",
        {"service_id": marketplace_model["service_id"], "role": None, "benchmarking": True},
    ) in model_deployment.chap.requests


def test_install_uses_the_configured_chap_url_and_token(marketplace_model, model_deployment, monkeypatch):
    monkeypatch.setenv("CHAP_URL", "http://chap.example.org")
    monkeypatch.setenv("CHAP_API_TOKEN", "secret")
    install(marketplace_model["id"])
    assert len(model_deployment.chap.templates) == 1


def test_install_fails_before_docker_when_chap_is_unreachable(marketplace_model, model_deployment, caplog):
    with pytest.raises(SystemExit):
        install(marketplace_model["id"], url="http://nowhere.example.org")
    model_deployment.runner.assert_not_called()
    assert "Could not reach CHAP at http://nowhere.example.org" in caplog.text


def test_install_reports_a_refused_revision_and_removes_the_service(marketplace_model, model_deployment, caplog):
    model_deployment.chap.templates.append(
        {
            "id": 1,
            "name": marketplace_model["service_id"],
            "version": "0.1.0",
            "sourceDigest": "b" * 40,
            "isLive": True,
            "archived": False,
        }
    )
    with pytest.raises(SystemExit):
        install(marketplace_model["id"])
    assert "409" in caplog.text and "write-once" in caplog.text
    assert model_deployment.runner.call_args.args[0][-4:] == [
        "rm",
        "--stop",
        "--force",
        f"marketplace-{marketplace_model['service_id']}",
    ]
    assert not model_deployment.overlay.exists()


def test_install_waits_for_the_pinned_revision_to_register(marketplace_model, model_deployment, monkeypatch, caplog):
    """A registration from another build, such as the previous container's, is not taken for the new one."""
    monkeypatch.setattr(marketplace, "REGISTRATION_TIMEOUT", 0)
    model_deployment.registers = False
    service_name = f"marketplace-{marketplace_model['service_id']}"
    model_deployment.chap.register(
        service_name, {"id": marketplace_model["service_id"], "version": "0.1.0", "git_revision": "b" * 40}
    )
    with pytest.raises(SystemExit):
        install(marketplace_model["id"])
    assert f"with git revision {marketplace_model['versions'][0]['commit']}" in caplog.text
    # The template the earlier build registered is left as it was, and gets no configurations.
    assert [(t["sourceDigest"], t["archived"]) for t in model_deployment.chap.templates] == [("b" * 40, False)]
    assert model_deployment.chap.configured_models == []
    assert not model_deployment.overlay.exists()


def test_failed_install_retires_the_template_its_service_registered(marketplace_model, model_deployment, monkeypatch):
    """Registration makes a first version live at once, so a failed install must take it back."""
    monkeypatch.setattr(marketplace, "REGISTRATION_TIMEOUT", 0)
    model_deployment.reports = {"git_revision": "b" * 40}
    with pytest.raises(SystemExit):
        install(marketplace_model["id"])
    chap = model_deployment.chap
    assert [(t["name"], t["archived"]) for t in chap.templates] == [(marketplace_model["service_id"], True)]
    assert chap.services == []
    assert not model_deployment.overlay.exists()


@pytest.mark.parametrize("error", [KeyboardInterrupt, TypeError])
def test_interrupted_install_retires_the_template_and_removes_the_service(marketplace_model, model_deployment, error):
    """Any exception after the service starts is rolled back, not only the expected deployment errors."""
    chap = model_deployment.chap
    handle = chap.handle

    def interrupt_configurations(request):
        if request.url.path == "/v1/crud/configured-models" and chap.configured_models:
            raise error
        return handle(request)

    chap.handle = interrupt_configurations
    with pytest.raises(error):
        install(marketplace_model["id"])
    assert [t["archived"] for t in chap.templates] == [True]
    assert model_deployment.runner.call_args.args[0][-4:] == [
        "rm",
        "--stop",
        "--force",
        f"marketplace-{marketplace_model['service_id']}",
    ]
    assert not model_deployment.overlay.exists()


def test_failed_redeploy_of_the_live_version_keeps_it_live(marketplace_model, model_deployment):
    model = marketplace_model["id"]
    chap = model_deployment.chap
    install(model)
    handle = chap.handle

    def refuse_configurations(request):
        if request.url.path == "/v1/crud/configured-models":
            return httpx.Response(500, json={"detail": "database down"})
        return handle(request)

    chap.handle = refuse_configurations
    with pytest.raises(SystemExit):
        update(model, platform="linux/amd64")
    assert [(t["version"], t["isLive"], t["archived"]) for t in chap.templates] == [("0.1.0", True, False)]
    assert not any(m["archived"] for m in chap.configured_models)


def test_install_refuses_a_service_that_reports_another_model_id(marketplace_model, model_deployment, caplog):
    model_deployment.reports = {"id": "chapkit-ewars-model"}
    with pytest.raises(SystemExit):
        install(marketplace_model["id"])
    assert "registered as 'chapkit-ewars-model'" in caplog.text
    chap = model_deployment.chap
    # What the impostor registered is taken back, so the real service registers again.
    assert [(t["name"], t["archived"]) for t in chap.templates] == [("chapkit-ewars-model", True)]
    assert chap.services == []
    assert chap.configured_models == []
    assert not model_deployment.overlay.exists()


def test_custom_image_cannot_take_over_a_model_another_install_serves(model_deployment, caplog):
    chap = model_deployment.chap
    chap.register("marketplace-other", CUSTOM_SERVICE_INFO)
    with pytest.raises(SystemExit):
        install("custom", image="example/model:v1", accept_risk=True)
    assert "already a model in CHAP" in caplog.text
    assert [(t["name"], t["archived"]) for t in chap.templates] == [("custom-model", False)]
    assert chap.configured_models == []
    assert chap.services == []
    assert not model_deployment.overlay.exists()


def test_install_all_installs_every_verified_model_once(marketplace_model, model_deployment, caplog):
    chap = model_deployment.chap
    admin_app(["install-all"], result_action="return_value")
    service_name = f"marketplace-{marketplace_model['service_id']}"
    assert list(yaml.safe_load(model_deployment.overlay.read_text())["services"]) == [service_name]
    assert len(chap.templates) == 1 and len(chap.configured_models) == 2
    calls = model_deployment.runner.call_count

    with caplog.at_level(logging.INFO):
        install_all()
    assert model_deployment.runner.call_count == calls
    assert f"Skipping {marketplace_model['id']}: already installed" in caplog.text


@pytest.mark.parametrize("change", [{"kind": "starter"}, {"channels": {"stable": "missing"}}])
def test_install_all_skips_entries_that_cannot_be_installed(marketplace_model, model_deployment, caplog, change):
    marketplace_model.update(change)
    with caplog.at_level(logging.INFO):
        install_all()
    model_deployment.runner.assert_not_called()
    assert f"Skipping {marketplace_model['id']}" in caplog.text


def test_install_all_reports_the_models_that_failed(marketplace_model, model_deployment, monkeypatch, caplog):
    model_deployment.registers = False
    monkeypatch.setattr(marketplace, "REGISTRATION_TIMEOUT", 0)
    with pytest.raises(SystemExit):
        install_all()
    assert f"Could not install {marketplace_model['id']}" in caplog.text


def test_install_all_reports_an_unreadable_entry_and_installs_the_others(model_deployment, monkeypatch, caplog):
    def with_an_unreadable_entry(base_url=None):
        entries, invalid = list_models(base_url)
        return entries, {**invalid, "models/broken.yaml": "schema_version must be 2"}

    monkeypatch.setattr("chap_core.services.model_marketplace.list_models", with_an_unreadable_entry)
    with pytest.raises(SystemExit):
        install_all()
    assert "Could not read models/broken.yaml from the marketplace" in caplog.text
    assert "Could not install models/broken.yaml" in caplog.text
    assert len(model_deployment.chap.configured_models) == 2


def test_install_all_reports_a_badly_named_entry_and_installs_the_others(model_deployment, monkeypatch, caplog):
    def with_a_badly_named_entry(base_url=None):
        entries, invalid = list_models(base_url)
        return [entries[0].model_copy(update={"id": "bad-name"}), *entries], invalid

    monkeypatch.setattr("chap_core.services.model_marketplace.list_models", with_a_badly_named_entry)
    with pytest.raises(SystemExit):
        install_all()
    assert "Could not install bad-name" in caplog.text
    assert len(model_deployment.chap.configured_models) == 2


def test_install_all_from_another_registry_requires_risk_acceptance(marketplace_model, model_deployment, monkeypatch):
    monkeypatch.setenv("CHAP_MARKETPLACE_URL", "https://models.example.org/registry")
    with pytest.raises(SystemExit):
        install_all()
    model_deployment.runner.assert_not_called()
    install_all(accept_risk=True)
    assert len(model_deployment.chap.templates) == 1


def test_update_all_updates_only_models_whose_stable_version_changed(marketplace_model, model_deployment, caplog):
    chap = model_deployment.chap
    install(marketplace_model["id"])
    calls = model_deployment.runner.call_count
    with caplog.at_level(logging.INFO):
        admin_app(["update-all"], result_action="return_value")
    assert model_deployment.runner.call_count == calls
    assert f"Skipping {marketplace_model['id']}: already on the stable version 0.1.0" in caplog.text

    marketplace_model["versions"][0].update(
        version="0.2.0", commit="a" * 40, image_tag="sha-aaaaaaa", image_digest="sha256:" + "a" * 64
    )
    marketplace_model["channels"]["stable"] = "0.2.0"
    update_all()
    service = yaml.safe_load(model_deployment.overlay.read_text())["services"][
        f"marketplace-{marketplace_model['service_id']}"
    ]
    assert service["image"].endswith(":sha-aaaaaaa@sha256:" + "a" * 64) and service["x-chap-version"] == "0.2.0"
    assert [(t["version"], t["isLive"]) for t in chap.templates] == [("0.1.0", False), ("0.2.0", True)]


def test_update_all_stores_a_changed_benchmarking_flag_without_a_new_version(marketplace_model, model_deployment):
    install(marketplace_model["id"])
    calls = model_deployment.runner.call_count
    marketplace_model["benchmarking"] = True
    update_all()
    # Nothing is redeployed; only the flag of the entry is stored again.
    assert model_deployment.runner.call_count == calls
    assert model_deployment.chap.requests[-1] == (
        "POST",
        "/v1/crud/model-templates/from-service",
        {"service_id": marketplace_model["service_id"], "role": None, "benchmarking": True},
    )


def test_update_all_moves_a_tag_only_install_to_the_digest_pin(marketplace_model, model_deployment):
    install(marketplace_model["id"])
    service_name = f"marketplace-{marketplace_model['service_id']}"
    installed = yaml.safe_load(model_deployment.overlay.read_text())
    pinned = installed["services"][service_name]["image"]
    # An install from before digests stored only the tag.
    installed["services"][service_name]["image"] = pinned.partition("@")[0]
    model_deployment.overlay.write_text(yaml.safe_dump(installed))
    update_all()
    service = yaml.safe_load(model_deployment.overlay.read_text())["services"][service_name]
    assert service["image"] == pinned and service["x-chap-version"] == "0.1.0"


def test_update_all_leaves_models_that_are_not_installed(marketplace_model, model_deployment):
    update_all()
    model_deployment.runner.assert_not_called()
    assert not model_deployment.overlay.exists()


def test_update_all_leaves_a_model_from_another_registry(marketplace_model, model_deployment, monkeypatch):
    monkeypatch.setenv("CHAP_MARKETPLACE_URL", "https://models.example.org/registry")
    install(marketplace_model["id"], accept_risk=True)
    installed = model_deployment.overlay.read_text()
    calls = model_deployment.runner.call_count
    monkeypatch.delenv("CHAP_MARKETPLACE_URL")
    marketplace_model["versions"][0].update(version="0.2.0", commit="a" * 40, image_tag="sha-aaaaaaa")
    marketplace_model["channels"]["stable"] = "0.2.0"
    update_all()
    assert model_deployment.runner.call_count == calls
    assert model_deployment.overlay.read_text() == installed


def test_update_all_keeps_a_model_without_a_verified_stable_version(marketplace_model, model_deployment, caplog):
    install(marketplace_model["id"])
    installed = model_deployment.overlay.read_text()
    calls = model_deployment.runner.call_count
    marketplace_model["versions"][0]["status"] = "yanked"
    with caplog.at_level(logging.INFO):
        update_all()
    assert model_deployment.runner.call_count == calls
    assert model_deployment.overlay.read_text() == installed
    assert f"Skipping {marketplace_model['id']}: Model '{marketplace_model['id']}' has no verified stable" in (
        caplog.text
    )


def test_update_all_reports_the_models_that_failed(marketplace_model, model_deployment, monkeypatch, caplog):
    install(marketplace_model["id"])
    installed = model_deployment.overlay.read_text()
    marketplace_model["versions"][0].update(version="0.2.0", commit="a" * 40, image_tag="sha-aaaaaaa")
    marketplace_model["channels"]["stable"] = "0.2.0"
    model_deployment.registers = False
    monkeypatch.setattr(marketplace, "REGISTRATION_TIMEOUT", 0)
    with pytest.raises(SystemExit):
        update_all()
    assert f"Could not update {marketplace_model['id']}" in caplog.text
    assert model_deployment.overlay.read_text() == installed


def test_custom_requires_risk_acceptance_each_time(model_deployment, caplog):
    with pytest.raises(SystemExit):
        install("custom", image="example/model:v1")
    model_deployment.runner.assert_not_called()
    assert "accept responsibility" in caplog.text
    install("custom", image="example/model:v1", accept_risk=True)
    model_deployment.runner.reset_mock()
    with pytest.raises(SystemExit):
        update("custom")
    model_deployment.runner.assert_not_called()
    update("custom", image="example/model:v2", accept_risk=True)
    update("custom", accept_risk=True)
    config = yaml.safe_load(model_deployment.overlay.read_text())
    assert config["services"]["marketplace-custom"]["image"] == "example/model:v2"
    assert config["services"]["marketplace-custom"]["x-chap-custom"] is True


def test_custom_image_is_registered_from_the_running_service(model_deployment):
    chap = model_deployment.chap
    install("custom", image="example/model:v1", accept_risk=True)
    commands = [call.args[0] for call in model_deployment.runner.call_args_list]
    # The service must run before CHAP can read its info, so registration follows the start.
    assert "up" in commands[-1]
    assert [(t["name"], t["version"], t["sourceDigest"]) for t in chap.templates] == [
        ("custom-model", "1.0.0", "c" * 40)
    ]
    assert [(m["name"], m["user_option_values"]) for m in chap.configured_models] == [("default", {})]
    service = yaml.safe_load(model_deployment.overlay.read_text())["services"]["marketplace-custom"]
    assert service["x-chap-template"] == "custom-model"


def test_update_drops_the_previous_registration_before_starting_the_new_container(
    model_deployment, monkeypatch, caplog
):
    """A stale registration from the old container must not be taken for the new one."""
    chap = model_deployment.chap
    install("custom", image="example/model:v1", accept_risk=True)
    monkeypatch.setattr(marketplace, "REGISTRATION_TIMEOUT", 0)
    model_deployment.registers = False
    with pytest.raises(SystemExit):
        update("custom", image="example/model:v2", accept_risk=True)
    assert "did not register" in caplog.text
    up = next(
        i
        for i, (method, path, _) in enumerate(chap.requests)
        if (method, path) == ("DELETE", "/v2/services/custom-model")
    )
    assert up < len(chap.requests) - 1

    # A registration that already expired is not an error.
    model_deployment.registers = True
    chap.services.clear()
    update("custom", image="example/model:v2", accept_risk=True)
    assert yaml.safe_load(model_deployment.overlay.read_text())["services"]["marketplace-custom"]["image"] == (
        "example/model:v2"
    )


def test_custom_update_that_registers_under_another_id_is_refused(model_deployment, caplog):
    chap = model_deployment.chap
    install("custom", image="example/model:v1", accept_risk=True)
    previous = model_deployment.overlay.read_text()
    model_deployment.reports = {"id": "another-model"}
    with pytest.raises(SystemExit):
        update("custom", image="example/model:v2", accept_risk=True)
    assert "registered as 'another-model', but this installation serves 'custom-model'" in caplog.text
    assert model_deployment.overlay.read_text() == previous
    # The model the installation serves stays as it was; the other id is taken back.
    assert [(t["name"], t["isLive"], t["archived"]) for t in chap.templates] == [
        ("custom-model", True, False),
        ("another-model", True, True),
    ]
    assert not any(m["archived"] for m in chap.configured_models)


def test_custom_image_that_never_registers_is_removed_again(model_deployment, monkeypatch, caplog):
    model_deployment.registers = False
    monkeypatch.setattr(marketplace, "REGISTRATION_TIMEOUT", 0)
    with pytest.raises(SystemExit):
        install("custom", image="example/model:v1", accept_risk=True)
    assert "did not register" in caplog.text
    assert model_deployment.runner.call_args.args[0][-4:] == ["rm", "--stop", "--force", "marketplace-custom"]
    assert not model_deployment.overlay.exists()


def test_install_existing_and_update_missing_fail(model_deployment):
    with pytest.raises(SystemExit):
        update("custom", image="example/model:v1", accept_risk=True)
    model_deployment.runner.assert_not_called()
    install("custom", image="example/model:v1", accept_risk=True)
    model_deployment.runner.reset_mock()
    with pytest.raises(SystemExit):
        install("custom", image="example/model:v2", accept_risk=True)
    model_deployment.runner.assert_not_called()


@pytest.mark.parametrize("failure", [FileNotFoundError("docker"), subprocess.CalledProcessError(1, "docker")])
def test_failed_pull_keeps_previous_install(model_deployment, failure):
    install("custom", image="example/model:v1", accept_risk=True)
    previous = model_deployment.overlay.read_text()
    model_deployment.runner.side_effect = failure
    with pytest.raises(SystemExit):
        update("custom", image="example/model:v2", accept_risk=True)
    assert model_deployment.overlay.read_text() == previous
    assert sorted(p.name for p in model_deployment.overlay.parent.glob("*.yml")) == [
        "compose.marketplace.yml",
        "compose.yml",
    ]


def test_failed_pull_suggests_the_platform_flag(model_deployment, caplog):
    runner = model_deployment.runner.side_effect

    def fail_pull(command, **kwargs):
        if "pull" in command:
            raise subprocess.CalledProcessError(1, command)
        return runner(command, **kwargs)

    model_deployment.runner.side_effect = fail_pull
    with pytest.raises(SystemExit):
        install("custom", image="example/model:v1", accept_risk=True)
    assert "chap-admin install custom --platform linux/amd64" in caplog.text
    # Docker already printed the real reason, so the hint must be the last thing the user sees.
    assert caplog.records[-1].message.endswith("--platform linux/amd64")
    caplog.clear()
    with pytest.raises(SystemExit):
        install("custom", image="example/model:v1", accept_risk=True, platform="linux/amd64")
    assert "--platform" not in caplog.text


def test_network_failure_does_not_deploy(model_deployment, monkeypatch, caplog):
    monkeypatch.setenv("CHAP_MARKETPLACE_URL", "https://unreachable.example.org/registry")
    with pytest.raises(SystemExit):
        install("chapkit_simple_multistep_model", accept_risk=True)
    model_deployment.runner.assert_not_called()
    assert model_deployment.chap.requests == []
    assert "unreachable.example.org is unreachable" in caplog.text


def test_failed_start_restores_previous_image(model_deployment):
    install("custom", image="example/model:v1", accept_risk=True)
    previous = model_deployment.overlay.read_text()
    runner = model_deployment.runner.side_effect

    attempts = []

    def fail_start(command, **kwargs):
        if "up" in command:
            attempts.append(command)
            if len(attempts) == 1:
                raise subprocess.CalledProcessError(1, command)
        return runner(command, **kwargs)

    model_deployment.runner.side_effect = fail_start
    with pytest.raises(SystemExit):
        update("custom", image="example/model:v2", accept_risk=True)
    assert model_deployment.overlay.read_text() == previous
    commands = [call.args[0] for call in model_deployment.runner.call_args_list]
    # The pull has moved the tag, so the rollback must move it back before starting the overlay again.
    assert commands[-2] == ["docker", "tag", "sha256:previous", "example/model:v1"]
    assert "up" in commands[-1] and str(model_deployment.overlay) in commands[-1]
    assert "--force-recreate" in commands[-1]


def test_multiple_compose_files_and_platform(model_deployment, tmp_path):
    extra = tmp_path / "compose.extra.yml"
    extra.write_text("services: {}\n")
    admin_app(
        [
            "install",
            "custom",
            "--image",
            "example/model:v1",
            "--accept-risk",
            "--compose-file",
            str(tmp_path / "compose.yml"),
            "--compose-file",
            str(extra),
            "--platform",
            "linux/amd64",
        ],
        result_action="return_value",
    )
    commands = [call.args[0] for call in model_deployment.runner.call_args_list]
    assert commands[0] == ["docker", "pull", "--platform", "linux/amd64", "example/model:v1"]
    assert commands[-1][:6] == ["docker", "compose", "-f", str(tmp_path / "compose.yml"), "-f", str(extra)]
    assert model_deployment.deployments[-1]["services"]["marketplace-custom"]["platform"] == "linux/amd64"


def test_install_is_not_a_chap_command():
    with pytest.raises(SystemExit):
        app(["install", "custom"], result_action="return_value")


def test_invalid_registry_never_deploys(marketplace_model, marketplace_http, model_deployment):
    marketplace_model["schema_version"] = 999
    with pytest.raises(SystemExit):
        install(marketplace_model["id"])
    model_deployment.runner.assert_not_called()


def test_uninstall_removes_one_model_and_retires_it_in_chap(marketplace_model, marketplace_http, model_deployment):
    model = marketplace_model["id"]
    chap = model_deployment.chap
    install("custom", image="example/model:v1", accept_risk=True)
    admin_app(["install", model], result_action="return_value")
    admin_app(["uninstall", model], result_action="return_value")
    config = yaml.safe_load(model_deployment.overlay.read_text())
    assert list(config["services"]) == ["marketplace-custom"]
    assert list(config["volumes"]) == ["marketplace-custom-data"]
    commands = [call.args[0] for call in model_deployment.runner.call_args_list]
    assert commands[-1][-4:] == ["rm", "--stop", "--force", f"marketplace-{marketplace_model['service_id']}"]
    assert not any("volume" in command for command in commands)
    assert [(t["name"], t["archived"]) for t in chap.templates] == [
        ("custom-model", False),
        (marketplace_model["service_id"], True),
    ]
    assert [m["archived"] for m in chap.configured_models] == [False, True, True]
    assert ("DELETE", "/v1/crud/model-templates/2", None) in chap.requests


def test_uninstall_after_an_update_retires_every_version(marketplace_model, model_deployment):
    model = marketplace_model["id"]
    chap = model_deployment.chap
    install(model)
    marketplace_model["versions"].append(
        {**marketplace_model["versions"][0], "version": "0.2.0", "commit": "a" * 40, "image_tag": "sha-aaaaaaa"}
    )
    marketplace_model["channels"]["stable"] = "0.2.0"
    update(model)
    uninstall(model)
    # No earlier version takes over: the model is gone from the deployment.
    assert [(t["version"], t["archived"]) for t in chap.templates] == [("0.1.0", True), ("0.2.0", True)]
    assert all(m["archived"] for m in chap.configured_models)


def test_failed_reinstall_after_an_uninstall_retires_the_template_again(marketplace_model, model_deployment):
    model = marketplace_model["id"]
    chap = model_deployment.chap
    install(model)
    uninstall(model)
    handle = chap.handle

    def refuse_configurations(request):
        if request.url.path == "/v1/crud/configured-models":
            return httpx.Response(500, json={"detail": "database down"})
        return handle(request)

    chap.handle = refuse_configurations
    with pytest.raises(SystemExit):
        install(model)
    # The reinstall showed the retired template again, so the rollback must retire it again.
    assert [t["archived"] for t in chap.templates] == [True]


def test_custom_image_can_reuse_the_name_of_an_uninstalled_model(model_deployment):
    install("custom", image="example/model:v1", accept_risk=True)
    uninstall("custom")
    install("custom", image="example/model:v1", accept_risk=True)
    assert [t["archived"] for t in model_deployment.chap.templates] == [False]


def test_uninstall_of_a_model_chap_does_not_list_still_removes_the_service(model_deployment, caplog):
    install("custom", image="example/model:v1", accept_risk=True)
    model_deployment.chap.templates.clear()
    with caplog.at_level(logging.INFO):
        uninstall("custom")
    assert yaml.safe_load(model_deployment.overlay.read_text())["services"] == {}
    assert "not listed by CHAP" in caplog.text


def test_uninstall_last_model_keeps_an_empty_overlay(model_deployment):
    install("custom", image="example/model:v1", accept_risk=True)
    uninstall("custom")
    # Operators were told to always pass -f compose.marketplace.yml, so it must not disappear.
    assert yaml.safe_load(model_deployment.overlay.read_text()) == {"services": {}, "volumes": {}}
    assert sorted(path.name for path in model_deployment.overlay.parent.glob("*.yml")) == [
        "compose.marketplace.yml",
        "compose.yml",
    ]


def test_uninstall_deletes_the_data_volume_when_asked(model_deployment):
    install("custom", image="example/model:v1", accept_risk=True)
    uninstall("custom", delete_data=True)
    assert model_deployment.runner.call_args.args[0] == [
        "docker",
        "volume",
        "rm",
        "chap-test_marketplace-custom-data",
    ]


def test_uninstall_missing_model_fails(model_deployment):
    with pytest.raises(SystemExit):
        uninstall("custom")
    model_deployment.runner.assert_not_called()


def test_failed_removal_keeps_the_model_installed(model_deployment):
    install("custom", image="example/model:v1", accept_risk=True)
    previous = model_deployment.overlay.read_text()
    model_deployment.runner.side_effect = subprocess.CalledProcessError(1, "docker")
    with pytest.raises(SystemExit):
        uninstall("custom")
    assert model_deployment.overlay.read_text() == previous


def test_failed_volume_removal_still_uninstalls_the_model(model_deployment, caplog):
    install("custom", image="example/model:v1", accept_risk=True)
    run = model_deployment.runner.side_effect

    def fail_volume_removal(command, **kwargs):
        if command[:3] == ["docker", "volume", "rm"]:
            return SimpleNamespace(stdout="", returncode=1)
        return run(command, **kwargs)

    model_deployment.runner.side_effect = fail_volume_removal
    # The model is already gone, so a stale volume must not leave --delete-data unretryable.
    uninstall("custom", delete_data=True)
    assert yaml.safe_load(model_deployment.overlay.read_text())["services"] == {}
    assert "Could not delete volume chap-test_marketplace-custom-data" in caplog.text


def test_update_resolves_against_the_registry_the_model_came_from(
    marketplace_model, marketplace_http, model_deployment, monkeypatch
):
    model = marketplace_model["id"]
    monkeypatch.setenv("CHAP_MARKETPLACE_URL", "https://models.example.org/registry")
    install(model, accept_risk=True)
    monkeypatch.delenv("CHAP_MARKETPLACE_URL")
    marketplace_http.clear()
    # The default marketplace must not silently take over a model installed from another registry.
    with pytest.raises(SystemExit):
        update(model)
    update(model, accept_risk=True)
    assert all(url.startswith("https://models.example.org/registry/") for url in marketplace_http)


def test_rejects_a_platform_that_breaks_compose_interpolation(model_deployment):
    with pytest.raises(SystemExit):
        install("custom", image="example/model:v1", accept_risk=True, platform="$UNSET/amd64")
    model_deployment.runner.assert_not_called()


@pytest.mark.parametrize(
    "overlay_text",
    ["services:\n  marketplace-custom:\n", "services: {}\nvolumes:\n  - bad\n"],
)
def test_rejects_a_malformed_overlay(model_deployment, overlay_text):
    model_deployment.overlay.write_text(overlay_text)
    with pytest.raises(SystemExit):
        install("custom", image="example/model:v1", accept_risk=True)
    model_deployment.runner.assert_not_called()


def test_install_mounts_the_data_volume_in_the_image_working_directory(model_deployment):
    run = model_deployment.runner.side_effect

    def scaffolded_image(command, **kwargs):
        if "{{.Config.WorkingDir}}" in command:
            return SimpleNamespace(stdout="/work\n", returncode=0)
        return run(command, **kwargs)

    model_deployment.runner.side_effect = scaffolded_image
    install("custom", image="example/model:v1", accept_risk=True)
    service = yaml.safe_load(model_deployment.overlay.read_text())["services"]["marketplace-custom"]
    assert service["volumes"][0] == "marketplace-custom-data:/work/data"


def test_overlay_stays_readable_to_other_operators(model_deployment):
    install("custom", image="example/model:v1", accept_risk=True)
    assert model_deployment.overlay.stat().st_mode & 0o044 == 0o044

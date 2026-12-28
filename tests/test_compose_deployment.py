"""Every deployed service must restart unattended and report health.

Health is checked as reachable at runtime, not declared in compose: chap and worker get
theirs from the image, so a compose-only assertion would miss a worker shipped with none.
"""

import os
import pathlib
import re
import subprocess

import pytest
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

# Test and integration compose files are excluded: a restart policy there would hang CI.
DEPLOYMENT_COMPOSE_FILES = ["compose.yml", "compose.ghcr.yml", "compose.ewars.yml"]

# These do one task and end, so a restart policy would run them again and again.
ONE_SHOT_SERVICES = {"worker-init"}

IMAGE_TO_DOCKERFILE = {
    "ghcr.io/dhis2-chap/chap-core": "Dockerfile",
    "ghcr.io/dhis2-chap/chap-worker": "Dockerfile.worker",
}


def _services(compose_file):
    content = yaml.safe_load((REPO_ROOT / compose_file).read_text())
    return (content or {}).get("services", {})


def _dockerfile_has_healthcheck(dockerfile):
    path = REPO_ROOT / dockerfile
    if not path.exists():
        return False
    return re.search(r"^HEALTHCHECK\s", path.read_text(), re.MULTILINE) is not None


def _image_repository(image):
    """Image reference without its tag, which may itself be a ${VAR:-default}."""
    return re.sub(r":[^/]*$", "", image)


def _healthcheck_source(service):
    """Which file supplies this service's healthcheck, or None if nothing does."""
    if service.get("healthcheck"):
        return "compose"

    build = service.get("build")
    if isinstance(build, dict):
        dockerfile = build.get("dockerfile", "Dockerfile")
    elif isinstance(build, str):
        dockerfile = "Dockerfile"
    else:
        dockerfile = None
    if dockerfile and _dockerfile_has_healthcheck(dockerfile):
        return dockerfile

    image = service.get("image")
    if image:
        repo = _image_repository(image)
        dockerfile = IMAGE_TO_DOCKERFILE.get(repo)
        if dockerfile and _dockerfile_has_healthcheck(dockerfile):
            return dockerfile

    return None


def _all_services():
    return [(f, name, svc) for f in DEPLOYMENT_COMPOSE_FILES for name, svc in _services(f).items()]


@pytest.mark.parametrize(
    ("compose_file", "service_name", "service"),
    _all_services(),
    ids=[f"{f}:{name}" for f, name, _ in _all_services()],
)
def test_deployed_service_restarts_unattended(compose_file, service_name, service):
    if service_name in ONE_SHOT_SERVICES:
        assert service.get("restart") == "no"
        return
    assert service.get("restart") == "unless-stopped", (
        f"{compose_file}: service '{service_name}' has no restart policy, so it will not come back after a host reboot"
    )


@pytest.mark.parametrize(
    ("compose_file", "service_name", "service"),
    _all_services(),
    ids=[f"{f}:{name}" for f, name, _ in _all_services()],
)
def test_deployed_service_reports_health(compose_file, service_name, service):
    if _healthcheck_source(service) is not None:
        return

    # An image we do not build is outside this repo's control; anything we build is a gap.
    image = service.get("image", "")
    if not service.get("build") and not any(image.startswith(repo) for repo in IMAGE_TO_DOCKERFILE):
        pytest.skip(f"'{service_name}' uses external image {image!r} and declares no healthcheck")

    pytest.fail(
        f"{compose_file}: service '{service_name}' has no healthcheck in compose and its "
        f"image carries none either, so depends_on conditions and restart-on-unhealthy "
        f"cannot work for it"
    )


# The file users download on its own and run without a checkout.
STANDALONE_COMPOSE_FILE = "compose.ghcr.yml"

INTERPOLATION = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(:?-[^}]*)?\}")


def test_standalone_compose_needs_no_env_file():
    text = (REPO_ROOT / STANDALONE_COMPOSE_FILE).read_text()
    missing_default = sorted({m.group(1) for m in INTERPOLATION.finditer(text) if not m.group(2)})
    assert not missing_default, (
        f"{STANDALONE_COMPOSE_FILE}: {missing_default} have no default, so the file cannot be "
        f"downloaded on its own and started with `docker compose up`"
    )


@pytest.mark.parametrize("service_name", ["chap", "worker"])
def test_standalone_compose_declares_own_healthcheck(service_name):
    """A pinned tag may predate the healthcheck baked into the current Dockerfiles."""
    service = _services(STANDALONE_COMPOSE_FILE)[service_name]
    assert _healthcheck_source(service) == "compose", (
        f"{STANDALONE_COMPOSE_FILE}: service '{service_name}' inherits its healthcheck from the "
        f"image, so pinning a tag published before that healthcheck existed leaves it unmonitored"
    )


@pytest.mark.parametrize("service_name", ["chap", "worker"])
def test_standalone_compose_image_tag_is_pinnable(service_name):
    image = _services(STANDALONE_COMPOSE_FILE)[service_name]["image"]
    repo = _image_repository(image)
    tag = image[len(repo) + 1 :]
    assert repo in IMAGE_TO_DOCKERFILE, f"unexpected image repository {repo!r}"
    assert tag == "${CHAP_IMAGE_TAG:-latest}", (
        f"{STANDALONE_COMPOSE_FILE}: service '{service_name}' pins {image!r}, so a specific "
        f"release cannot be deployed without editing the file"
    )


MODEL_OVERLAY_FILES = ["compose.ewars.yml"]


@pytest.mark.parametrize("compose_file", MODEL_OVERLAY_FILES)
def test_model_overlay_pins_image_by_commit(compose_file):
    """Model overlays pin a sha-<commit> build with an overridable tag variable, never latest."""
    for service_name, service in _services(compose_file).items():
        image = service["image"]
        tag = image[len(_image_repository(image)) + 1 :]
        assert re.fullmatch(r"\$\{[A-Z_]+_IMAGE_TAG:-sha-[0-9a-f]{7}\}", tag), (
            f"{compose_file}: service '{service_name}' uses {image!r}; expected "
            "${<SERVICE>_IMAGE_TAG:-sha-<commit>} so the deployment is reproducible and pinnable"
        )
        assert service.get("pull_policy") != "always", (
            f"{compose_file}: service '{service_name}' pulls on every up, which defeats the pin"
        )


def test_env_example_leaves_redis_password_unset():
    """The compose valkey service takes no --requirepass, so an AUTH from the client fails."""
    requirepass = [f for f in DEPLOYMENT_COMPOSE_FILES if "requirepass" in str(_services(f).get("redis", {}))]
    assert not requirepass, f"{requirepass} configure a redis password; update this test"

    active = [
        line
        for line in (REPO_ROOT / ".env.example").read_text().splitlines()
        if line.strip().startswith("REDIS_PASSWORD=") and line.split("=", 1)[1].strip()
    ]
    assert not active, (
        f".env.example sets {active}, so copying it to .env makes the redis client send AUTH "
        f"to a valkey service that has no password configured"
    )


BASE_COMPOSE_FILES = ["compose.yml", "compose.ghcr.yml"]

# The broker and database live here. Model services attach only to the implicit default
# network, which reaches chap and worker but not this one.
BACKEND_NETWORK = "backend"


@pytest.mark.parametrize("compose_file", BASE_COMPOSE_FILES)
def test_base_compose_keeps_broker_and_database_off_default_network(compose_file):
    content = yaml.safe_load((REPO_ROOT / compose_file).read_text())
    assert BACKEND_NETWORK in (content.get("networks") or {}), (
        f"{compose_file} does not declare the '{BACKEND_NETWORK}' network"
    )
    services = content["services"]
    for name in ("redis", "postgres"):
        assert services[name].get("networks") == [BACKEND_NETWORK], (
            f"{compose_file}: '{name}' must sit on '{BACKEND_NETWORK}' only, or any model service on the "
            f"default network can reach it"
        )
    for name in ("chap", "worker"):
        assert services[name].get("networks") == ["default", BACKEND_NETWORK], (
            f"{compose_file}: '{name}' must join both networks to serve model services and reach the broker"
        )


@pytest.mark.parametrize("compose_file", BASE_COMPOSE_FILES)
def test_worker_volumes_get_the_right_owner_before_the_worker_starts(compose_file):
    """The uid of the worker image has changed between releases, and a named volume keeps its first owner."""
    services = _services(compose_file)
    worker, init = services["worker"], services["worker-init"]
    assert worker["depends_on"]["worker-init"] == {"condition": "service_completed_successfully"}
    assert init["volumes"] == [v for v in worker["volumes"] if v["type"] == "volume"], (
        f"{compose_file}: 'worker-init' must mount every named volume of the worker, or the worker "
        f"cannot write to the missing one after its uid changes"
    )
    for source in ("image", "build"):
        assert init.get(source) == worker.get(source), f"{compose_file}: both must have the same chap user"


@pytest.mark.parametrize("compose_file", BASE_COMPOSE_FILES)
@pytest.mark.parametrize(("unwritable", "exit_code"), [(None, 0), ("datasets", 1)])
def test_worker_init_fails_when_a_volume_keeps_its_owner(compose_file, unwritable, exit_code, tmp_path):
    """The worker only waits for the exit code, so a volume it cannot write must not end in a 0, on any start."""
    data, commands, changed = tmp_path / "data", tmp_path / "bin", tmp_path / "changed"
    commands.mkdir()
    changed.touch()
    for volume in ("datasets", "logs"):
        (data / volume).mkdir(parents=True)
        (data / volume / "file").touch()
    if unwritable:
        (data / unwritable / "stuck").touch()
    # Everything belongs to 1002 and the chap user is 1000. `chown` writes what it changes to a list,
    # and like the real one it changes the other paths when it cannot change the file named `stuck`.
    stubs = {
        "stat": f'if grep -qxF "$3" "{changed}"; then echo 1000:1000; else echo 1002:1002; fi',
        "id": "echo 1000",
        "chown": f"""shift 2; status=0
for path in "$@"; do
  case "$path" in */stuck) status=1;; *) echo "$path" >> "{changed}";; esac
done
exit $status""",
    }
    for name, body in stubs.items():
        (commands / name).write_text(f"#!/bin/sh\n{body}\n")
        (commands / name).chmod(0o755)
    shell, flag, script = _services(compose_file)["worker-init"]["command"]
    script = script.replace("$$", "$").replace("/data/", f"{data}/")

    env = {"PATH": f"{commands}{os.pathsep}{os.environ['PATH']}"}
    first, second = (subprocess.run([shell, flag, script], env=env, capture_output=True, text=True) for _ in range(2))

    assert f"giving {data}/logs/ to the chap user" in first.stdout, "a failure must not skip the other volumes"
    assert "logs" not in second.stdout, "a volume with the right owner is left alone"
    for result in (first, second):
        assert result.returncode == exit_code, result.stderr
        assert (f"could not change the owner of {data}/{unwritable}/" in result.stderr) == bool(exit_code)


@pytest.mark.parametrize("compose_file", MODEL_OVERLAY_FILES + ["compose.override.yml.example"])
def test_model_services_stay_on_default_network(compose_file):
    """A model service that declares no networks is isolated automatically; opting into backend defeats that."""
    for service_name, service in _services(compose_file).items():
        assert BACKEND_NETWORK not in (service.get("networks") or []), (
            f"{compose_file}: service '{service_name}' joins '{BACKEND_NETWORK}', so it shares a network "
            f"with the Celery broker and can enqueue tasks the worker executes"
        )


@pytest.mark.parametrize("compose_file", ["compose.yml", "compose.ghcr.yml"])
def test_api_port_is_published_on_localhost_by_default(compose_file):
    assert _services(compose_file)["chap"]["ports"] == ["${CHAP_BIND_ADDRESS:-127.0.0.1}:8000:8000"]


@pytest.mark.parametrize("compose_file", ["compose.yml", "compose.ghcr.yml"])
def test_valkey_keeps_job_data_across_restarts(compose_file):
    redis = _services(compose_file)["redis"]
    assert "valkey-data:/data" in redis["volumes"]
    assert "--appendonly" in redis["command"]

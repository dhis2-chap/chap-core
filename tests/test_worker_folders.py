import os

import pytest

from chap_core.rest_api.worker_folders import check_worker_folders, worker_folders


@pytest.fixture
def worker_env(tmp_path, monkeypatch):
    """The folders a worker in Docker writes, as environment variables pointing into tmp_path."""
    folders = {name: tmp_path / name for name in ("runs", "logs", "renv", "uv", "pytensor")}
    monkeypatch.setenv("CHAP_RUNS_DIR", str(folders["runs"]))
    monkeypatch.setenv("CHAP_LOGS_DIR", str(folders["logs"]))
    monkeypatch.setenv("RENV_PATHS_ROOT", str(folders["renv"]))
    monkeypatch.setenv("UV_CACHE_DIR", str(folders["uv"]))
    monkeypatch.setenv("PYTENSOR_FLAGS", f"floatX=float64, base_compiledir={folders['pytensor']}")
    return folders


def test_the_worker_checks_every_folder_it_writes(worker_env, dataset_file_storage):
    assert worker_folders() == [
        worker_env["runs"],
        worker_env["logs"],
        dataset_file_storage / "datasets",
        worker_env["renv"],
        worker_env["uv"],
        worker_env["pytensor"],
    ]


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write to any folder")
def test_a_folder_the_worker_cannot_write_stops_it_with_the_fix(worker_env):
    # Folders that do not exist yet are not reported: whoever needs them creates them.
    check_worker_folders()

    for folder in worker_env.values():
        folder.mkdir()
    check_worker_folders()

    worker_env["renv"].chmod(0o555)
    try:
        with pytest.raises(SystemExit) as stopped:
            check_worker_folders()
    finally:
        worker_env["renv"].chmod(0o755)
    message = str(stopped.value)
    assert f"cannot write to {worker_env['renv']} (owned by {os.getuid()}:{os.getgid()})" in message
    assert "volume-owner" in message
    assert str(worker_env["uv"]) not in message

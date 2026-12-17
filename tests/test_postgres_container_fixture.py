import pytest


def test_postgres_tests_are_skipped_when_docker_is_missing(request, monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", "unix:///nonexistent/docker.sock")

    with pytest.raises(pytest.skip.Exception):
        request.getfixturevalue("postgres_container")

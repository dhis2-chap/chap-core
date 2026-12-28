import pytest

from tests import postgres_container


def test_postgres_tests_are_skipped_when_docker_is_missing(monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", "unix:///nonexistent/docker.sock")

    with pytest.raises(pytest.skip.Exception):
        postgres_container.start_postgres_container()


def test_postgres_tests_fail_when_the_container_does_not_start(monkeypatch):
    class BrokenContainer:
        def __init__(self, image):
            pass

        def start(self):
            raise RuntimeError("the container did not start")

    monkeypatch.setattr(postgres_container, "PostgresContainer", BrokenContainer)

    # A skip is caught too: raised here, it would skip this test instead of failing it.
    with pytest.raises((RuntimeError, pytest.skip.Exception)) as error:
        postgres_container.start_postgres_container()
    assert error.type is RuntimeError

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


def test_every_test_that_needs_postgres_is_slow(request):
    """`make test` starts no Postgres container; `make test-all` runs the tests that need one."""
    needs_postgres = [
        item for item in request.session.items if "postgres_container" in getattr(item, "fixturenames", ())
    ]
    assert all(item.get_closest_marker("slow") for item in needs_postgres)

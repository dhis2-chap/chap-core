"""Start the Postgres container for the tests of code paths that only run on Postgres."""

import pytest
from docker.errors import DockerException
from testcontainers.postgres import PostgresContainer


def start_postgres_container() -> PostgresContainer:
    """A running Postgres container. Skips when Docker cannot be reached; any other failure is an error."""
    try:
        # The constructor connects to Docker and does nothing else.
        container = PostgresContainer("postgres:17-alpine")
    except DockerException as e:
        pytest.skip(f"Docker not available: {e}")
    container.start()
    return container

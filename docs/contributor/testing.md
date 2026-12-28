
# Testing while developing

We rely on having most of the codebase well tested, so that we can be confident that new changes don't break stuff. Although there is some overhead writing tests,
having good tests makes developing and pushing new features much faster.

We use [pytest](https://docs.pytest.org/en/6.2.x/) as our testing framework. To run the tests.

The tests are split into quick tests that one typically runs often while developing and more comprehensive tests that are run less frequently.

We recomment the following:

- Run the quick tests frequently while developing. Ideally have a shortcut or easy way to run these through your IDE.
- Run the comprehensive tests before pushing new code. These are also run automatically on Github actions, but we want to try to avoid these failing there, so we try to discover
problems ideally before pushing new code.


## The quick tests

First make sure you have activated your local development environment:

```bash
source .venv/bin/activate
```

The quick test can be run simply by running `pytest` in the root folder of the project:

```bash
pytest
```

All tests should pass. If you write a new test and it is not passing for some reason (e.g. the functionalit you are testing is not implemented yet),
you can mark the test as `xfail` by adding the `@pytest.mark.xfail` decorator to the test function. This will make the test not fail the test suite.

```python
import pytest

@pytest.mark.xfail
def test_my_function():
    assert False
```

If you have slow tests that you don't want to be included every time you run pytest, you can mark them as slow.

```python
import pytest

@pytest.mark.slow
def test_my_slow_function():
    assert True
```

Such tests are not included when running pytest, but included when running `pytest --run-slow` (see below).

A test that needs Redis takes the `redis_available` fixture, directly or with `@pytest.mark.usefixtures("redis_available")`. It is skipped when Redis is not running, and it gets the `redis` marker automatically.

A test that needs PostgreSQL takes the `postgres_container` fixture, directly or through `postgres_engine`. The fixture starts PostgreSQL in a Docker container. The test gets the `slow` marker automatically. It is skipped when Docker cannot be reached, and fails when the container does not start.

## The comprehensive tests

The comprehensive tests are the ones the quick run skips:

- slow tests (marked with `@pytest.mark.slow`)
- tests that need Redis (the `redis` marker)
- the Docker Compose integration flow, which builds the stack and runs `docker_db_flow.py` against it

They are run by running this in the root folder of the project:

```bash
make test-all
```

`make test-all` does not repeat the quick tests, so run both `make test` and `make test-all` to run everything. To see what is actually being run, you can see what is specified under `test-all` in the Makefile.

CI runs the quick tests on Ubuntu only.

On pull requests, CI classifies the changed files before running the test jobs. PRs that only touch `docs/` or `mkdocs.yml` run the fast documentation tests and `make test-docs-slow` instead of the full `test-all` suite. PRs that only touch `README.md`, `AGENTS.md`, `LICENSE` or `.github` metadata skip every test step, so the test jobs finish in seconds. Any other file, including `.env.example` and the workflows themselves, triggers the full run. The filter lives in the `changes` job of the workflows under `.github/workflows/`; before adding a path to it, check that no test reads that file.


## Some more details about integration tests

- The file `docker_db_flow.py` is important: This runs a lot of the db integration tests and tests for endpoints that are using the database and is run through a docker image when `make test-all` is run.
- Everything that the frontend uses should currently be added as tests in the docker_db_flow.py file
- In the future, we should ideally use the pytest framework for this integration test


## Integration tests for configured models

The file `tests/docker_db_flow_configured_models.py` tests all configured (seeded) models by running backtest evaluations against the REST API. This requires the Docker Compose stack to be running.

Start the stack:

```console
docker compose up --build -d
```

Run the test against all testable seeded models:

```console
uv run python tests/docker_db_flow_configured_models.py
```

Test a single model by name:

```console
uv run python tests/docker_db_flow_configured_models.py --model "torch-deep:medium"
```

Skip weekly models:

```console
uv run python tests/docker_db_flow_configured_models.py --monthly-only
```

By default the test uses `example_data/create-backtest-with-data.json` (1 location, 2 years). Some models need more data to avoid errors (e.g. sklearn GroupKFold needs at least 5 location groups, deep learning models need enough time periods for their context length). Use the extended dataset for these:

```console
uv run python tests/docker_db_flow_configured_models.py --data-file example_data/create-backtest-with-data-extended.json
```

The extended dataset (5 locations, 3 years) can be regenerated with:

```console
uv run scripts/generate_extended_test_data.py
```


## Documentation testing

We automatically test code blocks in our documentation to ensure examples stay up-to-date and work correctly. This uses [mktestdocs](https://github.com/koaning/mktestdocs) to extract and execute code blocks from markdown files.

### Two-tier testing system

Documentation tests are split into two tiers:

| Tier | Command | When to run | Duration |
|------|---------|-------------|----------|
| Fast | `make test-docs` | Every PR, pre-commit | ~10 seconds |
| Slow | `make test-docs-slow` | Weekly CI, manual | ~20 seconds |

**Fast tests** validate Python and bash code blocks in markdown files. They run automatically as part of the regular test suite.

**Slow tests** validate:
- JSON/YAML data format examples (schema validation)
- CLI help command output
- Python import statements from documentation
- Example dataset existence

### Running documentation tests

```console
# Run fast documentation tests
make test-docs

# Run slow documentation tests (requires --run-slow flag)
make test-docs-slow

# Run all documentation tests
make test-docs-all
```

### Writing testable code blocks

When adding code examples to documentation, use the appropriate language tag:

| Tag | Tested | Use for |
|-----|--------|---------|
| `python` | Yes | Python code that can be executed |
| `bash` | Yes | Shell commands that can be executed safely |
| `console` | No | Commands requiring external resources (docker, network, etc.) |
| `text` | No | Plain text output examples |
| `json` | No | JSON data examples (validated in slow tests via fixtures) |
| `yaml` | No | YAML configuration examples |

**Example - Testable bash command:**

````markdown
```bash
chap --help
```
````

**Example - Non-testable command (uses `console`):**

````markdown
```console
docker run -p 8000:8000 ghcr.io/dhis2-chap/chtorch:latest
```
````

### Skipping files

Some documentation files contain examples that cannot be safely tested (require external models, docker, network access, etc.). These are listed in `tests/test_documentation.py` in the `SKIP_FILES` list.

If you add a new documentation file that cannot be tested, add it to `SKIP_FILES` with a comment explaining why.

### Adding slow test fixtures

If you add new JSON/YAML examples to documentation that should be validated, add corresponding fixtures in `tests/fixtures/doc_test_data.py` and tests in `tests/test_documentation_slow.py`.

For example, to validate a new JSON schema:

```python
# In tests/fixtures/doc_test_data.py
MY_NEW_DATA_FORMAT = {
    "required_fields": ["field1", "field2"],
    "example": {"field1": "value1", "field2": "value2"}
}

# In tests/test_documentation_slow.py
@pytest.mark.slow
def test_my_new_data_format():
    assert "field1" in MY_NEW_DATA_FORMAT["example"]
```

"""
Tests for alembic migration chain (CLIM-349).

Spins up a real PostgreSQL container via testcontainers, creates the baseline
schema (as it existed before alembic), then runs the full upgrade/downgrade cycle.

Requires Docker to be available. Skips automatically if Docker is not running.

New migrations are automatically tested since upgrade always targets "head".
"""

import json
from pathlib import Path

import pytest
import sqlalchemy as sa
from sqlmodel import SQLModel

# Import all models so SQLModel.metadata is fully populated
from chap_core.database.dataset_tables import DataSet, Observation  # noqa: F401
from chap_core.database.feature_tables import FeatureSource, FeatureType  # noqa: F401
from chap_core.database.model_spec_tables import ModelFeatureLink, ModelSpec  # noqa: F401
from chap_core.database.model_templates_and_config_tables import (  # noqa: F401
    ConfiguredModelDB,
    ModelTemplateDB,
)
from chap_core.database.tables import (  # noqa: F401
    Backtest,
    BacktestForecast,
    BacktestMetric,
    BacktestSpecification,
    Prediction,
    PredictionSamplesEntry,
    PredictionSetup,
)

PROJECT_ROOT = Path(__file__).parent.parent
ALEMBIC_INI = PROJECT_ROOT / "alembic.ini"

# Columns added by alembic migrations (not in the baseline schema).
# When simulating a pre-alembic database we create all tables from
# SQLModel metadata then drop these columns so the migration can re-add them.
_COLUMNS_ADDED_BY_MIGRATIONS = [
    ("modeltemplatedb", "archived"),
    ("modeltemplatedb", "source_digest"),
    ("modeltemplatedb", "is_live"),
    ("modeltemplatedb", "role"),
    ("modeltemplatedb", "benchmarking"),
    ("configuredmodeldb", "configuration_digest"),
    ("configuredmodeldb", "is_live"),
    ("prediction", "prediction_setup_id"),
    ("prediction", "baseline_for_prediction_id"),
    ("prediction", "signal_policy_id"),
    ("backtest", "max_horizon_distance"),
    ("backtest", "specification_id"),
    ("backtest", "chap_version"),
    ("dataset", "created_manually"),
    ("dataset", "masked_ranges"),
    ("dataset", "target_column"),
    ("dataset", "storage_path"),
    ("dataset", "sha256"),
    ("dataset", "spec_version"),
]

# Tables added by alembic migrations (not in the baseline schema).
# These are dropped after create_all so the migration can re-create them.
_TABLES_ADDED_BY_MIGRATIONS = [
    "signal",
    "predictionsetupobservation",
    "backendsettings",
    "predictionsetup",
    "signalpolicy",
    "specificationbaseline",
    "backtestspecification",
]

# Unique constraints from migrations, with the baseline constraint that each one replaced.
# create_all makes the new shape, so the baseline must go back to the old shape.
_CONSTRAINTS_REPLACED_BY_MIGRATIONS = [
    ("modeltemplatedb", "uq_modeltemplatedb_name_version", "modeltemplatedb_name_key", "name"),
    ("configuredmodeldb", "uq_configuredmodeldb_template_name_digest", "configuredmodeldb_name_key", "name"),
]

# Columns that a migration made NOT NULL. This makes the test run the backfill.
_COLUMNS_MADE_NOT_NULL_BY_MIGRATIONS = [
    ("modeltemplatedb", "version"),
]

# Columns a migration renamed, as (table, baseline name, current name). create_all
# makes the current name, so the baseline has to be put back to the old one for the
# rename to be exercised.
_COLUMNS_RENAMED_BY_MIGRATIONS = [
    ("modeltemplatedb", "min_prediction_length", "min_prediction_periods"),
    ("modeltemplatedb", "max_prediction_length", "max_prediction_periods"),
]


# Indexes added by migrations, as (table, name). create_all makes them from the model
# declarations, so the baseline drops them for the migration to create them again.
_INDEXES_ADDED_BY_MIGRATIONS = [
    ("observation", "ix_observation_dataset_feature_org_unit"),
    ("backtestforecast", "ix_backtestforecast_backtest_org_unit"),
    ("predictionsamplesentry", "ix_predictionsamplesentry_prediction"),
]


@pytest.fixture(scope="module")
def engine(postgres_container):
    """SQLAlchemy engine connected to the test PostgreSQL database."""
    eng = sa.create_engine(postgres_container.get_connection_url())
    yield eng
    eng.dispose()


def _make_alembic_cfg(engine):
    """Create an Alembic config that passes the engine connection directly.

    This bypasses env.py's CHAP_DATABASE_URL override by providing the
    connection via config.attributes, which env.py checks first.
    """
    from alembic.config import Config

    cfg = Config(str(ALEMBIC_INI))
    cfg.attributes["connection"] = engine
    return cfg


def _create_baseline_schema(engine):
    """Create the database schema as it existed at the alembic baseline.

    Creates all tables from SQLModel metadata, then drops columns that
    were added by subsequent alembic migrations. This simulates the state
    of a database before alembic migrations were applied.
    """
    SQLModel.metadata.create_all(engine)

    with engine.connect() as conn:
        # Drop columns before tables so FKs pointing at soon-to-be-dropped
        # tables are removed first.
        for table, column in _COLUMNS_ADDED_BY_MIGRATIONS:
            conn.execute(sa.text(f"ALTER TABLE {table} DROP COLUMN IF EXISTS {column}"))
        for table in _TABLES_ADDED_BY_MIGRATIONS:
            conn.execute(sa.text(f"DROP TABLE IF EXISTS {table}"))
        for table, new_constraint, baseline_constraint, baseline_columns in _CONSTRAINTS_REPLACED_BY_MIGRATIONS:
            conn.execute(sa.text(f"ALTER TABLE {table} DROP CONSTRAINT IF EXISTS {new_constraint}"))
            conn.execute(
                sa.text(f"ALTER TABLE {table} ADD CONSTRAINT {baseline_constraint} UNIQUE ({baseline_columns})")
            )
        for table, column in _COLUMNS_MADE_NOT_NULL_BY_MIGRATIONS:
            conn.execute(sa.text(f"ALTER TABLE {table} ALTER COLUMN {column} DROP NOT NULL"))
        for table, baseline_name, current_name in _COLUMNS_RENAMED_BY_MIGRATIONS:
            conn.execute(sa.text(f"ALTER TABLE {table} RENAME COLUMN {current_name} TO {baseline_name}"))
        for _, name in _INDEXES_ADDED_BY_MIGRATIONS:
            conn.execute(sa.text(f"DROP INDEX IF EXISTS {name}"))
        conn.commit()


# Backtests as a pre-parameter release stored them, with the org units each scored.
# legacy_backtest and twin_backtest forecast the same splits, so they derive the same
# parameters and must end up sharing one specification; empty_backtest has no forecasts
# and falls back to the defaults, so it gets its own.
_LEGACY_BACKTESTS = {"legacy_backtest": ["ou1"], "twin_backtest": ["ou2"], "empty_backtest": ["ou3"]}
_LEGACY_SPLITS = (("202201", ("202202", "202203", "202204")), ("202203", ("202204", "202205", "202206")))


def _insert_legacy_backtest(conn):
    """Seed the legacy backtests, two of them with forecasts on two splits two months apart."""
    conn.execute(
        sa.text(
            "INSERT INTO configuredmodeldb (name, model_template_id, archived, uses_chapkit) "
            "SELECT 'legacy_configured', id, false, false FROM modeltemplatedb WHERE name = 'legacy_model'"
        )
    )
    conn.execute(sa.text("INSERT INTO dataset (name) VALUES ('legacy_dataset')"))
    for name, org_units in _LEGACY_BACKTESTS.items():
        conn.execute(
            sa.text(
                "INSERT INTO backtest (name, dataset_id, model_id, model_db_id, org_units) "
                f"SELECT '{name}', d.id, 'legacy_configured', c.id, '{json.dumps(org_units)}' "
                "FROM dataset d, configuredmodeldb c "
                "WHERE d.name = 'legacy_dataset' AND c.name = 'legacy_configured'"
            )
        )
    for name in ("legacy_backtest", "twin_backtest"):
        for last_seen, periods in _LEGACY_SPLITS:
            for period in periods:
                conn.execute(
                    sa.text(
                        "INSERT INTO backtestforecast (backtest_id, period, org_unit, values, last_train_period, last_seen_period) "
                        f"SELECT id, '{period}', 'ou', '[1.0]', '202201', '{last_seen}' FROM backtest WHERE name = '{name}'"
                    )
                )


def _migration_module(revision: str):
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    return ScriptDirectory.from_config(Config(str(ALEMBIC_INI))).get_revision(revision).module


@pytest.mark.parametrize(
    "split_ids,expected",
    [
        (["202301", "202212"], 1),  # month across a year boundary
        (["202401", "202403", "202405"], 2),
        (["2020W53", "2021W01"], 1),  # 53-week ISO year
        (["2022W01", "2022W05", "2022W13"], 4),  # a skipped split leaves a wider gap
        (["2022W01"], 4),  # single weekly split falls back to the weekly default
        (["202201"], 1),
    ],
)
def test_backtest_params_migration_derives_stride(split_ids, expected):
    module = _migration_module("d0e1f2a3b4c5")
    assert module.derive_stride(split_ids) == expected


class TestAlembicMigrations:
    """Test the full alembic migration chain against a real PostgreSQL database."""

    def test_upgrade_to_head(self, engine):
        """
        Simulate a pre-alembic database, stamp baseline, then upgrade to head.
        """
        from alembic import command
        from alembic.script import ScriptDirectory

        alembic_cfg = _make_alembic_cfg(engine)

        # Create baseline schema (tables without columns added by migrations)
        _create_baseline_schema(engine)

        # Stamp the baseline revision so alembic knows where we are
        command.stamp(alembic_cfg, "fe59a33965ed")

        # Upgrade to head (applies all migrations after baseline)
        command.upgrade(alembic_cfg, "head")

        # Verify we are at head
        script = ScriptDirectory.from_config(alembic_cfg)
        head_rev = script.get_current_head()

        with engine.connect() as conn:
            result = conn.execute(sa.text("SELECT version_num FROM alembic_version"))
            current = result.scalar_one()
            assert current == head_rev, f"Expected head {head_rev}, got {current}"

        # Every evaluation parameter belongs to the specification now, so none of them
        # may be left behind on backtest by an earlier revision that added them there.
        columns = {col["name"] for col in sa.inspect(engine).get_columns("backtest")}
        assert not columns & {"n_periods", "n_splits", "stride", "n_retrain", "future_weather_provider"}
        assert "chap_version" in columns

        inspector = sa.inspect(engine)
        for table, name in _INDEXES_ADDED_BY_MIGRATIONS:
            assert name in {index["name"] for index in inspector.get_indexes(table)}, f"{name} missing on {table}"

        from sqlmodel import Session
        from chap_core.database.settings import SettingsManager

        with Session(engine) as session:
            assert SettingsManager(session).get().default_baseline_model == "seasonal_shift_persistence"

    def test_downgrade_to_base_and_upgrade_again(self, engine):
        """
        After upgrading, downgrade back to baseline then upgrade again.
        Verifies downgrade() functions work correctly.
        """
        from alembic import command
        from alembic.script import ScriptDirectory

        alembic_cfg = _make_alembic_cfg(engine)

        # Downgrade to baseline
        command.downgrade(alembic_cfg, "fe59a33965ed")

        with engine.connect() as conn:
            result = conn.execute(sa.text("SELECT version_num FROM alembic_version"))
            current = result.scalar_one()
            assert current == "fe59a33965ed"

        # Upgrade back to head
        command.upgrade(alembic_cfg, "head")

        script = ScriptDirectory.from_config(alembic_cfg)
        head_rev = script.get_current_head()

        with engine.connect() as conn:
            result = conn.execute(sa.text("SELECT version_num FROM alembic_version"))
            current = result.scalar_one()
            assert current == head_rev

    @pytest.mark.parametrize("create_all_ran_first", [False, True])
    def test_upgrade_applies_after_generic_startup_migration(self, engine, create_all_ran_first):
        """
        create_db_and_tables adds missing columns from model metadata before it
        runs Alembic, so the columns of the versioning migration can already
        exist. The migration must still run its backfills and constraint swap.

        It then runs create_all, which makes tables added by later migrations in
        their current shape, with every column the model has gained since.
        """
        from alembic import command

        alembic_cfg = _make_alembic_cfg(engine)

        with engine.connect() as conn:
            conn.execute(sa.text("DROP SCHEMA public CASCADE"))
            conn.execute(sa.text("CREATE SCHEMA public"))
            conn.commit()
        _create_baseline_schema(engine)
        command.stamp(alembic_cfg, "fe59a33965ed")
        # The state of a deployment on the previous release.
        command.upgrade(alembic_cfg, "a7b8c9d0e1f2")

        with engine.connect() as conn:
            conn.execute(
                sa.text(
                    "INSERT INTO modeltemplatedb "
                    "(name, display_name, description, author_note, author_assessed_status, author, "
                    "supported_period_type, target, allow_free_additional_continuous_covariates, requires_geo, "
                    "uses_chapkit) "
                    "VALUES ('legacy_model', 'Legacy', 'legacy', 'note', 'gray', 'author', "
                    "'any', 'disease_cases', false, false, false)"
                )
            )
            # What the generic startup migration does before Alembic runs.
            for statement in [
                "ALTER TABLE modeltemplatedb ADD COLUMN source_digest VARCHAR",
                "UPDATE modeltemplatedb SET source_digest = ''",
                "ALTER TABLE modeltemplatedb ADD COLUMN is_live BOOLEAN",
                "UPDATE modeltemplatedb SET is_live = true",
                "ALTER TABLE configuredmodeldb ADD COLUMN configuration_digest VARCHAR",
                "UPDATE configuredmodeldb SET configuration_digest = ''",
                "ALTER TABLE configuredmodeldb ADD COLUMN is_live BOOLEAN",
                "UPDATE configuredmodeldb SET is_live = true",
                "ALTER TABLE modeltemplatedb ADD COLUMN role VARCHAR(32)",
                "UPDATE modeltemplatedb SET role = ''",
            ]:
                conn.execute(sa.text(statement))
            _insert_legacy_backtest(conn)
            for column in ("n_periods", "n_splits", "stride", "n_retrain", "specification_id"):
                conn.execute(sa.text(f"ALTER TABLE backtest ADD COLUMN {column} INTEGER"))
                conn.execute(sa.text(f"UPDATE backtest SET {column} = 0"))
            conn.execute(sa.text("ALTER TABLE backtest ADD COLUMN future_weather_provider VARCHAR"))
            conn.execute(sa.text("UPDATE backtest SET future_weather_provider = ''"))
            if create_all_ran_first:
                SQLModel.metadata.create_all(conn)
            conn.commit()

        command.upgrade(alembic_cfg, "head")

        with engine.connect() as conn:
            # The parameters moved onto the specification, so they are only reachable
            # through the link now.
            params = {
                row.name: (row.n_periods, row.n_splits, row.stride, row.n_retrain)
                for row in conn.execute(
                    sa.text(
                        "SELECT b.name, s.n_periods, s.n_splits, s.stride, s.n_retrain FROM backtest b "
                        "JOIN backtestspecification s ON b.specification_id = s.id"
                    )
                ).fetchall()
            }
            assert params == {
                "legacy_backtest": (3, 2, 2, 1),
                "twin_backtest": (3, 2, 2, 1),
                "empty_backtest": (3, 7, 1, 1),
            }
            # Identical parameters deduplicate onto one specification, which is what
            # makes the two backtests comparable; the third one differs and gets its own.
            specifications = {
                (row.n_periods, row.n_splits, row.stride, row.n_retrain): row.org_units
                for row in conn.execute(
                    sa.text("SELECT n_periods, n_splits, stride, n_retrain, org_units FROM backtestspecification")
                ).fetchall()
            }
            # org_units is the union across the backtests that share the specification.
            assert specifications == {(3, 2, 2, 1): ["ou1", "ou2"], (3, 7, 1, 1): ["ou3"]}
            # Every legacy backtest was run by the REST path, which always used
            # QuickForecastFetcher - what the climatology provider now does.
            providers = conn.execute(sa.text("SELECT future_weather_provider FROM backtestspecification")).scalars()
            assert set(providers.all()) == {"climatology"}
            # The producing chap-core version is only known for backtests run from now on.
            versions = conn.execute(sa.text("SELECT chap_version FROM backtest")).scalars().all()
            assert len(versions) == len(_LEGACY_BACKTESTS) and set(versions) == {None}

        columns = {col["name"] for col in sa.inspect(engine).get_columns("backtest")}
        assert not columns & {"n_periods", "n_splits", "stride", "n_retrain", "future_weather_provider"}
        specification_id = next(
            col for col in sa.inspect(engine).get_columns("backtest") if col["name"] == "specification_id"
        )
        assert specification_id["nullable"] is False

        with engine.connect() as conn:
            row = conn.execute(
                sa.text("SELECT version, source_digest, is_live, role FROM modeltemplatedb WHERE name = 'legacy_model'")
            ).one()
            assert row.version == "legacy-unversioned"
            assert row.source_digest is None
            assert row.is_live is True
            # An existing template is an ordinary model, not one with an empty role.
            assert row.role is None

        constraints = {c["name"] for c in sa.inspect(engine).get_unique_constraints("modeltemplatedb")}
        assert "uq_modeltemplatedb_name_version" in constraints
        assert "modeltemplatedb_name_key" not in constraints

    @pytest.mark.parametrize("generic_migration_ran_first", [False, True])
    def test_prediction_horizon_values_survive_rename(self, engine, generic_migration_ran_first):
        """The horizons a template declares must still be there under the new names.

        Startup adds missing columns from model metadata before Alembic runs, so the
        renamed column can already exist, empty, beside the populated old one. A plain
        rename would fail there, and dropping the old column would lose the horizons,
        which decide whether a model can serve a requested backtest length.
        """
        from alembic import command

        alembic_cfg = _make_alembic_cfg(engine)

        with engine.connect() as conn:
            conn.execute(sa.text("DROP SCHEMA public CASCADE"))
            conn.execute(sa.text("CREATE SCHEMA public"))
            conn.commit()
        _create_baseline_schema(engine)
        command.stamp(alembic_cfg, "fe59a33965ed")
        command.upgrade(alembic_cfg, "b8c9d0e1f2a3")

        with engine.connect() as conn:
            conn.execute(
                sa.text(
                    "INSERT INTO modeltemplatedb "
                    "(name, version, display_name, description, author_note, author_assessed_status, author, "
                    "supported_period_type, target, allow_free_additional_continuous_covariates, requires_geo, "
                    "uses_chapkit, is_live, archived, min_prediction_length, max_prediction_length) "
                    "VALUES ('bounded_model', 'v1', 'Bounded', 'desc', 'note', 'gray', 'author', "
                    "'any', 'disease_cases', false, false, false, true, false, 2, 6)"
                )
            )
            if generic_migration_ran_first:
                for column in ("min_prediction_periods", "max_prediction_periods"):
                    conn.execute(sa.text(f"ALTER TABLE modeltemplatedb ADD COLUMN {column} INTEGER"))
            conn.commit()

        command.upgrade(alembic_cfg, "head")

        columns = {col["name"] for col in sa.inspect(engine).get_columns("modeltemplatedb")}
        assert "min_prediction_length" not in columns
        assert "max_prediction_length" not in columns

        with engine.connect() as conn:
            row = conn.execute(
                sa.text(
                    "SELECT min_prediction_periods, max_prediction_periods "
                    "FROM modeltemplatedb WHERE name = 'bounded_model'"
                )
            ).one()
        assert row.min_prediction_periods == 2
        assert row.max_prediction_periods == 6

    @pytest.mark.parametrize("stored_revision", [None, "ff2b1bbb8418"])
    def test_create_all_schema_is_bootstrapped_to_head(self, engine, stored_revision):
        """A database that startup gave the current schema must still be migrated to head.

        stored_revision None is a legacy database that predates Alembic. ff2b1bbb8418 is a
        database whose chain stalled there, because the generic migration had already added
        the columns the next revisions add, so those revisions have to be safe to replay.
        """
        from alembic import command
        from alembic.script import ScriptDirectory

        from chap_core.database.database import _run_alembic_migrations

        with engine.connect() as conn:
            conn.execute(sa.text("DROP SCHEMA public CASCADE"))
            conn.execute(sa.text("CREATE SCHEMA public"))
            conn.commit()

        # Startup's generic migration and create_all call give an unversioned
        # database current columns and tables, but cannot replace constraints on
        # existing tables. Startup must still run the versioning migration.
        SQLModel.metadata.create_all(engine)
        with engine.connect() as conn:
            for table, new_constraint, baseline_constraint, baseline_columns in _CONSTRAINTS_REPLACED_BY_MIGRATIONS:
                conn.execute(sa.text(f"ALTER TABLE {table} DROP CONSTRAINT {new_constraint}"))
                conn.execute(
                    sa.text(f"ALTER TABLE {table} ADD CONSTRAINT {baseline_constraint} UNIQUE ({baseline_columns})")
                )
            conn.commit()
        if stored_revision is not None:
            command.stamp(_make_alembic_cfg(engine), stored_revision)
            # A stalled database already held predictions when the generic migration added
            # prediction_setup_id without its foreign key and filled it with 0.
            with engine.connect() as conn:
                conn.execute(sa.text("ALTER TABLE prediction DROP COLUMN prediction_setup_id"))
                conn.execute(sa.text("ALTER TABLE prediction ADD COLUMN prediction_setup_id INTEGER"))
                conn.execute(sa.text("ALTER TABLE modeltemplatedb DROP COLUMN archived"))
                conn.execute(sa.text("ALTER TABLE modeltemplatedb ADD COLUMN archived BOOLEAN"))
                # Images built from master between #294 and #354 had ConfiguredModelWithDataSource,
                # so create_all and the generic migration left its table and prediction column behind.
                conn.execute(
                    sa.text(
                        "CREATE TABLE configuredmodelwithdatasource ("
                        "id SERIAL PRIMARY KEY, name VARCHAR NOT NULL, created TIMESTAMP, "
                        "configured_model_id INTEGER NOT NULL REFERENCES configuredmodeldb (id), "
                        "start_period VARCHAR, org_units JSON, data_sources JSON, period_type VARCHAR)"
                    )
                )
                conn.execute(sa.text("ALTER TABLE prediction ADD COLUMN configured_model_with_data_source_id INTEGER"))
                conn.execute(
                    sa.text(
                        "INSERT INTO modeltemplatedb "
                        "(name, version, display_name, description, author_note, author_assessed_status, author, "
                        "supported_period_type, target, allow_free_additional_continuous_covariates, requires_geo, "
                        "uses_chapkit, is_live, archived) "
                        "VALUES ('legacy_model', 'v1', 'Legacy', 'legacy', 'note', 'gray', 'author', "
                        "'any', 'disease_cases', false, false, false, true, false)"
                    )
                )
                conn.execute(
                    sa.text(
                        "INSERT INTO configuredmodeldb "
                        "(name, model_template_id, archived, uses_chapkit, is_live, configuration_digest) "
                        "SELECT 'legacy_configured', id, false, false, true, 'digest' FROM modeltemplatedb"
                    )
                )
                conn.execute(sa.text("INSERT INTO dataset (name) VALUES ('legacy_dataset')"))
                conn.execute(
                    sa.text(
                        "INSERT INTO prediction "
                        "(dataset_id, model_db_id, model_id, n_periods, name, created, prediction_setup_id, "
                        "configured_model_with_data_source_id) "
                        "SELECT d.id, c.id, 'legacy_configured', 3, 'legacy_prediction', now(), 0, 0 "
                        "FROM dataset d, configuredmodeldb c "
                        "WHERE d.name = 'legacy_dataset' AND c.name = 'legacy_configured'"
                    )
                )
                conn.commit()

        _run_alembic_migrations(engine)

        script = ScriptDirectory.from_config(_make_alembic_cfg(engine))
        with engine.connect() as conn:
            current = conn.execute(sa.text("SELECT version_num FROM alembic_version")).scalar_one()
        assert current == script.get_current_head()

        template_constraints = {
            constraint["name"] for constraint in sa.inspect(engine).get_unique_constraints("modeltemplatedb")
        }
        assert "uq_modeltemplatedb_name_version" in template_constraints
        assert "modeltemplatedb_name_key" not in template_constraints

        configured_model_constraints = {
            constraint["name"] for constraint in sa.inspect(engine).get_unique_constraints("configuredmodeldb")
        }
        assert "uq_configuredmodeldb_template_name_digest" in configured_model_constraints
        assert "configuredmodeldb_name_key" not in configured_model_constraints

        if stored_revision is not None:
            referred = {fk["referred_table"] for fk in sa.inspect(engine).get_foreign_keys("prediction")}
            assert "predictionsetup" in referred
            with engine.connect() as conn:
                setup_ids = conn.execute(sa.text("SELECT prediction_setup_id FROM prediction")).scalars().all()
            assert setup_ids == [None]
            archived = next(
                col for col in sa.inspect(engine).get_columns("modeltemplatedb") if col["name"] == "archived"
            )
            assert archived["nullable"] is False
            assert "configuredmodelwithdatasource" not in sa.inspect(engine).get_table_names()
            prediction_columns = {col["name"] for col in sa.inspect(engine).get_columns("prediction")}
            assert "configured_model_with_data_source_id" not in prediction_columns

    def test_revision_unknown_to_this_release_does_not_block_startup(self, engine):
        """Rolling back to an older image must not crash-loop on a newer stored revision.

        The database was migrated by a newer release, so alembic_version holds a revision
        this script directory does not have. Startup skips the upgrade and leaves it as is.
        """
        from alembic import command

        from chap_core.database.database import _run_alembic_migrations

        with engine.connect() as conn:
            conn.execute(sa.text("DROP SCHEMA public CASCADE"))
            conn.execute(sa.text("CREATE SCHEMA public"))
            conn.commit()
        SQLModel.metadata.create_all(engine)
        command.stamp(_make_alembic_cfg(engine), "head")
        with engine.connect() as conn:
            conn.execute(sa.text("UPDATE alembic_version SET version_num = 'f0f0f0f0f0f0'"))
            conn.commit()

        _run_alembic_migrations(engine)

        with engine.connect() as conn:
            current = conn.execute(sa.text("SELECT version_num FROM alembic_version")).scalar_one()
        assert current == "f0f0f0f0f0f0"

    def test_all_revisions_have_downgrade(self):
        """Verify every migration revision defines a non-empty downgrade."""
        from alembic.config import Config
        from alembic.script import ScriptDirectory

        cfg = Config(str(ALEMBIC_INI))
        script = ScriptDirectory.from_config(cfg)

        for rev in script.walk_revisions():
            module = rev.module
            downgrade_fn = getattr(module, "downgrade", None)
            assert downgrade_fn is not None, f"Revision {rev.revision} missing downgrade()"

    def test_migration_history_is_linear(self):
        """Verify no branch points exist in the migration chain."""
        from alembic.config import Config
        from alembic.script import ScriptDirectory

        cfg = Config(str(ALEMBIC_INI))
        script = ScriptDirectory.from_config(cfg)
        branches = list(script.get_bases())
        assert len(branches) == 1, f"Expected 1 base, found {len(branches)}: {branches}"

        heads = list(script.get_heads())
        assert len(heads) == 1, f"Expected 1 head, found {len(heads)}: {heads}"


def test_target_column_migration_preserves_and_separates_specifications(engine):
    from alembic import command
    from chap_core.assessment.evaluation_setup import EvaluationSetup
    from chap_core.database.database import SessionWrapper
    from sqlmodel import Session

    with engine.begin() as conn:
        conn.execute(sa.text("DROP SCHEMA public CASCADE"))
        conn.execute(sa.text("CREATE SCHEMA public"))
    SQLModel.metadata.create_all(engine)
    cfg = _make_alembic_cfg(engine)
    command.stamp(cfg, "head")
    command.downgrade(cfg, "d6e7f8a3b4c5")
    with engine.begin() as conn:
        conn.execute(sa.text("INSERT INTO dataset (id, name) VALUES (1, 'targets'), (2, 'custom')"))
        conn.execute(
            sa.text(
                "INSERT INTO backtestspecification "
                "(id, dataset_id, n_periods, n_splits, stride, n_retrain, future_weather_provider, org_units) "
                "VALUES (1, 1, 3, 7, 1, 1, 'climatology', '[\"A\"]'), (2, 2, 3, 7, 1, 1, 'climatology', '[\"A\"]')"
            )
        )
        conn.execute(sa.text("SELECT setval(pg_get_serial_sequence('backtestspecification', 'id'), 2)"))
        # Startup's generic migration adds the column as an empty string before Alembic runs.
        conn.execute(sa.text("ALTER TABLE backtestspecification ADD COLUMN target_column VARCHAR"))
        conn.execute(sa.text("UPDATE backtestspecification SET target_column = ''"))
        # Dataset 2 was only ever backtested on a custom target, which it keeps.
        conn.execute(sa.text("UPDATE backtestspecification SET target_column = 'cases' WHERE id = 2"))
        # Startup's generic migration fills a new column with the model default before Alembic runs.
        conn.execute(sa.text("ALTER TABLE dataset ADD COLUMN target_column VARCHAR"))
        conn.execute(sa.text("UPDATE dataset SET target_column = 'disease_cases'"))
    command.upgrade(cfg, "head")
    with engine.connect() as conn:
        targets = conn.execute(sa.text("SELECT target_column FROM dataset ORDER BY id")).scalars().all()
    assert targets == ["disease_cases", "cases"]
    with Session(engine) as session:
        wrapper = SessionWrapper(session=session)
        default = wrapper.get_or_create_backtest_specification(1, EvaluationSetup(org_units=["A"]))
        assert default.id == 1
        assert default.target_column == "disease_cases"
        custom = wrapper.get_or_create_backtest_specification(
            1, EvaluationSetup(org_units=["A"], target_column="cases")
        )
        assert custom.id != default.id
        # A downgrade must merge the identities and keep the backtest pointing at a valid row.
        model = ConfiguredModelDB(name="test", model_template=ModelTemplateDB(name="test", version="1"))
        session.add(model)
        session.flush()
        session.add(Backtest(dataset_id=1, model_id="test", model_db_id=model.id, specification_id=custom.id))
        session.commit()
    _forget_stored_datasets(engine)
    command.downgrade(cfg, "d6e7f8a3b4c5")
    with engine.connect() as conn:
        assert conn.execute(sa.text("SELECT id FROM backtestspecification ORDER BY id")).scalars().all() == [1, 2]
        assert conn.execute(sa.text("SELECT specification_id FROM backtest")).scalar_one() == 1
    command.upgrade(cfg, "head")


@pytest.mark.slow
def test_prediction_alert_policy_migration_clears_startup_placeholders(engine, signal_prediction):
    from alembic import command

    source, _ = signal_prediction
    with engine.begin() as conn:
        conn.execute(sa.text("DROP SCHEMA public CASCADE"))
        conn.execute(sa.text("CREATE SCHEMA public"))
    SQLModel.metadata.create_all(engine)
    with engine.begin() as conn:
        for table in SQLModel.metadata.sorted_tables:
            rows = source.execute(sa.select(table)).mappings().all()
            if rows:
                conn.execute(table.insert(), [dict(row) for row in rows])

    cfg = _make_alembic_cfg(engine)
    command.stamp(cfg, "head")
    _forget_stored_datasets(engine)
    command.downgrade(cfg, "e6f7a8b9c0d1")
    with engine.begin() as conn:
        # What the generic startup migration does before Alembic runs.
        conn.execute(sa.text("ALTER TABLE prediction ADD COLUMN alert_policy_id INTEGER"))
        conn.execute(sa.text("UPDATE prediction SET alert_policy_id = 0"))

    command.upgrade(cfg, "head")
    with engine.begin() as conn:
        assert conn.execute(sa.text("SELECT signal_policy_id FROM prediction")).scalar_one() is None
    foreign_keys = sa.inspect(engine).get_foreign_keys("prediction")
    assert any(fk["referred_table"] == "signalpolicy" for fk in foreign_keys)


@pytest.mark.parametrize("generic_migration_ran_first", [False, True])
def test_alert_policy_output_codes_migration(engine, signal_prediction, generic_migration_ran_first):
    from alembic import command
    from chap_core.database.signal_tables import Signal, SignalPolicy
    from chap_core.services.signal_policy_service import get_signal_policy
    from sqlmodel import Session, select

    _, prediction = signal_prediction
    original = prediction.prediction_setup.signal_policy
    with engine.begin() as conn:
        conn.execute(sa.text("DROP SCHEMA public CASCADE"))
        conn.execute(sa.text("CREATE SCHEMA public"))
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        policy = SignalPolicy.model_validate(original.model_dump(exclude={"id"}))
        session.add(policy)
        session.flush()
        policy_id = policy.id
        session.add(Signal(time_period="2024-01", org_unit="A", signal_policy_id=policy_id, level="level_2"))
        session.commit()

    cfg = _make_alembic_cfg(engine)
    command.stamp(cfg, "head")
    command.downgrade(cfg, "c4d5e6f7a8b9")
    with engine.begin() as conn:
        levels = conn.execute(sa.text("SELECT levels FROM alertpolicy")).scalar_one()
        assert all("output_code" not in level for level in levels)
        if generic_migration_ran_first:
            conn.execute(sa.text("ALTER TABLE alertpolicy ADD COLUMN no_alert_output_code VARCHAR"))
            conn.execute(sa.text("UPDATE alertpolicy SET no_alert_output_code = '0'"))

    command.upgrade(cfg, "head")
    with Session(engine) as session:
        policy = get_signal_policy(session, policy_id)
        assert policy.no_signal_output_code == "0"
        assert [level.output_code for level in policy.levels] == ["1", "2"]
        assert [level.model_dump(exclude={"output_code"}) for level in policy.levels] == [
            level.model_dump(exclude={"output_code"}) for level in original.levels
        ]
        alert = session.exec(select(Signal)).one()
        assert next(level.output_code for level in policy.levels if level.name == alert.level) == "2"


# Not head: the later move of datasets to files refuses the downgrades these tests make.
SIGNAL_RENAME_REVISION = "a1c3e5f70926"


@pytest.mark.slow
@pytest.mark.parametrize("startup_ran_first", [False, True])
def test_signal_rename_preserves_records_and_reverses(engine, legacy_signal_database, startup_ran_first):
    from alembic import command

    cfg, tables, expected = legacy_signal_database
    with engine.connect() as conn:
        legacy_signals = conn.execute(sa.text("SELECT * FROM alert ORDER BY id")).mappings().all()
        legacy_policies = conn.execute(sa.text("SELECT * FROM alertpolicy ORDER BY id")).mappings().all()
    assert {row["approved"] for row in legacy_signals} == {"pending", "approved", "declined"}
    assert all("exceedance_threshold" in level for level in legacy_policies[0]["levels"])
    if startup_ran_first:
        # Startup adds the new policy columns with 0 and creates empty new tables.
        with engine.begin() as conn:
            for name in ("prediction", "predictionsetup"):
                conn.execute(sa.text(f"ALTER TABLE {name} ADD COLUMN signal_policy_id INTEGER"))
                conn.execute(sa.text(f"UPDATE {name} SET signal_policy_id = 0"))
        SQLModel.metadata.create_all(engine)

    command.upgrade(cfg, SIGNAL_RENAME_REVISION)
    with engine.connect() as conn:
        for table in tables:
            assert conn.execute(sa.select(table).order_by(table.c.id)).mappings().all() == expected[table.name]
    inspector = sa.inspect(engine)
    assert not {"alert", "alertpolicy"} & set(inspector.get_table_names())
    for table_name in ("signal", "prediction", "predictionsetup"):
        assert any(
            fk["referred_table"] == "signalpolicy"
            and fk["constrained_columns"] == ["signal_policy_id"]
            and fk["options"]["ondelete"] == "RESTRICT"
            for fk in inspector.get_foreign_keys(table_name)
        )
    assert {tuple(index["column_names"]) for index in inspector.get_indexes("signal")} >= {
        ("signal_policy_id",),
        ("release_status",),
    }
    assert any(c["name"] == "uq_signal_prediction_org_unit_period" for c in inspector.get_unique_constraints("signal"))

    command.downgrade(cfg, "c7d8e9f0a1b2")
    with engine.connect() as conn:
        assert conn.execute(sa.text("SELECT * FROM alert ORDER BY id")).mappings().all() == legacy_signals
        assert conn.execute(sa.text("SELECT * FROM alertpolicy ORDER BY id")).mappings().all() == legacy_policies
    command.upgrade(cfg, SIGNAL_RENAME_REVISION)


@pytest.mark.slow
def test_signal_rename_is_skipped_when_the_new_tables_hold_data(engine, legacy_signal_database):
    """Startup must survive a database that has rows under both the old and the new names."""
    from alembic import command
    from sqlmodel import Session

    from chap_core.database.signal_tables import SignalPolicy

    cfg, _, _ = legacy_signal_database
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        session.add(SignalPolicy(name="written by a build of the new release"))
        session.commit()

    command.upgrade(cfg, SIGNAL_RENAME_REVISION)
    with engine.connect() as conn:
        assert conn.execute(sa.text("SELECT count(*) FROM alertpolicy")).scalar_one() > 0
        assert conn.execute(sa.text("SELECT count(*) FROM signalpolicy")).scalar_one() == 1
        for name in ("prediction", "predictionsetup"):
            assert conn.execute(sa.text(f"SELECT signal_policy_id FROM {name}")).scalars().all() == [None]
    for name in ("prediction", "predictionsetup"):
        assert any(fk["referred_table"] == "signalpolicy" for fk in sa.inspect(engine).get_foreign_keys(name))
    command.downgrade(cfg, "c7d8e9f0a1b2")
    assert "alertpolicy" in sa.inspect(engine).get_table_names()


def _start_older_release(conn, store_a_policy: bool) -> None:
    """What an older release's startup makes on the renamed schema: empty alert tables, under their old index names."""
    conn.execute(sa.text("CREATE TABLE alertpolicy (id SERIAL PRIMARY KEY, name VARCHAR NOT NULL)"))
    conn.execute(
        sa.text(
            "CREATE TABLE alert (id SERIAL PRIMARY KEY, "
            "alert_policy_id INTEGER NOT NULL REFERENCES alertpolicy (id), prediction_id INTEGER, "
            "org_unit VARCHAR NOT NULL, time_period VARCHAR NOT NULL, approved VARCHAR NOT NULL, "
            "CONSTRAINT uq_alert_prediction_org_unit_period UNIQUE (prediction_id, org_unit, time_period))"
        )
    )
    conn.execute(sa.text("CREATE INDEX ix_alert_alert_policy_id ON alert (alert_policy_id)"))
    conn.execute(sa.text("CREATE INDEX ix_alert_approved ON alert (approved)"))
    if store_a_policy:
        conn.execute(sa.text("INSERT INTO alertpolicy (name) VALUES ('stored by the older release')"))


@pytest.mark.slow
@pytest.mark.parametrize("older_release_stored_rows", [False, True])
def test_signal_rename_reverses_after_an_older_release_started_first(
    engine, legacy_signal_database, older_release_stored_rows
):
    """Rolling the image back before downgrading leaves alert tables the downgrade has to replace."""
    from alembic import command

    cfg, _, _ = legacy_signal_database
    with engine.connect() as conn:
        legacy_signals = conn.execute(sa.text("SELECT * FROM alert ORDER BY id")).mappings().all()
        legacy_policies = conn.execute(sa.text("SELECT * FROM alertpolicy ORDER BY id")).mappings().all()
    command.upgrade(cfg, SIGNAL_RENAME_REVISION)
    with engine.begin() as conn:
        _start_older_release(conn, older_release_stored_rows)

    if older_release_stored_rows:
        with pytest.raises(RuntimeError, match="older release"):
            command.downgrade(cfg, "c7d8e9f0a1b2")
        return
    command.downgrade(cfg, "c7d8e9f0a1b2")
    with engine.connect() as conn:
        assert conn.execute(sa.text("SELECT * FROM alert ORDER BY id")).mappings().all() == legacy_signals
        assert conn.execute(sa.text("SELECT * FROM alertpolicy ORDER BY id")).mappings().all() == legacy_policies


def _start_up(engine, monkeypatch, caplog):
    """Run startup's schema steps against engine, without seeding models, and return its log messages."""
    import logging

    from chap_core.database import database, model_template_seed

    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(model_template_seed, "seed_configured_models_from_config_dir", lambda session: None)
    logger = logging.getLogger(database.__name__)
    logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.INFO, logger=database.__name__):
            database.create_db_and_tables()
    finally:
        logger.removeHandler(caplog.handler)
    return [record.getMessage() for record in caplog.records]


def _current_revision(engine):
    with engine.connect() as conn:
        return conn.execute(sa.text("SELECT version_num FROM alembic_version")).scalar_one()


@pytest.mark.parametrize("stored_revision", ["a7b8c9d0e1f2", "e99c0d1cc249"])
def test_startup_leaves_columns_to_alembic_once_it_manages_the_schema(engine, monkeypatch, caplog, stored_revision):
    """Startup must not add a column ahead of the Alembic revision that adds it (CLIM-1868).

    a7b8c9d0e1f2 is the marker every legacy and new database is stamped at; e99c0d1cc249
    is the revision before dataset.target_column. If startup added the column from model
    metadata first, the revision would find it filled with a placeholder.
    """
    from alembic import command
    from alembic.script import ScriptDirectory

    with engine.begin() as conn:
        conn.execute(sa.text("DROP SCHEMA public CASCADE"))
        conn.execute(sa.text("CREATE SCHEMA public"))
    SQLModel.metadata.create_all(engine)
    cfg = _make_alembic_cfg(engine)
    command.stamp(cfg, "head")
    command.downgrade(cfg, stored_revision)
    with engine.begin() as conn:
        conn.execute(sa.text("INSERT INTO dataset (name) VALUES ('stored')"))

    messages = _start_up(engine, monkeypatch, caplog)

    assert not [message for message in messages if message.startswith("Adding missing column")]
    assert _current_revision(engine) == ScriptDirectory.from_config(cfg).get_current_head()
    with engine.connect() as conn:
        assert conn.execute(sa.text("SELECT target_column FROM dataset")).scalar_one() == "disease_cases"


def test_startup_still_adds_missing_columns_to_a_database_without_alembic(engine, monkeypatch, caplog):
    from alembic.script import ScriptDirectory

    with engine.begin() as conn:
        conn.execute(sa.text("DROP SCHEMA public CASCADE"))
        conn.execute(sa.text("CREATE SCHEMA public"))
    SQLModel.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(sa.text("ALTER TABLE dataset DROP COLUMN target_column"))

    messages = _start_up(engine, monkeypatch, caplog)

    assert "Adding missing column target_column to table dataset" in messages
    assert _current_revision(engine) == ScriptDirectory.from_config(_make_alembic_cfg(engine)).get_current_head()


def _forget_stored_datasets(engine):
    """Clear storage_path, which the move revision's downgrade refuses to pass while it is set.

    For tests of other revisions' downgrades, whose datasets only come along for the ride.
    """
    with engine.begin() as conn:
        conn.execute(sa.text("UPDATE dataset SET storage_path = NULL"))


@pytest.mark.slow
def test_upgrading_moves_datasets_stored_as_rows_to_files(engine):
    """A database from before file storage is upgraded with its datasets moved, ids kept and rows deleted."""
    import pyarrow.parquet as pq
    from alembic import command

    from chap_core.database import dataset_store

    with engine.begin() as conn:
        conn.execute(sa.text("DROP SCHEMA public CASCADE"))
        conn.execute(sa.text("CREATE SCHEMA public"))
    SQLModel.metadata.create_all(engine)
    cfg = _make_alembic_cfg(engine)
    command.stamp(cfg, "head")
    command.downgrade(cfg, "b197b5ecfd4a")
    with engine.begin() as conn:
        dataset_id = conn.execute(
            sa.text("INSERT INTO dataset (id, name, covariates) VALUES (41, 'old', '[\"disease_cases\"]') RETURNING id")
        ).scalar_one()
        conn.execute(
            sa.text(
                "INSERT INTO observation (dataset_id, org_unit, period, feature_name, value) VALUES "
                "(41, 'A', '202401', 'disease_cases', 1), (41, 'A', '202402', 'disease_cases', NULL)"
            )
        )

    command.upgrade(cfg, "head")

    with engine.connect() as conn:
        storage_path = conn.execute(sa.text("SELECT storage_path FROM dataset WHERE id = 41")).scalar_one()
        assert conn.execute(sa.text("SELECT count(*) FROM observation")).scalar_one() == 0
        # Truncated, not only deleted: the database gives the rows' space back at the upgrade.
        assert conn.execute(sa.text("SELECT pg_relation_size('observation')")).scalar_one() == 0
    assert dataset_id == 41
    assert pq.read_table(dataset_store.observations_file(storage_path)).to_pylist() == [
        {"location": "A", "time_period": "202401", "disease_cases": 1.0},
        {"location": "A", "time_period": "202402", "disease_cases": None},
    ]
    # Downgrading past the move would drop storage_path with the rows already gone: it refuses.
    with pytest.raises(RuntimeError, match="Restore the backup"):
        command.downgrade(cfg, "b197b5ecfd4a")
    with engine.connect() as conn:
        assert conn.execute(sa.text("SELECT version_num FROM alembic_version")).scalar_one() == "d41e7a9c2b85"
        assert conn.execute(sa.text("SELECT storage_path FROM dataset WHERE id = 41")).scalar_one() == storage_path
    # The module shares its database; later tests start Chap with another data directory.
    with engine.begin() as conn:
        conn.execute(sa.text("DELETE FROM dataset"))


@pytest.mark.slow
@pytest.mark.parametrize("failure", ["not_committed", "committed_but_raised", "database_unreachable_after"])
def test_startup_removes_the_folders_of_a_move_whose_commit_failed(engine, monkeypatch, caplog, failure):
    """A retried startup must not leave a full set of dataset folders behind for every failed commit.

    It must also keep the folders when the commit went through although it raised, and check again
    later when the database cannot be asked.
    """
    from alembic import command

    from chap_core.database import dataset_store

    with engine.begin() as conn:
        conn.execute(sa.text("DROP SCHEMA public CASCADE"))
        conn.execute(sa.text("CREATE SCHEMA public"))
    SQLModel.metadata.create_all(engine)
    cfg = _make_alembic_cfg(engine)
    command.stamp(cfg, "head")
    # From before the storage columns, as a real upgrade starts: a failed commit rolls them back too.
    command.downgrade(cfg, "a1c3e5f70926")
    with engine.begin() as conn:
        conn.execute(sa.text("INSERT INTO dataset (id, name, covariates) VALUES (41, 'old', '[\"disease_cases\"]')"))
        conn.execute(
            sa.text(
                "INSERT INTO observation (dataset_id, org_unit, period, feature_name, value) "
                "VALUES (41, 'A', '202401', 'disease_cases', 1)"
            )
        )
    commit = sa.engine.Connection.commit
    connect = sa.engine.Engine.connect
    failed = []
    unreachable = []

    def commit_failing_once_after_the_move(self):
        folders = dataset_store.datasets_dir()
        if not failed and folders.is_dir() and any(folders.iterdir()):
            failed.append(True)
            if failure == "committed_but_raised":
                commit(self)
            raise sa.exc.OperationalError("COMMIT", {}, Exception("connection lost"))
        commit(self)

    def connect_failing_once_after_the_commit(self):
        if failure == "database_unreachable_after" and failed and not unreachable:
            unreachable.append(True)
            raise sa.exc.OperationalError("connect", {}, Exception("connection refused"))
        return connect(self)

    monkeypatch.setattr(sa.engine.Connection, "commit", commit_failing_once_after_the_move)
    monkeypatch.setattr(sa.engine.Engine, "connect", connect_failing_once_after_the_commit)

    messages = _start_up(engine, monkeypatch, caplog)

    assert failed
    assert any("checking again on retry" in m for m in messages) is (failure == "database_unreachable_after")
    assert any("Removed 1 dataset folder" in m for m in messages) is (failure != "committed_but_raised")
    with engine.connect() as conn:
        storage_path = conn.execute(sa.text("SELECT storage_path FROM dataset WHERE id = 41")).scalar_one()
    assert list(dataset_store.datasets_dir().iterdir()) == [dataset_store.folder_of(storage_path)]
    # The module shares its database; later tests start Chap with another data directory.
    with engine.begin() as conn:
        conn.execute(sa.text("DELETE FROM dataset"))


@pytest.mark.slow
def test_startup_moves_the_datasets_of_a_database_from_before_alembic(engine, monkeypatch, caplog):
    """The generic migration fills the new text columns with '', which must not count as moved."""
    from chap_core.database import dataset_store

    with engine.begin() as conn:
        conn.execute(sa.text("DROP SCHEMA public CASCADE"))
        conn.execute(sa.text("CREATE SCHEMA public"))
    SQLModel.metadata.create_all(engine)
    with engine.begin() as conn:
        for column in ("storage_path", "sha256", "spec_version"):
            conn.execute(sa.text(f"ALTER TABLE dataset DROP COLUMN {column}"))
        conn.execute(sa.text("INSERT INTO dataset (id, name, covariates) VALUES (41, 'old', '[\"disease_cases\"]')"))
        conn.execute(
            sa.text(
                "INSERT INTO observation (dataset_id, org_unit, period, feature_name, value) "
                "VALUES (41, 'A', '202401', 'disease_cases', 1)"
            )
        )

    _start_up(engine, monkeypatch, caplog)

    with engine.connect() as conn:
        storage_path = conn.execute(sa.text("SELECT storage_path FROM dataset WHERE id = 41")).scalar_one()
        assert conn.execute(sa.text("SELECT count(*) FROM observation")).scalar_one() == 0
    assert storage_path
    assert dataset_store.observations_file(storage_path).is_file()
    # The module shares its database; later tests start Chap with another data directory.
    with engine.begin() as conn:
        conn.execute(sa.text("DELETE FROM dataset"))


def test_the_database_counts_as_migrated_at_the_newest_revision_or_a_newer_one(engine, postgres_container):
    from alembic import command

    from chap_core.database.database import database_is_migrated, wait_for_migrated_database

    with engine.begin() as conn:
        conn.execute(sa.text("DROP SCHEMA public CASCADE"))
        conn.execute(sa.text("CREATE SCHEMA public"))
    assert not database_is_migrated(engine)
    SQLModel.metadata.create_all(engine)
    cfg = _make_alembic_cfg(engine)
    command.stamp(cfg, "head")
    assert database_is_migrated(engine)
    wait_for_migrated_database(postgres_container.get_connection_url(), poll_seconds=0)
    command.downgrade(cfg, "b197b5ecfd4a")
    assert not database_is_migrated(engine)
    # An image rolled back after a newer release migrated the database
    with engine.begin() as conn:
        conn.execute(sa.text("UPDATE alembic_version SET version_num = 'ffffffffffff'"))
    assert database_is_migrated(engine)


def test_the_wait_for_the_migration_is_logged_again_with_the_reason(monkeypatch, caplog):
    from chap_core.database import database

    unreachable = sa.exc.OperationalError("SELECT 1", {}, Exception("connection refused"))
    answers = iter([unreachable, False, False, True])

    def answer(_engine):
        result = next(answers)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(database, "database_is_migrated", answer)

    database.wait_for_migrated_database("sqlite://", poll_seconds=0, report_seconds=0)

    messages = [record.getMessage() for record in caplog.records if "Waiting for the API" in record.getMessage()]
    assert len(messages) == 3
    assert "connection refused" in messages[0]
    assert "not at this release's revision" in messages[1]

    caplog.clear()
    answers = iter([False, False, False, True])
    database.wait_for_migrated_database("sqlite://", poll_seconds=0, report_seconds=3600)
    assert caplog.text.count("Waiting for the API") == 1


@pytest.mark.slow
def test_startup_keeps_the_logging_chap_set_up(engine, monkeypatch, caplog):
    """The migrations must not apply alembic.ini's logging, which would hide what startup logs after them."""
    import logging

    root = logging.getLogger()
    level, handlers = root.level, list(root.handlers)
    monkeypatch.setattr(root, "level", logging.INFO)

    _start_up(engine, monkeypatch, caplog)

    assert root.level == logging.INFO
    assert root.handlers == handlers
    monkeypatch.setattr(root, "level", level)


# Tables and columns at _GENERIC_SCHEMA_ALEMBIC_REVISION, from the models at the commit that
# added it. Startup adds no columns past this revision, so Alembic must add every later one.
_SCHEMA_AT_GENERIC_REVISION = PROJECT_ROOT / "tests" / "fixtures" / "schema_at_generic_schema_revision.json"


def test_migrations_add_every_model_column_after_the_generic_schema_revision(engine, monkeypatch, caplog):
    """A model column without an Alembic revision would be missing in production (CLIM-1868)."""
    from alembic import command
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext

    schema_at_marker = json.loads(_SCHEMA_AT_GENERIC_REVISION.read_text())
    with engine.begin() as conn:
        conn.execute(sa.text("DROP SCHEMA public CASCADE"))
        conn.execute(sa.text("CREATE SCHEMA public"))
    SQLModel.metadata.create_all(engine)
    cfg = _make_alembic_cfg(engine)
    command.stamp(cfg, "head")
    command.downgrade(cfg, "a7b8c9d0e1f2")
    # A downgrade only undoes what the migrations did, so a model column that no migration
    # adds survives it. Dropping everything the marker did not have removes those too.
    with engine.begin() as conn:
        for table in sa.inspect(conn).get_table_names():
            if table == "alembic_version":
                continue
            if table not in schema_at_marker:
                conn.execute(sa.text(f"DROP TABLE {table} CASCADE"))
                continue
            for column in sa.inspect(conn).get_columns(table):
                if column["name"] not in schema_at_marker[table]:
                    conn.execute(sa.text(f'ALTER TABLE {table} DROP COLUMN "{column["name"]}" CASCADE'))

    _start_up(engine, monkeypatch, caplog)

    with engine.connect() as conn:
        diffs = compare_metadata(MigrationContext.configure(conn), SQLModel.metadata)
    missing_columns = [(diff[2], diff[3].name) for diff in diffs if diff[0] == "add_column"]
    assert missing_columns == []

"""Run the migration that moves datasets stored as observation rows to files, on test data seeded as rows."""

from functools import cache
from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory

MOVE_REVISION = "d41e7a9c2b85"
_ALEMBIC_INI = Path(__file__).parent.parent / "alembic.ini"


@cache
def move_revision():
    """The Alembic revision module that moves datasets to files."""
    return ScriptDirectory.from_config(Config(str(_ALEMBIC_INI))).get_revision(MOVE_REVISION).module


def move_all(session) -> int:
    """Move every dataset still stored as rows to files and commit, as upgrading does."""
    moved = move_revision().move_all(session.connection())
    session.commit()
    return moved

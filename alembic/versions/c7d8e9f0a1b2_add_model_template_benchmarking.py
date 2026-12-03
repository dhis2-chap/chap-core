"""Add the benchmarking flag of the marketplace entry to model templates.

Existing rows are set to false. `chap-admin update-all` stores the flag of each
installed marketplace model again.

Revision ID: c7d8e9f0a1b2
Revises: a1c2e3f4b5d6
"""

import sqlalchemy as sa

from alembic import op
from chap_core.database.migration_helpers import has_column

revision = "c7d8e9f0a1b2"
down_revision = "a1c2e3f4b5d6"
branch_labels = None
depends_on = None

TABLE = "modeltemplatedb"
COLUMN = "benchmarking"


def upgrade() -> None:
    # Startup runs create_all before Alembic, so the column may already exist.
    if not has_column(TABLE, COLUMN):
        op.add_column(TABLE, sa.Column(COLUMN, sa.Boolean(), nullable=False, server_default=sa.false()))


def downgrade() -> None:
    op.drop_column(TABLE, COLUMN)

"""add_dataset_storage_columns

Point a dataset at its files when it is stored as Parquet files instead of observation rows
(CLIM-2153): `storage_path`, the hash of its observations file and the file format version.
Existing datasets keep empty columns and stay stored as rows until they are moved to files.

Revision ID: b197b5ecfd4a
Revises: c7d8e9f0a1b2
Create Date: 2026-12-08

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op
from chap_core.database.migration_helpers import has_column

revision: str = "b197b5ecfd4a"
down_revision: str | Sequence[str] | None = "c7d8e9f0a1b2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

COLUMNS = ("storage_path", "sha256", "spec_version")


def upgrade() -> None:
    """Add the columns, empty for existing datasets.

    Startup runs create_all before Alembic, so a column may already exist.
    """
    for column in COLUMNS:
        if not has_column("dataset", column):
            op.add_column("dataset", sa.Column(column, sa.String(), nullable=True))


def downgrade() -> None:
    """Drop the columns, refusing while a dataset is stored as files.

    Without `storage_path` such a dataset has no observations the older code can find.
    """
    stored_as_files = op.get_bind().execute(sa.text("SELECT count(*) FROM dataset WHERE storage_path IS NOT NULL")).scalar_one()
    if stored_as_files:
        raise RuntimeError(
            f"{stored_as_files} dataset(s) are stored as files, which the older version cannot read; "
            "delete them before downgrading"
        )
    for column in COLUMNS:
        op.drop_column("dataset", column)

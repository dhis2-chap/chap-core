"""Rename forecast alerts to signals and make the dissemination gate explicit.

Revision ID: a1c3e5f70926
Revises: c7d8e9f0a1b2
"""

import logging

import sqlalchemy as sa
from alembic import op

from chap_core.database.migration_helpers import foreign_key_name, has_column, has_table

logger = logging.getLogger(__name__)

revision = "a1c3e5f70926"
down_revision = "c7d8e9f0a1b2"
branch_labels = None
depends_on = None


def rename_column(table: str, old: str, new: str) -> None:
    # Startup may already have added the new column with placeholder values.
    if has_column(table, new):
        op.drop_column(table, new)
    op.alter_column(table, old, new_column_name=new)


def rename_levels(table_name: str, old: str, new: str) -> None:
    table = sa.table(table_name, sa.column("id", sa.Integer()), sa.column("levels", sa.JSON()))
    conn = op.get_bind()
    for policy_id, levels in conn.execute(sa.select(table.c.id, table.c.levels)).all():
        if levels is None:
            continue
        for level in levels:
            if old in level:
                level[new] = level.pop(old)
        conn.execute(table.update().where(table.c.id == policy_id).values(levels=levels))


def rename_signal_indexes(
    old: str, new: str, old_policy: str, new_policy: str, old_status: str, new_status: str
) -> None:
    op.drop_index(f"ix_{old}_{old_policy}", table_name=new)
    op.drop_index(f"ix_{old}_{old_status}", table_name=new)
    op.create_index(f"ix_{new}_{new_policy}", new, [new_policy])
    op.create_index(f"ix_{new}_{new_status}", new, [new_status])
    op.drop_constraint(f"uq_{old}_prediction_org_unit_period", new, type_="unique")
    op.create_unique_constraint(
        f"uq_{new}_prediction_org_unit_period", new, ["prediction_id", "org_unit", "time_period"]
    )


def add_policy_columns() -> None:
    # Without the rename nothing else adds these on a database Alembic manages, and
    # every query on predictions and prediction setups would fail.
    for table_name in ("prediction", "predictionsetup"):
        if not has_column(table_name, "signal_policy_id"):
            op.add_column(
                table_name,
                sa.Column(
                    "signal_policy_id",
                    sa.Integer(),
                    sa.ForeignKey("signalpolicy.id", ondelete="RESTRICT"),
                    nullable=True,
                ),
            )


def drop_tables_from_older_release() -> None:
    """Drop the alert tables an older release created on starting before this was downgraded.

    Its startup makes them empty. If they hold rows, that release has stored alerts the
    renamed tables lack, and they need merging by hand before the downgrade can run.
    """
    conn = op.get_bind()
    present = [name for name in ("alert", "alertpolicy") if has_table(name)]
    for table_name in present:
        table = sa.table(table_name, sa.column("id"))
        if conn.execute(sa.select(table.c.id).limit(1)).first() is not None:
            raise RuntimeError(
                f"Cannot downgrade: {table_name} holds rows written by an older release. "
                "Merge them into signal and signalpolicy by hand, then drop alert and alertpolicy."
            )
    # alert refers to alertpolicy, so it goes first.
    for table_name in present:
        op.drop_table(table_name)


def upgrade() -> None:
    if not has_table("alertpolicy"):
        return

    # create_all runs before Alembic. Remove only empty tables it created under
    # the new names, then rename the originals so IDs and references survive.
    conn = op.get_bind()
    for table_name in ("signal", "signalpolicy"):
        if has_table(table_name):
            table = sa.table(table_name, sa.column("id"))
            if conn.execute(sa.select(table.c.id).limit(1)).first() is not None:
                # Failing here would stop startup. Both sets of rows are kept; the old ones need merging by hand.
                logger.warning(
                    f"Not renaming the alert tables: {table_name} already contains data. "
                    "The rows in alert and alertpolicy, and the alert_policy_id links, are kept but not used."
                )
                add_policy_columns()
                return
    for table_name in ("prediction", "predictionsetup"):
        constraint = foreign_key_name(table_name, "signalpolicy")
        if constraint is not None:
            op.drop_constraint(constraint, table_name, type_="foreignkey")
    if has_table("signal"):
        op.drop_table("signal")
    if has_table("signalpolicy"):
        op.drop_table("signalpolicy")

    op.rename_table("alertpolicy", "signalpolicy")
    op.rename_table("alert", "signal")
    for table_name in ("prediction", "predictionsetup", "signal"):
        rename_column(table_name, "alert_policy_id", "signal_policy_id")
    rename_column("signalpolicy", "no_alert_output_code", "no_signal_output_code")
    rename_column("signal", "approved", "release_status")
    rename_column("signal", "approved_by", "reviewed_by")
    rename_column("signal", "approved_at", "reviewed_at")
    rename_levels("signalpolicy", "exceedance_threshold", "alarm_threshold")
    op.execute(
        "UPDATE signal SET release_status = CASE release_status "
        "WHEN 'approved' THEN 'released' WHEN 'declined' THEN 'withheld' ELSE release_status END"
    )
    rename_signal_indexes("alert", "signal", "alert_policy_id", "signal_policy_id", "approved", "release_status")


def downgrade() -> None:
    if has_column("prediction", "alert_policy_id"):
        # The upgrade skipped the rename, so the old tables are still in place.
        return
    drop_tables_from_older_release()
    rename_levels("signalpolicy", "alarm_threshold", "exceedance_threshold")
    op.execute(
        "UPDATE signal SET release_status = CASE release_status "
        "WHEN 'released' THEN 'approved' WHEN 'withheld' THEN 'declined' ELSE release_status END"
    )
    op.rename_table("signal", "alert")
    op.rename_table("signalpolicy", "alertpolicy")
    for table_name in ("prediction", "predictionsetup", "alert"):
        rename_column(table_name, "signal_policy_id", "alert_policy_id")
    rename_column("alertpolicy", "no_signal_output_code", "no_alert_output_code")
    rename_column("alert", "release_status", "approved")
    rename_column("alert", "reviewed_by", "approved_by")
    rename_column("alert", "reviewed_at", "approved_at")
    rename_signal_indexes("signal", "alert", "signal_policy_id", "alert_policy_id", "release_status", "approved")

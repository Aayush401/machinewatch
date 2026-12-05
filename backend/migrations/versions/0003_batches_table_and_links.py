"""Add batches table, batch_id/row_number/run_label on predictions, and batch.create audit action.

Revision ID: 0003_batches_table_and_links
Revises: 0002_auth_users_and_audit_log
Create Date: 2026-12-05
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0003_batches_table_and_links"
down_revision = "0002_auth_users_and_audit_log"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "batches",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("filename", sa.String(length=100), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("model_version_id", sa.Integer(), nullable=False),
        sa.Column("total_rows", sa.Integer(), nullable=False),
        sa.Column("scored_rows", sa.Integer(), nullable=False),
        sa.Column("invalid_rows", sa.Integer(), nullable=False),
        sa.Column("alert_count", sa.Integer(), nullable=False),
        sa.Column(
            "errors_json",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "total_rows >= 0 AND scored_rows >= 0 AND invalid_rows >= 0 AND alert_count >= 0",
            name="ck_batches_counts_non_negative",
        ),
        sa.CheckConstraint(
            "scored_rows + invalid_rows = total_rows",
            name="ck_batches_counts_sum_valid",
        ),
        sa.ForeignKeyConstraint(
            ["model_version_id"],
            ["model_versions.id"],
            name="fk_batches_model_version_id_model_versions",
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name="fk_batches_user_id_users",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_batches"),
    )
    op.create_index(
        "ix_batches_user_created_desc",
        "batches",
        ["user_id", sa.text("created_at DESC")],
        unique=False,
    )

    op.add_column("predictions", sa.Column("batch_id", sa.Uuid(), nullable=True))
    op.add_column("predictions", sa.Column("row_number", sa.Integer(), nullable=True))
    op.add_column("predictions", sa.Column("run_label", sa.String(length=64), nullable=True))
    op.create_foreign_key(
        "fk_predictions_batch_id_batches",
        "predictions",
        "batches",
        ["batch_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.create_index(
        "ix_predictions_batch_row",
        "predictions",
        ["batch_id", "row_number"],
        unique=False,
    )

    op.drop_constraint("ck_audit_log_action_valid", "audit_log", type_="check")
    op.create_check_constraint(
        "ck_audit_log_action_valid",
        "audit_log",
        "action IN ('user.register', 'auth.login.success', 'auth.login.failure', 'prediction.create', 'batch.create')",
    )


def downgrade() -> None:
    op.execute(sa.text("DELETE FROM audit_log WHERE action = 'batch.create'"))
    op.drop_constraint("ck_audit_log_action_valid", "audit_log", type_="check")
    op.create_check_constraint(
        "ck_audit_log_action_valid",
        "audit_log",
        "action IN ('user.register', 'auth.login.success', 'auth.login.failure', 'prediction.create')",
    )

    op.drop_index("ix_predictions_batch_row", table_name="predictions")
    op.drop_constraint("fk_predictions_batch_id_batches", "predictions", type_="foreignkey")
    op.drop_column("predictions", "run_label")
    op.drop_column("predictions", "row_number")
    op.drop_column("predictions", "batch_id")

    op.drop_index("ix_batches_user_created_desc", table_name="batches")
    op.drop_table("batches")

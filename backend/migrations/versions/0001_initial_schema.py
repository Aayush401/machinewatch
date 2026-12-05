"""Initial schema: model_versions, machines, and predictions.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-05
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "model_versions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("version", sa.String(length=64), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("metrics_json", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("thresholds_json", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "is_active",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name="pk_model_versions"),
        sa.UniqueConstraint("version", name="uq_model_versions_version"),
    )

    op.create_table(
        "machines",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("name", sa.String(length=64), nullable=False),
        sa.Column("machine_type", sa.String(length=1), nullable=False),
        sa.Column(
            "is_demo",
            sa.Boolean(),
            server_default=sa.text("true"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "machine_type IN ('L', 'M', 'H')",
            name="ck_machines_machine_type_valid",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_machines"),
        sa.UniqueConstraint("name", name="uq_machines_name"),
    )

    op.create_table(
        "predictions",
        sa.Column(
            "id",
            sa.Uuid(),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("model_version_id", sa.Integer(), nullable=False),
        sa.Column("machine_id", sa.Integer(), nullable=True),
        sa.Column("type", sa.String(length=1), nullable=False),
        sa.Column("air_temperature_k", sa.Float(), nullable=False),
        sa.Column("process_temperature_k", sa.Float(), nullable=False),
        sa.Column("rotational_speed_rpm", sa.Float(), nullable=False),
        sa.Column("torque_nm", sa.Float(), nullable=False),
        sa.Column("tool_wear_min", sa.Float(), nullable=False),
        sa.Column("failure_probability", sa.Float(), nullable=False),
        sa.Column("alert", sa.Boolean(), nullable=False),
        sa.Column("risk_band", sa.String(length=16), nullable=False),
        sa.Column("threshold_used", sa.Float(), nullable=False),
        sa.Column(
            "warnings",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.CheckConstraint("type IN ('L', 'M', 'H')", name="ck_predictions_type_valid"),
        sa.CheckConstraint(
            "air_temperature_k >= 250.0 AND air_temperature_k <= 350.0",
            name="ck_predictions_air_temp_range",
        ),
        sa.CheckConstraint(
            "process_temperature_k >= 250.0 AND process_temperature_k <= 370.0",
            name="ck_predictions_process_temp_range",
        ),
        sa.CheckConstraint(
            "process_temperature_k >= air_temperature_k - 5.0",
            name="ck_predictions_process_above_air_minus_5",
        ),
        sa.CheckConstraint(
            "rotational_speed_rpm >= 0.0 AND rotational_speed_rpm <= 10000.0",
            name="ck_predictions_rpm_range",
        ),
        sa.CheckConstraint(
            "torque_nm >= 0.0 AND torque_nm <= 200.0",
            name="ck_predictions_torque_range",
        ),
        sa.CheckConstraint(
            "tool_wear_min >= 0.0 AND tool_wear_min <= 1000.0",
            name="ck_predictions_tool_wear_range",
        ),
        sa.CheckConstraint(
            "failure_probability >= 0.0 AND failure_probability <= 1.0",
            name="ck_predictions_prob_range",
        ),
        sa.CheckConstraint(
            "risk_band IN ('low', 'medium', 'high')",
            name="ck_predictions_risk_band_valid",
        ),
        sa.ForeignKeyConstraint(
            ["machine_id"],
            ["machines.id"],
            name="fk_predictions_machine_id_machines",
        ),
        sa.ForeignKeyConstraint(
            ["model_version_id"],
            ["model_versions.id"],
            name="fk_predictions_model_version_id_model_versions",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_predictions"),
    )

    op.create_index(
        "ix_predictions_created_at_desc",
        "predictions",
        [sa.text("created_at DESC")],
        unique=False,
    )
    op.create_index(
        "ix_predictions_machine_created_desc",
        "predictions",
        ["machine_id", sa.text("created_at DESC")],
        unique=False,
    )
    op.create_index(
        "ix_predictions_alert_true",
        "predictions",
        ["alert"],
        unique=False,
        postgresql_where=sa.text("alert IS TRUE"),
    )


def downgrade() -> None:
    op.drop_index("ix_predictions_alert_true", table_name="predictions")
    op.drop_index("ix_predictions_machine_created_desc", table_name="predictions")
    op.drop_index("ix_predictions_created_at_desc", table_name="predictions")
    op.drop_table("predictions")
    op.drop_table("machines")
    op.drop_table("model_versions")

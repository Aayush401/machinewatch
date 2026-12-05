"""SQLAlchemy 2 ORM models with explicit constraint naming convention."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Identity,
    Index,
    Integer,
    MetaData,
    String,
    Text,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

NAMING_CONVENTION: dict[str, str] = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    """Base declarative class carrying consistent Alembic/Postgres constraint naming."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class User(Base):
    """Registered user account (username + Argon2id hash, no email)."""

    __tablename__ = "users"
    __table_args__ = (
        CheckConstraint("username ~ '^[a-z0-9_.-]{3,32}$'", name="username_format"),
        CheckConstraint("role IN ('user', 'admin')", name="role_valid"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    username: Mapped[str] = mapped_column(String(32), unique=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    role: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
        default="user",
        server_default=text("'user'"),
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default=text("true"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    last_login_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    predictions: Mapped[list[Prediction]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
    )
    batches: Mapped[list[Batch]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
    )
    audit_entries: Mapped[list[AuditLog]] = relationship(back_populates="user")


class AuditLog(Base):
    """Security and activity audit trail scoped to users and actions."""

    __tablename__ = "audit_log"
    __table_args__ = (
        CheckConstraint(
            "action IN ('user.register', 'auth.login.success', 'auth.login.failure', 'prediction.create', 'batch.create')",
            name="action_valid",
        ),
        Index("ix_audit_log_user_created_desc", "user_id", text("created_at DESC")),
        Index("ix_audit_log_action_created_desc", "action", text("created_at DESC")),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    action: Mapped[str] = mapped_column(String(40), nullable=False)
    entity_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    entity_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    details: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    user: Mapped[User | None] = relationship(back_populates="audit_entries")


class ModelVersion(Base):
    """Registered ML model artifact version and frozen evaluation metadata."""

    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    version: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    thresholds_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    predictions: Mapped[list[Prediction]] = relationship(back_populates="model_version_rel")
    batches: Mapped[list[Batch]] = relationship(back_populates="model_version_rel")


class Machine(Base):
    """Monitored machine asset metadata (demo fleet seeded with is_demo=true)."""

    __tablename__ = "machines"
    __table_args__ = (
        CheckConstraint("machine_type IN ('L', 'M', 'H')", name="machine_type_valid"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    machine_type: Mapped[str] = mapped_column(String(1), nullable=False)
    is_demo: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default=text("true"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    predictions: Mapped[list[Prediction]] = relationship(back_populates="machine")


class Batch(Base):
    """User-owned batch CSV upload summary and capped row validation errors."""

    __tablename__ = "batches"
    __table_args__ = (
        CheckConstraint(
            "total_rows >= 0 AND scored_rows >= 0 AND invalid_rows >= 0 AND alert_count >= 0",
            name="counts_non_negative",
        ),
        CheckConstraint("scored_rows + invalid_rows = total_rows", name="counts_sum_valid"),
        Index("ix_batches_user_created_desc", "user_id", text("created_at DESC")),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    filename: Mapped[str] = mapped_column(String(100), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    model_version_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("model_versions.id"),
        nullable=False,
    )
    total_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    scored_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    invalid_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    alert_count: Mapped[int] = mapped_column(Integer, nullable=False)
    errors_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
        server_default=text("'[]'::jsonb"),
    )

    user: Mapped[User] = relationship(back_populates="batches")
    model_version_rel: Mapped[ModelVersion] = relationship(back_populates="batches")
    predictions: Mapped[list[Prediction]] = relationship(
        back_populates="batch",
        cascade="all, delete-orphan",
    )


class Prediction(Base):
    """Stored single-run or batch-row telemetry inputs and model prediction outputs."""

    __tablename__ = "predictions"
    __table_args__ = (
        CheckConstraint("type IN ('L', 'M', 'H')", name="type_valid"),
        CheckConstraint(
            "air_temperature_k >= 250.0 AND air_temperature_k <= 350.0",
            name="air_temp_range",
        ),
        CheckConstraint(
            "process_temperature_k >= 250.0 AND process_temperature_k <= 370.0",
            name="process_temp_range",
        ),
        CheckConstraint(
            "process_temperature_k >= air_temperature_k - 5.0",
            name="process_above_air_minus_5",
        ),
        CheckConstraint(
            "rotational_speed_rpm >= 0.0 AND rotational_speed_rpm <= 10000.0",
            name="rpm_range",
        ),
        CheckConstraint(
            "torque_nm >= 0.0 AND torque_nm <= 200.0",
            name="torque_range",
        ),
        CheckConstraint(
            "tool_wear_min >= 0.0 AND tool_wear_min <= 1000.0",
            name="tool_wear_range",
        ),
        CheckConstraint(
            "failure_probability >= 0.0 AND failure_probability <= 1.0",
            name="prob_range",
        ),
        CheckConstraint(
            "risk_band IN ('low', 'medium', 'high')",
            name="risk_band_valid",
        ),
        Index("ix_predictions_created_at_desc", text("created_at DESC")),
        Index("ix_predictions_machine_created_desc", "machine_id", text("created_at DESC")),
        Index("ix_predictions_user_created_desc", "user_id", text("created_at DESC")),
        Index("ix_predictions_batch_row", "batch_id", "row_number"),
        Index(
            "ix_predictions_alert_true",
            "alert",
            postgresql_where=text("alert IS TRUE"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    model_version_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("model_versions.id"),
        nullable=False,
    )
    machine_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("machines.id"),
        nullable=True,
    )
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=True,
    )
    batch_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("batches.id", ondelete="CASCADE"),
        nullable=True,
    )
    row_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    run_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    type: Mapped[str] = mapped_column(String(1), nullable=False)
    air_temperature_k: Mapped[float] = mapped_column(Float, nullable=False)
    process_temperature_k: Mapped[float] = mapped_column(Float, nullable=False)
    rotational_speed_rpm: Mapped[float] = mapped_column(Float, nullable=False)
    torque_nm: Mapped[float] = mapped_column(Float, nullable=False)
    tool_wear_min: Mapped[float] = mapped_column(Float, nullable=False)
    failure_probability: Mapped[float] = mapped_column(Float, nullable=False)
    alert: Mapped[bool] = mapped_column(Boolean, nullable=False)
    risk_band: Mapped[str] = mapped_column(String(16), nullable=False)
    threshold_used: Mapped[float] = mapped_column(Float, nullable=False)
    warnings: Mapped[dict[str, str]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )

    model_version_rel: Mapped[ModelVersion] = relationship(back_populates="predictions")
    machine: Mapped[Machine | None] = relationship(back_populates="predictions")
    user: Mapped[User | None] = relationship(back_populates="predictions")
    batch: Mapped[Batch | None] = relationship(back_populates="predictions")

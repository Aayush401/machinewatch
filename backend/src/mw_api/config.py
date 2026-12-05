"""Environment-driven settings and database URL normalization for MachineWatch API."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

MIN_JWT_SECRET_BYTES = 32


def normalize_database_url(url: str) -> str:
    """Normalize postgres:// or postgresql:// URLs to postgresql+psycopg://."""
    stripped = url.strip()
    if stripped.startswith("postgres://"):
        return "postgresql+psycopg://" + stripped[len("postgres://") :]
    if stripped.startswith("postgresql://"):
        return "postgresql+psycopg://" + stripped[len("postgresql://") :]
    return stripped


class Settings(BaseSettings):
    """Application settings loaded from environment variables (and optional .env)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    database_url: str | None = Field(default=None, alias="DATABASE_URL", repr=False)
    test_database_url: str | None = Field(default=None, alias="TEST_DATABASE_URL", repr=False)
    jwt_secret: str | None = Field(default=None, alias="JWT_SECRET", repr=False)
    access_token_minutes: int = Field(default=30, ge=1, le=1440, alias="ACCESS_TOKEN_MINUTES")
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
        alias="CORS_ORIGINS",
    )
    rate_limit: str = Field(default="60/minute", alias="RATE_LIMIT")
    predict_rate_limit: str = Field(default="30/minute", alias="PREDICT_RATE_LIMIT")
    simulate_rate_limit: str = Field(default="120/minute", alias="SIMULATE_RATE_LIMIT")
    register_rate_limit: str = Field(default="5/hour", alias="REGISTER_RATE_LIMIT")
    login_rate_limit: str = Field(default="10/minute", alias="LOGIN_RATE_LIMIT")
    batch_rate_limit: str = Field(default="10/hour", alias="BATCH_RATE_LIMIT")
    rate_limit_disabled_for_bench: bool = Field(
        default=False,
        alias="RATE_LIMIT_DISABLED_FOR_BENCH",
    )
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    db_connect_timeout: int = Field(default=10, ge=1, alias="DB_CONNECT_TIMEOUT")
    db_retry_attempts: int = Field(default=3, ge=1, alias="DB_RETRY_ATTEMPTS")
    model_path: Path = Field(default=Path("ml/artifacts/model.joblib"), alias="MODEL_PATH")
    manifest_path: Path = Field(
        default=Path("ml/artifacts/model_manifest.json"),
        alias="MANIFEST_PATH",
    )
    reference_stats_path: Path = Field(
        default=Path("ml/artifacts/reference_stats.json"),
        alias="REFERENCE_STATS_PATH",
    )

    def require_jwt_secret(self) -> str:
        """Return JWT_SECRET or raise if missing or shorter than 32 bytes."""
        secret = self.jwt_secret
        if not secret or len(secret.encode("utf-8")) < MIN_JWT_SECRET_BYTES:
            raise RuntimeError("JWT_SECRET must be set and at least 32 bytes.")
        return secret

    def get_normalized_database_url(self) -> str | None:
        """Return normalized SQLAlchemy psycopg v3 URL if DATABASE_URL is configured."""
        if not self.database_url:
            return None
        return normalize_database_url(self.database_url)

    def get_cors_origins(self) -> list[str]:
        """Parse CORS_ORIGINS from comma-separated string or JSON list."""
        raw = self.cors_origins.strip()
        if not raw:
            return []
        if raw.startswith("["):
            parsed = json.loads(raw)
            return [str(item).strip() for item in parsed if str(item).strip()]
        return [item.strip() for item in raw.split(",") if item.strip()]

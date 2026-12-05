"""Synchronous SQLAlchemy 2 engine, session factory, and Neon cold-start retry helper."""

from __future__ import annotations

import time
from collections.abc import Generator

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from mw_api.config import normalize_database_url

DEFAULT_POOL_SIZE = 2
DEFAULT_MAX_OVERFLOW = 2
DEFAULT_CONNECT_TIMEOUT = 10
DEFAULT_CONNECT_ATTEMPTS = 3
DEFAULT_BACKOFF_SECONDS = 0.5


def create_db_engine(
    database_url: str,
    *,
    connect_timeout: int = DEFAULT_CONNECT_TIMEOUT,
) -> Engine:
    """Create a synchronous SQLAlchemy engine tuned for serverless Postgres (Neon)."""
    normalized = normalize_database_url(database_url)
    return create_engine(
        normalized,
        pool_pre_ping=True,
        pool_size=DEFAULT_POOL_SIZE,
        max_overflow=DEFAULT_MAX_OVERFLOW,
        connect_args={"connect_timeout": connect_timeout},
    )


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a SQLAlchemy session factory bound to ``engine``."""
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def connect_with_retry(
    engine: Engine,
    *,
    max_attempts: int = DEFAULT_CONNECT_ATTEMPTS,
    base_delay_s: float = DEFAULT_BACKOFF_SECONDS,
) -> None:
    """Verify DB connectivity with short exponential backoff for Neon scale-to-zero cold starts."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return
        except SQLAlchemyError as exc:
            last_exc = exc
            if attempt < max_attempts:
                time.sleep(base_delay_s * (2 ** (attempt - 1)))
    assert last_exc is not None
    raise last_exc


def session_scope(factory: sessionmaker[Session]) -> Generator[Session, None, None]:
    """Yield a transactional SQLAlchemy Session and ensure cleanup."""
    session = factory()
    try:
        yield session
    finally:
        session.close()

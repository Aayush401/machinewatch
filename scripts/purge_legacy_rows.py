"""Delete legacy unowned prediction rows (user_id IS NULL). Dry-run by default."""

from __future__ import annotations

import argparse

from sqlalchemy import delete, func, select

from mw_api.config import Settings
from mw_api.db import connect_with_retry, create_db_engine, create_session_factory
from mw_api.models import Prediction


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for legacy row purge."""
    parser = argparse.ArgumentParser(
        description="Delete predictions with user_id IS NULL (dry-run unless --yes is passed).",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Actually execute the DELETE instead of running in dry-run mode.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Inspect or delete legacy prediction rows lacking user_id ownership."""
    args = build_parser().parse_args(argv)
    settings = Settings()
    db_url = settings.get_normalized_database_url()
    if not db_url:
        raise RuntimeError("DATABASE_URL must be set in the environment or .env.")

    engine = create_db_engine(db_url)
    try:
        connect_with_retry(engine, max_attempts=settings.db_retry_attempts)
        session_factory = create_session_factory(engine)
        with session_factory() as session:
            legacy_count = int(
                session.scalar(
                    select(func.count())
                    .select_from(Prediction)
                    .where(Prediction.user_id.is_(None))
                )
                or 0
            )
            if not args.yes:
                print(
                    f"[DRY-RUN] Found {legacy_count} legacy prediction row(s) with user_id IS NULL. "
                    "Pass --yes to delete them."
                )
                return 0

            result = session.execute(delete(Prediction).where(Prediction.user_id.is_(None)))
            session.commit()
            print(f"Deleted {result.rowcount or 0} legacy prediction row(s) with user_id IS NULL.")
    finally:
        engine.dispose()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Thin CLI wrapper for idempotent database seeding."""

from __future__ import annotations

import argparse
from pathlib import Path

from mw_api.config import Settings
from mw_api.db import connect_with_retry, create_db_engine, create_session_factory
from mw_api.seeding import DEFAULT_MANIFEST_PATH, seed_database


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Idempotently seed model_versions and 5 simulated demo machines (DEMO-001..005).",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help=f"Path to model_manifest.json (default: {DEFAULT_MANIFEST_PATH}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for database seeding."""
    args = build_parser().parse_args(argv)
    settings = Settings()
    db_url = settings.get_normalized_database_url()
    if not db_url:
        raise RuntimeError("DATABASE_URL must be set in the environment or .env to seed.")

    engine = create_db_engine(db_url)
    try:
        connect_with_retry(engine)
        session_factory = create_session_factory(engine)
        with session_factory() as session:
            summary = seed_database(session, manifest_path=args.manifest_path)
    finally:
        engine.dispose()

    print(
        f"Seeded model_version={summary['model_version']} ({summary['model_action']}), "
        f"inserted {summary['machines_inserted']} demo machine(s) "
        f"(fleet rows DEMO-001..DEMO-005 are simulated demo data with is_demo=true)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

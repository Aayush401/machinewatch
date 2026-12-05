"""Idempotent seeding helpers and CLI entrypoint for model_versions and demo machines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from mw_api.config import Settings
from mw_api.db import connect_with_retry, create_db_engine, create_session_factory
from mw_api.models import Machine, ModelVersion

DEFAULT_MANIFEST_PATH = Path("ml/artifacts/model_manifest.json")
DEMO_MACHINES: tuple[tuple[str, str], ...] = (
    ("DEMO-001", "L"),
    ("DEMO-002", "L"),
    ("DEMO-003", "M"),
    ("DEMO-004", "H"),
    ("DEMO-005", "L"),
)


def seed_database(
    session: Session,
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> dict[str, int | str]:
    """Idempotently seed active model_versions row and DEMO-001..005 machines."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Model manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    version_name = str(manifest["model_version"])

    session.execute(
        update(ModelVersion)
        .where(ModelVersion.version != version_name, ModelVersion.is_active.is_(True))
        .values(is_active=False)
    )

    existing_model = session.scalar(
        select(ModelVersion).where(ModelVersion.version == version_name)
    )
    if existing_model is None:
        session.add(
            ModelVersion(
                version=version_name,
                sha256=str(manifest["sha256"]),
                metrics_json=dict(manifest["test_metrics"]),
                thresholds_json=dict(manifest["thresholds"]),
                is_active=True,
            )
        )
        model_action = "inserted"
    else:
        existing_model.sha256 = str(manifest["sha256"])
        existing_model.metrics_json = dict(manifest["test_metrics"])
        existing_model.thresholds_json = dict(manifest["thresholds"])
        existing_model.is_active = True
        model_action = "verified"

    existing_names = set(session.scalars(select(Machine.name)).all())
    machines_inserted = 0
    for name, m_type in DEMO_MACHINES:
        if name not in existing_names:
            session.add(Machine(name=name, machine_type=m_type, is_demo=True))
            machines_inserted += 1

    session.commit()
    return {
        "model_version": version_name,
        "model_action": model_action,
        "machines_inserted": machines_inserted,
        "total_demo_machines": len(DEMO_MACHINES),
    }


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for database seeding."""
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
    """CLI entrypoint for database seeding (`python -m mw_api.seeding`)."""
    args = build_parser().parse_args(argv)
    settings = Settings()
    db_url = settings.get_normalized_database_url()
    if not db_url:
        raise RuntimeError("DATABASE_URL must be set in the environment or .env to seed.")

    engine = create_db_engine(db_url)
    try:
        connect_with_retry(engine, max_attempts=settings.db_retry_attempts)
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

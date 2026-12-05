from __future__ import annotations

import logging
import math
import os
import uuid
from collections.abc import Generator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import Engine, select, text
from sqlalchemy.exc import IntegrityError

from mw_api.config import Settings, normalize_database_url
from mw_api.db import connect_with_retry, create_db_engine, create_session_factory
from mw_api.main import create_app
from mw_api.models import Machine, ModelVersion, Prediction
from mw_api.security import create_access_token
from mw_api.seeding import seed_database

pytestmark = pytest.mark.db
TEST_JWT_SECRET = "db-integration-test-jwt-secret-at-least-32-bytes"


def _get_test_db_url() -> str:
    settings = Settings()
    raw_test_url = (
        os.environ["TEST_DATABASE_URL"].strip()
        if "TEST_DATABASE_URL" in os.environ
        else settings.test_database_url
    )
    if not raw_test_url:
        pytest.skip("TEST_DATABASE_URL is not set; skipping database integration tests.")

    normalized_test = normalize_database_url(raw_test_url)
    prod_url = settings.get_normalized_database_url()
    if prod_url and normalized_test == prod_url:
        raise RuntimeError(
            "Safety guard: refusing to run DB tests because TEST_DATABASE_URL equals DATABASE_URL."
        )
    return normalized_test


def _make_alembic_config(db_url: str) -> Config:
    cfg = Config(str(Path("backend/alembic.ini")))
    cfg.set_main_option("sqlalchemy.url", db_url)
    return cfg


@pytest.fixture(scope="module")
def test_db_url() -> str:
    return _get_test_db_url()


@pytest.fixture(scope="module")
def db_engine(test_db_url: str) -> Generator[Engine, None, None]:
    cfg = _make_alembic_config(test_db_url)
    command.upgrade(cfg, "head")
    engine = create_db_engine(test_db_url)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture()
def clean_db(db_engine: Engine) -> Generator[Engine, None, None]:
    connect_with_retry(db_engine, max_attempts=3)
    with db_engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE TABLE batches, audit_log, predictions, machines, model_versions, users RESTART IDENTITY CASCADE"
            )
        )
    yield db_engine
    with db_engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE TABLE batches, audit_log, predictions, machines, model_versions, users RESTART IDENTITY CASCADE"
            )
        )


@pytest.fixture()
def seeded_app_client(clean_db: Engine, test_db_url: str) -> Generator[TestClient, None, None]:
    session_factory = create_session_factory(clean_db)
    with session_factory() as session:
        seed_database(session)

    app = create_app(Settings(database_url=test_db_url, jwt_secret=TEST_JWT_SECRET, _env_file=None))
    with TestClient(app) as client:
        yield client


def _sample_run(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "type": "L",
        "air_temperature_k": 298.1,
        "process_temperature_k": 308.6,
        "rotational_speed_rpm": 1551.0,
        "torque_nm": 42.8,
        "tool_wear_min": 20.0,
    }
    payload.update(overrides)
    return payload


def _auth_header(client: TestClient, username: str = "tester_one") -> dict[str, str]:
    reg = client.post(
        "/api/v1/auth/register",
        json={"username": username, "password": "correct-horse-passphrase"},
    )
    assert reg.status_code == 201
    token = reg.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_alembic_downgrade_upgrade_round_trip(test_db_url: str, db_engine: Engine) -> None:
    connect_with_retry(db_engine, max_attempts=3)
    cfg = _make_alembic_config(test_db_url)
    command.downgrade(cfg, "0001_initial_schema")
    connect_with_retry(db_engine, max_attempts=3)
    with db_engine.connect() as conn:
        tables_v1 = {
            row[0]
            for row in conn.execute(
                text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
            ).all()
        }
    assert {"model_versions", "machines", "predictions"}.issubset(tables_v1)
    assert "users" not in tables_v1
    assert "audit_log" not in tables_v1

    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")

    with db_engine.connect() as conn:
        tables = {
            row[0]
            for row in conn.execute(
                text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
            ).all()
        }
        pred_cols = {
            row[0]
            for row in conn.execute(
                text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = 'public' AND table_name = 'predictions'"
                )
            ).all()
        }
    assert {"model_versions", "machines", "predictions", "users", "audit_log", "batches"}.issubset(
        tables
    )
    assert "user_id" in pred_cols
    assert "batch_id" in pred_cols
    assert "row_number" in pred_cols
    assert "run_label" in pred_cols


def test_alembic_keeps_mw_api_logger_enabled(test_db_url: str, db_engine: Engine) -> None:
    _ = db_engine
    create_app(Settings(database_url=None, jwt_secret=TEST_JWT_SECRET, _env_file=None))
    mw_api_logger = logging.getLogger("mw_api")
    mw_http_logger = logging.getLogger("mw_api.http")
    mw_inf_logger = logging.getLogger("mw_ml.inference")

    assert mw_api_logger.disabled is False
    cfg = _make_alembic_config(test_db_url)
    command.upgrade(cfg, "head")

    assert mw_api_logger.disabled is False
    assert mw_http_logger.disabled is False
    assert mw_inf_logger.disabled is False


def test_db_constraints_enforce_integrity(clean_db: Engine) -> None:
    session_factory = create_session_factory(clean_db)
    with session_factory() as session:
        summary1 = seed_database(session)
        summary2 = seed_database(session)
        assert summary1["machines_inserted"] == 5
        assert summary2["machines_inserted"] == 0

        active_model = session.scalar(select(ModelVersion).where(ModelVersion.is_active.is_(True)))
        assert active_model is not None

        session.add(Machine(name="DEMO-001", machine_type="L", is_demo=True))
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()

        session.add(Machine(name="BAD-TYPE", machine_type="X", is_demo=True))
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()

        session.add(
            Prediction(
                model_version_id=active_model.id,
                machine_id=None,
                type="L",
                air_temperature_k=298.1,
                process_temperature_k=308.6,
                rotational_speed_rpm=1551.0,
                torque_nm=42.8,
                tool_wear_min=20.0,
                failure_probability=1.25,
                alert=True,
                risk_band="high",
                threshold_used=0.33,
                warnings={},
            )
        )
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()

        session.add(
            Prediction(
                model_version_id=active_model.id,
                machine_id=None,
                type="Z",
                air_temperature_k=298.1,
                process_temperature_k=308.6,
                rotational_speed_rpm=1551.0,
                torque_nm=42.8,
                tool_wear_min=20.0,
                failure_probability=0.1,
                alert=False,
                risk_band="low",
                threshold_used=0.33,
                warnings={},
            )
        )
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()


def test_api_ready_machines_predict_and_filters(
    seeded_app_client: TestClient,
    clean_db: Engine,
) -> None:
    ready_resp = seeded_app_client.get("/ready")
    assert ready_resp.status_code == 200
    assert ready_resp.json()["status"] == "ready"
    assert ready_resp.json()["model_version"] == "lgbm-physics-v1"

    machines_resp = seeded_app_client.get("/api/v1/machines")
    assert machines_resp.status_code == 200
    machines_data = machines_resp.json()
    assert machines_data["total"] == 5
    assert [m["name"] for m in machines_data["items"]] == [
        "DEMO-001",
        "DEMO-002",
        "DEMO-003",
        "DEMO-004",
        "DEMO-005",
    ]
    assert all(m["is_demo"] is True for m in machines_data["items"])

    headers = _auth_header(seeded_app_client)

    bad_resp = seeded_app_client.post(
        "/api/v1/predict",
        json=_sample_run(torque_nm=999.0),
        headers=headers,
    )
    assert bad_resp.status_code == 422
    assert bad_resp.json()["error"]["code"] == "validation_error"

    missing_machine = seeded_app_client.post(
        "/api/v1/predict",
        json=_sample_run(machine_id=99999),
        headers=headers,
    )
    assert missing_machine.status_code == 404
    assert missing_machine.json()["error"]["code"] == "not_found"

    low_resp = seeded_app_client.post(
        "/api/v1/predict",
        json=_sample_run(machine_id=1),
        headers=headers,
    )
    assert low_resp.status_code == 200
    low_data = low_resp.json()
    assert low_data["alert"] is False
    assert low_data["risk_band"] == "low"
    assert low_data["derived_features"]["power_w"] == pytest.approx(
        42.8 * 1551.0 * (2.0 * math.pi / 60.0)
    )

    sim_resp = seeded_app_client.post("/api/v1/simulate", json=_sample_run())
    assert sim_resp.status_code == 200
    assert sim_resp.json()["derived_features"]["temp_diff_k"] == pytest.approx(308.6 - 298.1)

    high_resp = seeded_app_client.post(
        "/api/v1/predict",
        json=_sample_run(
            machine_id=2,
            air_temperature_k=301.5,
            process_temperature_k=311.0,
            rotational_speed_rpm=1280.0,
            torque_nm=72.0,
            tool_wear_min=210.0,
        ),
        headers=headers,
    )
    assert high_resp.status_code == 200
    high_data = high_resp.json()
    assert high_data["alert"] is True
    assert high_data["risk_band"] == "high"

    session_factory = create_session_factory(clean_db)
    with session_factory() as session:
        stored_count = len(session.scalars(select(Prediction)).all())
    assert stored_count == 2

    page1 = seeded_app_client.get("/api/v1/predictions?limit=1&offset=0", headers=headers)
    assert page1.status_code == 200
    p1 = page1.json()
    assert p1["total"] == 2
    assert len(p1["items"]) == 1
    assert p1["items"][0]["id"] == high_data["id"]

    alerts_only = seeded_app_client.get(
        "/api/v1/predictions?alert=true&risk_band=high&machine_id=2",
        headers=headers,
    )
    assert alerts_only.status_code == 200
    a_data = alerts_only.json()
    assert a_data["total"] == 1
    assert a_data["items"][0]["id"] == high_data["id"]

    over_limit = seeded_app_client.get("/api/v1/predictions?limit=101", headers=headers)
    assert over_limit.status_code == 422


def test_api_predict_rate_limit_and_db_down_503(clean_db: Engine, test_db_url: str) -> None:
    session_factory = create_session_factory(clean_db)
    with session_factory() as session:
        seed_database(session)

    limited_app = create_app(
        Settings(
            database_url=test_db_url,
            jwt_secret=TEST_JWT_SECRET,
            predict_rate_limit="2/minute",
            rate_limit="60/minute",
            _env_file=None,
        )
    )
    with TestClient(limited_app) as client:
        headers = _auth_header(client, username="ratelimit_user")
        assert client.post("/api/v1/predict", json=_sample_run(), headers=headers).status_code == 200
        assert client.post("/api/v1/predict", json=_sample_run(), headers=headers).status_code == 200
        blocked = client.post("/api/v1/predict", json=_sample_run(), headers=headers)
        assert blocked.status_code == 429
        assert blocked.json()["error"]["code"] == "rate_limit_exceeded"

    bad_db_app = create_app(
        Settings(
            database_url="postgresql+psycopg://postgres:postgres@127.0.0.1:59999/bad_db",
            jwt_secret=TEST_JWT_SECRET,
            db_connect_timeout=1,
            db_retry_attempts=2,
            _env_file=None,
        )
    )
    token, _ = create_access_token(uuid.uuid4(), TEST_JWT_SECRET, 30)
    with TestClient(bad_db_app) as bad_client:
        assert bad_client.get("/ready").status_code == 503
        pred_503 = bad_client.post(
            "/api/v1/predict",
            json=_sample_run(),
            headers={"Authorization": f"Bearer {token}"},
        )
        assert pred_503.status_code == 503
        assert pred_503.json()["error"]["code"] in {"service_unavailable", "database_unavailable"}

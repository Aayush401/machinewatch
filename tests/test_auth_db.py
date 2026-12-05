from __future__ import annotations

import io
import logging
import os
import uuid
from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import jwt
import pytest
from alembic import command
from alembic.config import Config
from argon2 import PasswordHasher, Type
from fastapi.testclient import TestClient
from sqlalchemy import Engine, select, text

from mw_api.config import Settings, normalize_database_url
from mw_api.db import connect_with_retry, create_db_engine, create_session_factory
from mw_api.logging_config import JsonFormatter
from mw_api.main import create_app
from mw_api.models import AuditLog, ModelVersion, Prediction, User
from mw_api.security import (
    ARGON2_MEMORY_COST_KIB,
    ARGON2_PARALLELISM,
    ARGON2_TIME_COST,
    create_access_token,
)
from mw_api.seeding import seed_database

pytestmark = pytest.mark.db
TEST_JWT_SECRET = "auth-db-test-jwt-secret-at-least-32-bytes-long!"


def _get_test_db_url() -> str:
    settings = Settings()
    raw_test_url = (
        os.environ["TEST_DATABASE_URL"].strip()
        if "TEST_DATABASE_URL" in os.environ
        else settings.test_database_url
    )
    if not raw_test_url:
        pytest.skip("TEST_DATABASE_URL is not set; skipping database auth integration tests.")
    normalized_test = normalize_database_url(raw_test_url)
    prod_url = settings.get_normalized_database_url()
    if prod_url and normalized_test == prod_url:
        raise RuntimeError(
            "Safety guard: refusing to run DB tests because TEST_DATABASE_URL equals DATABASE_URL."
        )
    return normalized_test


@pytest.fixture(scope="module")
def test_db_url() -> str:
    return _get_test_db_url()


@pytest.fixture(scope="module")
def auth_db_engine(test_db_url: str) -> Generator[Engine, None, None]:
    cfg = Config(str(Path("backend/alembic.ini")))
    cfg.set_main_option("sqlalchemy.url", test_db_url)
    command.upgrade(cfg, "head")
    engine = create_db_engine(test_db_url)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture()
def clean_auth_db(auth_db_engine: Engine) -> Generator[Engine, None, None]:
    connect_with_retry(auth_db_engine, max_attempts=3)
    with auth_db_engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE TABLE batches, audit_log, predictions, machines, model_versions, users RESTART IDENTITY CASCADE"
            )
        )
    session_factory = create_session_factory(auth_db_engine)
    with session_factory() as session:
        seed_database(session)
    yield auth_db_engine
    with auth_db_engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE TABLE batches, audit_log, predictions, machines, model_versions, users RESTART IDENTITY CASCADE"
            )
        )


def _sample_run() -> dict[str, object]:
    return {
        "type": "L",
        "air_temperature_k": 299.1,
        "process_temperature_k": 309.4,
        "rotational_speed_rpm": 1500.0,
        "torque_nm": 40.0,
        "tool_wear_min": 50.0,
    }


def _make_client(db_url: str, **settings_overrides: object) -> TestClient:
    kwargs: dict[str, object] = {
        "database_url": db_url,
        "jwt_secret": TEST_JWT_SECRET,
        "rate_limit": "1000/minute",
        "register_rate_limit": "100/hour",
        "login_rate_limit": "100/minute",
        "_env_file": None,
    }
    kwargs.update(settings_overrides)
    return TestClient(create_app(Settings(**kwargs)))  # type: ignore[arg-type]


def test_register_login_hash_policy_and_no_password_in_logs(
    clean_auth_db: Engine,
    test_db_url: str,
) -> None:
    stream = io.StringIO()
    logger = logging.getLogger("mw_api")
    orig_handlers = logger.handlers[:]
    orig_level = logger.level
    orig_disabled = logger.disabled
    orig_propagate = logger.propagate
    test_handler = logging.StreamHandler(stream)
    test_handler.setFormatter(JsonFormatter())
    logger.addHandler(test_handler)
    logger.setLevel(logging.INFO)
    logger.disabled = False

    secret_pw = "unusual-telemetry-passphrase"
    try:
        with _make_client(test_db_url) as client:
            # Weak password rejected without composition rules forcing symbols.
            weak_resp = client.post(
                "/api/v1/auth/register",
                json={"username": "alice_one", "password": "password123"},
            )
            assert weak_resp.status_code == 422

            # Password equal to username rejected.
            same_resp = client.post(
                "/api/v1/auth/register",
                json={"username": "longusername1", "password": "longusername1"},
            )
            assert same_resp.status_code == 422

            # Plain lowercase 10+ char passphrase without uppercase/digits succeeds.
            reg = client.post(
                "/api/v1/auth/register",
                json={"username": "Alice_One", "password": secret_pw},
            )
            assert reg.status_code == 201
            reg_body = reg.json()
            assert reg_body["user"]["username"] == "alice_one"
            token = reg_body["access_token"]

            # Case-insensitive duplicate rejected cleanly.
            dup = client.post(
                "/api/v1/auth/register",
                json={"username": "alice_one", "password": "another-safe-passphrase"},
            )
            assert dup.status_code == 409
            assert dup.json()["error"]["message"] == "Username not available."

            # Unknown user vs wrong password return identical generic 401.
            unknown = client.post(
                "/api/v1/auth/login",
                json={"username": "no_such_user", "password": "wrong-passphrase-value"},
            )
            bad_pw = client.post(
                "/api/v1/auth/login",
                json={"username": "alice_one", "password": "wrong-passphrase-value"},
            )
            assert unknown.status_code == 401
            assert bad_pw.status_code == 401
            assert unknown.json()["error"]["message"] == "Invalid username or password."
            assert bad_pw.json()["error"]["message"] == "Invalid username or password."

            # Successful login updates last_login_at and issues token.
            ok_login = client.post(
                "/api/v1/auth/login",
                json={"username": "ALICE_ONE", "password": secret_pw},
            )
            assert ok_login.status_code == 200
            assert ok_login.json()["user"]["last_login_at"] is not None

            me_resp = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
            assert me_resp.status_code == 200
            assert me_resp.json()["username"] == "alice_one"

        log_output = stream.getvalue()
        assert secret_pw not in log_output
        assert "wrong-passphrase-value" not in log_output
        assert "$argon2id$" not in log_output
        assert token not in log_output
    finally:
        logger.removeHandler(test_handler)
        logger.handlers = orig_handlers
        logger.setLevel(orig_level)
        logger.disabled = orig_disabled
        logger.propagate = orig_propagate

    # Inspect stored Argon2id hash parameters directly in Postgres.
    session_factory = create_session_factory(clean_auth_db)
    with session_factory() as session:
        user_row = session.scalar(select(User).where(User.username == "alice_one"))
        assert user_row is not None
        assert user_row.password_hash.startswith(
            f"$argon2id$v=19$m={ARGON2_MEMORY_COST_KIB},t={ARGON2_TIME_COST},p={ARGON2_PARALLELISM}$"
        )
        fail_audits = session.scalars(
            select(AuditLog).where(AuditLog.action == "auth.login.failure")
        ).all()
        assert len(fail_audits) == 2
        for entry in fail_audits:
            assert entry.details == {"reason": "bad_credentials"}


def test_argon2id_rehash_on_login_when_parameters_differ(
    clean_auth_db: Engine,
    test_db_url: str,
) -> None:
    session_factory = create_session_factory(clean_auth_db)
    weak_ph = PasswordHasher(time_cost=1, memory_cost=8192, parallelism=1, type=Type.ID)
    pw = "rehash-upgrade-passphrase"
    with session_factory() as session:
        session.add(
            User(
                id=uuid.uuid4(),
                username="rehash_user",
                password_hash=weak_ph.hash(pw),
                role="user",
                is_active=True,
            )
        )
        session.commit()

    with _make_client(test_db_url) as client:
        resp = client.post("/api/v1/auth/login", json={"username": "rehash_user", "password": pw})
        assert resp.status_code == 200

    with session_factory() as session:
        upgraded = session.scalar(select(User).where(User.username == "rehash_user"))
        assert upgraded is not None
        assert upgraded.password_hash.startswith(
            f"$argon2id$v=19$m={ARGON2_MEMORY_COST_KIB},t={ARGON2_TIME_COST},p={ARGON2_PARALLELISM}$"
        )


def test_jwt_rejects_missing_expired_tampered_alg_none_and_wrong_secret(
    clean_auth_db: Engine,
    test_db_url: str,
) -> None:
    with _make_client(test_db_url) as client:
        reg = client.post(
            "/api/v1/auth/register",
            json={"username": "jwt_user", "password": "jwt-user-safe-passphrase"},
        )
        assert reg.status_code == 201
        user_id = uuid.UUID(reg.json()["user"]["id"])
        valid_token = reg.json()["access_token"]

        # Unauthenticated requests fail with 401.
        assert client.post("/api/v1/predict", json=_sample_run()).status_code == 401
        assert client.get("/api/v1/predictions").status_code == 401
        assert client.get("/api/v1/auth/me").status_code == 401
        assert client.get("/api/v1/me/audit").status_code == 401

        # Expired token -> 401.
        expired, _ = create_access_token(
            user_id,
            TEST_JWT_SECRET,
            1,
            now=datetime.now(UTC) - timedelta(minutes=10),
        )
        assert (
            client.get("/api/v1/predictions", headers={"Authorization": f"Bearer {expired}"}).status_code
            == 401
        )

        # Tampered signature -> 401.
        parts = valid_token.split(".")
        tampered_sig = ("A" if parts[2][0] != "A" else "B") + parts[2][1:]
        tampered = f"{parts[0]}.{parts[1]}.{tampered_sig}"
        assert (
            client.get("/api/v1/predictions", headers={"Authorization": f"Bearer {tampered}"}).status_code
            == 401
        )

        # alg=none -> 401.
        alg_none = jwt.encode(
            {"sub": str(user_id), "exp": int((datetime.now(UTC) + timedelta(minutes=10)).timestamp())},
            None,
            algorithm="none",
        )
        assert (
            client.get("/api/v1/predictions", headers={"Authorization": f"Bearer {alg_none}"}).status_code
            == 401
        )

        # Signed with wrong secret -> 401.
        wrong_secret, _ = create_access_token(user_id, "another-secret-at-least-32-bytes-long!!", 10)
        assert (
            client.get("/api/v1/predictions", headers={"Authorization": f"Bearer {wrong_secret}"}).status_code
            == 401
        )


def test_user_isolation_legacy_hiding_and_own_audit_only(
    clean_auth_db: Engine,
    test_db_url: str,
) -> None:
    session_factory = create_session_factory(clean_auth_db)
    legacy_id = uuid.uuid4()
    with session_factory() as session:
        mv = session.scalar(select(ModelVersion).where(ModelVersion.is_active.is_(True)))
        assert mv is not None
        session.add(
            Prediction(
                id=legacy_id,
                model_version_id=mv.id,
                machine_id=None,
                user_id=None,
                type="L",
                air_temperature_k=300.0,
                process_temperature_k=310.0,
                rotational_speed_rpm=1500.0,
                torque_nm=40.0,
                tool_wear_min=50.0,
                failure_probability=0.05,
                alert=False,
                risk_band="low",
                threshold_used=0.3305,
                warnings={},
            )
        )
        session.commit()

    with _make_client(test_db_url) as client:
        reg_a = client.post(
            "/api/v1/auth/register",
            json={"username": "user_alpha", "password": "alpha-safe-passphrase"},
        )
        reg_b = client.post(
            "/api/v1/auth/register",
            json={"username": "user_beta", "password": "beta-safe-passphrase"},
        )
        assert reg_a.status_code == 201
        assert reg_b.status_code == 201
        hdr_a = {"Authorization": f"Bearer {reg_a.json()['access_token']}"}
        hdr_b = {"Authorization": f"Bearer {reg_b.json()['access_token']}"}
        user_a_id = reg_a.json()["user"]["id"]
        user_b_id = reg_b.json()["user"]["id"]

        pred_a = client.post("/api/v1/predict", json=_sample_run(), headers=hdr_a)
        assert pred_a.status_code == 200
        pred_a_id = pred_a.json()["id"]

        # User B cannot see User A's prediction or legacy NULL row.
        list_b = client.get("/api/v1/predictions", headers=hdr_b)
        assert list_b.status_code == 200
        assert list_b.json()["total"] == 0
        assert list_b.json()["items"] == []

        assert client.get(f"/api/v1/predictions/{pred_a_id}", headers=hdr_b).status_code == 404
        assert client.get(f"/api/v1/predictions/{legacy_id}", headers=hdr_b).status_code == 404
        assert client.get(f"/api/v1/predictions/{legacy_id}", headers=hdr_a).status_code == 404

        # User A sees only User A's own prediction and own audit entries.
        list_a = client.get("/api/v1/predictions", headers=hdr_a)
        assert list_a.status_code == 200
        assert list_a.json()["total"] == 1
        assert list_a.json()["items"][0]["id"] == pred_a_id
        assert client.get(f"/api/v1/predictions/{pred_a_id}", headers=hdr_a).status_code == 200

        audit_a = client.get("/api/v1/me/audit", headers=hdr_a)
        assert audit_a.status_code == 200
        actions_a = [item["action"] for item in audit_a.json()["items"]]
        assert set(actions_a) == {"prediction.create", "user.register"}
        assert all(item["user_id"] == user_a_id for item in audit_a.json()["items"])

        audit_b = client.get("/api/v1/me/audit", headers=hdr_b)
        assert audit_b.status_code == 200
        assert [item["action"] for item in audit_b.json()["items"]] == ["user.register"]
        assert all(item["user_id"] == user_b_id for item in audit_b.json()["items"])


def test_auth_rate_limits_and_per_username_lockout(
    clean_auth_db: Engine,
    test_db_url: str,
) -> None:
    # Test register limit (default 5/hour) and login IP limit (default 10/minute).
    with _make_client(
        test_db_url,
        register_rate_limit="5/hour",
        login_rate_limit="10/minute",
    ) as client:
        for i in range(5):
            r = client.post(
                "/api/v1/auth/register",
                json={"username": f"reguser_{i}", "password": "valid-passphrase-10"},
            )
            assert r.status_code == 201
        blocked_reg = client.post(
            "/api/v1/auth/register",
            json={"username": "reguser_blocked", "password": "valid-passphrase-10"},
        )
        assert blocked_reg.status_code == 429

        for _ in range(10):
            resp = client.post(
                "/api/v1/auth/login",
                json={"username": "reguser_0", "password": "valid-passphrase-10"},
            )
            assert resp.status_code == 200
        blocked_login_ip = client.post(
            "/api/v1/auth/login",
            json={"username": "reguser_0", "password": "valid-passphrase-10"},
        )
        assert blocked_login_ip.status_code == 429

    # Test per-username 5-failure lockout independently of IP rate limit.
    with _make_client(
        test_db_url,
        register_rate_limit="100/hour",
        login_rate_limit="100/minute",
    ) as lockout_client:
        assert (
            lockout_client.post(
                "/api/v1/auth/register",
                json={"username": "lock_target", "password": "real-target-passphrase"},
            ).status_code
            == 201
        )
        for _ in range(5):
            bad = lockout_client.post(
                "/api/v1/auth/login",
                json={"username": "lock_target", "password": "wrong-passphrase-value"},
            )
            assert bad.status_code == 401

        locked = lockout_client.post(
            "/api/v1/auth/login",
            json={"username": "lock_target", "password": "real-target-passphrase"},
        )
        assert locked.status_code == 429
        assert int(locked.headers["Retry-After"]) > 0

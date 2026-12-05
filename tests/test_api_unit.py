import io
import json
import logging
import math
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import jwt
import pytest
from argon2 import PasswordHasher, Type
from fastapi.testclient import TestClient

from mw_api.config import Settings, normalize_database_url
from mw_api.logging_config import JsonFormatter
from mw_api.main import create_app
from mw_api.security import (
    ARGON2_MEMORY_COST_KIB,
    ARGON2_PARALLELISM,
    ARGON2_TIME_COST,
    WEAK_PASSWORDS,
    AuthenticationError,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)

pytestmark = pytest.mark.unit
TEST_JWT_SECRET = "unit-test-jwt-secret-at-least-32-bytes-long!"


def _unit_settings(**overrides: object) -> Settings:
    kwargs: dict[str, object] = {
        "database_url": None,
        "jwt_secret": TEST_JWT_SECRET,
        "_env_file": None,
    }
    kwargs.update(overrides)
    return Settings(**kwargs)  # type: ignore[arg-type]


def _sample_payload(**overrides: object) -> dict[str, object]:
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


def test_normalize_database_url() -> None:
    assert (
        normalize_database_url("postgres://u:p@host:5432/db?sslmode=require")
        == "postgresql+psycopg://u:p@host:5432/db?sslmode=require"
    )
    assert (
        normalize_database_url("postgresql://u:p@host:5432/db")
        == "postgresql+psycopg://u:p@host:5432/db"
    )
    assert (
        normalize_database_url("postgresql+psycopg://u:p@host:5432/db")
        == "postgresql+psycopg://u:p@host:5432/db"
    )


def test_missing_or_short_jwt_secret_refuses_startup() -> None:
    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        create_app(Settings(database_url=None, jwt_secret=None, _env_file=None))

    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        create_app(Settings(database_url=None, jwt_secret="too-short-secret", _env_file=None))


def test_argon2id_hash_parameters_and_jwt_validation() -> None:
    hashed = hash_password("correct-battery-horse-staple")
    assert hashed.startswith(
        f"$argon2id$v=19$m={ARGON2_MEMORY_COST_KIB},t={ARGON2_TIME_COST},p={ARGON2_PARALLELISM}$"
    )
    ok, needs_rehash = verify_password("correct-battery-horse-staple", hashed)
    assert ok is True
    assert needs_rehash is False

    # Parameter mismatch triggers needs_rehash=True while still verifying via hash params.
    older_ph = PasswordHasher(time_cost=1, memory_cost=8192, parallelism=1, type=Type.ID)
    old_hash = older_ph.hash("correct-battery-horse-staple")
    ok_old, needs_rehash_old = verify_password("correct-battery-horse-staple", old_hash)
    assert ok_old is True
    assert needs_rehash_old is True

    assert len(WEAK_PASSWORDS) >= 95

    uid = uuid.uuid4()
    token, expires_in = create_access_token(uid, TEST_JWT_SECRET, 30)
    assert expires_in == 1800
    assert decode_access_token(token, TEST_JWT_SECRET) == uid

    # Expired token fails.
    expired, _ = create_access_token(
        uid,
        TEST_JWT_SECRET,
        1,
        now=datetime.now(UTC) - timedelta(minutes=5),
    )
    with pytest.raises(AuthenticationError):
        decode_access_token(expired, TEST_JWT_SECRET)

    # Wrong secret fails.
    with pytest.raises(AuthenticationError):
        decode_access_token(token, "different-secret-at-least-32-bytes-long!!")

    # alg=none fails.
    none_tok = jwt.encode(
        {"sub": str(uid), "exp": int((datetime.now(UTC) + timedelta(minutes=10)).timestamp())},
        None,
        algorithm="none",
    )
    with pytest.raises(AuthenticationError):
        decode_access_token(none_tok, TEST_JWT_SECRET)


def test_cors_origins_parsing() -> None:
    s1 = Settings(database_url=None, cors_origins="https://a.com, https://b.com", _env_file=None)
    assert s1.get_cors_origins() == ["https://a.com", "https://b.com"]

    s2 = Settings(database_url=None, cors_origins='["http://localhost:5173"]', _env_file=None)
    assert s2.get_cors_origins() == ["http://localhost:5173"]


def test_model_endpoint_returns_manifest_metrics_and_caveat() -> None:
    client = TestClient(create_app(_unit_settings()))
    resp = client.get("/api/v1/model")
    assert resp.status_code == 200
    data = resp.json()
    assert data["version"] == "lgbm-physics-v1"
    assert data["feature_set"] == "PHYSICS"
    assert data["thresholds"]["primary_cost_ratio"] == 10
    assert data["headline_test_metrics"]["test_failures_note"] == "39 failures in test"
    assert "synthetic" in data["caveat"].lower()
    assert "39" in data["caveat"]

    summary = data["summary"]
    assert summary["model_version"] == "lgbm-physics-v1"
    assert summary["threshold"] == pytest.approx(0.33049042460784406)
    assert summary["test_rows"] == 2000
    assert summary["test_failures"] == 39
    assert summary["test_base_rate"] == pytest.approx(0.0195)
    assert summary["test_pr_auc"] == {"value": 0.7349, "ci_low": 0.6036, "ci_high": 0.8603}
    assert summary["test_roc_auc"] == {"value": 0.9393, "ci_low": 0.8708, "ci_high": 0.9783}
    assert summary["test_brier"] == {"value": 0.0091, "ci_low": 0.0051, "ci_high": 0.0119}
    assert summary["test_recall"] == {"value": 0.7179, "ci_low": 0.5641, "ci_high": 0.85}
    assert summary["test_precision"] == {"value": 0.7, "ci_low": 0.6098, "ci_high": 0.88}
    assert [row["cost_ratio"] for row in summary["validation_threshold_grid"]] == [
        "5:1",
        "10:1",
        "20:1",
    ]


def test_malformed_manifest_raises_at_startup(tmp_path: Path) -> None:
    manifest = json.loads(Path("ml/artifacts/model_manifest.json").read_text(encoding="utf-8"))
    manifest["test_metrics"]["pr_auc"] = "not-a-metric"
    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="failed strict CI regex parsing"):
        create_app(_unit_settings(manifest_path=bad_manifest))


def test_cors_allows_vite_dev_origins_and_authorization_without_credentials() -> None:
    app = create_app(_unit_settings())
    client = TestClient(app)
    for origin in ("http://localhost:5173", "http://127.0.0.1:5173"):
        resp = client.options(
            "/api/v1/predict",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Authorization, Content-Type",
            },
        )
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == origin
        assert "authorization" in (resp.headers.get("access-control-allow-headers") or "").lower()
        assert resp.headers.get("access-control-allow-credentials") != "true"


def test_predict_requires_auth_and_db_down_503() -> None:
    bad_db_settings = _unit_settings(
        database_url="postgresql+psycopg://postgres:postgres@127.0.0.1:59999/unavailable",
        db_connect_timeout=1,
        db_retry_attempts=2,
    )
    client = TestClient(create_app(bad_db_settings))

    # Missing token returns 401 without touching DB.
    unauth_resp = client.post("/api/v1/predict", json=_sample_payload())
    assert unauth_resp.status_code == 401
    assert unauth_resp.json()["error"]["code"] == "unauthorized"

    # DB unreachable with valid token returns friendly 503 JSON on /ready and /api/v1/predict.
    ready_resp = client.get("/ready")
    assert ready_resp.status_code == 503
    assert ready_resp.json()["error"]["code"] == "service_unavailable"

    token, _ = create_access_token(uuid.uuid4(), TEST_JWT_SECRET, 30)
    pred_resp = client.post(
        "/api/v1/predict",
        json=_sample_payload(),
        headers={"Authorization": f"Bearer {token}"},
    )
    assert pred_resp.status_code == 503
    pred_body = pred_resp.json()
    assert pred_body["error"]["code"] in {"service_unavailable", "database_unavailable"}
    assert "Traceback" not in json.dumps(pred_body)


def test_rate_limiting_429_and_structured_json_logs() -> None:
    app = create_app(_unit_settings(rate_limit="2/minute"))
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

    try:
        client = TestClient(app)
        assert client.get("/api/v1/model").status_code == 200
        assert client.get("/api/v1/model").status_code == 200
        limited = client.get("/api/v1/model")
        assert limited.status_code == 429
        assert limited.json()["error"]["code"] == "rate_limit_exceeded"

        lines = [line for line in stream.getvalue().strip().splitlines() if line]
        assert len(lines) >= 3
        parsed = json.loads(lines[-1])
        assert {
            "timestamp",
            "level",
            "logger",
            "request_id",
            "method",
            "path",
            "status_code",
        }.issubset(parsed.keys())
    finally:
        logger.removeHandler(test_handler)
        logger.handlers = orig_handlers
        logger.setLevel(orig_level)
        logger.disabled = orig_disabled
        logger.propagate = orig_propagate


def test_simulate_derived_features_rejects_machine_id_and_rate_limits() -> None:
    app = create_app(_unit_settings(simulate_rate_limit="2/minute", rate_limit="60/minute"))
    client = TestClient(app)

    bad_resp = client.post("/api/v1/simulate", json=_sample_payload(machine_id=1))
    assert bad_resp.status_code == 422

    payload = _sample_payload(
        air_temperature_k=300.0,
        process_temperature_k=310.5,
        rotational_speed_rpm=1500.0,
        torque_nm=50.0,
        tool_wear_min=120.0,
    )
    resp1 = client.post("/api/v1/simulate", json=payload)
    assert resp1.status_code == 200
    body = resp1.json()
    assert body["derived_features"]["power_w"] == pytest.approx(50.0 * 1500.0 * (2.0 * math.pi / 60.0))
    assert body["derived_features"]["temp_diff_k"] == pytest.approx(10.5)
    assert body["derived_features"]["wear_x_torque"] == pytest.approx(50.0 * 120.0)

    assert client.post("/api/v1/simulate", json=payload).status_code == 200
    limited = client.post("/api/v1/simulate", json=payload)
    assert limited.status_code == 429
    assert limited.json()["error"]["code"] == "rate_limit_exceeded"


def test_health_logs_at_debug_while_other_requests_log_at_info() -> None:
    app = create_app(_unit_settings())
    stream = io.StringIO()
    logger = logging.getLogger("mw_api")
    orig_handlers = logger.handlers[:]
    orig_level = logger.level
    orig_disabled = logger.disabled
    orig_propagate = logger.propagate
    test_handler = logging.StreamHandler(stream)
    test_handler.setFormatter(JsonFormatter())
    logger.addHandler(test_handler)
    logger.disabled = False

    try:
        client = TestClient(app)
        logger.setLevel(logging.INFO)
        assert client.get("/health").status_code == 200
        assert client.get("/api/v1/model").status_code == 200

        info_records = [
            json.loads(line)
            for line in stream.getvalue().strip().splitlines()
            if line.strip()
        ]
        assert all(rec["path"] != "/health" for rec in info_records)
        assert any(
            rec["path"] == "/api/v1/model" and rec["level"] == "INFO"
            for rec in info_records
        )

        stream.truncate(0)
        stream.seek(0)
        logger.setLevel(logging.DEBUG)
        assert client.get("/health").status_code == 200

        debug_records = [
            json.loads(line)
            for line in stream.getvalue().strip().splitlines()
            if line.strip()
        ]
        assert any(
            rec["method"] == "GET"
            and rec["path"] == "/health"
            and rec["status_code"] == 200
            and rec["level"] == "DEBUG"
            for rec in debug_records
        )
    finally:
        logger.removeHandler(test_handler)
        logger.handlers = orig_handlers
        logger.setLevel(orig_level)
        logger.disabled = orig_disabled
        logger.propagate = orig_propagate


def test_root_route_get_head_and_excluded_from_openapi() -> None:
    app = create_app(_unit_settings())
    client = TestClient(app)

    expected = {
        "name": "MachineWatch API",
        "docs": "/docs",
        "health": "/health",
        "model": "/api/v1/model",
        "note": "Portfolio demo on a public synthetic dataset",
    }
    get_resp = client.get("/")
    assert get_resp.status_code == 200
    assert get_resp.json() == expected

    head_resp = client.head("/")
    assert head_resp.status_code == 200
    assert head_resp.content == b""

    openapi_resp = client.get("/openapi.json")
    assert openapi_resp.status_code == 200
    assert "/" not in openapi_resp.json()["paths"]


def test_model_endpoint_exposes_offline_importance_robustness_and_docs() -> None:
    client = TestClient(create_app(_unit_settings()))
    resp = client.get("/api/v1/model")
    assert resp.status_code == 200
    body = resp.json()

    assert "docs/EXPLANATIONS_AND_ROBUSTNESS.md" in body["docs"]
    gi = body["global_importance"]
    assert gi["units"] == "log-odds"
    assert gi["n_repeats"] == 20
    assert gi["seed"] == 0
    assert gi["val_rows"] == 2000
    assert len(gi["permutation_importance"]) == 6
    assert len(gi["mean_abs_treeshap"]) == 11

    rob = body["robustness"]
    assert rob["val_rows"] == 2000
    assert rob["val_failures"] == 45
    assert len(rob["scenarios"]) == 8
    assert rob["scenarios"][0]["scenario"] == "unshifted"


def test_simulate_returns_top_6_treeshap_contributions() -> None:
    client = TestClient(create_app(_unit_settings()))
    payload = _sample_payload(
        type="M",
        air_temperature_k=301.0,
        process_temperature_k=310.5,
        rotational_speed_rpm=1320.0,
        torque_nm=68.0,
        tool_wear_min=200.0,
    )
    resp = client.post("/api/v1/simulate", json=payload)
    assert resp.status_code == 200
    contribs = resp.json()["contributions"]
    assert contribs["units"] == "log-odds"
    assert isinstance(contribs["bias"], float)
    assert len(contribs["features"]) == 6
    abs_vals = [abs(item["contribution"]) for item in contribs["features"]]
    assert abs_vals == sorted(abs_vals, reverse=True)
    for item in contribs["features"]:
        assert item["direction"] in {"raises risk", "lowers risk"}
        assert ("raises risk" if item["contribution"] >= 0 else "lowers risk") == item["direction"]


def test_reference_stats_sha_mismatch_refuses_startup(tmp_path: Path) -> None:
    from mw_ml.inference import IntegrityError as ModelIntegrityError

    tampered_stats = tmp_path / "reference_stats.json"
    tampered_stats.write_text('{"tampered": true}\n', encoding="utf-8")

    with pytest.raises(ModelIntegrityError, match="SHA-256 mismatch"):
        create_app(_unit_settings(reference_stats_path=tampered_stats))

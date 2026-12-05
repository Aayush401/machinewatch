import io
import json
import logging

import pytest
from fastapi.testclient import TestClient

from mw_api.config import Settings, normalize_database_url
from mw_api.logging_config import JsonFormatter
from mw_api.main import create_app

pytestmark = pytest.mark.unit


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


def test_cors_origins_parsing() -> None:
    s1 = Settings(database_url=None, cors_origins="https://a.com, https://b.com")
    assert s1.get_cors_origins() == ["https://a.com", "https://b.com"]

    s2 = Settings(database_url=None, cors_origins='["http://localhost:5173"]')
    assert s2.get_cors_origins() == ["http://localhost:5173"]


def test_model_endpoint_returns_manifest_metrics_and_caveat() -> None:
    client = TestClient(create_app(Settings(database_url=None)))
    resp = client.get("/api/v1/model")
    assert resp.status_code == 200
    data = resp.json()
    assert data["version"] == "lgbm-physics-v1"
    assert data["feature_set"] == "PHYSICS"
    assert data["thresholds"]["primary_cost_ratio"] == 10
    assert data["headline_test_metrics"]["test_failures_note"] == "39 failures in test"
    assert "synthetic" in data["caveat"].lower()
    assert "39" in data["caveat"]


def test_predict_422_and_db_down_503() -> None:
    bad_db_settings = Settings(
        database_url="postgresql+psycopg://postgres:postgres@127.0.0.1:59999/unavailable",
        db_connect_timeout=1,
        db_retry_attempts=2,
    )
    client = TestClient(create_app(bad_db_settings))

    # Validation errors return 422 consistent envelope without touching DB.
    bad_resp = client.post("/api/v1/predict", json=_sample_payload(type="Z"))
    assert bad_resp.status_code == 422
    bad_body = bad_resp.json()
    assert bad_body["error"]["code"] == "validation_error"
    assert bad_body["error"]["request_id"]

    # DB unreachable returns friendly 503 JSON on /ready and /api/v1/predict.
    ready_resp = client.get("/ready")
    assert ready_resp.status_code == 503
    assert ready_resp.json()["error"]["code"] == "service_unavailable"

    pred_resp = client.post("/api/v1/predict", json=_sample_payload())
    assert pred_resp.status_code == 503
    pred_body = pred_resp.json()
    assert pred_body["error"]["code"] in {"service_unavailable", "database_unavailable"}
    assert "Traceback" not in json.dumps(pred_body)


def test_rate_limiting_429_and_structured_json_logs() -> None:
    app = create_app(Settings(database_url=None, rate_limit="2/minute"))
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

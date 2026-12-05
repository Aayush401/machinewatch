from __future__ import annotations

import json
import math
import os
import uuid
from collections.abc import Generator
from datetime import UTC, datetime, time, timedelta
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import Engine, event, select, text

from mw_api.config import Settings, normalize_database_url
from mw_api.db import connect_with_retry, create_db_engine, create_session_factory
from mw_api.main import create_app
from mw_api.models import Machine, ModelVersion, Prediction
from mw_api.seeding import seed_database
from mw_ml.inference import DEFAULT_REFERENCE_STATS_PATH, Predictor
from mw_ml.monitoring import classify_psi_status, compute_psi
from mw_ml.schema import RunInput

pytestmark = pytest.mark.db
TEST_JWT_SECRET = "monitoring-db-test-jwt-secret-at-least-32-bytes!"


def _get_test_db_url() -> str:
    settings = Settings()
    raw_test_url = (
        os.environ["TEST_DATABASE_URL"].strip()
        if "TEST_DATABASE_URL" in os.environ
        else settings.test_database_url
    )
    if not raw_test_url:
        pytest.skip("TEST_DATABASE_URL is not set; skipping monitoring Postgres tests.")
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
def monitoring_db_engine(test_db_url: str) -> Generator[Engine, None, None]:
    cfg = Config(str(Path("backend/alembic.ini")))
    cfg.set_main_option("sqlalchemy.url", test_db_url)
    command.upgrade(cfg, "head")
    engine = create_db_engine(test_db_url)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture()
def clean_monitoring_db(monitoring_db_engine: Engine) -> Generator[Engine, None, None]:
    connect_with_retry(monitoring_db_engine, max_attempts=3)
    with monitoring_db_engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE TABLE batches, audit_log, predictions, machines, model_versions, users RESTART IDENTITY CASCADE"
            )
        )
    session_factory = create_session_factory(monitoring_db_engine)
    with session_factory() as session:
        seed_database(session)
    yield monitoring_db_engine
    connect_with_retry(monitoring_db_engine, max_attempts=3)
    with monitoring_db_engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE TABLE batches, audit_log, predictions, machines, model_versions, users RESTART IDENTITY CASCADE"
            )
        )


def _make_client(db_url: str) -> TestClient:
    return TestClient(
        create_app(
            Settings(
                database_url=db_url,
                jwt_secret=TEST_JWT_SECRET,
                rate_limit="5000/minute",
                register_rate_limit="500/hour",
                login_rate_limit="500/hour",
                predict_rate_limit="500/minute",
                batch_rate_limit="500/hour",
                db_retry_attempts=3,
            )
        )
    )


def _register_headers(client: TestClient, username: str) -> tuple[dict[str, str], uuid.UUID]:
    res = client.post(
        "/api/v1/auth/register",
        json={"username": username, "password": "MonitorUserPass123!"},
    )
    assert res.status_code == 201
    body = res.json()
    return (
        {"Authorization": f"Bearer {body['access_token']}"},
        uuid.UUID(body["user"]["id"]),
    )


def _python_bin_index(value: float, interior_edges: list[float]) -> int:
    for idx, edge in enumerate(interior_edges):
        if value < edge:
            return idx
    return len(interior_edges)


def test_predict_contributions_and_explanation_ownership_and_stale_409(
    clean_monitoring_db: Engine,
    test_db_url: str,
) -> None:
    session_factory = create_session_factory(clean_monitoring_db)
    predictor = Predictor.load()
    payload = {
        "type": "M",
        "air_temperature_k": 300.8,
        "process_temperature_k": 310.1,
        "rotational_speed_rpm": 1310.0,
        "torque_nm": 66.0,
        "tool_wear_min": 205.0,
    }
    expected = predictor.predict_one(RunInput(**payload), include_contributions=True)
    assert expected.contributions is not None

    with _make_client(test_db_url) as client:
        hdr_a, user_a_id = _register_headers(client, "expl_alice")
        hdr_b, _ = _register_headers(client, "expl_bob")

        # Unauthenticated explanation -> 401.
        assert client.get(f"/api/v1/predictions/{uuid.uuid4()}/explanation").status_code == 401

        pred_res = client.post("/api/v1/predict", json=payload, headers=hdr_a)
        assert pred_res.status_code == 200
        pred_body = pred_res.json()
        pred_id = pred_body["id"]
        assert pred_body["contributions"] == expected.contributions.model_dump()

        # Simulate returns the identical contributions breakdown.
        sim_res = client.post("/api/v1/simulate", json=payload)
        assert sim_res.status_code == 200
        assert sim_res.json()["contributions"] == expected.contributions.model_dump()

        # Explanation endpoint succeeds for owner and matches Predictor output.
        expl_res = client.get(f"/api/v1/predictions/{pred_id}/explanation", headers=hdr_a)
        assert expl_res.status_code == 200
        expl_body = expl_res.json()
        assert expl_body["prediction_id"] == pred_id
        assert expl_body["model_version"] == predictor.model_version
        assert expl_body["contributions"] == expected.contributions.model_dump()

        # Other user receives 404.
        assert (
            client.get(f"/api/v1/predictions/{pred_id}/explanation", headers=hdr_b).status_code
            == 404
        )

        # Stored row from an older/different model version returns 409 Conflict.
        with session_factory() as session:
            legacy_mv = ModelVersion(
                version="lgbm-physics-v0-legacy",
                sha256="0" * 64,
                metrics_json={},
                thresholds_json={"primary_threshold": 0.5},
                is_active=False,
            )
            session.add(legacy_mv)
            session.flush()
            stale_pred = Prediction(
                id=uuid.uuid4(),
                model_version_id=legacy_mv.id,
                machine_id=None,
                user_id=user_a_id,
                type="L",
                air_temperature_k=300.0,
                process_temperature_k=310.0,
                rotational_speed_rpm=1500.0,
                torque_nm=40.0,
                tool_wear_min=50.0,
                failure_probability=0.05,
                alert=False,
                risk_band="low",
                threshold_used=0.5,
                warnings={},
            )
            session.add(stale_pred)
            session.commit()
            stale_id = str(stale_pred.id)

        stale_res = client.get(f"/api/v1/predictions/{stale_id}/explanation", headers=hdr_a)
        assert stale_res.status_code == 409


def test_monitoring_summary_empty_insufficient_psi_parity_isolation_and_query_count(
    clean_monitoring_db: Engine,
    test_db_url: str,
) -> None:
    ref_stats = json.loads(DEFAULT_REFERENCE_STATS_PATH.read_text(encoding="utf-8"))
    train_inputs = ref_stats["train_input_distributions"]
    val_ref = ref_stats["validation_prediction_distribution"]
    session_factory = create_session_factory(clean_monitoring_db)

    with _make_client(test_db_url) as client:
        # Unauthenticated -> 401.
        assert client.get("/api/v1/monitoring/summary").status_code == 401

        hdr_a, user_a_id = _register_headers(client, "mon_alice")
        hdr_b, user_b_id = _register_headers(client, "mon_bob")

        # Empty user returns 200 with zeros and insufficient_data=True.
        empty_res = client.get("/api/v1/monitoring/summary?days=30", headers=hdr_a)
        assert empty_res.status_code == 200
        empty_body = empty_res.json()
        assert empty_body["run_count"] == 0
        assert empty_body["insufficient_data"] is True
        assert empty_body["alert_rate"]["recent_alerts"] == 0
        assert empty_body["alert_rate"]["recent_alert_rate"] == 0.0
        assert all(f["psi"] is None and f["status"] is None for f in empty_body["features"])

        # Add 10 runs via /predict (< 30): insufficient_data stays True with no PSI verdicts.
        single_payload = {
            "type": "L",
            "air_temperature_k": 299.5,
            "process_temperature_k": 309.5,
            "rotational_speed_rpm": 1520.0,
            "torque_nm": 41.0,
            "tool_wear_min": 60.0,
        }
        for _ in range(10):
            assert client.post("/api/v1/predict", json=single_payload, headers=hdr_a).status_code == 200

        small_res = client.get("/api/v1/monitoring/summary?days=30", headers=hdr_a)
        assert small_res.status_code == 200
        small_body = small_res.json()
        assert small_body["run_count"] == 10
        assert small_body["insufficient_data"] is True
        assert all(f["psi"] is None and f["status"] is None for f in small_body["features"])

        # Measure SQL statement count at 10 rows.
        app_engine: Engine = client.app.state.engine  # type: ignore[attr-defined]
        statements_small: list[str] = []

        def _listener_small(conn, cursor, statement, parameters, context, executemany):
            _ = conn, cursor, parameters, context, executemany
            statements_small.append(statement)

        event.listen(app_engine, "before_cursor_execute", _listener_small)
        try:
            assert client.get("/api/v1/monitoring/summary?days=30", headers=hdr_a).status_code == 200
        finally:
            event.remove(app_engine, "before_cursor_execute", _listener_small)

        # Upload a 35-row CSV batch for Alice (total 45 runs in window >= 30) + shifted Bob row.
        header = "type,air_temperature_k,process_temperature_k,rotational_speed_rpm,torque_nm,tool_wear_min,machine,run_label"
        batch_lines = [header]
        for idx in range(35):
            # Include shifted air_temp / torque / type mix so multiple bins & alerts trigger.
            m_type = "H" if idx % 3 == 0 else "M"
            air_k = 303.2 + (idx % 3) * 0.6
            proc_k = air_k + 9.2
            rpm = 1280 if idx % 2 == 0 else 1600
            torque = 68.0 if idx % 2 == 0 else 44.0
            wear = 205 if idx % 2 == 0 else 95
            batch_lines.append(
                f"{m_type},{air_k:.1f},{proc_k:.1f},{rpm},{torque:.1f},{wear},DEMO-001,mon_{idx}"
            )
        batch_res = client.post(
            "/api/v1/batches",
            params={"filename": "mon_shift.csv"},
            content=("\n".join(batch_lines)).encode("utf-8"),
            headers={**hdr_a, "Content-Type": "text/csv"},
        )
        assert batch_res.status_code == 201

        # Add high-probability rows for Bob & an out-of-window row for Alice (must not leak).
        with session_factory() as session:
            active_model = session.scalar(select(ModelVersion).where(ModelVersion.is_active.is_(True)))
            machine = session.scalar(select(Machine).where(Machine.name == "DEMO-001"))
            assert active_model is not None
            session.add(
                Prediction(
                    id=uuid.uuid4(),
                    model_version_id=active_model.id,
                    machine_id=machine.id if machine else None,
                    user_id=user_b_id,
                    type="H",
                    air_temperature_k=304.0,
                    process_temperature_k=310.0,
                    rotational_speed_rpm=1200.0,
                    torque_nm=75.0,
                    tool_wear_min=230.0,
                    failure_probability=0.98,
                    alert=True,
                    risk_band="high",
                    threshold_used=0.3305,
                    warnings={},
                )
            )
            old_ts = datetime.combine(
                datetime.now(UTC).date() - timedelta(days=45),
                time(12, 0),
                tzinfo=UTC,
            )
            session.add(
                Prediction(
                    id=uuid.uuid4(),
                    created_at=old_ts,
                    model_version_id=active_model.id,
                    machine_id=None,
                    user_id=user_a_id,
                    type="L",
                    air_temperature_k=300.0,
                    process_temperature_k=310.0,
                    rotational_speed_rpm=1500.0,
                    torque_nm=40.0,
                    tool_wear_min=50.0,
                    failure_probability=0.02,
                    alert=False,
                    risk_band="low",
                    threshold_used=0.3305,
                    warnings={},
                )
            )
            session.commit()

            # Read Alice's in-period rows for plain-Python ground-truth comparison.
            start_day = datetime.now(UTC).date() - timedelta(days=29)
            cutoff = datetime.combine(start_day, time.min, tzinfo=UTC)
            alice_rows = list(
                session.scalars(
                    select(Prediction).where(
                        Prediction.user_id == user_a_id,
                        Prediction.created_at >= cutoff,
                    )
                ).all()
            )
        assert len(alice_rows) == 45

        # Measure SQL statement count at 45 rows (must equal count at 10 rows and be <= 6).
        statements_large: list[str] = []

        def _listener_large(conn, cursor, statement, parameters, context, executemany):
            _ = conn, cursor, parameters, context, executemany
            statements_large.append(statement)

        event.listen(app_engine, "before_cursor_execute", _listener_large)
        try:
            full_res = client.get("/api/v1/monitoring/summary?days=30", headers=hdr_a)
            assert full_res.status_code == 200
        finally:
            event.remove(app_engine, "before_cursor_execute", _listener_large)

        assert len(statements_small) == len(statements_large)
        assert len(statements_large) <= 6

        body = full_res.json()
        assert body["run_count"] == 45
        assert body["insufficient_data"] is False

        # Plain-Python PSI & proportions check across all 6 raw inputs.
        py_n = len(alice_rows)
        for feat_entry in body["features"]:
            key = feat_entry["feature"]
            spec = train_inputs[key]
            train_props = [float(p) for p in spec["train_proportions"]]
            assert feat_entry["train_proportions"] == pytest.approx(train_props, abs=1e-9)

            if key == "type":
                cats = spec["categories"]
                py_counts = [sum(1 for r in alice_rows if r.type == c) for c in cats]
            else:
                edges = [float(x) for x in spec["interior_edges"]]
                py_counts = [0] * (len(edges) + 1)
                for r in alice_rows:
                    py_counts[_python_bin_index(float(getattr(r, key)), edges)] += 1

            py_props = [c / py_n for c in py_counts]
            py_psi = compute_psi(train_props, py_props)
            assert feat_entry["recent_counts"] == py_counts
            assert feat_entry["recent_proportions"] == pytest.approx(py_props, abs=1e-9)
            assert feat_entry["psi"] == pytest.approx(py_psi, abs=1e-9)
            assert feat_entry["status"] == classify_psi_status(py_psi)

        # Plain-Python probability histogram check.
        py_prob_counts = [0] * 10
        for r in alice_rows:
            b_idx = min(9, max(0, math.floor(r.failure_probability * 10.0)))
            py_prob_counts[b_idx] += 1
        assert [b["recent_count"] for b in body["prediction_distribution"]] == py_prob_counts
        assert [b["validation_proportion"] for b in body["prediction_distribution"]] == pytest.approx(
            [float(x["proportion"]) for x in val_ref["probability_histogram"]],
            abs=1e-9,
        )

        # Alert rate check.
        py_alerts = sum(1 for r in alice_rows if r.alert)
        assert body["alert_rate"]["recent_alerts"] == py_alerts
        assert body["alert_rate"]["recent_alert_rate"] == pytest.approx(py_alerts / py_n, abs=1e-9)
        assert body["alert_rate"]["validation_alert_rate"] == pytest.approx(
            float(val_ref["alert_rate"]), abs=1e-9
        )

        # Bob stays strictly isolated (only 1 run, insufficient_data=True).
        bob_body = client.get("/api/v1/monitoring/summary?days=30", headers=hdr_b).json()
        assert bob_body["run_count"] == 1
        assert bob_body["insufficient_data"] is True

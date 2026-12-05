from __future__ import annotations

import math
import os
import uuid
from collections import defaultdict
from collections.abc import Generator
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import Engine, event, select, text

from mw_api.config import Settings, normalize_database_url
from mw_api.db import connect_with_retry, create_db_engine, create_session_factory
from mw_api.main import create_app
from mw_api.models import Batch, Machine, ModelVersion, Prediction
from mw_api.seeding import seed_database

pytestmark = pytest.mark.db
TEST_JWT_SECRET = "dashboard-db-test-jwt-secret-at-least-32-bytes!"


def _get_test_db_url() -> str:
    settings = Settings()
    raw_test_url = (
        os.environ["TEST_DATABASE_URL"].strip()
        if "TEST_DATABASE_URL" in os.environ
        else settings.test_database_url
    )
    if not raw_test_url:
        pytest.skip("TEST_DATABASE_URL is not set; skipping dashboard Postgres tests.")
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
def dashboard_db_engine(test_db_url: str) -> Generator[Engine, None, None]:
    cfg = Config(str(Path("backend/alembic.ini")))
    cfg.set_main_option("sqlalchemy.url", test_db_url)
    command.upgrade(cfg, "head")
    engine = create_db_engine(test_db_url)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture()
def clean_dashboard_db(dashboard_db_engine: Engine) -> Generator[Engine, None, None]:
    connect_with_retry(dashboard_db_engine, max_attempts=3)
    with dashboard_db_engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE TABLE batches, audit_log, predictions, machines, model_versions, users RESTART IDENTITY CASCADE"
            )
        )
    session_factory = create_session_factory(dashboard_db_engine)
    with session_factory() as session:
        seed_database(session)
    yield dashboard_db_engine
    with dashboard_db_engine.begin() as conn:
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
        json={"username": username, "password": "DashboardUserPass123!"},
    )
    assert res.status_code == 201
    body = res.json()
    return (
        {"Authorization": f"Bearer {body['access_token']}"},
        uuid.UUID(body["user"]["id"]),
    )


def _band_for_prob(prob: float, threshold: float) -> str:
    if prob >= threshold:
        return "high"
    if prob >= threshold * 0.5:
        return "medium"
    return "low"


def _make_prediction_row(
    *,
    model_version_id: int,
    user_id: uuid.UUID | None,
    machine_id: int | None,
    batch_id: uuid.UUID | None,
    created_at: datetime,
    prob: float,
    threshold: float,
    row_number: int | None = None,
) -> Prediction:
    band = _band_for_prob(prob, threshold)
    return Prediction(
        id=uuid.uuid4(),
        created_at=created_at,
        model_version_id=model_version_id,
        machine_id=machine_id,
        user_id=user_id,
        batch_id=batch_id,
        row_number=row_number,
        type="L",
        air_temperature_k=300.0,
        process_temperature_k=310.0,
        rotational_speed_rpm=1500.0,
        torque_nm=40.0,
        tool_wear_min=50.0,
        failure_probability=prob,
        alert=prob >= threshold,
        risk_band=band,
        threshold_used=threshold,
        warnings={},
    )


def test_dashboard_auth_empty_user_and_days_validation(
    clean_dashboard_db: Engine,
    test_db_url: str,
) -> None:
    _ = clean_dashboard_db
    with _make_client(test_db_url) as client:
        # Unauthenticated -> 401.
        assert client.get("/api/v1/dashboard/summary").status_code == 401

        hdrs, _ = _register_headers(client, "empty_dash_user")

        # Empty user returns 200 (never 404) with zero counts and empty lists.
        empty_res = client.get("/api/v1/dashboard/summary?days=7", headers=hdrs)
        assert empty_res.status_code == 200
        data = empty_res.json()
        assert data["period_days"] == 7
        assert data["timezone"] == "UTC"
        assert data["kpis"] == {
            "total_runs": 0,
            "alerts": 0,
            "alert_rate": 0.0,
            "runs_in_period": 0,
            "alerts_in_period": 0,
            "previous_period_runs": 0,
            "previous_period_alerts": 0,
        }
        assert data["risk_band_counts"] == {"low": 0, "medium": 0, "high": 0}
        assert len(data["daily_series"]) == 7
        assert all(
            pt["runs"] == 0 and pt["alerts"] == 0 and pt["mean_probability"] == 0.0
            for pt in data["daily_series"]
        )
        assert len(data["probability_histogram"]) == 10
        assert all(b["count"] == 0 for b in data["probability_histogram"])
        assert data["alerts_by_machine"] == []
        assert data["top_risk"] == []

        # Boundary values 1 and 90 succeed; outside 1..90 fail with 422.
        assert client.get("/api/v1/dashboard/summary?days=1", headers=hdrs).status_code == 200
        assert client.get("/api/v1/dashboard/summary?days=90", headers=hdrs).status_code == 200
        for bad_days in ("0", "-1", "91", "abc"):
            assert (
                client.get(f"/api/v1/dashboard/summary?days={bad_days}", headers=hdrs).status_code
                == 422
            )


def test_dashboard_sql_matches_python_fixture_isolation_and_gaps(
    clean_dashboard_db: Engine,
    test_db_url: str,
) -> None:
    session_factory = create_session_factory(clean_dashboard_db)
    now_utc = datetime.now(UTC)
    today_utc = now_utc.date()

    with _make_client(test_db_url) as client:
        hdr_a, user_a_id = _register_headers(client, "dash_alice")
        hdr_b, user_b_id = _register_headers(client, "dash_bob")
        model_res = client.get("/api/v1/model")
        assert model_res.status_code == 200
        threshold = float(model_res.json()["summary"]["threshold"])

        # Seed extra machines so we have 9 named machines to test the top-8 cap + Unassigned.
        with session_factory() as session:
            active_model = session.scalar(select(ModelVersion).where(ModelVersion.is_active.is_(True)))
            assert active_model is not None
            for idx in range(1, 5):
                session.add(Machine(name=f"EXTRA-{idx:02d}", machine_type="M", is_demo=False))
            session.flush()

            machines = list(session.scalars(select(Machine).order_by(Machine.id.asc())).all())
            assert len(machines) == 9
            machine_id_to_name = {m.id: m.name for m in machines}

            batch_a = Batch(
                id=uuid.uuid4(),
                user_id=user_a_id,
                filename="fixture_a.csv",
                model_version_id=active_model.id,
                total_rows=12,
                scored_rows=12,
                invalid_rows=0,
                alert_count=9,
                errors_json=[],
            )
            session.add(batch_a)
            session.flush()

            # Build Alice's rows across:
            # - Today (day offset 0)
            # - Gap on day offset -1 (zero runs)
            # - Day offset -2, -4, -6 (inside 7-day window)
            # - Day offset -8, -10 (inside previous 7-day window)
            # - Day offset -25 (older than previous 7-day window)
            alice_specs: list[tuple[int, int, int | None, uuid.UUID | None, float]] = [
                # 9 distinct named machines with alerts in-period (different alert counts) + Unassigned
                (0, 10, machines[0].id, batch_a.id, 0.95),
                (0, 11, machines[0].id, batch_a.id, 0.91),
                (0, 12, machines[0].id, None, 0.89),
                (2, 9, machines[1].id, batch_a.id, 0.88),
                (2, 10, machines[1].id, batch_a.id, 0.84),
                (2, 11, machines[2].id, None, 0.82),
                (2, 12, machines[2].id, batch_a.id, 0.80),
                (4, 8, machines[3].id, batch_a.id, 0.78),
                (4, 9, machines[4].id, batch_a.id, 0.76),
                (4, 10, machines[5].id, batch_a.id, 0.74),
                (6, 7, machines[6].id, None, 0.72),
                (6, 8, machines[7].id, batch_a.id, 0.70),
                # 9th named machine has only 1 alert vs higher-count/earlier-alpha machines;
                # give machines[8] 0.68 alert and make machines[0..7] >= 1 alert (machines[8] excluded by LIMIT 8 + name asc)
                (6, 9, machines[8].id, batch_a.id, 0.68),
                # Unassigned alerts + non-alerts in period
                (0, 14, None, None, 0.86),
                (4, 15, None, batch_a.id, 0.12),
                (6, 16, machines[0].id, None, 0.04),
                (2, 17, machines[1].id, None, 0.35),
                (0, 18, machines[2].id, batch_a.id, 1.0),
                # Previous 7-day period (days ago 8 and 10)
                (8, 12, machines[0].id, None, 0.93),
                (10, 12, machines[1].id, None, 0.15),
                # Outside both current and previous 7-day windows (days ago 25)
                (25, 12, machines[2].id, None, 0.97),
            ]

            alice_records: list[dict[str, Any]] = []
            for idx, (days_ago, hour, m_id, b_id, prob) in enumerate(alice_specs, start=1):
                ts = datetime.combine(today_utc - timedelta(days=days_ago), time(hour, 0), tzinfo=UTC)
                rec = _make_prediction_row(
                    model_version_id=active_model.id,
                    user_id=user_a_id,
                    machine_id=m_id,
                    batch_id=b_id,
                    created_at=ts,
                    prob=prob,
                    threshold=threshold,
                    row_number=idx if b_id else None,
                )
                session.add(rec)
                alice_records.append(
                    {
                        "id": str(rec.id),
                        "created_at": ts,
                        "machine_id": m_id,
                        "machine_name": machine_id_to_name[m_id] if m_id else "Unassigned",
                        "batch_id": str(b_id) if b_id else None,
                        "prob": prob,
                        "alert": prob >= threshold,
                        "band": _band_for_prob(prob, threshold),
                    }
                )

            # User B rows + legacy NULL user rows that MUST be invisible to Alice.
            for other_uid in (user_b_id, None):
                session.add(
                    _make_prediction_row(
                        model_version_id=active_model.id,
                        user_id=other_uid,
                        machine_id=machines[0].id,
                        batch_id=None,
                        created_at=now_utc,
                        prob=0.99,
                        threshold=threshold,
                    )
                )
            session.commit()

        # Fetch Alice's 7-day dashboard summary.
        res = client.get("/api/v1/dashboard/summary?days=7", headers=hdr_a)
        assert res.status_code == 200
        body = res.json()

        # Verify Bob's summary only sees his 1 row (never Alice's).
        bob_res = client.get("/api/v1/dashboard/summary?days=7", headers=hdr_b)
        assert bob_res.status_code == 200
        assert bob_res.json()["kpis"]["total_runs"] == 1

        # Plain-Python ground-truth verification over Alice's fixture rows.
        period_start = datetime.combine(today_utc - timedelta(days=6), time.min, tzinfo=UTC)
        prev_start = period_start - timedelta(days=7)

        in_period = [r for r in alice_records if r["created_at"] >= period_start]
        in_prev = [r for r in alice_records if prev_start <= r["created_at"] < period_start]

        assert body["kpis"]["total_runs"] == len(alice_records)
        assert body["kpis"]["alerts"] == sum(1 for r in alice_records if r["alert"])
        assert body["kpis"]["alert_rate"] == pytest.approx(
            sum(1 for r in alice_records if r["alert"]) / len(alice_records)
        )
        assert body["kpis"]["runs_in_period"] == len(in_period)
        assert body["kpis"]["alerts_in_period"] == sum(1 for r in in_period if r["alert"])
        assert body["kpis"]["previous_period_runs"] == len(in_prev)
        assert body["kpis"]["previous_period_alerts"] == sum(1 for r in in_prev if r["alert"])

        assert body["risk_band_counts"] == {
            "low": sum(1 for r in in_period if r["band"] == "low"),
            "medium": sum(1 for r in in_period if r["band"] == "medium"),
            "high": sum(1 for r in in_period if r["band"] == "high"),
        }

        # Daily series matches UTC grouping + gap day zero fill.
        day_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in in_period:
            day_groups[r["created_at"].date().isoformat()].append(r)

        assert len(body["daily_series"]) == 7
        for offset, pt in enumerate(body["daily_series"]):
            expected_day = (today_utc - timedelta(days=6 - offset)).isoformat()
            assert pt["date"] == expected_day
            grp = day_groups.get(expected_day, [])
            assert pt["runs"] == len(grp)
            assert pt["alerts"] == sum(1 for r in grp if r["alert"])
            expected_mean = (sum(r["prob"] for r in grp) / len(grp)) if grp else 0.0
            assert pt["mean_probability"] == pytest.approx(expected_mean, abs=1e-9)

        # Explicitly verify day offset -1 gap is filled with zeros.
        gap_day = (today_utc - timedelta(days=1)).isoformat()
        gap_entry = next(pt for pt in body["daily_series"] if pt["date"] == gap_day)
        assert gap_entry == {"date": gap_day, "runs": 0, "alerts": 0, "mean_probability": 0.0}

        # Histogram 10 fixed bins match Python binning including prob == 1.0 in last bin.
        py_bins = [0] * 10
        for r in in_period:
            idx = min(9, max(0, math.floor(r["prob"] * 10.0)))
            py_bins[idx] += 1
        assert [b["count"] for b in body["probability_histogram"]] == py_bins

        # Alerts by machine: top 8 named machines + Unassigned.
        named_counts: dict[tuple[int, str], int] = defaultdict(int)
        unassigned_count = 0
        for r in in_period:
            if not r["alert"]:
                continue
            if r["machine_id"] is None:
                unassigned_count += 1
            else:
                named_counts[(r["machine_id"], r["machine_name"])] += 1
        top8_named = sorted(named_counts.items(), key=lambda kv: (-kv[1], kv[0][1]))[:8]
        expected_machines = [
            {"machine_id": m_id, "machine_name": m_name, "alerts": cnt}
            for (m_id, m_name), cnt in top8_named
        ]
        if unassigned_count > 0:
            expected_machines.append(
                {"machine_id": None, "machine_name": "Unassigned", "alerts": unassigned_count}
            )
        expected_machines.sort(
            key=lambda x: (-int(x["alerts"]), x["machine_id"] is None, str(x["machine_name"]))
        )
        assert body["alerts_by_machine"] == expected_machines

        # Top 10 highest-probability runs in period.
        expected_top = sorted(
            in_period, key=lambda r: (-r["prob"], -r["created_at"].timestamp())
        )[:10]
        assert len(body["top_risk"]) == 10
        for got, exp in zip(body["top_risk"], expected_top):
            assert got["id"] == exp["id"]
            assert got["machine_name"] == exp["machine_name"]
            assert got["failure_probability"] == pytest.approx(exp["prob"], abs=1e-9)
            assert got["risk_band"] == exp["band"]
            assert got["source"] == ("batch" if exp["batch_id"] else "single")
            assert got["batch_id"] == exp["batch_id"]


def test_dashboard_query_count_is_constant_no_n_plus_1(
    clean_dashboard_db: Engine,
    test_db_url: str,
) -> None:
    session_factory = create_session_factory(clean_dashboard_db)
    now_utc = datetime.now(UTC)

    with _make_client(test_db_url) as client:
        hdrs, user_id = _register_headers(client, "query_count_user")
        threshold = float(client.get("/api/v1/model").json()["summary"]["threshold"])

        def _insert_runs(count: int) -> None:
            with session_factory() as session:
                active_model = session.scalar(
                    select(ModelVersion).where(ModelVersion.is_active.is_(True))
                )
                machines = list(session.scalars(select(Machine).order_by(Machine.id.asc())).all())
                assert active_model is not None
                for i in range(count):
                    m = machines[i % len(machines)] if i % 4 != 0 else None
                    prob = 0.9 if i % 3 == 0 else 0.1
                    session.add(
                        _make_prediction_row(
                            model_version_id=active_model.id,
                            user_id=user_id,
                            machine_id=m.id if m else None,
                            batch_id=None,
                            created_at=now_utc - timedelta(days=i % 20),
                            prob=prob,
                            threshold=threshold,
                        )
                    )
                session.commit()

        _insert_runs(5)
        app_engine: Engine = client.app.state.engine  # type: ignore[attr-defined]

        recorded_counts: list[int] = []
        statements: list[str] = []

        def _count_listener(conn, cursor, statement, parameters, context, executemany):
            _ = conn, cursor, parameters, context, executemany
            statements.append(statement)

        for batch_add in (0, 80):
            if batch_add > 0:
                _insert_runs(batch_add)
            statements.clear()
            event.listen(app_engine, "before_cursor_execute", _count_listener)
            try:
                resp = client.get("/api/v1/dashboard/summary?days=30", headers=hdrs)
                assert resp.status_code == 200
            finally:
                event.remove(app_engine, "before_cursor_execute", _count_listener)
            recorded_counts.append(len(statements))

        # 5 rows vs 85 rows must execute the exact same constant number of SQL statements (<= 8).
        assert recorded_counts[0] == recorded_counts[1]
        assert recorded_counts[0] <= 8

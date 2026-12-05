from __future__ import annotations

import csv
import io
import os
import uuid
from collections.abc import Generator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import Engine, func, select, text

from mw_api.config import Settings, normalize_database_url
from mw_api.db import connect_with_retry, create_db_engine, create_session_factory
from mw_api.main import create_app
from mw_api.models import AuditLog, Prediction
from mw_api.seeding import seed_database
from mw_ml.inference import Predictor
from mw_ml.schema import RunInput

pytestmark = pytest.mark.db
TEST_JWT_SECRET = "batch-db-test-jwt-secret-at-least-32-bytes-long!"

HEADER = "type,air_temperature_k,process_temperature_k,rotational_speed_rpm,torque_nm,tool_wear_min,machine,run_label"


def _get_test_db_url() -> str:
    settings = Settings()
    raw_test_url = (
        os.environ["TEST_DATABASE_URL"].strip()
        if "TEST_DATABASE_URL" in os.environ
        else settings.test_database_url
    )
    if not raw_test_url:
        pytest.skip("TEST_DATABASE_URL is not set; skipping database batch integration tests.")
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
def batch_db_engine(test_db_url: str) -> Generator[Engine, None, None]:
    cfg = Config(str(Path("backend/alembic.ini")))
    cfg.set_main_option("sqlalchemy.url", test_db_url)
    command.upgrade(cfg, "head")
    engine = create_db_engine(test_db_url)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture()
def clean_batch_db(batch_db_engine: Engine) -> Generator[Engine, None, None]:
    connect_with_retry(batch_db_engine, max_attempts=3)
    with batch_db_engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE TABLE batches, audit_log, predictions, machines, model_versions, users RESTART IDENTITY CASCADE"
            )
        )
    session_factory = create_session_factory(batch_db_engine)
    with session_factory() as session:
        seed_database(session)
    yield batch_db_engine
    with batch_db_engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE TABLE batches, audit_log, predictions, machines, model_versions, users RESTART IDENTITY CASCADE"
            )
        )


def _make_client(db_url: str, **overrides: object) -> TestClient:
    kwargs: dict[str, object] = {
        "database_url": db_url,
        "jwt_secret": TEST_JWT_SECRET,
        "rate_limit": "5000/minute",
        "register_rate_limit": "500/hour",
        "login_rate_limit": "500/minute",
        "batch_rate_limit": "500/hour",
        "_env_file": None,
    }
    kwargs.update(overrides)
    return TestClient(create_app(Settings(**kwargs)))  # type: ignore[arg-type]


def _register_headers(client: TestClient, username: str) -> dict[str, str]:
    res = client.post(
        "/api/v1/auth/register",
        json={"username": username, "password": f"{username}-safe-passphrase"},
    )
    assert res.status_code == 201
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def _upload_csv(
    client: TestClient,
    headers: dict[str, str],
    body: bytes | str,
    *,
    filename: str = "sample.csv",
    content_type: str = "text/csv",
):
    raw = body.encode("utf-8") if isinstance(body, str) else body
    hdrs = {**headers, "Content-Type": content_type}
    return client.post(
        "/api/v1/batches",
        params={"filename": filename},
        content=raw,
        headers=hdrs,
    )


def test_batch_valid_bom_non_bom_parity_sanitization_isolation_and_delete(
    clean_batch_db: Engine,
    test_db_url: str,
) -> None:
    predictor = Predictor.load()

    csv_body = (
        f'{HEADER}\n'
        'L,300.0,310.0,1500,40.0,50,DEMO-001,"=HYPERLINK(""x"")"\n'
        "M,301.5,311.0,1280,72.0,210,DEMO-003,-5"
    )
    bom_bytes = b"\xef\xbb\xbf" + csv_body.encode("utf-8")

    with _make_client(test_db_url) as client:
        # Unauthenticated calls must return 401.
        assert client.post("/api/v1/batches", content=csv_body.encode("utf-8"), headers={"Content-Type": "text/csv"}).status_code == 401
        assert client.get("/api/v1/batches").status_code == 401
        assert client.get("/api/v1/batches/template.csv").status_code == 401

        hdr_a = _register_headers(client, "batch_alice")
        hdr_b = _register_headers(client, "batch_bob")

        # Template endpoint works with Bearer token and returns header + 3 rows.
        tpl_resp = client.get("/api/v1/batches/template.csv", headers=hdr_a)
        assert tpl_resp.status_code == 200
        assert "text/csv" in tpl_resp.headers["content-type"]
        tpl_lines = [line for line in tpl_resp.text.strip().splitlines() if line]
        assert len(tpl_lines) == 4

        # Valid upload without BOM and with unsanitised filename path traversal.
        res_plain = _upload_csv(client, hdr_a, csv_body, filename="../../evil\x00name.csv")
        assert res_plain.status_code == 201
        plain_data = res_plain.json()
        assert plain_data["filename"] == "evilname.csv"
        assert plain_data["total_rows"] == 2
        assert plain_data["scored_rows"] == 2
        assert plain_data["invalid_rows"] == 0
        assert len(plain_data["top_risk_rows"]) == 2

        # Valid upload WITH UTF-8 BOM.
        res_bom = _upload_csv(client, hdr_a, bom_bytes, filename="with_bom.csv")
        assert res_bom.status_code == 201
        bom_id = res_bom.json()["id"]

        # Detail endpoint + filters + sorting + parity check vs Predictor.predict_one.
        detail_resp = client.get(f"/api/v1/batches/{bom_id}?sort=row&order=asc", headers=hdr_a)
        assert detail_resp.status_code == 200
        detail_items = detail_resp.json()["items"]
        assert len(detail_items) == 2
        for item in detail_items:
            single = predictor.predict_one(
                RunInput(
                    type=item["type"],
                    air_temperature_k=item["air_temperature_k"],
                    process_temperature_k=item["process_temperature_k"],
                    rotational_speed_rpm=item["rotational_speed_rpm"],
                    torque_nm=item["torque_nm"],
                    tool_wear_min=item["tool_wear_min"],
                )
            )
            assert item["failure_probability"] == pytest.approx(single.failure_probability, abs=1e-9)
            assert item["alert"] == single.alert
            assert item["risk_band"] == single.risk_band

        # Export CSV checks injection quoting and plain numeric columns.
        export_resp = client.get(f"/api/v1/batches/{bom_id}/export.csv", headers=hdr_a)
        assert export_resp.status_code == 200
        exported_rows = list(csv.DictReader(io.StringIO(export_resp.text)))
        assert len(exported_rows) == 2
        assert exported_rows[0]["run_label"] == "'=HYPERLINK(\"x\")"
        assert exported_rows[1]["run_label"] == "'-5"
        assert not exported_rows[0]["air_temperature_k"].startswith("'")
        assert not exported_rows[0]["failure_probability"].startswith("'")

        # Isolation: user B cannot list, view, export, or delete user A's batch (all 404).
        assert client.get("/api/v1/batches", headers=hdr_b).json()["total"] == 0
        assert client.get(f"/api/v1/batches/{bom_id}", headers=hdr_b).status_code == 404
        assert client.get(f"/api/v1/batches/{bom_id}/export.csv", headers=hdr_b).status_code == 404
        assert client.delete(f"/api/v1/batches/{bom_id}", headers=hdr_b).status_code == 404

        # Verify audit entry stored counts only, no CSV content.
        session_factory = create_session_factory(clean_batch_db)
        with session_factory() as session:
            audit_rows = session.scalars(
                select(AuditLog).where(AuditLog.action == "batch.create")
            ).all()
            assert len(audit_rows) == 2
            for entry in audit_rows:
                assert entry.details["total_rows"] == 2
                assert entry.details["scored_rows"] == 2
                assert "HYPERLINK" not in str(entry.details)

        # Delete removes batch and cascades to child predictions.
        del_resp = client.delete(f"/api/v1/batches/{bom_id}", headers=hdr_a)
        assert del_resp.status_code == 204
        assert client.get(f"/api/v1/batches/{bom_id}", headers=hdr_a).status_code == 404

        with session_factory() as session:
            remaining_preds = int(
                session.scalar(
                    select(func.count())
                    .select_from(Prediction)
                    .where(Prediction.batch_id == uuid.UUID(bom_id))
                )
                or 0
            )
            assert remaining_preds == 0


def test_batch_validation_errors_and_partial_invalid_rows(
    clean_batch_db: Engine,
    test_db_url: str,
) -> None:
    _ = clean_batch_db
    with _make_client(test_db_url) as client:
        hdr = _register_headers(client, "batch_validator")

        # Empty body -> 422.
        assert _upload_csv(client, hdr, "").status_code == 422

        # Non-UTF-8 -> 422.
        assert _upload_csv(client, hdr, b"\xff\xfe\x00\x01").status_code == 422

        # Oversize (> 512 KB) -> 413.
        oversized = b"type,air_temperature_k,process_temperature_k,rotational_speed_rpm,torque_nm,tool_wear_min\n" + (b"a" * (513 * 1024))
        assert _upload_csv(client, hdr, oversized).status_code == 413

        # Missing required column -> 422.
        miss_res = _upload_csv(
            client,
            hdr,
            "type,air_temperature_k,process_temperature_k,rotational_speed_rpm,torque_nm\nL,300,310,1500,40\n",
        )
        assert miss_res.status_code == 422
        assert "tool_wear_min" in miss_res.json()["error"]["message"]

        # Unknown column -> 422.
        unk_res = _upload_csv(client, hdr, f"{HEADER},secret_flag\nL,300,310,1500,40,50,DEMO-001,r1,1\n")
        assert unk_res.status_code == 422
        assert "secret_flag" in unk_res.json()["error"]["message"]

        # Duplicate column -> 422.
        dup_res = _upload_csv(client, hdr, f"{HEADER},type\nL,300,310,1500,40,50,DEMO-001,r1,L\n")
        assert dup_res.status_code == 422
        assert "type" in dup_res.json()["error"]["message"]

        # 1001 rows -> 422.
        too_many = "\n".join([HEADER] + ["L,300,310,1500,40,50,DEMO-001,r"] * 1001)
        assert _upload_csv(client, hdr, too_many).status_code == 422

        # Mixed valid and invalid rows (decimal comma, rpm=20000, unknown machine).
        mixed_csv = (
            f"{HEADER}\n"
            'L,300.0,310.0,1500,"72,5",50,DEMO-001,comma_row\n'
            "L,300.0,310.0,20000,40.0,50,DEMO-001,bad_rpm\n"
            "L,300.0,310.0,1500,40.0,50,NO_SUCH_MACHINE,bad_machine\n"
            "L,300.0,310.0,1500,40.0,50,DEMO-001,good_row"
        )
        mix_res = _upload_csv(client, hdr, mixed_csv)
        assert mix_res.status_code == 201
        mix_body = mix_res.json()
        assert mix_body["total_rows"] == 4
        assert mix_body["scored_rows"] == 1
        assert mix_body["invalid_rows"] == 3
        err_msgs = {e["row"]: (e["field"], e["message"]) for e in mix_body["errors"]}
        assert "use a dot" in err_msgs[1][1].lower()
        assert err_msgs[2][0] == "rotational_speed_rpm"
        assert err_msgs[3][0] == "machine"


def test_batch_quotas_and_rate_limit(
    clean_batch_db: Engine,
    test_db_url: str,
) -> None:
    small_csv = f"{HEADER}\nL,300.0,310.0,1500,40.0,50,DEMO-001,ok\n"

    # Batch quota = 20 per user -> 21st gives 409.
    with _make_client(test_db_url, batch_rate_limit="100/hour") as client:
        hdr = _register_headers(client, "quota_batches_user")
        for i in range(20):
            r = _upload_csv(client, hdr, small_csv, filename=f"b_{i}.csv")
            assert r.status_code == 201
        over = _upload_csv(client, hdr, small_csv, filename="b_21.csv")
        assert over.status_code == 409

    # Stored prediction quota = 10,000 per user -> next batch overflowing 10,000 gives 409.
    with _make_client(test_db_url, batch_rate_limit="100/hour") as client:
        hdr = _register_headers(client, "quota_preds_user")
        rows_1000 = "\n".join([HEADER] + ["L,300.0,310.0,1500,40.0,50,DEMO-001,q"] * 1000)
        for i in range(10):
            r = _upload_csv(client, hdr, rows_1000, filename=f"big_{i}.csv")
            assert r.status_code == 201
        overflow = _upload_csv(client, hdr, small_csv, filename="overflow.csv")
        assert overflow.status_code == 409

    # Per-IP + per-user batch rate limit (default 10/hour) -> 11th returns 429.
    with _make_client(test_db_url, batch_rate_limit="10/hour") as client:
        hdr = _register_headers(client, "rate_batch_user")
        for i in range(10):
            r = _upload_csv(client, hdr, small_csv, filename=f"rl_{i}.csv")
            assert r.status_code == 201
        blocked = _upload_csv(client, hdr, small_csv, filename="rl_11.csv")
        assert blocked.status_code == 429

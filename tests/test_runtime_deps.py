"""Verify backend startup requires only runtime extras (no dev or training packages) and validate CI/Docker artifacts."""

from __future__ import annotations

import ast
import importlib.util
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mw_api.config import Settings
from mw_api.main import create_app

pytestmark = pytest.mark.unit
TEST_JWT_SECRET = "runtime-dep-test-jwt-secret-at-least-32-bytes"

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_RUNTIME_MODULES = {
    "pytest",
    "httpx",
    "ruff",
    "scipy",
    "matplotlib",
    "xgboost",
    "mlflow",
    "yaml",
}


def _imported_top_level_names(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def test_runtime_source_does_not_import_dev_or_training_packages() -> None:
    """Backend and inference modules must not import dev or ml-only training dependencies."""
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = pyproject["project"]["optional-dependencies"]
    assert {"backend", "inference", "ml", "dev"}.issubset(extras.keys())

    runtime_files = list((ROOT / "backend" / "src" / "mw_api").rglob("*.py")) + [
        ROOT / "ml" / "src" / "mw_ml" / "__init__.py",
        ROOT / "ml" / "src" / "mw_ml" / "features.py",
        ROOT / "ml" / "src" / "mw_ml" / "inference.py",
        ROOT / "ml" / "src" / "mw_ml" / "monitoring.py",
        ROOT / "ml" / "src" / "mw_ml" / "schema.py",
    ]
    for path in runtime_files:
        imported = _imported_top_level_names(path)
        overlap = imported & FORBIDDEN_RUNTIME_MODULES
        assert not overlap, f"{path} imports disallowed non-runtime modules: {sorted(overlap)}"


def test_app_startup_and_asgi_without_dev_or_training_deps() -> None:
    """Subprocess check: app imports, starts, and serves /health, /model, /simulate with dev/ml modules blocked."""
    script = """
import asyncio, importlib.abc, json, sys

BLOCKED = {'pytest', 'httpx', 'ruff', 'matplotlib', 'xgboost', 'mlflow'}

class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in BLOCKED:
            raise ModuleNotFoundError(f'Blocked non-runtime dependency: {fullname}')
        return None

sys.meta_path.insert(0, _Blocker())

from mw_api.config import Settings
from mw_api.main import create_app

app = create_app(Settings(database_url=None, jwt_secret='runtime-dep-test-jwt-secret-at-least-32-bytes'))

async def call_asgi(method, path, body=b''):
    status_holder = {}
    chunks = []
    sent = False
    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {'type': 'http.request', 'body': body, 'more_body': False}
        return {'type': 'http.disconnect'}
    async def send(msg):
        if msg['type'] == 'http.response.start':
            status_holder['status'] = msg['status']
        elif msg['type'] == 'http.response.body':
            chunks.append(msg.get('body', b''))
    scope = {
        'type': 'http',
        'asgi': {'version': '3.0'},
        'http_version': '1.1',
        'method': method,
        'scheme': 'http',
        'path': path,
        'raw_path': path.encode(),
        'query_string': b'',
        'headers': [(b'content-type', b'application/json')],
        'client': ('127.0.0.1', 12345),
        'server': ('127.0.0.1', 8000),
    }
    await app(scope, receive, send)
    return status_holder['status'], json.loads(b''.join(chunks).decode('utf-8'))

async def main():
    s1, b1 = await call_asgi('GET', '/health')
    assert s1 == 200 and b1 == {'status': 'ok'}
    s2, b2 = await call_asgi('GET', '/api/v1/model')
    assert s2 == 200 and b2['version'] == 'lgbm-physics-v1'
    payload = json.dumps({
        'type': 'L',
        'air_temperature_k': 300.1,
        'process_temperature_k': 309.8,
        'rotational_speed_rpm': 1532.0,
        'torque_nm': 39.8,
        'tool_wear_min': 115.0,
    }).encode('utf-8')
    s3, b3 = await call_asgi('POST', '/api/v1/simulate', payload)
    assert s3 == 200 and 0.0 <= b3['failure_probability'] <= 1.0

asyncio.run(main())
"""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
    }
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_rate_limit_disabled_for_bench_setting() -> None:
    """RATE_LIMIT_DISABLED_FOR_BENCH=True disables limiter for CI bench while keeping prod defaults intact."""
    default_cfg = Settings(database_url=None, _env_file=None)
    assert default_cfg.rate_limit == "60/minute"
    assert default_cfg.predict_rate_limit == "30/minute"
    assert default_cfg.simulate_rate_limit == "120/minute"
    assert default_cfg.register_rate_limit == "5/hour"
    assert default_cfg.login_rate_limit == "10/minute"
    assert default_cfg.rate_limit_disabled_for_bench is False

    app = create_app(
        Settings(
            database_url=None,
            jwt_secret=TEST_JWT_SECRET,
            rate_limit="1/minute",
            simulate_rate_limit="1/minute",
            rate_limit_disabled_for_bench=True,
        )
    )
    client = TestClient(app)
    body = {
        "type": "L",
        "air_temperature_k": 300.1,
        "process_temperature_k": 309.8,
        "rotational_speed_rpm": 1532.0,
        "torque_nm": 39.8,
        "tool_wear_min": 115.0,
    }
    for _ in range(5):
        resp = client.post("/api/v1/simulate", json=body)
        assert resp.status_code == 200


def test_docker_and_ci_configurations_are_valid() -> None:
    """Validate Dockerfile, .dockerignore, scripts, CI YAML, and DEPLOY_PLAN statically."""
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.11-slim-bookworm" in dockerfile
    assert "ENV PYTHONUNBUFFERED=1" in dockerfile
    assert "PYTHONDONTWRITEBYTECODE=1" in dockerfile
    assert "--no-cache-dir" in dockerfile
    assert "--no-deps ." in dockerfile
    assert "USER appuser" in dockerfile
    assert "HEALTHCHECK" in dockerfile

    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    for excluded in ("data/", "docs/", "tests/", "frontend/", ".env", "mlruns/"):
        assert excluded in dockerignore

    entrypoint_bytes = (ROOT / "docker" / "entrypoint.sh").read_bytes()
    assert b"\r\n" not in entrypoint_bytes, "docker/entrypoint.sh must use LF line endings"
    entrypoint = entrypoint_bytes.decode("utf-8")
    assert "alembic -c backend/alembic.ini upgrade head" in entrypoint
    assert "RUN_MIGRATIONS" in entrypoint
    assert '--workers 1' in entrypoint
    assert "--proxy-headers" in entrypoint
    assert '--forwarded-allow-ips="*"' in entrypoint
    assert "--no-access-log" in entrypoint

    bench_bytes = (ROOT / "scripts" / "bench_docker.sh").read_bytes()
    assert b"\r\n" not in bench_bytes, "scripts/bench_docker.sh must use LF line endings"
    bench = bench_bytes.decode("utf-8")
    assert "/sys/fs/cgroup/memory.peak" in bench
    assert "memory.max_usage_in_bytes" in bench
    assert "docker stats" in bench
    assert "docker image inspect" in bench
    assert "bench-results.json" in bench
    assert "GITHUB_STEP_SUMMARY" in bench
    assert "/api/v1/auth/register" in bench
    assert "/api/v1/auth/login" in bench
    assert "400 * 1024 * 1024" in bench

    if importlib.util.find_spec("yaml") is not None:
        import yaml

        ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
        docker_job = ci["jobs"]["docker-bench"]
        assert docker_job["runs-on"] == "ubuntu-latest"
        assert docker_job["needs"] == "lint-and-test"
        assert "postgres" in docker_job["services"]
        step_runs = "\n".join(str(s.get("run", "")) for s in docker_job["steps"])
        assert "docker build -t machinewatch:ci ." in step_runs
        assert "--network host" in step_runs
        assert "--cpus 0.1" in step_runs
        assert "--memory 512m" in step_runs
        assert "RATE_LIMIT_DISABLED_FOR_BENCH" in step_runs
        assert "JWT_SECRET" in step_runs
        assert "scripts/bench_docker.sh" in step_runs
    else:
        ci_text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        assert "docker-bench:" in ci_text
        assert "ubuntu-latest" in ci_text
        assert "docker build -t machinewatch:ci ." in ci_text
        assert "--cpus 0.1" in ci_text
        assert "--memory 512m" in ci_text
        assert "RATE_LIMIT_DISABLED_FOR_BENCH" in ci_text

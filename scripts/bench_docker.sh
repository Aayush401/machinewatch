#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME="${1:-mw-bench}"
IMAGE_TAG="${2:-machinewatch:ci}"
BASE_URL="${3:-http://127.0.0.1:8000}"
OUTPUT_FILE="${4:-bench-results.json}"
READY_TIMEOUT_S=180

echo "Waiting up to ${READY_TIMEOUT_S}s for ${BASE_URL}/ready ..."
start_epoch=$(python3 -c "import time; print(time.monotonic())")
ready_ok=0

while true; do
  if curl -sf "${BASE_URL}/ready" >/dev/null 2>&1; then
    ready_ok=1
    break
  fi
  elapsed_int=$(python3 -c "import time; print(int(time.monotonic() - ${start_epoch}))")
  if [ "${elapsed_int}" -ge "${READY_TIMEOUT_S}" ]; then
    break
  fi
  sleep 0.5
done

if [ "${ready_ok}" -ne 1 ]; then
  echo "ERROR: ${BASE_URL}/ready did not become ready within ${READY_TIMEOUT_S}s." >&2
  docker logs "${CONTAINER_NAME}" || true
  exit 1
fi

startup_seconds=$(python3 -c "import time; print(round(time.monotonic() - ${start_epoch}, 3))")
echo "Container ready in ${startup_seconds}s"

image_size_bytes=$(docker image inspect "${IMAGE_TAG}" --format '{{.Size}}')
echo "Docker image ${IMAGE_TAG} size: ${image_size_bytes} bytes"

export MW_CONTAINER="${CONTAINER_NAME}"
export MW_IMAGE="${IMAGE_TAG}"
export MW_BASE_URL="${BASE_URL}"
export MW_OUTPUT_FILE="${OUTPUT_FILE}"
export MW_STARTUP_S="${startup_seconds}"
export MW_IMAGE_SIZE_BYTES="${image_size_bytes}"

python3 - <<'PY'
from __future__ import annotations

import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

container = os.environ["MW_CONTAINER"]
image_tag = os.environ["MW_IMAGE"]
base_url = os.environ["MW_BASE_URL"].rstrip("/")
output_file = Path(os.environ["MW_OUTPUT_FILE"])
startup_s = float(os.environ["MW_STARTUP_S"])
image_size_bytes = int(os.environ["MW_IMAGE_SIZE_BYTES"])

MAX_PEAK_MEMORY_BYTES = 400 * 1024 * 1024

sim_payload = json.dumps(
    {
        "type": "L",
        "air_temperature_k": 300.1,
        "process_temperature_k": 309.8,
        "rotational_speed_rpm": 1532.0,
        "torque_nm": 39.8,
        "tool_wear_min": 115.0,
    }
).encode("utf-8")


def post_json(path: str, data: bytes, expected_status: int = 200) -> float:
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read()
            if resp.status != expected_status:
                raise RuntimeError(f"Expected {expected_status} on {path}, got {resp.status}: {body!r}")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"POST {path} failed HTTP {exc.code}: {detail}") from exc
    return (time.perf_counter() - t0) * 1000.0


def post_json_body(path: str, data: bytes, expected_status: int = 200) -> dict:
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = resp.read()
        if resp.status != expected_status:
            raise RuntimeError(f"Expected {expected_status} on {path}, got {resp.status}: {body!r}")
        return json.loads(body.decode("utf-8"))


def parse_size_bytes(token: str) -> int:
    match = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]+)\s*$", token)
    if not match:
        raise ValueError(f"Unparseable memory string: {token!r}")
    val = float(match.group(1))
    unit = match.group(2)
    scale = {
        "B": 1,
        "KiB": 1024,
        "MiB": 1024**2,
        "GiB": 1024**3,
        "kB": 1000,
        "KB": 1000,
        "MB": 1000**2,
        "GB": 1000**3,
    }
    if unit not in scale:
        raise ValueError(f"Unsupported memory unit: {unit!r} in {token!r}")
    return int(round(val * scale[unit]))


print("Sending 20 warm-up requests to POST /api/v1/simulate (with TreeSHAP contributions) ...")
for _ in range(20):
    warmup_body = post_json_body("/api/v1/simulate", sim_payload)
    if "contributions" not in warmup_body or len(warmup_body["contributions"]["features"]) != 6:
        raise RuntimeError(f"Expected 6 TreeSHAP contributions on /simulate, got: {warmup_body}")

sim_latencies_ms: list[float] = []
print("Sending 200 sequential timed requests to POST /api/v1/simulate (with contributions) ...")
for _ in range(200):
    sim_latencies_ms.append(post_json("/api/v1/simulate", sim_payload))

bench_username = f"bench_{uuid.uuid4().hex[:10]}"
bench_password = f"bench-{uuid.uuid4().hex}-passphrase"
auth_payload = json.dumps({"username": bench_username, "password": bench_password}).encode("utf-8")

print(f"Registering ephemeral bench user {bench_username} ...")
reg_resp = post_json_body("/api/v1/auth/register", auth_payload, expected_status=201)
bench_token = reg_resp["access_token"]

login_latencies_ms: list[float] = []
stats_mem_bytes: int | None = None
stats_raw = ""

print("Sending 20 sequential timed requests to POST /api/v1/auth/login ...")
for i in range(20):
    login_latencies_ms.append(post_json("/api/v1/auth/login", auth_payload))
    if i == 9:
        proc = subprocess.run(
            ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", container],
            capture_output=True,
            text=True,
            check=True,
        )
        stats_raw = proc.stdout.strip()
        used_part = stats_raw.split("/")[0].strip()
        stats_mem_bytes = parse_size_bytes(used_part)

# Generate synthetic 1000-row CSV inside schema bounds and time upload + scoring.
csv_lines = ["type,air_temperature_k,process_temperature_k,rotational_speed_rpm,torque_nm,tool_wear_min,run_label"]
for idx in range(1000):
    mtype = ("L", "M", "H")[idx % 3]
    air = 298.0 + (idx % 5) * 0.5
    proc_t = air + 9.5
    rpm = 1350 + (idx % 10) * 25
    torque = 38.0 + (idx % 8) * 3.0
    wear = 10 + (idx % 200)
    csv_lines.append(f"{mtype},{air:.1f},{proc_t:.1f},{rpm},{torque:.1f},{wear},bench_{idx}")
batch_bytes = ("\n".join(csv_lines) + "\n").encode("utf-8")

print("Uploading 1000-row synthetic CSV to POST /api/v1/batches ...")
batch_req = urllib.request.Request(
    f"{base_url}/api/v1/batches?filename=bench_1000.csv",
    data=batch_bytes,
    method="POST",
    headers={
        "Content-Type": "text/csv",
        "Accept": "application/json",
        "Authorization": f"Bearer {bench_token}",
    },
)
t_batch_start = time.perf_counter()
with urllib.request.urlopen(batch_req, timeout=120) as b_resp:
    b_body = json.loads(b_resp.read().decode("utf-8"))
    if b_resp.status != 201:
        raise RuntimeError(f"Expected 201 on batch upload, got {b_resp.status}")
batch_upload_seconds = round(time.perf_counter() - t_batch_start, 3)
batch_scored_rows = int(b_body["scored_rows"])
if batch_scored_rows != 1000:
    raise RuntimeError(f"Expected 1000 scored rows, got {batch_scored_rows}")

if stats_mem_bytes is None:
    raise RuntimeError("Failed to capture docker stats memory sample during login load.")

cgroup_cmd = (
    "if [ -r /sys/fs/cgroup/memory.peak ]; then "
    "echo v2:$(cat /sys/fs/cgroup/memory.peak); "
    "elif [ -r /sys/fs/cgroup/memory/memory.max_usage_in_bytes ]; then "
    "echo v1:$(cat /sys/fs/cgroup/memory/memory.max_usage_in_bytes); "
    "else exit 1; fi"
)
cg_proc = subprocess.run(
    ["docker", "exec", container, "sh", "-c", cgroup_cmd],
    capture_output=True,
    text=True,
    check=True,
)
cg_out = cg_proc.stdout.strip()
cgroup_source, cg_num_str = cg_out.split(":", 1)
cgroup_peak_bytes = int(cg_num_str.strip())

print(f"Cgroup peak after logins ({cgroup_source}): {cgroup_peak_bytes} bytes ({cgroup_peak_bytes / (1024**2):.2f} MiB)")
print(f"Docker stats sample: {stats_raw} -> {stats_mem_bytes} bytes ({stats_mem_bytes / (1024**2):.2f} MiB)")

if cgroup_peak_bytes <= 0 or stats_mem_bytes <= 0:
    print("ERROR: Invalid zero or negative memory measurement.", file=sys.stderr)
    sys.exit(1)

if cgroup_peak_bytes > MAX_PEAK_MEMORY_BYTES:
    print(
        f"ERROR: Cgroup peak memory {cgroup_peak_bytes / (1024**2):.2f} MiB exceeds 400 MiB limit.",
        file=sys.stderr,
    )
    sys.exit(1)

ratio = max(cgroup_peak_bytes, stats_mem_bytes) / min(cgroup_peak_bytes, stats_mem_bytes)
print(f"Memory measurement ratio: {ratio:.3f}x")
if ratio > 3.0:
    print(
        f"ERROR: Cgroup peak ({cgroup_peak_bytes}) and docker stats ({stats_mem_bytes}) "
        f"differ by {ratio:.2f}x (> 3.0x limit).",
        file=sys.stderr,
    )
    sys.exit(1)

sorted_sim = sorted(sim_latencies_ms)
sim_median_ms = round(statistics.median(sorted_sim), 2)
sim_p95_ms = round(sorted_sim[math.ceil(0.95 * len(sorted_sim)) - 1], 2)

sorted_login = sorted(login_latencies_ms)
login_median_ms = round(statistics.median(sorted_login), 2)
login_p95_ms = round(sorted_login[math.ceil(0.95 * len(sorted_login)) - 1], 2)

results = {
    "image_tag": image_tag,
    "image_size_bytes": image_size_bytes,
    "image_size_mb": round(image_size_bytes / (1000**2), 2),
    "startup_seconds": startup_s,
    "warmup_requests": 20,
    "simulate_includes_contributions": True,
    "timed_requests": len(sim_latencies_ms),
    "latency_median_ms": sim_median_ms,
    "latency_p95_ms": sim_p95_ms,
    "login_timed_requests": len(login_latencies_ms),
    "login_median_ms": login_median_ms,
    "login_p95_ms": login_p95_ms,
    "batch_upload_seconds": batch_upload_seconds,
    "batch_scored_rows": batch_scored_rows,
    "cgroup_source": cgroup_source,
    "memory_cgroup_peak_bytes": cgroup_peak_bytes,
    "memory_cgroup_peak_mib": round(cgroup_peak_bytes / (1024**2), 2),
    "memory_docker_stats_bytes": stats_mem_bytes,
    "memory_docker_stats_mib": round(stats_mem_bytes / (1024**2), 2),
    "memory_ratio": round(ratio, 3),
}

output_file.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
print(json.dumps(results, indent=2))

summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
if summary_path:
    table = "\n".join(
        [
            "### Docker Benchmark Results (`--cpus 0.1 --memory 512m`)",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Image size | {results['image_size_mb']} MB ({results['image_size_bytes']} bytes) |",
            f"| Cold startup to `/ready` | {results['startup_seconds']} s |",
            f"| `POST /api/v1/simulate` (with contributions) median (200 reqs) | {results['latency_median_ms']} ms |",
            f"| `POST /api/v1/simulate` (with contributions) p95 (200 reqs) | {results['latency_p95_ms']} ms |",
            f"| `POST /api/v1/auth/login` median (20 reqs) | {results['login_median_ms']} ms |",
            f"| `POST /api/v1/auth/login` p95 (20 reqs) | {results['login_p95_ms']} ms |",
            f"| 1,000-row batch upload (`scored_rows={results['batch_scored_rows']}`) | {results['batch_upload_seconds']} s |",
            f"| Peak memory after logins & batch (cgroup `{cgroup_source}`) | {results['memory_cgroup_peak_mib']} MiB |",
            f"| Memory sample (`docker stats`) | {results['memory_docker_stats_mib']} MiB |",
            f"| Memory measurement ratio | {results['memory_ratio']}x |",
            "",
        ]
    )
    with Path(summary_path).open("a", encoding="utf-8") as fh:
        fh.write(table)
PY

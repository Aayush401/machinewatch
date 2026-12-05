# CI Docker Benchmark (Emulated Resource Limits)

## Test Environment

- **Source run**: first green `docker-bench` CI job on commit `c8cbdaa`
- **Runner**: GitHub-hosted `ubuntu-latest` running `postgres:16` service container on host networking
- **Container resource caps**: `docker run --network host --cpus 0.1 --memory 512m` (emulated low-resource PaaS limits; runtime dependencies only: `[backend,inference]`, single `uvicorn` worker)
- **Measurement script**: `scripts/bench_docker.sh`

## Measured Results

| Metric | Value | Notes |
| --- | --- | --- |
| Docker image size (`machinewatch:ci`) | `180.89 MB` | `python:3.11-slim-bookworm` + `libgomp1` + runtime deps |
| Cold start to `/ready` | `37.591 s` | Includes running `alembic -c backend/alembic.ini upgrade head` at startup |
| `POST /api/v1/simulate` median latency | `98.4 ms` | `200` sequential requests after `20` warm-up requests |
| `POST /api/v1/simulate` p95 latency | `100.3 ms` | `200` sequential requests after `20` warm-up requests |
| Peak memory (`cgroup v2` `/sys/fs/cgroup/memory.peak`) | `158.34 MiB` | Read inside the running container after load |
| Active memory sample (`docker stats`) | `154.1 MiB` | Sampled mid-load (`1.028x` ratio vs. cgroup peak) |

- **Live cold start**: to be measured

## Plain Caveats

- **Not measured on Render itself**: `--cpus 0.1 --memory 512m` comes from personal notes and a third-party reference page, not Render's official documentation. Real hosted behavior differs from a GitHub Actions VM.
- **No database work in `/simulate`**: `POST /api/v1/simulate` runs validation, feature engineering, and LightGBM inference in memory without querying or writing Postgres. Persisted `POST /api/v1/predict` latency will additionally include database network round-trips.
- **Tight median vs. p95 hypothesis**: The near-equal median (`98.4 ms`) and p95 (`100.3 ms`) latency may be caused by CFS CPU throttling at `0.1` CPU per scheduling period (a hypothesis, not measured directly).
- **Additional cold-start latency in production**: The deployed service also incurs Render free-tier instance spin-up (documented up to about a minute) and Neon Postgres free-tier scale-to-zero wakeup (after 5 minutes of inactivity).

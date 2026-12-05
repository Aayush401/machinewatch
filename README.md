# MachineWatch

Portfolio predictive-maintenance ML + full-stack web application built on the public synthetic **AI4I 2020** industrial telemetry dataset (`CC BY 4.0`). It trains and locks a validation-checked LightGBM classifier offline, verifies the serialized artifact by SHA-256 on startup, serves a FastAPI backend, persists scored runs to Postgres, and exposes an interactive React telemetry simulator and run history UI.

*(Production-style engineering portfolio demo — not intended for real industrial maintenance decisions.)*

## Live Demo

- **Web UI (Cloudflare Workers static assets)**: https://machinewatch.ayushchabhadiya1.workers.dev
- **API Docs (Render Docker)**: https://machinewatch-api.onrender.com/docs

> Free-tier hosting sleeps when idle, so the first request after inactivity can take a minute or two while the Render container spins up and Neon Postgres resumes from scale-to-zero.

## Architecture

```mermaid
flowchart LR
  subgraph Offline ["Offline ML Pipeline (ml/)"]
    Raw["AI4I 2020 Dataset"] --> Split["Time-ordered UDI Split (train / val / test)"]
    Split --> Train["CV Tuning & Validation Gate"]
    Train --> Artifact["ml/artifacts/model.joblib + model_manifest.json"]
  end

  Browser["User Browser"] -->|"Static assets (HTTPS)"| CF["Cloudflare Workers Static Assets (frontend/)"]
  Browser -->|"POST /simulate, POST /predict, GET /model"| API["Render Docker Web Service (FastAPI + uvicorn --workers 1)"]
  Artifact -->|"Verified by SHA-256 at startup"| API
  API -->|"SQLAlchemy 2 + Alembic"| DB["Neon Serverless Postgres"]
```

## ML Method

1. **Chronological split with no leakage features**: Split AI4I 2020 (`10,000` rows) strictly by `UDI` order (`6,000` train, `2,000` validation, `2,000` locked test) and dropped `UDI`, `Product ID`, and failure-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) from model inputs ([docs/SPLIT_DESIGN.md](docs/SPLIT_DESIGN.md)).
2. **Stage 2 leakage checks & reference baselines**: Verified 0 exact feature-duplicate rows between train and validation, ran label-shuffle sanity checks, and built Stage 2 baselines (dummy prior and Logistic Regression on `RAW`) ([docs/LEAKAGE_AND_DRIFT_CHECK.md](docs/LEAKAGE_AND_DRIFT_CHECK.md), [docs/BASELINES.md](docs/BASELINES.md)).
3. **Budgeted expanding-window CV & `PHYSICS` features**: Engineered `power_w`, `temp_diff_k`, and `wear_x_torque` interactions and evaluated candidate model families cleanly on `train.csv` expanding folds ([docs/EVAL_PROTOCOL.md](docs/EVAL_PROTOCOL.md), [docs/STAGE3_CV_RESULTS.md](docs/STAGE3_CV_RESULTS.md)).
4. **Pre-registered selection rule**: Locked search spaces, tuning budgets, and a `0.02` PR-AUC simplicity tie-breaker before Stage 4 tuning ([docs/SELECTION_RULE.md](docs/SELECTION_RULE.md)).
5. **Train-only hyperparameter tuning & single validation gate**: Selected LightGBM on `PHYSICS`, verified against the `0.3688` validation PR-AUC gate under `ml/locks/val_confirmation.lock` without refitting on validation ([docs/STAGE4_TUNING_RESULTS.md](docs/STAGE4_TUNING_RESULTS.md), [docs/VAL_CONFIRMATION.md](docs/VAL_CONFIRMATION.md)).
6. **Validation-chosen threshold & calibration check**: Chose the `10:1` FN:FP demo cost-minimizing threshold (`0.3305`) on validation predictions and kept the `uncalibrated` model after Platt scaling did not improve 5-fold validation Brier ([docs/THRESHOLD_CHOICE.md](docs/THRESHOLD_CHOICE.md)).
7. **Single locked test evaluation & block-bootstrap CIs**: Evaluated once on `UDI 8001–10000` behind `ml/locks/test.lock`, computing 95% CIs via `2,000` moving-block bootstrap resamples (`block_length=50`, `seed=0`) ([docs/TEST_PROTOCOL.md](docs/TEST_PROTOCOL.md)).
8. **Disaggregated error analysis**: Reported test recall, precision, calibration, and slice performance by machine type, tool wear tertile, failure-mode flag, and consecutive 500-row blocks ([docs/TEST_RESULTS.md](docs/TEST_RESULTS.md)).

## Test Results (`test.csv`: 2,000 rows, 39 failures)

Copied directly from [docs/TEST_RESULTS.md](docs/TEST_RESULTS.md):

| Model | Thresh | PR-AUC (95% CI) | ROC-AUC (95% CI) | Brier (95% CI) | Recall (95% CI) | Precision (95% CI) |
| --- | ---: | --- | --- | --- | --- | --- |
| Selected LGBM PHYSICS (uncalibrated) [Adopted] | 0.3305 | 0.7349 (0.6036–0.8603) | 0.9393 (0.8708–0.9783) | 0.0091 (0.0051–0.0119) | 0.7179 (0.5641–0.8500) | 0.7000 (0.6098–0.8800) |
| Dummy (prior, Stage 2) | 0.5000 | 0.0195 (0.0130–0.0270) | 0.5000 (0.5000–0.5000) | 0.0196 (0.0137–0.0265) | 0.0000 (0.0000–0.0000) | 0.0000 (0.0000–0.0000) |
| LogReg RAW (Stage 2) | 0.5000 | 0.3847 (0.2626–0.5602) | 0.8848 (0.8119–0.9411) | 0.0308 (0.0238–0.0368) | 0.5641 (0.4390–0.7097) | 0.3235 (0.2206–0.4923) |
| LogReg PHYSICS (Stage 4 best) | 0.5000 | 0.3563 (0.2347–0.4947) | 0.9053 (0.8532–0.9485) | 0.0391 (0.0318–0.0448) | 0.6154 (0.4483–0.7609) | 0.2222 (0.1379–0.3333) |

### Failure-Mode Recall Breakdown

| Failure Mode | Flagged Rows | Actual Failures (`Machine failure=1`) | Detected | Missed | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| TWF | 10 | 10 | 1 | 9 | 0.1000 |
| HDF | 0 | 0 | 0 | 0 | - |
| PWF | 10 | 10 | 10 | 0 | 1.0000 |
| OSF | 21 | 21 | 21 | 0 | 1.0000 |
| RNF | 0 | 0 | 0 | 0 | - |
| No Flag | 2 | 2 | 0 | 2 | 0.0000 |

## Docker Benchmark Summary

Measured in CI under emulated container caps (`--cpus 0.1 --memory 512m` on `ubuntu-latest`, commit `c8cbdaa`) — full details and caveats in [docs/BENCHMARK.md](docs/BENCHMARK.md):

- **Image size**: `180.89 MB` (`python:3.11-slim-bookworm`, runtime extras only)
- **Cold start to `/ready`**: `37.591 s` (includes `alembic upgrade head`)
- **`POST /api/v1/simulate` (200 sequential reqs)**: `98.4 ms` median / `100.3 ms` p95
- **Memory under load**: `158.34 MiB` cgroup v2 peak vs. `154.1 MiB` `docker stats` (`1.028x` ratio)

## Honest Limitations

- **Synthetic dataset with rule-derived labels**: AI4I 2020 was generated from known physical failure thresholds plus random noise; strong discrimination reflects recovery of those rules, not validated performance on a real plant.
- **Small positive count (`39` test failures)**: With `39` failures out of `2,000` test rows, block-bootstrap confidence intervals are wide.
- **Tool-wear and unflagged failures are mostly missed**: Only `1` of `10` `TWF` failures was detected (`9` missed, recall `0.1000`) and `0` of `2` unflagged failures (`No Flag`), reflecting that stochastic wear limits cannot be inferred reliably from instantaneous telemetry alone.
- **Illustrative cost threshold**: The `10:1` FN:FP cost ratio is a demo assumption, not actual financial maintenance cost.
- **Public shared history**: Prediction history and demo machines are shared and unauthenticated until user accounts exist.
- **Single-instance in-memory rate limiting**: `slowapi` uses in-memory per-process counters and would not share state across horizontally scaled backend replicas.
- **Minimal backup retention**: Database state relies solely on Neon Postgres's free-tier point-in-time restore window.
- **Batch storage quotas & synchronous worker**: Batch uploads are capped at `512 KB` / `1,000` rows, `20` batches and `10,000` stored predictions per user ([docs/BATCH_DESIGN.md](docs/BATCH_DESIGN.md)); scoring runs synchronously inside the single `uvicorn` worker, blocking that worker for the duration of batch scoring and inserts.
- **Dashboard UTC scoring timestamps & 90-day cap**: The `/dashboard` route aggregates by server `created_at` (UTC) when runs are scored rather than original sensor timestamps, over a `1–90` day window ([docs/DASHBOARD_DESIGN.md](docs/DASHBOARD_DESIGN.md); screenshots to be added).
- **No ground-truth feedback loop**: Scored runs never receive confirmed post-run failure labels, so real production accuracy/recall cannot be monitored—only univariate input PSI (`>= 30` runs) and prediction score shift against frozen `train.csv`/`val.csv` references ([docs/MONITORING_DESIGN.md](docs/MONITORING_DESIGN.md), [docs/EXPLANATIONS_AND_ROBUSTNESS.md](docs/EXPLANATIONS_AND_ROBUSTNESS.md)).
- **Free-tier cold starts**: Render free-tier web instances sleep when idle (up to ~1 minute wakeup) and Neon scales to zero after 5 minutes of inactivity.
- **Emulated container benchmark**: Docker latency/memory figures were measured under `--cpus 0.1 --memory 512m` on GitHub Actions, not directly on Render.
- **Python patch-version warning**: The model artifact was saved on Python `3.11.9` while the container image uses a newer `3.11.x` Debian Bookworm patch release, so the service logs a patch-version mismatch warning at startup.

## Run Locally

### Backend (Python 3.11+)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[backend,inference]"
Copy-Item .env.example .env  # set DATABASE_URL (plus TEST_DATABASE_URL for DB tests)
alembic -c backend/alembic.ini upgrade head
python -m mw_api.seeding
uvicorn --factory mw_api.main:create_app --host 127.0.0.1 --port 8000
```

### Frontend (Node 22+)

```powershell
cd frontend
npm ci
npm run dev       # Vite dev server on http://localhost:5173 (proxies /api, /health, /ready to :8000)
```

Frontend verification commands:

```powershell
cd frontend
npm run lint
npm run typecheck
npm run build
```

### Tests & Linting

```powershell
pip install -e ".[backend,inference,ml,dev]"
ruff check .
pytest
```

## Repo Map

| Path | Purpose |
| --- | --- |
| `ml/` | Offline ML pipeline (`src/mw_ml/`), train-range stats & manifest (`artifacts/`), and single-shot gates (`locks/`, `splits/`) |
| `backend/` | FastAPI service (`src/mw_api/`), Alembic schema/migrations (`alembic.ini`, `migrations/`), and seed CLI (`scripts/`) |
| `frontend/` | React + TypeScript + Vite SPA, Wrangler static-assets config (`wrangler.jsonc`), design tokens, and pages |
| `docker/` & `Dockerfile` | Backend-only runtime container image and entrypoint (`entrypoint.sh`) |
| `scripts/` | CI Docker benchmark script (`bench_docker.sh`) |
| `tests/` | Unit, inference, Postgres DB, runtime dependency isolation, and frontend quality tests |
| `docs/` | Split/evaluation specs, test results, ADRs, benchmark/perf logs, deployment plan, and third-party notices |
| `.github/workflows/ci.yml` | CI jobs: `lint-and-test`, `frontend`, and `docker-bench` |

## License & Credits

- **Dataset**: AI4I 2020 Predictive Maintenance Dataset — `CC BY 4.0`, S. Matzka (2020), *Explainable Artificial Intelligence for Predictive Maintenance Applications*, DOI `10.24432/C5HS5C` ([docs/DATA_LICENSE.md](docs/DATA_LICENSE.md)).
- **Third-party frontend packages & fonts**: `@fontsource-variable/inter` (`OFL-1.1`), `@fontsource-variable/jetbrains-mono` (`OFL-1.1`), `lucide-react` (`ISC` / `MIT`), `wrangler` (`MIT OR Apache-2.0`) — see [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).

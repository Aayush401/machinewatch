# Architecture & Design Decisions

Record key technical and product decisions here.

## Template

### YYYY-MM-DD — Short Title
- **Date**: YYYY-MM-DD
- **Status**: Proposed | Accepted | Superseded
- **Context**:
- **Decision**:
- **Consequences**:

### ADR-001 — Drop RAW Feature Set in Favor of PHYSICS
- **Date**: 2026-12-05
- **Status**: Accepted
- **Context**: In Stage 3 expanding-window CV on `train.csv` (`docs/STAGE3_CV_RESULTS.md`), `PHYSICS` outperformed `RAW` by more than `0.10` mean PR-AUC across every tree family (`rf`: `0.6831` vs `0.4789`; `xgb`: `0.6869` vs `0.5398`; `lgbm`: `0.6804` vs `0.5107`).
- **Decision**: Drop `RAW` for Stage 4 tuning and evaluate all candidate models (`logreg`, `lgbm`, `xgb`, `rf`) on `PHYSICS` features only.
- **Consequences**: Halves tuning compute and focuses capacity on physically meaningful interactions (`power_w`, `temp_diff_k`, `wear_x_torque`).

### ADR-002 — Pre-Register Stage 4 Selection Rule Before Tuning
- **Date**: 2026-12-05
- **Status**: Accepted
- **Context**: Running hyperparameter search and post-hoc model selection on validation risks overfitting and selection bias.
- **Decision**: Commit the exact search spaces, `ParameterSampler` budget (`20` trials; `10` for `logreg`, `seed=0`), 5-seed finalist CV re-run, `0.02` PR-AUC simplicity tie-breaker (`logreg < lgbm < xgb < rf`), train-only fit policy, and demo cost ratios (`5:1`, `10:1`, `20:1`) in `docs/SELECTION_RULE.md` prior to running any tuning.
- **Consequences**: Enforces an auditable, single-shot validation confirmation via `ml/locks/val_confirmation.lock`.

### ADR-003 — Validation Set Size Caution
- **Date**: 2026-12-05
- **Status**: Accepted
- **Context**: `data/processed/val.csv` (`UDI` 6001–8000) contains only `45` failures out of `2000` rows.
- **Decision**: Use `val.csv` strictly as a one-time confirmation gate against the Stage 2 baseline (`0.3688` PR-AUC) and for Stage 5 threshold calibration, rather than for iterative tuning.
- **Consequences**: Small validation differences (a few percentage points) are treated as sampling noise rather than grounds for re-selection.

### ADR-004 — Commit Fitted Deployment Model Artifact (`ml/artifacts/model.joblib`)
- **Date**: 2026-12-05
- **Status**: Accepted
- **Context**: Deviation from the no-weights rule: 0.4 MB model committed deliberately for deployment; integrity protected by sha256 in manifest.
- **Decision**: Copy the train-only fitted pipeline (`models/selected_model.joblib`) to `ml/artifacts/model.joblib` with a targeted `.gitignore` exception (`!ml/artifacts/model.joblib`, keeping all other `*.joblib` files ignored) and record its SHA-256 digest and metadata in `ml/artifacts/model_manifest.json`.
- **Consequences**: Enables reproducible, self-contained inference and integrity verification before deserializing `joblib` without retraining or exposing `val.csv`/`test.csv`.

### ADR-005 — Neon Serverless Postgres Engine & Cold-Start Retry Policy
- **Date**: 2026-12-05
- **Status**: Accepted
- **Context**: Neon scales compute to zero after inactivity, so the first connection attempt can take several seconds and idle pooled connections can drop.
- **Decision**: Normalize `postgres://` and `postgresql://` URLs to `postgresql+psycopg://`, configure synchronous SQLAlchemy with `pool_pre_ping=True`, `pool_size=2`, `max_overflow=2`, `connect_timeout=10`, and retry `SELECT 1` up to 3 times with short exponential backoff (`0.5s`, `1.0s`).
- **Consequences**: Absorbs cold-start wakeups cleanly while bounding total pool size for serverless connection limits and failing fast into a friendly HTTP `503` when the DB is truly unreachable.

### ADR-006 — In-Memory Rate Limiting via `slowapi` (Single-Instance Scope)
- **Date**: 2026-12-05
- **Status**: Accepted
- **Context**: The API needs per-IP rate limiting (`60/minute` default, `30/minute` on `POST /api/v1/predict`) without introducing a Redis dependency in this stage.
- **Decision**: Use `slowapi` with its default in-memory storage, `SlowAPIMiddleware`, and a synchronous `RateLimitExceeded` exception handler returning the standard `429` JSON error envelope.
- **Consequences**: Simple in-process protection (no external store) for single-instance deployments; limits are per-process and not shared across horizontally scaled replicas (move to Redis-backed storage if scaling beyond one instance).

### ADR-007 — Frontend Stack, Validation Parity, and Validation vs. Test Labelling
- **Date**: 2026-12-05
- **Status**: Accepted
- **Context**: MachineWatch needs a clean, accessible web UI for scoring runs, browsing history, and inspecting model performance without pulling in heavy UI frameworks or misrepresenting validation thresholds as test outcomes.
- **Decision**:
  - **Libraries chosen**: `react-router-dom` for client routing (`/`, `/history`, `/model`), `@tanstack/react-query` for caching/retries/refetch states, `react-hook-form` + `zod` + `@hookform/resolvers` for ergonomic schema-driven forms, and plain CSS with system fonts and CSS variables (no UI kit, CDN, external fonts, or analytics).
  - **Client/server hard-limit parity**: `frontend/src/schemas/runInput.ts` mirrors the exact `RunInput` hard limits in `ml/src/mw_ml/schema.py` (`air 250–350 K`, `process 250–370 K`, `rpm 0–10000`, `torque 0–200 Nm`, `tool wear 0–1000 min`, `process >= air - 5 K`) so users get instant accessible `aria-describedby` feedback while the server remains authoritative (including mapping `422` errors back to fields).
  - **Validation vs. test separation**: `GET /api/v1/model` exposes a strictly regex-parsed `summary` object separating locked test metrics with 95% CIs (`39 failures in the test set`) from `validation_threshold_grid`, and the UI labels the threshold table explicitly as `Validation threshold table (not test results)`.
- **Consequences**: Small runtime footprint (no heavy UI component kit), consistent client/server validation contracts, and honest visual separation between validation threshold selection and locked test evaluation.

### ADR-008 — Ephemeral `/api/v1/simulate`, Non-Persisted Sliders, and Self-Hosted Font/Icon Licensing
- **Date**: 2026-12-05
- **Status**: Accepted
- **Context**: The interactive landing-page simulator fires debounced requests on slider movement. Persisting every intermediate slider tick to Postgres would pollute the prediction history and exhaust database writes, while external font CDNs violate self-hosting constraints.
- **Decision**:
  - **Separate `/api/v1/simulate` endpoint**: Uses the exact `RunInput` schema (no `machine_id`), computes `derived_features` via `mw_ml.features`, runs the startup-loaded `Predictor`, writes nothing to Postgres, and enforces a higher separate in-memory rate limit (`120/minute` vs `30/minute` for persisted `/api/v1/predict`).
  - **No persistence on sliders**: Only explicit form submission on `/score` calls `/api/v1/predict` and records rows in `predictions`.
  - **Self-hosted assets & license audit (`docs/THIRD_PARTY.md`)**: Verified `@fontsource-variable/inter` (`5.3.0`, `OFL-1.1`), `@fontsource-variable/jetbrains-mono` (`5.3.0`, `OFL-1.1`), and `lucide-react` (`1.88.0`, `ISC` / Feather `MIT`) directly from package `LICENSE` files; only the AI4I 2020 dataset (`CC BY 4.0`) is outside MIT/ISC/OFL/Apache and carries footer/docs attribution.
- **Consequences**: Responsive live simulator UX with clean History data, no external CDN font requests, and verified license compliance.

### ADR-009 — Backend-Only Container, Entrypoint Migrations, and Single Worker
- **Date**: 2026-12-05
- **Status**: Accepted
- **Context**: Deploying the FastAPI inference service as a standalone container to a free/constrained PaaS instance (~512 MiB RAM, shared fractional CPU, no pre-deploy hook on free tier) while hosting the React frontend separately on static edge hosting.
- **Decision**:
  - **Backend-only Docker image**: `Dockerfile` + `.dockerignore` copy only `pyproject.toml`, `backend/`, `ml/src`, `ml/artifacts/`, and `docker/entrypoint.sh`, and install only the pinned `backend` and `inference` extras (`pip install --no-cache-dir` + `pip install --no-deps .`), excluding `ml`/`dev` extras, `frontend/`, `data/`, `docs/`, `tests/`, and `.env`.
  - **Migrations at container start**: `docker/entrypoint.sh` runs `alembic -c backend/alembic.ini upgrade head` before `exec uvicorn ...` (skippable via `RUN_MIGRATIONS=0`) because free-tier hosting lacks a pre-deploy step; migrations are idempotent no-ops when already at head.
  - **Single worker (`--workers 1`)**: Avoids duplicating the LightGBM/scikit-learn/pandas memory footprint under a `512m` cap and keeps in-process `slowapi` rate-limit counters consistent within the single container process. Uses `--proxy-headers --forwarded-allow-ips="*"` strictly because the platform reverse proxy is the sole ingress.
- **Consequences**: Small, reproducible runtime image with automatic schema parity on boot and predictable memory headroom under low-memory container limits; horizontal scaling beyond one instance would move migrations to a dedicated release job and rate limiting to Redis.

### ADR-010 — Username-Only Argon2id + Short-Lived Bearer JWT Authentication
- **Date**: 2026-12-05
- **Status**: Accepted
- **Context**: Persisted run history (`predictions`) previously had no user ownership, causing public shared history across visitors. Adding user isolation across separate `workers.dev` and `onrender.com` origins without email infrastructure required a lightweight, stateless-friendly authentication design.
- **Decision**:
  - **Password hashing**: Use `argon2-cffi` directly (`OWASP` minimum `m=19456 KiB`, `t=2`, `p=1`) instead of wrapper libraries, with dummy verification for unknown usernames and a bundled ~100-entry weak-password blocklist.
  - **Bearer JWT without cookies/refresh**: Issue short-lived `HS256` JWTs (`30` minutes default, `sub`/`iat`/`exp`/`jti`) stored in React memory + `sessionStorage` with explicit `Authorization` CORS header and `allow_credentials=False`.
  - **Ownership & Audit**: Scope `predictions` (`user_id` nullable FK with `ON DELETE CASCADE`; legacy `NULL` rows hidden and `404` on cross-user access) and write sanitized `audit_log` entries (`user.register`, `auth.login.success`, `auth.login.failure`, `prediction.create`) without storing passwords, tokens, hashes, or IPs.
- **Consequences**: Clean cross-origin authentication without SMTP or cookie-domain complexity, strict per-user data isolation, and predictable memory footprint (< 400 MiB under CI `--cpus 0.1 --memory 512m`); trade-offs (no password reset, XSS readability of `sessionStorage`, single-instance lockouts) are documented in `docs/AUTH_DESIGN.md`.

### ADR-011 — Synchronous Text/CSV Batch Scoring, Per-User Quotas, and Formula Quoting
- **Date**: 2026-12-05
- **Status**: Accepted
- **Context**: Users need to score multi-row telemetry files (up to 1,000 runs) without adding a background worker queue, multipart library (`python-multipart`), or heavy frontend CSV parsing library.
- **Decision**:
  - **Streaming `text/csv` upload**: Accept raw `text/csv` streamed up to `512 KB` / `1,000` rows, parsed with Python stdlib `csv.reader` and validated row-by-row via `RunInput`, collecting up to `50` errors while scoring all valid rows in one `Predictor.predict_batch` call.
  - **Storage quotas & cascade deletion**: Enforce max `20` batches and `10,000` stored predictions per user (`409` on overflow), with `ON DELETE CASCADE` on `predictions.batch_id` so deleting a batch frees prediction quota immediately.
  - **CSV injection defense & filename sanitisation**: Strip path/control chars from `?filename=` and prefix exported text cells starting with `=`, `+`, `-`, `@`, `\t`, or `\r` with `'`.
- **Consequences**: Zero extra Python or npm dependencies and fast vectorised scoring; uploads hold the single `uvicorn` worker while scoring and persist synchronously (`docs/BATCH_DESIGN.md`).

### ADR-012 — SQL-Aggregated Dashboard Summary and Zero-Library Accessible SVG Charts
- **Date**: 2026-12-05
- **Status**: Accepted
- **Context**: Logged-in users need KPI deltas, daily UTC run/alert trends, probability histograms, machine alert breakdowns, and top-risk links at `/dashboard` without blowing the `< 200 KB` gzip JS budget or pulling raw prediction rows to the client.
- **Decision**:
  - **O(1) Postgres SQL aggregation (`GET /api/v1/dashboard/summary?days=30`)**: Run 5 constant SQL queries scoped strictly by `user_id` and UTC `created_at` (leveraging `ix_predictions_user_created_desc`), returning zeros and empty lists (`200`) for empty users (`docs/DASHBOARD_DESIGN.md`).
  - **Custom SVG chart primitives (`src/components/charts/`)**: Implement `BarChart`, `LineChart`, `Histogram`, `DonutOrStackedBar`, and `Sparkline` using theme CSS tokens, SVG fill patterns, keyboard/focus/touch tooltips, `role="img"` summaries, and a `"View as table"` toggle on every chart, lazy-loaded inside `DashboardPage` (`7.80 kB` gzip).
  - **Honest timestamps & browser demo loader**: Explicitly note that timelines group by UTC scoring time (`created_at`), and generate ~200 synthetic browser rows via `POST /api/v1/batches` in the empty state while enforcing existing account quotas (`409`).
- **Consequences**: Constant query count under row growth, full theme/a11y/reduced-motion parity, and `165.83 kB` total JS gzip (`5.54 kB` CSS gzip) with zero third-party charting dependencies.

### ADR-013 — Native LightGBM TreeSHAP Explanations, Reference Integrity, and Per-User PSI Monitoring
- **Date**: 2026-12-05
- **Status**: Accepted
- **Context**: Users need per-run feature attributions (`"Why this score"`), global importance and covariate shift robustness on `/model`, and per-user input/prediction drift monitoring (`/monitoring`) without introducing `shap` or heavy runtime packages.
- **Decision**:
  - **Booster-native `pred_contrib=True` in `Predictor`**: Compute log-odds contributions directly via the startup-loaded LightGBM `Booster` for `/simulate`, `/predict`, and `GET /api/v1/predictions/{id}/explanation` (`409` on model version mismatch), while leaving `predict_batch` for CSV uploads fast (`include_contributions=False`).
  - **Manifest-pinned `reference_stats.json`**: Record SHA-256 of `ml/artifacts/reference_stats.json` inside `model_manifest.json` and refuse API startup on mismatch or schema failure, mirroring `model.joblib` integrity checks (`docs/EXPLANATIONS_AND_ROBUSTNESS.md`).
  - **SQL PSI with 30-sample minimum (`GET /api/v1/monitoring/summary`)**: Aggregate caller's raw input bin counts and prediction distribution in `O(1)` SQL (`2` queries) against frozen `train.csv` quantile edges and `val.csv` probabilities, withholding PSI verdicts below `30` runs and documenting the lack of ground-truth label feedback (`docs/MONITORING_DESIGN.md`).
- **Consequences**: Zero extra runtime ML dependencies, deterministic TreeSHAP parity (`max_raw_score_diff <= 1e-6`), and strict user isolation across explanations and drift metrics.

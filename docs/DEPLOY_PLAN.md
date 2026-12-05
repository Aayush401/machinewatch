# Deployment Plan

## Architecture

```text
Browser -> Cloudflare Workers static assets (frontend/) -> Render Docker web service (backend + ml/artifacts) -> Neon Postgres
```

- **Frontend (`frontend/`)**: Static Vite/React bundle deployed via **Cloudflare Workers static assets** (`frontend/wrangler.jsonc`, `"directory": "./dist"`, `"not_found_handling": "single-page-application"`, no Worker `"main"` script and no `run_worker_first`). We use Workers static assets rather than classic Cloudflare Pages because it is the Cloudflare dashboard's current default deployment flow.
  - **Free tier facts**: Static asset requests and data bandwidth are free and unlimited/unmetered on the Workers Free plan (static asset hits without `run_worker_first` or a Worker script do not count against the 100,000/day Worker invocation quota); platform limits allow up to 20,000 files per Worker version and up to 25 MiB per file.
- **Backend (`Dockerfile`)**: Backend-only `python:3.11-slim-bookworm` container running FastAPI + `uvicorn` (`--workers 1`) and the locked `lgbm-physics-v1` artifact on a **Render Docker web service** (`https://machinewatch-api.onrender.com`).
- **Database**: Managed serverless **Neon Postgres** accessed over `postgresql+psycopg://` (`sslmode=require`).

## Environment Variables (Names Only)

Never commit or hardcode variable values in the repository; configure them in each platform dashboard:

| Dashboard | Variable Name | Purpose |
|---|---|---|
| Render dashboard | `DATABASE_URL` | Connection string for Neon Postgres (normalized to `postgresql+psycopg://` at startup) |
| Render dashboard | `JWT_SECRET` | Secret key (>= 32 bytes) used to sign/verify HS256 JWTs (startup refuses without it) |
| Render dashboard | `ACCESS_TOKEN_MINUTES` | JWT access token lifetime in minutes (default `30`) |
| Render dashboard | `CORS_ORIGINS` | Allowed frontend origin(s), matching the Cloudflare Workers domain |
| Render dashboard | `PORT` | Listening port injected by Render (default `8000` locally) |
| Render dashboard | `RUN_MIGRATIONS` | Optional entrypoint flag (runs `alembic upgrade head` by default; set `0` to skip) |
| Render dashboard | `RATE_LIMIT` | Optional override for global per-IP rate limit (default `60/minute`) |
| Render dashboard | `PREDICT_RATE_LIMIT` | Optional override for persisted `POST /api/v1/predict` limit (default `30/minute`) |
| Render dashboard | `SIMULATE_RATE_LIMIT` | Optional override for ephemeral `POST /api/v1/simulate` limit (default `120/minute`) |
| Render dashboard | `REGISTER_RATE_LIMIT` | Optional override for `POST /api/v1/auth/register` limit (default `5/hour`) |
| Render dashboard | `LOGIN_RATE_LIMIT` | Optional override for per-IP `POST /api/v1/auth/login` limit (default `10/minute`) |
| Render dashboard | `LOG_LEVEL` | Application log level (default `INFO`) |
| Render dashboard | `DB_CONNECT_TIMEOUT` | Postgres connect timeout in seconds (default `10`) |
| Render dashboard | `DB_RETRY_ATTEMPTS` | Startup/query connection retry attempts for cold starts (default `3`) |
| Cloudflare dashboard | `VITE_API_URL` | Build variable holding the base origin URL of the deployed Render backend service |

*(Leave `RATE_LIMIT_DISABLED_FOR_BENCH` unset / `false` in production; it exists strictly for CI benchmarking.)*

## Resource Limits & Cold-Start Caveats

- **Render emulation caveat**: The CI `docker-bench` container caps (`--cpus 0.1 --memory 512m`) come from personal notes and a third-party reference page, **not** from Render's official documentation. Treat CI timings as a rough low-CPU check rather than an exact replica of Render's runtime.
- **Backend cold-start behaviour**: Free-tier web hosting sleeps when idle, so the first request after inactivity can take **about a minute** while the container boots, checks Alembic head, and verifies the model SHA-256. The UI polls `/ready` with backoff and displays the waking banner during startup.
- **Neon scale-to-zero**: Free-tier Neon Postgres scales compute to zero after **5 minutes** of inactivity; the first database query after an idle period incurs wakeup latency handled by `pool_pre_ping=True`, `connect_timeout=10`, and 3-attempt retry backoff.

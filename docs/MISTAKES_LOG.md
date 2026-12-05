# Mistakes Log

Record mistakes, root causes, and lessons learned here.

## Template

### YYYY-MM-DD — Short Title
- **What happened**:
- **Root cause**:
- **Fix / Prevention**:

### 2026-12-04 — CI failed after adding ML tests
- **What happened**: GitHub Actions CI failed starting with commit `feat: add dataset download, inspection, and time-aware split pipeline` because test imports of `pandas`, `numpy`, and `scikit-learn` failed in CI.
- **Root cause**: The CI environment differed from the local `.venv`: `.github/workflows/ci.yml` ran `pip install -e ".[dev]"` without the `ml` extra, whereas locally `pip install -e ".[ml,dev]"` had already been installed.
- **Fix / Prevention**: Updated `.github/workflows/ci.yml` to run `pip install -e ".[ml,dev]"` and verified `ruff check .` and `pytest` in a fresh temporary venv outside the repository (`C:\work\ci_check_venv`). Rule: **after any dependency change, run the tests in a fresh venv before pushing**.

### 2026-12-05 — `SlowAPIMiddleware` ignored async `RateLimitExceeded` handler
- **What happened**: `test_rate_limiting_429_and_structured_json_logs` received `{"error": "Rate limit exceeded..."}` instead of the standardized `{"error": {"code": "rate_limit_exceeded", ...}}` JSON envelope on `429`.
- **Root cause**: `SlowAPIMiddleware` calls `sync_check_limits`, which explicitly falls back to `_rate_limit_exceeded_handler` if the registered `RateLimitExceeded` handler is an `async def` coroutine function.
- **Fix / Prevention**: Changed `rate_limit_handler` in `backend/src/mw_api/main.py` to a synchronous `def`, restoring the standardized `429` JSON envelope for both middleware and route-decorated limits.

### 2026-12-05 — Script folder import failed under plain `pytest` and CI
- **What happened**: `tests/test_api_db.py` passed locally with `python -m pytest` (because Python prepends `""` / cwd to `sys.path`), but failed with `ModuleNotFoundError: No module named 'backend'` under plain `pytest` and in GitHub Actions CI.
- **Root cause**: `backend/scripts/` is not an installed package (`pyproject.toml` packages only `backend/src` and `ml/src`), so importing `backend.scripts.seed` in tests relies on cwd being on `sys.path`.
- **Fix / Prevention**: Moved seeding logic into `backend/src/mw_api/seeding.py`, made `backend/scripts/seed.py` a thin CLI wrapper, and imported `mw_api.seeding` in `tests/test_api_db.py`. Rule: **always test with plain `pytest` in a fresh venv and run DB tests before log tests.**

### 2026-12-05 — Alembic `fileConfig` silenced application loggers mid-run
- **What happened**: When `tests/test_api_db.py` ran before `tests/test_api_unit.py` and `tests/test_inference.py` in the same `pytest` process, `test_rate_limiting_429_and_structured_json_logs` captured 0 log lines and `test_version_check_behavior` saw empty `caplog.text`, even though both passed when run alone.
- **Root cause**: `backend/migrations/env.py` called `logging.config.fileConfig(config.config_file_name)` with the default `disable_existing_loggers=True`, which disabled pre-existing `mw_api` and `mw_ml.inference` loggers for the rest of the Python process.
- **Fix / Prevention**: Set `disable_existing_loggers=False` in `fileConfig(...)` (and `path_separator = os` in `backend/alembic.ini`), isolated each logging test with its own attached handler + state restoration, and added a regression test asserting `mw_api` stays enabled after in-process `alembic` upgrade. Rule: **always test with plain `pytest` in a fresh venv and run DB tests before log tests.**

### 2026-12-05 — Unprovable `"zero test leakage"` claim in UI copy
- **What happened**: The landing page copy stated `"trained with strict time-ordered splits and zero test leakage"`, which cannot be strictly proved (even chronological splits and label-shuffle sanity checks cannot prove zero leakage absolutely).
- **Root cause**: Marketing-style exaggeration slipped into hero copy instead of sticking strictly to documented split and evaluation facts.
- **Fix / Prevention**: Replaced with `"strict time-ordered splits and a single locked test evaluation"` and audited `frontend/` and `docs/` for `"zero"`, `"perfect"`, `"production-ready"`, and `"guaranteed"` phrasing. Rule: **make a claim only if a document in the repo proves it**.

### 2026-12-05 — Lighthouse was run against the Vite dev server instead of the production build
- **What happened**: Initial Lighthouse measurements were taken against the Vite dev server (`npm run dev`), reporting Performance 40 due to unbundled ESM transforms and HMR overhead rather than production assets.
- **Root cause**: Measuring a development server conflates dev-mode bundling latency with real user bundle cost.
- **Fix / Prevention**: Re-measured against the built production preview (`npm run build` + `npm run preview`, verified against running backend on port `8000`) and logged exact before/after metrics in `docs/PERF_LOG.md`. Rule: **audit the production build, and make a claim only if a document in the repo proves it**.

### 2026-12-05 — Cloudflare dashboard flow used Workers static assets instead of classic Pages
- **What happened**: The initial deployment plan assumed classic Cloudflare Pages, but the Cloudflare dashboard's current default flow deploys static sites through Cloudflare Workers static assets and requires `wrangler.jsonc` before deployment.
- **Root cause**: Dashboard defaults shifted away from classic Pages without first verifying the live deployment flow and config requirements.
- **Fix / Prevention**: Added `frontend/wrangler.jsonc` (`assets.directory = "./dist"`, `not_found_handling = "single-page-application"`, pinned `wrangler` devDependency), verified with `npx wrangler deploy --dry-run`, and updated `docs/DEPLOY_PLAN.md`.

### 2026-12-05 — First live frontend load failed with CORS error
- **What happened**: Opening the newly deployed Cloudflare Workers URL failed API calls with a browser CORS error because `CORS_ORIGINS` on Render had not yet been updated to include the live site origin before testing.
- **Root cause**: `CORS_ORIGINS` on Render still lacked the deployed frontend URL (`https://machinewatch.ayushchabhadiya1.workers.dev`) when testing began.
- **Fix / Prevention**: Rule: **set `CORS_ORIGINS` on the backend host before verifying a deploy, and test the live site in an incognito browser window**.

### 2026-12-05 — Local test rows landed in the production Neon database
- **What happened**: Local integration/manual runs wrote test rows into the production Neon Postgres database because local `.env` `DATABASE_URL` points directly at the production database.
- **Root cause**: Local development shared the same Neon branch/connection string as the deployed service without environment isolation.
- **Fix / Prevention**: Rule: **create and use a separate Neon branch in local `.env` for development and testing before adding authentication**.

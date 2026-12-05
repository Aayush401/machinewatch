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

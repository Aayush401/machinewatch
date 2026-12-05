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

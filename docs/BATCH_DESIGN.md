# Batch CSV Scoring Design (`docs/BATCH_DESIGN.md`)

## Format & Limits
- **Upload endpoint**: `POST /api/v1/batches?filename=<optional>` (`Authorization: Bearer <token>`, `Content-Type: text/csv`, raw request body streamed — no multipart parser dependency).
- **Size & row caps**: Stream stops immediately at **512 KB (`524,288` bytes)** with HTTP `413`; files with `> 1,000` data rows, empty bodies, or header-only CSVs return `422`.
- **Encoding**: Strictly UTF-8 (`utf-8-sig` accepts an optional BOM). Non-UTF-8 payloads return `422`.
- **Headers**:
  - **Required columns (exact names)**: `type`, `air_temperature_k`, `process_temperature_k`, `rotational_speed_rpm`, `torque_nm`, `tool_wear_min`.
  - **Optional columns**: `machine` (must match an existing seeded/registered machine name such as `DEMO-001`), `run_label` (max `64` characters).
  - Duplicate, unknown, or missing required columns reject the entire upload (`422`), naming the offending column(s).

## Validation & Vectorised Scoring
- Each data row runs through the exact `RunInput` Pydantic schema used by `POST /api/v1/predict` (`Type` in `L/M/H`, hard physical limits, and `process_temperature_k >= air_temperature_k - 5`).
- Decimal-comma inputs (such as `72,5`) are caught explicitly and rejected per row (`"use a dot '.' instead of a comma"`).
- Invalid rows are recorded as `{row, field, message}` objects (up to the first `50` errors stored in `batches.errors_json`, while `batches.invalid_rows` counts every invalid row and enforces `scored_rows + invalid_rows = total_rows`).
- Valid rows are scored in **one** vectorised `Predictor.predict_batch` call and persisted together with the `batches` summary row and an audit event `batch.create` (recording counts only — never uploaded CSV text).

## CSV Injection & Filename Sanitisation
- **Uploaded filenames**: Path components (`/` and `\`), control characters, quotes, and semicolons are stripped and truncated to `<= 100` characters before storing or echoing.
- **CSV formula-injection quoting**: On `GET /api/v1/batches/{id}/export.csv`, **every text cell** (`run_label`, `machine`, `type`, `alert`, `risk_band`, `model_version`) beginning with `=`, `+`, `-`, `@`, `\t`, or `\r` is prefixed with a leading single quote (`'`), while numeric fields (`row`, telemetry inputs, `failure_probability`) export as plain numbers.

## Quotas, Rate Limits & Synchronous Execution
- **Per-user storage quotas**: Maximum **`20` batches** and **`10,000` stored predictions** per user (`409 Conflict` if exceeded). Users can delete old batches (`DELETE /api/v1/batches/{id}`, cascading child `predictions`) to reclaim quota.
- **Rate limit**: `10/hour` per IP (`slowapi`) and per user (`429 Too Many Requests`).
- **Isolation**: `GET /api/v1/batches`, `GET /api/v1/batches/{id}`, `export.csv`, and `DELETE` are scoped strictly by `user_id`; cross-user IDs return `404`.
- **Single-worker trade-off**: Uploads are processed synchronously inside the single `uvicorn` worker; scoring a 1,000-row batch holds the worker for the duration of vectorised scoring and DB inserts.

## What Is NOT Covered
- **No antivirus / malware scanning**: Only plain UTF-8 `text/csv` byte decoding and stdlib `csv.reader` parsing occur (`Content-Type` enforced, never executed or stored on disk).
- **No background job queue**: Larger async pipelines (> 1,000 rows or > 512 KB) are intentionally rejected rather than queued.
- **No partial batch retry/edit**: Fix invalid rows locally using the row error list and re-upload or delete the batch.

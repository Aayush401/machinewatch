"""CSV batch parsing, strict validation, filename sanitisation, and safe export helpers."""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import Request
from pydantic import ValidationError

from mw_api.models import Prediction
from mw_ml.schema import MAX_BATCH_ROWS, RunInput

MAX_CSV_BYTES = 512 * 1024
MAX_STORED_ERRORS = 50
MAX_BATCHES_PER_USER = 20
MAX_PREDICTIONS_PER_USER = 10_000
MAX_RUN_LABEL_LEN = 64

REQUIRED_CSV_COLUMNS: tuple[str, ...] = (
    "type",
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
)
OPTIONAL_CSV_COLUMNS: tuple[str, ...] = ("machine", "run_label")
ALLOWED_CSV_COLUMNS: frozenset[str] = frozenset(REQUIRED_CSV_COLUMNS + OPTIONAL_CSV_COLUMNS)
NUMERIC_CSV_COLUMNS: frozenset[str] = frozenset(
    {
        "air_temperature_k",
        "process_temperature_k",
        "rotational_speed_rpm",
        "torque_nm",
        "tool_wear_min",
    }
)

_DECIMAL_COMMA_RE = re.compile(r"^[+-]?\d+,\d+$")
_CSV_INJECTION_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_RUN_INPUT_ALIAS_TO_FIELD: dict[str, str] = {
    field_info.alias or field_name: field_name
    for field_name, field_info in RunInput.model_fields.items()
}

EXPORT_HEADER: tuple[str, ...] = (
    "row",
    "run_label",
    "machine",
    "type",
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
    "failure_probability",
    "alert",
    "risk_band",
    "model_version",
)

TEMPLATE_CSV_TEXT = "\n".join(
    [
        ",".join(REQUIRED_CSV_COLUMNS + OPTIONAL_CSV_COLUMNS),
        "L,300.0,310.0,1500,40.0,50,DEMO-001,sample_normal",
        "M,301.0,310.0,1350,60.0,120,DEMO-003,sample_warm_torque",
        "H,299.0,309.0,1250,65.0,210,DEMO-004,sample_high_wear",
        "",
    ]
)


class PayloadTooLargeError(RuntimeError):
    """Raised when uploaded CSV stream exceeds MAX_CSV_BYTES."""


class CsvValidationError(ValueError):
    """Raised when the CSV file structure, encoding, header, or row limit is invalid."""


@dataclass(slots=True)
class ValidCsvRow:
    """Validated CSV data row ready for vectorized Predictor.predict_batch."""

    row_number: int
    run_input: RunInput
    machine_id: int | None
    run_label: str | None


@dataclass(slots=True)
class ParsedCsvBatch:
    """Parsed CSV result separating valid rows from capped error objects."""

    total_rows: int
    valid_rows: list[ValidCsvRow]
    invalid_row_count: int
    errors: list[dict[str, Any]]


def sanitize_filename(raw_name: str | None, *, default: str = "batch.csv") -> str:
    """Strip paths, control characters, and unsafe header bytes; bound to 100 chars."""
    if not raw_name:
        return default
    # Strip both POSIX and Windows directory components before filtering chars.
    base = Path(raw_name.replace("\\", "/")).name
    cleaned = "".join(
        ch for ch in base if ord(ch) >= 32 and ord(ch) != 127 and ch not in {'"', ";", "/"}
    ).strip()
    if not cleaned or cleaned in {".", ".."}:
        return default
    if len(cleaned) > 100:
        suffix = Path(cleaned).suffix[:16]
        stem = cleaned[: 100 - len(suffix)]
        return f"{stem}{suffix}"
    return cleaned


def sanitize_csv_text(value: Any) -> str:
    """Neutralize spreadsheet formula triggers on exported text cells."""
    if value is None:
        return ""
    text = str(value)
    if text and text[0] in _CSV_INJECTION_PREFIXES:
        return "'" + text
    return text


async def read_csv_stream_limited(
    request: Request,
    *,
    max_bytes: int = MAX_CSV_BYTES,
) -> bytes:
    """Stream request body chunk-by-chunk, failing immediately with 413 over max_bytes."""
    content_length_hdr = request.headers.get("content-length")
    if content_length_hdr is not None:
        try:
            if int(content_length_hdr) > max_bytes:
                raise PayloadTooLargeError(
                    f"CSV payload exceeds maximum size of {max_bytes // 1024} KB."
                )
        except ValueError:
            pass

    buf = bytearray()
    async for chunk in request.stream():
        if not chunk:
            continue
        if len(buf) + len(chunk) > max_bytes:
            raise PayloadTooLargeError(
                f"CSV payload exceeds maximum size of {max_bytes // 1024} KB."
            )
        buf.extend(chunk)
    return bytes(buf)


def parse_and_validate_csv(
    raw_bytes: bytes,
    *,
    machine_map: dict[str, int],
) -> ParsedCsvBatch:
    """Decode UTF-8 CSV (with optional BOM), check headers cleanly, and validate rows."""
    if not raw_bytes or not raw_bytes.strip():
        raise CsvValidationError("Uploaded CSV file is empty.")

    try:
        text = raw_bytes.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError as exc:
        raise CsvValidationError("CSV file must be valid UTF-8 encoded text.") from exc

    reader = csv.reader(io.StringIO(text, newline=""))
    try:
        raw_header = next(reader)
    except StopIteration as exc:
        raise CsvValidationError("Uploaded CSV file is empty.") from exc

    headers = [col.strip() for col in raw_header]
    if not headers or all(col == "" for col in headers):
        raise CsvValidationError("CSV header row is empty.")

    seen: set[str] = set()
    duplicates: list[str] = []
    for col in headers:
        if col in seen and col not in duplicates:
            duplicates.append(col)
        seen.add(col)
    if duplicates:
        raise CsvValidationError(f"Duplicate CSV header column(s): {', '.join(duplicates)}.")

    unknown = [col for col in headers if col not in ALLOWED_CSV_COLUMNS]
    if unknown:
        raise CsvValidationError(f"Unknown CSV column(s): {', '.join(unknown)}.")

    missing = [col for col in REQUIRED_CSV_COLUMNS if col not in seen]
    if missing:
        raise CsvValidationError(f"Missing required CSV column(s): {', '.join(missing)}.")

    col_index = {name: idx for idx, name in enumerate(headers)}

    valid_rows: list[ValidCsvRow] = []
    errors: list[dict[str, Any]] = []
    total_rows = 0
    invalid_row_count = 0

    for row in reader:
        if not row:
            continue
        total_rows += 1
        if total_rows > MAX_BATCH_ROWS:
            raise CsvValidationError(
                f"CSV contains more than {MAX_BATCH_ROWS} data rows (limit is {MAX_BATCH_ROWS})."
            )

        row_errors: list[dict[str, Any]] = []
        if len(row) != len(headers):
            row_errors.append(
                {
                    "row": total_rows,
                    "field": "row",
                    "message": f"Expected {len(headers)} column(s), got {len(row)}.",
                }
            )
            invalid_row_count += 1
            if len(errors) < MAX_STORED_ERRORS:
                errors.extend(row_errors[: MAX_STORED_ERRORS - len(errors)])
            continue

        row_dict = {col: row[idx].strip() for col, idx in col_index.items()}

        machine_id: int | None = None
        if "machine" in row_dict and row_dict["machine"] != "":
            machine_name = row_dict["machine"]
            machine_id = machine_map.get(machine_name)
            if machine_id is None:
                row_errors.append(
                    {
                        "row": total_rows,
                        "field": "machine",
                        "message": f"Unknown machine '{machine_name}'.",
                    }
                )

        run_label: str | None = None
        if "run_label" in row_dict and row_dict["run_label"] != "":
            candidate_label = "".join(
                ch for ch in row_dict["run_label"] if ord(ch) >= 32 and ord(ch) != 127
            )
            if len(candidate_label) > MAX_RUN_LABEL_LEN:
                row_errors.append(
                    {
                        "row": total_rows,
                        "field": "run_label",
                        "message": f"run_label must be at most {MAX_RUN_LABEL_LEN} characters.",
                    }
                )
            else:
                run_label = candidate_label

        run_payload: dict[str, Any] = {"type": row_dict["type"]}
        comma_failed_cols: set[str] = set()
        for num_col in NUMERIC_CSV_COLUMNS:
            raw_val = row_dict[num_col]
            if _DECIMAL_COMMA_RE.match(raw_val):
                comma_failed_cols.add(num_col)
                row_errors.append(
                    {
                        "row": total_rows,
                        "field": num_col,
                        "message": "Invalid decimal separator; use a dot '.' instead of a comma.",
                    }
                )
            else:
                run_payload[num_col] = raw_val

        validated_run: RunInput | None = None
        try:
            validated_run = RunInput.model_validate(run_payload)
        except ValidationError as exc:
            for err in exc.errors():
                loc = err.get("loc", ())
                raw_loc = str(loc[-1]) if loc else "row"
                field_name = _RUN_INPUT_ALIAS_TO_FIELD.get(raw_loc, raw_loc)
                if field_name in comma_failed_cols:
                    continue
                row_errors.append(
                    {
                        "row": total_rows,
                        "field": field_name,
                        "message": str(err.get("msg", "Invalid value.")),
                    }
                )

        if row_errors or validated_run is None:
            invalid_row_count += 1
            for err_item in row_errors:
                if len(errors) < MAX_STORED_ERRORS:
                    errors.append(err_item)
        else:
            valid_rows.append(
                ValidCsvRow(
                    row_number=total_rows,
                    run_input=validated_run,
                    machine_id=machine_id,
                    run_label=run_label,
                )
            )

    if total_rows == 0:
        raise CsvValidationError("CSV contains a header row but no data rows.")

    return ParsedCsvBatch(
        total_rows=total_rows,
        valid_rows=valid_rows,
        invalid_row_count=invalid_row_count,
        errors=errors,
    )


def build_export_csv(
    rows: Sequence[tuple[Prediction, str | None, str]],
) -> str:
    """Serialize batch prediction rows to CSV with formula-injection quoting on text cells."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(EXPORT_HEADER)
    for pred, machine_name, model_version in rows:
        writer.writerow(
            [
                pred.row_number if pred.row_number is not None else "",
                sanitize_csv_text(pred.run_label),
                sanitize_csv_text(machine_name),
                sanitize_csv_text(pred.type),
                pred.air_temperature_k,
                pred.process_temperature_k,
                pred.rotational_speed_rpm,
                pred.torque_nm,
                pred.tool_wear_min,
                pred.failure_probability,
                sanitize_csv_text("true" if pred.alert else "false"),
                sanitize_csv_text(pred.risk_band),
                sanitize_csv_text(model_version),
            ]
        )
    return buf.getvalue()

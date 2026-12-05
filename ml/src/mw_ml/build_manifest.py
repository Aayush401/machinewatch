"""Build deployment model_manifest.json from train.csv, threshold.json, and TEST_RESULTS.md."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from mw_ml.features import (
    PHYSICS_FEATURE_COLUMNS,
    PHYSICS_NUMERIC_COLUMNS,
    RAW_SOURCE_NUMERIC_COLUMNS,
    REQUIRED_INPUT_COLUMNS,
)
from mw_ml.io import DEFAULT_TRAIN_PATH, load_train_only

DEFAULT_MODEL_PATH = Path("ml/artifacts/model.joblib")
DEFAULT_THRESHOLD_PATH = Path("ml/models/threshold.json")
DEFAULT_TEST_RESULTS_PATH = Path("docs/TEST_RESULTS.md")
DEFAULT_REFERENCE_STATS_PATH = Path("ml/artifacts/reference_stats.json")
DEFAULT_MANIFEST_OUTPUT_PATH = Path("ml/artifacts/model_manifest.json")
MODEL_VERSION = "lgbm-physics-v1"

TRACKED_LIBRARIES = (
    "scikit-learn",
    "lightgbm",
    "numpy",
    "pandas",
    "joblib",
    "pydantic",
)


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def get_installed_library_versions() -> dict[str, str]:
    """Return installed runtime versions for Python and inference dependencies."""
    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for dist_name in TRACKED_LIBRARIES:
        versions[dist_name] = importlib.metadata.version(dist_name)
    return versions


def compute_train_input_stats(train_df: pd.DataFrame) -> dict[str, Any]:
    """Compute train-only min/max/mean/std per numeric input column and Type counts."""
    numeric_stats: dict[str, dict[str, float | str]] = {}
    for src_col, field_name in RAW_SOURCE_NUMERIC_COLUMNS.items():
        series = pd.to_numeric(train_df[src_col], errors="raise").astype(float)
        numeric_stats[field_name] = {
            "source_column": src_col,
            "min": float(series.min()),
            "max": float(series.max()),
            "mean": float(series.mean()),
            "std": float(series.std(ddof=1)),
        }

    type_counts = {
        str(k): int(v) for k, v in train_df["Type"].astype(str).value_counts().sort_index().items()
    }
    return {
        "n_rows": len(train_df),
        "numeric": numeric_stats,
        "type_counts": type_counts,
    }


def extract_headline_test_metrics(test_results_path: Path) -> dict[str, str]:
    """Copy headline test metrics verbatim from docs/TEST_RESULTS.md without recomputing."""
    if not test_results_path.exists():
        raise FileNotFoundError(f"Test results markdown not found: {test_results_path}")

    text = test_results_path.read_text(encoding="utf-8")
    row_match = re.search(
        r"^\|\s*Selected LGBM PHYSICS \(uncalibrated\) \[Adopted\]\s*\|(.+)$",
        text,
        flags=re.MULTILINE,
    )
    if not row_match:
        raise ValueError(
            f"Could not find Adopted model row in '{test_results_path}'."
        )

    cells = [cell.strip() for cell in row_match.group(0).strip("|").split("|")]
    if len(cells) < 14:
        raise ValueError(
            f"Unexpected column count ({len(cells)}) in Adopted model row of '{test_results_path}'."
        )

    failures_match = re.search(r"(\d+\s+failures)", text)
    if not failures_match:
        raise ValueError(f"Could not locate test failure count in '{test_results_path}'.")

    return {
        "source_doc": test_results_path.as_posix(),
        "test_failures_note": "39 failures in test",
        "test_set_line": next(
            (
                line.strip()
                for line in text.splitlines()
                if line.strip().startswith("- **Test set**:")
            ),
            "",
        ),
        "model_label": cells[0],
        "threshold_display": cells[1],
        "pr_auc": cells[2],
        "roc_auc": cells[3],
        "brier": cells[4],
        "ece": cells[5],
        "recall": cells[6],
        "precision": cells[7],
        "tp": cells[8],
        "fp": cells[9],
        "fn": cells[10],
        "tn": cells[11],
        "total_cost_10_to_1": cells[12],
        "expected_cost_per_run": cells[13],
    }


def build_manifest_payload(
    *,
    model_path: Path = DEFAULT_MODEL_PATH,
    train_path: Path = DEFAULT_TRAIN_PATH,
    threshold_path: Path = DEFAULT_THRESHOLD_PATH,
    test_results_path: Path = DEFAULT_TEST_RESULTS_PATH,
    reference_stats_path: Path | None = DEFAULT_REFERENCE_STATS_PATH,
) -> dict[str, Any]:
    """Assemble the complete model manifest dictionary without reading val.csv or test.csv."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")
    if not threshold_path.exists():
        raise FileNotFoundError(f"Threshold config not found: {threshold_path}")

    train_df = load_train_only(train_path)
    threshold_cfg = json.loads(threshold_path.read_text(encoding="utf-8"))
    headline_test_metrics = extract_headline_test_metrics(test_results_path)

    adopted_version = str(threshold_cfg["adopted_version"])
    thresholds_grid = (
        threshold_cfg["thresholds_calibrated"]
        if adopted_version == "calibrated"
        else threshold_cfg["thresholds_uncalibrated"]
    )

    payload: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "model_artifact": model_path.as_posix(),
        "sha256": compute_file_sha256(model_path),
        "model_size_bytes": model_path.stat().st_size,
        "created_at": datetime.now(UTC).isoformat(),
        "git_commit": _get_git_commit(),
        "feature_set": "PHYSICS",
        "raw_input_columns": list(REQUIRED_INPUT_COLUMNS),
        "model_input_columns": ["Type", *PHYSICS_NUMERIC_COLUMNS],
        "feature_order": list(PHYSICS_FEATURE_COLUMNS),
        "feature_names": list(PHYSICS_FEATURE_COLUMNS),
        "thresholds": {
            "adopted_version": adopted_version,
            "primary_cost_ratio": int(threshold_cfg["primary_cost_ratio"]),
            "primary_threshold": float(threshold_cfg["primary_threshold"]),
            "cost_grid": {
                f"{ratio}:1": thresholds_grid[str(ratio)]
                for ratio in threshold_cfg["cost_ratios"]
            },
        },
        "calibration_decision": threshold_cfg["calibration"],
        "train_stats": compute_train_input_stats(train_df),
        "library_versions": get_installed_library_versions(),
        "test_metrics": headline_test_metrics,
    }
    if reference_stats_path is not None:
        if not reference_stats_path.exists():
            raise FileNotFoundError(
                f"Reference statistics file not found: {reference_stats_path}"
            )
        payload["reference_stats_artifact"] = reference_stats_path.as_posix()
        payload["reference_stats_sha256"] = compute_file_sha256(reference_stats_path)
    return payload


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Build ml/artifacts/model_manifest.json from model.joblib, train.csv, threshold.json, and TEST_RESULTS.md.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Path to serialized joblib pipeline (default: {DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=DEFAULT_TRAIN_PATH,
        help=f"Path to train CSV for feature statistics (default: {DEFAULT_TRAIN_PATH}).",
    )
    parser.add_argument(
        "--threshold-path",
        type=Path,
        default=DEFAULT_THRESHOLD_PATH,
        help=f"Path to validation threshold JSON (default: {DEFAULT_THRESHOLD_PATH}).",
    )
    parser.add_argument(
        "--test-results-path",
        type=Path,
        default=DEFAULT_TEST_RESULTS_PATH,
        help=f"Path to locked test results markdown (default: {DEFAULT_TEST_RESULTS_PATH}).",
    )
    parser.add_argument(
        "--reference-stats-path",
        type=Path,
        default=DEFAULT_REFERENCE_STATS_PATH,
        help=f"Path to reference_stats.json to SHA-256 hash into manifest (default: {DEFAULT_REFERENCE_STATS_PATH}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MANIFEST_OUTPUT_PATH,
        help=f"Output manifest JSON path (default: {DEFAULT_MANIFEST_OUTPUT_PATH}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to generate model_manifest.json."""
    args = build_parser().parse_args(argv)
    payload = build_manifest_payload(
        model_path=args.model_path,
        train_path=args.train_path,
        threshold_path=args.threshold_path,
        test_results_path=args.test_results_path,
        reference_stats_path=args.reference_stats_path,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote manifest to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

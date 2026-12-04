"""Create a time-aware train/val/test split of the AI4I 2020 dataset with strict guardrails."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_INPUT = Path("data/raw/ai4i2020.csv")
DEFAULT_OUTPUT_DIR = Path("data/processed")
DEFAULT_MANIFEST = Path("ml/splits/split_manifest.json")

TARGET_COLUMN = "Machine failure"
DROP_COLUMNS = ("UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF")

DEFAULT_TRAIN_END = 6000
DEFAULT_VAL_END = 8000
DEFAULT_EXPECTED_TOTAL_ROWS = 10000
DEFAULT_MIN_FAILURES = 30


class SplitGuardrailError(ValueError):
    """Raised when a split design guardrail is violated."""


def compute_sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_split_guardrails(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    expected_total_rows: int = DEFAULT_EXPECTED_TOTAL_ROWS,
    min_failures: int = DEFAULT_MIN_FAILURES,
) -> None:
    """Enforce all time-aware split guardrails before writing split outputs."""
    splits = [("train", train_df), ("val", val_df), ("test", test_df)]

    for name, df in splits:
        if "UDI" not in df.columns:
            raise SplitGuardrailError(f"{name} split is missing required 'UDI' column.")
        if TARGET_COLUMN not in df.columns:
            raise SplitGuardrailError(f"{name} split is missing required '{TARGET_COLUMN}' column.")
        if df.empty:
            raise SplitGuardrailError(f"{name} split is empty.")

        udis = df["UDI"].tolist()
        if len(udis) != len(set(udis)):
            raise SplitGuardrailError(f"{name} split contains duplicate UDI values.")

        sorted_udis = sorted(udis)
        expected_range = list(range(sorted_udis[0], sorted_udis[-1] + 1))
        if sorted_udis != expected_range:
            raise SplitGuardrailError(
                f"{name} split is not a contiguous UDI block: "
                f"range {sorted_udis[0]}..{sorted_udis[-1]} has {len(sorted_udis)} rows, "
                f"expected {len(expected_range)}."
            )
        if udis != sorted_udis:
            raise SplitGuardrailError(f"{name} split is not ordered ascending by UDI.")

    udi_sets = {name: set(df["UDI"].tolist()) for name, df in splits}
    for i, (name_a, _) in enumerate(splits):
        for name_b, _ in splits[i + 1 :]:
            overlap = udi_sets[name_a] & udi_sets[name_b]
            if overlap:
                sample = sorted(overlap)[:5]
                raise SplitGuardrailError(
                    f"Splits {name_a} and {name_b} overlap on {len(overlap)} UDI(s), "
                    f"e.g. {sample}."
                )

    train_max = int(train_df["UDI"].max())
    val_min = int(val_df["UDI"].min())
    val_max = int(val_df["UDI"].max())
    test_min = int(test_df["UDI"].min())
    if not (train_max < val_min and val_max < test_min):
        raise SplitGuardrailError(
            "Split ordering violated (require train < val < test): "
            f"train max={train_max}, val={val_min}..{val_max}, test min={test_min}."
        )

    total_rows = len(train_df) + len(val_df) + len(test_df)
    if total_rows != expected_total_rows:
        raise SplitGuardrailError(
            f"Split row counts sum to {total_rows}, expected {expected_total_rows}."
        )

    for name, df in splits:
        failures = int(df[TARGET_COLUMN].sum())
        if failures < min_failures:
            raise SplitGuardrailError(
                f"{name} split has {failures} failure(s), below minimum {min_failures}."
            )


def build_splits(
    df: pd.DataFrame,
    *,
    train_end: int = DEFAULT_TRAIN_END,
    val_end: int = DEFAULT_VAL_END,
    expected_total_rows: int = DEFAULT_EXPECTED_TOTAL_ROWS,
    min_failures: int = DEFAULT_MIN_FAILURES,
    raw_csv_sha256: str = "",
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Split a DataFrame by UDI boundaries, enforce guardrails, and drop leakage columns."""
    required_cols = {*DROP_COLUMNS, TARGET_COLUMN}
    missing = sorted(required_cols - set(df.columns))
    if missing:
        raise SplitGuardrailError(f"Input DataFrame is missing required columns: {missing}")

    if not (train_end < val_end):
        raise SplitGuardrailError(
            f"Invalid split boundaries: train_end ({train_end}) must be < val_end ({val_end})."
        )

    ordered = df.sort_values("UDI").reset_index(drop=True)
    train_raw = ordered[ordered["UDI"] <= train_end].copy()
    val_raw = ordered[(ordered["UDI"] > train_end) & (ordered["UDI"] <= val_end)].copy()
    test_raw = ordered[ordered["UDI"] > val_end].copy()

    validate_split_guardrails(
        train_raw,
        val_raw,
        test_raw,
        expected_total_rows=expected_total_rows,
        min_failures=min_failures,
    )

    feature_columns = [
        col for col in ordered.columns if col not in DROP_COLUMNS and col != TARGET_COLUMN
    ]

    manifest: dict[str, Any] = {
        "raw_csv_sha256": raw_csv_sha256,
        "target_column": TARGET_COLUMN,
        "dropped_columns": list(DROP_COLUMNS),
        "feature_columns": feature_columns,
        "udi_ranges": {
            "train": {"min": int(train_raw["UDI"].min()), "max": int(train_raw["UDI"].max())},
            "val": {"min": int(val_raw["UDI"].min()), "max": int(val_raw["UDI"].max())},
            "test": {"min": int(test_raw["UDI"].min()), "max": int(test_raw["UDI"].max())},
        },
        "row_counts": {
            "train": len(train_raw),
            "val": len(val_raw),
            "test": len(test_raw),
            "total": len(train_raw) + len(val_raw) + len(test_raw),
        },
        "failure_counts": {
            "train": int(train_raw[TARGET_COLUMN].sum()),
            "val": int(val_raw[TARGET_COLUMN].sum()),
            "test": int(test_raw[TARGET_COLUMN].sum()),
            "total": int(
                train_raw[TARGET_COLUMN].sum()
                + val_raw[TARGET_COLUMN].sum()
                + test_raw[TARGET_COLUMN].sum()
            ),
        },
    }

    splits = {
        "train": train_raw.drop(columns=list(DROP_COLUMNS)).reset_index(drop=True),
        "val": val_raw.drop(columns=list(DROP_COLUMNS)).reset_index(drop=True),
        "test": test_raw.drop(columns=list(DROP_COLUMNS)).reset_index(drop=True),
    }
    return splits, manifest


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Build time-aware train/val/test CSV splits and split_manifest.json.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Input raw CSV path (default: {DEFAULT_INPUT}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for train/val/test CSVs (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help=f"Output path for split manifest JSON (default: {DEFAULT_MANIFEST}).",
    )
    parser.add_argument(
        "--train-end",
        type=int,
        default=DEFAULT_TRAIN_END,
        help=f"Inclusive upper UDI bound for train split (default: {DEFAULT_TRAIN_END}).",
    )
    parser.add_argument(
        "--val-end",
        type=int,
        default=DEFAULT_VAL_END,
        help=f"Inclusive upper UDI bound for val split (default: {DEFAULT_VAL_END}).",
    )
    parser.add_argument(
        "--expected-total-rows",
        type=int,
        default=DEFAULT_EXPECTED_TOTAL_ROWS,
        help=f"Expected total row count across all splits (default: {DEFAULT_EXPECTED_TOTAL_ROWS}).",
    )
    parser.add_argument(
        "--min-failures",
        type=int,
        default=DEFAULT_MIN_FAILURES,
        help=f"Minimum failures required in each split (default: {DEFAULT_MIN_FAILURES}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for building splits."""
    args = build_parser().parse_args(argv)
    if not args.input.exists():
        raise FileNotFoundError(f"Input CSV not found: {args.input}")

    df = pd.read_csv(args.input)
    raw_sha256 = compute_sha256(args.input)
    splits, manifest = build_splits(
        df,
        train_end=args.train_end,
        val_end=args.val_end,
        expected_total_rows=args.expected_total_rows,
        min_failures=args.min_failures,
        raw_csv_sha256=raw_sha256,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, split_df in splits.items():
        out_path = args.output_dir / f"{split_name}.csv"
        split_df.to_csv(out_path, index=False)

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote splits to {args.output_dir}")
    print(f"Wrote manifest to {args.manifest}")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

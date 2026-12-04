"""Inspect the raw AI4I 2020 dataset and write factual diagnostics to docs/DATA_INSPECTION.md."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

DEFAULT_INPUT = Path("data/raw/ai4i2020.csv")
DEFAULT_OUTPUT = Path("docs/DATA_INSPECTION.md")
FAILURE_MODES = ("TWF", "HDF", "PWF", "OSF", "RNF")
TARGET_COL = "Machine failure"
NUMERIC_FEATURES = (
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)


def inspect_dataframe(df: pd.DataFrame) -> str:
    """Compute factual inspection statistics from the raw DataFrame as markdown."""
    ordered = df.sort_values("UDI").reset_index(drop=True)
    n_rows, n_cols = ordered.shape

    udi_values = ordered["UDI"].tolist()
    udi_contiguous = udi_values == list(range(1, 10001))
    product_id_unique = bool(ordered["Product ID"].is_unique)
    duplicate_rows = int(ordered.duplicated().sum())

    type_counts = ordered["Type"].value_counts()
    total_failures = int(ordered[TARGET_COL].sum())
    failure_rate = total_failures / n_rows if n_rows else 0.0

    mode_counts = {mode: int(ordered[mode].sum()) for mode in FAILURE_MODES}
    modes_or = ordered[list(FAILURE_MODES)].any(axis=1).astype(int)
    mismatch_mask = ordered[TARGET_COL] != modes_or
    mismatches = ordered.loc[mismatch_mask, ["UDI", TARGET_COL, *FAILURE_MODES]]

    air_lag1 = float(ordered["Air temperature [K]"].autocorr(lag=1))
    proc_lag1 = float(ordered["Process temperature [K]"].autocorr(lag=1))

    ordered_blocks = ordered.copy()
    ordered_blocks["block"] = pd.qcut(ordered_blocks["UDI"], q=10, labels=False) + 1

    lines: list[str] = [
        "# AI4I 2020 Data Inspection",
        "",
        "Generated directly from `data/raw/ai4i2020.csv`.",
        "",
        "## Overview",
        f"- **Shape**: {n_rows} rows x {n_cols} columns",
        f"- **Duplicate rows**: {duplicate_rows}",
        (
            f"- **UDI contiguous 1..10000**: {'yes' if udi_contiguous else 'no'} "
            f"(min={ordered['UDI'].min()}, max={ordered['UDI'].max()}, "
            f"nunique={ordered['UDI'].nunique()})"
        ),
        (
            f"- **Product ID unique**: {'yes' if product_id_unique else 'no'} "
            f"({ordered['Product ID'].nunique()} / {n_rows})"
        ),
        f"- **Overall failure count**: {total_failures} / {n_rows} ({failure_rate:.4%})",
        "",
        "## Column Dtypes & Missing Values",
        "| Column | Dtype | Missing |",
        "| --- | --- | ---: |",
    ]
    for col in ordered.columns:
        lines.append(f"| {col} | `{ordered[col].dtype}` | {int(ordered[col].isna().sum())} |")

    lines.extend(["", "## Type Counts", "| Type | Count |", "| --- | ---: |"])
    for machine_type, count in type_counts.items():
        lines.append(f"| {machine_type} | {int(count)} |")

    lines.extend(
        [
            "",
            "## Failure Mode Counts",
            "| Failure Mode | Count | Share of Rows |",
            "| --- | ---: | ---: |",
        ]
    )
    for mode, count in mode_counts.items():
        lines.append(f"| {mode} | {count} | {count / n_rows:.4%} |")

    lines.extend(
        [
            "",
            "## Target vs OR of Failure Modes",
            (
                f"- **`Machine failure` == (TWF | HDF | PWF | OSF | RNF)**: "
                f"{'yes' if mismatches.empty else 'no'}"
            ),
            f"- **Mismatch row count**: {len(mismatches)}",
            f"- **Mismatch UDI values**: {mismatches['UDI'].tolist()}",
        ]
    )
    if not mismatches.empty:
        lines.extend(
            [
                "",
                "| UDI | Machine failure | TWF | HDF | PWF | OSF | RNF |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for _, row in mismatches.iterrows():
            lines.append(
                f"| {int(row['UDI'])} | {int(row[TARGET_COL])} | "
                f"{int(row['TWF'])} | {int(row['HDF'])} | {int(row['PWF'])} | "
                f"{int(row['OSF'])} | {int(row['RNF'])} |"
            )

    lines.extend(
        [
            "",
            "## Temperature Lag-1 Autocorrelation (Ordered by UDI)",
            f"- **Air temperature [K] lag-1 autocorr**: {air_lag1:.6f}",
            f"- **Process temperature [K] lag-1 autocorr**: {proc_lag1:.6f}",
            "",
            "## Failure Rate & Numeric Feature Means Across 10 Equal UDI Blocks",
            (
                "| Block | UDI Range | Rows | Failures | Failure Rate | "
                + " | ".join(NUMERIC_FEATURES)
                + " |"
            ),
            "| ---: | --- | ---: | ---: | ---: | "
            + " | ".join(["---:"] * len(NUMERIC_FEATURES))
            + " |",
        ]
    )

    for block_id, group in ordered_blocks.groupby("block", sort=True):
        udi_range = f"{int(group['UDI'].min())}..{int(group['UDI'].max())}"
        block_failures = int(group[TARGET_COL].sum())
        block_rate = block_failures / len(group)
        means = " | ".join(f"{group[col].mean():.4f}" for col in NUMERIC_FEATURES)
        lines.append(
            f"| {int(block_id)} | {udi_range} | {len(group)} | {block_failures} | "
            f"{block_rate:.4%} | {means} |"
        )

    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Inspect data/raw/ai4i2020.csv and write docs/DATA_INSPECTION.md.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Path to raw CSV (default: {DEFAULT_INPUT}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Path to write markdown report (default: {DEFAULT_OUTPUT}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for dataset inspection."""
    args = build_parser().parse_args(argv)
    if not args.input.exists():
        raise FileNotFoundError(f"Input CSV not found: {args.input}")

    df = pd.read_csv(args.input)
    report = inspect_dataframe(df)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

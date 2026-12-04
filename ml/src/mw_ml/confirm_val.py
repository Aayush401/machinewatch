"""One-time validation confirmation with lock file and cost-sensitivity thresholds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from mw_ml.features import build_model_input_frame
from mw_ml.io import DEFAULT_TRAIN_PATH, DEFAULT_VAL_PATH, TARGET_COLUMN, load_train_val
from mw_ml.metrics import compute_binary_metrics
from mw_ml.pipelines import build_pipeline

DEFAULT_SELECTED_CONFIG_PATH = Path("ml/models/selected_config.json")
DEFAULT_LOCK_PATH = Path("ml/locks/val_confirmation.lock")
DEFAULT_MODEL_PATH = Path("models/selected_model.joblib")
DEFAULT_OUTPUT_PATH = Path("docs/VAL_CONFIRMATION.md")
STAGE2_LOGREG_VAL_PR_AUC = 0.3688
COST_RATIOS = (5, 10, 20)


class ValidationLockError(RuntimeError):
    """Raised when validation confirmation has already been locked."""


def compute_cost_sensitivity(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_ratios: tuple[int, ...] = COST_RATIOS,
) -> list[dict[str, float | int]]:
    """Find optimal validation threshold per FN:FP cost ratio (1 false alarm = cost 1)."""
    unique_probs = np.unique(y_prob)
    candidates = np.unique(np.concatenate([unique_probs, np.array([0.5, 1.0 + 1e-12])]))

    rows: list[dict[str, float | int]] = []
    for ratio in cost_ratios:
        best: dict[str, float | int] | None = None
        for thresh in candidates:
            y_pred = (y_prob >= thresh).astype(int)
            tp = int(np.sum((y_true == 1) & (y_pred == 1)))
            fp = int(np.sum((y_true == 0) & (y_pred == 1)))
            fn = int(np.sum((y_true == 1) & (y_pred == 0)))
            total_cost = ratio * fn + fp
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

            candidate = {
                "cost_ratio": ratio,
                "threshold": float(min(thresh, 1.0)),
                "total_cost": int(total_cost),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": float(precision),
                "recall": float(recall),
            }
            if best is None or int(candidate["total_cost"]) < int(best["total_cost"]):
                best = candidate
        assert best is not None
        rows.append(best)
    return rows


def run_validation_confirmation(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    selected_config: dict[str, Any],
    lock_path: Path = DEFAULT_LOCK_PATH,
    model_output_path: Path = DEFAULT_MODEL_PATH,
) -> tuple[dict[str, float], list[dict[str, float | int]], bool, float]:
    """Fit selected config on train ONLY, score val ONCE, lock, and save fitted model."""
    if lock_path.exists():
        raise ValidationLockError(
            f"Validation confirmation already ran and is locked at '{lock_path}'. "
            "Refusing to re-run validation without a written deviation."
        )

    model_name = str(selected_config["model"])
    feature_set = str(selected_config["feature_set"])
    seed = int(selected_config.get("seed", 0))
    params = dict(selected_config.get("params", {}))

    x_train = build_model_input_frame(train_df, feature_set=feature_set)
    y_train = train_df[TARGET_COLUMN].astype(int).to_numpy()
    x_val = build_model_input_frame(val_df, feature_set=feature_set)
    y_val = val_df[TARGET_COLUMN].astype(int).to_numpy()

    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    spw = float(neg / pos) if pos > 0 else 1.0

    pipeline = build_pipeline(
        model_name,
        feature_set,
        seed=seed,
        scale_pos_weight=spw,
        model_params=params,
    )
    pipeline.fit(x_train, y_train)

    y_val_prob = pipeline.predict_proba(x_val)[:, 1]
    val_metrics = compute_binary_metrics(y_val, y_val_prob)
    cost_rows = compute_cost_sensitivity(y_val, y_val_prob)
    passed = val_metrics["pr_auc"] >= STAGE2_LOGREG_VAL_PR_AUC

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_output_path)
    model_size_mb = model_output_path.stat().st_size / (1024.0 * 1024.0)

    lock_payload = {
        "locked": True,
        "model": model_name,
        "feature_set": feature_set,
        "val_pr_auc": val_metrics["pr_auc"],
        "val_roc_auc": val_metrics["roc_auc"],
        "val_brier": val_metrics["brier"],
        "passed_gate": passed,
    }
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(lock_payload, indent=2) + "\n", encoding="utf-8")

    return val_metrics, cost_rows, passed, model_size_mb


def format_confirmation_markdown(
    *,
    selected_config: dict[str, Any],
    val_metrics: dict[str, float],
    cost_rows: list[dict[str, float | int]],
    passed: bool,
    model_size_mb: float,
    model_path: Path,
    lock_path: Path,
    n_train: int,
    n_val: int,
    val_failures: int,
) -> str:
    """Format one-time validation confirmation report."""
    verdict = "PASSED" if passed else "FAILED"
    default_10 = next(r for r in cost_rows if int(r["cost_ratio"]) == 10)
    lines = [
        "# Stage 4 One-Time Validation Confirmation",
        "",
        f"- **Selected model**: `{selected_config['model']}` on `{selected_config['feature_set']}`",
        f"- **Fit policy**: Trained on `train.csv` ONLY ({n_train} rows; no refit on train+val).",
        f"- **Validation set**: `val.csv` ({n_val} rows, {val_failures} failures).",
        f"- **Model artifact**: `{model_path}` ({model_size_mb:.3f} MB, gitignored).",
        f"- **Lock file**: `{lock_path}`",
        f"- **Gate vs Stage 2 LogReg RAW ({STAGE2_LOGREG_VAL_PR_AUC:.4f} PR-AUC)**: **{verdict}**",
        "",
        "## Validation Metrics",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| PR-AUC | {val_metrics['pr_auc']:.4f} |",
        f"| ROC-AUC | {val_metrics['roc_auc']:.4f} |",
        f"| Brier score | {val_metrics['brier']:.4f} |",
        f"| Recall @ Precision >= 0.5 | {val_metrics['recall_at_precision_0_5']:.4f} |",
        f"| Recall @ 0.5 | {val_metrics['recall_at_0_5']:.4f} |",
        f"| Precision @ 0.5 | {val_metrics['precision_at_0_5']:.4f} |",
        "",
        "## Demo Cost-Sensitivity Thresholds on Validation",
        "Demo assumptions (missed failure cost = ratio x false alarm cost; 1 false alarm = 1 unit):",
        "",
        "| Cost Ratio (FN:FP) | Chosen Threshold | Total Cost | TP | FP | FN | Precision | Recall |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in cost_rows:
        lines.append(
            f"| {int(row['cost_ratio'])}:1 | {float(row['threshold']):.4f} | "
            f"{int(row['total_cost'])} | {int(row['tp'])} | {int(row['fp'])} | "
            f"{int(row['fn'])} | {float(row['precision']):.4f} | {float(row['recall']):.4f} |"
        )

    lines.extend(
        [
            "",
            "## Honest Reading",
            (
                f"With the 10:1 demo cost ratio, the validation-optimal threshold is "
                f"`{float(default_10['threshold']):.4f}` (recall `{float(default_10['recall']):.4f}`, "
                f"precision `{float(default_10['precision']):.4f}`). Because `val.csv` contains only "
                f"{val_failures} failures, differences of a few percentage points or a couple of "
                "misclassified rows reflect small-sample noise."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Run one-time Stage 4 validation confirmation (guarded by lock file).",
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=DEFAULT_TRAIN_PATH,
        help=f"Path to train CSV (default: {DEFAULT_TRAIN_PATH}).",
    )
    parser.add_argument(
        "--val-path",
        type=Path,
        default=DEFAULT_VAL_PATH,
        help=f"Path to validation CSV (default: {DEFAULT_VAL_PATH}).",
    )
    parser.add_argument(
        "--selected-config",
        type=Path,
        default=DEFAULT_SELECTED_CONFIG_PATH,
        help=f"Selected config JSON path (default: {DEFAULT_SELECTED_CONFIG_PATH}).",
    )
    parser.add_argument(
        "--lock-path",
        type=Path,
        default=DEFAULT_LOCK_PATH,
        help=f"Lock file path (default: {DEFAULT_LOCK_PATH}).",
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Fitted model output path (default: {DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Markdown confirmation output path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for one-time validation confirmation."""
    args = build_parser().parse_args(argv)
    if args.lock_path.exists():
        raise ValidationLockError(
            f"Validation confirmation already ran and is locked at '{args.lock_path}'."
        )
    if not args.selected_config.exists():
        raise FileNotFoundError(f"Selected config not found: {args.selected_config}")

    selected_config = json.loads(args.selected_config.read_text(encoding="utf-8"))
    train_df, val_df = load_train_val(args.train_path, args.val_path)
    val_metrics, cost_rows, passed, model_size_mb = run_validation_confirmation(
        train_df,
        val_df,
        selected_config=selected_config,
        lock_path=args.lock_path,
        model_output_path=args.model_output,
    )

    default_10 = next(r for r in cost_rows if int(r["cost_ratio"]) == 10)
    selected_config["threshold_10_to_1"] = float(default_10["threshold"])
    selected_config["val_metrics"] = val_metrics
    selected_config["passed_val_gate"] = passed
    args.selected_config.write_text(
        json.dumps(selected_config, indent=2) + "\n",
        encoding="utf-8",
    )

    report = format_confirmation_markdown(
        selected_config=selected_config,
        val_metrics=val_metrics,
        cost_rows=cost_rows,
        passed=passed,
        model_size_mb=model_size_mb,
        model_path=args.model_output,
        lock_path=args.lock_path,
        n_train=len(train_df),
        n_val=len(val_df),
        val_failures=int(val_df[TARGET_COLUMN].sum()),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

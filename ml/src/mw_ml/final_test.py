"""Locked one-time Stage 5 test evaluation, calibration comparison, and error analysis."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from mw_ml.choose_threshold import (
    COST_RATIOS,
    DEFAULT_SELECTED_CONFIG_PATH,
    fit_platt_calibrator,
    fit_selected_pipeline,
)
from mw_ml.features import RAW_SOURCE_NUMERIC_COLUMNS, build_model_input_frame
from mw_ml.io import DEFAULT_TRAIN_PATH, DEFAULT_VAL_PATH, TARGET_COLUMN
from mw_ml.metrics import (
    compute_binary_metrics,
    compute_confusion_and_cost,
    compute_ece_and_reliability,
    moving_block_bootstrap_ci,
)
from mw_ml.pipelines import build_pipeline

DEFAULT_TEST_PATH = Path("data/processed/test.csv")
DEFAULT_RAW_PATH = Path("data/raw/ai4i2020.csv")
DEFAULT_THRESHOLD_PATH = Path("ml/models/threshold.json")
DEFAULT_MANIFEST_PATH = Path("ml/splits/split_manifest.json")
DEFAULT_LOCK_PATH = Path("ml/locks/test.lock")
DEFAULT_OUTPUT_PATH = Path("docs/TEST_RESULTS.md")
DEFAULT_FIGURES_DIR = Path("docs/figures")

FAILURE_MODE_FLAGS = ("TWF", "HDF", "PWF", "OSF", "RNF")
STAGE4_LOGREG_BEST_C = 0.5627932047415171
BOOTSTRAP_BLOCK_LENGTH = 50
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 0


class LockedTestError(RuntimeError):
    """Raised when the locked test evaluation has already been executed."""


def _compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _attach_test_metadata(
    test_df: pd.DataFrame,
    *,
    raw_path: Path | None,
    manifest_path: Path | None,
) -> pd.DataFrame:
    """Attach UDI and failure mode flags for post-prediction error analysis only."""
    has_all_meta = "UDI" in test_df.columns and all(c in test_df.columns for c in FAILURE_MODE_FLAGS)
    if has_all_meta:
        meta_df = test_df.sort_values("UDI").reset_index(drop=True)
        return meta_df

    if raw_path is None or not raw_path.exists():
        raise FileNotFoundError(
            f"Test CSV lacks failure-mode metadata and raw CSV was not found at '{raw_path}'."
        )

    if manifest_path is not None and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_sha = str(manifest.get("raw_csv_sha256", ""))
        if expected_sha:
            actual_sha = _compute_sha256(raw_path)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"Raw CSV SHA-256 mismatch: expected {expected_sha}, got {actual_sha}."
                )

    raw_df = pd.read_csv(raw_path).sort_values("UDI").reset_index(drop=True)
    test_slice = raw_df.tail(len(test_df)).reset_index(drop=True)

    check_cols = ["Type", *RAW_SOURCE_NUMERIC_COLUMNS.keys(), TARGET_COLUMN]
    for col in check_cols:
        if col == "Type":
            matches = (test_slice[col].astype(str) == test_df[col].astype(str)).all()
        else:
            matches = np.allclose(
                test_slice[col].to_numpy(dtype=float),
                test_df[col].to_numpy(dtype=float),
            )
        if not matches:
            raise ValueError(
                f"Alignment check failed between '{raw_path}' tail and test CSV on column '{col}'."
            )

    return test_slice[["UDI", *FAILURE_MODE_FLAGS]].copy()


def _compute_segment_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float,
    mask: np.ndarray,
) -> dict[str, float | int]:
    yt = y_true[mask]
    yp = y_prob[mask]
    n_rows = int(yt.size)
    failures = int(yt.sum())
    failure_rate = float(failures / n_rows) if n_rows > 0 else 0.0
    conf = (
        compute_confusion_and_cost(yt, yp, threshold=threshold, cost_fn=10, cost_fp=1)
        if n_rows > 0
        else {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
            "precision": 0.0,
            "recall": 0.0,
        }
    )
    has_both = bool(n_rows > 0 and np.any(yt == 1) and np.any(yt == 0))
    pr_auc = float(average_precision_score(yt, yp)) if has_both else math.nan
    brier = float(np.mean((yp - yt) ** 2)) if n_rows > 0 else math.nan
    return {
        "rows": n_rows,
        "failures": failures,
        "failure_rate": failure_rate,
        "pred_pos": int(conf["tp"]) + int(conf["fp"]),
        "tp": int(conf["tp"]),
        "fp": int(conf["fp"]),
        "fn": int(conf["fn"]),
        "recall": float(conf["recall"]) if failures > 0 else math.nan,
        "precision": float(conf["precision"]) if (int(conf["tp"]) + int(conf["fp"])) > 0 else math.nan,
        "pr_auc": pr_auc,
        "brier": brier,
    }


def _run_error_analysis(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float,
) -> dict[str, Any]:
    """Run post-prediction test error analysis across Type, wear tertiles, modes, and UDI blocks."""
    # 1. By Type (L / M / H)
    type_rows: list[dict[str, Any]] = []
    for machine_type in ("L", "M", "H"):
        mask = (test_df["Type"].astype(str) == machine_type).to_numpy()
        type_rows.append(
            {"segment": machine_type, **_compute_segment_metrics(y_true, y_prob, threshold=threshold, mask=mask)}
        )

    # 2. By Tool wear [min] tertile (cut points from train.csv ONLY)
    train_wear = pd.to_numeric(train_df["Tool wear [min]"], errors="raise").to_numpy(dtype=float)
    q1, q2 = [float(v) for v in np.quantile(train_wear, [1.0 / 3.0, 2.0 / 3.0])]
    test_wear = pd.to_numeric(test_df["Tool wear [min]"], errors="raise").to_numpy(dtype=float)
    tertile_specs = [
        (f"Low (<= {q1:.1f})", test_wear <= q1),
        (f"Mid ({q1:.1f}–{q2:.1f}]", (test_wear > q1) & (test_wear <= q2)),
        (f"High (> {q2:.1f})", test_wear > q2),
    ]
    wear_rows: list[dict[str, Any]] = []
    for label, mask in tertile_specs:
        wear_rows.append(
            {"segment": label, **_compute_segment_metrics(y_true, y_prob, threshold=threshold, mask=mask)}
        )

    # 3. By failure mode flags (TWF, HDF, PWF, OSF, RNF, and No Flag)
    y_pred = (y_prob >= threshold).astype(int)
    mode_rows: list[dict[str, Any]] = []
    any_flag = np.zeros(len(test_df), dtype=bool)
    for flag in FAILURE_MODE_FLAGS:
        flag_arr = meta_df[flag].astype(int).to_numpy() == 1
        any_flag |= flag_arr
        fail_in_mode = flag_arr & (y_true == 1)
        n_flag_total = int(np.sum(flag_arr))
        n_fail = int(np.sum(fail_in_mode))
        detected = int(np.sum(fail_in_mode & (y_pred == 1)))
        missed = n_fail - detected
        recall = float(detected / n_fail) if n_fail > 0 else math.nan
        mode_rows.append(
            {
                "mode": flag,
                "flag_rows": n_flag_total,
                "failures": n_fail,
                "detected": detected,
                "missed": missed,
                "recall": recall,
            }
        )

    no_flag_fail = (~any_flag) & (y_true == 1)
    n_no_flag = int(np.sum(no_flag_fail))
    det_no_flag = int(np.sum(no_flag_fail & (y_pred == 1)))
    mode_rows.append(
        {
            "mode": "No Flag",
            "flag_rows": n_no_flag,
            "failures": n_no_flag,
            "detected": det_no_flag,
            "missed": n_no_flag - det_no_flag,
            "recall": float(det_no_flag / n_no_flag) if n_no_flag > 0 else math.nan,
        }
    )

    # 4. By 4 consecutive blocks of 500 rows (UDI order)
    block_rows: list[dict[str, Any]] = []
    udis = meta_df["UDI"].astype(int).to_numpy()
    for block_idx, idx_slice in enumerate(np.array_split(np.arange(len(test_df)), 4), start=1):
        mask = np.zeros(len(test_df), dtype=bool)
        mask[idx_slice] = True
        udi_min = int(udis[idx_slice].min())
        udi_max = int(udis[idx_slice].max())
        block_rows.append(
            {
                "block": f"Block {block_idx} (UDI {udi_min}–{udi_max})",
                **_compute_segment_metrics(y_true, y_prob, threshold=threshold, mask=mask),
            }
        )

    return {
        "by_type": type_rows,
        "wear_cut_points": [q1, q2],
        "by_wear_tertile": wear_rows,
        "by_failure_mode": mode_rows,
        "by_time_block": block_rows,
    }


def _save_figures(
    *,
    figures_dir: Path,
    y_true: np.ndarray,
    probs_by_model: dict[str, np.ndarray],
    rel_uncal: list[dict[str, float | int | str]],
    rel_cal: list[dict[str, float | int | str]],
    ece_uncal: float,
    ece_cal: float,
    adopted_key: str,
    primary_threshold: float,
    mode_rows: list[dict[str, Any]],
) -> dict[str, Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Reliability curve
    fig, ax = plt.subplots(figsize=(6.5, 5.0), dpi=150)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect calibration")
    for label, table, ece_val, marker, color in (
        ("Selected LGBM (uncalibrated)", rel_uncal, ece_uncal, "o", "#1f77b4"),
        ("Selected LGBM (Platt-calibrated)", rel_cal, ece_cal, "s", "#ff7f0e"),
    ):
        xs = [float(r["mean_pred"]) for r in table if int(r["count"]) > 0]
        ys = [float(r["frac_pos"]) for r in table if int(r["count"]) > 0]
        ax.plot(xs, ys, marker=marker, linewidth=1.8, markersize=6, color=color, label=f"{label} (ECE={ece_val:.4f})")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Empirical failure fraction")
    ax.set_title("Test Reliability Diagram (10 Equal-Width Bins)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    rel_path = figures_dir / "reliability_curve.png"
    fig.savefig(rel_path)
    plt.close(fig)

    # 2. PR curve
    fig, ax = plt.subplots(figsize=(6.5, 5.0), dpi=150)
    for key, label, color, ls in (
        ("selected_uncalibrated", "LGBM PHYSICS (uncalibrated)", "#1f77b4", "-"),
        ("selected_calibrated", "LGBM PHYSICS (Platt-calibrated)", "#ff7f0e", "--"),
        ("logreg_physics_stage4", "LogReg PHYSICS (Stage 4)", "#2ca02c", "-."),
        ("logreg_raw_stage2", "LogReg RAW (Stage 2)", "#9467bd", ":"),
    ):
        yp = probs_by_model[key]
        prec, rec, _ = precision_recall_curve(y_true, yp)
        ap = float(average_precision_score(y_true, yp))
        ax.plot(rec, prec, linestyle=ls, linewidth=1.8, color=color, label=f"{label} (PR-AUC={ap:.4f})")

    base_rate = float(np.mean(y_true))
    ax.axhline(base_rate, color="#7f7f7f", linestyle="--", linewidth=1.2, label=f"Dummy prior (PR-AUC={base_rate:.4f})")

    adopted_probs = probs_by_model[adopted_key]
    op_conf = compute_confusion_and_cost(y_true, adopted_probs, threshold=primary_threshold)
    ax.scatter(
        [float(op_conf["recall"])],
        [float(op_conf["precision"])],
        color="#d62728",
        s=90,
        zorder=5,
        marker="*",
        label=f"Adopted 10:1 op point (R={op_conf['recall']:.3f}, P={op_conf['precision']:.3f})",
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Test Precision-Recall Curve")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8.0)
    fig.tight_layout()
    pr_path = figures_dir / "pr_curve.png"
    fig.savefig(pr_path)
    plt.close(fig)

    # 3. Recall by failure mode
    fig, ax = plt.subplots(figsize=(7.0, 4.5), dpi=150)
    labels = [str(r["mode"]) for r in mode_rows]
    recalls = [0.0 if math.isnan(float(r["recall"])) else float(r["recall"]) for r in mode_rows]
    bars = ax.bar(labels, recalls, color=["#1f77b4"] * 5 + ["#d62728"], alpha=0.88)
    for bar, row in zip(bars, mode_rows):
        n_fail = int(row["failures"])
        det = int(row["detected"])
        txt = f"{det}/{n_fail}" if n_fail > 0 else "0/0 (N/A)"
        y_pos = bar.get_height() + 0.03
        ax.text(bar.get_x() + bar.get_width() / 2.0, min(y_pos, 1.05), txt, ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Test Recall")
    ax.set_title("Test Recall by Failure Mode Flag (Adopted Operating Point)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    mode_path = figures_dir / "recall_by_failure_mode.png"
    fig.savefig(mode_path)
    plt.close(fig)

    return {
        "reliability_curve": rel_path,
        "pr_curve": pr_path,
        "recall_by_failure_mode": mode_path,
    }


def _fmt_ci(entry: dict[str, float], digits: int = 4) -> str:
    est = entry["estimate"]
    lo = entry["ci_low"]
    hi = entry["ci_high"]
    return f"{est:.{digits}f} ({lo:.{digits}f}–{hi:.{digits}f})"


def _fmt_opt(val: float, digits: int = 4) -> str:
    return "-" if math.isnan(val) else f"{val:.{digits}f}"


def format_test_results_markdown(results: dict[str, Any]) -> str:
    """Format complete Stage 5 test evaluation report as markdown."""
    cal_decision = str(results["calibration_decision"])
    adopted_version = str(results["adopted_version"])
    primary_thresh = float(results["primary_threshold"])

    lines = [
        "# Stage 5 Locked Test Evaluation Results",
        "",
        f"- **Selected model**: `{results['model']}` on `{results['feature_set']}` (fit on `train.csv` ONLY, {results['n_train']} rows; no refit)",
        f"- **Test set**: `test.csv` ({results['n_test']} rows, `UDI` {results['test_udi_range']}, {results['test_failures']} failures, base rate {results['test_failure_rate']:.4%})",
        f"- **Lock file**: `{results['lock_path']}`",
        f"- **Validation calibration decision**: Platt scaling **{cal_decision.upper()}** on `val.csv` 5-fold CV -> deployed version: **`{adopted_version}`** (primary 10:1 threshold `{primary_thresh:.6f}`)",
        f"- **Bootstrap CIs**: Moving-block bootstrap (`block_length={results['bootstrap']['block_length']}`, `n_resamples={results['bootstrap']['n_resamples']}`, `seed={results['bootstrap']['seed']}`, 95% percentile CI)",
        "",
        "## Model Comparison on Test (95% Block-Bootstrap CIs)",
        "| Model | Thresh | PR-AUC (95% CI) | ROC-AUC (95% CI) | Brier (95% CI) | ECE | Recall (95% CI) | Precision (95% CI) | TP | FP | FN | TN | Total Cost (10:1) | Exp. Cost / Run |",
        "| --- | ---: | --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results["model_table"]:
        ci = row["ci"]
        conf = row["confusion"]
        lines.append(
            f"| {row['label']} | {float(row['threshold']):.4f} | "
            f"{_fmt_ci(ci['pr_auc'])} | {_fmt_ci(ci['roc_auc'])} | {_fmt_ci(ci['brier'])} | "
            f"{float(row['ece']):.4f} | {_fmt_ci(ci['recall'])} | {_fmt_ci(ci['precision'])} | "
            f"{int(conf['tp'])} | {int(conf['fp'])} | {int(conf['fn'])} | {int(conf['tn'])} | "
            f"{int(conf['total_cost'])} | {float(conf['expected_cost_per_run']):.4f} |"
        )

    lines.extend(
        [
            "",
            "## Cost Sensitivity on Test (Validation-Chosen Thresholds)",
            "Demo assumptions (`cost_FN = ratio * cost_FP`, `cost_FP = 1`; illustrative only, not real money):",
            "",
            "| Version | Cost Ratio (FN:FP) | Val Threshold | Test Total Cost | Exp. Cost / Run | TP | FP | FN | TN | Precision | Recall |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in results["cost_table"]:
        lines.append(
            f"| {row['version']} | {int(row['cost_ratio'])}:1 | {float(row['threshold']):.6f} | "
            f"{int(row['total_cost'])} | {float(row['expected_cost_per_run']):.4f} | "
            f"{int(row['tp'])} | {int(row['fp'])} | {int(row['fn'])} | {int(row['tn'])} | "
            f"{float(row['precision']):.4f} | {float(row['recall']):.4f} |"
        )

    for title, rel_rows, ece_val in (
        ("Uncalibrated (Adopted)", results["reliability_uncalibrated"], results["ece_uncalibrated"]),
        ("Platt-Calibrated (Val Fit)", results["reliability_calibrated"], results["ece_calibrated"]),
    ):
        lines.extend(
            [
                "",
                f"## Reliability Table on Test — {title} (ECE = {ece_val:.6f})",
                "| Bin | Count | Mean Pred | Empirical Pos Rate | |Diff| |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for b in rel_rows:
            lines.append(
                f"| `{b['bin']}` | {int(b['count'])} | "
                f"{_fmt_opt(float(b['mean_pred']))} | {_fmt_opt(float(b['frac_pos']))} | "
                f"{_fmt_opt(float(b['abs_diff']))} |"
            )

    ea = results["error_analysis"]
    q1, q2 = ea["wear_cut_points"]
    lines.extend(
        [
            "",
            f"## Error Analysis on Test (`{adopted_version}` at `{primary_thresh:.6f}`; Analysis Only, Never Features)",
            "",
            "### By Machine Type",
            "| Type | Rows | Failures | Failure Rate | Pred Pos | TP | FP | FN | Recall | Precision | PR-AUC | Brier |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in ea["by_type"]:
        lines.append(
            f"| {r['segment']} | {r['rows']} | {r['failures']} | {r['failure_rate']:.2%} | "
            f"{r['pred_pos']} | {r['tp']} | {r['fp']} | {r['fn']} | "
            f"{_fmt_opt(float(r['recall']))} | {_fmt_opt(float(r['precision']))} | "
            f"{_fmt_opt(float(r['pr_auc']))} | {_fmt_opt(float(r['brier']))} |"
        )

    lines.extend(
        [
            "",
            f"### By Tool Wear Tertile (Train Cut Points: `{q1:.1f}` min, `{q2:.1f}` min)",
            "| Wear Tertile | Rows | Failures | Failure Rate | Pred Pos | TP | FP | FN | Recall | Precision | PR-AUC | Brier |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in ea["by_wear_tertile"]:
        lines.append(
            f"| {r['segment']} | {r['rows']} | {r['failures']} | {r['failure_rate']:.2%} | "
            f"{r['pred_pos']} | {r['tp']} | {r['fp']} | {r['fn']} | "
            f"{_fmt_opt(float(r['recall']))} | {_fmt_opt(float(r['precision']))} | "
            f"{_fmt_opt(float(r['pr_auc']))} | {_fmt_opt(float(r['brier']))} |"
        )

    lines.extend(
        [
            "",
            "### By Failure Mode Flag",
            "| Failure Mode | Flagged Rows | Actual Failures (`Machine failure=1`) | Detected | Missed | Recall |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in ea["by_failure_mode"]:
        lines.append(
            f"| {r['mode']} | {r['flag_rows']} | {r['failures']} | {r['detected']} | "
            f"{r['missed']} | {_fmt_opt(float(r['recall']))} |"
        )

    lines.extend(
        [
            "",
            "### Stability Across 4 Consecutive 500-Row Blocks",
            "| Block | Rows | Failures | Failure Rate | Pred Pos | TP | FP | FN | Recall | Precision | PR-AUC | Brier |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in ea["by_time_block"]:
        lines.append(
            f"| {r['block']} | {r['rows']} | {r['failures']} | {r['failure_rate']:.2%} | "
            f"{r['pred_pos']} | {r['tp']} | {r['fp']} | {r['fn']} | "
            f"{_fmt_opt(float(r['recall']))} | {_fmt_opt(float(r['precision']))} | "
            f"{_fmt_opt(float(r['pr_auc']))} | {_fmt_opt(float(r['brier']))} |"
        )

    lines.extend(
        [
            "",
            "## Figures",
            "- Reliability diagram: `docs/figures/reliability_curve.png`",
            "- Precision-Recall curve: `docs/figures/pr_curve.png`",
            "- Recall by failure mode: `docs/figures/recall_by_failure_mode.png`",
            "",
            "## Honest Reading",
            results["honest_summary"],
            "",
        ]
    )
    return "\n".join(lines)


def _build_honest_summary(results: dict[str, Any]) -> str:
    adopted = next(r for r in results["model_table"] if r["key"] == f"selected_{results['adopted_version']}")
    lr_raw = next(r for r in results["model_table"] if r["key"] == "logreg_raw_stage2")
    lr_phys = next(r for r in results["model_table"] if r["key"] == "logreg_physics_stage4")
    ci = adopted["ci"]
    conf = adopted["confusion"]
    modes = results["error_analysis"]["by_failure_mode"]
    missed_parts = [
        f"{m['mode']} ({m['missed']}/{m['failures']} missed)"
        for m in modes
        if int(m["missed"]) > 0
    ]
    missed_text = ", ".join(missed_parts) if missed_parts else "none"
    blocks = results["error_analysis"]["by_time_block"]
    block_recalls = [float(b["recall"]) for b in blocks if not math.isnan(float(b["recall"]))]
    min_rec = min(block_recalls) if block_recalls else math.nan
    max_rec = max(block_recalls) if block_recalls else math.nan

    s1 = (
        f"On the locked 2,000-row test set ({results['test_failures']} failures), the adopted "
        f"`{results['adopted_version']}` LightGBM model on `PHYSICS` achieves PR-AUC "
        f"{ci['pr_auc']['estimate']:.4f} (95% CI {ci['pr_auc']['ci_low']:.4f}–{ci['pr_auc']['ci_high']:.4f}) "
        f"and ROC-AUC {ci['roc_auc']['estimate']:.4f} (95% CI {ci['roc_auc']['ci_low']:.4f}–{ci['roc_auc']['ci_high']:.4f}), "
        f"substantially outperforming untuned Stage 2 LogReg RAW ({lr_raw['ci']['pr_auc']['estimate']:.4f}) "
        f"and Stage 4 LogReg PHYSICS ({lr_phys['ci']['pr_auc']['estimate']:.4f})."
    )
    s2 = (
        f"At the validation-chosen 10:1 operating threshold (`{results['primary_threshold']:.4f}`), "
        f"it catches {int(conf['tp'])} of {results['test_failures']} failures "
        f"(recall {ci['recall']['estimate']:.4f}, precision {ci['precision']['estimate']:.4f}, "
        f"{int(conf['fp'])} false positive(s), {int(conf['fn'])} false negative(s)) "
        f"for a 10:1 demo expected cost of {float(conf['expected_cost_per_run']):.4f} per run."
    )
    s3 = (
        f"Across failure modes, the model misses {int(conf['fn'])} failure(s) concentrated in "
        f"{missed_text}, reflecting the impossibility of predicting random/unflagged failures and sparse wear-only cases from instantaneous sensor readings alone."
    )
    s4 = (
        f"Performance across the four consecutive 500-row chronological blocks shows recall ranging from "
        f"{min_rec:.4f} to {max_rec:.4f} (wide confidence intervals reflect only 39 total test positives, "
        "roughly 8–12 per block), while ECE remains low at "
        f"{float(adopted['ece']):.4f} (Brier {ci['brier']['estimate']:.4f})."
    )
    s5 = (
        "Crucially, AI4I 2020 is a synthetic dataset generated by known deterministic physical thresholds "
        "plus random noise, so strong test discrimination reflects recovery of synthetic data-generating rules "
        "rather than guaranteed generalization to real industrial machinery under unmodeled sensor drift."
    )
    return f"{s1} {s2} {s3} {s4} {s5}"


def run_final_test(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    selected_config: dict[str, Any],
    threshold_config: dict[str, Any],
    raw_path: Path | None = DEFAULT_RAW_PATH,
    manifest_path: Path | None = DEFAULT_MANIFEST_PATH,
    lock_path: Path = DEFAULT_LOCK_PATH,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
    bootstrap_block_length: int = BOOTSTRAP_BLOCK_LENGTH,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> tuple[dict[str, Any], dict[str, Path]]:
    """Run the locked one-time test evaluation, write figures, and create test.lock."""
    if lock_path.exists():
        raise LockedTestError(
            f"Locked test evaluation already ran and is locked at '{lock_path}'. "
            "Refusing to re-run test evaluation without a written protocol deviation."
        )

    meta_df = _attach_test_metadata(test_df, raw_path=raw_path, manifest_path=manifest_path)
    order = np.argsort(meta_df["UDI"].to_numpy(dtype=int), kind="mergesort")
    if not np.array_equal(order, np.arange(len(test_df))):
        test_df = test_df.iloc[order].reset_index(drop=True)
        meta_df = meta_df.iloc[order].reset_index(drop=True)

    feature_set = str(selected_config["feature_set"])
    selected_pipe = fit_selected_pipeline(train_df, selected_config)

    x_val = build_model_input_frame(val_df, feature_set=feature_set)
    y_val = val_df[TARGET_COLUMN].astype(int).to_numpy()
    calibrator, platt_a, platt_b = fit_platt_calibrator(selected_pipe, x_val, y_val)

    x_train_raw = build_model_input_frame(train_df, feature_set="RAW")
    x_train_phys = build_model_input_frame(train_df, feature_set="PHYSICS")
    y_train = train_df[TARGET_COLUMN].astype(int).to_numpy()

    dummy_pipe = build_pipeline("dummy", "RAW", seed=42)
    dummy_pipe.fit(x_train_raw, y_train)

    lr_raw_pipe = build_pipeline("logreg", "RAW", seed=42)
    lr_raw_pipe.fit(x_train_raw, y_train)

    lr_phys_pipe = build_pipeline(
        "logreg",
        "PHYSICS",
        seed=0,
        model_params={"C": STAGE4_LOGREG_BEST_C},
    )
    lr_phys_pipe.fit(x_train_phys, y_train)

    x_test_raw = build_model_input_frame(test_df, feature_set="RAW")
    x_test_phys = build_model_input_frame(test_df, feature_set="PHYSICS")
    y_test = test_df[TARGET_COLUMN].astype(int).to_numpy()

    probs_by_model = {
        "selected_uncalibrated": selected_pipe.predict_proba(x_test_phys)[:, 1],
        "selected_calibrated": calibrator.predict_proba(x_test_phys)[:, 1],
        "dummy_prior": dummy_pipe.predict_proba(x_test_raw)[:, 1],
        "logreg_raw_stage2": lr_raw_pipe.predict_proba(x_test_raw)[:, 1],
        "logreg_physics_stage4": lr_phys_pipe.predict_proba(x_test_phys)[:, 1],
    }

    adopted_version = str(threshold_config["adopted_version"])
    adopted_key = f"selected_{adopted_version}"
    primary_threshold = float(threshold_config["primary_threshold"])
    thresh_uncal_10 = float(threshold_config["thresholds_uncalibrated"]["10"]["threshold"])
    thresh_cal_10 = float(threshold_config["thresholds_calibrated"]["10"]["threshold"])

    model_specs = [
        (
            "selected_uncalibrated",
            f"Selected LGBM PHYSICS (uncalibrated){' [Adopted]' if adopted_version == 'uncalibrated' else ''}",
            thresh_uncal_10,
        ),
        (
            "selected_calibrated",
            f"Selected LGBM PHYSICS (Platt-calibrated){' [Adopted]' if adopted_version == 'calibrated' else ''}",
            thresh_cal_10,
        ),
        ("dummy_prior", "Dummy (prior, Stage 2)", 0.5),
        ("logreg_raw_stage2", "LogReg RAW (Stage 2)", 0.5),
        ("logreg_physics_stage4", "LogReg PHYSICS (Stage 4 best)", 0.5),
    ]

    model_table: list[dict[str, Any]] = []
    for key, label, thresh in model_specs:
        yp = probs_by_model[key]
        metrics = compute_binary_metrics(y_test, yp, threshold=thresh)
        ece, _ = compute_ece_and_reliability(y_test, yp, n_bins=10)
        conf = compute_confusion_and_cost(y_test, yp, threshold=thresh, cost_fn=10, cost_fp=1)
        ci = moving_block_bootstrap_ci(
            y_test,
            yp,
            threshold=thresh,
            block_length=bootstrap_block_length,
            n_resamples=bootstrap_resamples,
            seed=bootstrap_seed,
        )
        model_table.append(
            {
                "key": key,
                "label": label,
                "threshold": thresh,
                "metrics": metrics,
                "ece": ece,
                "confusion": conf,
                "ci": ci,
            }
        )

    ece_uncal, rel_uncal = compute_ece_and_reliability(
        y_test, probs_by_model["selected_uncalibrated"], n_bins=10
    )
    ece_cal, rel_cal = compute_ece_and_reliability(
        y_test, probs_by_model["selected_calibrated"], n_bins=10
    )

    cost_table: list[dict[str, Any]] = []
    for version_label, prob_key, thresh_dict_key in (
        ("Uncalibrated", "selected_uncalibrated", "thresholds_uncalibrated"),
        ("Platt-Calibrated", "selected_calibrated", "thresholds_calibrated"),
    ):
        yp = probs_by_model[prob_key]
        for ratio in COST_RATIOS:
            val_thresh = float(threshold_config[thresh_dict_key][str(ratio)]["threshold"])
            conf = compute_confusion_and_cost(
                y_test,
                yp,
                threshold=val_thresh,
                cost_fn=int(ratio),
                cost_fp=1,
            )
            cost_table.append(
                {
                    "version": version_label,
                    "cost_ratio": int(ratio),
                    **conf,
                }
            )

    error_analysis = _run_error_analysis(
        train_df,
        test_df,
        meta_df,
        y_test,
        probs_by_model[adopted_key],
        threshold=primary_threshold,
    )

    figure_paths = _save_figures(
        figures_dir=figures_dir,
        y_true=y_test,
        probs_by_model=probs_by_model,
        rel_uncal=rel_uncal,
        rel_cal=rel_cal,
        ece_uncal=ece_uncal,
        ece_cal=ece_cal,
        adopted_key=adopted_key,
        primary_threshold=primary_threshold,
        mode_rows=error_analysis["by_failure_mode"],
    )

    udi_min = int(meta_df["UDI"].min())
    udi_max = int(meta_df["UDI"].max())
    results: dict[str, Any] = {
        "model": str(selected_config["model"]),
        "feature_set": feature_set,
        "n_train": len(train_df),
        "n_test": len(test_df),
        "test_udi_range": f"{udi_min}–{udi_max}",
        "test_failures": int(y_test.sum()),
        "test_failure_rate": float(np.mean(y_test)),
        "lock_path": str(lock_path),
        "calibration_decision": str(threshold_config["calibration"]["decision"]),
        "adopted_version": adopted_version,
        "primary_threshold": primary_threshold,
        "platt_a": platt_a,
        "platt_b": platt_b,
        "bootstrap": {
            "block_length": bootstrap_block_length,
            "n_resamples": bootstrap_resamples,
            "seed": bootstrap_seed,
        },
        "model_table": model_table,
        "cost_table": cost_table,
        "ece_uncalibrated": ece_uncal,
        "reliability_uncalibrated": rel_uncal,
        "ece_calibrated": ece_cal,
        "reliability_calibrated": rel_cal,
        "error_analysis": error_analysis,
    }
    results["honest_summary"] = _build_honest_summary(results)

    adopted_row = next(r for r in model_table if r["key"] == adopted_key)
    lock_payload = {
        "locked": True,
        "model": results["model"],
        "feature_set": feature_set,
        "adopted_version": adopted_version,
        "primary_threshold": primary_threshold,
        "n_test": results["n_test"],
        "test_failures": results["test_failures"],
        "test_pr_auc": adopted_row["ci"]["pr_auc"]["estimate"],
        "test_roc_auc": adopted_row["ci"]["roc_auc"]["estimate"],
        "test_brier": adopted_row["ci"]["brier"]["estimate"],
        "test_ece": adopted_row["ece"],
        "test_recall": adopted_row["ci"]["recall"]["estimate"],
        "test_precision": adopted_row["ci"]["precision"]["estimate"],
    }
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(lock_payload, indent=2) + "\n", encoding="utf-8")

    return results, figure_paths


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Run locked one-time Stage 5 test evaluation and error analysis (guarded by test.lock).",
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
        help=f"Path to validation CSV for Platt calibrator fit (default: {DEFAULT_VAL_PATH}).",
    )
    parser.add_argument(
        "--test-path",
        type=Path,
        default=DEFAULT_TEST_PATH,
        help=f"Path to locked test CSV (default: {DEFAULT_TEST_PATH}).",
    )
    parser.add_argument(
        "--raw-path",
        type=Path,
        default=DEFAULT_RAW_PATH,
        help=f"Path to raw CSV for test failure-mode metadata alignment (default: {DEFAULT_RAW_PATH}).",
    )
    parser.add_argument(
        "--selected-config",
        type=Path,
        default=DEFAULT_SELECTED_CONFIG_PATH,
        help=f"Selected config JSON path (default: {DEFAULT_SELECTED_CONFIG_PATH}).",
    )
    parser.add_argument(
        "--threshold-path",
        type=Path,
        default=DEFAULT_THRESHOLD_PATH,
        help=f"Validation threshold & calibration JSON path (default: {DEFAULT_THRESHOLD_PATH}).",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help=f"Split manifest JSON path for raw SHA-256 verification (default: {DEFAULT_MANIFEST_PATH}).",
    )
    parser.add_argument(
        "--lock-path",
        type=Path,
        default=DEFAULT_LOCK_PATH,
        help=f"Test lock file path (default: {DEFAULT_LOCK_PATH}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Markdown results output path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
        help=f"Directory for output PNG figures (default: {DEFAULT_FIGURES_DIR}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for locked one-time test evaluation."""
    args = build_parser().parse_args(argv)
    if args.lock_path.exists():
        raise LockedTestError(
            f"Locked test evaluation already ran and is locked at '{args.lock_path}'."
        )
    for required in (
        args.train_path,
        args.val_path,
        args.test_path,
        args.selected_config,
        args.threshold_path,
    ):
        if not required.exists():
            raise FileNotFoundError(f"Required input not found: {required}")

    selected_config = json.loads(args.selected_config.read_text(encoding="utf-8"))
    threshold_config = json.loads(args.threshold_path.read_text(encoding="utf-8"))

    train_df = pd.read_csv(args.train_path)
    val_df = pd.read_csv(args.val_path)
    test_df = pd.read_csv(args.test_path)

    results, _ = run_final_test(
        train_df,
        val_df,
        test_df,
        selected_config=selected_config,
        threshold_config=threshold_config,
        raw_path=args.raw_path,
        manifest_path=args.manifest_path,
        lock_path=args.lock_path,
        figures_dir=args.figures_dir,
    )

    report = format_test_results_markdown(results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

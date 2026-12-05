"""Validation-only decision threshold selection and Platt calibration check."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from mw_ml.features import build_model_input_frame
from mw_ml.io import DEFAULT_TRAIN_PATH, DEFAULT_VAL_PATH, TARGET_COLUMN, load_train_val
from mw_ml.metrics import (
    compute_binary_metrics,
    compute_confusion_and_cost,
    compute_ece_and_reliability,
)
from mw_ml.pipelines import build_pipeline

DEFAULT_SELECTED_CONFIG_PATH = Path("ml/models/selected_config.json")
DEFAULT_THRESHOLD_OUTPUT_PATH = Path("ml/models/threshold.json")
DEFAULT_DOC_OUTPUT_PATH = Path("docs/THRESHOLD_CHOICE.md")
DEFAULT_CALIBRATED_MODEL_PATH = Path("models/calibrated_model.joblib")
COST_RATIOS = (5, 10, 20)
PRIMARY_COST_RATIO = 10
CALIBRATION_CV_FOLDS = 5
CALIBRATION_CV_SEED = 0


def fit_selected_pipeline(
    train_df: pd.DataFrame,
    selected_config: dict[str, Any],
) -> Pipeline:
    """Fit the selected model configuration on train_df only (no refit on val)."""
    model_name = str(selected_config["model"])
    feature_set = str(selected_config["feature_set"])
    seed = int(selected_config.get("seed", 0))
    params = dict(selected_config.get("params", {}))

    x_train = build_model_input_frame(train_df, feature_set=feature_set)
    y_train = train_df[TARGET_COLUMN].astype(int).to_numpy()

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
    return pipeline


def fit_platt_calibrator(
    pipeline: Pipeline,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
) -> tuple[CalibratedClassifierCV, float, float]:
    """Fit sigmoid (Platt) calibration on a frozen train-fit pipeline using validation rows."""
    calibrator = CalibratedClassifierCV(
        FrozenEstimator(pipeline),
        method="sigmoid",
        cv=2,
    )
    calibrator.fit(x_val, y_val)
    sigmoid_cal = calibrator.calibrated_classifiers_[0].calibrators[0]
    return calibrator, float(sigmoid_cal.a_), float(sigmoid_cal.b_)


def select_cost_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_ratios: tuple[int, ...] = COST_RATIOS,
) -> dict[str, dict[str, float | int]]:
    """Select cost-minimizing threshold per FN:FP cost ratio (cost_FP = 1)."""
    unique_probs = np.unique(y_prob)
    candidates = np.unique(np.concatenate([unique_probs, np.array([0.5, 1.0 + 1e-12])]))

    out: dict[str, dict[str, float | int]] = {}
    for ratio in cost_ratios:
        best: dict[str, float | int] | None = None
        for thresh in candidates:
            candidate = compute_confusion_and_cost(
                y_true,
                y_prob,
                threshold=float(thresh),
                cost_fn=int(ratio),
                cost_fp=1,
            )
            candidate["cost_ratio"] = int(ratio)
            candidate["threshold"] = float(min(float(thresh), 1.0))
            if best is None or int(candidate["total_cost"]) < int(best["total_cost"]):
                best = candidate
        assert best is not None
        out[str(ratio)] = best
    return out


def evaluate_calibration_and_thresholds(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    selected_config: dict[str, Any],
    cv_folds: int = CALIBRATION_CV_FOLDS,
    cv_seed: int = CALIBRATION_CV_SEED,
    cost_ratios: tuple[int, ...] = COST_RATIOS,
    primary_cost_ratio: int = PRIMARY_COST_RATIO,
) -> tuple[dict[str, Any], CalibratedClassifierCV]:
    """Evaluate 5-fold CV Platt scaling on val and choose cost-optimal thresholds."""
    feature_set = str(selected_config["feature_set"])
    pipeline = fit_selected_pipeline(train_df, selected_config)

    x_val = build_model_input_frame(val_df, feature_set=feature_set)
    y_val = val_df[TARGET_COLUMN].astype(int).to_numpy()
    y_val_prob = pipeline.predict_proba(x_val)[:, 1]

    uncal_metrics = compute_binary_metrics(y_val, y_val_prob)
    uncal_brier = float(uncal_metrics["brier"])
    uncal_ece, _ = compute_ece_and_reliability(y_val, y_val_prob, n_bins=10)

    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=cv_seed)
    oof_cal_probs = np.empty_like(y_val_prob, dtype=float)
    fold_briers: list[dict[str, float | int]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(x_val, y_val), start=1):
        fold_cal, fold_a, fold_b = fit_platt_calibrator(
            pipeline,
            x_val.iloc[tr_idx],
            y_val[tr_idx],
        )
        fold_probs = fold_cal.predict_proba(x_val.iloc[va_idx])[:, 1]
        oof_cal_probs[va_idx] = fold_probs
        fold_briers.append(
            {
                "fold": fold_idx,
                "n_val": len(va_idx),
                "val_failures": int(y_val[va_idx].sum()),
                "uncalibrated_brier": float(brier_score_loss(y_val[va_idx], y_val_prob[va_idx])),
                "calibrated_brier": float(brier_score_loss(y_val[va_idx], fold_probs)),
                "platt_a": fold_a,
                "platt_b": fold_b,
            }
        )

    cv_cal_brier = float(brier_score_loss(y_val, oof_cal_probs))
    cv_cal_ece, _ = compute_ece_and_reliability(y_val, oof_cal_probs, n_bins=10)
    adopt_calibration = bool(cv_cal_brier < uncal_brier)

    full_calibrator, platt_a, platt_b = fit_platt_calibrator(pipeline, x_val, y_val)
    full_cal_probs = full_calibrator.predict_proba(x_val)[:, 1]
    full_cal_metrics = compute_binary_metrics(y_val, full_cal_probs)
    full_cal_ece, _ = compute_ece_and_reliability(y_val, full_cal_probs, n_bins=10)

    thresholds_uncal = select_cost_thresholds(y_val, y_val_prob, cost_ratios=cost_ratios)
    thresholds_cal = select_cost_thresholds(y_val, full_cal_probs, cost_ratios=cost_ratios)

    adopted_version = "calibrated" if adopt_calibration else "uncalibrated"
    active_thresholds = thresholds_cal if adopt_calibration else thresholds_uncal
    primary_threshold = float(active_thresholds[str(primary_cost_ratio)]["threshold"])

    payload: dict[str, Any] = {
        "model": str(selected_config["model"]),
        "feature_set": feature_set,
        "n_train": len(train_df),
        "n_val": len(val_df),
        "val_failures": int(y_val.sum()),
        "cost_ratios": list(cost_ratios),
        "primary_cost_ratio": int(primary_cost_ratio),
        "adopted_version": adopted_version,
        "primary_threshold": primary_threshold,
        "calibration": {
            "method": "sigmoid",
            "cv_folds": int(cv_folds),
            "cv_seed": int(cv_seed),
            "uncalibrated_val_brier": uncal_brier,
            "cv_calibrated_val_brier": cv_cal_brier,
            "brier_diff_cv_minus_uncal": float(cv_cal_brier - uncal_brier),
            "full_val_calibrated_brier": float(full_cal_metrics["brier"]),
            "uncalibrated_val_ece": float(uncal_ece),
            "cv_calibrated_val_ece": float(cv_cal_ece),
            "full_val_calibrated_ece": float(full_cal_ece),
            "adopt_calibration": adopt_calibration,
            "decision": "adopted" if adopt_calibration else "rejected",
            "platt_a": platt_a,
            "platt_b": platt_b,
            "fold_briers": fold_briers,
        },
        "val_metrics_uncalibrated": {
            **uncal_metrics,
            "ece": float(uncal_ece),
        },
        "val_metrics_calibrated_full_val": {
            **full_cal_metrics,
            "ece": float(full_cal_ece),
        },
        "thresholds_uncalibrated": thresholds_uncal,
        "thresholds_calibrated": thresholds_cal,
    }
    return payload, full_calibrator


def format_threshold_markdown(payload: dict[str, Any]) -> str:
    """Format validation threshold and calibration decision report as markdown."""
    cal = payload["calibration"]
    adopted = str(payload["adopted_version"])
    primary_ratio = int(payload["primary_cost_ratio"])
    decision_verb = "ADOPTED" if cal["adopt_calibration"] else "REJECTED"
    comparison = "<" if cal["adopt_calibration"] else ">="

    lines = [
        "# Validation Threshold & Calibration Choice",
        "",
        f"- **Selected model**: `{payload['model']}` on `{payload['feature_set']}` (fit on `train.csv`, {payload['n_train']} rows)",
        f"- **Validation set**: `val.csv` ({payload['n_val']} rows, {payload['val_failures']} failures)",
        f"- **Calibration rule**: Adopt Platt scaling (sigmoid) ONLY if {cal['cv_folds']}-fold CV on `val.csv` yields lower Brier score than the uncalibrated model.",
        f"- **Calibration decision**: **{decision_verb}** (`cv_brier={cal['cv_calibrated_val_brier']:.6f} {comparison} uncal_brier={cal['uncalibrated_val_brier']:.6f}`)",
        f"- **Adopted deployment version**: `{adopted}`",
        f"- **Primary operating threshold ({primary_ratio}:1 FN:FP demo cost)**: `{payload['primary_threshold']:.6f}`",
        "",
        "## Platt Calibration 5-Fold CV Check (Validation Only)",
        "| Version | Brier Score | ECE (10 bins) | PR-AUC | ROC-AUC |",
        "| --- | ---: | ---: | ---: | ---: |",
        (
            f"| Uncalibrated (`val`) | {cal['uncalibrated_val_brier']:.6f} | "
            f"{cal['uncalibrated_val_ece']:.6f} | "
            f"{payload['val_metrics_uncalibrated']['pr_auc']:.4f} | "
            f"{payload['val_metrics_uncalibrated']['roc_auc']:.4f} |"
        ),
        (
            f"| Platt 5-fold CV (`val` OOF) | {cal['cv_calibrated_val_brier']:.6f} | "
            f"{cal['cv_calibrated_val_ece']:.6f} | - | - |"
        ),
        (
            f"| Platt full-`val` fit | {cal['full_val_calibrated_brier']:.6f} | "
            f"{cal['full_val_calibrated_ece']:.6f} | "
            f"{payload['val_metrics_calibrated_full_val']['pr_auc']:.4f} | "
            f"{payload['val_metrics_calibrated_full_val']['roc_auc']:.4f} |"
        ),
        "",
        f"Fitted full-`val` Platt sigmoid parameters (on raw classifier margin): `a = {cal['platt_a']:.6f}`, `b = {cal['platt_b']:.6f}` (`p_cal = sigmoid(-(a * f(x) + b))`).",
        "",
        "### Per-Fold Validation Calibration Brier Scores",
        "| Fold | Val Rows | Failures | Uncalibrated Brier | Platt Calibrated Brier |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for fold in cal["fold_briers"]:
        lines.append(
            f"| {int(fold['fold'])} | {int(fold['n_val'])} | {int(fold['val_failures'])} | "
            f"{float(fold['uncalibrated_brier']):.6f} | {float(fold['calibrated_brier']):.6f} |"
        )

    for label, key in (
        ("Uncalibrated", "thresholds_uncalibrated"),
        ("Platt-Calibrated (full val fit)", "thresholds_calibrated"),
    ):
        lines.extend(
            [
                "",
                f"## Cost-Sensitivity Thresholds on Validation — {label}",
                "Demo assumptions (`cost_FN = ratio * cost_FP`, `cost_FP = 1`; not real plant costs):",
                "",
                "| Cost Ratio (FN:FP) | Threshold | Total Cost | Expected Cost / Run | TP | FP | FN | Precision | Recall |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for ratio in payload["cost_ratios"]:
            row = payload[key][str(ratio)]
            lines.append(
                f"| {ratio}:1 | {float(row['threshold']):.6f} | {int(row['total_cost'])} | "
                f"{float(row['expected_cost_per_run']):.4f} | {int(row['tp'])} | {int(row['fp'])} | "
                f"{int(row['fn'])} | {float(row['precision']):.4f} | {float(row['recall']):.4f} |"
            )

    lines.extend(
        [
            "",
            "## Summary",
            (
                f"Platt scaling {decision_verb.lower()} on validation 5-fold CV "
                f"(Brier {cal['cv_calibrated_val_brier']:.6f} vs {cal['uncalibrated_val_brier']:.6f}; "
                f"ECE {cal['cv_calibrated_val_ece']:.6f} vs {cal['uncalibrated_val_ece']:.6f}). "
                f"Deployment uses the `{adopted}` predictions with primary 10:1 threshold `{payload['primary_threshold']:.6f}`. "
                "Both uncalibrated and Platt-calibrated versions will be evaluated once on `test.csv` per `docs/TEST_PROTOCOL.md`."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Choose validation-only cost thresholds and evaluate Platt calibration via 5-fold CV.",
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
        "--threshold-output",
        type=Path,
        default=DEFAULT_THRESHOLD_OUTPUT_PATH,
        help=f"Output JSON path for thresholds & calibration choice (default: {DEFAULT_THRESHOLD_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--doc-output",
        type=Path,
        default=DEFAULT_DOC_OUTPUT_PATH,
        help=f"Output markdown path (default: {DEFAULT_DOC_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--calibrated-model-output",
        type=Path,
        default=DEFAULT_CALIBRATED_MODEL_PATH,
        help=f"Output joblib path for fitted Platt calibrator (default: {DEFAULT_CALIBRATED_MODEL_PATH}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for validation threshold & calibration choice."""
    args = build_parser().parse_args(argv)
    if not args.selected_config.exists():
        raise FileNotFoundError(f"Selected config not found: {args.selected_config}")

    selected_config = json.loads(args.selected_config.read_text(encoding="utf-8"))
    train_df, val_df = load_train_val(args.train_path, args.val_path)

    payload, full_calibrator = evaluate_calibration_and_thresholds(
        train_df,
        val_df,
        selected_config=selected_config,
    )

    args.threshold_output.parent.mkdir(parents=True, exist_ok=True)
    args.threshold_output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    args.calibrated_model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(full_calibrator, args.calibrated_model_output)

    report = format_threshold_markdown(payload)
    args.doc_output.parent.mkdir(parents=True, exist_ok=True)
    args.doc_output.write_text(report, encoding="utf-8")

    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

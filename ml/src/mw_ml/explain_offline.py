"""Offline validation explainability, robustness evaluation, and monitoring reference builder."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score

from mw_ml.features import (
    RAW_SOURCE_NUMERIC_COLUMNS,
    REQUIRED_INPUT_COLUMNS,
    build_model_input_frame,
)
from mw_ml.inference import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_REFERENCE_STATS_PATH,
    Predictor,
)
from mw_ml.io import DEFAULT_TRAIN_PATH, DEFAULT_VAL_PATH, TARGET_COLUMN, load_train_val
from mw_ml.schema import MODEL_FEATURE_LABELS, RAW_INPUT_LABELS

DEFAULT_DOC_PATH = Path("docs/EXPLANATIONS_AND_ROBUSTNESS.md")
SANITY_ATOL = 1e-6


@dataclass(frozen=True, slots=True)
class ShiftScenario:
    """Deterministic validation covariate shift scenario."""

    key: str
    label: str
    description: str
    delta_air_k: float = 0.0
    delta_process_k: float = 0.0
    torque_scale: float = 1.0
    rpm_scale: float = 1.0
    wear_scale: float = 1.0


ROBUSTNESS_SCENARIOS: tuple[ShiftScenario, ...] = (
    ShiftScenario("unshifted", "Unshifted validation baseline", "No covariate shift"),
    ShiftScenario(
        "air_temp_plus_2k",
        "Air temperature +2 K",
        "Air temperature [K] shifted +2.0 K",
        delta_air_k=2.0,
    ),
    ShiftScenario(
        "process_temp_plus_2k",
        "Process temperature +2 K",
        "Process temperature [K] shifted +2.0 K",
        delta_process_k=2.0,
    ),
    ShiftScenario(
        "torque_plus_10pct",
        "Torque +10%",
        "Torque [Nm] scaled x1.10",
        torque_scale=1.10,
    ),
    ShiftScenario(
        "torque_minus_10pct",
        "Torque -10%",
        "Torque [Nm] scaled x0.90",
        torque_scale=0.90,
    ),
    ShiftScenario(
        "rpm_plus_10pct",
        "Rotational speed +10%",
        "Rotational speed [rpm] scaled x1.10",
        rpm_scale=1.10,
    ),
    ShiftScenario(
        "tool_wear_plus_20pct",
        "Tool wear +20%",
        "Tool wear [min] scaled x1.20",
        wear_scale=1.20,
    ),
    ShiftScenario(
        "all_small_shifts",
        "Combined small shifts",
        "Air +2 K, Process +2 K, Torque +10%, Speed +10%, Tool wear +20%",
        delta_air_k=2.0,
        delta_process_k=2.0,
        torque_scale=1.10,
        rpm_scale=1.10,
        wear_scale=1.20,
    ),
)

_RAW_COL_TO_KEY: dict[str, str] = {
    "Type": "type",
    **RAW_SOURCE_NUMERIC_COLUMNS,
}


def verify_treeshap_additivity(
    predictor: Predictor,
    raw_df: pd.DataFrame,
    *,
    n_rows: int = 1000,
    atol: float = SANITY_ATOL,
) -> dict[str, Any]:
    """Fail loudly if TreeSHAP contributions + bias != raw_score or sigmoid(raw_score) != predict_proba."""
    sample_df = raw_df.iloc[: min(n_rows, len(raw_df))].copy()
    if len(sample_df) == 0:
        raise ValueError("Cannot run TreeSHAP sanity check on an empty DataFrame.")

    features_df = build_model_input_frame(sample_df, feature_set=predictor.feature_set)
    with predictor._lock:
        pipeline_probs = np.asarray(
            predictor._pipeline.predict_proba(features_df)[:, 1],
            dtype=float,
        )
    _, contrib_matrix, raw_scores = predictor.transform_and_explain_matrix(features_df)

    contrib_sum = contrib_matrix.sum(axis=1)
    max_raw_diff = float(np.max(np.abs(contrib_sum - raw_scores)))
    if max_raw_diff > atol:
        raise RuntimeError(
            f"TreeSHAP additivity check failed: max |sum(contrib)+bias - raw_score| = "
            f"{max_raw_diff:.3e} (> {atol:.1e})."
        )

    sigmoid_probs = np.asarray(Predictor.sigmoid(raw_scores), dtype=float)
    max_prob_diff = float(np.max(np.abs(sigmoid_probs - pipeline_probs)))
    if max_prob_diff > atol:
        raise RuntimeError(
            f"TreeSHAP probability parity check failed: max |sigmoid(raw_score) - predict_proba| = "
            f"{max_prob_diff:.3e} (> {atol:.1e})."
        )

    return {
        "n_rows_checked": len(sample_df),
        "tolerance": float(atol),
        "max_raw_score_diff": max_raw_diff,
        "max_probability_diff": max_prob_diff,
        "passed": True,
    }


def compute_permutation_importance(
    predictor: Predictor,
    raw_df: pd.DataFrame,
    y_true: np.ndarray,
    *,
    n_repeats: int = 20,
    seed: int = 0,
) -> dict[str, Any]:
    """Permute raw columns BEFORE physics feature building and measure PR-AUC drop."""
    base_features = build_model_input_frame(raw_df, feature_set=predictor.feature_set)
    with predictor._lock:
        base_probs = np.asarray(
            predictor._pipeline.predict_proba(base_features)[:, 1],
            dtype=float,
        )
    baseline_pr_auc = float(average_precision_score(y_true, base_probs))
    rng = np.random.default_rng(seed)
    n_rows = len(raw_df)

    rows_out: list[dict[str, Any]] = []
    for raw_col in REQUIRED_INPUT_COLUMNS:
        feature_key = _RAW_COL_TO_KEY[raw_col]
        orig_values = raw_df[raw_col].to_numpy()
        drops: list[float] = []
        for _ in range(n_repeats):
            perm_df = raw_df[list(REQUIRED_INPUT_COLUMNS)].copy()
            perm_idx = rng.permutation(n_rows)
            perm_df[raw_col] = orig_values[perm_idx]
            perm_features = build_model_input_frame(perm_df, feature_set=predictor.feature_set)
            with predictor._lock:
                perm_probs = np.asarray(
                    predictor._pipeline.predict_proba(perm_features)[:, 1],
                    dtype=float,
                )
            perm_score = float(average_precision_score(y_true, perm_probs))
            drops.append(baseline_pr_auc - perm_score)

        drops_arr = np.asarray(drops, dtype=float)
        rows_out.append(
            {
                "feature": feature_key,
                "raw_column": raw_col,
                "label": RAW_INPUT_LABELS.get(feature_key, feature_key),
                "pr_auc_drop_mean": float(np.mean(drops_arr)),
                "pr_auc_drop_std": float(np.std(drops_arr, ddof=1)) if n_repeats > 1 else 0.0,
            }
        )

    rows_out.sort(key=lambda item: (-item["pr_auc_drop_mean"], item["feature"]))
    return {
        "metric": "pr_auc",
        "baseline_pr_auc": baseline_pr_auc,
        "n_repeats": int(n_repeats),
        "seed": int(seed),
        "n_rows": int(n_rows),
        "features": rows_out,
    }


def compute_global_treeshap(
    predictor: Predictor,
    raw_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Compute mean |TreeSHAP log-odds contribution| across raw_df for all model features."""
    features_df = build_model_input_frame(raw_df, feature_set=predictor.feature_set)
    _, contrib_matrix, _ = predictor.transform_and_explain_matrix(features_df)
    mean_abs = np.mean(np.abs(contrib_matrix[:, :-1]), axis=0)
    mean_signed = np.mean(contrib_matrix[:, :-1], axis=0)

    out: list[dict[str, Any]] = []
    for idx, feat_name in enumerate(predictor.feature_names):
        out.append(
            {
                "feature": feat_name,
                "label": MODEL_FEATURE_LABELS.get(feat_name, feat_name),
                "mean_abs_contribution": float(mean_abs[idx]),
                "mean_signed_contribution": float(mean_signed[idx]),
            }
        )
    out.sort(key=lambda item: (-item["mean_abs_contribution"], item["feature"]))
    return out


def compute_train_reference_distributions(train_df: pd.DataFrame) -> dict[str, Any]:
    """Compute quantile bin edges (-inf..+inf) for 5 numeric raw inputs + proportions for Type."""
    n_rows = len(train_df)
    if n_rows == 0:
        raise ValueError("train_df must be non-empty.")

    features_ref: dict[str, Any] = {}

    type_series = train_df["Type"].astype(str)
    categories = ["L", "M", "H"]
    type_counts = [int((type_series == cat).sum()) for cat in categories]
    features_ref["type"] = {
        "feature": "type",
        "raw_column": "Type",
        "label": RAW_INPUT_LABELS["type"],
        "kind": "categorical",
        "categories": categories,
        "bin_labels": categories,
        "train_counts": type_counts,
        "train_proportions": [cnt / n_rows for cnt in type_counts],
    }

    quantiles = np.linspace(0.0, 1.0, 11)
    for src_col, field_key in RAW_SOURCE_NUMERIC_COLUMNS.items():
        vals = pd.to_numeric(train_df[src_col], errors="raise").to_numpy(dtype=float)
        raw_edges = np.quantile(vals, quantiles)
        interior_edges = [float(x) for x in np.unique(np.round(raw_edges[1:-1], 8))]
        bin_indices = np.digitize(vals, interior_edges, right=False)
        n_bins = len(interior_edges) + 1
        counts = [int(np.sum(bin_indices == b)) for b in range(n_bins)]

        bin_labels: list[str] = []
        for b_idx in range(n_bins):
            if b_idx == 0:
                bin_labels.append(f"< {interior_edges[0]:g}" if interior_edges else "all")
            elif b_idx == n_bins - 1:
                bin_labels.append(f">= {interior_edges[-1]:g}")
            else:
                bin_labels.append(f"[{interior_edges[b_idx - 1]:g}, {interior_edges[b_idx]:g})")

        features_ref[field_key] = {
            "feature": field_key,
            "raw_column": src_col,
            "label": RAW_INPUT_LABELS[field_key],
            "kind": "numeric_quantile",
            "interior_edges": interior_edges,
            "bin_edges": ["-inf", *interior_edges, "+inf"],
            "bin_labels": bin_labels,
            "train_counts": counts,
            "train_proportions": [cnt / n_rows for cnt in counts],
        }

    return features_ref


def compute_validation_reference_distribution(
    predictor: Predictor,
    val_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute 10 fixed [0, 1] probability histogram bins and validation alert rate."""
    features_df = build_model_input_frame(val_df, feature_set=predictor.feature_set)
    with predictor._lock:
        probs = np.asarray(
            predictor._pipeline.predict_proba(features_df)[:, 1],
            dtype=float,
        )
    n_rows = len(probs)
    bins = np.minimum(9, np.maximum(0, np.floor(probs * 10.0).astype(int)))
    counts = [int(np.sum(bins == i)) for i in range(10)]
    hist = [
        {
            "bin_start": i / 10.0,
            "bin_end": (i + 1) / 10.0,
            "label": f"{i * 10}-{(i + 1) * 10}%",
            "count": counts[i],
            "proportion": counts[i] / n_rows if n_rows > 0 else 0.0,
        }
        for i in range(10)
    ]
    alerts = probs >= predictor.threshold_used
    return {
        "n_rows": int(n_rows),
        "n_failures": int(val_df[TARGET_COLUMN].sum()) if TARGET_COLUMN in val_df.columns else None,
        "threshold": float(predictor.threshold_used),
        "alert_rate": float(np.mean(alerts)) if n_rows > 0 else 0.0,
        "mean_probability": float(np.mean(probs)) if n_rows > 0 else 0.0,
        "probability_histogram": hist,
    }


def _apply_shift_scenario(raw_df: pd.DataFrame, scenario: ShiftScenario) -> pd.DataFrame:
    shifted = raw_df[list(REQUIRED_INPUT_COLUMNS)].copy()
    if scenario.delta_air_k != 0.0:
        shifted["Air temperature [K]"] = shifted["Air temperature [K]"] + scenario.delta_air_k
    if scenario.delta_process_k != 0.0:
        shifted["Process temperature [K]"] = (
            shifted["Process temperature [K]"] + scenario.delta_process_k
        )
    if scenario.torque_scale != 1.0:
        shifted["Torque [Nm]"] = shifted["Torque [Nm]"] * scenario.torque_scale
    if scenario.rpm_scale != 1.0:
        shifted["Rotational speed [rpm]"] = shifted["Rotational speed [rpm]"] * scenario.rpm_scale
    if scenario.wear_scale != 1.0:
        shifted["Tool wear [min]"] = shifted["Tool wear [min]"] * scenario.wear_scale
    return shifted


def _score_validation_frame(
    predictor: Predictor,
    shifted_raw_df: pd.DataFrame,
    y_true: np.ndarray,
) -> dict[str, float | int]:
    features_df = build_model_input_frame(shifted_raw_df, feature_set=predictor.feature_set)
    with predictor._lock:
        probs = np.asarray(
            predictor._pipeline.predict_proba(features_df)[:, 1],
            dtype=float,
        )
    preds = (probs >= predictor.threshold_used).astype(int)
    y_int = y_true.astype(int)
    tp = int(np.sum((preds == 1) & (y_int == 1)))
    fp = int(np.sum((preds == 1) & (y_int == 0)))
    fn = int(np.sum((preds == 0) & (y_int == 1)))
    tn = int(np.sum((preds == 0) & (y_int == 0)))
    return {
        "pr_auc": float(average_precision_score(y_int, probs)),
        "recall": float(recall_score(y_int, preds, zero_division=0)),
        "precision": float(precision_score(y_int, preds, zero_division=0)),
        "alert_rate": float(np.mean(preds)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def evaluate_robustness_shifts(
    predictor: Predictor,
    val_df: pd.DataFrame,
    y_true: np.ndarray,
    *,
    scenarios: tuple[ShiftScenario, ...] = ROBUSTNESS_SCENARIOS,
) -> list[dict[str, Any]]:
    """Evaluate fixed covariate shifts on val_df vs unshifted via the shared scoring path."""
    results: list[dict[str, Any]] = []
    baseline_metrics: dict[str, float | int] | None = None

    for scenario in scenarios:
        shifted_df = _apply_shift_scenario(val_df, scenario)
        metrics = _score_validation_frame(predictor, shifted_df, y_true)
        if baseline_metrics is None:
            baseline_metrics = metrics
        results.append(
            {
                "scenario": scenario.key,
                "label": scenario.label,
                "description": scenario.description,
                "pr_auc": float(metrics["pr_auc"]),
                "recall": float(metrics["recall"]),
                "precision": float(metrics["precision"]),
                "alert_rate": float(metrics["alert_rate"]),
                "tp": int(metrics["tp"]),
                "fp": int(metrics["fp"]),
                "fn": int(metrics["fn"]),
                "tn": int(metrics["tn"]),
                "delta_pr_auc": float(metrics["pr_auc"]) - float(baseline_metrics["pr_auc"]),
                "delta_recall": float(metrics["recall"]) - float(baseline_metrics["recall"]),
                "delta_precision": float(metrics["precision"]) - float(baseline_metrics["precision"]),
            }
        )
    return results


def build_reference_stats_payload(
    *,
    predictor: Predictor,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    n_repeats: int = 20,
    seed: int = 0,
    sanity_rows: int = 1000,
) -> dict[str, Any]:
    """Run all offline explainability, sanity, reference-stat, and robustness calculations."""
    y_val = pd.to_numeric(val_df[TARGET_COLUMN], errors="raise").to_numpy(dtype=int)
    sanity = verify_treeshap_additivity(predictor, val_df, n_rows=sanity_rows)
    perm_importance = compute_permutation_importance(
        predictor,
        val_df,
        y_val,
        n_repeats=n_repeats,
        seed=seed,
    )
    global_shap = compute_global_treeshap(predictor, val_df)
    train_inputs = compute_train_reference_distributions(train_df)
    val_prediction_ref = compute_validation_reference_distribution(predictor, val_df)
    robustness = evaluate_robustness_shifts(predictor, val_df, y_val)

    return {
        "schema_version": 1,
        "model_version": predictor.model_version,
        "generated_at": datetime.now(UTC).isoformat(),
        "splits_used": {
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "val_failures": int(y_val.sum()),
            "test_set_touched": False,
        },
        "sanity_check": sanity,
        "global_importance": {
            "units": "log-odds",
            "permutation_importance": perm_importance,
            "mean_abs_treeshap": global_shap,
        },
        "train_input_distributions": train_inputs,
        "validation_prediction_distribution": val_prediction_ref,
        "robustness_checks": {
            "threshold": float(predictor.threshold_used),
            "val_rows": len(val_df),
            "val_failures": int(y_val.sum()),
            "scenarios": robustness,
        },
    }


def render_explanations_markdown(payload: dict[str, Any]) -> str:
    """Format observed explainability, sanity check, and robustness results to Markdown."""
    sanity = payload["sanity_check"]
    perm = payload["global_importance"]["permutation_importance"]
    shap_rows = payload["global_importance"]["mean_abs_treeshap"]
    val_ref = payload["validation_prediction_distribution"]
    rob_rows = payload["robustness_checks"]["scenarios"]
    splits = payload["splits_used"]

    lines = [
        "# Offline Model Explanations & Shift Robustness",
        "",
        "Descriptive post-hoc analysis of the already-locked `lgbm-physics-v1` model using `train.csv` and `val.csv` only (`test.csv` untouched; no retraining, threshold, or calibration changes).",
        "",
        "## Dataset Splits Used & Sanity Check",
        "",
        f"- **Training reference**: `train.csv` (`{splits['train_rows']}` rows) — used strictly for quantile monitoring bin edges and input proportions.",
        f"- **Validation evaluation**: `val.csv` (`{splits['val_rows']}` rows, `{splits['val_failures']}` failures, base rate `{splits['val_failures'] / splits['val_rows']:.4%}`) — used for permutation importance, mean `|TreeSHAP|`, prediction reference distribution, and covariate shift checks.",
        f"- **Test set touched**: `{splits['test_set_touched']}` (`test.csv` never read).",
        f"- **TreeSHAP additivity & sigmoid parity check (`{sanity['n_rows_checked']}` validation rows, tolerance `{sanity['tolerance']:.1e}`)**:",
        f"  - Max `|sum(contributions) + bias - raw_score|`: `{sanity['max_raw_score_diff']:.3e}`",
        f"  - Max `|sigmoid(raw_score) - predict_proba|`: `{sanity['max_probability_diff']:.3e}`",
        "",
        "## Global Importance (`val.csv`)",
        "",
        "### 1. Grouped Raw-Input Permutation Importance (PR-AUC Drop, 20 repeats, seed=0)",
        "",
        "Raw columns were permuted **before** physics feature computation so derived features (`power_w`, `temp_diff_k`, `wear_x_torque`) moved jointly with their source inputs.",
        "",
        f"Unshifted validation PR-AUC baseline: `{perm['baseline_pr_auc']:.4f}`.",
        "",
        "| Raw input | Column | Mean PR-AUC drop | Std |",
        "| --- | --- | ---: | ---: |",
    ]
    for row in perm["features"]:
        lines.append(
            f"| {row['label']} | `{row['feature']}` | {row['pr_auc_drop_mean']:.4f} | {row['pr_auc_drop_std']:.4f} |"
        )

    lines.extend(
        [
            "",
            "### 2. Mean Absolute LightGBM TreeSHAP Contribution (`val.csv`, log-odds)",
            "",
            "| Model feature | Feature key | Mean |TreeSHAP| (log-odds) | Mean signed (log-odds) |",
            "| --- | --- | ---: | ---: |",
        ]
    )
    for row in shap_rows:
        lines.append(
            f"| {row['label']} | `{row['feature']}` | {row['mean_abs_contribution']:.4f} | {row['mean_signed_contribution']:+.4f} |"
        )

    lines.extend(
        [
            "",
            f"## Validation Reference Distribution (Threshold `{val_ref['threshold']:.4f}`)",
            "",
            f"- **Validation alert rate**: `{val_ref['alert_rate']:.4%}`",
            f"- **Validation mean probability**: `{val_ref['mean_probability']:.4f}`",
            "",
            "## Covariate Shift Robustness (`val.csv`, `n={val_rows}`, `{val_failures}` failures)".format(
                val_rows=splits["val_rows"],
                val_failures=splits["val_failures"],
            ),
            "",
            "Fixed shifts were applied to raw validation columns before physics feature derivation; threshold stayed frozen at `0.330490`.",
            "",
            "| Scenario | PR-AUC | Recall | Precision | Alert rate | TP / FP / FN / TN |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for r in rob_rows:
        lines.append(
            f"| {r['label']} | {r['pr_auc']:.4f} ({r['delta_pr_auc']:+.4f}) | "
            f"{r['recall']:.4f} ({r['delta_recall']:+.4f}) | "
            f"{r['precision']:.4f} ({r['delta_precision']:+.4f}) | "
            f"{r['alert_rate']:.4%} | {r['tp']} / {r['fp']} / {r['fn']} / {r['tn']} |"
        )

    lines.extend(
        [
            "",
            "## Honest Caveats",
            "",
            "- **Correlated inputs share permutation credit**: Even after permuting raw inputs prior to physics feature creation, correlated physical variables (for example, `air_temperature_k` and `process_temperature_k`, or `torque_nm` and `rotational_speed_rpm`) share importance across trees, and permuting one column can create physically implausible combinations.",
            "- **Log-odds, not probability additivity**: LightGBM `pred_contrib=True` decomposes the raw log-odds margin before the logistic sigmoid (`sigma`), so feature contributions do not add linearly on the probability scale.",
            "- **Model behavior, not causal physics**: Both permutation drops and TreeSHAP values describe how the trained LightGBM trees use features to approximate the synthetic decision rules—not physical root causes of mechanical failure.",
            "- **Synthetic dataset & small validation failure sample**: AI4I 2020 is synthetic, and `val.csv` contains only `45` failure events out of `2,000` rows, making precision/recall differences under single-step shifts noisy (each single failure changes recall by ~`0.0222`).",
            "- **Locked test set remains untouched**: None of these analyses read or evaluate `data/processed/test.csv`.",
            "",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for offline explanation and reference stats generation."""
    parser = argparse.ArgumentParser(
        description=(
            "Compute offline validation permutation importance, LightGBM TreeSHAP summaries, "
            "train/val monitoring reference stats, and covariate shift robustness without reading test.csv."
        ),
    )
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--val-path", type=Path, default=DEFAULT_VAL_PATH)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_REFERENCE_STATS_PATH)
    parser.add_argument("--output-doc", type=Path, default=DEFAULT_DOC_PATH)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sanity-rows", type=int, default=1000)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run offline explainability + robustness analysis and emit JSON and Markdown artifacts."""
    args = build_parser().parse_args(argv)
    train_df, val_df = load_train_val(args.train_path, args.val_path)
    predictor = Predictor.load(args.model_path, manifest_path=args.manifest_path, verify=True)

    payload = build_reference_stats_payload(
        predictor=predictor,
        train_df=train_df,
        val_df=val_df,
        n_repeats=args.repeats,
        seed=args.seed,
        sanity_rows=args.sanity_rows,
    )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    doc_text = render_explanations_markdown(payload)
    args.output_doc.parent.mkdir(parents=True, exist_ok=True)
    args.output_doc.write_text(doc_text, encoding="utf-8")

    print(f"Wrote reference stats to {args.output_json}")
    print(f"Wrote report to {args.output_doc}")
    print(json.dumps(payload["sanity_check"], indent=2))
    print("\nPermutation importance (PR-AUC drop):")
    for row in payload["global_importance"]["permutation_importance"]["features"]:
        print(
            f"  {row['feature']:22s} mean={row['pr_auc_drop_mean']:.4f} std={row['pr_auc_drop_std']:.4f}"
        )
    print("\nMean |TreeSHAP| (log-odds):")
    for row in payload["global_importance"]["mean_abs_treeshap"]:
        print(f"  {row['feature']:22s} mean_abs={row['mean_abs_contribution']:.4f}")
    print("\nRobustness shifts (val.csv):")
    for r in payload["robustness_checks"]["scenarios"]:
        print(
            f"  {r['scenario']:22s} PR-AUC={r['pr_auc']:.4f} Recall={r['recall']:.4f} "
            f"Precision={r['precision']:.4f} (TP={r['tp']} FP={r['fp']} FN={r['fn']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

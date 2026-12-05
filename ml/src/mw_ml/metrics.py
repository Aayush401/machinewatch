"""Binary classification evaluation metric helpers."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def recall_at_min_precision(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    min_precision: float = 0.5,
) -> float:
    """Return the maximum recall achieved at any threshold with precision >= min_precision."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    precision, recall, _thresholds = precision_recall_curve(y_true_arr, y_prob_arr)
    # Exclude the final sentinel point (precision=1.0, recall=0.0) that has no threshold.
    valid_prec = precision[:-1]
    valid_rec = recall[:-1]
    mask = valid_prec >= min_precision
    if not np.any(mask):
        return 0.0
    return float(np.max(valid_rec[mask]))


def _validate_binary_inputs(y_true: ArrayLike, y_prob: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    if y_true_arr.shape != y_prob_arr.shape:
        raise ValueError(
            f"Shape mismatch: y_true has shape {y_true_arr.shape}, "
            f"y_prob has shape {y_prob_arr.shape}."
        )
    if y_true_arr.size == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")
    return y_true_arr, y_prob_arr


def compute_binary_metrics(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    threshold: float = 0.5,
    min_precision: float = 0.5,
) -> dict[str, float]:
    """Compute PR-AUC, ROC-AUC, Brier score, recall@precision>=0.5, and thresholded metrics."""
    y_true_arr, y_prob_arr = _validate_binary_inputs(y_true, y_prob)

    y_pred = (y_prob_arr >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true_arr, y_prob_arr)),
        "roc_auc": float(roc_auc_score(y_true_arr, y_prob_arr)),
        "brier": float(brier_score_loss(y_true_arr, y_prob_arr)),
        "recall_at_precision_0_5": recall_at_min_precision(
            y_true_arr, y_prob_arr, min_precision=min_precision
        ),
        "recall_at_0_5": float(recall_score(y_true_arr, y_pred, zero_division=0.0)),
        "precision_at_0_5": float(precision_score(y_true_arr, y_pred, zero_division=0.0)),
    }


def compute_confusion_and_cost(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    threshold: float,
    cost_fn: int = 10,
    cost_fp: int = 1,
) -> dict[str, float | int]:
    """Compute confusion counts, precision, recall, total cost, and expected cost per run."""
    y_true_arr, y_prob_arr = _validate_binary_inputs(y_true, y_prob)
    y_pred = (y_prob_arr >= threshold).astype(int)

    tp = int(np.sum((y_true_arr == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true_arr == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true_arr == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true_arr == 0) & (y_pred == 0)))

    total_cost = int(cost_fn * fn + cost_fp * fp)
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "total_cost": total_cost,
        "expected_cost_per_run": float(total_cost / y_true_arr.size),
    }


def compute_ece_and_reliability(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, float | int | str]]]:
    """Compute Expected Calibration Error (ECE) and equal-width reliability table."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}.")
    y_true_arr, y_prob_arr = _validate_binary_inputs(y_true, y_prob)
    probs = np.clip(y_prob_arr, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    n = int(y_true_arr.size)
    ece = 0.0
    table: list[dict[str, float | int | str]] = []
    for idx in range(n_bins):
        low = float(edges[idx])
        high = float(edges[idx + 1])
        if idx < n_bins - 1:
            mask = (probs >= low) & (probs < high)
            label = f"[{low:.1f}, {high:.1f})"
        else:
            mask = (probs >= low) & (probs <= high)
            label = f"[{low:.1f}, {high:.1f}]"

        count = int(np.sum(mask))
        if count > 0:
            mean_pred = float(np.mean(probs[mask]))
            frac_pos = float(np.mean(y_true_arr[mask]))
            abs_diff = float(abs(frac_pos - mean_pred))
            ece += (count / n) * abs_diff
        else:
            mean_pred = math.nan
            frac_pos = math.nan
            abs_diff = math.nan

        table.append(
            {
                "bin": label,
                "lower": low,
                "upper": high,
                "count": count,
                "mean_pred": mean_pred,
                "frac_pos": frac_pos,
                "abs_diff": abs_diff,
            }
        )
    return float(ece), table


def moving_block_bootstrap_ci(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    threshold: float,
    block_length: int = 50,
    n_resamples: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, dict[str, float]]:
    """Compute moving-block bootstrap percentile CIs preserving local UDI order."""
    if block_length < 1:
        raise ValueError(f"block_length must be >= 1, got {block_length}.")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")

    y_true_arr, y_prob_arr = _validate_binary_inputs(y_true, y_prob)
    n = int(y_true_arr.size)
    eff_block = min(block_length, n)
    n_blocks = math.ceil(n / eff_block)
    max_start = n - eff_block

    rng = np.random.default_rng(seed)
    offsets = np.arange(eff_block)

    pr_aucs = np.full(n_resamples, np.nan, dtype=float)
    roc_aucs = np.full(n_resamples, np.nan, dtype=float)
    briers = np.empty(n_resamples, dtype=float)
    recalls = np.empty(n_resamples, dtype=float)
    precisions = np.empty(n_resamples, dtype=float)

    for idx in range(n_resamples):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        boot_idx = (starts[:, None] + offsets[None, :]).ravel()[:n]
        yt = y_true_arr[boot_idx]
        yp = y_prob_arr[boot_idx]

        briers[idx] = float(np.mean((yp - yt) ** 2))
        y_pred = yp >= threshold
        tp = int(np.sum((yt == 1) & y_pred))
        fp = int(np.sum((yt == 0) & y_pred))
        fn = int(np.sum((yt == 1) & ~y_pred))
        precisions[idx] = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recalls[idx] = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

        if np.any(yt == 1) and np.any(yt == 0):
            pr_aucs[idx] = float(average_precision_score(yt, yp))
            roc_aucs[idx] = float(roc_auc_score(yt, yp))

    point_brier = float(brier_score_loss(y_true_arr, y_prob_arr))
    point_conf = compute_confusion_and_cost(y_true_arr, y_prob_arr, threshold=threshold)
    has_both = bool(np.any(y_true_arr == 1) and np.any(y_true_arr == 0))
    point_estimates = {
        "pr_auc": float(average_precision_score(y_true_arr, y_prob_arr)) if has_both else math.nan,
        "roc_auc": float(roc_auc_score(y_true_arr, y_prob_arr)) if has_both else math.nan,
        "brier": point_brier,
        "recall": float(point_conf["recall"]),
        "precision": float(point_conf["precision"]),
    }

    low_q = 100.0 * (alpha / 2.0)
    high_q = 100.0 * (1.0 - alpha / 2.0)
    samples = {
        "pr_auc": pr_aucs,
        "roc_auc": roc_aucs,
        "brier": briers,
        "recall": recalls,
        "precision": precisions,
    }

    out: dict[str, dict[str, float]] = {}
    for metric_name, arr in samples.items():
        valid = arr[~np.isnan(arr)]
        if valid.size == 0:
            ci_low, ci_high = math.nan, math.nan
        else:
            ci_low = float(np.percentile(valid, low_q))
            ci_high = float(np.percentile(valid, high_q))
        out[metric_name] = {
            "estimate": point_estimates[metric_name],
            "ci_low": ci_low,
            "ci_high": ci_high,
            "n_valid": int(valid.size),
        }
    return out

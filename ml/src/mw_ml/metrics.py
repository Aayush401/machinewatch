"""Binary classification evaluation metric helpers."""

from __future__ import annotations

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


def compute_binary_metrics(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    threshold: float = 0.5,
    min_precision: float = 0.5,
) -> dict[str, float]:
    """Compute PR-AUC, ROC-AUC, Brier score, recall@precision>=0.5, and thresholded metrics."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    if y_true_arr.shape != y_prob_arr.shape:
        raise ValueError(
            f"Shape mismatch: y_true has shape {y_true_arr.shape}, "
            f"y_prob has shape {y_prob_arr.shape}."
        )
    if y_true_arr.size == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")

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

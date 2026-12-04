import numpy as np
import pytest

from mw_ml.metrics import compute_binary_metrics, recall_at_min_precision


def test_compute_binary_metrics_perfect_separation() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9])
    metrics = compute_binary_metrics(y_true, y_prob)

    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["recall_at_precision_0_5"] == pytest.approx(1.0)
    assert metrics["recall_at_0_5"] == pytest.approx(1.0)
    assert metrics["precision_at_0_5"] == pytest.approx(1.0)
    expected_brier = float(np.mean((y_prob - y_true) ** 2))
    assert metrics["brier"] == pytest.approx(expected_brier)


def test_compute_binary_metrics_constant_low_probabilities() -> None:
    y_true = np.array([0, 0, 0, 0, 1])
    y_prob = np.array([0.05, 0.05, 0.05, 0.05, 0.05])
    metrics = compute_binary_metrics(y_true, y_prob)

    assert metrics["recall_at_precision_0_5"] == pytest.approx(0.0)
    assert metrics["recall_at_0_5"] == pytest.approx(0.0)
    assert metrics["precision_at_0_5"] == pytest.approx(0.0)


def test_recall_at_min_precision_threshold_tradeoff() -> None:
    # Positives at probs [0.9, 0.4, 0.1]; negatives at [0.8, 0.7, 0.3, 0.25, 0.2].
    # At threshold 0.9: TP=1, FP=0 -> prec=1.0, rec=1/3
    # At threshold 0.4: TP=2, FP=2 -> prec=0.5, rec=2/3
    # At threshold 0.1: TP=3, FP=5 -> prec=0.375 (< 0.5), rec=1.0
    # At threshold 0.5: TP=1, FP=2 -> prec=1/3, rec=1/3
    y_true = np.array([1, 0, 0, 1, 0, 0, 0, 1])
    y_prob = np.array([0.9, 0.8, 0.7, 0.4, 0.3, 0.25, 0.2, 0.1])

    assert recall_at_min_precision(y_true, y_prob, min_precision=0.5) == pytest.approx(2 / 3)
    metrics = compute_binary_metrics(y_true, y_prob)
    assert metrics["recall_at_0_5"] == pytest.approx(1 / 3)
    assert metrics["precision_at_0_5"] == pytest.approx(1 / 3)


def test_compute_binary_metrics_validates_inputs() -> None:
    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_binary_metrics([0, 1], [0.5])

    with pytest.raises(ValueError, match="empty"):
        compute_binary_metrics([], [])

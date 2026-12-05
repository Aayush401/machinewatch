"""Shared monitoring drift helpers (PSI calculation and convention thresholds)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

PSI_EPSILON = 1e-6
PSI_MODERATE_THRESHOLD = 0.1
PSI_LARGE_THRESHOLD = 0.25
PSI_THRESHOLDS_NOTE = (
    "PSI status cutoffs (< 0.10 stable, 0.10 to 0.25 moderate shift, > 0.25 large shift) "
    "are industry rules-of-thumb conventions, not statistically calibrated hypothesis tests."
)

PsiStatus = Literal["stable", "moderate shift", "large shift"]


def compute_psi(
    expected_proportions: Sequence[float],
    actual_proportions: Sequence[float],
    *,
    epsilon: float = PSI_EPSILON,
) -> float:
    """Compute Population Stability Index cleanly, handling zero/empty bins via epsilon."""
    if len(expected_proportions) != len(actual_proportions):
        raise ValueError(
            f"Bin length mismatch: expected {len(expected_proportions)}, "
            f"got {len(actual_proportions)}."
        )
    if not expected_proportions:
        raise ValueError("PSI requires at least one bin.")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive.")

    exp_clamped = [max(float(p), epsilon) for p in expected_proportions]
    act_clamped = [max(float(p), epsilon) for p in actual_proportions]
    exp_sum = sum(exp_clamped)
    act_sum = sum(act_clamped)

    psi = 0.0
    for exp_v, act_v in zip(exp_clamped, act_clamped):
        p_exp = exp_v / exp_sum
        p_act = act_v / act_sum
        psi += (p_act - p_exp) * math.log(p_act / p_exp)
    return float(max(0.0, psi))


def classify_psi_status(psi_value: float) -> PsiStatus:
    """Classify PSI against rule-of-thumb drift conventions."""
    if psi_value < PSI_MODERATE_THRESHOLD:
        return "stable"
    if psi_value <= PSI_LARGE_THRESHOLD:
        return "moderate shift"
    return "large shift"

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from mw_ml.explain_offline import (
    evaluate_robustness_shifts,
    verify_treeshap_additivity,
)
from mw_ml.features import PHYSICS_FEATURE_COLUMNS
from mw_ml.inference import DEFAULT_REFERENCE_STATS_PATH, Predictor
from mw_ml.monitoring import classify_psi_status, compute_psi
from mw_ml.schema import MODEL_FEATURE_LABELS, RunInput

pytestmark = pytest.mark.unit


def _synthetic_raw_df(n_rows: int = 24) -> tuple[pd.DataFrame, np.ndarray]:
    rows: list[dict[str, object]] = []
    targets: list[int] = []
    for i in range(n_rows):
        machine_type = ("L", "M", "H")[i % 3]
        air_k = 298.0 + (i % 6) * 0.8
        proc_k = air_k + 9.5 + (i % 3) * 0.4
        is_risky = i % 4 == 0
        rpm = 1260.0 + i * 5 if is_risky else 1650.0 + (i % 5) * 45
        torque = 64.0 + (i % 4) * 3 if is_risky else 34.0 + (i % 5) * 3
        wear = 190.0 + (i % 5) * 8 if is_risky else 45.0 + (i % 6) * 15
        rows.append(
            {
                "Type": machine_type,
                "Air temperature [K]": air_k,
                "Process temperature [K]": proc_k,
                "Rotational speed [rpm]": rpm,
                "Torque [Nm]": torque,
                "Tool wear [min]": wear,
            }
        )
        targets.append(1 if is_risky else 0)
    return pd.DataFrame(rows), np.asarray(targets, dtype=int)


def test_contributions_additivity_shape_and_feature_order_on_committed_model() -> None:
    predictor = Predictor.load()
    assert list(predictor.feature_names) == list(PHYSICS_FEATURE_COLUMNS)

    synthetic_df, _ = _synthetic_raw_df(20)
    sanity = verify_treeshap_additivity(predictor, synthetic_df, n_rows=20, atol=1e-6)
    assert sanity["passed"] is True
    assert sanity["max_raw_score_diff"] <= 1e-6
    assert sanity["max_probability_diff"] <= 1e-6

    run = RunInput(
        type="M",
        air_temperature_k=301.2,
        process_temperature_k=310.9,
        rotational_speed_rpm=1290.0,
        torque_nm=68.5,
        tool_wear_min=205.0,
    )
    pred = predictor.predict_one(run, include_contributions=True)
    assert pred.contributions is not None
    assert pred.contributions.units == "log-odds"
    assert len(pred.contributions.features) == 6
    abs_vals = [abs(f.contribution) for f in pred.contributions.features]
    assert abs_vals == sorted(abs_vals, reverse=True)
    for item in pred.contributions.features:
        assert item.name in PHYSICS_FEATURE_COLUMNS
        assert item.label == MODEL_FEATURE_LABELS[item.name]
        expected_dir = "raises risk" if item.contribution >= 0.0 else "lowers risk"
        assert item.direction == expected_dir

    # Shared explain_one helper returns the identical breakdown.
    assert predictor.explain_one(run) == pred.contributions


def test_reference_stats_schema_matches_committed_artifact() -> None:
    assert DEFAULT_REFERENCE_STATS_PATH.exists(), "Run `python -m mw_ml.explain_offline` first."
    data = json.loads(DEFAULT_REFERENCE_STATS_PATH.read_text(encoding="utf-8"))

    for key in (
        "schema_version",
        "model_version",
        "generated_at",
        "splits_used",
        "sanity_check",
        "global_importance",
        "train_input_distributions",
        "validation_prediction_distribution",
        "robustness_checks",
    ):
        assert key in data

    assert data["splits_used"]["test_set_touched"] is False
    assert data["sanity_check"]["passed"] is True
    assert data["sanity_check"]["n_rows_checked"] == 1000
    assert data["sanity_check"]["max_raw_score_diff"] <= 1e-6
    assert data["sanity_check"]["max_probability_diff"] <= 1e-6

    train_inputs = data["train_input_distributions"]
    expected_raw_keys = {
        "type",
        "air_temperature_k",
        "process_temperature_k",
        "rotational_speed_rpm",
        "torque_nm",
        "tool_wear_min",
    }
    assert set(train_inputs.keys()) == expected_raw_keys
    for key, spec in train_inputs.items():
        props = spec["train_proportions"]
        assert math.isclose(sum(props), 1.0, abs_tol=1e-6)
        if key == "type":
            assert spec["kind"] == "categorical"
            assert spec["categories"] == ["L", "M", "H"]
        else:
            assert spec["kind"] == "numeric_quantile"
            assert spec["bin_edges"][0] == "-inf"
            assert spec["bin_edges"][-1] == "+inf"
            assert len(spec["bin_edges"]) == len(props) + 1
            assert len(spec["interior_edges"]) == len(props) - 1

    val_ref = data["validation_prediction_distribution"]
    assert len(val_ref["probability_histogram"]) == 10
    assert math.isclose(sum(b["proportion"] for b in val_ref["probability_histogram"]), 1.0, abs_tol=1e-6)
    assert len(data["robustness_checks"]["scenarios"]) == 8


def test_psi_function_identity_shift_and_empty_bins() -> None:
    identical = [0.25, 0.25, 0.25, 0.25]
    assert compute_psi(identical, identical) == pytest.approx(0.0, abs=1e-12)
    assert classify_psi_status(0.0) == "stable"

    # Identical vectors WITH empty bins still produce 0.0 cleanly via epsilon clamping.
    with_zeros = [0.5, 0.0, 0.5, 0.0]
    assert compute_psi(with_zeros, with_zeros) == pytest.approx(0.0, abs=1e-12)

    # Shifted distribution produces positive finite PSI even when some bins are 0.
    shifted_psi = compute_psi([0.5, 0.3, 0.2, 0.0], [0.1, 0.1, 0.4, 0.4])
    assert math.isfinite(shifted_psi)
    assert shifted_psi > 0.25
    assert classify_psi_status(0.15) == "moderate shift"
    assert classify_psi_status(shifted_psi) == "large shift"


def test_robustness_evaluation_is_deterministic_on_synthetic_data() -> None:
    predictor = Predictor.load()
    synthetic_df, y_true = _synthetic_raw_df(40)
    run_one = evaluate_robustness_shifts(predictor, synthetic_df, y_true)
    run_two = evaluate_robustness_shifts(predictor, synthetic_df, y_true)
    assert run_one == run_two
    assert run_one[0]["scenario"] == "unshifted"
    assert run_one[0]["delta_pr_auc"] == 0.0
    assert len(run_one) == 8

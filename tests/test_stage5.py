import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mw_ml.choose_threshold import evaluate_calibration_and_thresholds, select_cost_thresholds
from mw_ml.choose_threshold import main as choose_threshold_main
from mw_ml.final_test import LockedTestError, format_test_results_markdown, run_final_test
from mw_ml.final_test import main as final_test_main
from mw_ml.metrics import compute_ece_and_reliability, moving_block_bootstrap_ci


def _make_synthetic_df(n_rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for idx in range(n_rows):
        failed = int(idx % 5 == 0)
        rows.append(
            {
                "Type": ("H", "L", "M")[idx % 3],
                "Air temperature [K]": 298.0 + failed * 2.5 + float(rng.normal(0, 0.2)),
                "Process temperature [K]": 308.5 + float(rng.normal(0, 0.2)),
                "Rotational speed [rpm]": 1500 - failed * 120,
                "Torque [Nm]": 40.0 + failed * 12.0,
                "Tool wear [min]": (idx * 7) % 240,
                "Machine failure": failed,
            }
        )
    return pd.DataFrame(rows)


def test_ece_and_reliability_perfectly_calibrated_toy() -> None:
    # Bin [0.1, 0.2): 10 samples at prob=0.1, 1 positive -> frac_pos=0.1
    # Bin [0.8, 0.9): 10 samples at prob=0.8, 8 positives -> frac_pos=0.8
    # Bin [0.9, 1.0]: 5 samples at prob=1.0, 5 positives -> frac_pos=1.0
    y_prob = np.array([0.1] * 10 + [0.8] * 10 + [1.0] * 5)
    y_true = np.array([1] + [0] * 9 + [1] * 8 + [0] * 2 + [1] * 5)

    ece, table = compute_ece_and_reliability(y_true, y_prob, n_bins=10)
    assert len(table) == 10
    assert sum(int(row["count"]) for row in table) == len(y_true)
    assert ece == pytest.approx(0.0, abs=1e-12)
    assert table[1]["frac_pos"] == pytest.approx(0.1)
    assert table[8]["frac_pos"] == pytest.approx(0.8)
    assert table[9]["frac_pos"] == pytest.approx(1.0)


def test_moving_block_bootstrap_ci_shape_and_determinism() -> None:
    rng = np.random.default_rng(123)
    n = 160
    y_true = (rng.random(n) < 0.2).astype(int)
    y_prob = np.clip(0.15 + 0.6 * y_true + rng.normal(0, 0.1, size=n), 0.01, 0.99)

    ci_a = moving_block_bootstrap_ci(
        y_true,
        y_prob,
        threshold=0.5,
        block_length=20,
        n_resamples=100,
        seed=0,
    )
    ci_b = moving_block_bootstrap_ci(
        y_true,
        y_prob,
        threshold=0.5,
        block_length=20,
        n_resamples=100,
        seed=0,
    )

    expected_keys = {"pr_auc", "roc_auc", "brier", "recall", "precision"}
    assert set(ci_a.keys()) == expected_keys
    assert ci_a == ci_b
    for metric in expected_keys:
        entry = ci_a[metric]
        assert set(entry.keys()) == {"estimate", "ci_low", "ci_high", "n_valid"}
        assert entry["n_valid"] == 100
        assert entry["ci_low"] <= entry["ci_high"]


def test_select_cost_thresholds_and_cli(tmp_path: Path) -> None:
    y_true = np.array([0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1])
    y_prob = np.array([0.05, 0.10, 0.25, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.70, 0.90])
    thresholds = select_cost_thresholds(y_true, y_prob, cost_ratios=(5, 10, 20))

    assert list(thresholds.keys()) == ["5", "10", "20"]
    # At 5:1, threshold 0.70 gives TP=2, FP=0, FN=1 -> cost 5 (< 6 FPs at 0.25 or 0.50)
    # At 10:1 and 20:1, threshold 0.25 gives TP=3, FP=6, FN=0 -> cost 6 (< 10 or 20)
    assert thresholds["5"]["threshold"] == pytest.approx(0.70)
    assert thresholds["5"]["total_cost"] == 5
    assert thresholds["10"]["threshold"] == pytest.approx(0.25)
    assert thresholds["10"]["total_cost"] == 6
    assert thresholds["20"]["threshold"] == pytest.approx(0.25)
    assert thresholds["20"]["total_cost"] == 6

    train_path = tmp_path / "train.csv"
    val_path = tmp_path / "val.csv"
    cfg_path = tmp_path / "selected_config.json"
    thresh_out = tmp_path / "threshold.json"
    doc_out = tmp_path / "THRESHOLD_CHOICE.md"
    cal_model_out = tmp_path / "calibrated_model.joblib"

    _make_synthetic_df(120, seed=1).to_csv(train_path, index=False)
    _make_synthetic_df(60, seed=2).to_csv(val_path, index=False)
    cfg_path.write_text(
        json.dumps({"model": "logreg", "feature_set": "PHYSICS", "seed": 0, "params": {"C": 1.0}}),
        encoding="utf-8",
    )

    rc = choose_threshold_main(
        [
            "--train-path",
            str(train_path),
            "--val-path",
            str(val_path),
            "--selected-config",
            str(cfg_path),
            "--threshold-output",
            str(thresh_out),
            "--doc-output",
            str(doc_out),
            "--calibrated-model-output",
            str(cal_model_out),
        ]
    )
    assert rc == 0
    assert thresh_out.exists()
    assert doc_out.exists()
    assert cal_model_out.exists()

    payload = json.loads(thresh_out.read_text(encoding="utf-8"))
    assert payload["adopted_version"] in {"calibrated", "uncalibrated"}
    assert "platt_a" in payload["calibration"]
    assert set(payload["thresholds_uncalibrated"].keys()) == {"5", "10", "20"}


def _make_synthetic_test_with_modes(n_rows: int, seed: int, *, udi_start: int = 8001) -> pd.DataFrame:
    df = _make_synthetic_df(n_rows, seed=seed)
    df["UDI"] = np.arange(udi_start, udi_start + n_rows)
    df["TWF"] = 0
    df["HDF"] = 0
    df["PWF"] = 0
    df["OSF"] = 0
    df["RNF"] = 0
    fail_idx = np.flatnonzero(df["Machine failure"].to_numpy() == 1)
    for pos, idx in enumerate(fail_idx):
        mode = ("TWF", "HDF", "PWF", "OSF", "RNF", None)[pos % 6]
        if mode is not None:
            df.loc[idx, mode] = 1
    return df


def test_final_test_creates_lock_figures_and_refuses_rerun(tmp_path: Path) -> None:
    train_df = _make_synthetic_df(120, seed=1)
    val_df = _make_synthetic_df(60, seed=2)
    test_df = _make_synthetic_test_with_modes(80, seed=3)

    selected_cfg = {
        "model": "logreg",
        "feature_set": "PHYSICS",
        "seed": 0,
        "params": {"C": 1.0},
    }
    threshold_cfg, _ = evaluate_calibration_and_thresholds(
        train_df,
        val_df,
        selected_config=selected_cfg,
    )

    lock_path = tmp_path / "test.lock"
    figures_dir = tmp_path / "figures"

    results, fig_paths = run_final_test(
        train_df,
        val_df,
        test_df,
        selected_config=selected_cfg,
        threshold_config=threshold_cfg,
        raw_path=None,
        manifest_path=None,
        lock_path=lock_path,
        figures_dir=figures_dir,
        bootstrap_block_length=10,
        bootstrap_resamples=30,
        bootstrap_seed=0,
    )

    assert lock_path.exists()
    assert json.loads(lock_path.read_text(encoding="utf-8"))["locked"] is True
    assert len(results["model_table"]) == 5
    assert len(results["cost_table"]) == 6
    assert len(results["error_analysis"]["by_time_block"]) == 4
    assert len(results["error_analysis"]["by_failure_mode"]) == 6
    for path in fig_paths.values():
        assert path.exists()

    report = format_test_results_markdown(results)
    assert "Stage 5 Locked Test Evaluation Results" in report
    assert "Honest Reading" in report

    with pytest.raises(LockedTestError, match="already ran and is locked"):
        run_final_test(
            train_df,
            val_df,
            test_df,
            selected_config=selected_cfg,
            threshold_config=threshold_cfg,
            raw_path=None,
            manifest_path=None,
            lock_path=lock_path,
            figures_dir=figures_dir,
            bootstrap_block_length=10,
            bootstrap_resamples=30,
        )

    # CLI entrypoint must also refuse immediately when lock exists.
    with pytest.raises(LockedTestError, match="already ran and is locked"):
        final_test_main(["--lock-path", str(lock_path)])

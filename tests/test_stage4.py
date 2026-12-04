import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mw_ml.confirm_val import ValidationLockError, run_validation_confirmation
from mw_ml.confirm_val import main as confirm_main
from mw_ml.tune import (
    CANDIDATE_MODELS,
    DEFAULT_TRIAL_BUDGETS,
    sample_param_configs,
    select_best_model,
)


def _make_synthetic_split(n_rows: int, seed: int) -> pd.DataFrame:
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
                "Tool wear [min]": (idx * 4) % 200,
                "Machine failure": failed,
            }
        )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("model_name", CANDIDATE_MODELS)
def test_parameter_sampler_determinism_and_budgets(model_name: str) -> None:
    run_a = sample_param_configs(model_name, sampler_seed=0)
    run_b = sample_param_configs(model_name, sampler_seed=0)

    assert len(run_a) == DEFAULT_TRIAL_BUDGETS[model_name]
    assert run_a == run_b


def test_selection_rule_clear_winner_vs_simplicity_tie_breaker() -> None:
    # Clear winner (> 0.02 margin): rf should win despite being most complex.
    finalists_clear = [
        {"model": "logreg", "mean_pr_auc": 0.45},
        {"model": "lgbm", "mean_pr_auc": 0.70},
        {"model": "xgb", "mean_pr_auc": 0.71},
        {"model": "rf", "mean_pr_auc": 0.75},
    ]
    winner_clear, _ = select_best_model(finalists_clear)
    assert winner_clear["model"] == "rf"

    # Within 0.02 margin: xgb (0.76) vs lgbm (0.75) -> simpler lgbm wins.
    finalists_tie = [
        {"model": "logreg", "mean_pr_auc": 0.45},
        {"model": "lgbm", "mean_pr_auc": 0.75},
        {"model": "xgb", "mean_pr_auc": 0.76},
        {"model": "rf", "mean_pr_auc": 0.72},
    ]
    winner_tie, reason = select_best_model(finalists_tie)
    assert winner_tie["model"] == "lgbm"
    assert "within 0.02" in reason


def test_validation_confirmation_creates_lock_and_refuses_rerun(tmp_path: Path) -> None:
    train_df = _make_synthetic_split(60, seed=1)
    val_df = _make_synthetic_split(30, seed=2)
    lock_path = tmp_path / "val_confirmation.lock"
    model_path = tmp_path / "selected_model.joblib"
    selected_cfg = {
        "model": "logreg",
        "feature_set": "PHYSICS",
        "seed": 0,
        "params": {"C": 1.0},
    }

    metrics, cost_rows, passed, size_mb = run_validation_confirmation(
        train_df,
        val_df,
        selected_config=selected_cfg,
        lock_path=lock_path,
        model_output_path=model_path,
    )

    assert lock_path.exists()
    assert model_path.exists()
    assert size_mb > 0.0
    assert isinstance(passed, bool)
    assert "pr_auc" in metrics
    assert [int(r["cost_ratio"]) for r in cost_rows] == [5, 10, 20]

    # Second call must refuse because lock file exists.
    with pytest.raises(ValidationLockError, match="already ran and is locked"):
        run_validation_confirmation(
            train_df,
            val_df,
            selected_config=selected_cfg,
            lock_path=lock_path,
            model_output_path=model_path,
        )

    # CLI entrypoint must also refuse before reading any CSVs when lock exists.
    cfg_path = tmp_path / "selected_config.json"
    cfg_path.write_text(json.dumps(selected_cfg), encoding="utf-8")
    with pytest.raises(ValidationLockError, match="already ran and is locked"):
        confirm_main(
            [
                "--selected-config",
                str(cfg_path),
                "--lock-path",
                str(lock_path),
            ]
        )

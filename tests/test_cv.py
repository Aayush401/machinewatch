import numpy as np
import pandas as pd
import pytest

from mw_ml.cv import CVGuardrailError, build_expanding_time_folds, evaluate_expanding_cv
from mw_ml.pipelines import build_pipeline


def _make_cv_df(n_rows: int = 100, failures_per_block: int = 15) -> pd.DataFrame:
    """Create a synthetic time-ordered DataFrame with 5 equal blocks."""
    block_size = n_rows // 5
    rng = np.random.default_rng(42)
    rows = []
    for idx in range(n_rows):
        pos_in_block = idx % block_size
        failed = int(pos_in_block < failures_per_block)
        rows.append(
            {
                "UDI": idx + 1,
                "Type": ("H", "L", "M")[idx % 3],
                "Air temperature [K]": 298.0 + failed * 2.0 + float(rng.normal(0, 0.2)),
                "Process temperature [K]": 308.5 + float(rng.normal(0, 0.2)),
                "Rotational speed [rpm]": 1500 - failed * 150 + int(rng.integers(-20, 20)),
                "Torque [Nm]": 40.0 + failed * 10.0 + float(rng.normal(0, 1.0)),
                "Tool wear [min]": (idx * 2) % 220,
                "Machine failure": failed,
            }
        )
    return pd.DataFrame(rows)


def test_build_expanding_time_folds_order_and_no_overlap() -> None:
    df = _make_cv_df(n_rows=100, failures_per_block=15)
    folds = build_expanding_time_folds(df, n_blocks=5, min_val_failures=15)

    assert [f.fold for f in folds] == [1, 2, 3, 4]
    for k, fold in enumerate(folds, start=1):
        assert len(fold.train_indices) == 20 * k
        assert len(fold.val_indices) == 20
        assert np.intersect1d(fold.train_indices, fold.val_indices).size == 0
        assert int(fold.train_indices.max()) < int(fold.val_indices.min())


def test_build_expanding_time_folds_guardrail_min_failures() -> None:
    # Only 14 failures per block violates the default >= 15 guardrail.
    df = _make_cv_df(n_rows=100, failures_per_block=14)
    with pytest.raises(CVGuardrailError, match="below required minimum 15"):
        build_expanding_time_folds(df, n_blocks=5, min_val_failures=15)


def test_build_expanding_time_folds_guardrail_unsorted_udi() -> None:
    df = _make_cv_df(n_rows=100, failures_per_block=15)
    df_shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    with pytest.raises(CVGuardrailError, match="not ordered ascending by UDI"):
        build_expanding_time_folds(df_shuffled, n_blocks=5, min_val_failures=15)


def test_evaluate_expanding_cv_computes_per_fold_metrics() -> None:
    df = _make_cv_df(n_rows=100, failures_per_block=15)
    results = evaluate_expanding_cv(
        df,
        feature_set="RAW",
        pipeline_factory=lambda spw: build_pipeline("logreg", "RAW", seed=0, scale_pos_weight=spw),
        n_blocks=5,
        min_val_failures=15,
    )

    assert len(results) == 4
    assert [r["fold"] for r in results] == [1, 2, 3, 4]
    for r in results:
        assert 0.0 <= float(r["pr_auc"]) <= 1.0
        assert 0.0 <= float(r["roc_auc"]) <= 1.0
        assert 0.0 <= float(r["brier"]) <= 1.0
        # 15 positives and 5 negatives per 20-row block -> scale_pos_weight = 5/15 = 1/3
        assert float(r["scale_pos_weight"]) == pytest.approx(5.0 / 15.0)

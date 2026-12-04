"""Expanding-window time-ordered cross-validation on train.csv."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from mw_ml.features import build_model_input_frame
from mw_ml.io import TARGET_COLUMN
from mw_ml.metrics import compute_binary_metrics

DEFAULT_N_BLOCKS = 5
DEFAULT_MIN_FOLD_FAILURES = 15


class CVGuardrailError(ValueError):
    """Raised when expanding-window CV fold guardrails are violated."""


@dataclass(frozen=True)
class TimeFold:
    """Index split for one expanding-window CV fold."""

    fold: int
    train_indices: np.ndarray
    val_indices: np.ndarray


def build_expanding_time_folds(
    df: pd.DataFrame,
    *,
    n_blocks: int = DEFAULT_N_BLOCKS,
    min_val_failures: int = DEFAULT_MIN_FOLD_FAILURES,
    target_col: str = TARGET_COLUMN,
) -> list[TimeFold]:
    """Split an ordered train DataFrame into n_blocks equal blocks and yield k=1..n_blocks-1."""
    if n_blocks < 2:
        raise CVGuardrailError(f"n_blocks must be >= 2, got {n_blocks}.")
    if target_col not in df.columns:
        raise CVGuardrailError(f"DataFrame is missing target column '{target_col}'.")
    if len(df) < n_blocks:
        raise CVGuardrailError(
            f"Not enough rows ({len(df)}) to form {n_blocks} blocks."
        )

    if "UDI" in df.columns:
        udis = df["UDI"].tolist()
        if udis != sorted(udis):
            raise CVGuardrailError("Input DataFrame is not ordered ascending by UDI.")

    y = df[target_col].astype(int).to_numpy()
    blocks = np.array_split(np.arange(len(df)), n_blocks)

    folds: list[TimeFold] = []
    for k in range(1, n_blocks):
        train_idx = np.concatenate(blocks[:k])
        val_idx = blocks[k]

        if len(train_idx) == 0 or len(val_idx) == 0:
            raise CVGuardrailError(f"Fold {k} has an empty train or validation block.")

        overlap = np.intersect1d(train_idx, val_idx)
        if overlap.size > 0:
            raise CVGuardrailError(f"Fold {k} has overlapping train and val indices.")

        if int(train_idx.max()) >= int(val_idx.min()):
            raise CVGuardrailError(
                f"Fold {k} violates strict chronological ordering: "
                f"train max idx {int(train_idx.max())} >= val min idx {int(val_idx.min())}."
            )

        if "UDI" in df.columns:
            train_max_udi = int(df.iloc[train_idx]["UDI"].max())
            val_min_udi = int(df.iloc[val_idx]["UDI"].min())
            if train_max_udi >= val_min_udi:
                raise CVGuardrailError(
                    f"Fold {k} violates UDI ordering: train max {train_max_udi} >= "
                    f"val min {val_min_udi}."
                )

        val_failures = int(y[val_idx].sum())
        if val_failures < min_val_failures:
            raise CVGuardrailError(
                f"Fold {k} validation block has {val_failures} failure(s), "
                f"below required minimum {min_val_failures}."
            )

        folds.append(TimeFold(fold=k, train_indices=train_idx, val_indices=val_idx))

    return folds


def evaluate_expanding_cv(
    train_df: pd.DataFrame,
    *,
    feature_set: str,
    pipeline_factory: Callable[[float], Pipeline],
    n_blocks: int = DEFAULT_N_BLOCKS,
    min_val_failures: int = DEFAULT_MIN_FOLD_FAILURES,
) -> list[dict[str, float | int]]:
    """Run expanding-window CV fitting a fresh pipeline inside every fold."""
    folds = build_expanding_time_folds(
        train_df,
        n_blocks=n_blocks,
        min_val_failures=min_val_failures,
    )
    x_all = build_model_input_frame(train_df, feature_set=feature_set)
    y_all = train_df[TARGET_COLUMN].astype(int).to_numpy()

    fold_metrics: list[dict[str, float | int]] = []
    for time_fold in folds:
        x_tr = x_all.iloc[time_fold.train_indices]
        y_tr = y_all[time_fold.train_indices]
        x_va = x_all.iloc[time_fold.val_indices]
        y_va = y_all[time_fold.val_indices]

        pos_count = int((y_tr == 1).sum())
        neg_count = int((y_tr == 0).sum())
        if pos_count == 0:
            raise CVGuardrailError(f"Fold {time_fold.fold} training block has 0 positive samples.")
        scale_pos_weight = float(neg_count / pos_count)

        pipeline = pipeline_factory(scale_pos_weight)
        pipeline.fit(x_tr, y_tr)
        y_prob = pipeline.predict_proba(x_va)[:, 1]
        metrics = compute_binary_metrics(y_va, y_prob)
        fold_metrics.append(
            {
                "fold": time_fold.fold,
                "n_train": len(x_tr),
                "n_val": len(x_va),
                "train_failures": pos_count,
                "val_failures": int((y_va == 1).sum()),
                "scale_pos_weight": scale_pos_weight,
                **metrics,
            }
        )

    return fold_metrics

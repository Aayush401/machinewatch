"""Guarded data loading helpers for train/validation splits."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DEFAULT_TRAIN_PATH = Path("data/processed/train.csv")
DEFAULT_VAL_PATH = Path("data/processed/val.csv")
TARGET_COLUMN = "Machine failure"


class LockedSplitError(RuntimeError):
    """Raised when a script attempts to load the locked test split before Stage 5."""


def guard_no_test_split(path: Path) -> None:
    """Raise LockedSplitError if the path refers to the locked test split."""
    if path.name.lower() == "test.csv" or path.stem.lower() == "test":
        raise LockedSplitError(
            f"Refusing to load locked test split '{path}' prior to Stage 5."
        )


def load_train_val(
    train_path: Path = DEFAULT_TRAIN_PATH,
    val_path: Path = DEFAULT_VAL_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train and validation CSVs while strictly blocking test.csv."""
    guard_no_test_split(train_path)
    guard_no_test_split(val_path)
    if not train_path.exists():
        raise FileNotFoundError(f"Train CSV not found: {train_path}")
    if not val_path.exists():
        raise FileNotFoundError(f"Validation CSV not found: {val_path}")
    return pd.read_csv(train_path), pd.read_csv(val_path)

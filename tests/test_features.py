import math
from pathlib import Path

import pandas as pd
import pytest

from mw_ml.features import (
    PHYSICS_FEATURE_COLUMNS,
    RAW_FEATURE_COLUMNS,
    build_physics_features,
    build_raw_features,
)
from mw_ml.io import (
    LockedSplitError,
    guard_no_test_split,
    guard_train_only_split,
    load_train_only,
    load_train_val,
)


def _sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "UDI": 1,
                "Product ID": "M14860",
                "Type": "M",
                "Air temperature [K]": 298.1,
                "Process temperature [K]": 308.6,
                "Rotational speed [rpm]": 1500,
                "Torque [Nm]": 40.0,
                "Tool wear [min]": 10,
                "Machine failure": 0,
                "TWF": 0,
                "HDF": 0,
                "PWF": 0,
                "OSF": 0,
                "RNF": 0,
            },
            {
                "UDI": 2,
                "Product ID": "L47181",
                "Type": "L",
                "Air temperature [K]": 300.0,
                "Process temperature [K]": 309.0,
                "Rotational speed [rpm]": 1200,
                "Torque [Nm]": 50.0,
                "Tool wear [min]": 200,
                "Machine failure": 1,
                "TWF": 1,
                "HDF": 0,
                "PWF": 0,
                "OSF": 0,
                "RNF": 0,
            },
        ]
    )


def test_build_raw_features_excludes_leakage_and_keeps_fixed_columns() -> None:
    raw = build_raw_features(_sample_frame())
    assert list(raw.columns) == list(RAW_FEATURE_COLUMNS)
    assert len(raw) == 2

    for forbidden in ("UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF", "Machine failure"):
        assert forbidden not in raw.columns

    # Even though 'H' is absent in the sample, type_H must exist as 0.0.
    assert raw["type_H"].tolist() == [0.0, 0.0]
    assert raw["type_L"].tolist() == [0.0, 1.0]
    assert raw["type_M"].tolist() == [1.0, 0.0]


def test_build_physics_features_computes_exact_values() -> None:
    phys = build_physics_features(_sample_frame())
    assert list(phys.columns) == list(PHYSICS_FEATURE_COLUMNS)

    expected_power_0 = 40.0 * 1500 * (2.0 * math.pi / 60.0)
    assert phys.loc[0, "power_w"] == pytest.approx(expected_power_0)
    assert phys.loc[0, "temp_diff_k"] == pytest.approx(308.6 - 298.1)
    assert phys.loc[0, "wear_x_torque"] == pytest.approx(10 * 40.0)

    assert phys.loc[1, "temp_diff_k"] == pytest.approx(9.0)
    assert phys.loc[1, "wear_x_torque"] == pytest.approx(10000.0)


def test_build_raw_features_rejects_missing_and_unknown_type() -> None:
    df_missing = _sample_frame().drop(columns=["Torque [Nm]"])
    with pytest.raises(ValueError, match="missing required feature columns"):
        build_raw_features(df_missing)

    df_bad_type = _sample_frame()
    df_bad_type.loc[0, "Type"] = "X"
    with pytest.raises(ValueError, match="unexpected categories"):
        build_raw_features(df_bad_type)


def test_locked_test_split_guard_raises(tmp_path: Path) -> None:
    with pytest.raises(LockedSplitError):
        guard_no_test_split(Path("data/processed/test.csv"))

    fake_train = tmp_path / "train.csv"
    fake_train.write_text("a\n1\n", encoding="utf-8")
    fake_test = tmp_path / "test.csv"
    fake_test.write_text("a\n1\n", encoding="utf-8")

    with pytest.raises(LockedSplitError):
        load_train_val(fake_train, fake_test)
    with pytest.raises(LockedSplitError):
        load_train_val(fake_test, fake_train)

    fake_val = tmp_path / "val.csv"
    fake_val.write_text("a\n1\n", encoding="utf-8")
    with pytest.raises(LockedSplitError):
        guard_train_only_split(Path("data/processed/val.csv"))
    with pytest.raises(LockedSplitError):
        load_train_only(fake_val)
    with pytest.raises(LockedSplitError):
        load_train_only(fake_test)

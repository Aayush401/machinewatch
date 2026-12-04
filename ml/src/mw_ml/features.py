"""Feature engineering builders for RAW and PHYSICS feature sets."""

from __future__ import annotations

import math

import pandas as pd

VALID_TYPES = ("H", "L", "M")

RAW_SOURCE_NUMERIC_COLUMNS = {
    "Air temperature [K]": "air_temperature_k",
    "Process temperature [K]": "process_temperature_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
}

REQUIRED_INPUT_COLUMNS = ("Type", *RAW_SOURCE_NUMERIC_COLUMNS.keys())

RAW_FEATURE_COLUMNS = (
    "type_H",
    "type_L",
    "type_M",
    *RAW_SOURCE_NUMERIC_COLUMNS.values(),
)

PHYSICS_FEATURE_COLUMNS = (
    *RAW_FEATURE_COLUMNS,
    "power_w",
    "temp_diff_k",
    "wear_x_torque",
)


def _validate_input_frame(df: pd.DataFrame) -> None:
    missing = [col for col in REQUIRED_INPUT_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Input DataFrame is missing required feature columns: {missing}")

    if df["Type"].isna().any():
        raise ValueError("Column 'Type' contains missing values.")

    unknown_types = sorted(set(df["Type"].astype(str)) - set(VALID_TYPES))
    if unknown_types:
        raise ValueError(
            f"Column 'Type' contains unexpected categories {unknown_types}; "
            f"expected subset of {list(VALID_TYPES)}."
        )


def build_raw_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the RAW feature frame with deterministic columns and no leakage columns."""
    _validate_input_frame(df)
    type_series = df["Type"].astype(str)
    out = pd.DataFrame(index=df.index)
    for category in VALID_TYPES:
        out[f"type_{category}"] = (type_series == category).astype(float)

    for src_col, dst_col in RAW_SOURCE_NUMERIC_COLUMNS.items():
        out[dst_col] = pd.to_numeric(df[src_col], errors="raise").astype(float)

    return out[list(RAW_FEATURE_COLUMNS)]


def build_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the PHYSICS feature frame (RAW + mechanical power, temp diff, wear*torque)."""
    out = build_raw_features(df).copy()
    out["power_w"] = out["torque_nm"] * out["rotational_speed_rpm"] * (2.0 * math.pi / 60.0)
    out["temp_diff_k"] = out["process_temperature_k"] - out["air_temperature_k"]
    out["wear_x_torque"] = out["tool_wear_min"] * out["torque_nm"]
    return out[list(PHYSICS_FEATURE_COLUMNS)]

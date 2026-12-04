"""Feature engineering builders for RAW and PHYSICS feature sets."""

from __future__ import annotations

import math

import pandas as pd

VALID_TYPES = ("H", "L", "M")
VALID_FEATURE_SETS = ("RAW", "PHYSICS")

RAW_SOURCE_NUMERIC_COLUMNS = {
    "Air temperature [K]": "air_temperature_k",
    "Process temperature [K]": "process_temperature_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
}

REQUIRED_INPUT_COLUMNS = ("Type", *RAW_SOURCE_NUMERIC_COLUMNS.keys())

RAW_NUMERIC_COLUMNS = tuple(RAW_SOURCE_NUMERIC_COLUMNS.values())
PHYSICS_EXTRA_COLUMNS = ("power_w", "temp_diff_k", "wear_x_torque")
PHYSICS_NUMERIC_COLUMNS = (*RAW_NUMERIC_COLUMNS, *PHYSICS_EXTRA_COLUMNS)

RAW_FEATURE_COLUMNS = (
    "type_H",
    "type_L",
    "type_M",
    *RAW_NUMERIC_COLUMNS,
)

PHYSICS_FEATURE_COLUMNS = (
    *RAW_FEATURE_COLUMNS,
    *PHYSICS_EXTRA_COLUMNS,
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


def get_numeric_columns(feature_set: str) -> tuple[str, ...]:
    """Return numeric feature column names for the requested feature set."""
    if feature_set == "RAW":
        return RAW_NUMERIC_COLUMNS
    if feature_set == "PHYSICS":
        return PHYSICS_NUMERIC_COLUMNS
    raise ValueError(
        f"Unknown feature_set {feature_set!r}; expected one of {list(VALID_FEATURE_SETS)}."
    )


def build_model_input_frame(df: pd.DataFrame, feature_set: str = "RAW") -> pd.DataFrame:
    """Build unencoded Type + numeric features for sklearn ColumnTransformer pipelines."""
    _validate_input_frame(df)
    numeric_cols = get_numeric_columns(feature_set)

    out = pd.DataFrame(index=df.index)
    out["Type"] = df["Type"].astype(str)
    for src_col, dst_col in RAW_SOURCE_NUMERIC_COLUMNS.items():
        out[dst_col] = pd.to_numeric(df[src_col], errors="raise").astype(float)

    if feature_set == "PHYSICS":
        out["power_w"] = out["torque_nm"] * out["rotational_speed_rpm"] * (2.0 * math.pi / 60.0)
        out["temp_diff_k"] = out["process_temperature_k"] - out["air_temperature_k"]
        out["wear_x_torque"] = out["tool_wear_min"] * out["torque_nm"]

    return out[["Type", *numeric_cols]]


def _one_hot_encode_type(model_frame: pd.DataFrame, numeric_cols: tuple[str, ...]) -> pd.DataFrame:
    out = pd.DataFrame(index=model_frame.index)
    for category in VALID_TYPES:
        out[f"type_{category}"] = (model_frame["Type"] == category).astype(float)
    for col in numeric_cols:
        out[col] = model_frame[col]
    return out


def build_raw_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the RAW feature frame with deterministic columns and no leakage columns."""
    frame = build_model_input_frame(df, feature_set="RAW")
    return _one_hot_encode_type(frame, RAW_NUMERIC_COLUMNS)[list(RAW_FEATURE_COLUMNS)]


def build_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the PHYSICS feature frame (RAW + mechanical power, temp diff, wear*torque)."""
    frame = build_model_input_frame(df, feature_set="PHYSICS")
    return _one_hot_encode_type(frame, PHYSICS_NUMERIC_COLUMNS)[list(PHYSICS_FEATURE_COLUMNS)]

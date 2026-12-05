"""Pydantic v2 input/output schemas and physical/train-range validation for MachineWatch."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_BATCH_ROWS = 1000

MODEL_FEATURE_LABELS: dict[str, str] = {
    "type_H": "Machine type H",
    "type_L": "Machine type L",
    "type_M": "Machine type M",
    "air_temperature_k": "Air temperature [K]",
    "process_temperature_k": "Process temperature [K]",
    "rotational_speed_rpm": "Rotational speed [rpm]",
    "torque_nm": "Torque [Nm]",
    "tool_wear_min": "Tool wear [min]",
    "power_w": "Mechanical power [W]",
    "temp_diff_k": "Temp gradient (ΔT) [K]",
    "wear_x_torque": "Wear × Torque [min·Nm]",
}

RAW_INPUT_LABELS: dict[str, str] = {
    "type": "Machine type (L/M/H)",
    "air_temperature_k": "Air temperature [K]",
    "process_temperature_k": "Process temperature [K]",
    "rotational_speed_rpm": "Rotational speed [rpm]",
    "torque_nm": "Torque [Nm]",
    "tool_wear_min": "Tool wear [min]",
}


class RunInput(BaseModel):
    """Single machine-run telemetry payload with physical plausibility hard limits."""

    model_config = ConfigDict(
        extra="forbid",
        populate_by_name=True,
        allow_inf_nan=False,
    )

    type: Literal["L", "M", "H"] = Field(
        ...,
        alias="Type",
        description="Machine quality variant: L, M, or H.",
    )
    air_temperature_k: float = Field(
        ...,
        alias="Air temperature [K]",
        ge=250.0,
        le=350.0,
        description="Ambient air temperature in Kelvin (250–350 K).",
    )
    process_temperature_k: float = Field(
        ...,
        alias="Process temperature [K]",
        ge=250.0,
        le=370.0,
        description="Process temperature in Kelvin (250–370 K).",
    )
    rotational_speed_rpm: float = Field(
        ...,
        alias="Rotational speed [rpm]",
        ge=0.0,
        le=10000.0,
        description="Spindle rotational speed in rpm (0–10000).",
    )
    torque_nm: float = Field(
        ...,
        alias="Torque [Nm]",
        ge=0.0,
        le=200.0,
        description="Applied torque in Nm (0–200).",
    )
    tool_wear_min: float = Field(
        ...,
        alias="Tool wear [min]",
        ge=0.0,
        le=1000.0,
        description="Cumulative tool wear in minutes (0–1000).",
    )

    @model_validator(mode="after")
    def _check_temperature_plausibility(self) -> RunInput:
        if self.process_temperature_k < self.air_temperature_k - 5.0:
            raise ValueError(
                f"process_temperature_k ({self.process_temperature_k}) cannot be below "
                f"air_temperature_k - 5 K ({self.air_temperature_k - 5.0})."
            )
        return self

    def to_training_row(self) -> dict[str, Any]:
        """Return a dict keyed by the exact raw training DataFrame column names."""
        return self.model_dump(by_alias=True)


class RunBatch(BaseModel):
    """Validated batch of machine runs (at most 1000 rows)."""

    model_config = ConfigDict(extra="forbid")

    rows: list[RunInput] = Field(..., max_length=MAX_BATCH_ROWS)


class DerivedFeatures(BaseModel):
    """Physics interaction features computed by mw_ml.features."""

    power_w: float
    temp_diff_k: float
    wear_x_torque: float


class FeatureContribution(BaseModel):
    """Single-feature TreeSHAP log-odds contribution for an individual prediction."""

    name: str
    label: str
    value: float
    contribution: float
    direction: Literal["raises risk", "lowers risk"]


class PredictionContributions(BaseModel):
    """Top feature TreeSHAP log-odds contributions paired with model bias."""

    features: list[FeatureContribution]
    bias: float
    units: Literal["log-odds"] = "log-odds"


class PredictionResult(BaseModel):
    """Structured single-run failure prediction with alert, risk band, and soft warnings."""

    failure_probability: float = Field(..., ge=0.0, le=1.0)
    alert: bool
    risk_band: Literal["low", "medium", "high"]
    threshold_used: float
    model_version: str
    warnings: dict[str, str] = Field(default_factory=dict)
    derived_features: DerivedFeatures
    contributions: PredictionContributions | None = None


def collect_range_warnings(
    run: RunInput,
    train_stats: dict[str, Any],
) -> dict[str, str]:
    """Return soft per-field warnings when inputs fall outside train.csv [min, max]."""
    numeric_stats = train_stats.get("numeric", {})
    warnings: dict[str, str] = {}
    for field_name, stats in numeric_stats.items():
        if not hasattr(run, field_name):
            continue
        value = float(getattr(run, field_name))
        train_min = float(stats["min"])
        train_max = float(stats["max"])
        if value < train_min or value > train_max:
            direction = "below train min" if value < train_min else "above train max"
            bound = train_min if value < train_min else train_max
            warnings[field_name] = (
                f"Value {value} is {direction} {bound} "
                f"(train range [{train_min}, {train_max}])."
            )
    return warnings

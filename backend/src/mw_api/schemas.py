"""Pydantic v2 API request and response schemas for MachineWatch."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from mw_ml.schema import RunInput


class PredictRequest(RunInput):
    """Single-run prediction payload extending RunInput with optional machine_id."""

    machine_id: int | None = Field(
        default=None,
        ge=1,
        description="Optional registered machine ID to associate with this prediction.",
    )

    def to_run_input(self) -> RunInput:
        """Convert to a validated RunInput without extra API fields."""
        return RunInput.model_validate(self.model_dump(exclude={"machine_id"}))


class PredictionResponse(BaseModel):
    """Stored prediction record returned by POST /predict and GET /predictions."""

    id: uuid.UUID
    created_at: datetime
    model_version_id: int
    model_version: str | None = None
    machine_id: int | None
    type: Literal["L", "M", "H"]
    air_temperature_k: float
    process_temperature_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float
    failure_probability: float
    alert: bool
    risk_band: Literal["low", "medium", "high"]
    threshold_used: float
    warnings: dict[str, str]


class PredictionPageResponse(BaseModel):
    """Paginated prediction history response."""

    total: int
    limit: int
    offset: int
    items: list[PredictionResponse]


class MachineResponse(BaseModel):
    """Registered machine asset record."""

    id: int
    name: str
    machine_type: Literal["L", "M", "H"]
    is_demo: bool
    created_at: datetime


class MachineListResponse(BaseModel):
    """List of registered machines."""

    total: int
    items: list[MachineResponse]


class ModelMetadataResponse(BaseModel):
    """Active model metadata, thresholds, locked test metrics, and synthetic-data caveat."""

    version: str
    feature_set: str
    thresholds: dict[str, Any]
    calibration_decision: dict[str, Any]
    headline_test_metrics: dict[str, Any]
    caveat: str


class ErrorBody(BaseModel):
    """Standardized error envelope body."""

    code: str
    message: str
    request_id: str
    details: Any | None = None


class ErrorResponse(BaseModel):
    """Consistent JSON error payload for 422/404/429/503 responses."""

    error: ErrorBody

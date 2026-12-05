"""Pydantic v2 API request and response schemas for MachineWatch."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from mw_ml.schema import DerivedFeatures, RunInput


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
    derived_features: DerivedFeatures


class SimulateResponse(BaseModel):
    """Ephemeral simulation output without database persistence."""

    failure_probability: float
    alert: bool
    risk_band: Literal["low", "medium", "high"]
    threshold_used: float
    model_version: str
    warnings: dict[str, str]
    derived_features: DerivedFeatures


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


class MetricWithCI(BaseModel):
    """Point estimate and 95% block-bootstrap confidence interval."""

    value: float
    ci_low: float
    ci_high: float


class ValidationThresholdEntry(BaseModel):
    """Validation-only cost-sensitivity row (never test metrics)."""

    cost_ratio: str
    threshold: float
    total_cost: int
    expected_cost_per_run: float
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float


class ModelSummary(BaseModel):
    """Strictly parsed typed summary of locked test metrics and validation threshold grid."""

    model_version: str
    threshold: float
    test_rows: int
    test_failures: int
    test_base_rate: float
    test_pr_auc: MetricWithCI
    test_roc_auc: MetricWithCI
    test_brier: MetricWithCI
    test_recall: MetricWithCI
    test_precision: MetricWithCI
    validation_threshold_grid: list[ValidationThresholdEntry]


class ModelMetadataResponse(BaseModel):
    """Active model metadata, thresholds, locked test metrics, and synthetic-data caveat."""

    version: str
    feature_set: str
    thresholds: dict[str, Any]
    calibration_decision: dict[str, Any]
    headline_test_metrics: dict[str, Any]
    caveat: str
    summary: ModelSummary


class ErrorBody(BaseModel):
    """Standardized error envelope body."""

    code: str
    message: str
    request_id: str
    details: Any | None = None


class ErrorResponse(BaseModel):
    """Consistent JSON error payload for 422/404/429/503 responses."""

    error: ErrorBody

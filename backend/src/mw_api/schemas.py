"""Pydantic v2 API request and response schemas for MachineWatch."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from mw_api.security import normalize_username, validate_password_policy
from mw_ml.schema import DerivedFeatures, PredictionContributions, RunInput


class RegisterRequest(BaseModel):
    """User registration payload (username normalized lowercase + password policy)."""

    username: str
    password: str = Field(..., repr=False)

    @field_validator("username")
    @classmethod
    def _validate_username(cls, value: str) -> str:
        return normalize_username(value)

    @model_validator(mode="after")
    def _validate_password(self) -> RegisterRequest:
        validate_password_policy(self.password, self.username)
        return self


class LoginRequest(BaseModel):
    """User login payload (username normalized lowercase)."""

    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=256, repr=False)

    @field_validator("username")
    @classmethod
    def _normalize_login_username(cls, value: str) -> str:
        return value.strip().lower()


class UserResponse(BaseModel):
    """Public user profile representation (never exposes password hash)."""

    id: uuid.UUID
    username: str
    role: Literal["user", "admin"]
    is_active: bool
    created_at: datetime
    last_login_at: datetime | None


class TokenResponse(BaseModel):
    """Bearer JWT response paired with the authenticated user profile."""

    access_token: str = Field(..., repr=False)
    token_type: Literal["bearer"] = "bearer"
    expires_in: int
    user: UserResponse


class AuditEntryResponse(BaseModel):
    """Sanitized user-owned audit log entry."""

    id: int
    user_id: uuid.UUID | None
    action: str
    entity_type: str | None
    entity_id: str | None
    details: dict[str, Any]
    created_at: datetime


class AuditPageResponse(BaseModel):
    """Paginated response of audit log entries."""

    total: int
    limit: int
    offset: int
    items: list[AuditEntryResponse]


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
    user_id: uuid.UUID | None = None
    batch_id: uuid.UUID | None = None
    row_number: int | None = None
    run_label: str | None = None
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
    contributions: PredictionContributions | None = None


class BatchRowError(BaseModel):
    """Single row validation error captured during CSV batch parsing."""

    row: int
    field: str
    message: str


class RiskBandCounts(BaseModel):
    """Breakdown of scored predictions across risk bands."""

    low: int
    medium: int
    high: int


class BatchPredictionRowResponse(BaseModel):
    """Single scored row belonging to a batch."""

    id: uuid.UUID
    row_number: int | None
    run_label: str | None
    machine_id: int | None
    machine_name: str | None = None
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
    model_version: str | None = None
    warnings: dict[str, str]
    derived_features: DerivedFeatures


class BatchSummaryResponse(BaseModel):
    """Summary metadata, counts, risk distribution, and capped errors for a batch."""

    id: uuid.UUID
    filename: str
    created_at: datetime
    model_version: str
    total_rows: int
    scored_rows: int
    invalid_rows: int
    alert_count: int
    risk_band_counts: RiskBandCounts
    errors: list[BatchRowError]


class BatchCreateResponse(BatchSummaryResponse):
    """Response returned by POST /api/v1/batches including top 10 highest-risk rows."""

    top_risk_rows: list[BatchPredictionRowResponse]


class BatchPageResponse(BaseModel):
    """Paginated list of batches belonging to the signed-in user."""

    total: int
    limit: int
    offset: int
    items: list[BatchSummaryResponse]


class BatchDetailResponse(BaseModel):
    """Detailed batch summary paired with filtered/sorted paginated prediction rows."""

    batch: BatchSummaryResponse
    total_rows_matching: int
    limit: int
    offset: int
    items: list[BatchPredictionRowResponse]


class SimulateResponse(BaseModel):
    """Ephemeral simulation output without database persistence."""

    failure_probability: float
    alert: bool
    risk_band: Literal["low", "medium", "high"]
    threshold_used: float
    model_version: str
    warnings: dict[str, str]
    derived_features: DerivedFeatures
    contributions: PredictionContributions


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


class PermutationImportanceItem(BaseModel):
    """Offline validation PR-AUC drop for one raw input feature (20 repeats, seed 0)."""

    feature: str
    raw_column: str
    label: str
    pr_auc_drop_mean: float
    pr_auc_drop_std: float


class TreeShapImportanceItem(BaseModel):
    """Offline mean absolute LightGBM TreeSHAP log-odds contribution per model feature."""

    feature: str
    label: str
    mean_abs_contribution: float
    mean_signed_contribution: float


class GlobalImportanceSummary(BaseModel):
    """Offline global feature importance tables parsed from reference_stats.json."""

    units: Literal["log-odds"] = "log-odds"
    baseline_pr_auc: float
    n_repeats: int
    seed: int
    val_rows: int
    permutation_importance: list[PermutationImportanceItem]
    mean_abs_treeshap: list[TreeShapImportanceItem]


class RobustnessScenarioResult(BaseModel):
    """Validation performance under a single fixed covariate shift scenario."""

    scenario: str
    label: str
    description: str
    pr_auc: float
    recall: float
    precision: float
    alert_rate: float
    tp: int
    fp: int
    fn: int
    tn: int
    delta_pr_auc: float
    delta_recall: float
    delta_precision: float


class RobustnessSummary(BaseModel):
    """Offline validation robustness table evaluated at the adopted operating threshold."""

    threshold: float
    val_rows: int
    val_failures: int
    scenarios: list[RobustnessScenarioResult]


class ModelMetadataResponse(BaseModel):
    """Active model metadata, thresholds, locked test metrics, and offline explanations."""

    version: str
    feature_set: str
    thresholds: dict[str, Any]
    calibration_decision: dict[str, Any]
    headline_test_metrics: dict[str, Any]
    caveat: str
    summary: ModelSummary
    global_importance: GlobalImportanceSummary
    robustness: RobustnessSummary
    docs: str


class PredictionExplanationResponse(BaseModel):
    """Recomputed per-prediction TreeSHAP explanation response."""

    prediction_id: uuid.UUID
    model_version: str
    failure_probability: float
    alert: bool
    risk_band: Literal["low", "medium", "high"]
    threshold_used: float
    contributions: PredictionContributions


class MonitoringFeatureDrift(BaseModel):
    """Per-raw-input train-vs-recent bin proportions and PSI status."""

    feature: str
    label: str
    kind: Literal["categorical", "numeric_quantile"]
    bin_labels: list[str]
    train_proportions: list[float]
    recent_proportions: list[float]
    recent_counts: list[int]
    psi: float | None
    status: Literal["stable", "moderate shift", "large shift"] | None


class MonitoringHistogramBin(BaseModel):
    """Prediction probability distribution bin compared against validation reference."""

    bin_start: float
    bin_end: float
    label: str
    recent_count: int
    recent_proportion: float
    validation_proportion: float


class MonitoringAlertRateComparison(BaseModel):
    """Recent alert rate compared against validation reference alert rate."""

    recent_alerts: int
    recent_alert_rate: float
    validation_alert_rate: float
    difference: float


class MonitoringDailyMeanPoint(BaseModel):
    """UTC day mean predicted probability and run count for monitoring timeline."""

    date: str
    runs: int
    mean_probability: float


class MonitoringSummaryResponse(BaseModel):
    """SQL-aggregated per-user input & score drift summary against frozen reference artifacts."""

    run_count: int
    insufficient_data: bool
    min_samples_required: int = 30
    insufficient_data_reason: str | None = None
    period_days: int
    timezone: Literal["UTC"] = "UTC"
    psi_thresholds_note: str
    features: list[MonitoringFeatureDrift]
    prediction_distribution: list[MonitoringHistogramBin]
    alert_rate: MonitoringAlertRateComparison
    daily_mean_probability: list[MonitoringDailyMeanPoint]
    generated_at: datetime
    model_version: str


class ErrorBody(BaseModel):
    """Standardized error envelope body."""

    code: str
    message: str
    request_id: str
    details: Any | None = None


class ErrorResponse(BaseModel):
    """Consistent JSON error payload for 422/404/429/503 responses."""

    error: ErrorBody


class DashboardKpis(BaseModel):
    """Top-line run & alert counts comparing the active window against the prior period."""

    total_runs: int
    alerts: int
    alert_rate: float
    runs_in_period: int
    alerts_in_period: int
    previous_period_runs: int
    previous_period_alerts: int


class DashboardDailyPoint(BaseModel):
    """Single UTC day aggregate point in the dashboard daily series."""

    date: str
    runs: int
    alerts: int
    mean_probability: float


class DashboardHistogramBin(BaseModel):
    """One fixed 10%-wide probability histogram bucket over [0, 1]."""

    bin_start: float
    bin_end: float
    label: str
    count: int


class DashboardMachineAlertCount(BaseModel):
    """In-period alert count aggregated per machine (or Unassigned)."""

    machine_id: int | None
    machine_name: str
    alerts: int


class DashboardTopRiskItem(BaseModel):
    """Highest-probability run in the selected period."""

    id: uuid.UUID
    created_at: datetime
    machine_id: int | None
    machine_name: str
    failure_probability: float
    risk_band: Literal["low", "medium", "high"]
    alert: bool
    source: Literal["single", "batch"]
    batch_id: uuid.UUID | None


class DashboardSummaryResponse(BaseModel):
    """SQL-aggregated per-user dashboard metrics, time series, histogram, and top-risk runs."""

    kpis: DashboardKpis
    risk_band_counts: RiskBandCounts
    daily_series: list[DashboardDailyPoint]
    probability_histogram: list[DashboardHistogramBin]
    alerts_by_machine: list[DashboardMachineAlertCount]
    top_risk: list[DashboardTopRiskItem]
    generated_at: datetime
    period_days: int
    timezone: Literal["UTC"] = "UTC"
    threshold: float

"""FastAPI application factory, lifecycle management, and API v1 endpoints."""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address
from sqlalchemy import Engine, func, insert, select
from sqlalchemy.exc import IntegrityError as SAIntegrityError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from mw_api.auth_limits import LoginLockoutTracker, SlidingWindowTracker
from mw_api.batches import (
    MAX_BATCHES_PER_USER,
    MAX_PREDICTIONS_PER_USER,
    MAX_STORED_ERRORS,
    TEMPLATE_CSV_TEXT,
    CsvValidationError,
    PayloadTooLargeError,
    build_export_csv,
    parse_and_validate_csv,
    read_csv_stream_limited,
    sanitize_filename,
)
from mw_api.config import Settings
from mw_api.dashboard import (
    DEFAULT_DASHBOARD_DAYS,
    MAX_DASHBOARD_DAYS,
    build_dashboard_summary,
)
from mw_api.db import connect_with_retry, create_db_engine, create_session_factory
from mw_api.logging_config import configure_logging, request_id_ctx
from mw_api.models import AuditLog, Batch, Machine, ModelVersion, Prediction, User
from mw_api.monitoring_sql import build_monitoring_summary
from mw_api.schemas import (
    AuditEntryResponse,
    AuditPageResponse,
    BatchCreateResponse,
    BatchDetailResponse,
    BatchPageResponse,
    BatchPredictionRowResponse,
    BatchRowError,
    BatchSummaryResponse,
    DashboardSummaryResponse,
    ErrorBody,
    ErrorResponse,
    GlobalImportanceSummary,
    LoginRequest,
    MachineListResponse,
    MachineResponse,
    MetricWithCI,
    ModelMetadataResponse,
    ModelSummary,
    MonitoringSummaryResponse,
    PermutationImportanceItem,
    PredictionExplanationResponse,
    PredictionPageResponse,
    PredictionResponse,
    PredictRequest,
    RegisterRequest,
    RiskBandCounts,
    RobustnessScenarioResult,
    RobustnessSummary,
    SimulateResponse,
    TokenResponse,
    TreeShapImportanceItem,
    UserResponse,
    ValidationThresholdEntry,
)
from mw_api.security import (
    AuthenticationError,
    create_access_token,
    decode_access_token,
    hash_password,
    run_dummy_verify,
    verify_password,
)
from mw_ml.features import build_model_input_frame
from mw_ml.inference import IntegrityError as ModelIntegrityError
from mw_ml.inference import Predictor, _compute_sha256, verify_reference_stats
from mw_ml.schema import DerivedFeatures, PredictionContributions, RunInput

LOGGER = logging.getLogger("mw_api.http")

MODEL_CAVEAT_TEXT = (
    "Evaluated once on the locked synthetic AI4I 2020 test split (2,000 rows, 39 failures in test). "
    "Strong discrimination reflects recovery of synthetic data-generating rules; stochastic tool-wear "
    "and unflagged random failures remain hard to predict from instantaneous telemetry, and real-world "
    "plant generalization is not guaranteed without site-specific validation."
)


class ServiceUnavailableError(RuntimeError):
    """Raised when DB or model readiness dependency is unavailable."""


class AuthUnauthorizedError(RuntimeError):
    """Raised when credentials or bearer JWT authentication fails."""


class ConflictError(RuntimeError):
    """Raised when a resource violates uniqueness (e.g. duplicate username)."""


class LockoutError(RuntimeError):
    """Raised when per-username login lockout is active."""

    def __init__(self, message: str, *, retry_after: int) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def _error_response(
    *,
    status_code: int,
    code: str,
    message: str,
    details: Any | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body = ErrorResponse(
        error=ErrorBody(
            code=code,
            message=message,
            request_id=request_id_ctx.get("-"),
            details=details,
        )
    )
    return JSONResponse(
        status_code=status_code,
        content=body.model_dump(exclude_none=True),
        headers=headers,
    )


_TEST_SET_LINE_RE = re.compile(
    r"\((\d+)\s+rows,\s+`UDI`\s+[^,]+,\s+(\d+)\s+failures,\s+base\s+rate\s+([0-9]+(?:\.[0-9]+)?)%\)"
)
_METRIC_CI_RE = re.compile(
    r"^\s*([0-9]+(?:\.[0-9]+)?)\s*\(\s*([0-9]+(?:\.[0-9]+)?)\s*[\u2013\-]\s*([0-9]+(?:\.[0-9]+)?)\s*\)\s*$"
)


def _parse_metric_with_ci(raw_value: Any, *, field_name: str) -> MetricWithCI:
    text = str(raw_value)
    match = _METRIC_CI_RE.match(text)
    if not match:
        raise ValueError(
            f"Manifest test_metrics.{field_name} failed strict CI regex parsing: {text!r}"
        )
    return MetricWithCI(
        value=float(match.group(1)),
        ci_low=float(match.group(2)),
        ci_high=float(match.group(3)),
    )


def parse_model_summary(manifest: dict[str, Any]) -> ModelSummary:
    """Strictly parse typed test summary and validation threshold grid from manifest."""
    try:
        test_metrics = manifest["test_metrics"]
        thresholds = manifest["thresholds"]
        cost_grid = thresholds["cost_grid"]
    except KeyError as exc:
        raise ValueError(f"Manifest missing required summary section: {exc}") from exc

    test_set_line = str(test_metrics.get("test_set_line", ""))
    line_match = _TEST_SET_LINE_RE.search(test_set_line)
    if not line_match:
        raise ValueError(
            f"Manifest test_metrics.test_set_line failed strict regex parsing: {test_set_line!r}"
        )

    test_rows = int(line_match.group(1))
    test_failures = int(line_match.group(2))
    test_base_rate = round(float(line_match.group(3)) / 100.0, 8)

    grid_rows: list[ValidationThresholdEntry] = []
    for ratio_label, entry in cost_grid.items():
        grid_rows.append(
            ValidationThresholdEntry(
                cost_ratio=str(ratio_label),
                threshold=float(entry["threshold"]),
                total_cost=int(entry["total_cost"]),
                expected_cost_per_run=float(entry["expected_cost_per_run"]),
                tp=int(entry["tp"]),
                fp=int(entry["fp"]),
                fn=int(entry["fn"]),
                tn=int(entry["tn"]),
                precision=float(entry["precision"]),
                recall=float(entry["recall"]),
            )
        )

    return ModelSummary(
        model_version=str(manifest["model_version"]),
        threshold=float(thresholds["primary_threshold"]),
        test_rows=test_rows,
        test_failures=test_failures,
        test_base_rate=test_base_rate,
        test_pr_auc=_parse_metric_with_ci(test_metrics.get("pr_auc"), field_name="pr_auc"),
        test_roc_auc=_parse_metric_with_ci(test_metrics.get("roc_auc"), field_name="roc_auc"),
        test_brier=_parse_metric_with_ci(test_metrics.get("brier"), field_name="brier"),
        test_recall=_parse_metric_with_ci(test_metrics.get("recall"), field_name="recall"),
        test_precision=_parse_metric_with_ci(test_metrics.get("precision"), field_name="precision"),
        validation_threshold_grid=grid_rows,
    )


MODEL_EXPLANATIONS_DOC_NOTE = (
    "Offline permutation importance, TreeSHAP summaries, shift robustness, and monitoring "
    "reference bins are documented in docs/EXPLANATIONS_AND_ROBUSTNESS.md and docs/MONITORING_DESIGN.md."
)


def parse_reference_stats_sections(
    reference_stats: dict[str, Any],
) -> tuple[GlobalImportanceSummary, RobustnessSummary]:
    """Strictly parse offline global importance and validation robustness tables from reference_stats.json."""
    try:
        gi_raw = reference_stats["global_importance"]
        perm_raw = gi_raw["permutation_importance"]
        shap_raw = gi_raw["mean_abs_treeshap"]
        rob_raw = reference_stats["robustness_checks"]
        splits_raw = reference_stats["splits_used"]
        val_ref = reference_stats["validation_prediction_distribution"]
        train_inputs = reference_stats["train_input_distributions"]
        _ = val_ref["probability_histogram"], val_ref["alert_rate"], train_inputs["type"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"reference_stats.json missing required section: {exc}") from exc

    global_importance = GlobalImportanceSummary(
        units=str(gi_raw.get("units", "log-odds")),  # type: ignore[arg-type]
        baseline_pr_auc=float(perm_raw["baseline_pr_auc"]),
        n_repeats=int(perm_raw["n_repeats"]),
        seed=int(perm_raw["seed"]),
        val_rows=int(splits_raw["val_rows"]),
        permutation_importance=[
            PermutationImportanceItem(**item) for item in perm_raw["features"]
        ],
        mean_abs_treeshap=[TreeShapImportanceItem(**item) for item in shap_raw],
    )
    robustness = RobustnessSummary(
        threshold=float(rob_raw["threshold"]),
        val_rows=int(rob_raw["val_rows"]),
        val_failures=int(rob_raw["val_failures"]),
        scenarios=[RobustnessScenarioResult(**item) for item in rob_raw["scenarios"]],
    )
    return global_importance, robustness


def _load_manifest_and_predictor(
    settings: Settings,
) -> tuple[
    dict[str, Any] | None,
    ModelSummary | None,
    dict[str, Any] | None,
    GlobalImportanceSummary | None,
    RobustnessSummary | None,
    Predictor | None,
    str | None,
]:
    if not settings.manifest_path.exists():
        return (
            None,
            None,
            None,
            None,
            None,
            None,
            f"Model manifest not found at '{settings.manifest_path}'.",
        )
    manifest = json.loads(settings.manifest_path.read_text(encoding="utf-8"))
    summary = parse_model_summary(manifest)
    reference_stats = verify_reference_stats(manifest, settings.reference_stats_path)
    global_importance, robustness = parse_reference_stats_sections(reference_stats)
    try:
        predictor = Predictor.load(
            settings.model_path,
            manifest_path=settings.manifest_path,
            verify=True,
        )
        return (
            manifest,
            summary,
            reference_stats,
            global_importance,
            robustness,
            predictor,
            None,
        )
    except (FileNotFoundError, ModelIntegrityError, RuntimeError, ValueError) as exc:
        return (
            manifest,
            summary,
            reference_stats,
            global_importance,
            robustness,
            None,
            str(exc),
        )


def _require_db_session_factory(app: FastAPI) -> tuple[Engine, sessionmaker[Session]]:
    engine: Engine | None = getattr(app.state, "engine", None)
    session_factory: sessionmaker[Session] | None = getattr(app.state, "session_factory", None)
    if engine is None or session_factory is None:
        raise ServiceUnavailableError("Database connection is not configured.")
    return engine, session_factory


def _sync_artifacts_to_state(app_instance: FastAPI, settings: Settings) -> None:
    (
        manifest,
        summary,
        reference_stats,
        global_importance,
        robustness,
        predictor,
        err,
    ) = _load_manifest_and_predictor(settings)
    app_instance.state.manifest = manifest
    app_instance.state.model_summary = summary
    app_instance.state.reference_stats = reference_stats
    app_instance.state.global_importance = global_importance
    app_instance.state.robustness = robustness
    app_instance.state.predictor = predictor
    app_instance.state.model_error = err


def _verify_model_integrity_on_disk(app: FastAPI) -> Predictor:
    settings: Settings = app.state.settings
    predictor: Predictor | None = getattr(app.state, "predictor", None)
    manifest: dict[str, Any] | None = getattr(app.state, "manifest", None)
    if predictor is None or manifest is None:
        _sync_artifacts_to_state(app, settings)
        predictor = getattr(app.state, "predictor", None)
        manifest = getattr(app.state, "manifest", None)
        if predictor is None or manifest is None:
            raise ServiceUnavailableError(
                getattr(app.state, "model_error", None) or "Model artifact could not be loaded."
            )

    if not settings.model_path.exists():
        raise ServiceUnavailableError("Model artifact file is missing.")
    expected_sha = str(manifest.get("sha256", ""))
    actual_sha = _compute_sha256(settings.model_path)
    if actual_sha != expected_sha:
        raise ServiceUnavailableError("Model artifact integrity check failed.")
    return predictor


def _derived_from_rows(rows: list[Prediction]) -> list[DerivedFeatures]:
    if not rows:
        return []
    raw_df = pd.DataFrame(
        [
            {
                "Type": row.type,
                "Air temperature [K]": row.air_temperature_k,
                "Process temperature [K]": row.process_temperature_k,
                "Rotational speed [rpm]": row.rotational_speed_rpm,
                "Torque [Nm]": row.torque_nm,
                "Tool wear [min]": row.tool_wear_min,
            }
            for row in rows
        ]
    )
    phys = build_model_input_frame(raw_df, feature_set="PHYSICS")
    return [
        DerivedFeatures(
            power_w=float(phys.iloc[idx]["power_w"]),
            temp_diff_k=float(phys.iloc[idx]["temp_diff_k"]),
            wear_x_torque=float(phys.iloc[idx]["wear_x_torque"]),
        )
        for idx in range(len(rows))
    ]


def _derived_from_row(row: Prediction) -> DerivedFeatures:
    return _derived_from_rows([row])[0]


def _parse_rate_limit_spec(spec: str) -> tuple[int, int]:
    count_str, _, unit = spec.strip().partition("/")
    count = int(count_str)
    unit_map = {"second": 1, "minute": 60, "hour": 3600, "day": 86400}
    return count, unit_map.get(unit.lower(), 3600)


def _batch_row_to_response(
    row: Prediction,
    *,
    machine_name: str | None,
    model_version: str | None,
    derived_features: DerivedFeatures,
) -> BatchPredictionRowResponse:
    return BatchPredictionRowResponse(
        id=row.id,
        row_number=row.row_number,
        run_label=row.run_label,
        machine_id=row.machine_id,
        machine_name=machine_name,
        type=row.type,  # type: ignore[arg-type]
        air_temperature_k=row.air_temperature_k,
        process_temperature_k=row.process_temperature_k,
        rotational_speed_rpm=row.rotational_speed_rpm,
        torque_nm=row.torque_nm,
        tool_wear_min=row.tool_wear_min,
        failure_probability=row.failure_probability,
        alert=row.alert,
        risk_band=row.risk_band,  # type: ignore[arg-type]
        threshold_used=row.threshold_used,
        model_version=model_version,
        warnings=dict(row.warnings or {}),
        derived_features=derived_features,
    )


def _batch_to_summary(
    batch: Batch,
    *,
    model_version: str,
    band_counts: RiskBandCounts,
) -> BatchSummaryResponse:
    return BatchSummaryResponse(
        id=batch.id,
        filename=batch.filename,
        created_at=batch.created_at,
        model_version=model_version,
        total_rows=batch.total_rows,
        scored_rows=batch.scored_rows,
        invalid_rows=batch.invalid_rows,
        alert_count=batch.alert_count,
        risk_band_counts=band_counts,
        errors=[
            BatchRowError(
                row=int(err.get("row", 0)),
                field=str(err.get("field", "row")),
                message=str(err.get("message", "")),
            )
            for err in list(batch.errors_json or [])[:MAX_STORED_ERRORS]
        ],
    )


def _prediction_to_response(
    row: Prediction,
    *,
    model_version: str | None = None,
    derived_features: DerivedFeatures | None = None,
    contributions: PredictionContributions | None = None,
) -> PredictionResponse:
    return PredictionResponse(
        id=row.id,
        created_at=row.created_at,
        model_version_id=row.model_version_id,
        model_version=model_version,
        machine_id=row.machine_id,
        user_id=row.user_id,
        batch_id=row.batch_id,
        row_number=row.row_number,
        run_label=row.run_label,
        type=row.type,  # type: ignore[arg-type]
        air_temperature_k=row.air_temperature_k,
        process_temperature_k=row.process_temperature_k,
        rotational_speed_rpm=row.rotational_speed_rpm,
        torque_nm=row.torque_nm,
        tool_wear_min=row.tool_wear_min,
        failure_probability=row.failure_probability,
        alert=row.alert,
        risk_band=row.risk_band,  # type: ignore[arg-type]
        threshold_used=row.threshold_used,
        warnings=dict(row.warnings or {}),
        derived_features=derived_features or _derived_from_row(row),
        contributions=contributions,
    )


def _user_to_response(user: User) -> UserResponse:
    return UserResponse(
        id=user.id,
        username=user.username,
        role=user.role,  # type: ignore[arg-type]
        is_active=user.is_active,
        created_at=user.created_at,
        last_login_at=user.last_login_at,
    )


def _audit_to_response(entry: AuditLog) -> AuditEntryResponse:
    return AuditEntryResponse(
        id=entry.id,
        user_id=entry.user_id,
        action=entry.action,
        entity_type=entry.entity_type,
        entity_id=entry.entity_id,
        details=dict(entry.details or {}),
        created_at=entry.created_at,
    )


def _extract_bearer_token(request: Request) -> str:
    auth_header = request.headers.get("Authorization", "")
    scheme, _, token = auth_header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise AuthUnauthorizedError("Missing or invalid Bearer token.")
    return token.strip()


def require_current_user(request: Request) -> User:
    """Validate Bearer JWT and return the active DB user for protected endpoints."""
    cfg: Settings = request.app.state.settings
    secret = cfg.require_jwt_secret()
    token = _extract_bearer_token(request)
    try:
        user_id = decode_access_token(token, secret)
    except AuthenticationError as exc:
        raise AuthUnauthorizedError("Invalid or expired authentication token.") from exc

    engine, session_factory = _require_db_session_factory(request.app)
    try:
        connect_with_retry(engine, max_attempts=cfg.db_retry_attempts)
        with session_factory() as session:
            user = session.scalar(select(User).where(User.id == user_id))
            if user is None or not user.is_active:
                raise AuthUnauthorizedError("Invalid or expired authentication token.")
            session.expunge(user)
            return user
    except AuthUnauthorizedError:
        raise
    except SQLAlchemyError as exc:
        LOGGER.warning("auth_db_lookup_failed")
        raise ServiceUnavailableError("Database is temporarily unavailable.") from exc


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the MachineWatch FastAPI application."""
    cfg = settings or Settings()
    configure_logging(cfg.log_level)
    jwt_secret = cfg.require_jwt_secret()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        if app_instance.state.predictor is None:
            _sync_artifacts_to_state(app_instance, cfg)
        yield
        engine_to_close: Engine | None = getattr(app_instance.state, "engine", None)
        if engine_to_close is not None:
            engine_to_close.dispose()

    # Disable native OTel logs due to fastapi 0.165.1 / opentelemetry-api 1.46.0 signature mismatch.
    app = FastAPI(
        title="MachineWatch API",
        version="0.1.0",
        description=(
            "Predictive maintenance monitoring and inference API backed by a locked LightGBM PHYSICS "
            "model and PostgreSQL persistence."
        ),
        lifespan=lifespan,
        telemetry={"logs": False},
    )

    app.state.settings = cfg
    app.state.lockout = LoginLockoutTracker()
    batch_max_events, batch_window_s = _parse_rate_limit_spec(cfg.batch_rate_limit)
    app.state.batch_user_limiter = SlidingWindowTracker(
        max_events=batch_max_events,
        window_seconds=batch_window_s,
    )
    _sync_artifacts_to_state(app, cfg)

    db_url = cfg.get_normalized_database_url()
    if db_url:
        engine = create_db_engine(db_url, connect_timeout=cfg.db_connect_timeout)
        app.state.engine = engine
        app.state.session_factory = create_session_factory(engine)
    else:
        app.state.engine = None
        app.state.session_factory = None

    limiter = Limiter(
        key_func=get_remote_address,
        default_limits=[cfg.rate_limit],
        headers_enabled=False,
        enabled=not cfg.rate_limit_disabled_for_bench,
    )
    app.state.limiter = limiter

    app.add_middleware(SlowAPIMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.get_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
    )

    @app.middleware("http")
    async def request_logging_middleware(request: Request, call_next: Callable[..., Any]) -> Any:
        incoming_id = request.headers.get("X-Request-ID", "").strip()
        req_id = incoming_id[:64] if incoming_id else uuid.uuid4().hex
        token = request_id_ctx.set(req_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
            status_code = locals().get("response").status_code if "response" in locals() else 500
            log_fn = (
                LOGGER.debug
                if request.method == "GET" and request.url.path == "/health"
                else LOGGER.info
            )
            log_fn(
                "http_request",
                extra={
                    "request_id": req_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": status_code,
                    "duration_ms": duration_ms,
                },
            )
            request_id_ctx.reset(token)
        response.headers["X-Request-ID"] = req_id
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        safe_errors = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "")),
                "type": str(err.get("type", "")),
            }
            for err in exc.errors()
        ]
        return _error_response(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            code="validation_error",
            message="Request validation failed.",
            details=safe_errors,
        )

    @app.exception_handler(AuthUnauthorizedError)
    async def auth_unauthorized_handler(
        _request: Request,
        exc: AuthUnauthorizedError,
    ) -> JSONResponse:
        return _error_response(
            status_code=status.HTTP_401_UNAUTHORIZED,
            code="unauthorized",
            message=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        )

    @app.exception_handler(ConflictError)
    async def conflict_handler(
        _request: Request,
        exc: ConflictError,
    ) -> JSONResponse:
        return _error_response(
            status_code=status.HTTP_409_CONFLICT,
            code="conflict",
            message=str(exc),
        )

    @app.exception_handler(LockoutError)
    async def lockout_handler(
        _request: Request,
        exc: LockoutError,
    ) -> JSONResponse:
        return _error_response(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            code="rate_limit_exceeded",
            message=str(exc),
            headers={"Retry-After": str(exc.retry_after)},
        )

    @app.exception_handler(PayloadTooLargeError)
    async def payload_too_large_handler(
        _request: Request,
        exc: PayloadTooLargeError,
    ) -> JSONResponse:
        return _error_response(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            code="payload_too_large",
            message=str(exc),
        )

    @app.exception_handler(CsvValidationError)
    async def csv_validation_handler(
        _request: Request,
        exc: CsvValidationError,
    ) -> JSONResponse:
        return _error_response(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            code="validation_error",
            message=str(exc),
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        _request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        code_map = {
            401: "unauthorized",
            404: "not_found",
            409: "conflict",
            413: "payload_too_large",
            415: "unsupported_media_type",
            422: "validation_error",
            429: "rate_limit_exceeded",
            503: "service_unavailable",
        }
        return _error_response(
            status_code=exc.status_code,
            code=code_map.get(exc.status_code, "http_error"),
            message=str(exc.detail),
        )

    @app.exception_handler(RateLimitExceeded)
    def rate_limit_handler(
        _request: Request,
        exc: RateLimitExceeded,
    ) -> JSONResponse:
        return _error_response(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            code="rate_limit_exceeded",
            message=f"Rate limit exceeded: {exc.detail}",
            headers={"Retry-After": "60"},
        )

    @app.exception_handler(ServiceUnavailableError)
    async def service_unavailable_handler(
        _request: Request,
        exc: ServiceUnavailableError,
    ) -> JSONResponse:
        return _error_response(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code="service_unavailable",
            message=str(exc),
        )

    @app.exception_handler(SQLAlchemyError)
    async def sqlalchemy_exception_handler(
        _request: Request,
        _exc: SQLAlchemyError,
    ) -> JSONResponse:
        LOGGER.error("database_error")
        return _error_response(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code="database_unavailable",
            message="Database is temporarily unavailable. Please retry shortly.",
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        _request: Request,
        _exc: Exception,
    ) -> JSONResponse:
        LOGGER.error("unhandled_server_error")
        return _error_response(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="internal_error",
            message="An unexpected internal error occurred.",
        )

    @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    @limiter.exempt
    def root() -> dict[str, str]:
        """Return API discovery metadata without appearing in OpenAPI schema."""
        return {
            "name": "MachineWatch API",
            "docs": "/docs",
            "health": "/health",
            "model": "/api/v1/model",
            "note": "Portfolio demo on a public synthetic dataset",
        }

    @app.get(
        "/health",
        summary="Liveness check",
        description="Lightweight liveness probe requiring no database or model checks.",
        tags=["System"],
    )
    @limiter.exempt
    def health() -> dict[str, str]:
        """Return service liveness status without touching the database."""
        return {"status": "ok"}

    @app.get(
        "/ready",
        summary="Readiness check",
        description="Verify database connectivity, model SHA-256 integrity, and active model_versions row.",
        tags=["System"],
    )
    @limiter.exempt
    def ready() -> dict[str, str]:
        """Verify DB reachability, model artifact integrity, and active model registration."""
        predictor_obj = _verify_model_integrity_on_disk(app)
        engine, session_factory = _require_db_session_factory(app)
        try:
            connect_with_retry(engine, max_attempts=cfg.db_retry_attempts)
            with session_factory() as session:
                active = session.scalar(
                    select(ModelVersion).where(ModelVersion.is_active.is_(True))
                )
        except SQLAlchemyError as exc:
            LOGGER.warning("readiness_db_check_failed")
            raise ServiceUnavailableError(
                "Database is unreachable or not yet migrated."
            ) from exc

        if active is None:
            raise ServiceUnavailableError(
                "No active model version is registered in model_versions."
            )
        if active.version != predictor_obj.model_version:
            raise ServiceUnavailableError(
                "Active database model version does not match loaded artifact."
            )
        return {
            "status": "ready",
            "model_version": active.version,
            "database": "ok",
        }

    @app.post(
        "/api/v1/auth/register",
        response_model=TokenResponse,
        status_code=status.HTTP_201_CREATED,
        summary="Register account",
        description="Create a username/password account hashed with Argon2id and return a Bearer JWT.",
        tags=["Auth"],
    )
    @limiter.limit(cfg.register_rate_limit)
    def register(request: Request, payload: RegisterRequest) -> TokenResponse:
        """Create a new user, record user.register audit log, and issue a JWT."""
        _ = request
        engine, session_factory = _require_db_session_factory(app)
        password_hash = hash_password(payload.password)

        try:
            connect_with_retry(engine, max_attempts=cfg.db_retry_attempts)
            with session_factory() as session:
                user = User(
                    id=uuid.uuid4(),
                    username=payload.username,
                    password_hash=password_hash,
                    role="user",
                    is_active=True,
                )
                session.add(user)
                try:
                    session.flush()
                except SAIntegrityError as exc:
                    session.rollback()
                    raise ConflictError("Username not available.") from exc

                session.add(
                    AuditLog(
                        user_id=user.id,
                        action="user.register",
                        entity_type="user",
                        entity_id=str(user.id),
                        details={"username": user.username},
                    )
                )
                session.commit()
                session.refresh(user)
                token, expires_in = create_access_token(
                    user.id,
                    jwt_secret,
                    cfg.access_token_minutes,
                )
                return TokenResponse(
                    access_token=token,
                    expires_in=expires_in,
                    user=_user_to_response(user),
                )
        except ConflictError:
            raise
        except SQLAlchemyError as exc:
            LOGGER.warning("register_db_failed")
            raise ServiceUnavailableError("Database is temporarily unavailable.") from exc

    @app.post(
        "/api/v1/auth/login",
        response_model=TokenResponse,
        summary="Authenticate user",
        description="Verify username and Argon2id password with constant-time dummy fallback and issue a Bearer JWT.",
        tags=["Auth"],
    )
    @limiter.limit(cfg.login_rate_limit)
    def login(request: Request, payload: LoginRequest) -> TokenResponse:
        """Authenticate user, enforce per-username lockout, write audit row, and issue JWT."""
        lockout: LoginLockoutTracker = request.app.state.lockout
        if not cfg.rate_limit_disabled_for_bench:
            retry_after = lockout.check_locked(payload.username)
            if retry_after is not None:
                raise LockoutError(
                    "Too many failed login attempts. Try again later.",
                    retry_after=retry_after,
                )

        engine, session_factory = _require_db_session_factory(app)
        try:
            connect_with_retry(engine, max_attempts=cfg.db_retry_attempts)
            with session_factory() as session:
                user = session.scalar(select(User).where(User.username == payload.username))
                if user is None or not user.is_active:
                    run_dummy_verify(payload.password)
                    if not cfg.rate_limit_disabled_for_bench:
                        lockout.record_failure(payload.username)
                    session.add(
                        AuditLog(
                            user_id=user.id if user is not None else None,
                            action="auth.login.failure",
                            entity_type="user",
                            entity_id=str(user.id) if user is not None else None,
                            details={"reason": "bad_credentials"},
                        )
                    )
                    session.commit()
                    raise AuthUnauthorizedError("Invalid username or password.")

                valid, needs_rehash = verify_password(payload.password, user.password_hash)
                if not valid:
                    if not cfg.rate_limit_disabled_for_bench:
                        lockout.record_failure(payload.username)
                    session.add(
                        AuditLog(
                            user_id=user.id,
                            action="auth.login.failure",
                            entity_type="user",
                            entity_id=str(user.id),
                            details={"reason": "bad_credentials"},
                        )
                    )
                    session.commit()
                    raise AuthUnauthorizedError("Invalid username or password.")

                lockout.clear(payload.username)
                if needs_rehash:
                    user.password_hash = hash_password(payload.password)
                user.last_login_at = datetime.now(UTC)
                session.add(
                    AuditLog(
                        user_id=user.id,
                        action="auth.login.success",
                        entity_type="user",
                        entity_id=str(user.id),
                        details={},
                    )
                )
                session.commit()
                session.refresh(user)
                token, expires_in = create_access_token(
                    user.id,
                    jwt_secret,
                    cfg.access_token_minutes,
                )
                return TokenResponse(
                    access_token=token,
                    expires_in=expires_in,
                    user=_user_to_response(user),
                )
        except (AuthUnauthorizedError, LockoutError):
            raise
        except SQLAlchemyError as exc:
            LOGGER.warning("login_db_failed")
            raise ServiceUnavailableError("Database is temporarily unavailable.") from exc

    @app.get(
        "/api/v1/auth/me",
        response_model=UserResponse,
        summary="Current user profile",
        description="Return the authenticated user's profile.",
        tags=["Auth"],
    )
    def get_me(current_user: Annotated[User, Depends(require_current_user)]) -> UserResponse:
        """Return authenticated user profile."""
        return _user_to_response(current_user)

    @app.get(
        "/api/v1/me/audit",
        response_model=AuditPageResponse,
        summary="List own audit activity",
        description="Paginated security and prediction activity for the signed-in user only.",
        tags=["Auth"],
    )
    def list_my_audit(
        request: Request,
        current_user: Annotated[User, Depends(require_current_user)],
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> AuditPageResponse:
        """Return caller's own audit log entries newest first."""
        _ = request
        engine, session_factory = _require_db_session_factory(app)
        try:
            connect_with_retry(engine, max_attempts=cfg.db_retry_attempts)
            with session_factory() as session:
                total = int(
                    session.scalar(
                        select(func.count())
                        .select_from(AuditLog)
                        .where(AuditLog.user_id == current_user.id)
                    )
                    or 0
                )
                rows = session.scalars(
                    select(AuditLog)
                    .where(AuditLog.user_id == current_user.id)
                    .order_by(AuditLog.created_at.desc(), AuditLog.id.desc())
                    .limit(limit)
                    .offset(offset)
                ).all()
        except SQLAlchemyError as exc:
            LOGGER.warning("audit_list_db_failed")
            raise ServiceUnavailableError("Database is temporarily unavailable.") from exc

        return AuditPageResponse(
            total=total,
            limit=limit,
            offset=offset,
            items=[_audit_to_response(row) for row in rows],
        )

    @app.get(
        "/api/v1/model",
        response_model=ModelMetadataResponse,
        summary="Active model metadata",
        description="Return loaded model version, operating thresholds, locked test metrics with CIs, and caveat.",
        tags=["Model"],
    )
    def get_model_metadata(request: Request) -> ModelMetadataResponse:
        """Return manifest model metadata, thresholds, test metrics, offline explanations, and caveat."""
        _ = request
        manifest_obj: dict[str, Any] | None = getattr(app.state, "manifest", None)
        summary_obj: ModelSummary | None = getattr(app.state, "model_summary", None)
        global_imp: GlobalImportanceSummary | None = getattr(app.state, "global_importance", None)
        robustness_obj: RobustnessSummary | None = getattr(app.state, "robustness", None)
        if (
            manifest_obj is None
            or summary_obj is None
            or global_imp is None
            or robustness_obj is None
        ):
            _sync_artifacts_to_state(app, cfg)
            manifest_obj = getattr(app.state, "manifest", None)
            summary_obj = getattr(app.state, "model_summary", None)
            global_imp = getattr(app.state, "global_importance", None)
            robustness_obj = getattr(app.state, "robustness", None)
        if (
            manifest_obj is None
            or summary_obj is None
            or global_imp is None
            or robustness_obj is None
        ):
            raise ServiceUnavailableError(
                getattr(app.state, "model_error", None) or "Model manifest is unavailable."
            )
        return ModelMetadataResponse(
            version=str(manifest_obj["model_version"]),
            feature_set=str(manifest_obj["feature_set"]),
            thresholds=dict(manifest_obj["thresholds"]),
            calibration_decision=dict(manifest_obj["calibration_decision"]),
            headline_test_metrics=dict(manifest_obj["test_metrics"]),
            caveat=MODEL_CAVEAT_TEXT,
            summary=summary_obj,
            global_importance=global_imp,
            robustness=robustness_obj,
            docs=MODEL_EXPLANATIONS_DOC_NOTE,
        )

    @app.post(
        "/api/v1/predict",
        response_model=PredictionResponse,
        summary="Run single prediction",
        description="Validate sensor telemetry, score failure probability, persist to Postgres for the signed-in user, and record an audit event.",
        tags=["Predictions"],
    )
    @limiter.limit(cfg.predict_rate_limit)
    def predict(
        request: Request,
        payload: PredictRequest,
        current_user: Annotated[User, Depends(require_current_user)],
    ) -> PredictionResponse:
        """Score one telemetry run, persist prediction for current_user, and return result."""
        _ = request
        predictor_obj: Predictor | None = getattr(app.state, "predictor", None)
        if predictor_obj is None:
            predictor_obj = _verify_model_integrity_on_disk(app)

        engine, session_factory = _require_db_session_factory(app)
        run_input = payload.to_run_input()
        pred = predictor_obj.predict_one(run_input, include_contributions=True)

        try:
            connect_with_retry(engine, max_attempts=cfg.db_retry_attempts)
            with session_factory() as session:
                active_model = session.scalar(
                    select(ModelVersion).where(
                        ModelVersion.version == predictor_obj.model_version,
                        ModelVersion.is_active.is_(True),
                    )
                )
                if active_model is None:
                    raise ServiceUnavailableError(
                        "Active model version is not seeded in model_versions."
                    )

                if payload.machine_id is not None:
                    machine = session.scalar(
                        select(Machine).where(Machine.id == payload.machine_id)
                    )
                    if machine is None:
                        raise HTTPException(
                            status_code=status.HTTP_404_NOT_FOUND,
                            detail=f"Machine id {payload.machine_id} not found.",
                        )

                record = Prediction(
                    model_version_id=active_model.id,
                    machine_id=payload.machine_id,
                    user_id=current_user.id,
                    type=run_input.type,
                    air_temperature_k=run_input.air_temperature_k,
                    process_temperature_k=run_input.process_temperature_k,
                    rotational_speed_rpm=run_input.rotational_speed_rpm,
                    torque_nm=run_input.torque_nm,
                    tool_wear_min=run_input.tool_wear_min,
                    failure_probability=pred.failure_probability,
                    alert=pred.alert,
                    risk_band=pred.risk_band,
                    threshold_used=pred.threshold_used,
                    warnings=pred.warnings,
                )
                session.add(record)
                session.flush()
                session.add(
                    AuditLog(
                        user_id=current_user.id,
                        action="prediction.create",
                        entity_type="prediction",
                        entity_id=str(record.id),
                        details={
                            "alert": record.alert,
                            "risk_band": record.risk_band,
                            "machine_id": record.machine_id,
                        },
                    )
                )
                session.commit()
                session.refresh(record)
                return _prediction_to_response(
                    record,
                    model_version=active_model.version,
                    derived_features=pred.derived_features,
                    contributions=pred.contributions,
                )
        except (HTTPException, ServiceUnavailableError):
            raise
        except SQLAlchemyError as exc:
            LOGGER.warning("predict_db_write_failed")
            raise ServiceUnavailableError(
                "Database is temporarily unavailable; prediction was not stored."
            ) from exc

    @app.post(
        "/api/v1/simulate",
        response_model=SimulateResponse,
        summary="Simulate single prediction (ephemeral)",
        description="Score sensor telemetry with the startup-loaded model without persisting to Postgres.",
        tags=["Predictions"],
    )
    @limiter.limit(cfg.simulate_rate_limit)
    def simulate(request: Request, payload: RunInput) -> SimulateResponse:
        """Score one telemetry run ephemerally without touching the database."""
        _ = request
        predictor_obj: Predictor | None = getattr(app.state, "predictor", None)
        if predictor_obj is None:
            predictor_obj = _verify_model_integrity_on_disk(app)
        pred = predictor_obj.predict_one(payload, include_contributions=True)
        assert pred.contributions is not None
        return SimulateResponse(
            failure_probability=pred.failure_probability,
            alert=pred.alert,
            risk_band=pred.risk_band,
            threshold_used=pred.threshold_used,
            model_version=pred.model_version,
            warnings=pred.warnings,
            derived_features=pred.derived_features,
            contributions=pred.contributions,
        )

    @app.get(
        "/api/v1/predictions",
        response_model=PredictionPageResponse,
        summary="List caller predictions",
        description="Paginated prediction history for the signed-in user ordered newest-first (excludes other users and legacy NULL rows).",
        tags=["Predictions"],
    )
    def list_predictions(
        request: Request,
        current_user: Annotated[User, Depends(require_current_user)],
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
        alert: bool | None = None,
        risk_band: Literal["low", "medium", "high"] | None = None,
        machine_id: Annotated[int | None, Query(ge=1)] = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> PredictionPageResponse:
        """Query caller's own stored predictions with pagination and optional filters."""
        _ = request
        engine, session_factory = _require_db_session_factory(app)

        filters: list[Any] = [Prediction.user_id == current_user.id]
        if alert is not None:
            filters.append(Prediction.alert.is_(alert))
        if risk_band is not None:
            filters.append(Prediction.risk_band == risk_band)
        if machine_id is not None:
            filters.append(Prediction.machine_id == machine_id)
        if start_date is not None:
            filters.append(Prediction.created_at >= start_date)
        if end_date is not None:
            filters.append(Prediction.created_at <= end_date)

        try:
            connect_with_retry(engine, max_attempts=cfg.db_retry_attempts)
            with session_factory() as session:
                total = int(
                    session.scalar(
                        select(func.count()).select_from(Prediction).where(*filters)
                    )
                    or 0
                )
                rows = session.scalars(
                    select(Prediction)
                    .where(*filters)
                    .order_by(Prediction.created_at.desc())
                    .limit(limit)
                    .offset(offset)
                ).all()
                version_map = {
                    mv.id: mv.version
                    for mv in session.scalars(select(ModelVersion)).all()
                }
        except SQLAlchemyError as exc:
            LOGGER.warning("list_predictions_db_failed")
            raise ServiceUnavailableError(
                "Database is temporarily unavailable."
            ) from exc

        items = [
            _prediction_to_response(row, model_version=version_map.get(row.model_version_id))
            for row in rows
        ]
        return PredictionPageResponse(total=total, limit=limit, offset=offset, items=items)

    @app.get(
        "/api/v1/predictions/{prediction_id}",
        response_model=PredictionResponse,
        summary="Get own prediction by ID",
        description="Fetch a single prediction belonging to the signed-in user (returns 404 for unknown, legacy, or other users' IDs).",
        tags=["Predictions"],
    )
    def get_prediction(
        request: Request,
        prediction_id: uuid.UUID,
        current_user: Annotated[User, Depends(require_current_user)],
    ) -> PredictionResponse:
        """Fetch one prediction owned by current_user; returns 404 if missing or unowned."""
        _ = request
        engine, session_factory = _require_db_session_factory(app)
        try:
            connect_with_retry(engine, max_attempts=cfg.db_retry_attempts)
            with session_factory() as session:
                row = session.scalar(
                    select(Prediction).where(
                        Prediction.id == prediction_id,
                        Prediction.user_id == current_user.id,
                    )
                )
                if row is None:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail="Prediction not found.",
                    )
                model_ver = session.scalar(
                    select(ModelVersion.version).where(ModelVersion.id == row.model_version_id)
                )
                return _prediction_to_response(row, model_version=model_ver)
        except HTTPException:
            raise
        except SQLAlchemyError as exc:
            LOGGER.warning("get_prediction_db_failed")
            raise ServiceUnavailableError("Database is temporarily unavailable.") from exc

    @app.get(
        "/api/v1/predictions/{prediction_id}/explanation",
        response_model=PredictionExplanationResponse,
        summary="Recompute prediction TreeSHAP explanation",
        description=(
            "Recompute top-6 TreeSHAP log-odds contributions from the caller's stored prediction inputs. "
            "Returns 404 if unowned/missing and 409 if the stored model version differs from the active model."
        ),
        tags=["Predictions"],
    )
    def get_prediction_explanation(
        request: Request,
        prediction_id: uuid.UUID,
        current_user: Annotated[User, Depends(require_current_user)],
    ) -> PredictionExplanationResponse:
        """Recompute explanation for a stored prediction owned by current_user."""
        _ = request
        predictor_obj = _verify_model_integrity_on_disk(app)
        engine, session_factory = _require_db_session_factory(app)
        try:
            connect_with_retry(engine, max_attempts=cfg.db_retry_attempts)
            with session_factory() as session:
                row = session.scalar(
                    select(Prediction).where(
                        Prediction.id == prediction_id,
                        Prediction.user_id == current_user.id,
                    )
                )
                if row is None:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail="Prediction not found.",
                    )
                stored_version = (
                    session.scalar(
                        select(ModelVersion.version).where(ModelVersion.id == row.model_version_id)
                    )
                    or ""
                )
        except HTTPException:
            raise
        except SQLAlchemyError as exc:
            LOGGER.warning("get_prediction_explanation_db_failed")
            raise ServiceUnavailableError("Database is temporarily unavailable.") from exc

        if stored_version != predictor_obj.model_version:
            raise ConflictError(
                f"Prediction was scored with model version '{stored_version}', "
                f"which differs from active model '{predictor_obj.model_version}'."
            )

        run_input = RunInput(
            type=row.type,  # type: ignore[arg-type]
            air_temperature_k=row.air_temperature_k,
            process_temperature_k=row.process_temperature_k,
            rotational_speed_rpm=row.rotational_speed_rpm,
            torque_nm=row.torque_nm,
            tool_wear_min=row.tool_wear_min,
        )
        pred = predictor_obj.predict_one(run_input, include_contributions=True)
        assert pred.contributions is not None
        return PredictionExplanationResponse(
            prediction_id=row.id,
            model_version=predictor_obj.model_version,
            failure_probability=pred.failure_probability,
            alert=pred.alert,
            risk_band=pred.risk_band,
            threshold_used=pred.threshold_used,
            contributions=pred.contributions,
        )

    @app.get(
        "/api/v1/machines",
        response_model=MachineListResponse,
        summary="List registered machines",
        description="Return registered machines (simulated demo fleet rows DEMO-001..005 have is_demo=true).",
        tags=["Machines"],
    )
    def list_machines(request: Request) -> MachineListResponse:
        """Return all registered machines ordered by id."""
        _ = request
        engine, session_factory = _require_db_session_factory(app)
        try:
            connect_with_retry(engine, max_attempts=cfg.db_retry_attempts)
            with session_factory() as session:
                rows = session.scalars(select(Machine).order_by(Machine.id.asc())).all()
        except SQLAlchemyError as exc:
            LOGGER.warning("list_machines_db_failed")
            raise ServiceUnavailableError(
                "Database is temporarily unavailable."
            ) from exc

        items = [
            MachineResponse(
                id=row.id,
                name=row.name,
                machine_type=row.machine_type,  # type: ignore[arg-type]
                is_demo=row.is_demo,
                created_at=row.created_at,
            )
            for row in rows
        ]
        return MachineListResponse(total=len(items), items=items)

    def _process_batch_sync(
        *,
        raw_bytes: bytes,
        safe_filename: str,
        current_user: User,
        predictor_obj: Predictor,
    ) -> BatchCreateResponse:
        engine, session_factory = _require_db_session_factory(app)
        try:
            connect_with_retry(engine, max_attempts=cfg.db_retry_attempts)
            with session_factory() as session:
                active_model = session.scalar(
                    select(ModelVersion).where(
                        ModelVersion.version == predictor_obj.model_version,
                        ModelVersion.is_active.is_(True),
                    )
                )
                if active_model is None:
                    raise ServiceUnavailableError(
                        "Active model version is not seeded in model_versions."
                    )

                existing_batches = int(
                    session.scalar(
                        select(func.count())
                        .select_from(Batch)
                        .where(Batch.user_id == current_user.id)
                    )
                    or 0
                )
                if existing_batches >= MAX_BATCHES_PER_USER:
                    raise ConflictError(
                        f"Batch quota reached (max {MAX_BATCHES_PER_USER} batches per user). "
                        "Delete an older batch first."
                    )

                existing_predictions = int(
                    session.scalar(
                        select(func.count())
                        .select_from(Prediction)
                        .where(Prediction.user_id == current_user.id)
                    )
                    or 0
                )
                if existing_predictions >= MAX_PREDICTIONS_PER_USER:
                    raise ConflictError(
                        f"Prediction storage quota reached (max {MAX_PREDICTIONS_PER_USER:,} runs per user)."
                    )

                machine_rows = session.scalars(select(Machine)).all()
                machine_map = {m.name: m.id for m in machine_rows}
                machine_id_to_name = {m.id: m.name for m in machine_rows}

                parsed = parse_and_validate_csv(raw_bytes, machine_map=machine_map)
                if existing_predictions + len(parsed.valid_rows) > MAX_PREDICTIONS_PER_USER:
                    remaining = max(0, MAX_PREDICTIONS_PER_USER - existing_predictions)
                    raise ConflictError(
                        f"Prediction storage quota exceeded: {len(parsed.valid_rows)} valid rows "
                        f"exceed remaining allowance ({remaining} of {MAX_PREDICTIONS_PER_USER:,})."
                    )

                preds = (
                    predictor_obj.predict_batch([item.run_input for item in parsed.valid_rows])
                    if parsed.valid_rows
                    else []
                )

                band_counts = {"low": 0, "medium": 0, "high": 0}
                alert_count = 0
                for p in preds:
                    band_counts[p.risk_band] += 1
                    if p.alert:
                        alert_count += 1

                batch = Batch(
                    id=uuid.uuid4(),
                    user_id=current_user.id,
                    filename=safe_filename,
                    model_version_id=active_model.id,
                    total_rows=parsed.total_rows,
                    scored_rows=len(parsed.valid_rows),
                    invalid_rows=parsed.invalid_row_count,
                    alert_count=alert_count,
                    errors_json=parsed.errors[:MAX_STORED_ERRORS],
                )
                session.add(batch)
                session.flush()

                pred_dicts: list[dict[str, Any]] = []
                records_with_preds: list[tuple[dict[str, Any], Any]] = []
                for item, pred in zip(parsed.valid_rows, preds):
                    row_dict = {
                        "id": uuid.uuid4(),
                        "model_version_id": active_model.id,
                        "machine_id": item.machine_id,
                        "user_id": current_user.id,
                        "batch_id": batch.id,
                        "row_number": item.row_number,
                        "run_label": item.run_label,
                        "type": item.run_input.type,
                        "air_temperature_k": item.run_input.air_temperature_k,
                        "process_temperature_k": item.run_input.process_temperature_k,
                        "rotational_speed_rpm": item.run_input.rotational_speed_rpm,
                        "torque_nm": item.run_input.torque_nm,
                        "tool_wear_min": item.run_input.tool_wear_min,
                        "failure_probability": pred.failure_probability,
                        "alert": pred.alert,
                        "risk_band": pred.risk_band,
                        "threshold_used": pred.threshold_used,
                        "warnings": pred.warnings,
                    }
                    pred_dicts.append(row_dict)
                    records_with_preds.append((row_dict, pred))

                for chunk_start in range(0, len(pred_dicts), 500):
                    session.execute(
                        insert(Prediction).values(pred_dicts[chunk_start : chunk_start + 500])
                    )

                session.add(
                    AuditLog(
                        user_id=current_user.id,
                        action="batch.create",
                        entity_type="batch",
                        entity_id=str(batch.id),
                        details={
                            "total_rows": batch.total_rows,
                            "scored_rows": batch.scored_rows,
                            "invalid_rows": batch.invalid_rows,
                            "alert_count": batch.alert_count,
                        },
                    )
                )
                session.commit()
                session.refresh(batch)

                top_pairs = sorted(
                    records_with_preds,
                    key=lambda pair: (-float(pair[0]["failure_probability"]), int(pair[0]["row_number"] or 0)),
                )[:10]
                top_rows = [
                    BatchPredictionRowResponse(
                        id=rec["id"],
                        row_number=rec["row_number"],
                        run_label=rec["run_label"],
                        machine_id=rec["machine_id"],
                        machine_name=machine_id_to_name.get(rec["machine_id"])
                        if rec["machine_id"] is not None
                        else None,
                        type=rec["type"],
                        air_temperature_k=rec["air_temperature_k"],
                        process_temperature_k=rec["process_temperature_k"],
                        rotational_speed_rpm=rec["rotational_speed_rpm"],
                        torque_nm=rec["torque_nm"],
                        tool_wear_min=rec["tool_wear_min"],
                        failure_probability=rec["failure_probability"],
                        alert=rec["alert"],
                        risk_band=rec["risk_band"],
                        threshold_used=rec["threshold_used"],
                        model_version=active_model.version,
                        warnings=dict(rec["warnings"] or {}),
                        derived_features=pred.derived_features,
                    )
                    for rec, pred in top_pairs
                ]
                summary_obj = _batch_to_summary(
                    batch,
                    model_version=active_model.version,
                    band_counts=RiskBandCounts(**band_counts),
                )
                return BatchCreateResponse(
                    **summary_obj.model_dump(),
                    top_risk_rows=top_rows,
                )
        except (ConflictError, CsvValidationError, ServiceUnavailableError):
            raise
        except SQLAlchemyError as exc:
            LOGGER.warning("batch_create_db_failed")
            raise ServiceUnavailableError("Database is temporarily unavailable.") from exc

    @app.post(
        "/api/v1/batches",
        response_model=BatchCreateResponse,
        status_code=status.HTTP_201_CREATED,
        summary="Upload and score CSV batch",
        description="Stream up to 512 KB / 1,000 rows of text/csv, validate each row, score valid rows vectorized, and store summary + predictions.",
        tags=["Batches"],
    )
    @limiter.limit(cfg.batch_rate_limit)
    async def create_batch(
        request: Request,
        current_user: Annotated[User, Depends(require_current_user)],
        filename: Annotated[str | None, Query(max_length=256)] = None,
    ) -> BatchCreateResponse:
        """Upload text/csv batch, validate, score in one Predictor call, and persist."""
        content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if content_type != "text/csv":
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Content-Type must be text/csv.",
            )

        user_limiter: SlidingWindowTracker = request.app.state.batch_user_limiter
        user_key = str(current_user.id)
        if not cfg.rate_limit_disabled_for_bench:
            retry_after = user_limiter.check_limited(user_key)
            if retry_after is not None:
                raise LockoutError(
                    "Batch upload limit exceeded for this account. Try again later.",
                    retry_after=retry_after,
                )

        raw_bytes = await read_csv_stream_limited(request)
        predictor_obj: Predictor | None = getattr(app.state, "predictor", None)
        if predictor_obj is None:
            predictor_obj = _verify_model_integrity_on_disk(app)

        safe_name = sanitize_filename(filename)
        result = await run_in_threadpool(
            _process_batch_sync,
            raw_bytes=raw_bytes,
            safe_filename=safe_name,
            current_user=current_user,
            predictor_obj=predictor_obj,
        )
        if not cfg.rate_limit_disabled_for_bench:
            user_limiter.record(user_key)
        return result

    @app.get(
        "/api/v1/batches/template.csv",
        summary="Download CSV upload template",
        description="Return CSV header plus three synthetic made-up example rows.",
        tags=["Batches"],
    )
    def download_batch_template(
        current_user: Annotated[User, Depends(require_current_user)],
    ) -> Response:
        """Return CSV template with three clearly made-up example rows."""
        _ = current_user
        return Response(
            content=TEMPLATE_CSV_TEXT,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="machinewatch_template.csv"'},
        )

    @app.get(
        "/api/v1/batches",
        response_model=BatchPageResponse,
        summary="List own batches",
        description="Return paginated batch upload summaries for the signed-in user ordered newest first.",
        tags=["Batches"],
    )
    def list_batches(
        request: Request,
        current_user: Annotated[User, Depends(require_current_user)],
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> BatchPageResponse:
        """List signed-in user's batches with risk band counts."""
        _ = request
        engine, session_factory = _require_db_session_factory(app)
        try:
            connect_with_retry(engine, max_attempts=cfg.db_retry_attempts)
            with session_factory() as session:
                total = int(
                    session.scalar(
                        select(func.count())
                        .select_from(Batch)
                        .where(Batch.user_id == current_user.id)
                    )
                    or 0
                )
                batches = session.scalars(
                    select(Batch)
                    .where(Batch.user_id == current_user.id)
                    .order_by(Batch.created_at.desc())
                    .limit(limit)
                    .offset(offset)
                ).all()
                version_map = {
                    mv.id: mv.version
                    for mv in session.scalars(select(ModelVersion)).all()
                }
                batch_ids = [b.id for b in batches]
                counts_by_batch: dict[uuid.UUID, dict[str, int]] = {
                    bid: {"low": 0, "medium": 0, "high": 0} for bid in batch_ids
                }
                if batch_ids:
                    grouped = session.execute(
                        select(Prediction.batch_id, Prediction.risk_band, func.count())
                        .where(
                            Prediction.batch_id.in_(batch_ids),
                            Prediction.user_id == current_user.id,
                        )
                        .group_by(Prediction.batch_id, Prediction.risk_band)
                    ).all()
                    for bid, band, cnt in grouped:
                        if bid in counts_by_batch and band in counts_by_batch[bid]:
                            counts_by_batch[bid][band] = int(cnt)
        except SQLAlchemyError as exc:
            LOGGER.warning("list_batches_db_failed")
            raise ServiceUnavailableError("Database is temporarily unavailable.") from exc

        items = [
            _batch_to_summary(
                b,
                model_version=version_map.get(b.model_version_id, ""),
                band_counts=RiskBandCounts(**counts_by_batch[b.id]),
            )
            for b in batches
        ]
        return BatchPageResponse(total=total, limit=limit, offset=offset, items=items)

    @app.get(
        "/api/v1/batches/{batch_id}",
        response_model=BatchDetailResponse,
        summary="Get batch summary and rows",
        description="Return own batch summary plus filtered, sorted, paginated scored rows (404 if missing or unowned).",
        tags=["Batches"],
    )
    def get_batch_detail(
        request: Request,
        batch_id: uuid.UUID,
        current_user: Annotated[User, Depends(require_current_user)],
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
        alert: bool | None = None,
        risk_band: Literal["low", "medium", "high"] | None = None,
        sort: Literal["row", "probability"] = "row",
        order: Literal["asc", "desc"] | None = None,
    ) -> BatchDetailResponse:
        """Return own batch summary and paginated scored rows."""
        _ = request
        engine, session_factory = _require_db_session_factory(app)
        try:
            connect_with_retry(engine, max_attempts=cfg.db_retry_attempts)
            with session_factory() as session:
                batch = session.scalar(
                    select(Batch).where(Batch.id == batch_id, Batch.user_id == current_user.id)
                )
                if batch is None:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail="Batch not found.",
                    )

                model_ver = (
                    session.scalar(
                        select(ModelVersion.version).where(ModelVersion.id == batch.model_version_id)
                    )
                    or ""
                )
                band_map = {"low": 0, "medium": 0, "high": 0}
                for band, cnt in session.execute(
                    select(Prediction.risk_band, func.count())
                    .where(Prediction.batch_id == batch.id, Prediction.user_id == current_user.id)
                    .group_by(Prediction.risk_band)
                ).all():
                    if band in band_map:
                        band_map[band] = int(cnt)

                row_filters: list[Any] = [
                    Prediction.batch_id == batch.id,
                    Prediction.user_id == current_user.id,
                ]
                if alert is not None:
                    row_filters.append(Prediction.alert.is_(alert))
                if risk_band is not None:
                    row_filters.append(Prediction.risk_band == risk_band)

                total_matching = int(
                    session.scalar(
                        select(func.count()).select_from(Prediction).where(*row_filters)
                    )
                    or 0
                )

                effective_order = order or ("desc" if sort == "probability" else "asc")
                if sort == "probability":
                    order_expr = (
                        Prediction.failure_probability.desc()
                        if effective_order == "desc"
                        else Prediction.failure_probability.asc()
                    )
                    tie_expr = Prediction.row_number.asc()
                else:
                    order_expr = (
                        Prediction.row_number.desc()
                        if effective_order == "desc"
                        else Prediction.row_number.asc()
                    )
                    tie_expr = Prediction.created_at.asc()

                rows = list(
                    session.scalars(
                        select(Prediction)
                        .where(*row_filters)
                        .order_by(order_expr, tie_expr)
                        .limit(limit)
                        .offset(offset)
                    ).all()
                )
                machine_map = {
                    m.id: m.name for m in session.scalars(select(Machine)).all()
                }
        except HTTPException:
            raise
        except SQLAlchemyError as exc:
            LOGGER.warning("get_batch_detail_db_failed")
            raise ServiceUnavailableError("Database is temporarily unavailable.") from exc

        derived_list = _derived_from_rows(rows)
        items = [
            _batch_row_to_response(
                row,
                machine_name=machine_map.get(row.machine_id)
                if row.machine_id is not None
                else None,
                model_version=model_ver,
                derived_features=derived,
            )
            for row, derived in zip(rows, derived_list)
        ]
        summary_obj = _batch_to_summary(
            batch,
            model_version=model_ver,
            band_counts=RiskBandCounts(**band_map),
        )
        return BatchDetailResponse(
            batch=summary_obj,
            total_rows_matching=total_matching,
            limit=limit,
            offset=offset,
            items=items,
        )

    @app.get(
        "/api/v1/batches/{batch_id}/export.csv",
        summary="Export batch predictions as CSV",
        description="Download all scored rows of caller's batch as CSV with formula-injection protection.",
        tags=["Batches"],
    )
    def export_batch_csv(
        request: Request,
        batch_id: uuid.UUID,
        current_user: Annotated[User, Depends(require_current_user)],
    ) -> Response:
        """Export all scored rows for an owned batch with CSV-injection quoting."""
        _ = request
        engine, session_factory = _require_db_session_factory(app)
        try:
            connect_with_retry(engine, max_attempts=cfg.db_retry_attempts)
            with session_factory() as session:
                batch = session.scalar(
                    select(Batch).where(Batch.id == batch_id, Batch.user_id == current_user.id)
                )
                if batch is None:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail="Batch not found.",
                    )
                model_ver = (
                    session.scalar(
                        select(ModelVersion.version).where(ModelVersion.id == batch.model_version_id)
                    )
                    or ""
                )
                rows = list(
                    session.scalars(
                        select(Prediction)
                        .where(
                            Prediction.batch_id == batch.id,
                            Prediction.user_id == current_user.id,
                        )
                        .order_by(Prediction.row_number.asc())
                    ).all()
                )
                machine_map = {
                    m.id: m.name for m in session.scalars(select(Machine)).all()
                }
        except HTTPException:
            raise
        except SQLAlchemyError as exc:
            LOGGER.warning("export_batch_db_failed")
            raise ServiceUnavailableError("Database is temporarily unavailable.") from exc

        csv_text = build_export_csv(
            [
                (
                    row,
                    machine_map.get(row.machine_id) if row.machine_id is not None else None,
                    model_ver,
                )
                for row in rows
            ]
        )
        stem = batch.filename[:-4] if batch.filename.lower().endswith(".csv") else batch.filename
        safe_download_name = sanitize_filename(f"{stem}_results.csv", default="batch_results.csv")
        return Response(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{safe_download_name}"'},
        )

    @app.delete(
        "/api/v1/batches/{batch_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        summary="Delete batch",
        description="Delete caller's batch and cascade delete its child prediction rows (404 if missing or unowned).",
        tags=["Batches"],
    )
    def delete_batch(
        request: Request,
        batch_id: uuid.UUID,
        current_user: Annotated[User, Depends(require_current_user)],
    ) -> Response:
        """Delete an owned batch and cascade delete child predictions."""
        _ = request
        engine, session_factory = _require_db_session_factory(app)
        try:
            connect_with_retry(engine, max_attempts=cfg.db_retry_attempts)
            with session_factory() as session:
                batch = session.scalar(
                    select(Batch).where(Batch.id == batch_id, Batch.user_id == current_user.id)
                )
                if batch is None:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail="Batch not found.",
                    )
                session.delete(batch)
                session.commit()
        except HTTPException:
            raise
        except SQLAlchemyError as exc:
            LOGGER.warning("delete_batch_db_failed")
            raise ServiceUnavailableError("Database is temporarily unavailable.") from exc
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @app.get(
        "/api/v1/dashboard/summary",
        response_model=DashboardSummaryResponse,
        summary="Per-user dashboard aggregates",
        description=(
            "Aggregate caller's prediction KPIs, daily UTC series, probability histogram, "
            "alerts by machine, and top-risk runs strictly in Postgres SQL."
        ),
        tags=["Dashboard"],
    )
    def get_dashboard_summary(
        request: Request,
        current_user: Annotated[User, Depends(require_current_user)],
        days: Annotated[int, Query(ge=1, le=MAX_DASHBOARD_DAYS)] = DEFAULT_DASHBOARD_DAYS,
    ) -> DashboardSummaryResponse:
        """Return SQL-aggregated dashboard summary strictly scoped to the signed-in user."""
        _ = request
        summary_obj: ModelSummary | None = getattr(app.state, "model_summary", None)
        predictor_obj: Predictor | None = getattr(app.state, "predictor", None)
        if summary_obj is not None:
            threshold = float(summary_obj.threshold)
        elif predictor_obj is not None:
            threshold = float(predictor_obj.threshold)
        else:
            _sync_artifacts_to_state(app, cfg)
            loaded_summary: ModelSummary | None = getattr(app.state, "model_summary", None)
            if loaded_summary is None:
                raise ServiceUnavailableError(
                    getattr(app.state, "model_error", None) or "Model manifest is unavailable."
                )
            threshold = float(loaded_summary.threshold)

        engine, session_factory = _require_db_session_factory(app)
        try:
            connect_with_retry(engine, max_attempts=cfg.db_retry_attempts)
            with session_factory() as session:
                return build_dashboard_summary(
                    session,
                    user_id=current_user.id,
                    days=days,
                    threshold=threshold,
                )
        except SQLAlchemyError as exc:
            LOGGER.warning("dashboard_summary_db_failed")
            raise ServiceUnavailableError("Database is temporarily unavailable.") from exc

    @app.get(
        "/api/v1/monitoring/summary",
        response_model=MonitoringSummaryResponse,
        summary="Per-user drift & monitoring summary",
        description=(
            "Aggregate caller's recent input bin proportions and prediction distribution in SQL "
            "against frozen train/validation reference stats (requires >= 30 runs for PSI verdicts)."
        ),
        tags=["Monitoring"],
    )
    def get_monitoring_summary(
        request: Request,
        current_user: Annotated[User, Depends(require_current_user)],
        days: Annotated[int, Query(ge=1, le=MAX_DASHBOARD_DAYS)] = DEFAULT_DASHBOARD_DAYS,
    ) -> MonitoringSummaryResponse:
        """Return SQL-aggregated PSI input/prediction drift summary scoped strictly to caller."""
        _ = request
        reference_stats: dict[str, Any] | None = getattr(app.state, "reference_stats", None)
        summary_obj: ModelSummary | None = getattr(app.state, "model_summary", None)
        if reference_stats is None or summary_obj is None:
            _sync_artifacts_to_state(app, cfg)
            reference_stats = getattr(app.state, "reference_stats", None)
            summary_obj = getattr(app.state, "model_summary", None)
        if reference_stats is None or summary_obj is None:
            raise ServiceUnavailableError(
                getattr(app.state, "model_error", None) or "Reference statistics are unavailable."
            )

        engine, session_factory = _require_db_session_factory(app)
        try:
            connect_with_retry(engine, max_attempts=cfg.db_retry_attempts)
            with session_factory() as session:
                return build_monitoring_summary(
                    session,
                    user_id=current_user.id,
                    days=days,
                    reference_stats=reference_stats,
                    model_version=summary_obj.model_version,
                )
        except SQLAlchemyError as exc:
            LOGGER.warning("monitoring_summary_db_failed")
            raise ServiceUnavailableError("Database is temporarily unavailable.") from exc

    return app

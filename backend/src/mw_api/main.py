"""FastAPI application factory, lifecycle management, and API v1 endpoints."""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address
from sqlalchemy import Engine, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker
from starlette.exceptions import HTTPException as StarletteHTTPException

from mw_api.config import Settings
from mw_api.db import connect_with_retry, create_db_engine, create_session_factory
from mw_api.logging_config import configure_logging, request_id_ctx
from mw_api.models import Machine, ModelVersion, Prediction
from mw_api.schemas import (
    ErrorBody,
    ErrorResponse,
    MachineListResponse,
    MachineResponse,
    MetricWithCI,
    ModelMetadataResponse,
    ModelSummary,
    PredictionPageResponse,
    PredictionResponse,
    PredictRequest,
    SimulateResponse,
    ValidationThresholdEntry,
)
from mw_ml.features import build_model_input_frame
from mw_ml.inference import IntegrityError as ModelIntegrityError
from mw_ml.inference import Predictor, _compute_sha256
from mw_ml.schema import DerivedFeatures, RunInput

LOGGER = logging.getLogger("mw_api.http")

MODEL_CAVEAT_TEXT = (
    "Evaluated once on the locked synthetic AI4I 2020 test split (2,000 rows, 39 failures in test). "
    "Strong discrimination reflects recovery of synthetic data-generating rules; stochastic tool-wear "
    "and unflagged random failures remain hard to predict from instantaneous telemetry, and real-world "
    "plant generalization is not guaranteed without site-specific validation."
)


class ServiceUnavailableError(RuntimeError):
    """Raised when DB or model readiness dependency is unavailable."""


def _error_response(
    *,
    status_code: int,
    code: str,
    message: str,
    details: Any | None = None,
) -> JSONResponse:
    body = ErrorResponse(
        error=ErrorBody(
            code=code,
            message=message,
            request_id=request_id_ctx.get("-"),
            details=details,
        )
    )
    return JSONResponse(status_code=status_code, content=body.model_dump(exclude_none=True))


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


def _load_manifest_and_predictor(
    settings: Settings,
) -> tuple[dict[str, Any] | None, ModelSummary | None, Predictor | None, str | None]:
    if not settings.manifest_path.exists():
        return None, None, None, f"Model manifest not found at '{settings.manifest_path}'."
    manifest = json.loads(settings.manifest_path.read_text(encoding="utf-8"))
    summary = parse_model_summary(manifest)
    try:
        predictor = Predictor.load(
            settings.model_path,
            manifest_path=settings.manifest_path,
            verify=True,
        )
        return manifest, summary, predictor, None
    except (FileNotFoundError, ModelIntegrityError, RuntimeError, ValueError) as exc:
        return manifest, summary, None, str(exc)


def _require_db_session_factory(app: FastAPI) -> tuple[Engine, sessionmaker[Session]]:
    engine: Engine | None = getattr(app.state, "engine", None)
    session_factory: sessionmaker[Session] | None = getattr(app.state, "session_factory", None)
    if engine is None or session_factory is None:
        raise ServiceUnavailableError("Database connection is not configured.")
    return engine, session_factory


def _verify_model_integrity_on_disk(app: FastAPI) -> Predictor:
    settings: Settings = app.state.settings
    predictor: Predictor | None = getattr(app.state, "predictor", None)
    manifest: dict[str, Any] | None = getattr(app.state, "manifest", None)
    if predictor is None or manifest is None:
        manifest, summary, predictor, err = _load_manifest_and_predictor(settings)
        app.state.manifest = manifest
        app.state.model_summary = summary
        app.state.predictor = predictor
        app.state.model_error = err
        if predictor is None or manifest is None:
            raise ServiceUnavailableError(err or "Model artifact could not be loaded.")

    if not settings.model_path.exists():
        raise ServiceUnavailableError("Model artifact file is missing.")
    expected_sha = str(manifest.get("sha256", ""))
    actual_sha = _compute_sha256(settings.model_path)
    if actual_sha != expected_sha:
        raise ServiceUnavailableError("Model artifact integrity check failed.")
    return predictor


def _derived_from_row(row: Prediction) -> DerivedFeatures:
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
        ]
    )
    phys = build_model_input_frame(raw_df, feature_set="PHYSICS")
    return DerivedFeatures(
        power_w=float(phys.iloc[0]["power_w"]),
        temp_diff_k=float(phys.iloc[0]["temp_diff_k"]),
        wear_x_torque=float(phys.iloc[0]["wear_x_torque"]),
    )


def _prediction_to_response(
    row: Prediction,
    *,
    model_version: str | None = None,
    derived_features: DerivedFeatures | None = None,
) -> PredictionResponse:
    return PredictionResponse(
        id=row.id,
        created_at=row.created_at,
        model_version_id=row.model_version_id,
        model_version=model_version,
        machine_id=row.machine_id,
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
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the MachineWatch FastAPI application."""
    cfg = settings or Settings()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        if app_instance.state.predictor is None:
            manifest, summary, predictor, err = _load_manifest_and_predictor(cfg)
            app_instance.state.manifest = manifest
            app_instance.state.model_summary = summary
            app_instance.state.predictor = predictor
            app_instance.state.model_error = err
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
    manifest, summary, predictor, model_err = _load_manifest_and_predictor(cfg)
    app.state.manifest = manifest
    app.state.model_summary = summary
    app.state.predictor = predictor
    app.state.model_error = model_err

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
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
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

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        _request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        code_map = {
            404: "not_found",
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

    @app.get(
        "/api/v1/model",
        response_model=ModelMetadataResponse,
        summary="Active model metadata",
        description="Return loaded model version, operating thresholds, locked test metrics with CIs, and caveat.",
        tags=["Model"],
    )
    def get_model_metadata(request: Request) -> ModelMetadataResponse:
        """Return manifest model metadata, thresholds, test metrics, and synthetic-data caveat."""
        _ = request
        manifest_obj: dict[str, Any] | None = getattr(app.state, "manifest", None)
        summary_obj: ModelSummary | None = getattr(app.state, "model_summary", None)
        if manifest_obj is None or summary_obj is None:
            manifest_obj, summary_obj, predictor_obj, err = _load_manifest_and_predictor(cfg)
            app.state.manifest = manifest_obj
            app.state.model_summary = summary_obj
            app.state.predictor = predictor_obj
            app.state.model_error = err
        if manifest_obj is None or summary_obj is None:
            raise ServiceUnavailableError(
                app.state.model_error or "Model manifest is unavailable."
            )
        return ModelMetadataResponse(
            version=str(manifest_obj["model_version"]),
            feature_set=str(manifest_obj["feature_set"]),
            thresholds=dict(manifest_obj["thresholds"]),
            calibration_decision=dict(manifest_obj["calibration_decision"]),
            headline_test_metrics=dict(manifest_obj["test_metrics"]),
            caveat=MODEL_CAVEAT_TEXT,
            summary=summary_obj,
        )

    @app.post(
        "/api/v1/predict",
        response_model=PredictionResponse,
        summary="Run single prediction",
        description="Validate sensor telemetry, score failure probability using the startup-loaded model, and persist to Postgres.",
        tags=["Predictions"],
    )
    @limiter.limit(cfg.predict_rate_limit)
    def predict(request: Request, payload: PredictRequest) -> PredictionResponse:
        """Score one telemetry run, persist prediction to Postgres, and return result."""
        _ = request
        predictor_obj: Predictor | None = getattr(app.state, "predictor", None)
        if predictor_obj is None:
            predictor_obj = _verify_model_integrity_on_disk(app)

        engine, session_factory = _require_db_session_factory(app)
        run_input = payload.to_run_input()
        pred = predictor_obj.predict_one(run_input)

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
                session.commit()
                session.refresh(record)
                return _prediction_to_response(
                    record,
                    model_version=active_model.version,
                    derived_features=pred.derived_features,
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
        pred = predictor_obj.predict_one(payload)
        return SimulateResponse(
            failure_probability=pred.failure_probability,
            alert=pred.alert,
            risk_band=pred.risk_band,
            threshold_used=pred.threshold_used,
            model_version=pred.model_version,
            warnings=pred.warnings,
            derived_features=pred.derived_features,
        )

    @app.get(
        "/api/v1/predictions",
        response_model=PredictionPageResponse,
        summary="List stored predictions",
        description="Paginated prediction history ordered newest-first with alert, risk_band, machine_id, and date filters.",
        tags=["Predictions"],
    )
    def list_predictions(
        request: Request,
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
        alert: bool | None = None,
        risk_band: Literal["low", "medium", "high"] | None = None,
        machine_id: Annotated[int | None, Query(ge=1)] = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> PredictionPageResponse:
        """Query stored predictions with limit/offset pagination and optional filters."""
        _ = request
        engine, session_factory = _require_db_session_factory(app)

        filters = []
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

    return app

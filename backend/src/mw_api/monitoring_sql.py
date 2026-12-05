"""SQL-aggregated input & prediction drift summary against train/val reference artifacts."""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime, time, timedelta
from typing import Any

from sqlalchemy import and_, case, func, select
from sqlalchemy.orm import Session

from mw_api.models import Prediction
from mw_api.schemas import (
    MonitoringAlertRateComparison,
    MonitoringDailyMeanPoint,
    MonitoringFeatureDrift,
    MonitoringHistogramBin,
    MonitoringSummaryResponse,
)
from mw_ml.monitoring import PSI_THRESHOLDS_NOTE, classify_psi_status, compute_psi

MIN_MONITORING_SAMPLES = 30
_RAW_FEATURE_ORDER = (
    "type",
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
)
_FEATURE_COLUMN_ATTRS = {
    "air_temperature_k": Prediction.air_temperature_k,
    "process_temperature_k": Prediction.process_temperature_k,
    "rotational_speed_rpm": Prediction.rotational_speed_rpm,
    "torque_nm": Prediction.torque_nm,
    "tool_wear_min": Prediction.tool_wear_min,
}


def build_monitoring_summary(
    session: Session,
    *,
    user_id: uuid.UUID,
    days: int,
    reference_stats: dict[str, Any],
    model_version: str,
    now_utc: datetime | None = None,
) -> MonitoringSummaryResponse:
    """Aggregate caller's recent runs in SQL and compare against frozen train/val reference stats."""
    reference_now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    today_utc = reference_now.date()
    start_day = today_utc - timedelta(days=days - 1)
    current_start = datetime.combine(start_day, time.min, tzinfo=UTC)

    train_inputs: dict[str, Any] = reference_stats["train_input_distributions"]
    val_ref: dict[str, Any] = reference_stats["validation_prediction_distribution"]

    # Build one SQL aggregate query counting all feature bins + probability bins simultaneously.
    select_cols: list[Any] = [
        func.count().label("run_count"),
        func.coalesce(func.sum(case((Prediction.alert.is_(True), 1), else_=0)), 0).label(
            "recent_alerts"
        ),
    ]

    type_spec = train_inputs["type"]
    for cat_idx, cat_val in enumerate(type_spec["categories"]):
        select_cols.append(
            func.coalesce(func.sum(case((Prediction.type == cat_val, 1), else_=0)), 0).label(
                f"type_{cat_idx}"
            )
        )

    for feat_key in _RAW_FEATURE_ORDER[1:]:
        col_expr = _FEATURE_COLUMN_ATTRS[feat_key]
        edges: list[float] = [float(x) for x in train_inputs[feat_key]["interior_edges"]]
        n_bins = len(edges) + 1
        for bin_idx in range(n_bins):
            if n_bins == 1:
                cond = col_expr.is_not(None)
            elif bin_idx == 0:
                cond = col_expr < edges[0]
            elif bin_idx == n_bins - 1:
                cond = col_expr >= edges[-1]
            else:
                cond = and_(col_expr >= edges[bin_idx - 1], col_expr < edges[bin_idx])
            select_cols.append(
                func.coalesce(func.sum(case((cond, 1), else_=0)), 0).label(
                    f"{feat_key}_{bin_idx}"
                )
            )

    for prob_idx in range(10):
        low_b = prob_idx / 10.0
        high_b = (prob_idx + 1) / 10.0
        if prob_idx == 9:
            p_cond = Prediction.failure_probability >= 0.9
        else:
            p_cond = and_(
                Prediction.failure_probability >= low_b,
                Prediction.failure_probability < high_b,
            )
        select_cols.append(
            func.coalesce(func.sum(case((p_cond, 1), else_=0)), 0).label(f"prob_{prob_idx}")
        )

    agg_row = session.execute(
        select(*select_cols).where(
            Prediction.user_id == user_id,
            Prediction.created_at >= current_start,
        )
    ).mappings().one()

    run_count = int(agg_row["run_count"] or 0)
    recent_alerts = int(agg_row["recent_alerts"] or 0)
    insufficient_data = run_count < MIN_MONITORING_SAMPLES

    features_out: list[MonitoringFeatureDrift] = []
    for feat_key in _RAW_FEATURE_ORDER:
        spec = train_inputs[feat_key]
        train_props = [float(p) for p in spec["train_proportions"]]
        if feat_key == "type":
            counts = [int(agg_row[f"type_{idx}"] or 0) for idx in range(len(spec["categories"]))]
        else:
            n_bins = len(spec["bin_labels"])
            counts = [int(agg_row[f"{feat_key}_{idx}"] or 0) for idx in range(n_bins)]

        recent_props = [cnt / run_count for cnt in counts] if run_count > 0 else [0.0] * len(counts)
        if insufficient_data:
            psi_val = None
            status_val = None
        else:
            psi_val = compute_psi(train_props, recent_props)
            status_val = classify_psi_status(psi_val)

        features_out.append(
            MonitoringFeatureDrift(
                feature=feat_key,
                label=str(spec["label"]),
                kind=spec["kind"],
                bin_labels=[str(lbl) for lbl in spec["bin_labels"]],
                train_proportions=train_props,
                recent_proportions=recent_props,
                recent_counts=counts,
                psi=psi_val,
                status=status_val,
            )
        )

    val_hist_bins = val_ref["probability_histogram"]
    pred_dist_out: list[MonitoringHistogramBin] = []
    for prob_idx, ref_bin in enumerate(val_hist_bins):
        cnt = int(agg_row[f"prob_{prob_idx}"] or 0)
        pred_dist_out.append(
            MonitoringHistogramBin(
                bin_start=float(ref_bin["bin_start"]),
                bin_end=float(ref_bin["bin_end"]),
                label=str(ref_bin["label"]),
                recent_count=cnt,
                recent_proportion=(cnt / run_count) if run_count > 0 else 0.0,
                validation_proportion=float(ref_bin["proportion"]),
            )
        )

    recent_alert_rate = (recent_alerts / run_count) if run_count > 0 else 0.0
    val_alert_rate = float(val_ref["alert_rate"])
    alert_rate_out = MonitoringAlertRateComparison(
        recent_alerts=recent_alerts,
        recent_alert_rate=recent_alert_rate,
        validation_alert_rate=val_alert_rate,
        difference=recent_alert_rate - val_alert_rate,
    )

    # Second query: UTC daily mean_probability series zero-filled for missing days.
    utc_day_expr = func.date(func.timezone("UTC", Prediction.created_at))
    daily_rows = session.execute(
        select(
            utc_day_expr.label("utc_day"),
            func.count().label("runs"),
            func.coalesce(func.avg(Prediction.failure_probability), 0.0).label("mean_probability"),
        )
        .where(Prediction.user_id == user_id, Prediction.created_at >= current_start)
        .group_by(utc_day_expr)
        .order_by(utc_day_expr.asc())
    ).all()

    daily_map: dict[date, tuple[int, float]] = {}
    for row in daily_rows:
        day_key = (
            row.utc_day if isinstance(row.utc_day, date) else date.fromisoformat(str(row.utc_day))
        )
        daily_map[day_key] = (int(row.runs or 0), float(row.mean_probability or 0.0))

    daily_series: list[MonitoringDailyMeanPoint] = []
    for offset in range(days):
        day_val = start_day + timedelta(days=offset)
        runs_cnt, mean_prob = daily_map.get(day_val, (0, 0.0))
        daily_series.append(
            MonitoringDailyMeanPoint(
                date=day_val.isoformat(),
                runs=runs_cnt,
                mean_probability=mean_prob,
            )
        )

    return MonitoringSummaryResponse(
        run_count=run_count,
        insufficient_data=insufficient_data,
        min_samples_required=MIN_MONITORING_SAMPLES,
        insufficient_data_reason=(
            f"Not enough runs for drift statistics (need {MIN_MONITORING_SAMPLES})."
            if insufficient_data
            else None
        ),
        period_days=days,
        timezone="UTC",
        psi_thresholds_note=PSI_THRESHOLDS_NOTE,
        features=features_out,
        prediction_distribution=pred_dist_out,
        alert_rate=alert_rate_out,
        daily_mean_probability=daily_series,
        generated_at=reference_now,
        model_version=model_version,
    )

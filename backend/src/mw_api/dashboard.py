"""SQL aggregation queries for the per-user monitoring dashboard summary."""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime, time, timedelta

from sqlalchemy import Integer, String, and_, case, func, literal, select, union_all
from sqlalchemy.orm import Session

from mw_api.models import Machine, Prediction
from mw_api.schemas import (
    DashboardDailyPoint,
    DashboardHistogramBin,
    DashboardKpis,
    DashboardMachineAlertCount,
    DashboardSummaryResponse,
    DashboardTopRiskItem,
    RiskBandCounts,
)

DEFAULT_DASHBOARD_DAYS = 30
MAX_DASHBOARD_DAYS = 90
TOP_MACHINE_ALERT_LIMIT = 8
TOP_RISK_RUNS_LIMIT = 10


def build_dashboard_summary(
    session: Session,
    *,
    user_id: uuid.UUID,
    days: int,
    threshold: float,
    now_utc: datetime | None = None,
) -> DashboardSummaryResponse:
    """Aggregate caller-owned predictions in Postgres using fixed O(1) SQL queries."""
    reference_now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    today_utc = reference_now.date()
    start_day = today_utc - timedelta(days=days - 1)
    current_start = datetime.combine(start_day, time.min, tzinfo=UTC)
    previous_start = current_start - timedelta(days=days)

    # 1. Single aggregate query for all-time, current-period, previous-period KPIs + risk bands.
    kpi_row = session.execute(
        select(
            func.count().label("total_runs"),
            func.coalesce(func.sum(case((Prediction.alert.is_(True), 1), else_=0)), 0).label(
                "alerts"
            ),
            func.coalesce(
                func.sum(case((Prediction.created_at >= current_start, 1), else_=0)), 0
            ).label("runs_in_period"),
            func.coalesce(
                func.sum(
                    case(
                        (and_(Prediction.created_at >= current_start, Prediction.alert.is_(True)), 1),
                        else_=0,
                    )
                ),
                0,
            ).label("alerts_in_period"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            and_(
                                Prediction.created_at >= previous_start,
                                Prediction.created_at < current_start,
                            ),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("previous_period_runs"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            and_(
                                Prediction.created_at >= previous_start,
                                Prediction.created_at < current_start,
                                Prediction.alert.is_(True),
                            ),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("previous_period_alerts"),
            func.coalesce(
                func.sum(
                    case(
                        (and_(Prediction.created_at >= current_start, Prediction.risk_band == "low"), 1),
                        else_=0,
                    )
                ),
                0,
            ).label("band_low"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            and_(
                                Prediction.created_at >= current_start,
                                Prediction.risk_band == "medium",
                            ),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("band_medium"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            and_(
                                Prediction.created_at >= current_start,
                                Prediction.risk_band == "high",
                            ),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("band_high"),
        ).where(Prediction.user_id == user_id)
    ).one()

    total_runs = int(kpi_row.total_runs or 0)
    alerts = int(kpi_row.alerts or 0)
    alert_rate = (alerts / total_runs) if total_runs > 0 else 0.0
    kpis = DashboardKpis(
        total_runs=total_runs,
        alerts=alerts,
        alert_rate=alert_rate,
        runs_in_period=int(kpi_row.runs_in_period or 0),
        alerts_in_period=int(kpi_row.alerts_in_period or 0),
        previous_period_runs=int(kpi_row.previous_period_runs or 0),
        previous_period_alerts=int(kpi_row.previous_period_alerts or 0),
    )
    risk_band_counts = RiskBandCounts(
        low=int(kpi_row.band_low or 0),
        medium=int(kpi_row.band_medium or 0),
        high=int(kpi_row.band_high or 0),
    )

    # 2. Daily UTC series (grouped in SQL, zero-filled across all calendar days in the window).
    utc_day_expr = func.date(func.timezone("UTC", Prediction.created_at))
    daily_rows = session.execute(
        select(
            utc_day_expr.label("utc_day"),
            func.count().label("runs"),
            func.coalesce(func.sum(case((Prediction.alert.is_(True), 1), else_=0)), 0).label(
                "alerts"
            ),
            func.coalesce(func.avg(Prediction.failure_probability), 0.0).label("mean_probability"),
        )
        .where(Prediction.user_id == user_id, Prediction.created_at >= current_start)
        .group_by(utc_day_expr)
        .order_by(utc_day_expr.asc())
    ).all()

    daily_map: dict[date, tuple[int, int, float]] = {}
    for row in daily_rows:
        day_key = (
            row.utc_day if isinstance(row.utc_day, date) else date.fromisoformat(str(row.utc_day))
        )
        daily_map[day_key] = (
            int(row.runs or 0),
            int(row.alerts or 0),
            float(row.mean_probability or 0.0),
        )

    daily_series: list[DashboardDailyPoint] = []
    for day_offset in range(days):
        day_val = start_day + timedelta(days=day_offset)
        runs_cnt, alerts_cnt, mean_prob = daily_map.get(day_val, (0, 0, 0.0))
        daily_series.append(
            DashboardDailyPoint(
                date=day_val.isoformat(),
                runs=runs_cnt,
                alerts=alerts_cnt,
                mean_probability=mean_prob,
            )
        )

    # 3. Probability histogram across 10 fixed bins over [0, 1].
    raw_bin = func.cast(func.floor(Prediction.failure_probability * 10.0), Integer)
    bin_idx_expr = func.least(9, func.greatest(0, raw_bin))
    hist_rows = session.execute(
        select(
            bin_idx_expr.label("bin_idx"),
            func.count().label("bin_count"),
        )
        .where(Prediction.user_id == user_id, Prediction.created_at >= current_start)
        .group_by(bin_idx_expr)
    ).all()
    hist_map = {int(row.bin_idx): int(row.bin_count or 0) for row in hist_rows}
    probability_histogram = [
        DashboardHistogramBin(
            bin_start=i / 10.0,
            bin_end=(i + 1) / 10.0,
            label=f"{i * 10}-{(i + 1) * 10}%",
            count=hist_map.get(i, 0),
        )
        for i in range(10)
    ]

    # 4. Alerts by machine in period (top 8 named machines + Unassigned in a single UNION ALL query).
    named_alerts_subq = (
        select(
            Machine.id.label("machine_id"),
            Machine.name.label("machine_name"),
            func.count().label("alerts"),
        )
        .select_from(Prediction)
        .join(Machine, Prediction.machine_id == Machine.id)
        .where(
            Prediction.user_id == user_id,
            Prediction.created_at >= current_start,
            Prediction.alert.is_(True),
        )
        .group_by(Machine.id, Machine.name)
        .order_by(func.count().desc(), Machine.name.asc())
        .limit(TOP_MACHINE_ALERT_LIMIT)
        .subquery()
    )
    unassigned_alerts_subq = (
        select(
            literal(None, Integer).label("machine_id"),
            literal("Unassigned", String).label("machine_name"),
            func.count().label("alerts"),
        )
        .select_from(Prediction)
        .where(
            Prediction.user_id == user_id,
            Prediction.created_at >= current_start,
            Prediction.alert.is_(True),
            Prediction.machine_id.is_(None),
        )
        .having(func.count() > 0)
        .subquery()
    )
    machine_alert_rows = session.execute(
        union_all(select(named_alerts_subq), select(unassigned_alerts_subq))
    ).all()
    alerts_by_machine = sorted(
        [
            DashboardMachineAlertCount(
                machine_id=int(row.machine_id) if row.machine_id is not None else None,
                machine_name=str(row.machine_name),
                alerts=int(row.alerts or 0),
            )
            for row in machine_alert_rows
        ],
        key=lambda item: (-item.alerts, item.machine_id is None, item.machine_name),
    )

    # 5. Top 10 highest-probability runs in period.
    top_risk_rows = session.execute(
        select(
            Prediction.id,
            Prediction.created_at,
            Prediction.machine_id,
            Machine.name.label("machine_name"),
            Prediction.batch_id,
            Prediction.failure_probability,
            Prediction.risk_band,
            Prediction.alert,
        )
        .outerjoin(Machine, Prediction.machine_id == Machine.id)
        .where(Prediction.user_id == user_id, Prediction.created_at >= current_start)
        .order_by(Prediction.failure_probability.desc(), Prediction.created_at.desc())
        .limit(TOP_RISK_RUNS_LIMIT)
    ).all()
    top_risk = [
        DashboardTopRiskItem(
            id=row.id,
            created_at=row.created_at,
            machine_id=int(row.machine_id) if row.machine_id is not None else None,
            machine_name=str(row.machine_name) if row.machine_name else "Unassigned",
            failure_probability=float(row.failure_probability),
            risk_band=row.risk_band,  # type: ignore[arg-type]
            alert=bool(row.alert),
            source="batch" if row.batch_id is not None else "single",
            batch_id=row.batch_id,
        )
        for row in top_risk_rows
    ]

    return DashboardSummaryResponse(
        kpis=kpis,
        risk_band_counts=risk_band_counts,
        daily_series=daily_series,
        probability_histogram=probability_histogram,
        alerts_by_machine=alerts_by_machine,
        top_risk=top_risk,
        generated_at=reference_now,
        period_days=days,
        timezone="UTC",
        threshold=float(threshold),
    )

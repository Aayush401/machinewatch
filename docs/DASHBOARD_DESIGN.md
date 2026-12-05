# Dashboard Design (`GET /api/v1/dashboard/summary` & `/dashboard`)

## Goals
1. Provide authenticated operators with a single-view summary of their saved telemetry runs and alerts (`7`, `30`, or `90` UTC calendar days) without pulling raw prediction rows into the browser.
2. Execute all aggregations strictly in Postgres SQL (`O(1)` query count) using the existing composite index `ix_predictions_user_created_desc (user_id, created_at DESC)`.
3. Keep the frontend bundle lean (zero charting libraries, lazy-loaded route chunk) while meeting accessibility requirements (`role="img"`, keyboard focus, touch targets, non-colour visual encoding, `View as table` toggle, reduced-motion respect).

## Why No Charting Library
- Dedicated React charting libraries (e.g., Recharts, Chart.js, ECharts) add tens to hundreds of kilobytes of gzipped JavaScript, extra dependency maintenance, and custom theming shims.
- Writing five small typed SVG primitives (`BarChart`, `LineChart`, `Histogram`, `DonutOrStackedBar`, `Sparkline`) around a shared `ChartCard` wrapper added only `7.80 kB` gzip (`27.90 kB` raw) in its own lazy Vite route chunk (`DashboardPage`), keeping total frontend JS at `165.83 kB` gzip (`< 200 kB` budget) and CSS at `5.54 kB` gzip (`< 25 kB` budget).
- All SVG elements bind directly to CSS custom properties in `frontend/src/styles/tokens.css`, switching seamlessly between light and dark themes with zero JavaScript re-theming hooks.

## Accessibility & Non-Colour Encoding
- **Semantic roles & summaries**: Every chart `<svg>` declares `role="img"` and a descriptive `aria-label` summarizing total counts and bounds.
- **Interactive focus & touch tooltip**: Each bar, line day-slice, histogram bucket, sparkline point, and risk-band segment is keyboard-focusable (`tabIndex={0}` with `focus-visible` outlines) and updates a shared `aria-live="polite"` readout on hover, keyboard focus, or tap/click (avoiding clipped SVG hover overlays on narrow viewports).
- **Never colour alone**:
  - KPI period deltas combine explicit signed numeric text (`+12`, `-3`, `0`) with directional arrow/minus icons.
  - Risk-band stacked bars, histogram threshold buckets, and machine alert bars apply SVG `<pattern>` hatches/cross-hatches alongside direct value labels and text legends.
  - The daily series distinguishes runs (solid line + circle markers) from alerts (dashed line + diamond markers).
- **View as table toggle**: Every chart (including KPI sparklines) wraps `<ChartCard>` with a `"View as table"` button (`aria-pressed`) that swaps the SVG for a real semantic `<table>` (`<caption>`, `<th scope="col">`) over the exact same formatted dataset.
- **Locale & reduced motion**: Counts and percentages use `Intl.NumberFormat`; date ticks use `Intl.DateTimeFormat(..., { timeZone: 'UTC' })` with explicit UTC captions; CSS-only entrance animations disable cleanly under `@media (prefers-reduced-motion: reduce)`.

## SQL Aggregation Notes (`backend/src/mw_api/dashboard.py`)
`build_dashboard_summary` executes a fixed **5 SQL statements** (plus auth + `connect_with_retry`) regardless of how many rows belong to the caller:
1. **KPIs & risk-band counts**: Single `SELECT` with `CASE WHEN` sums for all-time (`total_runs`, `alerts`), active UTC window (`runs_in_period`, `alerts_in_period`, `low`/`medium`/`high`), and prior UTC window (`previous_period_runs`, `previous_period_alerts`).
2. **Daily UTC series**: `GROUP BY date(timezone('UTC', created_at))` over `created_at >= current_start`, followed by filling missing calendar days (`<= 90` days) with `0` runs, `0` alerts, and `0.0` mean probability.
3. **Probability histogram**: 10 fixed buckets computed in SQL via `LEAST(9, GREATEST(0, CAST(FLOOR(failure_probability * 10.0) AS INTEGER)))` so `1.0` lands in `[0.9, 1.0]`.
4. **Alerts by machine**: `UNION ALL` combining the top `8` named machines (filtered `alert IS TRUE`, ordered by alert count desc then name asc) and an `"Unassigned"` (`machine_id IS NULL`) aggregate row when present.
5. **Top 10 risk rows**: `LEFT OUTER JOIN machines`, `ORDER BY failure_probability DESC, created_at DESC LIMIT 10`, tagging `source` as `"batch"` or `"single"`.

`GET /api/v1/dashboard/summary?days=30` validates `1 <= days <= 90` (`422` otherwise), requires Bearer JWT auth (`401`), isolates rows strictly by `user_id`, and returns HTTP `200` with zeroed metrics and empty lists for accounts with no runs (never `404`).

## Known Limits
- **Scoring timestamp (`created_at`) vs telemetry time**: Both single `/predict` runs and `POST /api/v1/batches` uploads (including the browser `"Load demo data"` 200-row sample generator) stamp `created_at` with server UTC time when scored. Consequently, runs scored in one session sit on today's UTC day rather than spreading across historical dates; an explanatory banner is displayed whenever all runs in the period fall on a single UTC day.
- **Fixed window cap (`1–90` days)**: Aggregations above `90` days require pagination/export via `/history` or `/batches`.
- **Demo data button**: `"Load demo data"` generates synthetic rows in the browser (clearly labeled `"Sample data generated in your browser; not from the dataset"`) and submits through `POST /api/v1/batches`, counting toward the account's `20` batches / `10,000` predictions quota (`409` if exceeded).

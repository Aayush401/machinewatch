import { useId, useState } from 'react'

import type { DashboardDailyPoint } from '../../types/api'
import { ChartCard } from './ChartCard'
import { formatInt, formatPercent, formatUtcDayFull, formatUtcDayShort } from './chartFormat'

interface LineChartProps {
  points: DashboardDailyPoint[]
  periodDays: number
}

export function LineChart({ points, periodDays }: LineChartProps) {
  const areaGradId = useId()
  const [activeIdx, setActiveIdx] = useState<number | null>(null)

  const width = 660
  const height = 250
  const padLeft = 46
  const padRight = 18
  const padTop = 18
  const padBottom = 34
  const plotW = width - padLeft - padRight
  const plotH = height - padTop - padBottom

  const maxRuns = Math.max(1, ...points.map((p) => p.runs))
  const stepX = points.length > 1 ? plotW / (points.length - 1) : 0

  const mapped = points.map((pt, idx) => {
    const x = points.length === 1 ? padLeft + plotW / 2 : padLeft + idx * stepX
    const yRuns = padTop + plotH - (pt.runs / maxRuns) * plotH
    const yAlerts = padTop + plotH - (pt.alerts / maxRuns) * plotH
    return { x, yRuns, yAlerts, pt }
  })

  const runsLine = mapped
    .map((m, idx) => `${idx === 0 ? 'M' : 'L'} ${m.x.toFixed(1)} ${m.yRuns.toFixed(1)}`)
    .join(' ')
  const runsArea =
    mapped.length > 0
      ? `${runsLine} L ${mapped[mapped.length - 1].x.toFixed(1)} ${(padTop + plotH).toFixed(1)} L ${mapped[0].x.toFixed(1)} ${(padTop + plotH).toFixed(1)} Z`
      : ''
  const alertsLine = mapped
    .map((m, idx) => `${idx === 0 ? 'M' : 'L'} ${m.x.toFixed(1)} ${m.yAlerts.toFixed(1)}`)
    .join(' ')

  const yTicks = [0, 0.5, 1].map((frac) => ({
    val: Math.round(maxRuns * frac),
    y: padTop + plotH - frac * plotH,
  }))

  const tickIndices =
    mapped.length <= 1
      ? [0]
      : mapped.length <= 7
        ? mapped.map((_, i) => i)
        : [0, Math.floor((mapped.length - 1) / 2), mapped.length - 1]

  const totalRuns = points.reduce((s, p) => s + p.runs, 0)
  const totalAlerts = points.reduce((s, p) => s + p.alerts, 0)
  const activePoint = activeIdx !== null ? mapped[activeIdx] : undefined

  return (
    <ChartCard
      title="Runs and alerts per UTC day"
      subtitle={`Last ${periodDays} UTC calendar days`}
      caption="Grouped by UTC day when the prediction was scored (server created_at), not original telemetry timestamp. Runs scored today appear together on today's UTC day."
      tableCaption={`Daily runs and alerts across the last ${periodDays} UTC days`}
      tableHeaders={['UTC Date', 'Runs', 'Alerts', 'Mean probability']}
      tableRows={points.map((p) => [
        formatUtcDayFull(p.date),
        formatInt(p.runs),
        formatInt(p.alerts),
        formatPercent(p.mean_probability),
      ])}
    >
      <svg
        className="chart-svg"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={`Daily series over ${periodDays} UTC days: ${formatInt(totalRuns)} total runs and ${formatInt(totalAlerts)} alerts`}
      >
        <defs>
          <linearGradient id={areaGradId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="var(--accent)" stopOpacity="0.22" />
            <stop offset="100%" stopColor="var(--accent)" stopOpacity="0.02" />
          </linearGradient>
        </defs>

        {yTicks.map((t, i) => (
          <g key={i}>
            <line
              x1={padLeft}
              y1={t.y}
              x2={width - padRight}
              y2={t.y}
              stroke="var(--border)"
              strokeDasharray={i === 0 ? undefined : '3 3'}
            />
            <text x={padLeft - 8} y={t.y + 4} textAnchor="end" className="chart-axis-text mono">
              {formatInt(t.val)}
            </text>
          </g>
        ))}

        {runsArea && <path className="chart-area-anim" d={runsArea} fill={`url(#${areaGradId})`} />}
        {runsLine && (
          <path
            className="chart-line-anim"
            d={runsLine}
            fill="none"
            stroke="var(--accent)"
            strokeWidth="2.4"
            strokeLinejoin="round"
            strokeLinecap="round"
          />
        )}
        {alertsLine && (
          <path
            className="chart-line-anim"
            d={alertsLine}
            fill="none"
            stroke="var(--high-stroke)"
            strokeWidth="2.2"
            strokeDasharray="6 4"
            strokeLinejoin="round"
            strokeLinecap="round"
          />
        )}

        {tickIndices.map((idx) => {
          const item = mapped[idx]
          if (!item) {
            return null
          }
          return (
            <text
              key={item.pt.date}
              x={item.x}
              y={height - 10}
              textAnchor="middle"
              className="chart-axis-text"
            >
              {formatUtcDayShort(item.pt.date)}
            </text>
          )
        })}

        {mapped.map((m, idx) => {
          const isSelected = activeIdx === idx
          const showMarkers = points.length <= 31 || m.pt.runs > 0 || isSelected
          return (
            <g
              key={m.pt.date}
              tabIndex={0}
              className="chart-focus-target"
              aria-label={`${formatUtcDayFull(m.pt.date)}: ${formatInt(m.pt.runs)} runs, ${formatInt(m.pt.alerts)} alerts, mean probability ${formatPercent(m.pt.mean_probability)}`}
              onMouseEnter={() => setActiveIdx(idx)}
              onMouseLeave={() => setActiveIdx(null)}
              onFocus={() => setActiveIdx(idx)}
              onBlur={() => setActiveIdx(null)}
              onClick={() => setActiveIdx((prev) => (prev === idx ? null : idx))}
            >
              <rect
                x={m.x - Math.max(6, stepX / 2)}
                y={padTop}
                width={Math.max(12, stepX || 24)}
                height={plotH}
                fill="transparent"
              />
              {isSelected && (
                <line
                  x1={m.x}
                  y1={padTop}
                  x2={m.x}
                  y2={padTop + plotH}
                  stroke="var(--text-muted)"
                  strokeDasharray="2 2"
                />
              )}
              {showMarkers && (
                <>
                  <circle
                    cx={m.x}
                    cy={m.yRuns}
                    r={isSelected ? 4.5 : 3.2}
                    fill={isSelected ? 'var(--accent)' : 'var(--surface)'}
                    stroke="var(--accent)"
                    strokeWidth="2"
                  />
                  {m.pt.alerts > 0 && (
                    <polygon
                      points={`${m.x},${m.yAlerts - 4.5} ${m.x + 4.5},${m.yAlerts} ${m.x},${m.yAlerts + 4.5} ${m.x - 4.5},${m.yAlerts}`}
                      fill="var(--high-stroke)"
                      stroke="var(--surface)"
                      strokeWidth="1"
                    />
                  )}
                </>
              )}
            </g>
          )
        })}
      </svg>

      <div className="chart-legend-row">
        <span className="chart-legend-item">
          <svg width="24" height="12" viewBox="0 0 24 12" aria-hidden="true">
            <line x1="1" y1="6" x2="23" y2="6" stroke="var(--accent)" strokeWidth="2.5" />
            <circle cx="12" cy="6" r="3" fill="var(--surface)" stroke="var(--accent)" strokeWidth="1.5" />
          </svg>
          <span>Runs (solid line & circles)</span>
        </span>
        <span className="chart-legend-item">
          <svg width="24" height="12" viewBox="0 0 24 12" aria-hidden="true">
            <line
              x1="1"
              y1="6"
              x2="23"
              y2="6"
              stroke="var(--high-stroke)"
              strokeWidth="2.2"
              strokeDasharray="5 3"
            />
            <polygon points="12,2 16,6 12,10 8,6" fill="var(--high-stroke)" />
          </svg>
          <span>Alerts (dashed line & diamonds)</span>
        </span>
      </div>

      <div className="chart-tooltip-bar mono" aria-live="polite">
        {activePoint ? (
          <span>
            {formatUtcDayFull(activePoint.pt.date)} · Runs: {formatInt(activePoint.pt.runs)} ·
            Alerts: {formatInt(activePoint.pt.alerts)} · Mean p:{' '}
            {formatPercent(activePoint.pt.mean_probability)}
          </span>
        ) : (
          <span className="muted">Hover, focus, or tap a UTC day to inspect counts</span>
        )}
      </div>
    </ChartCard>
  )
}

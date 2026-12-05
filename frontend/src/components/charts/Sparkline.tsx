import { useId, useState } from 'react'

import { ChartCard } from './ChartCard'
import { formatInt, formatUtcDayShort } from './chartFormat'

export interface SparklinePoint {
  date: string
  value: number
}

interface SparklineProps {
  title: string
  points: SparklinePoint[]
  metricLabel: string
  strokeToken?: 'accent' | 'high'
}

export function Sparkline({
  title,
  points,
  metricLabel,
  strokeToken = 'accent',
}: SparklineProps) {
  const gradId = useId()
  const [activeIdx, setActiveIdx] = useState<number | null>(null)

  const width = 220
  const height = 56
  const padX = 8
  const padY = 8
  const maxVal = Math.max(1, ...points.map((p) => p.value))
  const stepX = points.length > 1 ? (width - padX * 2) / (points.length - 1) : 0

  const coords = points.map((pt, idx) => {
    const x = points.length === 1 ? width / 2 : padX + idx * stepX
    const y = height - padY - (pt.value / maxVal) * (height - padY * 2)
    return { x, y, pt }
  })

  const linePath = coords
    .map((c, idx) => `${idx === 0 ? 'M' : 'L'} ${c.x.toFixed(1)} ${c.y.toFixed(1)}`)
    .join(' ')
  const areaPath =
    coords.length > 0
      ? `${linePath} L ${coords[coords.length - 1].x.toFixed(1)} ${(height - padY).toFixed(1)} L ${coords[0].x.toFixed(1)} ${(height - padY).toFixed(1)} Z`
      : ''

  const strokeColor = strokeToken === 'high' ? 'var(--high-stroke)' : 'var(--accent)'
  const activePoint = activeIdx !== null ? coords[activeIdx] : undefined
  const totalVal = points.reduce((sum, p) => sum + p.value, 0)

  return (
    <ChartCard
      title={title}
      compact
      tableCaption={`${title} (${metricLabel}, UTC day basis)`}
      tableHeaders={['UTC Date', metricLabel]}
      tableRows={points.map((p) => [formatUtcDayShort(p.date), formatInt(p.value)])}
    >
      <div className="sparkline-wrap">
        <svg
          className="chart-svg sparkline-svg"
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label={`${title}: ${formatInt(totalVal)} ${metricLabel.toLowerCase()} across ${points.length} UTC days`}
        >
          <defs>
            <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={strokeColor} stopOpacity="0.26" />
              <stop offset="100%" stopColor={strokeColor} stopOpacity="0.02" />
            </linearGradient>
          </defs>
          {areaPath && <path className="chart-area-anim" d={areaPath} fill={`url(#${gradId})`} />}
          {linePath && (
            <path
              className="chart-line-anim"
              d={linePath}
              fill="none"
              stroke={strokeColor}
              strokeWidth="2"
              strokeLinejoin="round"
              strokeLinecap="round"
            />
          )}
          {coords.map((c, idx) => (
            <circle
              key={c.pt.date}
              cx={c.x}
              cy={c.y}
              r={activeIdx === idx ? 4.2 : 3}
              fill={activeIdx === idx ? strokeColor : 'var(--surface)'}
              stroke={strokeColor}
              strokeWidth="1.5"
              tabIndex={0}
              className="chart-focus-target"
              aria-label={`${formatUtcDayShort(c.pt.date)} UTC: ${formatInt(c.pt.value)} ${metricLabel}`}
              onMouseEnter={() => setActiveIdx(idx)}
              onMouseLeave={() => setActiveIdx(null)}
              onFocus={() => setActiveIdx(idx)}
              onBlur={() => setActiveIdx(null)}
              onClick={() => setActiveIdx((prev) => (prev === idx ? null : idx))}
            />
          ))}
        </svg>
        <div className="chart-tooltip-bar mono" aria-live="polite">
          {activePoint ? (
            <span>
              {formatUtcDayShort(activePoint.pt.date)} UTC · {formatInt(activePoint.pt.value)}{' '}
              {metricLabel}
            </span>
          ) : (
            <span className="muted">Focus or tap a point to inspect UTC day</span>
          )}
        </div>
      </div>
    </ChartCard>
  )
}

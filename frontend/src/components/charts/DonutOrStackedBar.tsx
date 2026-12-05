import { useId, useState } from 'react'

import type { RiskBandCounts } from '../../types/api'
import { ChartCard } from './ChartCard'
import { formatInt, formatPercent } from './chartFormat'

interface DonutOrStackedBarProps {
  counts: RiskBandCounts
  periodDays: number
}

export function DonutOrStackedBar({ counts, periodDays }: DonutOrStackedBarProps) {
  const medPatternId = useId()
  const highPatternId = useId()
  const [activeBand, setActiveBand] = useState<'low' | 'medium' | 'high' | null>(null)

  const total = counts.low + counts.medium + counts.high
  const segments = [
    {
      key: 'low' as const,
      label: 'Low risk',
      count: counts.low,
      ratio: total > 0 ? counts.low / total : 0,
      color: 'var(--low-stroke)',
      fill: 'var(--low-stroke)',
    },
    {
      key: 'medium' as const,
      label: 'Medium risk',
      count: counts.medium,
      ratio: total > 0 ? counts.medium / total : 0,
      color: 'var(--med-stroke)',
      fill: `url(#${medPatternId})`,
    },
    {
      key: 'high' as const,
      label: 'High risk',
      count: counts.high,
      ratio: total > 0 ? counts.high / total : 0,
      color: 'var(--high-stroke)',
      fill: `url(#${highPatternId})`,
    },
  ]

  const width = 600
  const height = 44
  let cursorX = 0
  const rects = segments.map((seg) => {
    const segW = total > 0 ? (seg.count / total) * width : 0
    const x = cursorX
    cursorX += segW
    return { ...seg, x, w: segW }
  })

  const activeSeg = segments.find((s) => s.key === activeBand)

  return (
    <ChartCard
      title="Risk-band distribution"
      subtitle={`Runs scored in the last ${periodDays} UTC days`}
      caption="Bands use distinct fill patterns plus text counts rather than colour alone."
      tableCaption={`Risk-band counts in the last ${periodDays} UTC days`}
      tableHeaders={['Risk band', 'Runs', 'Share']}
      tableRows={segments.map((s) => [s.label, formatInt(s.count), formatPercent(s.ratio)])}
    >
      {total === 0 ? (
        <p className="muted">No scored runs in the selected period.</p>
      ) : (
        <>
          <svg
            className="chart-svg"
            viewBox={`0 0 ${width} ${height}`}
            role="img"
            aria-label={`Risk bands across ${formatInt(total)} runs: Low ${formatInt(counts.low)} (${formatPercent(segments[0].ratio)}), Medium ${formatInt(counts.medium)} (${formatPercent(segments[1].ratio)}), High ${formatInt(counts.high)} (${formatPercent(segments[2].ratio)})`}
          >
            <defs>
              <pattern
                id={medPatternId}
                width="8"
                height="8"
                patternUnits="userSpaceOnUse"
                patternTransform="rotate(45)"
              >
                <rect width="8" height="8" fill="var(--med-stroke)" />
                <line x1="0" y1="0" x2="0" y2="8" stroke="var(--surface)" strokeWidth="2.2" />
              </pattern>
              <pattern id={highPatternId} width="8" height="8" patternUnits="userSpaceOnUse">
                <rect width="8" height="8" fill="var(--high-stroke)" />
                <path
                  d="M0 0 L8 8 M8 0 L0 8"
                  stroke="var(--surface)"
                  strokeWidth="1.4"
                  opacity="0.7"
                />
              </pattern>
            </defs>
            <rect
              x={0}
              y={4}
              width={width}
              height={36}
              rx={8}
              fill="var(--surface-subtle)"
              stroke="var(--border)"
            />
            {rects
              .filter((r) => r.w > 0)
              .map((r) => (
                <rect
                  key={r.key}
                  x={r.x}
                  y={4}
                  width={Math.max(2, r.w)}
                  height={36}
                  fill={r.fill}
                  stroke="var(--surface)"
                  strokeWidth={1.5}
                  tabIndex={0}
                  className="chart-focus-target"
                  aria-label={`${r.label}: ${formatInt(r.count)} runs (${formatPercent(r.ratio)})`}
                  onMouseEnter={() => setActiveBand(r.key)}
                  onMouseLeave={() => setActiveBand(null)}
                  onFocus={() => setActiveBand(r.key)}
                  onBlur={() => setActiveBand(null)}
                  onClick={() => setActiveBand((prev) => (prev === r.key ? null : r.key))}
                />
              ))}
          </svg>

          <div className="chart-tooltip-bar mono" aria-live="polite">
            {activeSeg ? (
              <span>
                {activeSeg.label}: {formatInt(activeSeg.count)} runs (
                {formatPercent(activeSeg.ratio)})
              </span>
            ) : (
              <span className="muted">Focus or tap a segment for exact counts</span>
            )}
          </div>

          <div className="risk-bar-legend">
            {segments.map((s) => (
              <span key={s.key}>
                <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
                  <rect width="14" height="14" rx="2" fill={s.fill} stroke="var(--border)" />
                </svg>
                {s.label}: <strong className="mono">{formatInt(s.count)}</strong> (
                {formatPercent(s.ratio)})
              </span>
            ))}
          </div>
        </>
      )}
    </ChartCard>
  )
}

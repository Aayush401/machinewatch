import { useId, useState } from 'react'

import type { DashboardHistogramBin } from '../../types/api'
import { ChartCard } from './ChartCard'
import { formatInt, formatPercent } from './chartFormat'

interface HistogramProps {
  bins: DashboardHistogramBin[]
  threshold: number
  periodDays: number
}

export function Histogram({ bins, threshold, periodDays }: HistogramProps) {
  const highPatternId = useId()
  const [activeIdx, setActiveIdx] = useState<number | null>(null)

  const width = 660
  const height = 240
  const padLeft = 44
  const padRight = 18
  const padTop = 26
  const padBottom = 38
  const plotW = width - padLeft - padRight
  const plotH = height - padTop - padBottom

  const maxCount = Math.max(1, ...bins.map((b) => b.count))
  const totalCount = bins.reduce((sum, b) => sum + b.count, 0)
  const binW = bins.length > 0 ? plotW / bins.length : plotW
  const thresholdX = padLeft + Math.min(1, Math.max(0, threshold)) * plotW
  const activeBin = activeIdx !== null ? bins[activeIdx] : undefined

  return (
    <ChartCard
      title="Failure probability histogram"
      subtitle={`10 fixed bins across [0, 1] · Adopted alert threshold ${formatPercent(threshold)}`}
      caption="Hatched bars mark probability buckets at or above the 10:1 cost-adopted operating threshold."
      tableCaption={`Probability distribution across ${periodDays} UTC days`}
      tableHeaders={['Probability range', 'Runs', 'Above threshold']}
      tableRows={bins.map((b) => [
        b.label,
        formatInt(b.count),
        b.bin_end > threshold ? 'Contains >= threshold' : 'Below threshold',
      ])}
    >
      <svg
        className="chart-svg"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={`Probability histogram over ${formatInt(totalCount)} runs with operating threshold marked at ${formatPercent(threshold)}`}
      >
        <defs>
          <pattern
            id={highPatternId}
            width="8"
            height="8"
            patternUnits="userSpaceOnUse"
            patternTransform="rotate(45)"
          >
            <rect width="8" height="8" fill="var(--high-stroke)" />
            <line x1="0" y1="0" x2="0" y2="8" stroke="var(--surface)" strokeWidth="2.2" opacity="0.45" />
          </pattern>
        </defs>

        <line
          x1={padLeft}
          y1={padTop + plotH}
          x2={width - padRight}
          y2={padTop + plotH}
          stroke="var(--border)"
        />
        <line
          x1={padLeft}
          y1={padTop}
          x2={padLeft}
          y2={padTop + plotH}
          stroke="var(--border)"
        />
        <text x={padLeft - 8} y={padTop + 4} textAnchor="end" className="chart-axis-text mono">
          {formatInt(maxCount)}
        </text>
        <text
          x={padLeft - 8}
          y={padTop + plotH + 4}
          textAnchor="end"
          className="chart-axis-text mono"
        >
          0
        </text>

        {bins.map((bin, idx) => {
          const x = padLeft + idx * binW + 3
          const barW = Math.max(8, binW - 6)
          const barH = bin.count > 0 ? Math.max(4, (bin.count / maxCount) * plotH) : 0
          const y = padTop + plotH - barH
          const isAlertSide = bin.bin_end > threshold
          const isSelected = activeIdx === idx

          return (
            <g
              key={bin.label}
              tabIndex={0}
              className="chart-focus-target"
              aria-label={`Probability ${bin.label}: ${formatInt(bin.count)} runs`}
              onMouseEnter={() => setActiveIdx(idx)}
              onMouseLeave={() => setActiveIdx(null)}
              onFocus={() => setActiveIdx(idx)}
              onBlur={() => setActiveIdx(null)}
              onClick={() => setActiveIdx((prev) => (prev === idx ? null : idx))}
            >
              <rect x={x} y={padTop} width={barW} height={plotH} fill="transparent" />
              {barH > 0 && (
                <rect
                  className="chart-bar-anim"
                  x={x}
                  y={y}
                  width={barW}
                  height={barH}
                  rx={3}
                  fill={isAlertSide ? `url(#${highPatternId})` : 'var(--accent)'}
                  stroke={isSelected ? 'var(--text)' : isAlertSide ? 'var(--high-stroke)' : 'var(--accent)'}
                  strokeWidth={isSelected ? 1.5 : 0.75}
                />
              )}
              {bin.count > 0 && (
                <text
                  x={x + barW / 2}
                  y={Math.max(padTop - 4, y - 5)}
                  textAnchor="middle"
                  className="chart-value-text mono"
                >
                  {formatInt(bin.count)}
                </text>
              )}
              <text
                x={x + barW / 2}
                y={height - 12}
                textAnchor="middle"
                className="chart-axis-text"
              >
                {`${idx * 10}%`}
              </text>
            </g>
          )
        })}

        <line
          x1={thresholdX}
          y1={padTop - 8}
          x2={thresholdX}
          y2={padTop + plotH}
          stroke="var(--text)"
          strokeWidth="2"
          strokeDasharray="5 4"
        />
        <text
          x={Math.min(width - padRight - 4, Math.max(padLeft + 4, thresholdX + 6))}
          y={padTop - 10}
          textAnchor={threshold > 0.75 ? 'end' : 'start'}
          className="chart-threshold-label mono"
        >
          Threshold ({formatPercent(threshold)})
        </text>
      </svg>

      <div className="chart-tooltip-bar mono" aria-live="polite">
        {activeBin ? (
          <span>
            Range {activeBin.label}: {formatInt(activeBin.count)} runs
          </span>
        ) : (
          <span className="muted">Focus or tap a histogram bucket for exact counts</span>
        )}
      </div>
    </ChartCard>
  )
}

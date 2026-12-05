import { useId, useState } from 'react'

import { ChartCard } from './ChartCard'
import { formatPercent } from './chartFormat'

export interface ComparisonBinItem {
  label: string
  referenceProp: number
  recentProp: number
  recentCount?: number
}

interface ComparisonBarChartProps {
  title: string
  subtitle?: string
  caption?: string
  referenceSeriesLabel: string
  recentSeriesLabel: string
  bins: ComparisonBinItem[]
  headerRight?: React.ReactNode
}

export function ComparisonBarChart({
  title,
  subtitle,
  caption,
  referenceSeriesLabel,
  recentSeriesLabel,
  bins,
  headerRight,
}: ComparisonBarChartProps) {
  const refPatternId = useId()
  const recPatternId = useId()
  const [activeIdx, setActiveIdx] = useState<number | null>(null)

  const maxProp = Math.max(0.05, ...bins.flatMap((b) => [b.referenceProp, b.recentProp]))
  const width = 560
  const height = 190
  const padLeft = 44
  const padRight = 14
  const padTop = 14
  const padBottom = 38
  const plotW = width - padLeft - padRight
  const plotH = height - padTop - padBottom
  const groupW = bins.length > 0 ? plotW / bins.length : plotW
  const singleBarW = Math.max(5, Math.min(18, (groupW - 6) / 2))

  const activeBin = activeIdx !== null ? bins[activeIdx] : undefined

  return (
    <ChartCard
      title={title}
      subtitle={subtitle}
      caption={caption}
      tableCaption={`${title}: ${referenceSeriesLabel} vs ${recentSeriesLabel}`}
      tableHeaders={['Bucket', referenceSeriesLabel, recentSeriesLabel, 'Recent count']}
      tableRows={bins.map((b) => [
        b.label,
        formatPercent(b.referenceProp),
        formatPercent(b.recentProp),
        b.recentCount ?? '-',
      ])}
    >
      {headerRight && <div className="monitoring-card-meta">{headerRight}</div>}

      <svg
        className="chart-svg"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={`${title}: comparing ${referenceSeriesLabel} and ${recentSeriesLabel} across ${bins.length} bins`}
      >
        <defs>
          <pattern
            id={refPatternId}
            width="6"
            height="6"
            patternUnits="userSpaceOnUse"
            patternTransform="rotate(45)"
          >
            <rect width="6" height="6" fill="var(--text-muted)" opacity="0.35" />
            <line x1="0" y1="0" x2="0" y2="6" stroke="var(--surface)" strokeWidth="2" />
          </pattern>
          <pattern id={recPatternId} width="6" height="6" patternUnits="userSpaceOnUse">
            <rect width="6" height="6" fill="var(--accent)" />
            <circle cx="3" cy="3" r="1" fill="var(--surface)" opacity="0.45" />
          </pattern>
        </defs>

        <line
          x1={padLeft}
          y1={padTop + plotH}
          x2={width - padRight}
          y2={padTop + plotH}
          stroke="var(--border)"
        />
        <line x1={padLeft} y1={padTop} x2={padLeft} y2={padTop + plotH} stroke="var(--border)" />
        <text x={padLeft - 6} y={padTop + 4} textAnchor="end" className="chart-axis-text mono">
          {formatPercent(maxProp)}
        </text>
        <text
          x={padLeft - 6}
          y={padTop + plotH + 4}
          textAnchor="end"
          className="chart-axis-text mono"
        >
          0%
        </text>

        {bins.map((bin, idx) => {
          const groupStart = padLeft + idx * groupW
          const centerX = groupStart + groupW / 2
          const refH = bin.referenceProp > 0 ? Math.max(2, (bin.referenceProp / maxProp) * plotH) : 0
          const recH = bin.recentProp > 0 ? Math.max(2, (bin.recentProp / maxProp) * plotH) : 0
          const isSelected = activeIdx === idx
          const showTick =
            bins.length <= 6 || idx === 0 || idx === bins.length - 1 || idx % 2 === 0

          return (
            <g
              key={bin.label}
              tabIndex={0}
              className="chart-focus-target"
              aria-label={`${bin.label}: ${referenceSeriesLabel} ${formatPercent(bin.referenceProp)}, ${recentSeriesLabel} ${formatPercent(bin.recentProp)}`}
              onMouseEnter={() => setActiveIdx(idx)}
              onMouseLeave={() => setActiveIdx(null)}
              onFocus={() => setActiveIdx(idx)}
              onBlur={() => setActiveIdx(null)}
              onClick={() => setActiveIdx((prev) => (prev === idx ? null : idx))}
            >
              <rect x={groupStart} y={padTop} width={groupW} height={plotH} fill="transparent" />
              {refH > 0 && (
                <rect
                  x={centerX - singleBarW - 1}
                  y={padTop + plotH - refH}
                  width={singleBarW}
                  height={refH}
                  rx={2}
                  fill={`url(#${refPatternId})`}
                  stroke={isSelected ? 'var(--text)' : 'var(--border)'}
                  strokeWidth={isSelected ? 1.2 : 0.75}
                />
              )}
              {recH > 0 && (
                <rect
                  x={centerX + 1}
                  y={padTop + plotH - recH}
                  width={singleBarW}
                  height={recH}
                  rx={2}
                  fill={`url(#${recPatternId})`}
                  stroke={isSelected ? 'var(--text)' : 'var(--accent)'}
                  strokeWidth={isSelected ? 1.2 : 0.75}
                />
              )}
              {showTick && (
                <text
                  x={centerX}
                  y={height - 12}
                  textAnchor="middle"
                  className="chart-axis-text"
                >
                  {bin.label.length > 9 ? `${bin.label.slice(0, 8)}…` : bin.label}
                </text>
              )}
            </g>
          )
        })}
      </svg>

      <div className="chart-legend-row">
        <span className="chart-legend-item">
          <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
            <rect width="14" height="14" rx="2" fill={`url(#${refPatternId})`} stroke="var(--border)" />
          </svg>
          <span>{referenceSeriesLabel}</span>
        </span>
        <span className="chart-legend-item">
          <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
            <rect width="14" height="14" rx="2" fill={`url(#${recPatternId})`} stroke="var(--accent)" />
          </svg>
          <span>{recentSeriesLabel}</span>
        </span>
      </div>

      <div className="chart-tooltip-bar mono" aria-live="polite">
        {activeBin ? (
          <span>
            {activeBin.label} · {referenceSeriesLabel}: {formatPercent(activeBin.referenceProp)} ·{' '}
            {recentSeriesLabel}: {formatPercent(activeBin.recentProp)}
            {activeBin.recentCount !== undefined ? ` (n=${activeBin.recentCount})` : ''}
          </span>
        ) : (
          <span className="muted">Focus or tap any bucket pair to compare proportions</span>
        )}
      </div>
    </ChartCard>
  )
}

import { useId, useState } from 'react'

import { ChartCard } from './ChartCard'
import { formatInt } from './chartFormat'

export interface BarChartItem {
  key: string
  label: string
  value: number
  note?: string
}

interface BarChartProps {
  title: string
  subtitle?: string
  caption?: string
  items: BarChartItem[]
  valueColumnLabel: string
  emptyMessage?: string
  tone?: 'accent' | 'high'
  valueFormatter?: (value: number) => string
}

export function BarChart({
  title,
  subtitle,
  caption,
  items,
  valueColumnLabel,
  emptyMessage = 'No data recorded in this period.',
  tone = 'high',
  valueFormatter = formatInt,
}: BarChartProps) {
  const patternId = useId()
  const [activeKey, setActiveKey] = useState<string | null>(null)

  const maxVal = Math.max(0.01, ...items.map((item) => item.value))
  const width = 620
  const labelColWidth = 140
  const rightPad = 56
  const plotWidth = width - labelColWidth - rightPad
  const rowHeight = 32
  const topPad = 8
  const height = Math.max(72, topPad * 2 + items.length * rowHeight)
  const fillStroke = tone === 'high' ? 'var(--high-stroke)' : 'var(--accent)'

  const activeItem = items.find((it) => it.key === activeKey)

  return (
    <ChartCard
      title={title}
      subtitle={subtitle}
      caption={caption}
      tableCaption={`${title} (${valueColumnLabel})`}
      tableHeaders={['Category', valueColumnLabel]}
      tableRows={items.map((item) => [item.label, valueFormatter(item.value)])}
    >
      {items.length === 0 ? (
        <p className="muted">{emptyMessage}</p>
      ) : (
        <>
          <svg
            className="chart-svg"
            viewBox={`0 0 ${width} ${height}`}
            role="img"
            aria-label={`${title}: ${items.map((i) => `${i.label} ${valueFormatter(i.value)}`).join(', ')}`}
          >
            <defs>
              <pattern
                id={patternId}
                width="8"
                height="8"
                patternUnits="userSpaceOnUse"
                patternTransform="rotate(45)"
              >
                <rect width="8" height="8" fill={fillStroke} />
                <line x1="0" y1="0" x2="0" y2="8" stroke="var(--surface)" strokeWidth="2" opacity="0.35" />
              </pattern>
            </defs>

            {items.map((item, idx) => {
              const y = topPad + idx * rowHeight
              const barW = Math.max(4, (item.value / maxVal) * plotWidth)
              const isActive = activeKey === item.key
              return (
                <g
                  key={item.key}
                  tabIndex={0}
                  className="chart-focus-target"
                  aria-label={`${item.label}: ${valueFormatter(item.value)} ${valueColumnLabel.toLowerCase()}`}
                  onMouseEnter={() => setActiveKey(item.key)}
                  onMouseLeave={() => setActiveKey(null)}
                  onFocus={() => setActiveKey(item.key)}
                  onBlur={() => setActiveKey(null)}
                  onClick={() => setActiveKey((prev) => (prev === item.key ? null : item.key))}
                >
                  <text
                    x={labelColWidth - 10}
                    y={y + 19}
                    textAnchor="end"
                    className="chart-axis-text"
                  >
                    {item.label}
                  </text>
                  <rect
                    x={labelColWidth}
                    y={y + 6}
                    width={plotWidth}
                    height={18}
                    rx={4}
                    fill="var(--surface-subtle)"
                  />
                  <rect
                    className="chart-bar-anim"
                    x={labelColWidth}
                    y={y + 6}
                    width={barW}
                    height={18}
                    rx={4}
                    fill={`url(#${patternId})`}
                    stroke={isActive ? 'var(--text)' : fillStroke}
                    strokeWidth={isActive ? 1.5 : 0.75}
                  />
                  <text
                    x={labelColWidth + barW + 8}
                    y={y + 19}
                    className="chart-value-text mono"
                  >
                    {valueFormatter(item.value)}
                  </text>
                </g>
              )
            })}
          </svg>

          <div className="chart-tooltip-bar mono" aria-live="polite">
            {activeItem ? (
              <span>
                {activeItem.label}: {valueFormatter(activeItem.value)}{' '}
                {valueColumnLabel.toLowerCase()}
                {activeItem.note ? ` (${activeItem.note})` : ''}
              </span>
            ) : (
              <span className="muted">Focus or tap a bar for exact values</span>
            )}
          </div>
        </>
      )}
    </ChartCard>
  )
}

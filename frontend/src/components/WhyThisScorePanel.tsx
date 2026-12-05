import { ArrowDownRight, ArrowUpRight } from 'lucide-react'
import { useId, useState } from 'react'

import type { FeatureContribution, PredictionContributions } from '../types/api'
import { formatDecimal } from './charts/chartFormat'

interface WhyThisScorePanelProps {
  contributions: PredictionContributions
  title?: string
  compact?: boolean
}

function formatFeatureValueWithUnit(item: FeatureContribution): string {
  const name = item.name
  if (name === 'type_H' || name === 'type_L' || name === 'type_M') {
    return item.value >= 0.5 ? 'Yes (1)' : 'No (0)'
  }
  const unitMatch = /\[([^\]]+)\]/.exec(item.label)
  const unit = unitMatch?.[1] ?? ''
  const decimals = name === 'rotational_speed_rpm' || name === 'tool_wear_min' ? 0 : 1
  const formatted = new Intl.NumberFormat(undefined, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  }).format(item.value)
  return unit ? `${formatted} ${unit}` : formatted
}

export function WhyThisScorePanel({
  contributions,
  title = 'Why this score',
  compact = false,
}: WhyThisScorePanelProps) {
  const raisePatternId = useId()
  const lowerPatternId = useId()
  const [showTable, setShowTable] = useState(false)
  const [activeName, setActiveName] = useState<string | null>(null)

  const items = contributions.features
  const maxAbs = Math.max(0.05, ...items.map((f) => Math.abs(f.contribution)))
  const width = 620
  const labelColW = 165
  const rightMargin = 72
  const halfPlotW = (width - labelColW - rightMargin) / 2
  const zeroX = labelColW + halfPlotW
  const rowH = 30
  const topPad = 14
  const height = topPad * 2 + items.length * rowH

  const activeItem = items.find((item) => item.name === activeName)

  return (
    <div className={compact ? 'why-panel why-panel-compact' : 'why-panel'} aria-label={title}>
      <div className="chart-compact-header">
        <div>
          <h3 className="why-heading">{title}</h3>
          <p className="muted why-sub">
            Top {items.length} features ({contributions.units}) · Baseline bias{' '}
            <span className="mono">{contributions.bias >= 0 ? `+${formatDecimal(contributions.bias)}` : formatDecimal(contributions.bias)}</span>
          </p>
        </div>
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          aria-pressed={showTable}
          onClick={() => setShowTable((prev) => !prev)}
        >
          {showTable ? 'View as chart' : 'View as table'}
        </button>
      </div>

      {showTable ? (
        <div className="table-scroll" tabIndex={0} role="region" aria-label="Feature contributions table">
          <table className="data-table">
            <caption>
              Top {items.length} TreeSHAP contributions in {contributions.units} (bias:{' '}
              {formatDecimal(contributions.bias)})
            </caption>
            <thead>
              <tr>
                <th scope="col">Feature</th>
                <th scope="col">Value</th>
                <th scope="col">Contribution ({contributions.units})</th>
                <th scope="col">Effect</th>
              </tr>
            </thead>
            <tbody>
              {items.map((item) => (
                <tr key={item.name}>
                  <td>{item.label}</td>
                  <td className="mono">{formatFeatureValueWithUnit(item)}</td>
                  <td className="mono">
                    {item.contribution >= 0 ? `+${item.contribution.toFixed(3)}` : item.contribution.toFixed(3)}
                  </td>
                  <td>
                    <span className="contrib-dir-cell">
                      {item.direction === 'raises risk' ? (
                        <ArrowUpRight size={14} aria-hidden="true" />
                      ) : (
                        <ArrowDownRight size={14} aria-hidden="true" />
                      )}
                      <span>{item.direction}</span>
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <>
          <svg
            className="chart-svg"
            viewBox={`0 0 ${width} ${height}`}
            role="img"
            aria-label={`Diverging TreeSHAP log-odds chart: ${items.map((i) => `${i.label} ${i.direction} (${i.contribution.toFixed(2)})`).join(', ')}`}
          >
            <defs>
              <pattern
                id={raisePatternId}
                width="8"
                height="8"
                patternUnits="userSpaceOnUse"
                patternTransform="rotate(45)"
              >
                <rect width="8" height="8" fill="var(--high-stroke)" />
                <line x1="0" y1="0" x2="0" y2="8" stroke="var(--surface)" strokeWidth="2" opacity="0.4" />
              </pattern>
              <pattern
                id={lowerPatternId}
                width="8"
                height="8"
                patternUnits="userSpaceOnUse"
                patternTransform="rotate(-45)"
              >
                <rect width="8" height="8" fill="var(--low-stroke)" />
                <line x1="0" y1="0" x2="0" y2="8" stroke="var(--surface)" strokeWidth="2" opacity="0.3" />
              </pattern>
            </defs>

            <line
              x1={zeroX}
              y1={6}
              x2={zeroX}
              y2={height - 6}
              stroke="var(--text-muted)"
              strokeDasharray="3 3"
            />

            {items.map((item, idx) => {
              const y = topPad + idx * rowH
              const barLen = Math.max(3, (Math.abs(item.contribution) / maxAbs) * (halfPlotW - 8))
              const isPos = item.contribution >= 0
              const x = isPos ? zeroX : zeroX - barLen
              const isSelected = activeName === item.name
              const signedStr =
                item.contribution >= 0
                  ? `+${item.contribution.toFixed(2)}`
                  : item.contribution.toFixed(2)

              return (
                <g
                  key={item.name}
                  tabIndex={0}
                  className="chart-focus-target"
                  aria-label={`${item.label} = ${formatFeatureValueWithUnit(item)}: ${item.direction} (${signedStr} log-odds)`}
                  onMouseEnter={() => setActiveName(item.name)}
                  onMouseLeave={() => setActiveName(null)}
                  onFocus={() => setActiveName(item.name)}
                  onBlur={() => setActiveName(null)}
                  onClick={() => setActiveName((prev) => (prev === item.name ? null : item.name))}
                >
                  <text x={labelColW - 8} y={y + 18} textAnchor="end" className="chart-axis-text">
                    {item.label}
                  </text>
                  <rect
                    x={labelColW}
                    y={y + 5}
                    width={halfPlotW * 2}
                    height={16}
                    rx={3}
                    fill="var(--surface-subtle)"
                    opacity={0.45}
                  />
                  <rect
                    className="chart-bar-anim"
                    x={x}
                    y={y + 5}
                    width={barLen}
                    height={16}
                    rx={3}
                    fill={isPos ? `url(#${raisePatternId})` : `url(#${lowerPatternId})`}
                    stroke={isSelected ? 'var(--text)' : isPos ? 'var(--high-stroke)' : 'var(--low-stroke)'}
                    strokeWidth={isSelected ? 1.5 : 0.75}
                  />
                  <text
                    x={isPos ? zeroX + barLen + 6 : zeroX - barLen - 6}
                    y={y + 17}
                    textAnchor={isPos ? 'start' : 'end'}
                    className="chart-value-text mono"
                  >
                    {signedStr}
                  </text>
                </g>
              )
            })}
          </svg>

          <div className="chart-tooltip-bar mono" aria-live="polite">
            {activeItem ? (
              <span>
                {activeItem.label} = {formatFeatureValueWithUnit(activeItem)} ·{' '}
                {activeItem.contribution >= 0
                  ? `+${activeItem.contribution.toFixed(3)}`
                  : activeItem.contribution.toFixed(3)}{' '}
                log-odds ({activeItem.direction})
              </span>
            ) : (
              <span className="muted">Focus or tap any bar to inspect value and log-odds effect</span>
            )}
          </div>

          <ul className="why-list" aria-label="Direction summary">
            {items.map((item) => (
              <li key={item.name} className="why-list-item">
                <span
                  className={
                    item.direction === 'raises risk'
                      ? 'contrib-pill contrib-raise'
                      : 'contrib-pill contrib-lower'
                  }
                >
                  {item.direction === 'raises risk' ? (
                    <ArrowUpRight size={13} aria-hidden="true" />
                  ) : (
                    <ArrowDownRight size={13} aria-hidden="true" />
                  )}
                  <span>{item.direction}</span>
                </span>
                <span className="why-item-label">{item.label}:</span>
                <span className="mono">{formatFeatureValueWithUnit(item)}</span>
              </li>
            ))}
          </ul>
        </>
      )}

      <p className="field-hint why-caveat">
        Contributions are in log-odds and describe how the model works, not what physically causes a
        failure.
      </p>
    </div>
  )
}

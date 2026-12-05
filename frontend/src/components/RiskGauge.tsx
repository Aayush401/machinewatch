import type { RiskBand } from '../types/api'
import { RiskBadge } from './RiskBadge'

interface RiskGaugeProps {
  probability: number
  threshold: number
  band: RiskBand
  isUpdating: boolean
}

function formatBoundedProbability(probability: number): string {
  if (probability > 0.999) {
    return '>99.9%'
  }
  if (probability < 0.001) {
    return '<0.1%'
  }
  return `${(probability * 100).toFixed(1)}%`
}

export function RiskGauge({ probability, threshold, band, isUpdating }: RiskGaugeProps) {
  const clampedProb = Math.min(1, Math.max(0, probability))
  const clampedThreshold = Math.min(1, Math.max(0, threshold))
  const formattedProb = formatBoundedProbability(clampedProb)
  const thresholdPct = (clampedThreshold * 100).toFixed(1)

  // Semicircle path from (20, 110) to (180, 110) with radius 80.
  const dashOffset = 100 - clampedProb * 100
  const angleRad = Math.PI * (1 - clampedThreshold)
  const cx = 100
  const cy = 110
  const rInner = 70
  const rOuter = 90
  const x1 = cx + rInner * Math.cos(angleRad)
  const y1 = cy - rInner * Math.sin(angleRad)
  const x2 = cx + rOuter * Math.cos(angleRad)
  const y2 = cy - rOuter * Math.sin(angleRad)

  const bandLabel = band === 'low' ? 'Low risk' : band === 'medium' ? 'Medium risk' : 'High risk'

  return (
    <div className="gauge-wrap">
      <div
        className="gauge-box"
        role="img"
        aria-label={`Failure probability ${formattedProb}, ${bandLabel}, adopted alert threshold ${thresholdPct}%`}
      >
        <svg viewBox="0 0 200 124" className="gauge-svg" aria-hidden="true">
          <path
            d="M 20 110 A 80 80 0 0 1 180 110"
            fill="none"
            stroke="var(--border)"
            strokeWidth="14"
            strokeLinecap="round"
            pathLength={100}
          />
          <path
            d="M 20 110 A 80 80 0 0 1 180 110"
            fill="none"
            stroke={`var(--${band === 'medium' ? 'med' : band}-stroke)`}
            strokeWidth="14"
            strokeLinecap="round"
            pathLength={100}
            strokeDasharray="100"
            strokeDashoffset={dashOffset}
            className="gauge-fill"
          />
          <line
            x1={x1}
            y1={y1}
            x2={x2}
            y2={y2}
            stroke="var(--text)"
            strokeWidth="2.5"
            strokeLinecap="round"
          />
        </svg>

        <div className="gauge-center">
          <span className="gauge-value mono">{formattedProb}</span>
          <RiskBadge band={band} />
        </div>
      </div>

      <p className="gauge-caption">
        Alert threshold: <span className="mono">{thresholdPct}%</span>
        {isUpdating ? ' · Updating...' : ''}
      </p>
    </div>
  )
}

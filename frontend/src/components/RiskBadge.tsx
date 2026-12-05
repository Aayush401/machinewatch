import { AlertCircle, AlertTriangle, ShieldCheck } from 'lucide-react'

import type { RiskBand } from '../types/api'

interface RiskBadgeProps {
  band: RiskBand
}

const LABELS: Record<RiskBand, string> = {
  low: 'Low risk',
  medium: 'Medium risk',
  high: 'High risk',
}

export function RiskBadge({ band }: RiskBadgeProps) {
  return (
    <span className={`risk-badge risk-${band}`}>
      {band === 'low' && <ShieldCheck size={16} aria-hidden="true" />}
      {band === 'medium' && <AlertCircle size={16} aria-hidden="true" />}
      {band === 'high' && <AlertTriangle size={16} aria-hidden="true" />}
      <span>{LABELS[band]}</span>
    </span>
  )
}

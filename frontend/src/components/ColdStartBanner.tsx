import { AlertTriangle, RotateCw } from 'lucide-react'

import type { ReadinessPhase } from '../hooks/useBackendReadiness'

interface ColdStartBannerProps {
  phase: ReadinessPhase
  onRetry: () => void
}

export function ColdStartBanner({ phase, onRetry }: ColdStartBannerProps) {
  if (phase === 'ready' || phase === 'checking') {
    return null
  }

  if (phase === 'waking') {
    return (
      <div className="banner banner-info" role="status" aria-live="polite">
        <span className="spinner" aria-hidden="true" />
        <span>
          Waking up the server (free hosting sleeps when idle). This can take up to a minute.
        </span>
      </div>
    )
  }

  return (
    <div className="banner banner-error" role="alert">
      <span className="banner-inline-msg">
        <AlertTriangle size={16} aria-hidden="true" />
        <span>Cannot reach the server after 90 seconds. Check that the backend is running.</span>
      </span>
      <button type="button" className="btn btn-secondary btn-sm" onClick={onRetry}>
        <RotateCw size={14} aria-hidden="true" />
        <span>Retry</span>
      </button>
    </div>
  )
}

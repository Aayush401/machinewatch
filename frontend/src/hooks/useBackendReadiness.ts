import { useCallback, useEffect, useState } from 'react'

import { checkReady } from '../api/client'

export type ReadinessPhase = 'checking' | 'waking' | 'ready' | 'error'

const MAX_WAKE_DURATION_MS = 90000
const SLOW_INDICATOR_MS = 3500
const BACKOFF_SCHEDULE_MS = [2000, 4000, 6000, 8000, 10000]

export function useBackendReadiness(): {
  phase: ReadinessPhase
  retryNow: () => void
} {
  const [phase, setPhase] = useState<ReadinessPhase>('checking')
  const [attemptEpoch, setAttemptEpoch] = useState(0)

  const retryNow = useCallback(() => {
    setPhase('waking')
    setAttemptEpoch((n) => n + 1)
  }, [])

  useEffect(() => {
    let cancelled = false
    const startTime = Date.now()
    let activeController: AbortController | null = null
    let retryTimer: number | null = null
    let slowTimer: number | null = null

    const runCycle = async (attemptIndex: number): Promise<void> => {
      if (cancelled) {
        return
      }
      activeController = new AbortController()
      if (attemptIndex === 0) {
        slowTimer = window.setTimeout(() => {
          if (!cancelled) {
            setPhase((curr) => (curr === 'checking' ? 'waking' : curr))
          }
        }, SLOW_INDICATOR_MS)
      }

      try {
        await checkReady(activeController.signal)
        if (!cancelled) {
          if (slowTimer !== null) {
            window.clearTimeout(slowTimer)
          }
          setPhase('ready')
        }
      } catch {
        if (cancelled) {
          return
        }
        if (slowTimer !== null) {
          window.clearTimeout(slowTimer)
        }
        const elapsed = Date.now() - startTime
        if (elapsed >= MAX_WAKE_DURATION_MS) {
          setPhase('error')
          return
        }
        setPhase('waking')
        const backoff =
          BACKOFF_SCHEDULE_MS[Math.min(attemptIndex, BACKOFF_SCHEDULE_MS.length - 1)]
        const remaining = MAX_WAKE_DURATION_MS - elapsed
        const delay = Math.min(backoff, Math.max(remaining, 250))
        retryTimer = window.setTimeout(() => {
          void runCycle(attemptIndex + 1)
        }, delay)
      }
    }

    void runCycle(0)

    return () => {
      cancelled = true
      if (activeController) {
        activeController.abort()
      }
      if (slowTimer !== null) {
        window.clearTimeout(slowTimer)
      }
      if (retryTimer !== null) {
        window.clearTimeout(retryTimer)
      }
    }
  }, [attemptEpoch])

  return { phase, retryNow }
}

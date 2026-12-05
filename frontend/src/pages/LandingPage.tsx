import { useQuery } from '@tanstack/react-query'
import { ArrowDown, ArrowRight } from 'lucide-react'
import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'

import { fetchModelMetadata } from '../api/client'
import { useDocumentTitle } from '../hooks/useDocumentTitle'

const LiveSimulator = lazy(() =>
  import('../components/LiveSimulator').then((m) => ({ default: m.LiveSimulator })),
)

const HOW_IT_WORKS_STEPS = [
  {
    step: '01',
    title: 'Data & chronological split',
    body: 'AI4I 2020 (10,000 rows) is split strictly by UDI order: 6,000 train, 2,000 validation, 2,000 locked test, with failure-mode flags dropped from features.',
  },
  {
    step: '02',
    title: 'Physics features & tuning',
    body: 'Mechanical power, temperature difference, and wear x torque interactions feed budgeted expanding-window CV on train.csv, selecting LightGBM.',
  },
  {
    step: '03',
    title: 'Single locked test',
    body: 'Evaluated once behind a lock file with 2,000 moving-block bootstrap resamples for 95% CIs and validation-frozen 10:1 cost threshold.',
  },
  {
    step: '04',
    title: 'Verified deployment',
    body: 'FastAPI verifies model SHA-256 at startup, exposes /simulate for live exploration, and persists /predict runs to Neon Postgres.',
  },
] as const

function SimulatorFallback() {
  return (
    <section
      className="card simulator-card simulator-fallback"
      aria-busy="true"
      aria-label="Loading live telemetry simulator"
    >
      <div className="card-header-row">
        <div>
          <h2>Live telemetry simulator</h2>
          <p className="muted sim-subtitle">
            Ephemeral scoring via <span className="mono">POST /api/v1/simulate</span>
          </p>
        </div>
      </div>
      <div className="skeleton-stack">
        <div className="skeleton-line" />
        <div className="skeleton-line" />
        <div className="skeleton-line" />
      </div>
    </section>
  )
}

export function LandingPage() {
  useDocumentTitle('MachineWatch — Predictive Maintenance Risk Demo')

  const modelQuery = useQuery({
    queryKey: ['model-metadata'],
    queryFn: fetchModelMetadata,
  })

  const simSlotRef = useRef<HTMLDivElement | null>(null)
  const [shouldLoadSimulator, setShouldLoadSimulator] = useState(
    () => typeof window !== 'undefined' && !('IntersectionObserver' in window),
  )

  useEffect(() => {
    if (shouldLoadSimulator) {
      return
    }
    const target = simSlotRef.current
    if (!target) {
      return
    }
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          setShouldLoadSimulator(true)
          observer.disconnect()
        }
      },
      { rootMargin: '200px 0px' },
    )
    observer.observe(target)
    return () => observer.disconnect()
  }, [shouldLoadSimulator])

  const scrollToSimulator = (): void => {
    setShouldLoadSimulator(true)
    const el = document.getElementById('live-simulator')
    if (!el) {
      return
    }
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    el.scrollIntoView({ behavior: reduced ? 'auto' : 'smooth', block: 'start' })
  }

  const summary = modelQuery.data?.summary

  return (
    <div className="page-stack">
      <section className="hero-panel">
        <p className="eyebrow">Portfolio demo · Public synthetic dataset (AI4I 2020)</p>
        <h1>Estimate machine failure risk from sensor telemetry</h1>
        <p className="hero-sub">
          Inspect how mechanical power, thermal gradient, and tool wear combine in a locked
          LightGBM model trained with strict time-ordered splits and a single locked test
          evaluation. The simulator needs no account; a free demo account lets you save runs.
        </p>

        <div className="hero-actions">
          <button type="button" className="btn btn-primary" onClick={scrollToSimulator}>
            <span>Try the live simulator</span>
            <ArrowDown size={16} aria-hidden="true" />
          </button>
          <Link to="/model" className="btn btn-secondary">
            <span>See the evidence</span>
            <ArrowRight size={16} aria-hidden="true" />
          </Link>
        </div>

        <div className="trust-strip" aria-label="Locked test evaluation summary">
          {modelQuery.isLoading ? (
            <>
              <div className="trust-item">
                <span className="trust-label">Test PR-AUC (95% CI)</span>
                <span className="skeleton-line trust-skeleton" aria-hidden="true" />
              </div>
              <div className="trust-item">
                <span className="trust-label">Test sample</span>
                <span className="skeleton-line trust-skeleton" aria-hidden="true" />
              </div>
              <div className="trust-item">
                <span className="trust-label">Operating threshold (10:1)</span>
                <span className="skeleton-line trust-skeleton" aria-hidden="true" />
              </div>
              <div className="trust-item">
                <span className="trust-label">Evaluation discipline</span>
                <strong>Single locked test evaluation</strong>
              </div>
            </>
          ) : summary ? (
            <>
              <div className="trust-item">
                <span className="trust-label">Test PR-AUC (95% CI)</span>
                <strong className="mono">
                  {summary.test_pr_auc.value.toFixed(4)} ({summary.test_pr_auc.ci_low.toFixed(4)}–
                  {summary.test_pr_auc.ci_high.toFixed(4)})
                </strong>
              </div>
              <div className="trust-item">
                <span className="trust-label">Test sample</span>
                <strong className="mono">
                  {summary.test_failures} failures in test ({summary.test_rows.toLocaleString()}{' '}
                  runs)
                </strong>
              </div>
              <div className="trust-item">
                <span className="trust-label">Operating threshold (10:1)</span>
                <strong className="mono">{summary.threshold.toFixed(4)}</strong>
              </div>
              <div className="trust-item">
                <span className="trust-label">Evaluation discipline</span>
                <strong>Single locked test evaluation</strong>
              </div>
            </>
          ) : (
            <>
              <div className="trust-item trust-item-wide">
                <span className="trust-label">Evaluation discipline</span>
                <strong>Single locked test evaluation (connect backend to inspect metrics)</strong>
              </div>
            </>
          )}
        </div>
      </section>

      <div id="live-simulator" ref={simSlotRef} className="simulator-slot">
        {shouldLoadSimulator ? (
          <Suspense fallback={<SimulatorFallback />}>
            <LiveSimulator />
          </Suspense>
        ) : (
          <SimulatorFallback />
        )}
      </div>

      <section className="card" aria-labelledby="how-it-works-heading">
        <h2 id="how-it-works-heading">How it works</h2>
        <ol className="steps-grid">
          {HOW_IT_WORKS_STEPS.map((item) => (
            <li key={item.step} className="step-card">
              <span className="step-num mono">{item.step}</span>
              <h3>{item.title}</h3>
              <p className="muted">{item.body}</p>
            </li>
          ))}
        </ol>
      </section>
    </div>
  )
}

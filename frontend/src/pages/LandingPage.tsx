import { useQuery } from '@tanstack/react-query'
import { ArrowDown, ArrowRight } from 'lucide-react'
import { Link } from 'react-router-dom'

import { fetchModelMetadata } from '../api/client'
import { LiveSimulator } from '../components/LiveSimulator'

const HOW_IT_WORKS_STEPS = [
  {
    step: '01',
    title: 'Data & chronological split',
    body: 'AI4I 2020 (10,000 rows) is split strictly by UDI order: 6,000 train, 2,000 validation, 2,000 locked test, with failure-mode flags dropped from features.',
  },
  {
    step: '02',
    title: 'Physics features & tuning',
    body: 'Mechanical power, temperature difference, and wear × torque interactions feed budgeted expanding-window CV on train.csv, selecting LightGBM.',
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

export function LandingPage() {
  const modelQuery = useQuery({
    queryKey: ['model-metadata'],
    queryFn: fetchModelMetadata,
  })

  const scrollToSimulator = (): void => {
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
          LightGBM model trained with strict time-ordered splits and zero test leakage.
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
              <div className="trust-item skeleton-line" />
              <div className="trust-item skeleton-line" />
              <div className="trust-item skeleton-line" />
              <div className="trust-item skeleton-line" />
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
            <div className="trust-item">
              <span className="trust-label">Evaluation discipline</span>
              <strong>Single locked test evaluation (connect backend to inspect metrics)</strong>
            </div>
          )}
        </div>
      </section>

      <LiveSimulator />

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

import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { ArrowDownRight, ArrowUpRight, Database, Minus } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router-dom'

import { ApiClientError, fetchDashboardSummary, uploadBatchCsv } from '../api/client'
import { BarChart } from '../components/charts/BarChart'
import { formatInt, formatPercent } from '../components/charts/chartFormat'
import { DonutOrStackedBar } from '../components/charts/DonutOrStackedBar'
import { Histogram } from '../components/charts/Histogram'
import { LineChart } from '../components/charts/LineChart'
import { Sparkline } from '../components/charts/Sparkline'
import { RiskBadge } from '../components/RiskBadge'
import { useDocumentTitle } from '../hooks/useDocumentTitle'
import { buildBrowserDemoCsv } from '../utils/demoCsv'

type PeriodDays = 7 | 30 | 90

const PERIOD_OPTIONS: readonly PeriodDays[] = [7, 30, 90]

function DeltaBadge({
  current,
  previous,
  periodDays,
  noun,
}: {
  current: number
  previous: number
  periodDays: number
  noun: string
}) {
  const diff = current - previous
  const sign = diff > 0 ? '+' : ''
  const cls =
    diff > 0 ? 'delta-badge delta-up' : diff < 0 ? 'delta-badge delta-down' : 'delta-badge'
  return (
    <span className={cls}>
      {diff > 0 && <ArrowUpRight size={14} aria-hidden="true" />}
      {diff < 0 && <ArrowDownRight size={14} aria-hidden="true" />}
      {diff === 0 && <Minus size={14} aria-hidden="true" />}
      <span>
        {sign}
        {formatInt(diff)} {noun} vs prior {periodDays}d ({formatInt(previous)})
      </span>
    </span>
  )
}

function DashboardSkeleton() {
  return (
    <div className="dashboard-skeleton" aria-busy="true" aria-label="Loading dashboard">
      <div className="kpi-grid">
        {[0, 1, 2, 3].map((k) => (
          <div key={k} className="card skeleton-kpi">
            <div className="skeleton-line" />
            <div className="skeleton-line" />
            <div className="skeleton-line" />
          </div>
        ))}
      </div>
      <div className="card skeleton-chart-box">
        <div className="skeleton-line" />
        <div className="skeleton-chart-fill" />
      </div>
      <div className="dashboard-charts-grid">
        <div className="card skeleton-chart-box">
          <div className="skeleton-line" />
          <div className="skeleton-chart-fill" />
        </div>
        <div className="card skeleton-chart-box">
          <div className="skeleton-line" />
          <div className="skeleton-chart-fill" />
        </div>
      </div>
    </div>
  )
}

export function DashboardPage() {
  useDocumentTitle('Dashboard — MachineWatch')
  const queryClient = useQueryClient()
  const [days, setDays] = useState<PeriodDays>(30)
  const [demoNotice, setDemoNotice] = useState<string | null>(null)
  const [demoError, setDemoError] = useState<string | null>(null)

  const summaryQuery = useQuery({
    queryKey: ['dashboard-summary', days],
    queryFn: () => fetchDashboardSummary(days),
  })

  const demoMutation = useMutation({
    mutationFn: () => {
      const csvText = buildBrowserDemoCsv(200)
      return uploadBatchCsv(csvText, 'browser_demo_200.csv')
    },
    onSuccess: async (created) => {
      setDemoError(null)
      setDemoNotice(
        `Sample data generated in your browser (not from the dataset): scored ${formatInt(created.scored_rows)} runs (${formatInt(created.alert_count)} alerts).`,
      )
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ['dashboard-summary'] }),
        queryClient.invalidateQueries({ queryKey: ['batches'] }),
        queryClient.invalidateQueries({ queryKey: ['predictions'] }),
      ])
    },
    onError: (err) => {
      setDemoNotice(null)
      if (err instanceof ApiClientError) {
        if (err.status === 409) {
          setDemoError(
            err.message ||
              'Account quota reached (20 batches or 10,000 runs). Delete a batch before loading demo data.',
          )
          return
        }
        setDemoError(err.message)
        return
      }
      setDemoError('Could not load browser-generated demo CSV. Please retry.')
    },
  })

  const data = summaryQuery.data
  const activeDaysWithRuns = data ? data.daily_series.filter((pt) => pt.runs > 0).length : 0
  const allTodayUtc = Boolean(data && data.kpis.runs_in_period > 0 && activeDaysWithRuns <= 1)

  const errorMessage =
    summaryQuery.error instanceof ApiClientError
      ? summaryQuery.error.message
      : 'Failed to load dashboard metrics.'

  return (
    <div className="page-stack">
      <section className="page-intro">
        <div className="card-header-row" style={{ marginBottom: 0 }}>
          <div>
            <h1>Monitoring dashboard</h1>
            <p className="muted">
              Private SQL aggregates over your saved single runs and CSV batches. Dates follow your
              browser locale; daily buckets use <strong>UTC</strong> scoring time (
              <span className="mono">created_at</span>).
            </p>
          </div>

          <div className="theme-switcher" role="group" aria-label="Time window">
            {PERIOD_OPTIONS.map((opt) => (
              <button
                key={opt}
                type="button"
                className={days === opt ? 'theme-btn active' : 'theme-btn'}
                aria-pressed={days === opt}
                onClick={() => setDays(opt)}
              >
                {opt} days
              </button>
            ))}
          </div>
        </div>
      </section>

      {demoNotice && (
        <div className="banner banner-info" role="status">
          <span>{demoNotice}</span>
        </div>
      )}

      {demoError && (
        <div className="banner banner-error" role="alert">
          <span>{demoError}</span>
        </div>
      )}

      {summaryQuery.isLoading ? (
        <DashboardSkeleton />
      ) : summaryQuery.isError || !data ? (
        <section className="card">
          <div className="state-box" role="alert">
            <p className="empty-title">Could not load dashboard summary</p>
            <p>{errorMessage}</p>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => void summaryQuery.refetch()}
            >
              Retry
            </button>
          </div>
        </section>
      ) : data.kpis.total_runs === 0 ? (
        <section className="card" aria-label="Empty dashboard">
          <div className="state-box">
            <p className="empty-title">No scored runs recorded for your account yet</p>
            <p className="muted">
              Log an individual telemetry run, upload a CSV batch, or populate 200 synthetic test
              rows generated right in your browser (respecting your 20 batches / 10,000 runs
              account quota).
            </p>
            <div className="preset-actions">
              <button
                type="button"
                className="btn btn-primary"
                disabled={demoMutation.isPending}
                onClick={() => demoMutation.mutate()}
              >
                <Database size={16} aria-hidden="true" />
                <span>{demoMutation.isPending ? 'Loading demo data...' : 'Load demo data'}</span>
              </button>
              <Link to="/score" className="btn btn-secondary">
                Log a run
              </Link>
              <Link to="/batches/new" className="btn btn-secondary">
                Upload CSV
              </Link>
            </div>
            <p className="field-hint">
              Sample data generated in your browser; not from the dataset. Scored runs are stamped
              with today&apos;s UTC timestamp.
            </p>
          </div>
        </section>
      ) : (
        <>
          {allTodayUtc && (
            <div className="banner banner-info" role="note">
              <span>
                All {formatInt(data.kpis.runs_in_period)} runs in this window were scored on a
                single UTC day, because the timeline tracks when the API scored each run (
                <span className="mono">created_at</span>), not original sensor capture time.
              </span>
            </div>
          )}

          <section className="kpi-grid" aria-label="Key metrics">
            <div className="card kpi-card">
              <span className="metric-label">Total runs (all time)</span>
              <p className="metric-hero">{formatInt(data.kpis.total_runs)}</p>
              <p className="muted kpi-sub">
                Across single runs and saved batches ({formatInt(data.kpis.alerts)} total alerts)
              </p>
            </div>

            <div className="card kpi-card">
              <span className="metric-label">Runs ({days}d UTC window)</span>
              <p className="metric-hero">{formatInt(data.kpis.runs_in_period)}</p>
              <DeltaBadge
                current={data.kpis.runs_in_period}
                previous={data.kpis.previous_period_runs}
                periodDays={days}
                noun="runs"
              />
              <Sparkline
                title="Daily run volume"
                points={data.daily_series.map((d) => ({ date: d.date, value: d.runs }))}
                metricLabel="Runs"
                strokeToken="accent"
              />
            </div>

            <div className="card kpi-card">
              <span className="metric-label">Alerts ({days}d UTC window)</span>
              <p className="metric-hero">{formatInt(data.kpis.alerts_in_period)}</p>
              <DeltaBadge
                current={data.kpis.alerts_in_period}
                previous={data.kpis.previous_period_alerts}
                periodDays={days}
                noun="alerts"
              />
              <Sparkline
                title="Daily alert count"
                points={data.daily_series.map((d) => ({ date: d.date, value: d.alerts }))}
                metricLabel="Alerts"
                strokeToken="high"
              />
            </div>

            <div className="card kpi-card">
              <span className="metric-label">All-time alert rate</span>
              <p className="metric-hero">{formatPercent(data.kpis.alert_rate)}</p>
              <p className="muted kpi-sub">
                Operating threshold:{' '}
                <span className="mono">{formatPercent(data.threshold)}</span> (10:1 cost ratio)
              </p>
            </div>
          </section>

          <DonutOrStackedBar counts={data.risk_band_counts} periodDays={data.period_days} />

          <LineChart points={data.daily_series} periodDays={data.period_days} />

          <div className="dashboard-charts-grid">
            <Histogram
              bins={data.probability_histogram}
              threshold={data.threshold}
              periodDays={data.period_days}
            />
            <BarChart
              title="Alerts by machine"
              subtitle={`Top 8 machines plus Unassigned (${days}d UTC window)`}
              caption="Sorted by alert count descending within the selected UTC period."
              items={data.alerts_by_machine.map((item) => ({
                key: item.machine_id !== null ? String(item.machine_id) : 'unassigned',
                label: item.machine_name,
                value: item.alerts,
              }))}
              valueColumnLabel="Alerts"
              emptyMessage="No alerts triggered in this period."
              tone="high"
            />
          </div>

          <section className="card" aria-label="Top highest-risk runs in period">
            <div className="card-header-row">
              <div>
                <h2>Highest-risk runs ({days}d UTC window)</h2>
                <p className="muted chart-subtitle">
                  Top 10 runs ordered by predicted failure probability. Timestamps formatted in your
                  locale from UTC <span className="mono">created_at</span>.
                </p>
              </div>
              <span className="muted mono">
                Generated {new Date(data.generated_at).toLocaleString()}
              </span>
            </div>

            {data.top_risk.length === 0 ? (
              <div className="state-box">
                <p className="empty-title">No runs scored in the last {days} days</p>
                <p className="muted">Try widening the window to 90 days or score new telemetry.</p>
              </div>
            ) : (
              <div
                className="table-scroll"
                tabIndex={0}
                role="region"
                aria-label="Top highest-risk runs"
              >
                <table className="data-table">
                  <caption>Top 10 highest-probability runs in the last {days} UTC days</caption>
                  <thead>
                    <tr>
                      <th scope="col">Scored time</th>
                      <th scope="col">Machine</th>
                      <th scope="col">Probability</th>
                      <th scope="col">Risk band</th>
                      <th scope="col">Alert</th>
                      <th scope="col">Source</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.top_risk.map((row) => (
                      <tr key={row.id}>
                        <td className="mono">{new Date(row.created_at).toLocaleString()}</td>
                        <td>{row.machine_name}</td>
                        <td className="mono">{formatPercent(row.failure_probability)}</td>
                        <td>
                          <RiskBadge band={row.risk_band} />
                        </td>
                        <td>{row.alert ? 'Yes' : 'No'}</td>
                        <td>
                          {row.source === 'batch' && row.batch_id ? (
                            <Link to={`/batches/${row.batch_id}`}>View batch</Link>
                          ) : (
                            <Link to="/history">Single run</Link>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </>
      )}
    </div>
  )
}

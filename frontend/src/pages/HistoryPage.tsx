import { useQuery } from '@tanstack/react-query'
import { useState } from 'react'
import { Link } from 'react-router-dom'

import {
  ApiClientError,
  fetchMachines,
  fetchPredictionExplanation,
  fetchPredictions,
} from '../api/client'
import { RiskBadge } from '../components/RiskBadge'
import { WhyThisScorePanel } from '../components/WhyThisScorePanel'
import { useDocumentTitle } from '../hooks/useDocumentTitle'
import type { RiskBand } from '../types/api'

const PAGE_SIZE = 10

export function HistoryPage() {
  useDocumentTitle('Prediction History — MachineWatch')
  const [page, setPage] = useState(0)
  const [alertFilter, setAlertFilter] = useState<string>('all')
  const [riskFilter, setRiskFilter] = useState<string>('all')
  const [machineFilter, setMachineFilter] = useState<string>('all')
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null)

  const machinesQuery = useQuery({
    queryKey: ['machines'],
    queryFn: fetchMachines,
    retry: 1,
  })

  const explanationQuery = useQuery({
    queryKey: ['prediction-explanation', selectedRunId],
    queryFn: () => fetchPredictionExplanation(selectedRunId!),
    enabled: Boolean(selectedRunId),
    retry: 1,
  })

  const alertParam = alertFilter === 'all' ? undefined : alertFilter === 'true'
  const riskParam = riskFilter === 'all' ? undefined : (riskFilter as RiskBand)
  const machineParam = machineFilter === 'all' ? undefined : Number(machineFilter)

  const predictionsQuery = useQuery({
    queryKey: ['predictions', page, alertParam, riskParam, machineParam],
    queryFn: () =>
      fetchPredictions({
        limit: PAGE_SIZE,
        offset: page * PAGE_SIZE,
        alert: alertParam,
        risk_band: riskParam,
        machine_id: machineParam,
      }),
  })

  const machineNames = new Map<number, string>()
  for (const m of machinesQuery.data?.items ?? []) {
    machineNames.set(m.id, m.name)
  }

  const total = predictionsQuery.data?.total ?? 0
  const items = predictionsQuery.data?.items ?? []
  const startRow = total === 0 ? 0 : page * PAGE_SIZE + 1
  const endRow = Math.min((page + 1) * PAGE_SIZE, total)
  const hasPrev = page > 0
  const hasNext = (page + 1) * PAGE_SIZE < total

  const errorMessage =
    predictionsQuery.error instanceof ApiClientError
      ? predictionsQuery.error.message
      : 'Failed to load prediction history.'

  return (
    <div className="page-stack">
      <section className="page-intro">
        <h1>Prediction history</h1>
        <p className="muted">
          Stored scoring runs ordered newest first. Filter by alert status, risk band, or machine.
        </p>
      </section>

      <section className="card" aria-label="History filters">
        <div className="filters-row">
          <div className="field">
            <label htmlFor="filter-alert">Alert</label>
            <select
              id="filter-alert"
              value={alertFilter}
              onChange={(e) => {
                setAlertFilter(e.target.value)
                setPage(0)
              }}
            >
              <option value="all">All</option>
              <option value="true">Yes (alert)</option>
              <option value="false">No (normal)</option>
            </select>
          </div>

          <div className="field">
            <label htmlFor="filter-risk">Risk band</label>
            <select
              id="filter-risk"
              value={riskFilter}
              onChange={(e) => {
                setRiskFilter(e.target.value)
                setPage(0)
              }}
            >
              <option value="all">All</option>
              <option value="low">Low</option>
              <option value="medium">Medium</option>
              <option value="high">High</option>
            </select>
          </div>

          <div className="field">
            <label htmlFor="filter-machine">Machine</label>
            <select
              id="filter-machine"
              value={machineFilter}
              onChange={(e) => {
                setMachineFilter(e.target.value)
                setPage(0)
              }}
            >
              <option value="all">All machines</option>
              {machinesQuery.data?.items.map((m) => (
                <option key={m.id} value={String(m.id)}>
                  {m.name} ({m.machine_type})
                </option>
              ))}
            </select>
          </div>
        </div>
      </section>

      <section className="card">
        {predictionsQuery.isLoading ? (
          <div className="skeleton-stack" aria-busy="true" aria-label="Loading predictions">
            <div className="skeleton-line" />
            <div className="skeleton-line" />
            <div className="skeleton-line" />
            <div className="skeleton-line" />
          </div>
        ) : predictionsQuery.isError ? (
          <div className="state-box" role="alert">
            <p>{errorMessage}</p>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => void predictionsQuery.refetch()}
            >
              Retry
            </button>
          </div>
        ) : items.length === 0 ? (
          <div className="state-box">
            <p className="empty-title">No runs yet. Log your first run</p>
            <p className="muted">
              {alertFilter !== 'all' || riskFilter !== 'all' || machineFilter !== 'all'
                ? 'No stored runs match your active filters.'
                : 'Your saved runs appear here under your private account history.'}
            </p>
            <Link to="/score" className="btn btn-primary btn-sm">
              Log a run
            </Link>
          </div>
        ) : (
          <>
            <div
              className="table-scroll"
              tabIndex={0}
              role="region"
              aria-label="Prediction history table"
            >
              <table className="data-table">
                <caption>
                  Stored telemetry predictions (showing {startRow}–{endRow} of {total})
                </caption>
                <thead>
                  <tr>
                    <th scope="col">Time</th>
                    <th scope="col">Machine</th>
                    <th scope="col">Type</th>
                    <th scope="col">Torque (Nm)</th>
                    <th scope="col">Wear (min)</th>
                    <th scope="col">Probability</th>
                    <th scope="col">Risk band</th>
                    <th scope="col">Alert</th>
                    <th scope="col">Explain</th>
                  </tr>
                </thead>
                <tbody>
                  {items.map((row) => (
                    <tr key={row.id}>
                      <td className="mono">{new Date(row.created_at).toLocaleString()}</td>
                      <td>
                        {row.machine_id === null
                          ? 'Unassigned'
                          : (machineNames.get(row.machine_id) ?? `#${row.machine_id}`)}
                      </td>
                      <td>{row.type}</td>
                      <td className="mono">{row.torque_nm.toFixed(1)}</td>
                      <td className="mono">{row.tool_wear_min.toFixed(0)}</td>
                      <td className="mono">{(row.failure_probability * 100).toFixed(2)}%</td>
                      <td>
                        <RiskBadge band={row.risk_band} />
                      </td>
                      <td>{row.alert ? 'Yes' : 'No'}</td>
                      <td>
                        <button
                          type="button"
                          className={
                            selectedRunId === row.id
                              ? 'btn btn-primary btn-sm'
                              : 'btn btn-secondary btn-sm'
                          }
                          aria-pressed={selectedRunId === row.id}
                          onClick={() =>
                            setSelectedRunId((prev) => (prev === row.id ? null : row.id))
                          }
                        >
                          Why?
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {selectedRunId && (
              <section
                className="why-panel"
                role="region"
                aria-label="Run explanation"
                aria-live="polite"
              >
                <div className="card-header-row" style={{ marginBottom: 'var(--space-2)' }}>
                  <h2 style={{ fontSize: 'var(--text-base)' }}>
                    Explanation for run <span className="mono">{selectedRunId.slice(0, 8)}</span>
                  </h2>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => setSelectedRunId(null)}
                  >
                    Close
                  </button>
                </div>
                {explanationQuery.isLoading ? (
                  <div className="skeleton-stack" aria-busy="true">
                    <div className="skeleton-line" />
                    <div className="skeleton-line" />
                  </div>
                ) : explanationQuery.isError ? (
                  <div className="banner banner-error" role="alert">
                    <span>
                      {explanationQuery.error instanceof ApiClientError
                        ? explanationQuery.error.message
                        : 'Could not compute explanation for this run.'}
                    </span>
                  </div>
                ) : explanationQuery.data ? (
                  <WhyThisScorePanel contributions={explanationQuery.data.contributions} compact />
                ) : null}
              </section>
            )}

            <div className="pagination-row">
              <p className="muted">
                Showing {startRow}–{endRow} of {total}
              </p>
              <div className="pagination-buttons">
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  disabled={!hasPrev}
                  onClick={() => setPage((p) => Math.max(0, p - 1))}
                >
                  Previous
                </button>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  disabled={!hasNext}
                  onClick={() => setPage((p) => p + 1)}
                >
                  Next
                </button>
              </div>
            </div>
          </>
        )}
      </section>
    </div>
  )
}

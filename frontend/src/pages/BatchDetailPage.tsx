import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { ArrowLeft, ChevronDown, ChevronRight, Download, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'

import {
  ApiClientError,
  deleteBatch,
  downloadCsvWithAuth,
  fetchBatchDetail,
  fetchPredictionExplanation,
} from '../api/client'
import { RiskBadge } from '../components/RiskBadge'
import { WhyThisScorePanel } from '../components/WhyThisScorePanel'
import { useDocumentTitle } from '../hooks/useDocumentTitle'
import type { RiskBand } from '../types/api'

const PAGE_SIZE = 20

type SortOption = 'probability-desc' | 'probability-asc' | 'row-asc'

export function BatchDetailPage() {
  const { id } = useParams<{ id: string }>()
  const batchId = id ?? ''
  const navigate = useNavigate()
  const queryClient = useQueryClient()

  const [page, setPage] = useState(0)
  const [alertFilter, setAlertFilter] = useState<string>('all')
  const [riskFilter, setRiskFilter] = useState<string>('all')
  const [sortOption, setSortOption] = useState<SortOption>('probability-desc')
  const [errorsExpanded, setErrorsExpanded] = useState(false)
  const [confirmDelete, setConfirmDelete] = useState(false)
  const [actionError, setActionError] = useState<string | null>(null)
  const [exporting, setExporting] = useState(false)
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null)

  const explanationQuery = useQuery({
    queryKey: ['prediction-explanation', selectedRunId],
    queryFn: () => fetchPredictionExplanation(selectedRunId!),
    enabled: Boolean(selectedRunId),
    retry: 1,
  })

  const alertParam = alertFilter === 'all' ? undefined : alertFilter === 'true'
  const riskParam = riskFilter === 'all' ? undefined : (riskFilter as RiskBand)
  const sortParam: 'row' | 'probability' = sortOption === 'row-asc' ? 'row' : 'probability'
  const orderParam: 'asc' | 'desc' = sortOption === 'probability-desc' ? 'desc' : 'asc'

  const detailQuery = useQuery({
    queryKey: ['batch', batchId, page, alertParam, riskParam, sortParam, orderParam],
    queryFn: () =>
      fetchBatchDetail(batchId, {
        limit: PAGE_SIZE,
        offset: page * PAGE_SIZE,
        alert: alertParam,
        risk_band: riskParam,
        sort: sortParam,
        order: orderParam,
      }),
    enabled: Boolean(batchId),
  })

  const batch = detailQuery.data?.batch
  useDocumentTitle(batch ? `${batch.filename} — Batch — MachineWatch` : 'Batch Detail — MachineWatch')

  const deleteMutation = useMutation({
    mutationFn: () => deleteBatch(batchId),
    onSuccess: async () => {
      await queryClient.invalidateQueries({ queryKey: ['batches'] })
      navigate('/batches', { replace: true })
    },
    onError: (err) => {
      setActionError(
        err instanceof ApiClientError ? err.message : 'Failed to delete batch. Please retry.',
      )
    },
  })

  const handleExport = async (): Promise<void> => {
    if (!batch) {
      return
    }
    setActionError(null)
    setExporting(true)
    try {
      await downloadCsvWithAuth(`/api/v1/batches/${batch.id}/export.csv`, batch.filename)
    } catch (err) {
      setActionError(err instanceof ApiClientError ? err.message : 'Failed to export CSV results.')
    } finally {
      setExporting(false)
    }
  }

  if (detailQuery.isLoading) {
    return (
      <div className="card skeleton-stack" aria-busy="true" aria-label="Loading batch details">
        <div className="skeleton-line" />
        <div className="skeleton-line" />
        <div className="skeleton-line" />
      </div>
    )
  }

  if (detailQuery.isError || !detailQuery.data || !batch) {
    const errMsg =
      detailQuery.error instanceof ApiClientError
        ? detailQuery.error.message
        : 'Batch could not be loaded.'
    return (
      <div className="page-stack">
        <div className="banner banner-error" role="alert">
          <span>{errMsg}</span>
          <Link to="/batches" className="btn btn-secondary btn-sm">
            Back to batches
          </Link>
        </div>
      </div>
    )
  }

  const totalMatching = detailQuery.data.total_rows_matching
  const items = detailQuery.data.items
  const startRow = totalMatching === 0 ? 0 : page * PAGE_SIZE + 1
  const endRow = Math.min((page + 1) * PAGE_SIZE, totalMatching)
  const hasPrev = page > 0
  const hasNext = (page + 1) * PAGE_SIZE < totalMatching

  const { low, medium, high } = batch.risk_band_counts
  const scoredTotal = Math.max(1, low + medium + high)
  const lowPct = Math.round((low / scoredTotal) * 100)
  const medPct = Math.round((medium / scoredTotal) * 100)
  const highPct = Math.max(0, 100 - lowPct - medPct)

  return (
    <div className="page-stack">
      <section className="page-intro">
        <div className="card-header-row" style={{ marginBottom: 0 }}>
          <div>
            <h1 className="mono">{batch.filename}</h1>
            <p className="muted">
              Scored {new Date(batch.created_at).toLocaleString()} · Model{' '}
              <span className="mono">{batch.model_version}</span>
            </p>
          </div>
          <div className="preset-actions">
            <Link to="/batches" className="btn btn-secondary">
              <ArrowLeft size={16} aria-hidden="true" />
              <span>All batches</span>
            </Link>
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => void handleExport()}
              disabled={exporting || batch.scored_rows === 0}
            >
              <Download size={16} aria-hidden="true" />
              <span>{exporting ? 'Exporting...' : 'Download results (CSV)'}</span>
            </button>
            {confirmDelete ? (
              <div className="inline-confirm" role="group" aria-label="Confirm deleting this batch">
                <button
                  type="button"
                  className="btn btn-danger"
                  onClick={() => deleteMutation.mutate()}
                  disabled={deleteMutation.isPending}
                >
                  {deleteMutation.isPending ? 'Deleting...' : 'Confirm delete'}
                </button>
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => setConfirmDelete(false)}
                  disabled={deleteMutation.isPending}
                >
                  Cancel
                </button>
              </div>
            ) : (
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => {
                  setActionError(null)
                  setConfirmDelete(true)
                }}
              >
                <Trash2 size={16} aria-hidden="true" />
                <span>Delete batch</span>
              </button>
            )}
          </div>
        </div>
      </section>

      {actionError && (
        <div className="banner banner-error" role="alert">
          <span>{actionError}</span>
        </div>
      )}

      <section className="summary-cards-grid" aria-label="Batch summary metrics">
        <div className="card metric-card">
          <dt>Total rows</dt>
          <dd className="mono">{batch.total_rows}</dd>
        </div>
        <div className="card metric-card">
          <dt>Scored rows</dt>
          <dd className="mono">{batch.scored_rows}</dd>
        </div>
        <div className="card metric-card">
          <dt>Invalid rows</dt>
          <dd className="mono">{batch.invalid_rows}</dd>
        </div>
        <div className="card metric-card">
          <dt>Alerts triggered</dt>
          <dd className="mono">{batch.alert_count}</dd>
        </div>
      </section>

      {batch.scored_rows > 0 && (
        <section className="card" aria-label="Risk band distribution">
          <h2>Risk band distribution</h2>
          <div className="risk-bar" role="img" aria-label={`Low ${low}, Medium ${medium}, High ${high}`}>
            {low > 0 && (
              <div
                className="risk-bar-seg risk-bar-low"
                style={{ width: `${(low / scoredTotal) * 100}%` }}
              />
            )}
            {medium > 0 && (
              <div
                className="risk-bar-seg risk-bar-medium"
                style={{ width: `${(medium / scoredTotal) * 100}%` }}
              />
            )}
            {high > 0 && (
              <div
                className="risk-bar-seg risk-bar-high"
                style={{ width: `${(high / scoredTotal) * 100}%` }}
              />
            )}
          </div>
          <div className="risk-bar-legend">
            <span>
              <span className="legend-swatch risk-bar-low" aria-hidden="true" />
              Low risk: <strong className="mono">{low}</strong> ({lowPct}%)
            </span>
            <span>
              <span className="legend-swatch risk-bar-medium" aria-hidden="true" />
              Medium risk: <strong className="mono">{medium}</strong> ({medPct}%)
            </span>
            <span>
              <span className="legend-swatch risk-bar-high" aria-hidden="true" />
              High risk: <strong className="mono">{high}</strong> ({highPct}%)
            </span>
          </div>
        </section>
      )}

      {batch.invalid_rows > 0 && (
        <section className="card" aria-label="Invalid CSV rows">
          <div className="card-header-row" style={{ marginBottom: errorsExpanded ? 'var(--space-4)' : 0 }}>
            <div>
              <h2>Invalid rows ({batch.invalid_rows})</h2>
              {batch.invalid_rows > batch.errors.length && (
                <p className="muted" style={{ margin: '0.25rem 0 0' }}>
                  Showing the first {batch.errors.length} of {batch.invalid_rows} validation errors.
                </p>
              )}
            </div>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              aria-expanded={errorsExpanded}
              onClick={() => setErrorsExpanded((prev) => !prev)}
            >
              {errorsExpanded ? (
                <ChevronDown size={16} aria-hidden="true" />
              ) : (
                <ChevronRight size={16} aria-hidden="true" />
              )}
              <span>{errorsExpanded ? 'Hide invalid rows' : 'Show invalid rows'}</span>
            </button>
          </div>

          {errorsExpanded && (
            <div className="table-scroll">
              <table className="data-table">
                <caption>CSV row validation errors recorded for this batch</caption>
                <thead>
                  <tr>
                    <th scope="col">CSV row</th>
                    <th scope="col">Field</th>
                    <th scope="col">Error</th>
                  </tr>
                </thead>
                <tbody>
                  {batch.errors.map((errItem, idx) => (
                    <tr key={`${errItem.row}-${errItem.field}-${idx}`}>
                      <td className="mono">{errItem.row}</td>
                      <td className="mono">{errItem.field}</td>
                      <td>{errItem.message}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      <section className="card" aria-label="Scored rows filters">
        <div className="filters-row">
          <div className="field">
            <label htmlFor="batch-filter-alert">Alert</label>
            <select
              id="batch-filter-alert"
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
            <label htmlFor="batch-filter-risk">Risk band</label>
            <select
              id="batch-filter-risk"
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
            <label htmlFor="batch-sort">Sort</label>
            <select
              id="batch-sort"
              value={sortOption}
              onChange={(e) => {
                setSortOption(e.target.value as SortOption)
                setPage(0)
              }}
            >
              <option value="probability-desc">Probability (high to low)</option>
              <option value="probability-asc">Probability (low to high)</option>
              <option value="row-asc">CSV row order</option>
            </select>
          </div>
        </div>
      </section>

      <section className="card" aria-label="Scored rows table">
        {items.length === 0 ? (
          <div className="state-box">
            <p className="empty-title">No scored rows match these filters</p>
            <p className="muted">
              {batch.scored_rows === 0
                ? 'All rows in this CSV failed validation.'
                : 'Reset filters to inspect all scored rows.'}
            </p>
          </div>
        ) : (
          <>
            <div className="table-scroll">
              <table className="data-table">
                <caption>
                  Showing {startRow}-{endRow} of {totalMatching} matching scored rows
                </caption>
                <thead>
                  <tr>
                    <th scope="col">Row</th>
                    <th scope="col">Run label</th>
                    <th scope="col">Machine</th>
                    <th scope="col">Type</th>
                    <th scope="col">Probability</th>
                    <th scope="col">Risk</th>
                    <th scope="col">Alert</th>
                    <th scope="col">Power (W)</th>
                    <th scope="col">ΔT (K)</th>
                    <th scope="col">Wear (min)</th>
                    <th scope="col">Explain</th>
                  </tr>
                </thead>
                <tbody>
                  {items.map((row) => (
                    <tr key={row.id}>
                      <td className="mono">{row.row_number ?? '-'}</td>
                      <td>{row.run_label || '-'}</td>
                      <td>{row.machine_name || 'Unassigned'}</td>
                      <td className="mono">{row.type}</td>
                      <td className="mono">{(row.failure_probability * 100).toFixed(1)}%</td>
                      <td>
                        <RiskBadge band={row.risk_band} />
                      </td>
                      <td>{row.alert ? 'Yes' : 'No'}</td>
                      <td className="mono">{row.derived_features.power_w.toFixed(1)}</td>
                      <td className="mono">{row.derived_features.temp_diff_k.toFixed(1)}</td>
                      <td className="mono">{row.tool_wear_min}</td>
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
                aria-label="Batch row explanation"
                aria-live="polite"
              >
                <div className="card-header-row" style={{ marginBottom: 'var(--space-2)' }}>
                  <h2 style={{ fontSize: 'var(--text-base)' }}>
                    Explanation for row <span className="mono">{selectedRunId.slice(0, 8)}</span>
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
                        : 'Could not compute explanation for this row.'}
                    </span>
                  </div>
                ) : explanationQuery.data ? (
                  <WhyThisScorePanel contributions={explanationQuery.data.contributions} compact />
                ) : null}
              </section>
            )}

            <div className="pagination-row">
              <p className="muted">
                Showing {startRow}-{endRow} of {totalMatching}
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

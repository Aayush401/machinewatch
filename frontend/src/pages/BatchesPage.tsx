import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Download, Plus, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router-dom'

import { ApiClientError, deleteBatch, downloadCsvWithAuth, fetchBatches } from '../api/client'
import { useDocumentTitle } from '../hooks/useDocumentTitle'

const PAGE_SIZE = 10
const MAX_BATCHES_QUOTA = 20

export function BatchesPage() {
  useDocumentTitle('CSV Batches — MachineWatch')
  const queryClient = useQueryClient()
  const [page, setPage] = useState(0)
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null)
  const [actionError, setActionError] = useState<string | null>(null)
  const [downloadingTemplate, setDownloadingTemplate] = useState(false)

  const batchesQuery = useQuery({
    queryKey: ['batches', page],
    queryFn: () => fetchBatches(PAGE_SIZE, page * PAGE_SIZE),
  })

  const deleteMutation = useMutation({
    mutationFn: (batchId: string) => deleteBatch(batchId),
    onSuccess: async () => {
      setConfirmDeleteId(null)
      setActionError(null)
      await queryClient.invalidateQueries({ queryKey: ['batches'] })
      if (batchesQuery.data && batchesQuery.data.items.length === 1 && page > 0) {
        setPage((p) => Math.max(0, p - 1))
      }
    },
    onError: (err) => {
      const msg =
        err instanceof ApiClientError ? err.message : 'Failed to delete batch. Please retry.'
      setActionError(msg)
    },
  })

  const handleDownloadTemplate = async (): Promise<void> => {
    setActionError(null)
    setDownloadingTemplate(true)
    try {
      await downloadCsvWithAuth('/api/v1/batches/template.csv', 'machinewatch-batch-template.csv')
    } catch (err) {
      setActionError(
        err instanceof ApiClientError ? err.message : 'Failed to download CSV template.',
      )
    } finally {
      setDownloadingTemplate(false)
    }
  }

  const total = batchesQuery.data?.total ?? 0
  const items = batchesQuery.data?.items ?? []
  const startRow = total === 0 ? 0 : page * PAGE_SIZE + 1
  const endRow = Math.min((page + 1) * PAGE_SIZE, total)
  const hasPrev = page > 0
  const hasNext = (page + 1) * PAGE_SIZE < total

  const loadError =
    batchesQuery.error instanceof ApiClientError
      ? batchesQuery.error.message
      : 'Failed to load batch history.'

  return (
    <div className="page-stack">
      <section className="page-intro">
        <div className="card-header-row" style={{ marginBottom: 0 }}>
          <div>
            <h1>CSV batch scoring</h1>
            <p className="muted">
              Upload comma-separated telemetry files (up to 1,000 rows, 512 KB), review risk
              distributions, and export annotated CSV results.
            </p>
          </div>
          <div className="preset-actions">
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => void handleDownloadTemplate()}
              disabled={downloadingTemplate}
            >
              <Download size={16} aria-hidden="true" />
              <span>{downloadingTemplate ? 'Downloading...' : 'Download template'}</span>
            </button>
            <Link to="/batches/new" className="btn btn-primary">
              <Plus size={16} aria-hidden="true" />
              <span>Upload CSV</span>
            </Link>
          </div>
        </div>
      </section>

      {actionError && (
        <div className="banner banner-error" role="alert">
          <span>{actionError}</span>
        </div>
      )}

      <section className="card" aria-label="Saved CSV batches">
        <div className="card-header-row">
          <h2>Your batches</h2>
          <span className="muted mono">
            {total} / {MAX_BATCHES_QUOTA} stored batches
          </span>
        </div>

        {batchesQuery.isLoading ? (
          <div className="skeleton-stack" aria-busy="true" aria-label="Loading batches">
            <div className="skeleton-line" />
            <div className="skeleton-line" />
            <div className="skeleton-line" />
          </div>
        ) : batchesQuery.isError ? (
          <div className="banner banner-error" role="alert">
            <span>{loadError}</span>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => void batchesQuery.refetch()}
            >
              Retry
            </button>
          </div>
        ) : items.length === 0 ? (
          <div className="state-box">
            <p className="empty-title">No CSV batches scored yet</p>
            <p className="muted">
              Download the starter template or upload a CSV file with up to 1,000 telemetry rows.
            </p>
            <Link to="/batches/new" className="btn btn-primary btn-sm">
              Upload your first CSV
            </Link>
          </div>
        ) : (
          <>
            <div className="table-scroll">
              <table className="data-table">
                <caption>
                  Showing {startRow}-{endRow} of {total} scored batches
                </caption>
                <thead>
                  <tr>
                    <th scope="col">Filename</th>
                    <th scope="col">Created</th>
                    <th scope="col">Total</th>
                    <th scope="col">Scored</th>
                    <th scope="col">Invalid</th>
                    <th scope="col">Alerts</th>
                    <th scope="col">Model</th>
                    <th scope="col">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {items.map((batch) => {
                    const isConfirming = confirmDeleteId === batch.id
                    const isDeleting =
                      deleteMutation.isPending && deleteMutation.variables === batch.id
                    return (
                      <tr key={batch.id}>
                        <td className="mono">
                          <Link to={`/batches/${batch.id}`}>{batch.filename}</Link>
                        </td>
                        <td className="mono">{new Date(batch.created_at).toLocaleString()}</td>
                        <td className="mono">{batch.total_rows}</td>
                        <td className="mono">{batch.scored_rows}</td>
                        <td className="mono">{batch.invalid_rows}</td>
                        <td className="mono">{batch.alert_count}</td>
                        <td className="mono">{batch.model_version}</td>
                        <td>
                          {isConfirming ? (
                            <div
                              className="inline-confirm"
                              role="group"
                              aria-label={`Confirm deleting ${batch.filename}`}
                            >
                              <button
                                type="button"
                                className="btn btn-danger btn-sm"
                                onClick={() => deleteMutation.mutate(batch.id)}
                                disabled={isDeleting}
                              >
                                {isDeleting ? 'Deleting...' : 'Confirm delete'}
                              </button>
                              <button
                                type="button"
                                className="btn btn-secondary btn-sm"
                                onClick={() => setConfirmDeleteId(null)}
                                disabled={isDeleting}
                              >
                                Cancel
                              </button>
                            </div>
                          ) : (
                            <div className="inline-actions">
                              <Link
                                to={`/batches/${batch.id}`}
                                className="btn btn-secondary btn-sm"
                              >
                                View
                              </Link>
                              <button
                                type="button"
                                className="btn btn-secondary btn-sm"
                                onClick={() => {
                                  setActionError(null)
                                  setConfirmDeleteId(batch.id)
                                }}
                                aria-label={`Delete ${batch.filename}`}
                              >
                                <Trash2 size={14} aria-hidden="true" />
                                <span>Delete</span>
                              </button>
                            </div>
                          )}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>

            <div className="pagination-row">
              <p className="muted">
                Showing {startRow}-{endRow} of {total}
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

import { useQuery } from '@tanstack/react-query'
import { useState } from 'react'

import { ApiClientError, fetchMyAudit } from '../api/client'
import { useDocumentTitle } from '../hooks/useDocumentTitle'

const PAGE_SIZE = 20

const ACTION_LABELS: Record<string, string> = {
  'user.register': 'Account created',
  'auth.login.success': 'Signed in',
  'auth.login.failure': 'Failed sign-in attempt',
  'prediction.create': 'Saved telemetry run',
}

export function ActivityPage() {
  useDocumentTitle('My Activity — MachineWatch')
  const [page, setPage] = useState(0)

  const auditQuery = useQuery({
    queryKey: ['audit', page],
    queryFn: () => fetchMyAudit(PAGE_SIZE, page * PAGE_SIZE),
  })

  const total = auditQuery.data?.total ?? 0
  const items = auditQuery.data?.items ?? []
  const startRow = total === 0 ? 0 : page * PAGE_SIZE + 1
  const endRow = Math.min((page + 1) * PAGE_SIZE, total)
  const hasPrev = page > 0
  const hasNext = (page + 1) * PAGE_SIZE < total

  const errorMessage =
    auditQuery.error instanceof ApiClientError
      ? auditQuery.error.message
      : 'Failed to load activity log.'

  return (
    <div className="page-stack">
      <section className="page-intro">
        <h1>My activity</h1>
        <p className="muted">
          Security and scoring audit events for your account only (no passwords, tokens, or IPs are
          stored).
        </p>
      </section>

      <section className="card">
        {auditQuery.isLoading ? (
          <div className="skeleton-stack" aria-busy="true" aria-label="Loading activity">
            <div className="skeleton-line" />
            <div className="skeleton-line" />
            <div className="skeleton-line" />
          </div>
        ) : auditQuery.isError ? (
          <div className="state-box" role="alert">
            <p>{errorMessage}</p>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => void auditQuery.refetch()}
            >
              Retry
            </button>
          </div>
        ) : items.length === 0 ? (
          <div className="state-box">
            <p className="empty-title">No activity recorded yet.</p>
          </div>
        ) : (
          <>
            <div
              className="table-scroll"
              tabIndex={0}
              role="region"
              aria-label="Account activity table"
            >
              <table className="data-table">
                <caption>
                  Account audit events (showing {startRow}–{endRow} of {total})
                </caption>
                <thead>
                  <tr>
                    <th scope="col">Time</th>
                    <th scope="col">Event</th>
                    <th scope="col">Action key</th>
                    <th scope="col">Entity</th>
                    <th scope="col">Details</th>
                  </tr>
                </thead>
                <tbody>
                  {items.map((entry) => (
                    <tr key={entry.id}>
                      <td className="mono">{new Date(entry.created_at).toLocaleString()}</td>
                      <td>{ACTION_LABELS[entry.action] ?? entry.action}</td>
                      <td className="mono">{entry.action}</td>
                      <td className="mono">
                        {entry.entity_type ? `${entry.entity_type}:${entry.entity_id ?? '-'}` : '-'}
                      </td>
                      <td className="mono">
                        {Object.keys(entry.details).length > 0
                          ? JSON.stringify(entry.details)
                          : '-'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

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

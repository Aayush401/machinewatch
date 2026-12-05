import { useState, type ReactNode } from 'react'

interface ChartCardProps {
  title: string
  subtitle?: string
  caption?: string
  tableCaption: string
  tableHeaders: string[]
  tableRows: Array<Array<string | number>>
  compact?: boolean
  children: ReactNode
}

export function ChartCard({
  title,
  subtitle,
  caption,
  tableCaption,
  tableHeaders,
  tableRows,
  compact = false,
  children,
}: ChartCardProps) {
  const [showTable, setShowTable] = useState(false)

  return (
    <section className={compact ? 'chart-compact-wrap' : 'card'} aria-label={title}>
      <div className={compact ? 'chart-compact-header' : 'card-header-row'}>
        <div>
          {compact ? <h3>{title}</h3> : <h2>{title}</h2>}
          {subtitle && <p className="muted chart-subtitle">{subtitle}</p>}
        </div>
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          aria-pressed={showTable}
          onClick={() => setShowTable((prev) => !prev)}
        >
          {showTable ? 'View as chart' : 'View as table'}
        </button>
      </div>

      {showTable ? (
        <div className="table-scroll" tabIndex={0} role="region" aria-label={`${title} data table`}>
          <table className="data-table">
            <caption>{tableCaption}</caption>
            <thead>
              <tr>
                {tableHeaders.map((hdr) => (
                  <th key={hdr} scope="col">
                    {hdr}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {tableRows.length === 0 ? (
                <tr>
                  <td colSpan={tableHeaders.length} className="muted">
                    No rows recorded in this period.
                  </td>
                </tr>
              ) : (
                tableRows.map((row, rowIdx) => (
                  <tr key={rowIdx}>
                    {row.map((cell, cellIdx) => (
                      <td key={cellIdx} className={typeof cell === 'number' ? 'mono' : undefined}>
                        {cell}
                      </td>
                    ))}
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      ) : (
        <>
          {children}
          {caption && <p className="muted chart-caption">{caption}</p>}
        </>
      )}
    </section>
  )
}

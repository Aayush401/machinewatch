import { useQuery } from '@tanstack/react-query'

import { ApiClientError, fetchModelMetadata } from '../api/client'
import { BarChart } from '../components/charts/BarChart'
import { formatDecimal } from '../components/charts/chartFormat'
import { useDocumentTitle } from '../hooks/useDocumentTitle'
import type { MetricWithCI } from '../types/api'

function formatCI(metric: MetricWithCI): string {
  return `${metric.value.toFixed(4)} (95% CI: ${metric.ci_low.toFixed(4)}–${metric.ci_high.toFixed(4)})`
}

export function ModelPage() {
  useDocumentTitle('Model Card & Evidence — MachineWatch')
  const modelQuery = useQuery({
    queryKey: ['model-metadata'],
    queryFn: fetchModelMetadata,
  })

  if (modelQuery.isLoading) {
    return (
      <div className="page-stack">
        <section className="page-intro">
          <h1>Model card & locked test performance</h1>
        </section>
        <div className="card skeleton-stack" aria-busy="true" aria-label="Loading model metadata">
          <div className="skeleton-line" />
          <div className="skeleton-line" />
          <div className="skeleton-line" />
        </div>
      </div>
    )
  }

  if (modelQuery.isError || !modelQuery.data) {
    const msg =
      modelQuery.error instanceof ApiClientError
        ? modelQuery.error.message
        : 'Unable to load model metadata.'
    return (
      <div className="page-stack">
        <section className="page-intro">
          <h1>Model card & locked test performance</h1>
        </section>
        <div className="card state-box" role="alert">
          <p>{msg}</p>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => void modelQuery.refetch()}
          >
            Retry
          </button>
        </div>
      </div>
    )
  }

  const { summary, caveat, feature_set, headline_test_metrics } = modelQuery.data

  return (
    <div className="page-stack">
      <section className="page-intro">
        <h1>Model card & locked test performance</h1>
        <p className="muted">
          Version <span className="mono">{summary.model_version}</span> ({feature_set} feature set)
          evaluated once on {summary.test_rows.toLocaleString()} held-out test runs (
          <strong>{summary.test_failures} failures in the test set</strong>,{' '}
          {(summary.test_base_rate * 100).toFixed(2)}% base rate).
        </p>
      </section>

      <section className="card" aria-labelledby="test-metrics-heading">
        <div className="card-header-row">
          <h2 id="test-metrics-heading">Locked test metrics (with 95% block-bootstrap CIs)</h2>
          <span className="pill">
            Chosen threshold: <span className="mono">{summary.threshold.toFixed(4)}</span>
          </span>
        </div>

        <dl className="metrics-grid">
          <div className="metric-card">
            <dt>PR-AUC</dt>
            <dd className="mono">{formatCI(summary.test_pr_auc)}</dd>
          </div>
          <div className="metric-card">
            <dt>ROC-AUC</dt>
            <dd className="mono">{formatCI(summary.test_roc_auc)}</dd>
          </div>
          <div className="metric-card">
            <dt>Brier score</dt>
            <dd className="mono">{formatCI(summary.test_brier)}</dd>
          </div>
          <div className="metric-card">
            <dt>Recall @ threshold</dt>
            <dd className="mono">{formatCI(summary.test_recall)}</dd>
          </div>
          <div className="metric-card">
            <dt>Precision @ threshold</dt>
            <dd className="mono">{formatCI(summary.test_precision)}</dd>
          </div>
          <div className="metric-card">
            <dt>Calibration ECE (10 bins)</dt>
            <dd className="mono">{headline_test_metrics.ece ?? '-'}</dd>
          </div>
        </dl>

        <div className="caveat-box" role="note">
          <h3>Limitations & synthetic-data caveat</h3>
          <p>{caveat}</p>
        </div>
      </section>

      <section className="card" aria-labelledby="glossary-heading">
        <h2 id="glossary-heading">Plain-language metric guide</h2>
        <dl className="glossary-list">
          <div>
            <dt>PR-AUC (Precision-Recall Area Under Curve)</dt>
            <dd>
              Summarizes how well the model ranks true failures ahead of normal runs across all
              thresholds. Because failures are rare (about 2%), PR-AUC is much stricter and more
              informative than accuracy or ROC-AUC.
            </dd>
          </div>
          <div>
            <dt>Recall</dt>
            <dd>
              Out of all actual machine failures, the fraction the model catches at the chosen
              alert threshold. Higher recall means fewer missed breakdowns.
            </dd>
          </div>
          <div>
            <dt>Precision</dt>
            <dd>
              Out of all alerts raised by the model, the fraction that are genuine failures rather
              than false alarms.
            </dd>
          </div>
        </dl>
      </section>

      <section className="card validation-section" aria-labelledby="val-grid-heading">
        <div className="card-header-row">
          <h2 id="val-grid-heading">Validation threshold table (not test results)</h2>
          <span className="pill pill-muted">Validation split only (45 failures)</span>
        </div>
        <p className="muted">
          These operating thresholds were chosen strictly on validation predictions under demo
          FN:FP cost ratios before inspecting the test split.
        </p>

        <div
          className="table-scroll"
          tabIndex={0}
          role="region"
          aria-label="Validation threshold table"
        >
          <table className="data-table">
            <caption>Validation cost-sensitivity grid (not test results)</caption>
            <thead>
              <tr>
                <th scope="col">Cost ratio (FN:FP)</th>
                <th scope="col">Threshold</th>
                <th scope="col">Total cost</th>
                <th scope="col">Exp. cost / run</th>
                <th scope="col">TP / FP / FN</th>
                <th scope="col">Precision</th>
                <th scope="col">Recall</th>
              </tr>
            </thead>
            <tbody>
              {summary.validation_threshold_grid.map((row) => (
                <tr key={row.cost_ratio}>
                  <td>{row.cost_ratio}</td>
                  <td className="mono">{row.threshold.toFixed(6)}</td>
                  <td className="mono">{row.total_cost}</td>
                  <td className="mono">{row.expected_cost_per_run.toFixed(4)}</td>
                  <td className="mono">
                    {row.tp} / {row.fp} / {row.fn}
                  </td>
                  <td className="mono">{row.precision.toFixed(4)}</td>
                  <td className="mono">{row.recall.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="card" aria-labelledby="global-imp-heading">
        <div className="card-header-row">
          <div>
            <h2 id="global-imp-heading">Offline global feature importance</h2>
            <p className="muted">
              Measured descriptively on validation data ({modelQuery.data.global_importance.val_rows}{' '}
              rows; 20 permutation repeats, seed {modelQuery.data.global_importance.seed}). Correlated
              features share importance, and TreeSHAP values are in log-odds—describing the model,
              not physical causality.
            </p>
          </div>
          <span className="pill pill-muted">Validation split only</span>
        </div>

        <div className="dashboard-charts-grid">
          <BarChart
            title="Raw-input permutation importance (PR-AUC drop)"
            subtitle={`Baseline validation PR-AUC ${modelQuery.data.global_importance.baseline_pr_auc.toFixed(4)}`}
            caption="Raw columns were permuted before computing physics features so derived interactions moved jointly."
            items={modelQuery.data.global_importance.permutation_importance.map((item) => ({
              key: item.feature,
              label: item.label,
              value: Math.max(0, item.pr_auc_drop_mean),
              note: `std ${item.pr_auc_drop_std.toFixed(4)}`,
            }))}
            valueColumnLabel="PR-AUC drop"
            tone="accent"
            valueFormatter={(val) => val.toFixed(3)}
          />

          <BarChart
            title="Mean |TreeSHAP| contribution (log-odds)"
            subtitle="Magnitude across 2,000 validation rows"
            caption="Mean absolute log-odds contribution per transformed model feature."
            items={modelQuery.data.global_importance.mean_abs_treeshap.map((item) => ({
              key: item.feature,
              label: item.label,
              value: item.mean_abs_contribution,
            }))}
            valueColumnLabel="Mean |log-odds|"
            tone="high"
            valueFormatter={(val) => val.toFixed(3)}
          />
        </div>
      </section>

      <section className="card validation-section" aria-labelledby="robustness-heading">
        <div className="card-header-row">
          <h2 id="robustness-heading">Covariate shift robustness checks (validation split)</h2>
          <span className="pill pill-muted">
            {modelQuery.data.robustness.val_failures} validation failures /{' '}
            {modelQuery.data.robustness.val_rows} rows
          </span>
        </div>

        <div className="caveat-box" style={{ marginTop: 0, marginBottom: 'var(--space-4)' }}>
          <h3>Validation-only caveat (noisy small sample)</h3>
          <p>
            These shift scenarios use the synthetic 2,000-row validation split containing only{' '}
            <strong>{modelQuery.data.robustness.val_failures} failure events</strong>, so recall
            and precision changes are noisy (each failure is ~2.2 percentage points). Locked test
            data was never touched for robustness or explanation runs.
          </p>
        </div>

        <div
          className="table-scroll"
          tabIndex={0}
          role="region"
          aria-label="Validation robustness shift table"
        >
          <table className="data-table">
            <caption>
              Single-shift sensitivity at threshold {modelQuery.data.robustness.threshold.toFixed(4)}{' '}
              ({modelQuery.data.docs})
            </caption>
            <thead>
              <tr>
                <th scope="col">Shift scenario</th>
                <th scope="col">PR-AUC</th>
                <th scope="col">Recall</th>
                <th scope="col">Precision</th>
                <th scope="col">Alert rate</th>
                <th scope="col">TP / FP / FN</th>
              </tr>
            </thead>
            <tbody>
              {modelQuery.data.robustness.scenarios.map((row) => (
                <tr key={row.scenario}>
                  <td title={row.description}>{row.label}</td>
                  <td className="mono">
                    {row.pr_auc.toFixed(4)} ({row.delta_pr_auc >= 0 ? '+' : ''}
                    {row.delta_pr_auc.toFixed(4)})
                  </td>
                  <td className="mono">
                    {row.recall.toFixed(4)} ({row.delta_recall >= 0 ? '+' : ''}
                    {row.delta_recall.toFixed(4)})
                  </td>
                  <td className="mono">
                    {row.precision.toFixed(4)} ({row.delta_precision >= 0 ? '+' : ''}
                    {row.delta_precision.toFixed(4)})
                  </td>
                  <td className="mono">{formatDecimal(row.alert_rate * 100)}%</td>
                  <td className="mono">
                    {row.tp} / {row.fp} / {row.fn}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  )
}

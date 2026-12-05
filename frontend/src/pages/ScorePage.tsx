import { zodResolver } from '@hookform/resolvers/zod'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { useForm } from 'react-hook-form'

import { ApiClientError, fetchMachines, postPrediction } from '../api/client'
import { RiskBadge } from '../components/RiskBadge'
import { WhyThisScorePanel } from '../components/WhyThisScorePanel'
import { useDocumentTitle } from '../hooks/useDocumentTitle'
import {
  NORMAL_RUN_EXAMPLE,
  RISKY_RUN_EXAMPLE,
  runInputSchema,
  type RunInputFormValues,
  type RunInputParsedValues,
} from '../schemas/runInput'
import type { PredictionRecord } from '../types/api'

const VALID_FORM_FIELDS = new Set<keyof RunInputFormValues>([
  'type',
  'air_temperature_k',
  'process_temperature_k',
  'rotational_speed_rpm',
  'torque_nm',
  'tool_wear_min',
  'machine_id',
])

export function ScorePage() {
  useDocumentTitle('Log a Run — MachineWatch')
  const queryClient = useQueryClient()
  const [result, setResult] = useState<PredictionRecord | null>(null)
  const [serverBannerError, setServerBannerError] = useState<string | null>(null)

  const machinesQuery = useQuery({
    queryKey: ['machines'],
    queryFn: fetchMachines,
    retry: 1,
  })

  const {
    register,
    handleSubmit,
    reset,
    setError,
    formState: { errors },
  } = useForm<RunInputFormValues, unknown, RunInputParsedValues>({
    resolver: zodResolver(runInputSchema),
    defaultValues: NORMAL_RUN_EXAMPLE,
    mode: 'onBlur',
  })

  const mutation = useMutation({
    mutationFn: postPrediction,
    onSuccess: (data) => {
      setServerBannerError(null)
      setResult(data)
      void queryClient.invalidateQueries({ queryKey: ['predictions'] })
    },
    onError: (err) => {
      if (err instanceof ApiClientError) {
        if (err.status === 422) {
          let assignedField = false
          for (const [field, msg] of Object.entries(err.fieldErrors)) {
            if (VALID_FORM_FIELDS.has(field as keyof RunInputFormValues)) {
              setError(field as keyof RunInputFormValues, {
                type: 'server',
                message: msg,
              })
              assignedField = true
            }
          }
          setServerBannerError(
            assignedField ? 'Please fix the highlighted validation errors.' : err.message,
          )
          return
        }
        setServerBannerError(err.message)
        return
      }
      setServerBannerError('Unexpected error while scoring run.')
    },
  })

  const onSubmit = (values: RunInputParsedValues): void => {
    setServerBannerError(null)
    mutation.mutate({
      type: values.type,
      air_temperature_k: values.air_temperature_k,
      process_temperature_k: values.process_temperature_k,
      rotational_speed_rpm: values.rotational_speed_rpm,
      torque_nm: values.torque_nm,
      tool_wear_min: values.tool_wear_min,
      machine_id: values.machine_id,
    })
  }

  const fillExample = (preset: RunInputFormValues): void => {
    setServerBannerError(null)
    reset(preset)
  }

  const warningEntries = result ? Object.entries(result.warnings) : []

  return (
    <div className="page-stack">
      <section className="page-intro">
        <h1>Score a machine run</h1>
        <p className="muted">
          Enter instantaneous sensor telemetry to estimate machine failure probability using the
          locked LightGBM PHYSICS model.
        </p>
      </section>

      <div className="score-grid">
        <section className="card" aria-labelledby="score-form-heading">
          <div className="card-header-row">
            <h2 id="score-form-heading">Telemetry input</h2>
            <div className="preset-actions">
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => fillExample(NORMAL_RUN_EXAMPLE)}
              >
                Example: normal run
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => fillExample(RISKY_RUN_EXAMPLE)}
              >
                Example: risky run
              </button>
            </div>
          </div>

          {serverBannerError && (
            <div className="banner banner-error" role="alert">
              <span>{serverBannerError}</span>
            </div>
          )}

          <form onSubmit={handleSubmit(onSubmit)} noValidate className="form-grid">
            <div className="field">
              <label htmlFor="type">Machine quality type (L / M / H)</label>
              <select
                id="type"
                aria-invalid={Boolean(errors.type)}
                aria-describedby={errors.type ? 'type-error' : 'type-hint'}
                {...register('type')}
              >
                <option value="L">L — Low quality variant</option>
                <option value="M">M — Medium quality variant</option>
                <option value="H">H — High quality variant</option>
              </select>
              <p id="type-hint" className="field-hint">
                AI4I product variant category.
              </p>
              {errors.type && (
                <p id="type-error" className="field-error" role="alert">
                  {errors.type.message}
                </p>
              )}
            </div>

            <div className="field">
              <label htmlFor="machine_id">Machine (optional)</label>
              <select
                id="machine_id"
                aria-invalid={Boolean(errors.machine_id)}
                aria-describedby={errors.machine_id ? 'machine_id-error' : 'machine_id-hint'}
                {...register('machine_id')}
              >
                <option value="">Unassigned (no machine link)</option>
                {machinesQuery.data?.items.map((machine) => (
                  <option key={machine.id} value={machine.id}>
                    {machine.name} ({machine.machine_type}
                    {machine.is_demo ? ', demo' : ''})
                  </option>
                ))}
              </select>
              <p id="machine_id-hint" className="field-hint">
                {machinesQuery.isError
                  ? 'Machine list unavailable; run can still be scored unassigned.'
                  : 'Associate stored prediction with a demo machine.'}
              </p>
              {errors.machine_id && (
                <p id="machine_id-error" className="field-error" role="alert">
                  {errors.machine_id.message}
                </p>
              )}
            </div>

            <div className="field">
              <label htmlFor="air_temperature_k">Air temperature (K)</label>
              <input
                id="air_temperature_k"
                type="number"
                step="any"
                aria-invalid={Boolean(errors.air_temperature_k)}
                aria-describedby={
                  errors.air_temperature_k
                    ? 'air_temperature_k-error'
                    : 'air_temperature_k-hint'
                }
                {...register('air_temperature_k')}
              />
              <p id="air_temperature_k-hint" className="field-hint">
                Valid range: 250–350 K.
              </p>
              {errors.air_temperature_k && (
                <p id="air_temperature_k-error" className="field-error" role="alert">
                  {errors.air_temperature_k.message}
                </p>
              )}
            </div>

            <div className="field">
              <label htmlFor="process_temperature_k">Process temperature (K)</label>
              <input
                id="process_temperature_k"
                type="number"
                step="any"
                aria-invalid={Boolean(errors.process_temperature_k)}
                aria-describedby={
                  errors.process_temperature_k
                    ? 'process_temperature_k-error'
                    : 'process_temperature_k-hint'
                }
                {...register('process_temperature_k')}
              />
              <p id="process_temperature_k-hint" className="field-hint">
                Valid range: 250–370 K (at least air temp minus 5 K).
              </p>
              {errors.process_temperature_k && (
                <p id="process_temperature_k-error" className="field-error" role="alert">
                  {errors.process_temperature_k.message}
                </p>
              )}
            </div>

            <div className="field">
              <label htmlFor="rotational_speed_rpm">Rotational speed (rpm)</label>
              <input
                id="rotational_speed_rpm"
                type="number"
                step="any"
                aria-invalid={Boolean(errors.rotational_speed_rpm)}
                aria-describedby={
                  errors.rotational_speed_rpm
                    ? 'rotational_speed_rpm-error'
                    : 'rotational_speed_rpm-hint'
                }
                {...register('rotational_speed_rpm')}
              />
              <p id="rotational_speed_rpm-hint" className="field-hint">
                Valid range: 0–10,000 rpm.
              </p>
              {errors.rotational_speed_rpm && (
                <p id="rotational_speed_rpm-error" className="field-error" role="alert">
                  {errors.rotational_speed_rpm.message}
                </p>
              )}
            </div>

            <div className="field">
              <label htmlFor="torque_nm">Torque (Nm)</label>
              <input
                id="torque_nm"
                type="number"
                step="any"
                aria-invalid={Boolean(errors.torque_nm)}
                aria-describedby={errors.torque_nm ? 'torque_nm-error' : 'torque_nm-hint'}
                {...register('torque_nm')}
              />
              <p id="torque_nm-hint" className="field-hint">
                Valid range: 0–200 Nm.
              </p>
              {errors.torque_nm && (
                <p id="torque_nm-error" className="field-error" role="alert">
                  {errors.torque_nm.message}
                </p>
              )}
            </div>

            <div className="field field-full">
              <label htmlFor="tool_wear_min">Tool wear (min)</label>
              <input
                id="tool_wear_min"
                type="number"
                step="any"
                aria-invalid={Boolean(errors.tool_wear_min)}
                aria-describedby={
                  errors.tool_wear_min ? 'tool_wear_min-error' : 'tool_wear_min-hint'
                }
                {...register('tool_wear_min')}
              />
              <p id="tool_wear_min-hint" className="field-hint">
                Valid range: 0–1,000 min.
              </p>
              {errors.tool_wear_min && (
                <p id="tool_wear_min-error" className="field-error" role="alert">
                  {errors.tool_wear_min.message}
                </p>
              )}
            </div>

            <div className="form-submit-row field-full">
              <button type="submit" className="btn btn-primary" disabled={mutation.isPending}>
                {mutation.isPending ? 'Scoring...' : 'Score run'}
              </button>
            </div>
          </form>
        </section>

        <section className="card" aria-labelledby="result-heading" aria-live="polite">
          <h2 id="result-heading">Prediction result</h2>
          {!result ? (
            <p className="muted empty-result">
              Submit telemetry or choose an example preset to score a run and persist it to history.
            </p>
          ) : (
            <div className="result-body">
              <div className="result-headline">
                <div>
                  <span className="metric-label">Failure probability</span>
                  <p className="metric-hero">
                    {(result.failure_probability * 100).toFixed(2)}%
                  </p>
                </div>
                <RiskBadge band={result.risk_band} />
              </div>

              <dl className="kv-list">
                <div className="kv-item">
                  <dt>Alert</dt>
                  <dd>
                    <strong>{result.alert ? 'Yes' : 'No'}</strong>
                  </dd>
                </div>
                <div className="kv-item">
                  <dt>Threshold used</dt>
                  <dd className="mono">{result.threshold_used.toFixed(4)}</dd>
                </div>
                <div className="kv-item">
                  <dt>Model version</dt>
                  <dd className="mono">{result.model_version ?? 'lgbm-physics-v1'}</dd>
                </div>
                <div className="kv-item">
                  <dt>Prediction ID</dt>
                  <dd className="mono truncate">{result.id}</dd>
                </div>
              </dl>

              <div className="warnings-box">
                <h3>Soft range warnings</h3>
                {warningEntries.length === 0 ? (
                  <p className="muted">None — all values are within the training min/max range.</p>
                ) : (
                  <ul className="warnings-list">
                    {warningEntries.map(([field, msg]) => (
                      <li key={field}>
                        <span className="mono">{field}</span>: {msg}
                      </li>
                    ))}
                  </ul>
                )}
              </div>

              {result.contributions && (
                <WhyThisScorePanel contributions={result.contributions} compact />
              )}
            </div>
          )}
        </section>
      </div>
    </div>
  )
}

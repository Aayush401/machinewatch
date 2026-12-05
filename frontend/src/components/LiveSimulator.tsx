import { AlertCircle, ArrowRight, Flame, Gauge, Wrench } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'

import { ApiClientError, postSimulation } from '../api/client'
import { SIMULATOR_PRESETS } from '../data/presets'
import type { MachineType, SimulatePayload, SimulateResponse } from '../types/api'
import { RiskGauge } from './RiskGauge'
import { WhyThisScorePanel } from './WhyThisScorePanel'

interface SliderSpec {
  key: Exclude<keyof SimulatePayload, 'type'>
  label: string
  unit: string
  min: number
  max: number
  step: number
}

const SLIDERS: SliderSpec[] = [
  {
    key: 'air_temperature_k',
    label: 'Air temperature',
    unit: 'K',
    min: 250,
    max: 350,
    step: 0.1,
  },
  {
    key: 'process_temperature_k',
    label: 'Process temperature',
    unit: 'K',
    min: 250,
    max: 370,
    step: 0.1,
  },
  {
    key: 'rotational_speed_rpm',
    label: 'Rotational speed',
    unit: 'rpm',
    min: 0,
    max: 10000,
    step: 1,
  },
  {
    key: 'torque_nm',
    label: 'Torque',
    unit: 'Nm',
    min: 0,
    max: 200,
    step: 0.1,
  },
  {
    key: 'tool_wear_min',
    label: 'Tool wear',
    unit: 'min',
    min: 0,
    max: 1000,
    step: 1,
  },
]

const MACHINE_TYPES: Array<{ value: MachineType; label: string }> = [
  { value: 'L', label: 'L (Low)' },
  { value: 'M', label: 'M (Med)' },
  { value: 'H', label: 'H (High)' },
]

function validateInputs(v: SimulatePayload): string | null {
  if (v.air_temperature_k < 250 || v.air_temperature_k > 350) {
    return 'Air temperature must be between 250 K and 350 K.'
  }
  if (v.process_temperature_k < 250 || v.process_temperature_k > 370) {
    return 'Process temperature must be between 250 K and 370 K.'
  }
  if (v.process_temperature_k < v.air_temperature_k - 5) {
    return 'Process temperature cannot be more than 5 K below air temperature.'
  }
  if (v.rotational_speed_rpm < 0 || v.rotational_speed_rpm > 10000) {
    return 'Rotational speed must be between 0 and 10,000 rpm.'
  }
  if (v.torque_nm < 0 || v.torque_nm > 200) {
    return 'Torque must be between 0 and 200 Nm.'
  }
  if (v.tool_wear_min < 0 || v.tool_wear_min > 1000) {
    return 'Tool wear must be between 0 and 1,000 min.'
  }
  return null
}

export function LiveSimulator() {
  const [values, setValues] = useState<SimulatePayload>(SIMULATOR_PRESETS[0].values)
  const [activePreset, setActivePreset] = useState<string>(SIMULATOR_PRESETS[0].id)
  const [result, setResult] = useState<SimulateResponse | null>(null)
  const [isUpdating, setIsUpdating] = useState(false)
  const [simError, setSimError] = useState<string | null>(null)
  const abortRef = useRef<AbortController | null>(null)

  const validationError = validateInputs(values)

  useEffect(() => {
    if (validationError) {
      abortRef.current?.abort()
      return
    }

    const timer = window.setTimeout(() => {
      abortRef.current?.abort()
      const controller = new AbortController()
      abortRef.current = controller
      setIsUpdating(true)

      void postSimulation(values, controller.signal)
        .then((res) => {
          if (!controller.signal.aborted) {
            setResult(res)
            setSimError(null)
            setIsUpdating(false)
          }
        })
        .catch((err) => {
          if (controller.signal.aborted) {
            return
          }
          setIsUpdating(false)
          if (err instanceof ApiClientError) {
            setSimError(err.message)
          } else {
            setSimError('Unable to run simulation.')
          }
        })
    }, 250)

    return () => {
      window.clearTimeout(timer)
      abortRef.current?.abort()
    }
  }, [values, validationError])

  const displayedError = validationError ?? simError
  const displayedUpdating = !validationError && isUpdating

  const updateNumeric = (key: Exclude<keyof SimulatePayload, 'type'>, raw: string): void => {
    const parsed = Number(raw)
    if (!Number.isFinite(parsed)) {
      return
    }
    setActivePreset('')
    setValues((prev) => ({ ...prev, [key]: parsed }))
  }

  const warningEntries = result ? Object.entries(result.warnings) : []

  return (
    <section
      className="card simulator-card"
      aria-labelledby="simulator-heading"
    >
      <div className="card-header-row">
        <div>
          <h2 id="simulator-heading">Live telemetry simulator</h2>
          <p className="muted sim-subtitle">
            Ephemeral scoring via <span className="mono">POST /api/v1/simulate</span> — nothing is
            saved to History while sliding.
          </p>
        </div>
        <div className="sim-status-slot">
          {displayedUpdating && (
            <span className="pill pill-muted" role="status">
              Updating...
            </span>
          )}
        </div>
      </div>

      <div className="preset-bar" role="group" aria-label="Training data presets">
        {SIMULATOR_PRESETS.map((preset) => (
          <button
            key={preset.id}
            type="button"
            className={activePreset === preset.id ? 'btn btn-primary btn-sm' : 'btn btn-secondary btn-sm'}
            title={preset.description}
            onClick={() => {
              setActivePreset(preset.id)
              setValues(preset.values)
            }}
          >
            {preset.label}
          </button>
        ))}
      </div>

      <p className="honesty-note" role="note">
        <AlertCircle size={15} aria-hidden="true" />
        <span>
          <strong>Known model limitation:</strong> tool-wear failures (TWF) are the model&apos;s
          weak spot — in the locked test evaluation, only <strong>1 of 10</strong> TWF failures was
          detected (<strong>9 missed</strong>, recall <span className="mono">0.1000</span>).
        </span>
      </p>

      <div className="sim-layout">
        <div className="sim-controls">
          <div className="field">
            <span className="field-label-text" id="sim-type-label">
              Machine quality type
            </span>
            <div className="segmented-control" role="group" aria-labelledby="sim-type-label">
              {MACHINE_TYPES.map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  className={values.type === opt.value ? 'seg-btn active' : 'seg-btn'}
                  aria-pressed={values.type === opt.value}
                  onClick={() => {
                    setActivePreset('')
                    setValues((prev) => ({ ...prev, type: opt.value }))
                  }}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          {SLIDERS.map((spec) => {
            const current = values[spec.key]
            const sliderId = `sim-slider-${spec.key}`
            const numberId = `sim-num-${spec.key}`
            return (
              <div key={spec.key} className="sim-slider-row">
                <div className="sim-slider-head">
                  <label htmlFor={sliderId}>
                    {spec.label} ({spec.unit})
                  </label>
                  <input
                    id={numberId}
                    type="number"
                    className="sim-num-input mono"
                    aria-label={`${spec.label} in ${spec.unit}`}
                    min={spec.min}
                    max={spec.max}
                    step={spec.step}
                    value={current}
                    onChange={(e) => updateNumeric(spec.key, e.target.value)}
                  />
                </div>
                <input
                  id={sliderId}
                  type="range"
                  className="sim-range"
                  min={spec.min}
                  max={spec.max}
                  step={spec.step}
                  value={Math.min(spec.max, Math.max(spec.min, current))}
                  aria-valuetext={`${current} ${spec.unit}`}
                  onChange={(e) => updateNumeric(spec.key, e.target.value)}
                />
                <div className="sim-bounds muted mono">
                  <span>
                    {spec.min} {spec.unit}
                  </span>
                  <span>
                    {spec.max} {spec.unit}
                  </span>
                </div>
              </div>
            )
          })}
        </div>

        <div className="sim-output" aria-live="polite">
          {displayedError && (
            <div className="banner banner-error" role="alert">
              <span>{displayedError}</span>
            </div>
          )}

          {result ? (
            <>
              <RiskGauge
                probability={result.failure_probability}
                threshold={result.threshold_used}
                band={result.risk_band}
                isUpdating={displayedUpdating}
              />

              <div className="derived-grid" aria-label="Derived physics features">
                <div className="derived-chip">
                  <span className="derived-label">
                    <Gauge size={14} aria-hidden="true" />
                    <span>Power</span>
                  </span>
                  <strong className="mono">{result.derived_features.power_w.toFixed(0)} W</strong>
                </div>
                <div className="derived-chip">
                  <span className="derived-label">
                    <Flame size={14} aria-hidden="true" />
                    <span>Temp diff</span>
                  </span>
                  <strong className="mono">{result.derived_features.temp_diff_k.toFixed(1)} K</strong>
                </div>
                <div className="derived-chip">
                  <span className="derived-label">
                    <Wrench size={14} aria-hidden="true" />
                    <span>Wear × Torque</span>
                  </span>
                  <strong className="mono">
                    {result.derived_features.wear_x_torque.toFixed(0)} Nm·min
                  </strong>
                </div>
              </div>

              <div className="sim-meta">
                <span>
                  Alert: <strong>{result.alert ? 'Yes' : 'No'}</strong>
                </span>
                <span>
                  Model: <span className="mono">{result.model_version}</span>
                </span>
              </div>

              {result.contributions && (
                <WhyThisScorePanel contributions={result.contributions} compact />
              )}

              {warningEntries.length > 0 && (
                <ul className="warnings-list">
                  {warningEntries.map(([field, msg]) => (
                    <li key={field}>
                      <span className="mono">{field}</span>: {msg}
                    </li>
                  ))}
                </ul>
              )}
            </>
          ) : (
            <div className="gauge-placeholder" aria-busy="true">
              <div className="skeleton-line" />
              <div className="skeleton-line" />
            </div>
          )}

          <div className="sim-footer-link">
            <Link to="/score" className="btn btn-secondary btn-sm">
              <span>Log a run on /score</span>
              <ArrowRight size={14} aria-hidden="true" />
            </Link>
          </div>
        </div>
      </div>
    </section>
  )
}

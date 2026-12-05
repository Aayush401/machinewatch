import type {
  ApiErrorEnvelope,
  AuditPageResponse,
  BatchCreateResponse,
  BatchDetailResponse,
  BatchPageResponse,
  DashboardSummaryResponse,
  MachineListResponse,
  ModelMetadataResponse,
  MonitoringSummaryResponse,
  PredictionExplanationResponse,
  PredictionPageResponse,
  PredictionRecord,
  PredictPayload,
  ReadyResponse,
  RiskBand,
  SimulatePayload,
  SimulateResponse,
  TokenResponse,
  UserProfile,
} from '../types/api'

const RAW_BASE_URL = (import.meta.env.VITE_API_URL ?? '').trim()
const API_BASE_URL = RAW_BASE_URL.endsWith('/')
  ? RAW_BASE_URL.slice(0, -1)
  : RAW_BASE_URL

const DEFAULT_TIMEOUT_MS = 15000
const READY_TIMEOUT_MS = 8000

let authTokenProvider: () => string | null = () => null
let unauthorizedHandler: (() => void) | null = null

export function configureApiAuth(
  getToken: () => string | null,
  onUnauthorized: () => void,
): void {
  authTokenProvider = getToken
  unauthorizedHandler = onUnauthorized
}

export class ApiClientError extends Error {
  status: number
  code: string
  fieldErrors: Record<string, string>

  constructor(
    status: number,
    code: string,
    message: string,
    fieldErrors: Record<string, string> = {},
  ) {
    super(message)
    this.name = 'ApiClientError'
    this.status = status
    this.code = code
    this.fieldErrors = fieldErrors
  }
}

function buildUrl(path: string): string {
  return API_BASE_URL ? `${API_BASE_URL}${path}` : path
}

function extractFieldErrors(envelope: ApiErrorEnvelope | null): Record<string, string> {
  const details = envelope?.error?.details
  if (!Array.isArray(details)) {
    return {}
  }
  const map: Record<string, string> = {}
  for (const item of details) {
    const loc = item.loc ?? []
    const last = loc[loc.length - 1]
    const fieldName = typeof last === 'string' && last !== 'body' ? last : '_form'
    if (item.msg && !map[fieldName]) {
      map[fieldName] = item.msg
    }
  }
  return map
}

function friendlyMessageForStatus(status: number, serverMessage?: string): string {
  if (status === 413) {
    return serverMessage || 'CSV file exceeds the 512 KB upload limit.'
  }
  if (status === 429) {
    if (serverMessage && serverMessage.toLowerCase().includes('locked')) {
      return serverMessage
    }
    if (serverMessage && serverMessage.toLowerCase().includes('batch upload limit')) {
      return serverMessage
    }
    return serverMessage && serverMessage.toLowerCase().includes('failed login')
      ? serverMessage
      : 'Too many requests, wait a minute and try again.'
  }
  if (status === 503) {
    return 'Database waking up, retry'
  }
  if (serverMessage) {
    return serverMessage
  }
  return `Request failed (HTTP ${status})`
}

interface RequestOptions extends RequestInit {
  timeoutMs?: number
  skipAuth?: boolean
}

export async function apiFetch<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const {
    timeoutMs = DEFAULT_TIMEOUT_MS,
    signal: externalSignal,
    skipAuth = false,
    headers,
    ...rest
  } = options

  const controller = new AbortController()
  let timedOut = false
  const timerId = window.setTimeout(() => {
    timedOut = true
    controller.abort()
  }, timeoutMs)

  const onExternalAbort = (): void => {
    controller.abort()
  }
  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort()
    } else {
      externalSignal.addEventListener('abort', onExternalAbort, { once: true })
    }
  }

  const token = skipAuth ? null : authTokenProvider()

  const hasExplicitContentType =
    headers !== undefined &&
    !Array.isArray(headers) &&
    !(headers instanceof Headers) &&
    Object.keys(headers).some((key) => key.toLowerCase() === 'content-type')

  try {
    const response = await fetch(buildUrl(path), {
      ...rest,
      signal: controller.signal,
      headers: {
        Accept: 'application/json',
        ...(rest.body && !hasExplicitContentType ? { 'Content-Type': 'application/json' } : {}),
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
        ...headers,
      },
    })

    if (!response.ok) {
      let envelope: ApiErrorEnvelope | null = null
      try {
        envelope = (await response.json()) as ApiErrorEnvelope
      } catch {
        envelope = null
      }
      if (response.status === 401 && !skipAuth && token && unauthorizedHandler) {
        unauthorizedHandler()
      }
      const code = envelope?.error?.code ?? `http_${response.status}`
      const message = friendlyMessageForStatus(response.status, envelope?.error?.message)
      const fieldErrors = response.status === 422 ? extractFieldErrors(envelope) : {}
      throw new ApiClientError(response.status, code, message, fieldErrors)
    }

    if (response.status === 204) {
      return undefined as T
    }

    return (await response.json()) as T
  } catch (err) {
    if (err instanceof ApiClientError) {
      throw err
    }
    if (timedOut || (err instanceof DOMException && err.name === 'AbortError')) {
      throw new ApiClientError(0, 'timeout', 'Cannot reach server')
    }
    throw new ApiClientError(0, 'network_error', 'Cannot reach server')
  } finally {
    window.clearTimeout(timerId)
    if (externalSignal) {
      externalSignal.removeEventListener('abort', onExternalAbort)
    }
  }
}

export function checkReady(signal?: AbortSignal): Promise<ReadyResponse> {
  return apiFetch<ReadyResponse>('/ready', {
    method: 'GET',
    timeoutMs: READY_TIMEOUT_MS,
    signal,
    skipAuth: true,
  })
}

export function fetchModelMetadata(): Promise<ModelMetadataResponse> {
  return apiFetch<ModelMetadataResponse>('/api/v1/model', { method: 'GET', skipAuth: true })
}

export function fetchMachines(): Promise<MachineListResponse> {
  return apiFetch<MachineListResponse>('/api/v1/machines', { method: 'GET', skipAuth: true })
}

export function postRegister(username: string, password: string): Promise<TokenResponse> {
  return apiFetch<TokenResponse>('/api/v1/auth/register', {
    method: 'POST',
    body: JSON.stringify({ username, password }),
    skipAuth: true,
  })
}

export function postLogin(username: string, password: string): Promise<TokenResponse> {
  return apiFetch<TokenResponse>('/api/v1/auth/login', {
    method: 'POST',
    body: JSON.stringify({ username, password }),
    skipAuth: true,
  })
}

export function fetchMe(): Promise<UserProfile> {
  return apiFetch<UserProfile>('/api/v1/auth/me', { method: 'GET' })
}

export function fetchMyAudit(limit: number, offset: number): Promise<AuditPageResponse> {
  const search = new URLSearchParams({ limit: String(limit), offset: String(offset) })
  return apiFetch<AuditPageResponse>(`/api/v1/me/audit?${search.toString()}`, { method: 'GET' })
}

export interface PredictionQueryParams {
  limit: number
  offset: number
  alert?: boolean
  risk_band?: RiskBand
  machine_id?: number
}

export function fetchPredictions(params: PredictionQueryParams): Promise<PredictionPageResponse> {
  const search = new URLSearchParams()
  search.set('limit', String(params.limit))
  search.set('offset', String(params.offset))
  if (params.alert !== undefined) {
    search.set('alert', String(params.alert))
  }
  if (params.risk_band) {
    search.set('risk_band', params.risk_band)
  }
  if (params.machine_id !== undefined) {
    search.set('machine_id', String(params.machine_id))
  }
  return apiFetch<PredictionPageResponse>(`/api/v1/predictions?${search.toString()}`, {
    method: 'GET',
  })
}

export function postPrediction(payload: PredictPayload): Promise<PredictionRecord> {
  return apiFetch<PredictionRecord>('/api/v1/predict', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export function postSimulation(
  payload: SimulatePayload,
  signal?: AbortSignal,
): Promise<SimulateResponse> {
  return apiFetch<SimulateResponse>('/api/v1/simulate', {
    method: 'POST',
    body: JSON.stringify(payload),
    signal,
    skipAuth: true,
  })
}

export function uploadBatchCsv(csvText: string, filename: string): Promise<BatchCreateResponse> {
  const qs = new URLSearchParams({ filename })
  return apiFetch<BatchCreateResponse>(`/api/v1/batches?${qs.toString()}`, {
    method: 'POST',
    body: csvText,
    timeoutMs: 60000,
    headers: {
      'Content-Type': 'text/csv',
    },
  })
}

export function fetchBatches(limit: number, offset: number): Promise<BatchPageResponse> {
  const search = new URLSearchParams({ limit: String(limit), offset: String(offset) })
  return apiFetch<BatchPageResponse>(`/api/v1/batches?${search.toString()}`, {
    method: 'GET',
  })
}

export interface BatchDetailQueryParams {
  limit: number
  offset: number
  alert?: boolean
  risk_band?: RiskBand
  sort?: 'row' | 'probability'
  order?: 'asc' | 'desc'
}

export function fetchBatchDetail(
  batchId: string,
  params: BatchDetailQueryParams,
): Promise<BatchDetailResponse> {
  const search = new URLSearchParams({
    limit: String(params.limit),
    offset: String(params.offset),
  })
  if (params.alert !== undefined) {
    search.set('alert', String(params.alert))
  }
  if (params.risk_band) {
    search.set('risk_band', params.risk_band)
  }
  if (params.sort) {
    search.set('sort', params.sort)
  }
  if (params.order) {
    search.set('order', params.order)
  }
  return apiFetch<BatchDetailResponse>(`/api/v1/batches/${batchId}?${search.toString()}`, {
    method: 'GET',
  })
}

export function deleteBatch(batchId: string): Promise<void> {
  return apiFetch<void>(`/api/v1/batches/${batchId}`, {
    method: 'DELETE',
  })
}

export async function downloadCsvWithAuth(path: string, fallbackFilename: string): Promise<void> {
  const token = authTokenProvider()
  const response = await fetch(buildUrl(path), {
    method: 'GET',
    headers: {
      Accept: 'text/csv',
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
  })

  if (!response.ok) {
    let envelope: ApiErrorEnvelope | null = null
    try {
      envelope = (await response.json()) as ApiErrorEnvelope
    } catch {
      envelope = null
    }
    if (response.status === 401 && token && unauthorizedHandler) {
      unauthorizedHandler()
    }
    const code = envelope?.error?.code ?? `http_${response.status}`
    const message = friendlyMessageForStatus(response.status, envelope?.error?.message)
    throw new ApiClientError(response.status, code, message)
  }

  const disp = response.headers.get('content-disposition') ?? ''
  const match = /filename="([^"]+)"/i.exec(disp)
  const filename = match?.[1] || fallbackFilename

  const blob = await response.blob()
  const objectUrl = window.URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = objectUrl
  anchor.download = filename
  document.body.appendChild(anchor)
  anchor.click()
  anchor.remove()
  window.URL.revokeObjectURL(objectUrl)
}

export function fetchDashboardSummary(days: 7 | 30 | 90): Promise<DashboardSummaryResponse> {
  const search = new URLSearchParams({ days: String(days) })
  return apiFetch<DashboardSummaryResponse>(`/api/v1/dashboard/summary?${search.toString()}`, {
    method: 'GET',
  })
}

export function fetchPredictionExplanation(
  predictionId: string,
): Promise<PredictionExplanationResponse> {
  return apiFetch<PredictionExplanationResponse>(
    `/api/v1/predictions/${predictionId}/explanation`,
    {
      method: 'GET',
    },
  )
}

export function fetchMonitoringSummary(days: 7 | 30 | 90): Promise<MonitoringSummaryResponse> {
  const search = new URLSearchParams({ days: String(days) })
  return apiFetch<MonitoringSummaryResponse>(`/api/v1/monitoring/summary?${search.toString()}`, {
    method: 'GET',
  })
}

export type MachineType = 'L' | 'M' | 'H'

export type RiskBand = 'low' | 'medium' | 'high'

export interface PredictPayload {
  type: MachineType
  air_temperature_k: number
  process_temperature_k: number
  rotational_speed_rpm: number
  torque_nm: number
  tool_wear_min: number
  machine_id?: number | null
}

export interface DerivedFeatures {
  power_w: number
  temp_diff_k: number
  wear_x_torque: number
}

export interface FeatureContribution {
  name: string
  label: string
  value: number
  contribution: number
  direction: 'raises risk' | 'lowers risk'
}

export interface PredictionContributions {
  features: FeatureContribution[]
  bias: number
  units: 'log-odds'
}

export interface PredictionRecord {
  id: string
  created_at: string
  model_version_id: number
  model_version: string | null
  machine_id: number | null
  type: MachineType
  air_temperature_k: number
  process_temperature_k: number
  rotational_speed_rpm: number
  torque_nm: number
  tool_wear_min: number
  failure_probability: number
  alert: boolean
  risk_band: RiskBand
  threshold_used: number
  warnings: Record<string, string>
  derived_features: DerivedFeatures
  contributions?: PredictionContributions | null
}

export interface SimulatePayload {
  type: MachineType
  air_temperature_k: number
  process_temperature_k: number
  rotational_speed_rpm: number
  torque_nm: number
  tool_wear_min: number
}

export interface SimulateResponse {
  failure_probability: number
  alert: boolean
  risk_band: RiskBand
  threshold_used: number
  model_version: string
  warnings: Record<string, string>
  derived_features: DerivedFeatures
  contributions: PredictionContributions
}

export interface PredictionExplanationResponse {
  prediction_id: string
  model_version: string
  failure_probability: number
  alert: boolean
  risk_band: RiskBand
  threshold_used: number
  contributions: PredictionContributions
}

export interface PredictionPageResponse {
  total: number
  limit: number
  offset: number
  items: PredictionRecord[]
}

export interface MachineRecord {
  id: number
  name: string
  machine_type: MachineType
  is_demo: boolean
  created_at: string
}

export interface UserProfile {
  id: string
  username: string
  role: 'user' | 'admin'
  is_active: boolean
  created_at: string
  last_login_at: string | null
}

export interface TokenResponse {
  access_token: string
  token_type: 'bearer'
  expires_in: number
  user: UserProfile
}

export interface AuditEntry {
  id: number
  user_id: string | null
  action: string
  entity_type: string | null
  entity_id: string | null
  details: Record<string, unknown>
  created_at: string
}

export interface AuditPageResponse {
  total: number
  limit: number
  offset: number
  items: AuditEntry[]
}

export interface BatchRowError {
  row: number
  field: string
  message: string
}

export interface RiskBandCounts {
  low: number
  medium: number
  high: number
}

export interface BatchPredictionRow {
  id: string
  row_number: number | null
  run_label: string | null
  machine_id: number | null
  machine_name: string | null
  type: MachineType
  air_temperature_k: number
  process_temperature_k: number
  rotational_speed_rpm: number
  torque_nm: number
  tool_wear_min: number
  failure_probability: number
  alert: boolean
  risk_band: RiskBand
  threshold_used: number
  model_version: string | null
  warnings: Record<string, string>
  derived_features: DerivedFeatures
}

export interface BatchSummary {
  id: string
  filename: string
  created_at: string
  model_version: string
  total_rows: number
  scored_rows: number
  invalid_rows: number
  alert_count: number
  risk_band_counts: RiskBandCounts
  errors: BatchRowError[]
}

export interface BatchCreateResponse extends BatchSummary {
  top_risk_rows: BatchPredictionRow[]
}

export interface BatchPageResponse {
  total: number
  limit: number
  offset: number
  items: BatchSummary[]
}

export interface BatchDetailResponse {
  batch: BatchSummary
  total_rows_matching: number
  limit: number
  offset: number
  items: BatchPredictionRow[]
}

export interface DashboardKpis {
  total_runs: number
  alerts: number
  alert_rate: number
  runs_in_period: number
  alerts_in_period: number
  previous_period_runs: number
  previous_period_alerts: number
}

export interface DashboardDailyPoint {
  date: string
  runs: number
  alerts: number
  mean_probability: number
}

export interface DashboardHistogramBin {
  bin_start: number
  bin_end: number
  label: string
  count: number
}

export interface DashboardMachineAlertCount {
  machine_id: number | null
  machine_name: string
  alerts: number
}

export interface DashboardTopRiskItem {
  id: string
  created_at: string
  machine_id: number | null
  machine_name: string
  failure_probability: number
  risk_band: RiskBand
  alert: boolean
  source: 'single' | 'batch'
  batch_id: string | null
}

export interface DashboardSummaryResponse {
  kpis: DashboardKpis
  risk_band_counts: RiskBandCounts
  daily_series: DashboardDailyPoint[]
  probability_histogram: DashboardHistogramBin[]
  alerts_by_machine: DashboardMachineAlertCount[]
  top_risk: DashboardTopRiskItem[]
  generated_at: string
  period_days: number
  timezone: 'UTC'
  threshold: number
}

export interface MachineListResponse {
  total: number
  items: MachineRecord[]
}

export interface MetricWithCI {
  value: number
  ci_low: number
  ci_high: number
}

export interface ValidationThresholdEntry {
  cost_ratio: string
  threshold: number
  total_cost: number
  expected_cost_per_run: number
  tp: number
  fp: number
  fn: number
  tn: number
  precision: number
  recall: number
}

export interface ModelSummary {
  model_version: string
  threshold: number
  test_rows: number
  test_failures: number
  test_base_rate: number
  test_pr_auc: MetricWithCI
  test_roc_auc: MetricWithCI
  test_brier: MetricWithCI
  test_recall: MetricWithCI
  test_precision: MetricWithCI
  validation_threshold_grid: ValidationThresholdEntry[]
}

export interface PermutationImportanceItem {
  feature: string
  raw_column: string
  label: string
  pr_auc_drop_mean: number
  pr_auc_drop_std: number
}

export interface TreeShapImportanceItem {
  feature: string
  label: string
  mean_abs_contribution: number
  mean_signed_contribution: number
}

export interface GlobalImportanceSummary {
  units: 'log-odds'
  baseline_pr_auc: number
  n_repeats: number
  seed: number
  val_rows: number
  permutation_importance: PermutationImportanceItem[]
  mean_abs_treeshap: TreeShapImportanceItem[]
}

export interface RobustnessScenarioResult {
  scenario: string
  label: string
  description: string
  pr_auc: number
  recall: number
  precision: number
  alert_rate: number
  tp: number
  fp: number
  fn: number
  tn: number
  delta_pr_auc: number
  delta_recall: number
  delta_precision: number
}

export interface RobustnessSummary {
  threshold: number
  val_rows: number
  val_failures: number
  scenarios: RobustnessScenarioResult[]
}

export interface ModelMetadataResponse {
  version: string
  feature_set: string
  thresholds: Record<string, unknown>
  calibration_decision: Record<string, unknown>
  headline_test_metrics: Record<string, string>
  caveat: string
  summary: ModelSummary
  global_importance: GlobalImportanceSummary
  robustness: RobustnessSummary
  docs: string
}

export interface MonitoringFeatureDrift {
  feature: string
  label: string
  kind: 'categorical' | 'numeric_quantile'
  bin_labels: string[]
  train_proportions: number[]
  recent_proportions: number[]
  recent_counts: number[]
  psi: number | null
  status: 'stable' | 'moderate shift' | 'large shift' | null
}

export interface MonitoringHistogramBin {
  bin_start: number
  bin_end: number
  label: string
  recent_count: number
  recent_proportion: number
  validation_proportion: number
}

export interface MonitoringAlertRateComparison {
  recent_alerts: number
  recent_alert_rate: number
  validation_alert_rate: number
  difference: number
}

export interface MonitoringDailyMeanPoint {
  date: string
  runs: number
  mean_probability: number
}

export interface MonitoringSummaryResponse {
  run_count: number
  insufficient_data: boolean
  min_samples_required: number
  insufficient_data_reason: string | null
  period_days: number
  timezone: 'UTC'
  psi_thresholds_note: string
  features: MonitoringFeatureDrift[]
  prediction_distribution: MonitoringHistogramBin[]
  alert_rate: MonitoringAlertRateComparison
  daily_mean_probability: MonitoringDailyMeanPoint[]
  generated_at: string
  model_version: string
}

export interface ReadyResponse {
  status: string
  model_version: string
  database: string
}

export interface ApiValidationDetail {
  loc?: Array<string | number>
  msg?: string
  type?: string
}

export interface ApiErrorEnvelope {
  error?: {
    code?: string
    message?: string
    request_id?: string
    details?: ApiValidationDetail[]
  }
}

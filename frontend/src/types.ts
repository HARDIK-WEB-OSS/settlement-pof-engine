export type RiskFlag = 'HIGH' | 'MEDIUM' | 'LOW'
export type TriageStatus = 'chased' | 'escalated' | 'dismissed'
export type FeatureName =
  | 'SSI_Status'
  | 'Historical_Fail_Rate_30D'
  | 'minutes_to_cutoff'
  | 'Asset_Class'
  | 'Cross_Border'
  | 'Trade_Value_USD'
  | 'Settlement_Location'
  | 'day_of_week'

export interface ShapDriver {
  feature: FeatureName
  contribution: number
}

export interface SnapshotTrade {
  trade_id: string
  counterparty_lei: string
  asset_class: 'Equity' | 'Sovereign_Bond' | 'Corporate_Debt' | 'ETF'
  cross_border: boolean
  execution_timestamp: string
  ssi_status: 'Verified' | 'Unverified' | 'Missing'
  trade_value_usd: number
  settlement_location: 'DTCC' | 'Euroclear' | 'Clearstream' | 'CREST'
  historical_fail_rate_30d: number
  minutes_to_cutoff: number
  snapshot_pof: number
  settle_date: string
  demo: { counterparty_name: string; isin: string; currency: string }
  shap: { base_logit: number; raw_logit: number; drivers: ShapDriver[] }
}

export interface DriftRow {
  feature: string
  kind: string
  psi: number
  status: 'OK' | 'WARN' | 'ALERT'
}

export interface ModelCard {
  selected_model: string | null
  trained_at: string | null
  alert_threshold: number
  high_threshold: number
  calibration: { method: string; a: number; b: number } | null
  costs: { missed_fail_usd: number; false_alert_usd: number } | null
  roc_auc: number | null
  pr_auc: number | null
  pr_auc_random_baseline: number | null
  brier_calibrated: number | null
  brier_skill_score: number | null
  base_fail_rate: number | null
  recall: number | null
  precision: number | null
  flag_rate: number | null
  test_split: { rows: number; start: string; end: string } | null
  drift: DriftRow[]
  global_shap: [string, number][]
}

export interface Snapshot {
  generated_from: string
  desk_avg_fail_rate_30d: number
  model: ModelCard
  trades: SnapshotTrade[]
}

export interface Trade extends SnapshotTrade {
  exec_display: string
  settle_display: string
  pof: number
  risk: RiskFlag
  source: 'api' | 'snapshot'
  updatedAt: number
}

export interface Health {
  status: string
  model_loaded: boolean
  selected_model: string | null
  alert_threshold: number | null
  high_threshold: number | null
  pof_is_calibrated: boolean
}

export interface TriageEntry {
  status: TriageStatus
  at: number
}

export type SortKey =
  | 'pof'
  | 'risk'
  | 'trade_id'
  | 'counterparty'
  | 'isin'
  | 'currency'
  | 'csd'
  | 'asset'
  | 'ssi'
  | 'notional'
  | 'exec'
  | 'settle'
  | 'triage'

export interface Filters {
  q: string
  risk: RiskFlag[]
  csd: string[]
  ccy: string[]
  cpty: string[]
  triage: ('open' | TriageStatus)[]
  notionalMin: number | null
  notionalMax: number | null
}

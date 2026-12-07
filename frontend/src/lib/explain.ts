import type { FeatureName, SnapshotTrade } from '../types'
import { fmtCompactUsd, fmtMinutes } from './format'

const ASSET: Record<SnapshotTrade['asset_class'], string> = {
  Equity: 'Equity',
  Sovereign_Bond: 'Sovereign bond',
  Corporate_Debt: 'Corporate debt',
  ETF: 'ETF',
}

export const assetLabel = (a: SnapshotTrade['asset_class']) => ASSET[a]

export const FEATURE_LABEL: Record<FeatureName, string> = {
  SSI_Status: 'SSI status',
  Historical_Fail_Rate_30D: 'Counterparty 30-day fail rate',
  minutes_to_cutoff: 'Time to cutoff at execution',
  Asset_Class: 'Asset class',
  Cross_Border: 'Cross-border',
  Trade_Value_USD: 'Notional',
  Settlement_Location: 'CSD',
  day_of_week: 'Execution weekday',
}

export function describeDriver(f: FeatureName, t: SnapshotTrade, deskAvg: number): string {
  switch (f) {
    case 'SSI_Status':
      if (t.ssi_status === 'Missing') return 'Settlement instructions (SSI) are missing'
      if (t.ssi_status === 'Unverified') return 'SSI on file but not yet verified'
      return 'SSI verified'
    case 'Historical_Fail_Rate_30D': {
      const rate = t.historical_fail_rate_30d
      const pct = (rate * 100).toFixed(1)
      if (rate === 0) return 'Counterparty had no fails in the last 30 days'
      const oneIn = Math.max(1, Math.round(1 / rate))
      const mult = deskAvg > 0 ? rate / deskAvg : 0
      return `Counterparty failed ${pct}% of trades in 30 days (about 1 in ${oneIn}, ${mult.toFixed(1)}× desk avg)`
    }
    case 'minutes_to_cutoff':
      return t.minutes_to_cutoff <= 120
        ? `Executed late: only ${fmtMinutes(t.minutes_to_cutoff)} before cutoff`
        : `Executed ${fmtMinutes(t.minutes_to_cutoff)} before cutoff`
    case 'Asset_Class':
      return `${ASSET[t.asset_class]} trade`
    case 'Cross_Border':
      return t.cross_border ? 'Cross-border settlement' : 'Domestic settlement'
    case 'Trade_Value_USD':
      return `Notional USD ${fmtCompactUsd(t.trade_value_usd)}`
    case 'Settlement_Location':
      return `Settles at ${t.settlement_location}`
    case 'day_of_week':
      return 'Day-of-week effect (noise control, near zero)'
  }
}

export function suggestedAction(t: SnapshotTrade, deskAvg: number): { action: string; because: string } | null {
  const top = t.shap.drivers.filter((d) => d.contribution > 0)
  for (const d of top) {
    if (d.feature === 'SSI_Status' && t.ssi_status !== 'Verified')
      return {
        action:
          t.ssi_status === 'Missing'
            ? 'Request SSIs from the counterparty and load them before cutoff'
            : 'Verify the SSI on file with the counterparty',
        because: 'SSI status is the largest driver',
      }
    if (d.feature === 'Historical_Fail_Rate_30D' && t.historical_fail_rate_30d > deskAvg)
      return {
        action: 'Call the counterparty settlements desk to pre-match and confirm delivery',
        because: 'counterparty fail history is the largest driver',
      }
    if (d.feature === 'minutes_to_cutoff')
      return { action: 'Push for matching now; limited time before cutoff', because: 'late execution is the largest driver' }
    if (d.feature === 'Cross_Border' && t.cross_border)
      return {
        action: `Confirm cross-border realignment instructions at ${t.settlement_location}`,
        because: 'cross-border settlement is the largest driver',
      }
    if (d.feature === 'Trade_Value_USD')
      return { action: 'Check inventory and funding cover for the full notional', because: 'notional size is the largest driver' }
  }
  return null
}

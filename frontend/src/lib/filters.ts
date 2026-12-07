import type { Filters, SortKey, Trade, TriageEntry } from '../types'
import { RISK_RANK } from './risk'

export const EMPTY_FILTERS: Filters = {
  q: '',
  risk: [],
  csd: [],
  ccy: [],
  cpty: [],
  triage: [],
  notionalMin: null,
  notionalMax: null,
}

export function activeFilterCount(f: Filters) {
  return (
    (f.q ? 1 : 0) +
    f.risk.length +
    f.csd.length +
    f.ccy.length +
    f.cpty.length +
    f.triage.length +
    (f.notionalMin != null ? 1 : 0) +
    (f.notionalMax != null ? 1 : 0)
  )
}

export function matches(t: Trade, f: Filters, triage: Record<string, TriageEntry>, skip?: keyof Filters) {
  if (skip !== 'q' && f.q) {
    const q = f.q.toLowerCase()
    const hay = `${t.trade_id} ${t.demo.isin} ${t.counterparty_lei} ${t.demo.counterparty_name} ${t.settlement_location} ${t.demo.currency}`.toLowerCase()
    if (!hay.includes(q)) return false
  }
  if (skip !== 'risk' && f.risk.length && !f.risk.includes(t.risk)) return false
  if (skip !== 'csd' && f.csd.length && !f.csd.includes(t.settlement_location)) return false
  if (skip !== 'ccy' && f.ccy.length && !f.ccy.includes(t.demo.currency)) return false
  if (skip !== 'cpty' && f.cpty.length && !f.cpty.includes(t.counterparty_lei)) return false
  if (skip !== 'triage' && f.triage.length) {
    const s = triage[t.trade_id]?.status ?? 'open'
    if (!f.triage.includes(s)) return false
  }
  if (f.notionalMin != null && t.trade_value_usd < f.notionalMin) return false
  if (f.notionalMax != null && t.trade_value_usd > f.notionalMax) return false
  return true
}

const TRIAGE_RANK: Record<string, number> = { escalated: 3, open: 2, chased: 1, dismissed: 0 }

export function sortValue(t: Trade, key: SortKey, triage: Record<string, TriageEntry>): number | string {
  switch (key) {
    case 'pof':
      return t.pof
    case 'risk':
      return RISK_RANK[t.risk] * 10 + t.pof
    case 'trade_id':
      return t.trade_id
    case 'counterparty':
      return t.demo.counterparty_name
    case 'isin':
      return t.demo.isin
    case 'currency':
      return t.demo.currency
    case 'csd':
      return t.settlement_location
    case 'asset':
      return t.asset_class
    case 'ssi':
      return t.ssi_status
    case 'notional':
      return t.trade_value_usd
    case 'exec':
      return t.exec_display
    case 'settle':
      return t.settle_display
    case 'triage':
      return TRIAGE_RANK[triage[t.trade_id]?.status ?? 'open']
  }
}

export function sortTrades(list: Trade[], key: SortKey, dir: 'asc' | 'desc', triage: Record<string, TriageEntry>) {
  const sign = dir === 'asc' ? 1 : -1
  return [...list].sort((a, b) => {
    const va = sortValue(a, key, triage)
    const vb = sortValue(b, key, triage)
    const c = typeof va === 'number' && typeof vb === 'number' ? va - vb : String(va).localeCompare(String(vb))
    return c !== 0 ? c * sign : b.pof - a.pof
  })
}

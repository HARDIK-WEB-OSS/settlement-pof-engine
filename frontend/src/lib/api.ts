import type { Health, RiskFlag, SnapshotTrade } from '../types'

export const API_BASE: string = import.meta.env.VITE_API_BASE ?? '/api'

export interface ScoreResult {
  trade_id: string
  pof_score: number
  risk_flag: RiskFlag
}

export class ApiError extends Error {
  status: number
  constructor(message: string, status: number) {
    super(message)
    this.status = status
  }
}

export interface Timed<T> {
  data: T
  latencyMs: number | null
}

async function request<T>(path: string, init?: RequestInit, timeoutMs = 8000): Promise<Timed<T>> {
  const controller = new AbortController()
  const timer = window.setTimeout(() => controller.abort(), timeoutMs)
  let res: Response
  try {
    res = await fetch(`${API_BASE}${path}`, {
      ...init,
      signal: controller.signal,
      headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
    })
  } catch (err) {
    const aborted = err instanceof DOMException && err.name === 'AbortError'
    throw new ApiError(aborted ? `Timed out after ${timeoutMs / 1000}s` : 'Scoring API unreachable', 0)
  } finally {
    window.clearTimeout(timer)
  }
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = await res.json()
      detail = typeof body?.detail === 'string' ? body.detail : JSON.stringify(body?.detail ?? body)
    } catch {
      detail = res.statusText || `HTTP ${res.status}`
    }
    throw new ApiError(`HTTP ${res.status}: ${detail}`, res.status)
  }
  const header = res.headers.get('X-Process-Time-Ms')
  const data = (await res.json()) as T
  return { data, latencyMs: header ? Number(header) : null }
}

export function toPayload(t: SnapshotTrade) {
  return {
    trade_id: t.trade_id,
    counterparty_lei: t.counterparty_lei,
    asset_class: t.asset_class,
    cross_border: t.cross_border,
    execution_timestamp: t.execution_timestamp,
    ssi_status: t.ssi_status,
    trade_value_usd: t.trade_value_usd,
    settlement_location: t.settlement_location,
    historical_fail_rate_30d: t.historical_fail_rate_30d,
  }
}

export const getHealth = () => request<Health>('/health', undefined, 4000)

export const scoreBatch = (trades: SnapshotTrade[]) =>
  request<ScoreResult[]>('/score_batch', { method: 'POST', body: JSON.stringify(trades.map(toPayload)) }, 15000)

export const scoreTrade = (trade: SnapshotTrade) =>
  request<ScoreResult>('/score_trade', { method: 'POST', body: JSON.stringify(toPayload(trade)) })

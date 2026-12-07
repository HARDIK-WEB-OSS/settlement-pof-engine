import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ApiError, getHealth, scoreBatch, scoreTrade } from '../lib/api'
import { riskFor } from '../lib/risk'
import { cutoffState, CUTOFF, nextBusinessDay } from '../lib/time'
import type { Health, ModelCard, Snapshot, SnapshotTrade, Trade } from '../types'

export type LoadState = 'loading' | 'ready' | 'error'

export interface DeskState {
  load: LoadState
  error: string | null
  snapshotError: boolean
  offline: boolean
  trades: Trade[]
  model: ModelCard | null
  deskAvg: number
  health: Health | null
  healthError: string | null
  latencyMs: number | null
  lastScoredAt: number | null
  feedOn: boolean
  feedQueue: number
  feedError: string | null
  rescoring: boolean
  alert: number
  high: number
  retry: () => void
  fallbackToSnapshot: () => void
  rescore: () => void
  toggleFeed: () => void
}

const INITIAL_SHARE = 0.8
const FEED_INTERVAL_MS = 2500

function sessionDates() {
  const session = cutoffState(new Date(), CUTOFF).sessionDate
  const settle = nextBusinessDay(session)
  return (t: SnapshotTrade) => ({
    exec_display: `${session}T${t.execution_timestamp.slice(11)}`,
    settle_display: settle,
  })
}

const msg = (e: unknown) => (e instanceof ApiError || e instanceof Error ? e.message : 'Unknown error')

export function useDesk(): DeskState {
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null)
  const [snapshotError, setSnapshotError] = useState(false)
  const [load, setLoad] = useState<LoadState>('loading')
  const [error, setError] = useState<string | null>(null)
  const [offline, setOffline] = useState(false)
  const [trades, setTrades] = useState<Trade[]>([])
  const [queue, setQueue] = useState<SnapshotTrade[]>([])
  const [health, setHealth] = useState<Health | null>(null)
  const [healthError, setHealthError] = useState<string | null>(null)
  const [latencyMs, setLatencyMs] = useState<number | null>(null)
  const [lastScoredAt, setLastScoredAt] = useState<number | null>(null)
  const [feedOn, setFeedOn] = useState(true)
  const [feedError, setFeedError] = useState<string | null>(null)
  const [rescoring, setRescoring] = useState(false)
  const [attempt, setAttempt] = useState(0)
  const feedBusy = useRef(false)
  const [dated] = useState(sessionDates)

  const alert = health?.alert_threshold ?? snapshot?.model.alert_threshold ?? 0.0698
  const high = health?.high_threshold ?? snapshot?.model.high_threshold ?? 0.5

  useEffect(() => {
    let cancelled = false
    fetch('/data/snapshot.json')
      .then((r) => {
        if (!r.ok) throw new Error(`snapshot HTTP ${r.status}`)
        return r.json() as Promise<Snapshot>
      })
      .then((s) => {
        if (!cancelled) setSnapshot(s)
      })
      .catch(() => {
        if (cancelled) return
        setSnapshotError(true)
        setLoad('error')
        setError('Trade snapshot could not be loaded. Run scripts/build_snapshot.py and reload.')
      })
    return () => {
      cancelled = true
    }
  }, [])

  const ordered = useMemo(
    () =>
      snapshot ? [...snapshot.trades].sort((a, b) => a.execution_timestamp.slice(11).localeCompare(b.execution_timestamp.slice(11))) : [],
    [snapshot],
  )

  useEffect(() => {
    if (!snapshot || offline) return
    let cancelled = false
    const split = Math.round(ordered.length * INITIAL_SHARE)
    const initial = ordered.slice(0, split)
    scoreBatch(initial)
      .then(({ data, latencyMs: l }) => {
        if (cancelled) return
        const byId = new Map(data.map((r) => [r.trade_id, r]))
        const now = Date.now()
        setTrades(
          initial.map((t) => {
            const r = byId.get(t.trade_id)!
            return { ...t, ...dated(t), pof: r.pof_score, risk: r.risk_flag, source: 'api', updatedAt: now - 60000 }
          }),
        )
        setQueue(ordered.slice(split))
        setLatencyMs(l)
        setLastScoredAt(now)
        setLoad('ready')
      })
      .catch((e) => {
        if (cancelled) return
        setError(msg(e))
        setLoad('error')
      })
    return () => {
      cancelled = true
    }
  }, [snapshot, ordered, offline, attempt, dated])

  useEffect(() => {
    if (offline) return
    let cancelled = false
    const tick = () =>
      getHealth()
        .then(({ data, latencyMs: l }) => {
          if (cancelled) return
          setHealth(data)
          setHealthError(null)
          if (l != null) setLatencyMs((prev) => prev ?? l)
        })
        .catch((e) => {
          if (!cancelled) setHealthError(msg(e))
        })
    tick()
    const id = window.setInterval(tick, 15000)
    return () => {
      cancelled = true
      window.clearInterval(id)
    }
  }, [offline, attempt])

  useEffect(() => {
    if (!feedOn || offline || load !== 'ready' || queue.length === 0) return
    const id = window.setInterval(() => {
      if (feedBusy.current) return
      const next = queue[0]
      if (!next) return
      feedBusy.current = true
      scoreTrade(next)
        .then(({ data, latencyMs: l }) => {
          const now = Date.now()
          setTrades((prev) => [...prev, { ...next, ...dated(next), pof: data.pof_score, risk: data.risk_flag, source: 'api', updatedAt: now }])
          setQueue((q) => q.slice(1))
          setLatencyMs(l)
          setLastScoredAt(now)
          setFeedError(null)
        })
        .catch((e) => {
          setFeedError(msg(e))
          setFeedOn(false)
        })
        .finally(() => {
          feedBusy.current = false
        })
    }, FEED_INTERVAL_MS)
    return () => window.clearInterval(id)
  }, [feedOn, offline, load, queue, dated])

  const retry = useCallback(() => {
    setLoad('loading')
    setError(null)
    setOffline(false)
    setFeedError(null)
    setAttempt((a) => a + 1)
  }, [])

  const fallbackToSnapshot = useCallback(() => {
    if (!snapshot) return
    setOffline(true)
    setFeedOn(false)
    const now = Date.now()
    setTrades(
      ordered.map((t) => ({
        ...t,
        ...dated(t),
        pof: t.snapshot_pof,
        risk: riskFor(t.snapshot_pof, snapshot.model.alert_threshold, snapshot.model.high_threshold),
        source: 'snapshot',
        updatedAt: now - 60000,
      })),
    )
    setQueue([])
    setError(null)
    setLoad('ready')
  }, [snapshot, ordered, dated])

  const rescore = useCallback(() => {
    if (offline || trades.length === 0 || rescoring) return
    setRescoring(true)
    scoreBatch(trades)
      .then(({ data, latencyMs: l }) => {
        const byId = new Map(data.map((r) => [r.trade_id, r]))
        const now = Date.now()
        setTrades((prev) =>
          prev.map((t) => {
            const r = byId.get(t.trade_id)
            if (!r) return t
            const changed = r.pof_score !== t.pof || r.risk_flag !== t.risk
            return { ...t, pof: r.pof_score, risk: r.risk_flag, updatedAt: changed ? now : t.updatedAt }
          }),
        )
        setLatencyMs(l)
        setLastScoredAt(now)
        setFeedError(null)
      })
      .catch((e) => setFeedError(msg(e)))
      .finally(() => setRescoring(false))
  }, [offline, trades, rescoring])

  const toggleFeed = useCallback(() => {
    if (offline) return
    setFeedError(null)
    setFeedOn((f) => !f)
  }, [offline])

  return {
    load,
    error,
    snapshotError,
    offline,
    trades,
    model: snapshot?.model ?? null,
    deskAvg: snapshot?.desk_avg_fail_rate_30d ?? 0,
    health,
    healthError,
    latencyMs,
    lastScoredAt,
    feedOn: feedOn && !offline,
    feedQueue: queue.length,
    feedError,
    rescoring,
    alert,
    high,
    retry,
    fallbackToSnapshot,
    rescore,
    toggleFeed,
  }
}

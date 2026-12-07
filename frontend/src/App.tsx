import { AnimatePresence, MotionConfig, motion } from 'motion/react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Blotter, BlotterSkeleton } from './components/Blotter'
import { FilterRail } from './components/FilterRail'
import { Overview } from './components/Overview'
import { Button, EmptyState, ErrorState, Kbd } from './components/States'
import { StatusBar, type View } from './components/StatusBar'
import { TradeDrawer } from './components/TradeDrawer'
import { useDesk } from './hooks/useDesk'
import { useTriage } from './hooks/useTriage'
import { API_BASE } from './lib/api'
import { activeFilterCount, EMPTY_FILTERS, matches, sortTrades } from './lib/filters'
import type { Filters, SortKey, TriageStatus } from './types'

const DEFAULT_DIR: Partial<Record<SortKey, 'asc' | 'desc'>> = {
  pof: 'desc',
  risk: 'desc',
  notional: 'desc',
  triage: 'desc',
}

function isTyping(el: EventTarget | null) {
  if (!(el instanceof HTMLElement)) return false
  return el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT' || el.isContentEditable
}

const RAIL_KEY = 'pof-terminal.filters-visible.v1'
const isWide = () => window.matchMedia('(min-width: 1280px)').matches

function readRailPref() {
  try {
    const v = window.localStorage.getItem(RAIL_KEY)
    if (v === '1') return isWide()
    if (v === '0') return false
  } catch {
    return isWide()
  }
  return isWide()
}

export default function App() {
  const desk = useDesk()
  const { triage, setStatus } = useTriage()
  const [view, setView] = useState<View>('blotter')
  const [filters, setFilters] = useState<Filters>(EMPTY_FILTERS)
  const [sortKey, setSortKey] = useState<SortKey>('pof')
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc')
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [openId, setOpenId] = useState<string | null>(null)
  const [railOpen, setRailOpen] = useState(readRailPref)
  const [focusReq, setFocusReq] = useState(0)
  const searchRef = useRef<HTMLInputElement>(null)

  const rows = useMemo(
    () => sortTrades(desk.trades.filter((t) => matches(t, filters, triage)), sortKey, sortDir, triage),
    [desk.trades, filters, triage, sortKey, sortDir],
  )
  const openTrade = useMemo(() => desk.trades.find((t) => t.trade_id === openId) ?? null, [desk.trades, openId])

  const activeId = selectedId && rows.some((r) => r.trade_id === selectedId) ? selectedId : null

  const onSort = useCallback(
    (k: SortKey) => {
      if (k === sortKey) setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'))
      else {
        setSortKey(k)
        setSortDir(DEFAULT_DIR[k] ?? 'asc')
      }
    },
    [sortKey],
  )

  const move = useCallback(
    (delta: number | 'top' | 'bottom') => {
      if (!rows.length) return
      const idx = rows.findIndex((r) => r.trade_id === activeId)
      let next: number
      if (delta === 'top') next = 0
      else if (delta === 'bottom') next = rows.length - 1
      else next = Math.max(0, Math.min(rows.length - 1, (idx < 0 ? -1 : idx) + delta))
      const id = rows[next].trade_id
      setSelectedId(id)
      setOpenId((o) => (o ? id : o))
    },
    [rows, activeId],
  )

  const triageTarget = openId ?? activeId
  const applyTriage = useCallback(
    (s: TriageStatus | null) => {
      if (triageTarget) setStatus(triageTarget, s)
    },
    [triageTarget, setStatus],
  )

  useEffect(() => {
    if (focusReq) searchRef.current?.focus()
  }, [focusReq])

  useEffect(() => {
    if (!isWide()) return
    try {
      window.localStorage.setItem(RAIL_KEY, railOpen ? '1' : '0')
    } catch {
      return
    }
  }, [railOpen])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return
      if (isTyping(e.target)) return
      const k = e.key
      if (k === '/') {
        e.preventDefault()
        setView('blotter')
        setRailOpen(true)
        setFocusReq((n) => n + 1)
        return
      }
      if (k === 'Escape') {
        if (openId) setOpenId(null)
        else if (railOpen && !isWide()) setRailOpen(false)
        return
      }
      if (k === '1') return setView('blotter')
      if (k === '2') return setView('overview')
      if (k === 'r') return desk.rescore()
      if (k === 'p') return desk.toggleFeed()
      if (view !== 'blotter') return
      if (k === 'j' || k === 'ArrowDown') {
        e.preventDefault()
        move(1)
      } else if (k === 'k' || k === 'ArrowUp') {
        e.preventDefault()
        move(-1)
      } else if (k === 'g') move('top')
      else if (k === 'G') move('bottom')
      else if (k === 'Enter' || k === 'o') {
        if (activeId) setOpenId((o) => (o === activeId ? null : activeId))
      } else if (k === 'c') applyTriage('chased')
      else if (k === 'e') applyTriage('escalated')
      else if (k === 'd') applyTriage('dismissed')
      else if (k === 'u') applyTriage(null)
      else if (k === 'f') setRailOpen((r) => !r)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [openId, railOpen, view, move, activeId, applyTriage, desk])

  const onDrill = useCallback((kind: 'cpty' | 'csd' | 'risk', value: string) => {
    setFilters({ ...EMPTY_FILTERS, [kind]: [value] })
    setView('blotter')
    setSelectedId(null)
  }, [])

  const nFilters = activeFilterCount(filters)
  const lastScored = desk.lastScoredAt ? new Date(desk.lastScoredAt).toLocaleTimeString([], { hour12: false }) : '—'

  const errorView = (
    <ErrorState
      title={desk.snapshotError ? 'Trade data unavailable' : 'Scoring API unreachable'}
      detail={
        desk.snapshotError ? (
          desk.error
        ) : (
          <>
            <p>
              Could not score trades through <span className="num text-ink">{API_BASE}/score_batch</span>:{' '}
              <span className="num text-high">{desk.error}</span>
            </p>
            <p className="mt-2 text-ink3">
              Start the API with <span className="num text-ink2">uvicorn api.main:app --port 8000</span>, then retry. Snapshot scores
              were produced by the same model offline and can be used read-only.
            </p>
          </>
        )
      }
      actions={
        <>
          <Button primary onClick={desk.retry}>
            Retry
          </Button>
          {!desk.snapshotError && <Button onClick={desk.fallbackToSnapshot}>Use snapshot scores</Button>}
        </>
      }
    />
  )

  return (
    <MotionConfig reducedMotion="user">
      <div className="flex h-full min-w-[1024px] flex-col">
        <StatusBar desk={desk} trades={desk.trades} triage={triage} view={view} onView={setView} />
        {desk.offline && (
          <div className="flex h-7 shrink-0 items-center gap-3 border-b border-line bg-s2 px-4 text-[11px] text-ink2" role="status">
            <span className="h-1.5 w-1.5 bg-ink3" />
            Offline: showing snapshot scores from the same model. Live scoring and the feed are paused.
            <button type="button" className="ml-auto text-accent" onClick={desk.retry}>
              Reconnect
            </button>
          </div>
        )}
        <div className="relative flex min-h-0 flex-1">
          {view === 'blotter' && (
            <aside
              className={`${
                railOpen ? 'absolute inset-y-0 left-0 z-20 flex shadow-[12px_0_24px_-12px_rgba(0,0,0,0.6)]' : 'hidden'
              } w-[232px] shrink-0 flex-col border-r border-line bg-s1 wide:static wide:shadow-none`}
              aria-label="Filters"
              id="filter-rail"
            >
              <FilterRail
                trades={desk.trades}
                filters={filters}
                onChange={setFilters}
                triage={triage}
                searchRef={searchRef}
                onHide={() => setRailOpen(false)}
              />
            </aside>
          )}
          <main className="relative flex min-w-0 flex-1 flex-col overflow-hidden">
            {view === 'blotter' ? (
              <>
                <div className="flex h-9 shrink-0 items-center gap-3 border-b border-line bg-s1 px-3 text-[11px]">
                  <button
                    type="button"
                    onClick={() => setRailOpen((r) => !r)}
                    className={`flex h-6 items-center gap-1.5 border px-2 hover:text-ink ${
                      railOpen ? 'border-accent/60 text-ink' : 'border-line2 text-ink2'
                    }`}
                    aria-expanded={railOpen}
                    aria-controls="filter-rail"
                    title={railOpen ? 'Hide the filter panel' : 'Show the filter panel'}
                  >
                    <span aria-hidden className="num text-[10px] text-ink3">
                      {railOpen ? '◂' : '▸'}
                    </span>
                    {railOpen ? 'Hide filters' : 'Show filters'}
                    {nFilters > 0 && <span className="num text-accent">{nFilters}</span>}
                    <Kbd>F</Kbd>
                  </button>
                  <span className="text-ink3">
                    <span className="num text-ink">{rows.length}</span> of <span className="num">{desk.trades.length}</span> trades ·
                    ranked by{' '}
                    <span className="text-ink2">
                      {sortKey === 'pof' ? 'PoF' : sortKey} {sortDir === 'desc' ? '▼' : '▲'}
                    </span>
                  </span>
                  <div className="flex-1" />
                  {desk.feedError && (
                    <span className="num text-high" role="status">
                      Feed paused: {desk.feedError}
                    </span>
                  )}
                  {!desk.offline && desk.load === 'ready' && (
                    <>
                      <button
                        type="button"
                        onClick={desk.toggleFeed}
                        disabled={desk.feedQueue === 0}
                        className="flex h-6 items-center gap-2 border border-line2 px-2 text-ink2 hover:text-ink disabled:opacity-60"
                        title="Stream remaining trades through /score_trade"
                      >
                        <span
                          className={`h-1.5 w-1.5 ${desk.feedOn && desk.feedQueue > 0 ? 'cutoff-pulse bg-accent' : 'bg-ink3'}`}
                          aria-hidden
                        />
                        {desk.feedQueue === 0 ? 'Feed complete' : desk.feedOn ? 'Live feed' : 'Feed paused'}
                        {desk.feedQueue > 0 && <span className="num text-ink3">{desk.feedQueue} queued</span>}
                        <Kbd>P</Kbd>
                      </button>
                      <button
                        type="button"
                        onClick={desk.rescore}
                        disabled={desk.rescoring}
                        className="flex h-6 items-center gap-2 border border-line2 px-2 text-ink2 hover:text-ink disabled:opacity-60"
                      >
                        {desk.rescoring ? 'Rescoring…' : 'Rescore'}
                        <Kbd>R</Kbd>
                      </button>
                    </>
                  )}
                  <span className="num text-ink3">scored {lastScored}</span>
                </div>
                <div className="min-h-0 flex-1 overflow-y-auto" id="blotter-scroll">
                  {desk.load === 'loading' && <BlotterSkeleton />}
                  {desk.load === 'error' && errorView}
                  {desk.load === 'ready' &&
                    (rows.length === 0 ? (
                      <EmptyState
                        title={desk.trades.length === 0 ? 'No trades scored yet' : 'No trades match these filters'}
                        detail={
                          desk.trades.length === 0
                            ? 'Trades appear here as soon as the scoring API returns them.'
                            : 'Loosen a filter or clear them all to see the full blotter.'
                        }
                        action={
                          nFilters > 0 ? (
                            <Button onClick={() => setFilters(EMPTY_FILTERS)}>Clear filters</Button>
                          ) : undefined
                        }
                      />
                    ) : (
                      <Blotter
                        rows={rows}
                        selectedId={activeId}
                        openId={openId}
                        onSelect={setSelectedId}
                        onOpen={setOpenId}
                        sortKey={sortKey}
                        sortDir={sortDir}
                        onSort={onSort}
                        triage={triage}
                        pofScaleMax={desk.high}
                      />
                    ))}
                </div>
                <footer className="flex h-7 shrink-0 items-center gap-4 border-t border-line bg-s1 px-3 text-[11px] text-ink3">
                  <span className="flex items-center gap-1">
                    <Kbd>j</Kbd>
                    <Kbd>k</Kbd> move
                  </span>
                  <span className="flex items-center gap-1">
                    <Kbd>↵</Kbd> open
                  </span>
                  <span className="flex items-center gap-1">
                    <Kbd>/</Kbd> search
                  </span>
                  <span className="flex items-center gap-1">
                    <Kbd>c</Kbd>
                    <Kbd>e</Kbd>
                    <Kbd>d</Kbd> chase / escalate / dismiss
                  </span>
                  <span className="flex items-center gap-1">
                    <Kbd>u</Kbd> undo
                  </span>
                  <span className="flex items-center gap-1">
                    <Kbd>f</Kbd> filters
                  </span>
                  <span className="hidden items-center gap-1 wide:flex">
                    <Kbd>g</Kbd>
                    <Kbd>G</Kbd> top / bottom
                  </span>
                  <span className="ml-auto">Counterparty, ISIN, currency and dates are demo; dates shown as today's session</span>
                </footer>
              </>
            ) : (
              <div className="min-h-0 flex-1 overflow-y-auto">
                {desk.load === 'loading' && (
                  <div className="grid grid-cols-12 gap-px bg-line" aria-busy="true">
                    {[8, 4, 5, 3, 4].map((span, i) => (
                      <div key={i} className="bg-s1 p-4" style={{ gridColumn: `span ${span}` }}>
                        <div className="skeleton mb-4 h-2 w-32" />
                        <div className="skeleton h-[180px] w-full" />
                      </div>
                    ))}
                  </div>
                )}
                {desk.load === 'error' && errorView}
                {desk.load === 'ready' &&
                  (desk.trades.length === 0 ? (
                    <EmptyState title="No trades scored yet" detail="Charts fill in once the API has scored the book." />
                  ) : (
                    <Overview trades={desk.trades} desk={desk} model={desk.model} onDrill={onDrill} />
                  ))}
              </div>
            )}
            <AnimatePresence>
              {view === 'blotter' && openTrade && (
                <TradeDrawer
                  key="drawer"
                  trade={openTrade}
                  model={desk.model}
                  deskAvg={desk.deskAvg}
                  alert={desk.alert}
                  high={desk.high}
                  triage={triage[openTrade.trade_id]}
                  onTriage={(s) => setStatus(openTrade.trade_id, s)}
                  onClose={() => setOpenId(null)}
                />
              )}
            </AnimatePresence>
            <AnimatePresence>
              {view === 'blotter' && railOpen && (
                <motion.div
                  key="scrim"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  transition={{ duration: 0.12 }}
                  className="absolute inset-0 z-10 bg-base/40 wide:hidden"
                  onClick={() => setRailOpen(false)}
                />
              )}
            </AnimatePresence>
          </main>
        </div>
      </div>
    </MotionConfig>
  )
}

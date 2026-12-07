import { useMemo, type ReactNode } from 'react'
import type { DeskState } from '../hooks/useDesk'
import { useNow } from '../hooks/useNow'
import { fmtCompactUsd, fmtDuration, fmtInt } from '../lib/format'
import { cutoffState, CUTOFF } from '../lib/time'
import type { Trade, TriageEntry } from '../types'
import { TickNumber } from './TickNumber'

export type View = 'blotter' | 'overview'

interface Props {
  desk: DeskState
  trades: Trade[]
  triage: Record<string, TriageEntry>
  view: View
  onView: (v: View) => void
}

const intFmt = (v: number) => fmtInt(Math.round(v))
const usdFmt = (v: number) => `$${fmtCompactUsd(v)}`

function Kpi({ label, children, sub, className }: { label: string; children: ReactNode; sub?: ReactNode; className?: string }) {
  return (
    <div className={`flex min-w-0 flex-col justify-center border-l border-line px-3 wide:px-4 ${className ?? ''}`}>
      <div className="text-[10px] font-medium tracking-[0.08em] whitespace-nowrap text-ink3 uppercase">{label}</div>
      <div className="flex items-baseline gap-2 whitespace-nowrap">
        <span className="text-[17px] leading-tight font-medium text-ink">{children}</span>
        {sub && <span className="num hidden text-[11px] text-ink3 wide:inline">{sub}</span>}
      </div>
    </div>
  )
}

function Countdown() {
  const now = useNow(1000)
  const s = cutoffState(now, CUTOFF)
  const final15 = !s.rolledToNext && s.secondsLeft <= 900
  const final5 = !s.rolledToNext && s.secondsLeft <= 300
  const tone = final5 ? 'text-high' : final15 ? 'text-med' : 'text-ink'
  return (
    <div className="flex flex-col justify-center px-3 wide:px-4">
      <div className="text-[10px] font-medium tracking-[0.08em] whitespace-nowrap text-ink3 uppercase">
        Cutoff {s.label}
        {s.rolledToNext && <span className="ml-1">· next session</span>}
      </div>
      <div className="flex items-baseline gap-2">
        <span
          className={`num text-[20px] leading-tight font-medium ${tone} ${final15 ? 'cutoff-pulse' : ''}`}
          role="timer"
          aria-label={`Time to settlement cutoff ${fmtDuration(s.secondsLeft)}`}
        >
          {fmtDuration(s.secondsLeft)}
        </span>
        <span className="num hidden text-[11px] text-ink3 wide:inline">NY {s.nowEt}</span>
      </div>
    </div>
  )
}

const dash = <span className="num text-ink3">—</span>

export function StatusBar({ desk, trades, triage, view, onView }: Props) {
  const k = useMemo(() => {
    const flagged = trades.filter((t) => t.risk !== 'LOW')
    return {
      total: trades.length,
      flagged: flagged.length,
      high: flagged.filter((t) => t.risk === 'HIGH').length,
      expected: trades.reduce((a, t) => a + t.pof, 0),
      notional: flagged.reduce((a, t) => a + t.trade_value_usd, 0),
      weighted: trades.reduce((a, t) => a + t.pof * t.trade_value_usd, 0),
      open: flagged.filter((t) => !triage[t.trade_id]).length,
    }
  }, [trades, triage])

  const ready = desk.load === 'ready'
  const apiUp = !desk.offline && !desk.healthError && desk.health?.model_loaded
  const apiLabel = desk.offline ? 'Offline · snapshot' : desk.healthError ? 'API down' : apiUp ? 'API live' : 'API …'
  const apiDot = desk.offline ? 'bg-ink3' : desk.healthError ? 'bg-high' : apiUp ? 'bg-low' : 'bg-ink3'

  return (
    <header className="flex h-[52px] shrink-0 items-stretch border-b border-line bg-s1">
      <div className="flex items-center gap-3 px-4">
        <div className="flex h-6 w-7 items-center justify-center border border-accent/70 text-[10px] font-semibold tracking-tight text-accent">
          PoF
        </div>
        <div className="hidden leading-tight wide:block">
          <div className="text-[12px] font-semibold tracking-wide text-ink">SETTLEMENT FAIL TRIAGE</div>
          <div className="text-[10px] text-ink3">T+1 · calibrated probability of failure</div>
        </div>
      </div>
      <nav className="flex items-stretch border-l border-line" aria-label="Views">
        {(['blotter', 'overview'] as const).map((v, i) => (
          <button
            key={v}
            onClick={() => onView(v)}
            className={`relative px-3 text-[11px] font-medium tracking-[0.08em] uppercase transition-colors duration-150 wide:px-4 ${
              view === v ? 'text-ink' : 'text-ink3 hover:text-ink2'
            }`}
            aria-current={view === v ? 'page' : undefined}
          >
            {v}
            <kbd className="num ml-1.5 text-[10px] text-ink3">{i + 1}</kbd>
            {view === v && <span className="absolute inset-x-3 bottom-0 h-[2px] bg-accent" />}
          </button>
        ))}
      </nav>
      <div className="flex-1" />
      <div className="flex items-stretch border-l border-line">
        <Countdown />
      </div>
      <Kpi label="Trades">{ready ? <TickNumber value={k.total} format={intFmt} /> : dash}</Kpi>
      <Kpi label="Predicted fails" sub={ready ? <>E[fails] {k.expected.toFixed(1)}</> : undefined}>
        {ready ? (
          <>
            <span className={k.flagged > 0 ? 'text-med' : 'text-ink'}>
              <TickNumber value={k.flagged} format={intFmt} />
            </span>
            {k.high > 0 && (
              <span className="num ml-2 text-[12px] text-high">
                <TickNumber value={k.high} format={intFmt} /> HIGH
              </span>
            )}
          </>
        ) : (
          dash
        )}
      </Kpi>
      <Kpi label="Value at risk" sub={ready ? <>PoF-wtd ${fmtCompactUsd(k.weighted)}</> : undefined}>
        {ready ? <TickNumber value={k.notional} format={usdFmt} /> : dash}
      </Kpi>
      <Kpi label="Open to chase">{ready ? <TickNumber value={k.open} format={intFmt} /> : dash}</Kpi>
      <div className="flex min-w-[128px] flex-col justify-center border-l border-line px-3 wide:min-w-[150px] wide:px-4">
        <div className="flex items-center gap-1.5 text-[10px] font-medium tracking-[0.08em] whitespace-nowrap text-ink2 uppercase">
          <span className={`h-1.5 w-1.5 ${apiDot}`} aria-hidden />
          {apiLabel}
        </div>
        <div className="num truncate text-[11px] text-ink3">
          {desk.latencyMs != null && !desk.offline ? `${desk.latencyMs.toFixed(1)} ms` : '—'}
          {desk.health?.pof_is_calibrated ? ' · calibrated' : ''}
        </div>
      </div>
    </header>
  )
}

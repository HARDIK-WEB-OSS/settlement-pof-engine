import { useMemo, useState, type ReactNode, type RefObject } from 'react'
import { activeFilterCount, EMPTY_FILTERS, matches } from '../lib/filters'
import { RISK_BG, RISK_ORDER } from '../lib/risk'
import type { Filters, Trade, TriageEntry, TriageStatus } from '../types'

interface Props {
  trades: Trade[]
  filters: Filters
  onChange: (f: Filters) => void
  triage: Record<string, TriageEntry>
  searchRef: RefObject<HTMLInputElement | null>
  onHide: () => void
}

type ListKey = 'risk' | 'csd' | 'ccy' | 'cpty' | 'triage'

function toggle<T>(arr: T[], v: T) {
  return arr.includes(v) ? arr.filter((x) => x !== v) : [...arr, v]
}

function Section({ title, right, children }: { title: string; right?: ReactNode; children: ReactNode }) {
  return (
    <section className="border-b border-line px-3 py-2.5">
      <div className="mb-1.5 flex items-center justify-between">
        <h3 className="text-[10px] font-medium tracking-[0.08em] text-ink3 uppercase">{title}</h3>
        {right}
      </div>
      {children}
    </section>
  )
}

function Check({
  checked,
  onClick,
  label,
  count,
  swatch,
  title,
}: {
  checked: boolean
  onClick: () => void
  label: ReactNode
  count: number
  swatch?: string
  title?: string
}) {
  return (
    <button
      type="button"
      role="checkbox"
      aria-checked={checked}
      onClick={onClick}
      title={title}
      className={`group flex h-[22px] w-full items-center gap-2 px-1 text-left text-[12px] transition-colors duration-100 hover:bg-s3 ${
        count === 0 && !checked ? 'text-ink3' : 'text-ink2'
      }`}
    >
      <span
        className={`flex h-3 w-3 shrink-0 items-center justify-center border ${
          checked ? 'border-accent bg-accent' : 'border-line2 group-hover:border-ink3'
        }`}
        aria-hidden
      >
        {checked && <span className="h-1.5 w-1.5 bg-base" />}
      </span>
      {swatch && <span className={`h-2 w-2 shrink-0 ${swatch}`} aria-hidden />}
      <span className={`min-w-0 flex-1 truncate ${checked ? 'text-ink' : ''}`}>{label}</span>
      <span className="num text-[11px] text-ink3">{count}</span>
    </button>
  )
}

const TRIAGE_OPTS: { v: 'open' | TriageStatus; label: string }[] = [
  { v: 'open', label: 'Open' },
  { v: 'escalated', label: 'Escalated' },
  { v: 'chased', label: 'Chased' },
  { v: 'dismissed', label: 'Dismissed' },
]

const PRESETS: { label: string; min: number | null; max: number | null }[] = [
  { label: 'All', min: null, max: null },
  { label: '< 1m', min: null, max: 1e6 },
  { label: '1–5m', min: 1e6, max: 5e6 },
  { label: '≥ 5m', min: 5e6, max: null },
]

function parseMillions(s: string): number | null {
  const v = Number(s.replace(/,/g, ''))
  return s.trim() === '' || Number.isNaN(v) ? null : v * 1e6
}

export function FilterRail({ trades, filters, onChange, triage, searchRef, onHide }: Props) {
  const [cptyQ, setCptyQ] = useState('')
  const set = (patch: Partial<Filters>) => onChange({ ...filters, ...patch })

  const facet = useMemo(() => {
    const count = (key: ListKey, get: (t: Trade) => string) => {
      const m = new Map<string, number>()
      for (const t of trades) {
        if (!matches(t, filters, triage, key)) continue
        const k = get(t)
        m.set(k, (m.get(k) ?? 0) + 1)
      }
      return m
    }
    return {
      risk: count('risk', (t) => t.risk),
      csd: count('csd', (t) => t.settlement_location),
      ccy: count('ccy', (t) => t.demo.currency),
      triage: count('triage', (t) => triage[t.trade_id]?.status ?? 'open'),
      cpty: count('cpty', (t) => t.counterparty_lei),
    }
  }, [trades, filters, triage])

  const cpties = useMemo(() => {
    const m = new Map<string, { lei: string; name: string; flagged: number; total: number }>()
    for (const t of trades) {
      const e = m.get(t.counterparty_lei) ?? { lei: t.counterparty_lei, name: t.demo.counterparty_name, flagged: 0, total: 0 }
      e.total += 1
      if (t.risk !== 'LOW') e.flagged += 1
      m.set(t.counterparty_lei, e)
    }
    const q = cptyQ.toLowerCase()
    return [...m.values()]
      .filter((c) => !q || c.name.toLowerCase().includes(q) || c.lei.toLowerCase().includes(q))
      .sort((a, b) => b.flagged - a.flagged || b.total - a.total || a.name.localeCompare(b.name))
  }, [trades, cptyQ])

  const csds = ['DTCC', 'Euroclear', 'Clearstream', 'CREST']
  const ccys = useMemo(() => [...new Set(trades.map((t) => t.demo.currency))].sort(), [trades])
  const n = activeFilterCount(filters)

  return (
    <div className="flex h-full flex-col overflow-hidden">
      <div className="flex h-9 shrink-0 items-center justify-between border-b border-line px-3">
        <span className="flex-1 text-[11px] font-medium tracking-[0.08em] text-ink2 uppercase">Filters</span>
        <button
          type="button"
          onClick={() => {
            onChange(EMPTY_FILTERS)
            setCptyQ('')
          }}
          disabled={n === 0}
          className="text-[11px] text-accent transition-opacity duration-100 disabled:opacity-0"
        >
          Clear {n > 0 && <span className="num">({n})</span>}
        </button>
        <button
          type="button"
          onClick={onHide}
          title="Hide filter panel (F)"
          aria-label="Hide filter panel"
          className="ml-2 flex h-5 items-center gap-1 border border-line2 px-1.5 text-[10px] text-ink3 transition-colors duration-100 hover:text-ink"
        >
          <span aria-hidden>◂</span>
          <span className="num">F</span>
        </button>
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto">
        <Section title="Search" right={<kbd className="num border border-line2 px-1 text-[10px] text-ink3">/</kbd>}>
          <input
            ref={searchRef}
            value={filters.q}
            onChange={(e) => set({ q: e.target.value })}
            onKeyDown={(e) => {
              if (e.key === 'Escape') {
                if (filters.q) set({ q: '' })
                e.currentTarget.blur()
              }
              if (e.key === 'Enter') e.currentTarget.blur()
            }}
            placeholder="Trade ID, ISIN, LEI, name"
            aria-label="Search trades"
            className="num h-7 w-full border border-line2 bg-base px-2 text-[12px] text-ink placeholder:font-sans placeholder:text-ink3 focus:border-accent focus:outline-none"
          />
        </Section>
        <Section title="Risk band">
          {RISK_ORDER.map((r) => (
            <Check
              key={r}
              checked={filters.risk.includes(r)}
              onClick={() => set({ risk: toggle(filters.risk, r) })}
              label={r === 'MEDIUM' ? 'Medium' : r === 'HIGH' ? 'High' : 'Low'}
              count={facet.risk.get(r) ?? 0}
              swatch={RISK_BG[r]}
            />
          ))}
        </Section>
        <Section title="Triage">
          {TRIAGE_OPTS.map((o) => (
            <Check
              key={o.v}
              checked={filters.triage.includes(o.v)}
              onClick={() => set({ triage: toggle(filters.triage, o.v) })}
              label={o.label}
              count={facet.triage.get(o.v) ?? 0}
            />
          ))}
        </Section>
        <Section title="CSD">
          {csds.map((c) => (
            <Check
              key={c}
              checked={filters.csd.includes(c)}
              onClick={() => set({ csd: toggle(filters.csd, c) })}
              label={c}
              count={facet.csd.get(c) ?? 0}
            />
          ))}
        </Section>
        <Section title="Currency" right={<span className="text-[10px] text-ink3">demo</span>}>
          <div className="grid grid-cols-2 gap-x-2">
            {ccys.map((c) => (
              <Check
                key={c}
                checked={filters.ccy.includes(c)}
                onClick={() => set({ ccy: toggle(filters.ccy, c) })}
                label={<span className="num">{c}</span>}
                count={facet.ccy.get(c) ?? 0}
              />
            ))}
          </div>
        </Section>
        <Section title="Notional (USD m)">
          <div className="flex items-center gap-1.5">
            <input
              type="number"
              inputMode="decimal"
              min={0}
              step={0.5}
              placeholder="min"
              aria-label="Minimum notional in USD millions"
              value={filters.notionalMin != null ? filters.notionalMin / 1e6 : ''}
              onChange={(e) => set({ notionalMin: parseMillions(e.target.value) })}
              className="num h-7 w-full border border-line2 bg-base px-2 text-right text-[12px] text-ink placeholder:font-sans placeholder:text-ink3 focus:border-accent focus:outline-none"
            />
            <span className="text-ink3">–</span>
            <input
              type="number"
              inputMode="decimal"
              min={0}
              step={0.5}
              placeholder="max"
              aria-label="Maximum notional in USD millions"
              value={filters.notionalMax != null ? filters.notionalMax / 1e6 : ''}
              onChange={(e) => set({ notionalMax: parseMillions(e.target.value) })}
              className="num h-7 w-full border border-line2 bg-base px-2 text-right text-[12px] text-ink placeholder:font-sans placeholder:text-ink3 focus:border-accent focus:outline-none"
            />
          </div>
          <div className="mt-1.5 grid grid-cols-4 border border-line2">
            {PRESETS.map((p) => {
              const on = filters.notionalMin === p.min && filters.notionalMax === p.max
              return (
                <button
                  key={p.label}
                  type="button"
                  onClick={() => set({ notionalMin: p.min, notionalMax: p.max })}
                  className={`num h-6 border-l border-line2 text-[11px] first:border-l-0 transition-colors duration-100 ${
                    on ? 'bg-s3 text-ink' : 'text-ink3 hover:text-ink2'
                  }`}
                >
                  {p.label}
                </button>
              )
            })}
          </div>
        </Section>
        <Section
          title="Counterparty"
          right={<span className="num text-[10px] text-ink3">{filters.cpty.length ? `${filters.cpty.length} sel` : `${cpties.length}`}</span>}
        >
          <input
            value={cptyQ}
            onChange={(e) => setCptyQ(e.target.value)}
            placeholder="Filter counterparties"
            aria-label="Filter counterparty list"
            className="mb-1 h-6 w-full border border-line2 bg-base px-2 text-[11px] text-ink placeholder:text-ink3 focus:border-accent focus:outline-none"
          />
          <div className="max-h-[260px] overflow-y-auto pr-1">
            {cpties.length === 0 && <div className="py-2 text-[11px] text-ink3">No counterparty matches</div>}
            {cpties.map((c) => (
              <Check
                key={c.lei}
                checked={filters.cpty.includes(c.lei)}
                onClick={() => set({ cpty: toggle(filters.cpty, c.lei) })}
                label={
                  <>
                    {c.name}
                    {c.flagged > 0 && <span className="num ml-1.5 text-[10px] text-med">{c.flagged}▲</span>}
                  </>
                }
                title={`LEI ${c.lei}`}
                count={facet.cpty.get(c.lei) ?? 0}
              />
            ))}
          </div>
        </Section>
      </div>
    </div>
  )
}

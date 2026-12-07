import { useMemo, useState, type ReactNode } from 'react'
import type { DeskState } from '../hooks/useDesk'
import { FEATURE_LABEL } from '../lib/explain'
import { fmtCompactUsd, fmtDate, fmtDec, fmtInt, fmtPct } from '../lib/format'
import type { FeatureName, ModelCard, Trade } from '../types'

interface Props {
  trades: Trade[]
  desk: DeskState
  model: ModelCard | null
  onDrill: (kind: 'cpty' | 'csd' | 'risk', value: string) => void
}

function Panel({ title, sub, children, className }: { title: string; sub?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`flex min-w-0 flex-col border-line bg-s1 ${className ?? ''}`}>
      <header className="flex h-9 shrink-0 items-center justify-between border-b border-line px-4">
        <h2 className="text-[11px] font-medium tracking-[0.08em] text-ink2 uppercase">{title}</h2>
        {sub && <span className="text-[11px] text-ink3">{sub}</span>}
      </header>
      <div className="min-h-0 flex-1 p-4">{children}</div>
    </section>
  )
}

const STEP = 0.02
const MAX = 0.5

function Histogram({ trades, alert, high }: { trades: Trade[]; alert: number; high: number }) {
  const [hover, setHover] = useState<number | null>(null)
  const bins = useMemo(() => {
    const n = Math.round(MAX / STEP)
    const out = Array.from({ length: n + 1 }, (_, i) => ({
      lo: i * STEP,
      hi: i === n ? Infinity : (i + 1) * STEP,
      low: 0,
      med: 0,
      high: 0,
    }))
    for (const t of trades) {
      const i = Math.min(n, Math.floor(t.pof / STEP))
      const b = out[i]
      if (t.risk === 'HIGH') b.high += 1
      else if (t.risk === 'MEDIUM') b.med += 1
      else b.low += 1
    }
    return out
  }, [trades])

  const maxCount = Math.max(1, ...bins.map((b) => b.low + b.med + b.high))
  const yMax = Math.ceil(maxCount / 10) * 10
  const W = 100 / bins.length
  const H = 236
  const y = (c: number) => (c / yMax) * H
  const xOf = (v: number) => (Math.min(v, MAX + STEP) / (MAX + STEP)) * 100
  const ticks = [0, yMax / 2, yMax]
  const hb = hover != null ? bins[hover] : null

  return (
    <div>
      <div className="relative flex">
        <div className="relative mr-2 w-8 shrink-0" style={{ height: H }}>
          {ticks.map((tk) => (
            <span key={tk} className="num absolute right-0 -translate-y-1/2 text-[10px] text-ink3" style={{ top: H - y(tk) }}>
              {tk}
            </span>
          ))}
        </div>
        <div className="relative flex-1" style={{ height: H }} onMouseLeave={() => setHover(null)}>
          {ticks.map((tk) => (
            <span key={tk} className="absolute inset-x-0 h-px bg-line" style={{ top: H - y(tk) }} />
          ))}
          {bins.map((b, i) => {
            const total = b.low + b.med + b.high
            const segs = [
              { c: b.low, cls: 'bg-low/60' },
              { c: b.med, cls: 'bg-med' },
              { c: b.high, cls: 'bg-high' },
            ].filter((s) => s.c > 0)
            return (
              <div
                key={i}
                className="absolute inset-y-0 cursor-default"
                style={{ left: `${i * W}%`, width: `${W}%` }}
                onMouseEnter={() => setHover(i)}
              >
                {hover === i && <span className="absolute inset-0 bg-s3/60" />}
                <div className="absolute inset-x-[1px] bottom-0 flex flex-col-reverse gap-[2px]">
                  {segs.map((s, j) => (
                    <span
                      key={j}
                      className={`${s.cls} ${j === segs.length - 1 ? 'rounded-t-[3px]' : ''}`}
                      style={{ height: Math.max(1, y(s.c) - (j > 0 ? 2 : 0)) }}
                    />
                  ))}
                </div>
                {(b.med > 0 || b.high > 0) && total > 0 && (
                  <span
                    className="num absolute inset-x-0 text-center text-[10px] text-ink2"
                    style={{ bottom: y(total) + 3 }}
                  >
                    {total}
                  </span>
                )}
              </div>
            )
          })}
          {[
            { v: alert, label: `alert ${alert.toFixed(3)}`, cls: 'bg-med', tcls: 'text-med left-1' },
            { v: high, label: `high ${high.toFixed(2)}`, cls: 'bg-high', tcls: 'text-high right-1' },
          ].map((m) => (
            <div key={m.label} className="pointer-events-none absolute inset-y-0 w-0" style={{ left: `${xOf(m.v)}%` }}>
              <span className={`absolute inset-y-0 left-0 w-px ${m.cls}`} />
              <span className={`num absolute -top-4 text-[10px] whitespace-nowrap ${m.tcls}`}>{m.label}</span>
            </div>
          ))}
          {hb && (
            <div
              className="pointer-events-none absolute top-2 z-10 border border-line2 bg-base px-2.5 py-1.5 text-[11px] shadow-lg"
              style={{
                left: `${Math.min(70, (hover ?? 0) * W + W)}%`,
              }}
            >
              <div className="num text-ink">
                PoF {hb.lo.toFixed(2)}
                {Number.isFinite(hb.hi) ? `–${hb.hi.toFixed(2)}` : '+'}
              </div>
              <div className="num text-ink2">{fmtInt(hb.low + hb.med + hb.high)} trades</div>
              {hb.med + hb.high > 0 && <div className="num text-ink3">{hb.med + hb.high} above alert</div>}
            </div>
          )}
        </div>
      </div>
      <div className="relative mt-1 ml-10 h-4">
        {[0, 0.1, 0.2, 0.3, 0.4, 0.5].map((v) => (
          <span key={v} className="num absolute -translate-x-1/2 text-[10px] text-ink3" style={{ left: `${xOf(v)}%` }}>
            {v.toFixed(1)}
          </span>
        ))}
      </div>
      <div className="mt-2 ml-10 flex items-center gap-4 text-[11px] text-ink3">
        {[
          { cls: 'bg-low/60', l: 'Low' },
          { cls: 'bg-med', l: 'Medium' },
          { cls: 'bg-high', l: 'High' },
        ].map((k) => (
          <span key={k.l} className="flex items-center gap-1.5">
            <span className={`h-2 w-2 ${k.cls}`} />
            {k.l}
          </span>
        ))}
        <span className="ml-auto">Calibrated PoF, bins of {STEP.toFixed(2)}</span>
      </div>
    </div>
  )
}

interface Group {
  key: string
  label: string
  sub?: string
  flagged: number
  total: number
  expected: number
  notional: number
}

function GroupBars({ groups, onPick, emptyLabel }: { groups: Group[]; onPick: (key: string) => void; emptyLabel: string }) {
  const [hover, setHover] = useState<string | null>(null)
  if (groups.length === 0) return <div className="py-6 text-center text-[12px] text-ink3">{emptyLabel}</div>
  const max = Math.max(...groups.map((g) => g.expected), 0.0001)
  return (
    <div role="table" aria-label="Expected fails by group">
      <div role="row" className="grid grid-cols-[minmax(0,1.1fr)_44px_minmax(0,1.6fr)_44px] gap-x-3 pb-1 text-[10px] tracking-[0.08em] text-ink3 uppercase">
        <span role="columnheader">Name</span>
        <span role="columnheader" className="text-right">Alerts</span>
        <span role="columnheader" title="Expected fails: sum of calibrated PoF">Exp. fails Σ PoF</span>
        <span role="columnheader" className="sr-only">Value</span>
      </div>
      {groups.map((g) => (
        <button
          key={g.key}
          type="button"
          role="row"
          onClick={() => onPick(g.key)}
          onMouseEnter={() => setHover(g.key)}
          onMouseLeave={() => setHover(null)}
          title={`${g.label}: ${g.total} trades, ${g.flagged} alerts, $${fmtCompactUsd(g.notional)} notional at risk. Click to filter the blotter.`}
          className={`grid h-6 w-full grid-cols-[minmax(0,1.1fr)_44px_minmax(0,1.6fr)_44px] items-center gap-x-3 text-left transition-colors duration-100 ${
            hover === g.key ? 'bg-s3' : ''
          }`}
        >
          <span role="cell" className="truncate text-[12px] text-ink">
            {g.label}
            {g.sub && <span className="num ml-1.5 text-[10px] text-ink3">{g.sub}</span>}
          </span>
          <span role="cell" className={`num text-right text-[12px] ${g.flagged ? 'text-med' : 'text-ink3'}`}>
            {g.flagged}
          </span>
          <span role="cell" className="relative h-full">
            <span
              className="absolute top-1/2 left-0 h-[12px] -translate-y-1/2 rounded-r-[3px] bg-accent/80"
              style={{ width: `${Math.max(1, (g.expected / max) * 100)}%` }}
            />
          </span>
          <span role="cell" className="num text-right text-[12px] text-ink2">
            {g.expected.toFixed(2)}
          </span>
        </button>
      ))}
    </div>
  )
}

function Metric({ label, value, sub, title }: { label: string; value: ReactNode; sub?: ReactNode; title?: string }) {
  return (
    <div className="border-b border-line/70 py-2" title={title}>
      <div className="text-[10px] tracking-[0.08em] text-ink3 uppercase">{label}</div>
      <div className="flex items-baseline justify-between gap-2">
        <span className="num text-[18px] text-ink">{value}</span>
        {sub && <span className="num text-[11px] text-ink3">{sub}</span>}
      </div>
    </div>
  )
}

function ModelHealth({ model, desk }: { model: ModelCard | null; desk: DeskState }) {
  if (!model) return <div className="text-[12px] text-ink3">Model card unavailable.</div>
  const drift = model.drift
  const worst = drift.reduce((a, d) => (d.psi > a ? d.psi : a), 0)
  const status = drift.some((d) => d.status === 'ALERT') ? 'ALERT' : drift.some((d) => d.status === 'WARN') ? 'WARN' : 'OK'
  const statusCls = status === 'ALERT' ? 'text-high' : status === 'WARN' ? 'text-med' : 'text-low'
  const live = !desk.offline && !desk.healthError && desk.health?.model_loaded
  return (
    <div className="flex h-full flex-col">
      <div className="grid grid-cols-2 gap-x-5">
        <Metric label="ROC-AUC" value={fmtDec(model.roc_auc, 3)} title="Test period, time-based split" />
        <Metric
          label="PR-AUC"
          value={fmtDec(model.pr_auc, 3)}
          sub={model.pr_auc && model.pr_auc_random_baseline ? `${(model.pr_auc / model.pr_auc_random_baseline).toFixed(1)}× rand` : undefined}
        />
        <Metric label="Recall @ alert" value={fmtPct(model.recall, 1)} title="Share of actual fails flagged at the deployed threshold" />
        <Metric label="Precision @ alert" value={fmtPct(model.precision, 1)} />
        <Metric label="Brier (calibrated)" value={fmtDec(model.brier_calibrated, 4)} sub={model.brier_skill_score != null ? `skill ${model.brier_skill_score.toFixed(2)}` : undefined} />
        <Metric label="Flag rate" value={fmtPct(model.flag_rate, 1)} sub={model.base_fail_rate != null ? `base ${fmtPct(model.base_fail_rate, 2)}` : undefined} />
      </div>
      <dl className="mt-3 space-y-1 text-[11px]">
        <div className="flex justify-between">
          <dt className="text-ink3">Drift vs training (PSI)</dt>
          <dd className="num">
            <span className={statusCls}>{status}</span>
            <span className="ml-2 text-ink3">max {worst.toFixed(3)} · {drift.length} inputs</span>
          </dd>
        </div>
        <div className="flex justify-between">
          <dt className="text-ink3">Alert threshold (cost-optimal)</dt>
          <dd className="num text-ink2">{desk.alert.toFixed(4)}</dd>
        </div>
        <div className="flex justify-between">
          <dt className="text-ink3">Calibration</dt>
          <dd className="text-ink2">{model.calibration ? 'Platt on logit' : 'none'}</dd>
        </div>
        <div className="flex justify-between">
          <dt className="text-ink3">Test window</dt>
          <dd className="num text-ink2">
            {model.test_split ? `${fmtDate(model.test_split.start)} – ${fmtDate(model.test_split.end)} · ${fmtInt(model.test_split.rows)}` : '—'}
          </dd>
        </div>
        <div className="flex justify-between">
          <dt className="text-ink3">Model</dt>
          <dd className="num text-ink2">
            {model.selected_model} · {model.trained_at ? fmtDate(model.trained_at) : '—'}
          </dd>
        </div>
        <div className="flex justify-between">
          <dt className="text-ink3">Serving</dt>
          <dd className="num">
            <span className={live ? 'text-low' : desk.offline ? 'text-ink3' : 'text-high'}>
              {live ? 'live' : desk.offline ? 'offline' : desk.healthError ? 'down' : '…'}
            </span>
            {desk.latencyMs != null && !desk.offline && <span className="ml-2 text-ink3">{desk.latencyMs.toFixed(1)} ms</span>}
          </dd>
        </div>
      </dl>
    </div>
  )
}

function GlobalDrivers({ model }: { model: ModelCard | null }) {
  const rows = model?.global_shap ?? []
  if (!rows.length) return <div className="text-[12px] text-ink3">Global SHAP unavailable.</div>
  const max = Math.max(...rows.map((r) => r[1]))
  return (
    <div>
      {rows.map(([f, v]) => (
        <div key={f} className="grid h-6 grid-cols-[minmax(0,1.2fr)_minmax(0,1.4fr)_44px] items-center gap-x-3">
          <span className="truncate text-[12px] text-ink">{FEATURE_LABEL[f as FeatureName] ?? f}</span>
          <span className="relative h-full">
            <span
              className="absolute top-1/2 left-0 h-[10px] -translate-y-1/2 rounded-r-[3px] bg-ink3"
              style={{ width: `${Math.max(1, (v / max) * 100)}%` }}
            />
          </span>
          <span className="num text-right text-[12px] text-ink2">{v.toFixed(3)}</span>
        </div>
      ))}
      <p className="mt-2 text-[11px] text-ink3">Mean |SHAP| on log-odds, 3,000 test-period trades.</p>
    </div>
  )
}

export function Overview({ trades, desk, model, onDrill }: Props) {
  const byCpty = useMemo(() => {
    const m = new Map<string, Group>()
    for (const t of trades) {
      const g = m.get(t.counterparty_lei) ?? {
        key: t.counterparty_lei,
        label: t.demo.counterparty_name,
        sub: t.counterparty_lei.slice(0, 4),
        flagged: 0,
        total: 0,
        expected: 0,
        notional: 0,
      }
      g.total += 1
      g.expected += t.pof
      if (t.risk !== 'LOW') {
        g.flagged += 1
        g.notional += t.trade_value_usd
      }
      m.set(t.counterparty_lei, g)
    }
    return [...m.values()].sort((a, b) => b.expected - a.expected).slice(0, 12)
  }, [trades])

  const byCsd = useMemo(() => {
    const m = new Map<string, Group>()
    for (const t of trades) {
      const k = t.settlement_location
      const g = m.get(k) ?? { key: k, label: k, flagged: 0, total: 0, expected: 0, notional: 0 }
      g.total += 1
      g.expected += t.pof
      if (t.risk !== 'LOW') {
        g.flagged += 1
        g.notional += t.trade_value_usd
      }
      m.set(k, g)
    }
    return [...m.values()].sort((a, b) => b.expected - a.expected)
  }, [trades])

  const flagged = trades.filter((t) => t.risk !== 'LOW').length

  return (
    <div className="grid min-h-full grid-cols-12 gap-px bg-line">
      <Panel
        title="PoF distribution"
        sub={
          <span className="num">
            {fmtInt(trades.length)} trades · {flagged} above alert
          </span>
        }
        className="col-span-12 wide:col-span-8"
      >
        <div className="pt-4">
          <Histogram trades={trades} alert={desk.alert} high={desk.high} />
        </div>
      </Panel>
      <Panel title="Model health" sub="test period" className="col-span-6 wide:col-span-4">
        <ModelHealth model={model} desk={desk} />
      </Panel>
      <Panel title="What drives risk overall" className="col-span-6 wide:order-last wide:col-span-4">
        <GlobalDrivers model={model} />
      </Panel>
      <Panel title="Fails by counterparty" sub="top 12 · click to filter" className="col-span-7 wide:col-span-5">
        <GroupBars groups={byCpty} onPick={(k) => onDrill('cpty', k)} emptyLabel="No trades" />
      </Panel>
      <Panel title="Fails by CSD" sub="click to filter" className="col-span-5 wide:col-span-3">
        <GroupBars groups={byCsd} onPick={(k) => onDrill('csd', k)} emptyLabel="No trades" />
      </Panel>
    </div>
  )
}

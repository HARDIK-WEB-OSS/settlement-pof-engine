import { animate, useReducedMotion } from 'motion/react'
import { memo, useEffect, useRef, type ReactNode } from 'react'
import { assetLabel } from '../lib/explain'
import { fmtDate,fmtPof, fmtTime, fmtUsd, shortId } from '../lib/format'
import { RISK_BG, RISK_LABEL, RISK_TEXT } from '../lib/risk'
import type { SortKey, Trade, TriageEntry } from '../types'

interface Col {
  key: SortKey
  label: string
  align: 'left' | 'right'
  width: string
  narrowHidden?: boolean
  title?: string
}

const COLS: Col[] = [
  { key: 'risk', label: 'Risk', align: 'left', width: 'w-[64px]' },
  { key: 'pof', label: 'PoF', align: 'right', width: 'w-[118px]', title: 'Calibrated probability of failure' },
  { key: 'trade_id', label: 'Trade', align: 'left', width: 'w-[84px]' },
  { key: 'counterparty', label: 'Counterparty', align: 'left', width: '' },
  { key: 'isin', label: 'ISIN', align: 'left', width: 'w-[112px]', title: 'Demo enrichment' },
  { key: 'currency', label: 'Ccy', align: 'left', width: 'w-[44px]', title: 'Demo enrichment' },
  { key: 'csd', label: 'CSD', align: 'left', width: 'w-[84px]' },
  { key: 'asset', label: 'Asset', align: 'left', width: 'w-[104px]', narrowHidden: true },
  { key: 'ssi', label: 'SSI', align: 'left', width: 'w-[78px]' },
  { key: 'notional', label: 'Notional USD', align: 'right', width: 'w-[118px]' },
  { key: 'exec', label: 'Exec', align: 'right', width: 'w-[54px]', narrowHidden: true },
  { key: 'settle', label: 'Settle', align: 'right', width: 'w-[78px]' },
  { key: 'triage', label: 'Triage', align: 'left', width: 'w-[84px]' },
]

interface Props {
  rows: Trade[]
  selectedId: string | null
  openId: string | null
  onSelect: (id: string) => void
  onOpen: (id: string) => void
  sortKey: SortKey
  sortDir: 'asc' | 'desc'
  onSort: (k: SortKey) => void
  triage: Record<string, TriageEntry>
  pofScaleMax: number
}

const TRIAGE_STYLE: Record<string, string> = {
  escalated: 'border-ink2 text-ink',
  chased: 'border-line2 text-ink2',
  dismissed: 'border-transparent text-ink3',
}

const SSI_STYLE: Record<string, string> = {
  Missing: 'text-ink',
  Unverified: 'text-ink2',
  Verified: 'text-ink3',
}

function Th({ col, sortKey, sortDir, onSort }: { col: Col; sortKey: SortKey; sortDir: 'asc' | 'desc'; onSort: (k: SortKey) => void }) {
  const active = sortKey === col.key
  return (
    <th
      scope="col"
      aria-sort={active ? (sortDir === 'asc' ? 'ascending' : 'descending') : 'none'}
      className={`sticky top-0 z-10 h-8 border-b border-line bg-s1 px-2 font-medium ${col.width} ${
        col.narrowHidden ? 'hidden wide:table-cell' : ''
      }`}
    >
      <button
        type="button"
        onClick={() => onSort(col.key)}
        title={col.title}
        className={`flex w-full items-center gap-1 text-[10px] tracking-[0.08em] uppercase transition-colors duration-100 ${
          col.align === 'right' ? 'justify-end' : 'justify-start'
        } ${active ? 'text-ink' : 'text-ink3 hover:text-ink2'}`}
      >
        {col.label}
        <span className={`num text-[9px] ${active ? 'text-accent' : 'text-transparent'}`} aria-hidden>
          {sortDir === 'asc' ? '▲' : '▼'}
        </span>
      </button>
    </th>
  )
}

function Td({ children, className, hidden }: { children: ReactNode; className?: string; hidden?: boolean }) {
  return <td className={`h-7 px-2 whitespace-nowrap ${hidden ? 'hidden wide:table-cell' : ''} ${className ?? ''}`}>{children}</td>
}

const Row = memo(function Row({
  t,
  selected,
  open,
  triage,
  onSelect,
  onOpen,
  pofScaleMax,
}: {
  t: Trade
  selected: boolean
  open: boolean
  triage: TriageEntry | undefined
  onSelect: (id: string) => void
  onOpen: (id: string) => void
  pofScaleMax: number
}) {
  const ref = useRef<HTMLTableRowElement>(null)
  const reduce = useReducedMotion()

  useEffect(() => {
    const el = ref.current
    if (!el || reduce || Date.now() - t.updatedAt > 1500) return
    const controls = animate(
      el,
      { backgroundColor: ['rgba(61,139,253,0.26)', 'rgba(61,139,253,0)'] },
      { duration: 0.9, ease: 'easeOut' },
    )
    controls.then(() => {
      el.style.backgroundColor = ''
    })
    return () => {
      controls.stop()
      el.style.backgroundColor = ''
    }
  }, [t.updatedAt, reduce])

  useEffect(() => {
    if (selected) ref.current?.scrollIntoView({ block: 'nearest' })
  }, [selected])

  const dismissed = triage?.status === 'dismissed'
  const barW = Math.min(100, (t.pof / pofScaleMax) * 100)

  return (
    <tr
      ref={ref}
      data-trade-id={t.trade_id}
      aria-selected={selected}
      onClick={() => {
        onSelect(t.trade_id)
        onOpen(t.trade_id)
      }}
            className={`relative cursor-pointer border-b border-line/70 transition-colors duration-100 ${
        selected ? 'bg-s3' : open ? 'bg-s2' : 'hover:bg-s2'
      } ${dismissed ? 'opacity-45' : ''}`}
    >
      <Td className="relative">
        {selected && <span className="absolute inset-y-0 left-0 w-[2px] bg-accent" aria-hidden />}
        <span className={`inline-flex items-center gap-1.5 text-[11px] font-medium ${RISK_TEXT[t.risk]}`}>
          <span className={`h-2 w-2 ${RISK_BG[t.risk]}`} aria-hidden />
          {RISK_LABEL[t.risk]}
        </span>
      </Td>
      <Td className="text-right">
        <div className="flex items-center justify-end gap-2">
          <span className="relative h-[3px] w-10 bg-line" aria-hidden>
            <span className={`absolute inset-y-0 left-0 ${RISK_BG[t.risk]}`} style={{ width: `${barW}%` }} />
          </span>
          <span className={`num text-[12px] ${t.risk === 'LOW' ? 'text-ink2' : 'text-ink'}`}>{fmtPof(t.pof)}</span>
        </div>
      </Td>
      <Td>
        <span className="num text-[12px] text-ink2" title={t.trade_id}>
          {shortId(t.trade_id)}
        </span>
      </Td>
      <Td className="max-w-0">
        <div className="truncate text-ink" title={`LEI ${t.counterparty_lei}`}>
          {t.demo.counterparty_name}
        </div>
      </Td>
      <Td>
        <span className="num text-[12px] text-ink2">{t.demo.isin}</span>
      </Td>
      <Td>
        <span className="num text-[12px] text-ink2">{t.demo.currency}</span>
      </Td>
      <Td className="text-ink2">{t.settlement_location}</Td>
      <Td hidden className="text-ink2">
        {assetLabel(t.asset_class)}
      </Td>
      <Td className={SSI_STYLE[t.ssi_status]}>{t.ssi_status}</Td>
      <Td className="text-right">
        <span className="num text-[12px] text-ink" title={`$${fmtUsd(t.trade_value_usd)}`}>
          {fmtUsd(t.trade_value_usd)}
        </span>
      </Td>
      <Td hidden className="text-right">
        <span className="num text-[12px] text-ink2">{fmtTime(t.exec_display)}</span>
      </Td>
      <Td className="text-right">
        <span className="num text-[12px] text-ink2">{fmtDate(t.settle_display)}</span>
      </Td>
      <Td>
        {triage ? (
          <span
            className={`inline-block border px-1.5 text-[10px] leading-[16px] font-medium tracking-[0.06em] uppercase ${TRIAGE_STYLE[triage.status]}`}
          >
            {triage.status}
          </span>
        ) : t.risk !== 'LOW' ? (
          <span className="text-[11px] text-ink3">open</span>
        ) : null}
      </Td>
    </tr>
  )
})

export function Blotter({ rows, selectedId, openId, onSelect, onOpen, sortKey, sortDir, onSort, triage, pofScaleMax }: Props) {
  return (
    <table className="w-full table-fixed border-collapse text-[12px]">
      <caption className="sr-only">Trades ranked by probability of settlement failure</caption>
      <thead>
        <tr>
          {COLS.map((c) => (
            <Th key={c.key} col={c} sortKey={sortKey} sortDir={sortDir} onSort={onSort} />
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map((t) => (
          <Row
            key={t.trade_id}
            t={t}
            selected={t.trade_id === selectedId}
            open={t.trade_id === openId}
            triage={triage[t.trade_id]}
            onSelect={onSelect}
            onOpen={onOpen}
            pofScaleMax={pofScaleMax}
          />
        ))}
      </tbody>
    </table>
  )
}

export function BlotterSkeleton({ rows = 18 }: { rows?: number }) {
  return (
    <div aria-busy="true" aria-label="Loading trades">
      <div className="flex h-8 items-center gap-4 border-b border-line bg-s1 px-2">
        {[48, 70, 60, 180, 90, 30, 60, 60, 90, 60, 60].map((w, i) => (
          <span key={i} className="skeleton h-2" style={{ width: w }} />
        ))}
      </div>
      {Array.from({ length: rows }).map((_, i) => (
        <div key={i} className="flex h-7 items-center gap-4 border-b border-line/70 px-2" style={{ opacity: 1 - i * 0.04 }}>
          {[48, 70, 60, 180, 90, 30, 60, 60, 90, 60, 60].map((w, j) => (
            <span key={j} className="skeleton h-2" style={{ width: w * (0.7 + ((i * 7 + j * 3) % 5) * 0.08) }} />
          ))}
        </div>
      ))}
    </div>
  )
}

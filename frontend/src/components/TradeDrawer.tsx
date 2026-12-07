import { motion } from 'motion/react'
import type { ReactNode } from 'react'
import { assetLabel, suggestedAction } from '../lib/explain'
import { fmtDate, fmtMinutes, fmtPof, fmtUsd, shortId } from '../lib/format'
import { RISK_BG, RISK_TEXT } from '../lib/risk'
import type { ModelCard, Trade, TriageEntry, TriageStatus } from '../types'
import { ShapWaterfall } from './ShapWaterfall'

interface Props {
  trade: Trade
  model: ModelCard | null
  deskAvg: number
  alert: number
  high: number
  triage: TriageEntry | undefined
  onTriage: (status: TriageStatus | null) => void
  onClose: () => void
}

const ACTIONS: { status: TriageStatus; label: string; key: string }[] = [
  { status: 'chased', label: 'Mark chased', key: 'C' },
  { status: 'escalated', label: 'Escalate', key: 'E' },
  { status: 'dismissed', label: 'Dismiss', key: 'D' },
]

function Field({ label, children, demo }: { label: string; children: ReactNode; demo?: boolean }) {
  return (
    <div className="flex items-baseline justify-between gap-3 border-b border-line/70 py-1">
      <dt className="text-[11px] text-ink3">
        {label}
        {demo && <span className="ml-1 text-[9px] tracking-[0.08em] text-ink3/70 uppercase">demo</span>}
      </dt>
      <dd className="min-w-0 truncate text-right text-[12px] text-ink">{children}</dd>
    </div>
  )
}

function H({ children, right }: { children: ReactNode; right?: ReactNode }) {
  return (
    <div className="mb-2 flex items-center justify-between">
      <h3 className="text-[10px] font-medium tracking-[0.08em] text-ink3 uppercase">{children}</h3>
      {right}
    </div>
  )
}

const logit = (p: number) => Math.log(p / (1 - p))

export function TradeDrawer({ trade: t, model, deskAvg, alert, high, triage, onTriage, onClose }: Props) {
  const cal = model?.calibration
  const alertLogit = cal ? (logit(alert) - cal.b) / cal.a : null
  const action = suggestedAction(t, deskAvg)
  const missCost = model?.costs?.missed_fail_usd ?? null
  const ratio = t.pof / alert
  const mismatch = t.source === 'api' && Math.abs(t.pof - t.snapshot_pof) > 1e-4

  return (
    <motion.aside
      key="drawer"
      initial={{ x: '100%' }}
      animate={{ x: 0 }}
      exit={{ x: '100%' }}
      transition={{ duration: 0.16, ease: [0.2, 0, 0, 1] }}
      className="absolute inset-y-0 right-0 z-30 flex w-[440px] flex-col border-l border-line2 bg-s1 shadow-[-12px_0_24px_-12px_rgba(0,0,0,0.6)] wide:w-[500px]"
      role="dialog"
      aria-label={`Trade ${shortId(t.trade_id)} detail`}
    >
      <div className="flex h-9 shrink-0 items-center justify-between border-b border-line px-4">
        <div className="flex items-baseline gap-2">
          <span className="text-[10px] font-medium tracking-[0.08em] text-ink3 uppercase">Trade</span>
          <span className="num text-[12px] text-ink" title={t.trade_id}>
            {t.trade_id}
          </span>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="flex h-6 items-center gap-1.5 px-1.5 text-[11px] text-ink3 hover:text-ink"
          aria-label="Close trade detail"
        >
          <kbd className="num border border-line2 px-1 text-[10px]">Esc</kbd>
        </button>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto">
        <section className="grid grid-cols-[1fr_auto] gap-4 border-b border-line px-4 py-3">
          <div>
            <div className="text-[10px] font-medium tracking-[0.08em] text-ink3 uppercase">Probability of failure</div>
            <div className="mt-0.5 flex items-baseline gap-3">
              <span className={`num text-[34px] leading-none font-medium ${RISK_TEXT[t.risk]}`}>{fmtPof(t.pof)}</span>
              <span className={`inline-flex items-center gap-1.5 text-[11px] font-medium ${RISK_TEXT[t.risk]}`}>
                <span className={`h-2 w-2 ${RISK_BG[t.risk]}`} aria-hidden />
                {t.risk}
              </span>
            </div>
            <div className="mt-2 text-[12px] text-ink2">
              {t.risk === 'LOW' ? (
                <>
                  Below the alert threshold <span className="num">{fmtPof(alert)}</span>
                </>
              ) : (
                <>
                  <span className="num text-ink">{ratio.toFixed(1)}×</span> the alert threshold{' '}
                  <span className="num">{fmtPof(alert)}</span>
                  {t.risk === 'MEDIUM' && (
                    <>
                      {' '}
                      · HIGH at <span className="num">{high.toFixed(2)}</span>
                    </>
                  )}
                </>
              )}
            </div>
          </div>
          <div className="text-right">
            <div className="text-[10px] font-medium tracking-[0.08em] text-ink3 uppercase">Notional USD</div>
            <div className="num mt-0.5 text-[18px] text-ink">{fmtUsd(t.trade_value_usd)}</div>
            {missCost != null && (
              <div className="mt-2 text-[11px] text-ink3" title="PoF × stated cost of a missed fail">
                Exp. miss cost <span className="num text-ink2">${(t.pof * missCost).toFixed(0)}</span>
              </div>
            )}
          </div>
          <div className="col-span-2 flex items-center gap-2 text-[11px] text-ink3">
            <span className="num text-ink2">{t.demo.counterparty_name}</span>
            <span>·</span>
            <span>{t.settlement_location}</span>
            <span>·</span>
            <span>
              settles <span className="num text-ink2">{fmtDate(t.settle_display)}</span>
            </span>
            <span className="ml-auto">{t.source === 'api' ? 'scored live by API' : 'snapshot score (API offline)'}</span>
          </div>
        </section>

        <section className="border-b border-line px-4 py-3">
          <H right={triage ? <span className="num text-[11px] text-ink3">{new Date(triage.at).toLocaleTimeString([], { hour12: false })}</span> : null}>
            Triage
          </H>
          <div className="grid grid-cols-3 gap-px border border-line2 bg-line2">
            {ACTIONS.map((a) => {
              const on = triage?.status === a.status
              return (
                <button
                  key={a.status}
                  type="button"
                  aria-pressed={on}
                  onClick={() => onTriage(on ? null : a.status)}
                  className={`flex h-8 items-center justify-center gap-2 text-[12px] font-medium transition-colors duration-100 ${
                    on ? 'bg-accent text-base' : 'bg-s1 text-ink hover:bg-s3'
                  }`}
                >
                  {a.label}
                  <kbd className={`num text-[10px] ${on ? 'text-base/70' : 'text-ink3'}`}>{a.key}</kbd>
                </button>
              )
            })}
          </div>
          {action && (
            <div className="mt-3 border-l-2 border-accent pl-3">
              <div className="text-[10px] font-medium tracking-[0.08em] text-ink3 uppercase">Do first</div>
              <div className="mt-0.5 text-[13px] text-ink">{action.action}</div>
              <div className="text-[11px] text-ink3">Rule of thumb: {action.because}.</div>
            </div>
          )}
        </section>

        <section className="border-b border-line px-4 py-3">
          <H right={<span className="text-[10px] text-ink3">log-odds</span>}>Why this score</H>
          {t.shap.drivers.length ? (
            <ShapWaterfall trade={t} pof={t.pof} deskAvg={deskAvg} alertLogit={alertLogit} />
          ) : (
            <div className="py-4 text-[12px] text-ink3">No SHAP explanation in the snapshot for this trade.</div>
          )}
          {mismatch && (
            <div className="mt-2 text-[11px] text-med">
              Live score differs from the snapshot used for SHAP ({fmtPof(t.snapshot_pof)}). Rebuild the snapshot.
            </div>
          )}
        </section>

        <section className="px-4 py-3">
          <H>Trade details</H>
          <dl>
            <Field label="Counterparty" demo>
              {t.demo.counterparty_name}
            </Field>
            <Field label="Counterparty LEI">
              <span className="num">{t.counterparty_lei}</span>
            </Field>
            <Field label="ISIN" demo>
              <span className="num">{t.demo.isin}</span>
            </Field>
            <Field label="Currency" demo>
              <span className="num">{t.demo.currency}</span>
            </Field>
            <Field label="Asset class">{assetLabel(t.asset_class)}</Field>
            <Field label="CSD">{t.settlement_location}</Field>
            <Field label="Cross-border">{t.cross_border ? 'Yes' : 'No'}</Field>
            <Field label="SSI status">{t.ssi_status}</Field>
            <Field label="Counterparty 30d fail rate">
              <span className="num">{(t.historical_fail_rate_30d * 100).toFixed(2)}%</span>
              <span className="num ml-2 text-ink3">desk {(deskAvg * 100).toFixed(2)}%</span>
            </Field>
            <Field label="Executed">
              <span className="num">
                {fmtDate(t.exec_display)} {t.exec_display.slice(11, 16)}
              </span>
            </Field>
            <Field label="Time to cutoff at execution">
              <span className="num">{fmtMinutes(t.minutes_to_cutoff)}</span>
            </Field>
            <Field label="Settle date (T+1)">
              <span className="num">{fmtDate(t.settle_display)}</span>
            </Field>
            <Field label="Source data trade date" demo>
              <span className="num text-ink3">{fmtDate(t.execution_timestamp)}</span>
            </Field>
          </dl>
          <p className="mt-2 text-[10px] leading-snug text-ink3">
            Fields marked demo are generated for display and never sent to the model. Dates are shifted to the current session; the model scored the original timestamp.
          </p>
        </section>
      </div>
    </motion.aside>
  )
}

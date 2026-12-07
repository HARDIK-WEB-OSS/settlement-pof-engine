import { useMemo, useState } from 'react'
import { describeDriver, FEATURE_LABEL } from '../lib/explain'
import { fmtSigned } from '../lib/format'
import type { SnapshotTrade } from '../types'

interface Props {
  trade: SnapshotTrade
  pof: number
  deskAvg: number
  alertLogit: number | null
  top?: number
}

interface Step {
  key: string
  label: string
  detail: string
  value: number
  from: number
  to: number
}

export function ShapWaterfall({ trade, pof, deskAvg, alertLogit, top = 6 }: Props) {
  const [hover, setHover] = useState<string | null>(null)

  const { steps, lo, hi, base, end } = useMemo(() => {
    const drivers = trade.shap.drivers
    const head = drivers.slice(0, top)
    const rest = drivers.slice(top)
    let cum = trade.shap.base_logit
    const out: Step[] = head.map((d) => {
      const from = cum
      cum += d.contribution
      return {
        key: d.feature,
        label: describeDriver(d.feature, trade, deskAvg),
        detail: FEATURE_LABEL[d.feature],
        value: d.contribution,
        from,
        to: cum,
      }
    })
    if (rest.length) {
      const v = rest.reduce((a, d) => a + d.contribution, 0)
      out.push({
        key: 'other',
        label: `${rest.length} other factors combined`,
        detail: rest.map((d) => FEATURE_LABEL[d.feature]).join(', '),
        value: v,
        from: cum,
        to: cum + v,
      })
      cum += v
    }
    const pts = [trade.shap.base_logit, ...out.map((s) => s.to)]
    if (alertLogit != null) pts.push(alertLogit)
    const min = Math.min(...pts)
    const max = Math.max(...pts)
    const pad = (max - min) * 0.06 || 0.5
    return { steps: out, lo: min - pad, hi: max + pad, base: trade.shap.base_logit, end: cum }
  }, [trade, deskAvg, alertLogit, top])

  const x = (v: number) => ((v - lo) / (hi - lo)) * 100
  const hovered = steps.find((s) => s.key === hover)

  return (
    <div>
      <div className="grid grid-cols-[minmax(0,1fr)_150px_52px] items-center gap-x-3 text-[10px] tracking-[0.08em] text-ink3 uppercase">
        <span>Driver</span>
        <span className="flex justify-between">
          <span>lowers</span>
          <span>raises</span>
        </span>
        <span className="text-right">SHAP</span>
      </div>
      <div className="mt-1 border-t border-line" role="list" aria-label="Top drivers of this trade's failure probability">
        <div className="grid grid-cols-[minmax(0,1fr)_150px_52px] items-center gap-x-3 border-b border-line/70 py-1.5">
          <span className="text-[12px] text-ink3">Typical trade (model baseline)</span>
          <span className="relative h-4">
            <span className="absolute inset-y-0 w-px bg-ink3" style={{ left: `${x(base)}%` }} />
          </span>
          <span className="num text-right text-[11px] text-ink3">{base.toFixed(2)}</span>
        </div>
        {steps.map((s) => {
          const left = x(Math.min(s.from, s.to))
          const width = Math.max(0.8, Math.abs(x(s.to) - x(s.from)))
          const up = s.value >= 0
          return (
            <div
              key={s.key}
              role="listitem"
              onMouseEnter={() => setHover(s.key)}
              onMouseLeave={() => setHover(null)}
              className={`grid grid-cols-[minmax(0,1fr)_150px_52px] items-center gap-x-3 border-b border-line/70 py-1.5 transition-colors duration-100 ${
                hover === s.key ? 'bg-s3' : ''
              }`}
            >
              <span className={`text-[12px] leading-snug ${s.key === 'other' ? 'text-ink3' : 'text-ink'}`}>{s.label}</span>
              <span className="relative h-4">
                {alertLogit != null && (
                  <span className="absolute inset-y-[-6px] w-px bg-med/40" style={{ left: `${x(alertLogit)}%` }} aria-hidden />
                )}
                <span
                  className={`absolute top-1/2 h-[10px] -translate-y-1/2 ${up ? 'bg-high' : 'bg-low'} ${
                    up ? 'rounded-r-[2px]' : 'rounded-l-[2px]'
                  }`}
                  style={{ left: `${left}%`, width: `${width}%` }}
                />
              </span>
              <span className={`num text-right text-[12px] ${up ? 'text-ink' : 'text-ink2'}`}>{fmtSigned(s.value, 2)}</span>
            </div>
          )
        })}
        <div className="grid grid-cols-[minmax(0,1fr)_150px_52px] items-center gap-x-3 py-1.5">
          <span className="text-[12px] font-medium text-ink">
            This trade <span className="font-normal text-ink3">→ calibrated PoF</span>{' '}
            <span className="num">{pof.toFixed(4)}</span>
          </span>
          <span className="relative h-4">
            {alertLogit != null && (
              <span
                className="num absolute -top-0.5 -translate-x-1/2 text-[9px] text-med"
                style={{ left: `${x(alertLogit)}%` }}
              >
                alert
              </span>
            )}
            <span className="absolute inset-y-0 w-[2px] bg-ink" style={{ left: `${x(end)}%` }} />
          </span>
          <span className="num text-right text-[12px] font-medium text-ink">{end.toFixed(2)}</span>
        </div>
      </div>
      <div className="mt-1.5 min-h-[30px] text-[11px] leading-snug text-ink3">
        {hovered ? (
          <>
            <span className="text-ink2">{hovered.detail}</span>: moves the score from{' '}
            <span className="num text-ink2">{hovered.from.toFixed(2)}</span> to{' '}
            <span className="num text-ink2">{hovered.to.toFixed(2)}</span> (log-odds).
          </>
        ) : (
          <>Exact TreeSHAP on the model's log-odds, from the snapshot. Red raises fail risk, green lowers it. Calibration is monotonic, so directions hold for PoF.</>
        )}
      </div>
    </div>
  )
}

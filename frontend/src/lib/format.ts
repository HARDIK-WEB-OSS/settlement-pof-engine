const usd0 = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 })
const int = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 })

export const fmtPof = (v: number) => v.toFixed(4)
export const fmtPct = (v: number | null | undefined, d = 1) => (v == null ? '—' : `${(v * 100).toFixed(d)}%`)
export const fmtInt = (v: number) => int.format(v)
export const fmtUsd = (v: number) => usd0.format(v)
export const fmtDec = (v: number | null | undefined, d = 3) => (v == null ? '—' : v.toFixed(d))

export function fmtCompactUsd(v: number) {
  const a = Math.abs(v)
  if (a >= 1e9) return `${(v / 1e9).toFixed(2)}bn`
  if (a >= 1e6) return `${(v / 1e6).toFixed(2)}m`
  if (a >= 1e3) return `${(v / 1e3).toFixed(1)}k`
  return v.toFixed(0)
}

export function fmtSigned(v: number, d = 3) {
  const s = v.toFixed(d)
  return v >= 0 ? `+${s}` : s.replace('-', '−')
}

export const fmtTime = (iso: string) => iso.slice(11, 16)

const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
export function fmtDate(iso: string) {
  const [y, m, d] = iso.slice(0, 10).split('-')
  return `${d} ${months[Number(m) - 1]} ${y.slice(2)}`
}

export function fmtDuration(totalSeconds: number) {
  const s = Math.max(0, Math.floor(totalSeconds))
  const h = Math.floor(s / 3600)
  const m = Math.floor((s % 3600) / 60)
  const sec = s % 60
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(sec).padStart(2, '0')}`
}

export function fmtMinutes(min: number) {
  const h = Math.floor(min / 60)
  const m = min % 60
  return h > 0 ? `${h}h ${String(m).padStart(2, '0')}m` : `${m}m`
}

export const shortId = (id: string) => id.slice(0, 8).toUpperCase()

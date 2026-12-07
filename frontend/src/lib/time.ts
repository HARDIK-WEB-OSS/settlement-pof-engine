const fmt = new Intl.DateTimeFormat('en-US', {
  timeZone: 'America/New_York',
  hourCycle: 'h23',
  year: 'numeric',
  month: '2-digit',
  day: '2-digit',
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
  weekday: 'short',
})

const WD: Record<string, number> = { Mon: 1, Tue: 2, Wed: 3, Thu: 4, Fri: 5, Sat: 6, Sun: 0 }

export interface CutoffState {
  secondsLeft: number
  nowEt: string
  label: string
  rolledToNext: boolean
  sessionDate: string
}

export function parseCutoff(param: string | null): { h: number; m: number } {
  const match = param?.match(/^(\d{1,2}):(\d{2})$/)
  if (match) return { h: Math.min(23, Number(match[1])), m: Math.min(59, Number(match[2])) }
  return { h: 21, m: 0 }
}

export function cutoffState(now: Date, cutoff: { h: number; m: number }): CutoffState {
  const parts = Object.fromEntries(fmt.formatToParts(now).map((p) => [p.type, p.value]))
  const wd = WD[parts.weekday]
  const secOfDay = Number(parts.hour) * 3600 + Number(parts.minute) * 60 + Number(parts.second)
  const cutSec = cutoff.h * 3600 + cutoff.m * 60
  let days = 0
  let rolled = false
  const isWeekend = (d: number) => d === 0 || d === 6
  if (isWeekend(wd) || secOfDay >= cutSec) {
    rolled = true
    let d = wd
    do {
      d = (d + 1) % 7
      days += 1
    } while (isWeekend(d))
  }
  const secondsLeft = days * 86400 + cutSec - secOfDay
  const label = `${String(cutoff.h).padStart(2, '0')}:${String(cutoff.m).padStart(2, '0')} ET`
  const sessionDate = new Date(Date.UTC(Number(parts.year), Number(parts.month) - 1, Number(parts.day) + days))
    .toISOString()
    .slice(0, 10)
  return { secondsLeft, nowEt: `${parts.hour}:${parts.minute}:${parts.second}`, label, rolledToNext: rolled, sessionDate }
}

export function nextBusinessDay(iso: string) {
  const d = new Date(`${iso}T12:00:00Z`)
  do {
    d.setUTCDate(d.getUTCDate() + 1)
  } while (d.getUTCDay() === 0 || d.getUTCDay() === 6)
  return d.toISOString().slice(0, 10)
}

export const CUTOFF = parseCutoff(new URLSearchParams(window.location.search).get('cutoff'))

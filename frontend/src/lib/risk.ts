import type { RiskFlag } from '../types'

export const RISK_ORDER: RiskFlag[] = ['HIGH', 'MEDIUM', 'LOW']
export const RISK_RANK: Record<RiskFlag, number> = { HIGH: 2, MEDIUM: 1, LOW: 0 }

export const RISK_TEXT: Record<RiskFlag, string> = {
  HIGH: 'text-high',
  MEDIUM: 'text-med',
  LOW: 'text-low',
}
export const RISK_BG: Record<RiskFlag, string> = {
  HIGH: 'bg-high',
  MEDIUM: 'bg-med',
  LOW: 'bg-low',
}
export const RISK_LABEL: Record<RiskFlag, string> = { HIGH: 'HIGH', MEDIUM: 'MED', LOW: 'LOW' }

export function riskFor(pof: number, alert: number, high: number): RiskFlag {
  if (pof >= high) return 'HIGH'
  if (pof >= alert) return 'MEDIUM'
  return 'LOW'
}

export const sigmoid = (z: number) => 1 / (1 + Math.exp(-z))

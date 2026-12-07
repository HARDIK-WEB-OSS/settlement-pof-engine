import { useCallback, useEffect, useState } from 'react'
import type { TriageEntry, TriageStatus } from '../types'

const KEY = 'pof-terminal.triage.v1'

function read(): Record<string, TriageEntry> {
  try {
    const raw = window.localStorage.getItem(KEY)
    return raw ? (JSON.parse(raw) as Record<string, TriageEntry>) : {}
  } catch {
    return {}
  }
}

export function useTriage() {
  const [triage, setTriage] = useState<Record<string, TriageEntry>>(read)

  useEffect(() => {
    try {
      window.localStorage.setItem(KEY, JSON.stringify(triage))
    } catch {
      return
    }
  }, [triage])

  const setStatus = useCallback((id: string, status: TriageStatus | null) => {
    setTriage((prev) => {
      const next = { ...prev }
      if (status === null || prev[id]?.status === status) delete next[id]
      else next[id] = { status, at: Date.now() }
      return next
    })
  }, [])

  return { triage, setStatus }
}

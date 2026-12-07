import { animate, useReducedMotion } from 'motion/react'
import { useEffect, useRef } from 'react'

interface Props {
  value: number
  format: (v: number) => string
  className?: string
}

export function TickNumber({ value, format, className }: Props) {
  const ref = useRef<HTMLSpanElement>(null)
  const prev = useRef(value)
  const reduce = useReducedMotion()

  useEffect(() => {
    const el = ref.current
    if (!el) return
    const from = prev.current
    prev.current = value
    if (reduce || from === value) {
      el.textContent = format(value)
      return
    }
    const controls = animate(from, value, {
      duration: 0.18,
      ease: 'easeOut',
      onUpdate: (v) => {
        el.textContent = format(v)
      },
    })
    return () => controls.stop()
  }, [value, format, reduce])

  return (
    <span ref={ref} className={`num ${className ?? ''}`}>
      {format(value)}
    </span>
  )
}

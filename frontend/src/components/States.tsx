import type { ReactNode } from 'react'

export function ErrorState({
  title,
  detail,
  actions,
}: {
  title: string
  detail: ReactNode
  actions?: ReactNode
}) {
  return (
    <div className="flex h-full items-start justify-center pt-[12vh]" role="alert">
      <div className="w-[520px] border border-line2 bg-s1">
        <div className="flex items-center gap-2 border-b border-line px-4 py-2.5">
          <span className="h-2 w-2 bg-high" aria-hidden />
          <span className="text-[11px] font-medium tracking-[0.08em] text-ink uppercase">{title}</span>
        </div>
        <div className="px-4 py-3 text-[12px] leading-relaxed text-ink2">{detail}</div>
        {actions && <div className="flex gap-2 border-t border-line px-4 py-2.5">{actions}</div>}
      </div>
    </div>
  )
}

export function EmptyState({ title, detail, action }: { title: string; detail: ReactNode; action?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center gap-1.5 py-16 text-center">
      <div className="text-[12px] font-medium text-ink">{title}</div>
      <div className="max-w-[360px] text-[12px] text-ink3">{detail}</div>
      {action && <div className="mt-2">{action}</div>}
    </div>
  )
}

export function Button({
  children,
  onClick,
  primary,
  disabled,
  title,
}: {
  children: ReactNode
  onClick: () => void
  primary?: boolean
  disabled?: boolean
  title?: string
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      title={title}
      className={`flex h-7 items-center gap-2 border px-2.5 text-[12px] font-medium transition-colors duration-100 disabled:cursor-not-allowed disabled:opacity-40 ${
        primary ? 'border-accent bg-accent text-base hover:bg-accent/90' : 'border-line2 bg-s1 text-ink hover:bg-s3'
      }`}
    >
      {children}
    </button>
  )
}

export function Kbd({ children }: { children: ReactNode }) {
  return <kbd className="num inline-block min-w-[16px] border border-line2 px-1 text-center text-[10px] leading-[14px] text-ink3">{children}</kbd>
}

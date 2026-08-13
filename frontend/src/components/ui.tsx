import type { CSSProperties, ReactNode } from 'react'
import type { Emotion, MemoryKind } from '@/api/types'
import { EMOTION_COLOR, EMOTION_ICON, KIND_COLOR, KIND_LABEL, titleCase } from '@/lib/format'

export function Card({
  title,
  action,
  children,
  style,
}: {
  title?: string
  action?: ReactNode
  children: ReactNode
  style?: CSSProperties
}) {
  return (
    <section className="card" style={style}>
      {(title || action) && (
        <div className="row-between" style={{ marginBottom: 14 }}>
          {title && <div className="card-title" style={{ marginBottom: 0 }}>{title}</div>}
          {action}
        </div>
      )}
      {children}
    </section>
  )
}

export function Stat({ label, value, note }: { label: string; value: ReactNode; note?: string }) {
  return (
    <div className="card stat">
      <span className="stat-label">{label}</span>
      <span className="stat-value">{value}</span>
      {note && <span className="stat-note">{note}</span>}
    </div>
  )
}

/** Tinted pill. Colour is always derived from data, never hardcoded per usage. */
function Pill({ color, children }: { color: string; children: ReactNode }) {
  return (
    <span
      className="badge"
      style={{ color, background: `${color}1f`, borderColor: `${color}44` }}
    >
      {children}
    </span>
  )
}

export function EmotionBadge({ emotion }: { emotion: Emotion }) {
  return (
    <Pill color={EMOTION_COLOR[emotion]}>
      <span aria-hidden>{EMOTION_ICON[emotion]}</span>
      {titleCase(emotion)}
    </Pill>
  )
}

export function KindBadge({ kind }: { kind: MemoryKind }) {
  return <Pill color={KIND_COLOR[kind]}>{KIND_LABEL[kind]}</Pill>
}

export function ImportanceBadge({ value }: { value: number }) {
  const color = value >= 8 ? '#ef6461' : value >= 6 ? '#f5c451' : '#7a8296'
  return <Pill color={color}>{value.toFixed(1)}/10</Pill>
}

export function Meter({ value, color = 'var(--accent)' }: { value: number; color?: string }) {
  return (
    <div className="meter">
      <div
        className="meter-fill"
        style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%`, background: color }}
      />
    </div>
  )
}

export function Spinner({ label }: { label?: string }) {
  return (
    <div className="loading-block">
      <span className="spinner" />
      {label && <span>{label}</span>}
    </div>
  )
}

export function ErrorNote({ message }: { message: string }) {
  return <div className="alert alert-error">{message}</div>
}

export function Empty({
  icon = '◌',
  title,
  hint,
  action,
}: {
  icon?: string
  title: string
  hint?: string
  action?: ReactNode
}) {
  return (
    <div className="empty">
      <div className="empty-icon">{icon}</div>
      <div style={{ fontWeight: 600, color: 'var(--text-muted)' }}>{title}</div>
      {hint && <div className="small mt-1">{hint}</div>}
      {action && <div className="mt-2">{action}</div>}
    </div>
  )
}

export function TagList({ tags }: { tags: string[] }) {
  if (!tags.length) return null
  return (
    <div className="chip-row">
      {tags.map((tag) => (
        <span key={tag} className="chip">
          #{tag}
        </span>
      ))}
    </div>
  )
}

import type { Emotion, MemoryKind } from '@/api/types'

/** Colours live here, not in components, so charts and badges never drift apart. */
export const EMOTION_COLOR: Record<Emotion, string> = {
  joy: '#f5c451',
  sadness: '#6d9eeb',
  anger: '#ef6461',
  fear: '#b07cf0',
  surprise: '#4dd0c4',
  love: '#f078b0',
  neutral: '#7a8296',
}

export const EMOTION_ICON: Record<Emotion, string> = {
  joy: '☀',
  sadness: '☂',
  anger: '⚡',
  fear: '◐',
  surprise: '✦',
  love: '♥',
  neutral: '○',
}

export const KIND_COLOR: Record<MemoryKind, string> = {
  episodic: '#6d9eeb',
  semantic: '#4dd0c4',
  preference: '#f5c451',
  reflection: '#b07cf0',
}

export const KIND_LABEL: Record<MemoryKind, string> = {
  episodic: 'Episode',
  semantic: 'Fact',
  preference: 'Preference',
  reflection: 'Insight',
}

export const EMOTIONS: Emotion[] = [
  'joy',
  'sadness',
  'anger',
  'fear',
  'surprise',
  'love',
  'neutral',
]

export const TRAIT_LABEL: Record<string, string> = {
  openness: 'Openness',
  conscientiousness: 'Conscientiousness',
  extraversion: 'Extraversion',
  agreeableness: 'Agreeableness',
  neuroticism: 'Neuroticism',
}

export function relativeTime(iso: string | null | undefined): string {
  if (!iso) return '—'
  const then = new Date(iso).getTime()
  if (Number.isNaN(then)) return '—'
  const minutes = (Date.now() - then) / 60000
  if (minutes < 1) return 'just now'
  if (minutes < 60) return `${Math.floor(minutes)}m ago`
  const hours = minutes / 60
  if (hours < 24) return `${Math.floor(hours)}h ago`
  const days = hours / 24
  if (days < 7) return `${Math.floor(days)}d ago`
  if (days < 30) return `${Math.floor(days / 7)}w ago`
  if (days < 365) return `${Math.floor(days / 30)}mo ago`
  return `${(days / 365).toFixed(1)}y ago`
}

export function shortDate(iso: string): string {
  const date = new Date(iso)
  return Number.isNaN(date.getTime())
    ? iso
    : date.toLocaleDateString(undefined, { month: 'short', day: 'numeric' })
}

export function clockTime(iso: string): string {
  const date = new Date(iso)
  return Number.isNaN(date.getTime())
    ? ''
    : date.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' })
}

/** Valence is signed; a single label reads better than a raw number in the UI. */
export function valenceLabel(valence: number): string {
  if (valence > 0.45) return 'very positive'
  if (valence > 0.15) return 'positive'
  if (valence < -0.45) return 'very negative'
  if (valence < -0.15) return 'negative'
  return 'neutral'
}

export function percent(value: number): string {
  return `${Math.round(value * 100)}%`
}

export function titleCase(value: string): string {
  return value.charAt(0).toUpperCase() + value.slice(1)
}

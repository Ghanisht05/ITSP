import { useState } from 'react'
import { api } from '@/api/client'
import type { Recommendation } from '@/api/types'
import { useAsync } from '@/hooks/useAsync'
import {
  ActivityChart,
  EmotionDistribution,
  MoodTimeline,
  PersonalityRadar,
} from '@/components/charts'
import { MemoryGraphView } from '@/components/MemoryGraphView'
import { Card, EmotionBadge, Empty, ErrorNote, Meter, Spinner, Stat } from '@/components/ui'
import { KIND_LABEL, percent, titleCase, valenceLabel } from '@/lib/format'
import type { MemoryKind } from '@/api/types'

export function DashboardPage() {
  const dashboard = useAsync(() => api.insights.dashboard(30), [])
  const emotions = useAsync(() => api.insights.emotions(30), [])
  const graph = useAsync(() => api.insights.memoryGraph(60), [])
  const [recommendations, setRecommendations] = useState<Recommendation[] | null>(null)
  const [generating, setGenerating] = useState(false)

  useAsync(async () => {
    const rows = await api.insights.recommendations()
    setRecommendations(rows)
    return rows
  }, [])

  async function regenerate() {
    setGenerating(true)
    try {
      const rows = await api.insights.generateRecommendations()
      setRecommendations(rows)
    } finally {
      setGenerating(false)
    }
  }

  async function act(id: number, status: 'accepted' | 'dismissed') {
    const updated = await api.insights.setRecommendationStatus(id, status)
    setRecommendations(
      (current) => current?.map((row) => (row.id === id ? updated : row)) ?? null,
    )
  }

  if (dashboard.loading) return <Spinner label="Reading your twin…" />
  if (dashboard.error) return <div className="page"><ErrorNote message={dashboard.error} /></div>
  if (!dashboard.data) return null

  const data = dashboard.data
  const stats = data.memory_stats

  return (
    <div className="page">
      <header className="page-header">
        <div>
          <h1 className="page-title">{data.display_name}'s twin</h1>
          <p className="page-subtitle">
            {stats.total} memories · {data.message_count} messages · {data.conversation_count}{' '}
            conversations
          </p>
        </div>
        <div className="row">
          <EmotionBadge emotion={data.mood.dominant_emotion} />
          <span className="small muted">
            {valenceLabel(data.mood.valence)} · trend {data.mood.trend}
          </span>
        </div>
      </header>

      <div className="grid grid-4" style={{ marginBottom: 16 }}>
        <Stat label="Memories" value={stats.total} note={`${stats.archived} archived`} />
        <Stat
          label="Avg importance"
          value={stats.avg_importance.toFixed(1)}
          note="poignancy, 0–10"
        />
        <Stat
          label="Mood"
          value={valenceLabel(data.mood.valence)}
          note={`${data.mood.sample_size} recent readings`}
        />
        <Stat
          label="Twin readiness"
          value={percent(data.twin_readiness)}
          note={data.readiness_notes[0] ?? 'Fully trained'}
        />
      </div>

      {data.readiness_notes.length > 0 && (
        <Card title="To make your twin sharper" style={{ marginBottom: 16 }}>
          <Meter value={data.twin_readiness} />
          <ul className="muted small" style={{ margin: '12px 0 0', paddingLeft: 18 }}>
            {data.readiness_notes.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
        </Card>
      )}

      <div className="grid grid-2" style={{ marginBottom: 16 }}>
        <Card title="Personality profile">
          <PersonalityRadar traits={data.big_five} />
          <p className="hint" style={{ textAlign: 'center' }}>
            Big Five, scored from a 25-item reverse-balanced inventory.
          </p>
        </Card>

        <Card title="Emotional timeline (30 days)">
          {emotions.loading ? (
            <Spinner />
          ) : emotions.data && emotions.data.points.length ? (
            <MoodTimeline points={emotions.data.points} />
          ) : (
            <Empty icon="◐" title="No mood readings yet" hint="Chat with your twin to start the timeline." />
          )}
        </Card>
      </div>

      <div className="grid grid-2" style={{ marginBottom: 16 }}>
        <Card title="Emotion distribution">
          <EmotionDistribution distribution={data.emotion_distribution} />
        </Card>

        <Card title="Activity">
          <ActivityChart points={data.activity} />
        </Card>
      </div>

      <Card title="Memory graph" style={{ marginBottom: 16 }}>
        <p className="muted small" style={{ marginBottom: 12 }}>
          Your most important memories, linked where their embeddings are similar. Node size is
          importance.
        </p>
        {graph.loading ? <Spinner /> : graph.data ? <MemoryGraphView graph={graph.data} /> : null}
      </Card>

      <div className="grid grid-2" style={{ marginBottom: 16 }}>
        <Card title="Memory composition">
          <div style={{ display: 'grid', gap: 12 }}>
            {(Object.keys(KIND_LABEL) as MemoryKind[]).map((kind) => {
              const count = stats.by_kind[kind] ?? 0
              return (
                <div key={kind}>
                  <div className="row-between small" style={{ marginBottom: 5 }}>
                    <span>{KIND_LABEL[kind]}</span>
                    <span className="mono faint">{count}</span>
                  </div>
                  <Meter
                    value={stats.total ? count / stats.total : 0}
                    color={`var(--${kind})`}
                  />
                </div>
              )
            })}
          </div>
        </Card>

        <Card title="What keeps coming up">
          {stats.top_tags.length ? (
            <div className="chip-row">
              {stats.top_tags.map(([tag, count]) => (
                <span key={tag} className="chip">
                  #{tag} <span className="faint">{count}</span>
                </span>
              ))}
            </div>
          ) : (
            <p className="faint small">No tags yet.</p>
          )}
          {stats.top_entities.length > 0 && (
            <>
              <div className="divider" />
              <div className="card-title">People &amp; places</div>
              <div className="chip-row">
                {stats.top_entities.map(([entity, count]) => (
                  <span key={entity} className="chip">
                    {entity} <span className="faint">{count}</span>
                  </span>
                ))}
              </div>
            </>
          )}
        </Card>
      </div>

      <Card
        title="Recommendations"
        action={
          <button className="btn btn-sm" onClick={regenerate} disabled={generating}>
            {generating ? <span className="spinner" /> : 'Regenerate'}
          </button>
        }
      >
        {!recommendations ? (
          <Spinner />
        ) : !recommendations.length ? (
          <Empty
            icon="✦"
            title="Nothing to suggest yet"
            hint="Recommendations are derived from your memories and mood — talk to your twin first."
          />
        ) : (
          <div className="grid grid-3">
            {recommendations.map((recommendation) => (
              <div
                className="card rec-card"
                key={recommendation.id}
                style={{
                  opacity: recommendation.status === 'dismissed' ? 0.45 : 1,
                  borderColor:
                    recommendation.status === 'accepted' ? 'var(--success)' : 'var(--border)',
                }}
              >
                <div className="row-between">
                  <span className="badge" style={{ background: 'var(--bg-elevated)', color: 'var(--text-muted)' }}>
                    {titleCase(recommendation.category)}
                  </span>
                  <span className="mono small faint">{recommendation.score.toFixed(2)}</span>
                </div>
                <h4 style={{ fontSize: 14.5 }}>{recommendation.title}</h4>
                <p className="small muted">{recommendation.body}</p>
                <p className="rec-rationale">{recommendation.rationale}</p>
                {recommendation.status === 'new' && (
                  <div className="row mt-1">
                    <button
                      className="btn btn-sm"
                      onClick={() => act(recommendation.id, 'accepted')}
                    >
                      I'll do it
                    </button>
                    <button
                      className="btn btn-ghost btn-sm"
                      onClick={() => act(recommendation.id, 'dismissed')}
                    >
                      Not now
                    </button>
                  </div>
                )}
                {recommendation.status !== 'new' && (
                  <span className="small faint">{titleCase(recommendation.status)}</span>
                )}
              </div>
            ))}
          </div>
        )}
      </Card>
    </div>
  )
}

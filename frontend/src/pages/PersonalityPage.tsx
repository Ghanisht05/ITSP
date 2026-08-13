import { useState } from 'react'
import { ApiError, api } from '@/api/client'
import type { Profile, WritingSample } from '@/api/types'
import { useAsync } from '@/hooks/useAsync'
import { PersonalityRadar } from '@/components/charts'
import { Card, Empty, ErrorNote, Meter, Spinner } from '@/components/ui'
import { relativeTime } from '@/lib/format'

/** The measured fingerprint, with the units the numbers are actually in. */
const METRIC_ROWS: { key: keyof Profile['style_metrics']; label: string; suffix: string }[] = [
  { key: 'avg_sentence_length', label: 'Sentence length', suffix: ' words' },
  { key: 'avg_word_length', label: 'Word length', suffix: ' chars' },
  { key: 'vocabulary_richness', label: 'Vocabulary richness', suffix: '' },
  { key: 'formality', label: 'Formality', suffix: ' / 1' },
  { key: 'emoji_rate', label: 'Emoji', suffix: ' /100w' },
  { key: 'exclamation_rate', label: 'Exclamations', suffix: ' /100w' },
  { key: 'question_rate', label: 'Questions', suffix: ' /100w' },
  { key: 'contraction_rate', label: 'Contractions', suffix: ' /100w' },
  { key: 'filler_rate', label: 'Fillers', suffix: ' /100w' },
  { key: 'hedging_rate', label: 'Hedging', suffix: ' /100w' },
  { key: 'lowercase_ratio', label: 'Lower-case', suffix: '' },
]

export function PersonalityPage() {
  const profile = useAsync(() => api.personality.profile(), [])
  const samples = useAsync(() => api.personality.samples(), [])
  const [newSample, setNewSample] = useState('')
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function addSample() {
    if (newSample.trim().length < 20) {
      setError('Give it at least 20 characters to measure.')
      return
    }
    setSaving(true)
    setError(null)
    try {
      await api.personality.addSample({ label: 'sample', content: newSample.trim() })
      setNewSample('')
      profile.reload()
      samples.reload()
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : 'Could not save that sample.')
    } finally {
      setSaving(false)
    }
  }

  async function removeSample(sample: WritingSample) {
    await api.personality.deleteSample(sample.id)
    profile.reload()
    samples.reload()
  }

  if (profile.loading) return <Spinner label="Loading your profile…" />
  if (profile.error) return <div className="page"><ErrorNote message={profile.error} /></div>
  if (!profile.data) return null

  const data = profile.data
  const metrics = data.style_metrics

  return (
    <div className="page">
      <header className="page-header">
        <div>
          <h1 className="page-title">Personality &amp; voice</h1>
          <p className="page-subtitle">
            What the twin believes about you, and the measurements behind it.
          </p>
        </div>
        <span className="small faint">Updated {relativeTime(data.updated_at)}</span>
      </header>

      {error && <ErrorNote message={error} />}

      <div className="grid grid-2" style={{ marginBottom: 16 }}>
        <Card title="Traits">
          <PersonalityRadar traits={data.big_five} />
          <div className="mt-2" style={{ display: 'grid', gap: 10 }}>
            {Object.entries(data.big_five).map(([trait, score]) => (
              <div key={trait}>
                <div className="row-between small" style={{ marginBottom: 4 }}>
                  <span style={{ textTransform: 'capitalize' }}>{trait}</span>
                  <span className="mono faint">{score.toFixed(0)}</span>
                </div>
                <Meter value={score / 100} />
              </div>
            ))}
          </div>
        </Card>

        <Card title="Identity">
          <div className="field">
            <span className="label">Name</span>
            <p>{data.display_name || '—'}</p>
          </div>
          <div className="field">
            <span className="label">Bio</span>
            <p className="muted small">{data.bio || 'No bio written yet.'}</p>
          </div>
          {data.interests.length > 0 && (
            <div className="field">
              <span className="label">Interests</span>
              <div className="chip-row">
                {data.interests.map((interest) => (
                  <span key={interest} className="chip">
                    {interest}
                  </span>
                ))}
              </div>
            </div>
          )}
          {data.values.length > 0 && (
            <div className="field" style={{ marginBottom: 0 }}>
              <span className="label">Values</span>
              <div className="chip-row">
                {data.values.map((value) => (
                  <span key={value} className="chip">
                    {value}
                  </span>
                ))}
              </div>
            </div>
          )}
        </Card>
      </div>

      <Card title="Voice rules sent to the model" style={{ marginBottom: 16 }}>
        <p className="muted small" style={{ marginBottom: 12 }}>
          These are generated from your writing samples and traits, then injected verbatim into the
          system prompt. Concrete instructions produce a recognisable voice; adjectives do not.
        </p>
        {data.style_rules.length ? (
          <ul style={{ margin: 0, paddingLeft: 18, display: 'grid', gap: 6 }}>
            {data.style_rules.map((rule) => (
              <li key={rule} className="small">
                {rule}
              </li>
            ))}
          </ul>
        ) : (
          <p className="faint small">Add a writing sample to generate voice rules.</p>
        )}

        {data.signature_phrases.length > 0 && (
          <>
            <div className="divider" />
            <div className="card-title">Phrases you actually use</div>
            <div className="chip-row">
              {data.signature_phrases.map((phrase) => (
                <span key={phrase} className="chip">
                  “{phrase}”
                </span>
              ))}
            </div>
          </>
        )}
      </Card>

      <Card title={`Measured fingerprint · ${data.sample_word_count} words analysed`} style={{ marginBottom: 16 }}>
        {data.sample_word_count < 20 ? (
          <p className="faint small">Not enough writing to measure yet.</p>
        ) : (
          <div className="grid grid-3">
            {METRIC_ROWS.map((row) => (
              <div key={row.key} className="stat">
                <span className="stat-label">{row.label}</span>
                <span className="stat-value mono" style={{ fontSize: 19 }}>
                  {Number(metrics[row.key] ?? 0).toFixed(2)}
                  <span className="faint" style={{ fontSize: 12 }}>
                    {row.suffix}
                  </span>
                </span>
              </div>
            ))}
          </div>
        )}
      </Card>

      <Card title="Writing samples">
        <div className="field">
          <textarea
            className="textarea"
            value={newSample}
            onChange={(event) => setNewSample(event.target.value)}
            placeholder="Paste more of your own writing — the fingerprint gets sharper with every sample."
          />
        </div>
        <button className="btn btn-primary" onClick={addSample} disabled={saving}>
          {saving ? <span className="spinner" /> : 'Add sample'}
        </button>

        <div className="divider" />

        {samples.loading ? (
          <Spinner />
        ) : !samples.data?.length ? (
          <Empty icon="✎" title="No samples yet" hint="Your twin is writing with default rules." />
        ) : (
          <div className="memory-list">
            {samples.data.map((sample) => (
              <div className="memory-item" key={sample.id}>
                <div className="memory-head">
                  <span className="chip">{sample.label}</span>
                  <span className="small faint">{sample.word_count} words</span>
                  <span className="grow" />
                  <button className="btn btn-danger btn-sm" onClick={() => removeSample(sample)}>
                    Delete
                  </button>
                </div>
                <p className="small muted" style={{ whiteSpace: 'pre-wrap' }}>
                  {sample.content.slice(0, 400)}
                  {sample.content.length > 400 && '…'}
                </p>
              </div>
            ))}
          </div>
        )}
      </Card>
    </div>
  )
}

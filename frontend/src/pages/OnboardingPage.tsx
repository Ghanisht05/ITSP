import { useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { ApiError, api } from '@/api/client'
import { useAsync } from '@/hooks/useAsync'
import { useAuth } from '@/context/AuthContext'
import { Card, ErrorNote, Spinner } from '@/components/ui'
import { TRAIT_LABEL } from '@/lib/format'

const STEPS = ['You', 'Personality', 'Your voice', 'Context'] as const

const SUGGESTED_INTERESTS = [
  'machine learning',
  'reading',
  'music',
  'trekking',
  'cooking',
  'photography',
  'gaming',
  'football',
  'design',
  'travel',
  'writing',
  'films',
]

const SUGGESTED_VALUES = [
  'honesty',
  'curiosity',
  'loyalty',
  'independence',
  'kindness',
  'craftsmanship',
  'ambition',
  'balance',
]

function toggle(list: string[], value: string): string[] {
  return list.includes(value) ? list.filter((entry) => entry !== value) : [...list, value]
}

export function OnboardingPage() {
  const navigate = useNavigate()
  const { user, refresh } = useAuth()
  const { data: questionnaire, loading } = useAsync(() => api.personality.questionnaire(), [])

  const [step, setStep] = useState(0)
  const [displayName, setDisplayName] = useState(user?.full_name.split(' ')[0] ?? '')
  const [bio, setBio] = useState('')
  const [answers, setAnswers] = useState<Record<string, number>>({})
  const [sample, setSample] = useState('')
  const [secondSample, setSecondSample] = useState('')
  const [interests, setInterests] = useState<string[]>([])
  const [values, setValues] = useState<string[]>([])
  const [seedMemories, setSeedMemories] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const sampleWords = useMemo(
    () => `${sample} ${secondSample}`.trim().split(/\s+/).filter(Boolean).length,
    [sample, secondSample],
  )

  const answered = Object.keys(answers).length
  const totalItems = questionnaire?.items.length ?? 0

  const canAdvance = [
    displayName.trim().length > 0,
    answered >= Math.ceil(totalItems * 0.6),
    sampleWords >= 40,
    true,
  ][step]

  async function submit() {
    setBusy(true)
    setError(null)
    try {
      await api.personality.onboarding({
        display_name: displayName.trim(),
        bio: bio.trim(),
        answers,
        writing_samples: [
          { label: 'sample-1', content: sample.trim() },
          { label: 'sample-2', content: secondSample.trim() },
        ].filter((entry) => entry.content.length >= 20),
        values,
        interests,
        seed_memories: seedMemories
          .split('\n')
          .map((line) => line.trim())
          .filter((line) => line.length > 3),
      })
      await refresh()
      navigate('/chat', { replace: true })
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : 'Could not save your profile.')
    } finally {
      setBusy(false)
    }
  }

  if (loading) return <Spinner label="Preparing your setup…" />

  return (
    <div className="onboarding">
      <div className="onboarding-inner">
        <div className="steps">
          {STEPS.map((label, index) => (
            <div key={label} className={`step-pill${index <= step ? ' done' : ''}`} />
          ))}
        </div>

        <h1 className="page-title">{STEPS[step]}</h1>
        <p className="page-subtitle" style={{ marginBottom: 24 }}>
          Step {step + 1} of {STEPS.length} — the more you give it here, the less generic your twin
          sounds.
        </p>

        {error && <ErrorNote message={error} />}

        {step === 0 && (
          <Card>
            <div className="field">
              <label className="label" htmlFor="display-name">
                What should your twin call itself?
              </label>
              <input
                id="display-name"
                className="input"
                value={displayName}
                onChange={(event) => setDisplayName(event.target.value)}
                placeholder="Arjun"
              />
            </div>
            <div className="field" style={{ marginBottom: 0 }}>
              <label className="label" htmlFor="bio">
                A short bio
              </label>
              <textarea
                id="bio"
                className="textarea"
                value={bio}
                onChange={(event) => setBio(event.target.value)}
                placeholder="Final-year engineering student in Pune. Builds things at night, over-thinks deadlines, treks when the monsoon allows it."
              />
              <p className="hint">
                Written in the third person or the first — either works. This goes straight into the
                twin's system prompt.
              </p>
            </div>
          </Card>
        )}

        {step === 1 && questionnaire && (
          <Card
            title={`${answered} of ${totalItems} answered`}
            action={
              <span className="small faint">
                {Object.keys(TRAIT_LABEL).length} traits · reverse-scored items included
              </span>
            }
          >
            {questionnaire.items.map((item) => (
              <div className="question" key={item.id}>
                <div className="question-text">{item.text}</div>
                <div className="likert">
                  {questionnaire.scale.map((option) => (
                    <button
                      key={option.value}
                      type="button"
                      className={`likert-option${answers[item.id] === option.value ? ' selected' : ''}`}
                      onClick={() =>
                        setAnswers((current) => ({ ...current, [item.id]: option.value }))
                      }
                    >
                      {option.label}
                    </button>
                  ))}
                </div>
              </div>
            ))}
          </Card>
        )}

        {step === 2 && (
          <Card>
            <p className="muted small" style={{ marginBottom: 16 }}>
              Paste anything you have actually written — a journal entry, a long message, an email.
              Your sentence length, punctuation habits, emoji rate and formality are measured from
              this and turned into concrete instructions for the model. Aim for 150+ words.
            </p>
            <div className="field">
              <label className="label" htmlFor="sample-1">
                Sample 1 — something casual
              </label>
              <textarea
                id="sample-1"
                className="textarea"
                style={{ minHeight: 150 }}
                value={sample}
                onChange={(event) => setSample(event.target.value)}
                placeholder="A message to a friend, a journal entry, a rant…"
              />
            </div>
            <div className="field" style={{ marginBottom: 8 }}>
              <label className="label" htmlFor="sample-2">
                Sample 2 — optional, something more considered
              </label>
              <textarea
                id="sample-2"
                className="textarea"
                value={secondSample}
                onChange={(event) => setSecondSample(event.target.value)}
                placeholder="An email, a post, an assignment intro…"
              />
            </div>
            <p className="hint">
              {sampleWords} words so far {sampleWords < 40 && '· need at least 40 to continue'}
            </p>
          </Card>
        )}

        {step === 3 && (
          <>
            <Card title="Interests">
              <div className="chip-row">
                {SUGGESTED_INTERESTS.map((interest) => (
                  <button
                    key={interest}
                    type="button"
                    className={`chip selectable${interests.includes(interest) ? ' selected' : ''}`}
                    onClick={() => setInterests((current) => toggle(current, interest))}
                  >
                    {interest}
                  </button>
                ))}
              </div>
            </Card>

            <Card title="Values" style={{ marginTop: 16 }}>
              <div className="chip-row">
                {SUGGESTED_VALUES.map((value) => (
                  <button
                    key={value}
                    type="button"
                    className={`chip selectable${values.includes(value) ? ' selected' : ''}`}
                    onClick={() => setValues((current) => toggle(current, value))}
                  >
                    {value}
                  </button>
                ))}
              </div>
            </Card>

            <Card title="Seed memories" style={{ marginTop: 16 }}>
              <p className="muted small" style={{ marginBottom: 12 }}>
                One per line. These become the first entries in long-term memory — the facts your
                twin should never have to be told twice.
              </p>
              <textarea
                className="textarea"
                style={{ minHeight: 140 }}
                value={seedMemories}
                onChange={(event) => setSeedMemories(event.target.value)}
                placeholder={
                  'My sister Aditi studies design in Bangalore.\nI get anxious the week before a deadline.\nI do my best work between 10pm and 2am.'
                }
              />
            </Card>
          </>
        )}

        <div className="row-between mt-3">
          <button
            className="btn btn-ghost"
            onClick={() => setStep((current) => Math.max(0, current - 1))}
            disabled={step === 0 || busy}
          >
            Back
          </button>
          {step < STEPS.length - 1 ? (
            <button
              className="btn btn-primary"
              onClick={() => setStep((current) => current + 1)}
              disabled={!canAdvance}
            >
              Continue
            </button>
          ) : (
            <button className="btn btn-primary" onClick={submit} disabled={busy}>
              {busy ? <span className="spinner" /> : 'Build my twin'}
            </button>
          )}
        </div>
      </div>
    </div>
  )
}

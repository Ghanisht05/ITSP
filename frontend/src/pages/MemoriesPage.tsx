import { useCallback, useEffect, useState } from 'react'
import { ApiError, api } from '@/api/client'
import type { Memory, MemoryKind, ScoredMemory } from '@/api/types'
import {
  Card,
  Empty,
  ErrorNote,
  ImportanceBadge,
  KindBadge,
  Spinner,
  TagList,
} from '@/components/ui'
import { KIND_LABEL, percent, relativeTime } from '@/lib/format'

const KINDS: MemoryKind[] = ['episodic', 'semantic', 'preference', 'reflection']
const PAGE_SIZE = 25

export function MemoriesPage() {
  const [memories, setMemories] = useState<Memory[]>([])
  const [total, setTotal] = useState(0)
  const [offset, setOffset] = useState(0)
  const [kinds, setKinds] = useState<MemoryKind[]>([])
  const [search, setSearch] = useState('')
  const [order, setOrder] = useState('recent')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const [retrievalQuery, setRetrievalQuery] = useState('')
  const [retrieved, setRetrieved] = useState<ScoredMemory[] | null>(null)
  const [retrieving, setRetrieving] = useState(false)

  const [draft, setDraft] = useState('')
  const [draftKind, setDraftKind] = useState<MemoryKind>('semantic')
  const [saving, setSaving] = useState(false)

  const load = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const page = await api.memories.list({
        kind: kinds.length ? kinds : undefined,
        search: search || undefined,
        order,
        limit: PAGE_SIZE,
        offset,
      })
      setMemories(page.items)
      setTotal(page.total)
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : 'Could not load memories.')
    } finally {
      setLoading(false)
    }
  }, [kinds, search, order, offset])

  useEffect(() => {
    void load()
  }, [load])

  // Debounce the free-text filter so typing does not fire a request per keystroke.
  const [searchInput, setSearchInput] = useState('')
  useEffect(() => {
    const timer = setTimeout(() => {
      setSearch(searchInput)
      setOffset(0)
    }, 300)
    return () => clearTimeout(timer)
  }, [searchInput])

  async function runRetrieval() {
    if (!retrievalQuery.trim()) return
    setRetrieving(true)
    try {
      setRetrieved(await api.memories.search({ query: retrievalQuery.trim(), limit: 8 }))
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : 'Retrieval failed.')
    } finally {
      setRetrieving(false)
    }
  }

  async function addMemory() {
    if (draft.trim().length < 3) return
    setSaving(true)
    try {
      await api.memories.create({ content: draft.trim(), kind: draftKind })
      setDraft('')
      await load()
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : 'Could not save that memory.')
    } finally {
      setSaving(false)
    }
  }

  async function remove(id: number) {
    await api.memories.remove(id)
    setMemories((current) => current.filter((memory) => memory.id !== id))
    setTotal((current) => current - 1)
  }

  async function reflect() {
    setError(null)
    const insights = await api.memories.reflect()
    if (!insights.length) {
      setError('Nothing new to reflect on yet — add more memories first.')
      return
    }
    await load()
  }

  return (
    <div className="page">
      <header className="page-header">
        <div>
          <h1 className="page-title">Memories</h1>
          <p className="page-subtitle">
            {total} memories · everything your twin can recall, and why it recalls it.
          </p>
        </div>
        <button className="btn" onClick={reflect}>
          Run reflection
        </button>
      </header>

      {error && <ErrorNote message={error} />}

      <Card title="Test retrieval" style={{ marginBottom: 20 }}>
        <p className="muted small" style={{ marginBottom: 12 }}>
          This runs the exact scoring the twin uses during a conversation. Each signal is
          normalised across the candidates, then weighted:{' '}
          <span className="mono">0.55·semantic + 0.15·recency + 0.20·importance + 0.10·keyword</span>.
        </p>
        <div className="row wrap">
          <input
            className="input grow"
            value={retrievalQuery}
            onChange={(event) => setRetrievalQuery(event.target.value)}
            onKeyDown={(event) => event.key === 'Enter' && runRetrieval()}
            placeholder="e.g. what am I anxious about?"
          />
          <button className="btn btn-primary" onClick={runRetrieval} disabled={retrieving}>
            {retrieving ? <span className="spinner" /> : 'Retrieve'}
          </button>
        </div>

        {retrieved && (
          <div className="mt-2" style={{ display: 'grid', gap: 10 }}>
            {!retrieved.length && <p className="faint small">Nothing scored above the threshold.</p>}
            {retrieved.map((scored) => (
              <div className="memory-item" key={scored.memory.id}>
                <div className="memory-head">
                  <KindBadge kind={scored.memory.kind} />
                  <ImportanceBadge value={scored.memory.importance} />
                  <span className="grow" />
                  <span className="mono small">score {scored.score.toFixed(3)}</span>
                </div>
                <div className="memory-body">{scored.memory.content}</div>
                <div className="memory-foot mono">
                  <span>semantic {percent(scored.semantic)}</span>
                  <span>recency {percent(scored.recency)}</span>
                  <span>importance {percent(scored.importance)}</span>
                  <span>keyword {percent(scored.keyword)}</span>
                </div>
              </div>
            ))}
          </div>
        )}
      </Card>

      <Card title="Add a memory" style={{ marginBottom: 20 }}>
        <div className="row wrap">
          <input
            className="input grow"
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={(event) => event.key === 'Enter' && addMemory()}
            placeholder="Something your twin should never have to be told twice…"
          />
          <select
            className="select"
            style={{ width: 150 }}
            value={draftKind}
            onChange={(event) => setDraftKind(event.target.value as MemoryKind)}
          >
            {KINDS.map((kind) => (
              <option key={kind} value={kind}>
                {KIND_LABEL[kind]}
              </option>
            ))}
          </select>
          <button className="btn btn-primary" onClick={addMemory} disabled={saving}>
            Add
          </button>
        </div>
      </Card>

      <div className="toolbar">
        <input
          className="input search"
          value={searchInput}
          onChange={(event) => setSearchInput(event.target.value)}
          placeholder="Filter by text…"
        />
        <select
          className="select"
          value={order}
          onChange={(event) => {
            setOrder(event.target.value)
            setOffset(0)
          }}
        >
          <option value="recent">Newest first</option>
          <option value="oldest">Oldest first</option>
          <option value="important">Most important</option>
          <option value="accessed">Most recalled</option>
        </select>
        <div className="chip-row">
          {KINDS.map((kind) => (
            <button
              key={kind}
              className={`chip selectable${kinds.includes(kind) ? ' selected' : ''}`}
              onClick={() => {
                setKinds((current) =>
                  current.includes(kind)
                    ? current.filter((entry) => entry !== kind)
                    : [...current, kind],
                )
                setOffset(0)
              }}
            >
              {KIND_LABEL[kind]}
            </button>
          ))}
        </div>
      </div>

      {loading ? (
        <Spinner />
      ) : !memories.length ? (
        <Empty
          icon="❖"
          title="No memories match"
          hint="Chat with your twin or add one above — memories are extracted from conversation automatically."
        />
      ) : (
        <div className="memory-list">
          {memories.map((memory) => (
            <article className="memory-item" key={memory.id}>
              <div className="memory-head">
                <KindBadge kind={memory.kind} />
                <ImportanceBadge value={memory.importance} />
                <span className="small faint">{relativeTime(memory.occurred_at)}</span>
                <span className="grow" />
                <button className="btn btn-danger btn-sm" onClick={() => remove(memory.id)}>
                  Delete
                </button>
              </div>
              <div className="memory-body">{memory.content}</div>
              <div className="memory-foot">
                <TagList tags={memory.tags.slice(0, 6)} />
                <span className="grow" />
                <span>recalled {memory.access_count}×</span>
                {memory.parent_ids.length > 0 && (
                  <span>· synthesised from {memory.parent_ids.length} memories</span>
                )}
              </div>
            </article>
          ))}
        </div>
      )}

      {total > PAGE_SIZE && (
        <div className="row-between mt-2">
          <button
            className="btn btn-sm"
            disabled={offset === 0}
            onClick={() => setOffset((current) => Math.max(0, current - PAGE_SIZE))}
          >
            Previous
          </button>
          <span className="small faint">
            {offset + 1}–{Math.min(offset + PAGE_SIZE, total)} of {total}
          </span>
          <button
            className="btn btn-sm"
            disabled={offset + PAGE_SIZE >= total}
            onClick={() => setOffset((current) => current + PAGE_SIZE)}
          >
            Next
          </button>
        </div>
      )}
    </div>
  )
}

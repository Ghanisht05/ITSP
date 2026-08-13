import { useEffect, useRef, useState, type KeyboardEvent } from 'react'
import { ApiError, api } from '@/api/client'
import type { ChatDebug, ChatMessage, Conversation, TwinFeeling } from '@/api/types'
import { EmotionBadge, ErrorNote, KindBadge, Spinner } from '@/components/ui'
import { clockTime, percent, relativeTime } from '@/lib/format'

/** What the twin was allowed to draw on, shown per turn in the inspector. */
const INTENT_LABEL: Record<string, string> = {
  personal: 'Memory only',
  general: 'World knowledge',
  blended: 'Memory + knowledge',
}
const INTENT_COLOR: Record<string, string> = {
  personal: '#6d9eeb',
  general: '#4dd0c4',
  blended: '#b07cf0',
}
const INTENT_HINT: Record<string, string> = {
  personal:
    'A question about your life — the twin may only use retrieved memories, and must say so if it does not remember.',
  general:
    "A question about the world — the twin answers from the model's own knowledge, in your voice.",
  blended:
    'Advice about your situation — your memories for the specifics, world knowledge for the substance.',
}

const SCORE_COLORS: Record<string, string> = {
  semantic: '#7c8cff',
  recency: '#4dd0c4',
  importance: '#f5c451',
  keyword: '#f078b0',
}

export function ChatPage() {
  const [conversations, setConversations] = useState<Conversation[]>([])
  const [activeId, setActiveId] = useState<number | null>(null)
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [draft, setDraft] = useState('')
  const [sending, setSending] = useState(false)
  const [loadingThread, setLoadingThread] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [debug, setDebug] = useState<ChatDebug | null>(null)
  const [showInspector, setShowInspector] = useState(true)
  const [streamed, setStreamed] = useState('')
  const [feeling, setFeeling] = useState<TwinFeeling | null>(null)
  const [lastTurn, setLastTurn] = useState<{
    latency: number
    memories: number
    reflected: boolean
  } | null>(null)

  const scrollRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    api.chat
      .conversations()
      .then((page) => {
        setConversations(page.items)
        if (page.items.length) setActiveId(page.items[0].id)
      })
      .catch(() => setError('Could not load your conversations.'))
  }, [])

  useEffect(() => {
    if (activeId === null) {
      setMessages([])
      return
    }
    setLoadingThread(true)
    api.chat
      .messages(activeId)
      .then((page) => setMessages(page.items))
      .catch(() => setError('Could not load this conversation.'))
      .finally(() => setLoadingThread(false))
  }, [activeId])

  // Pin to the bottom on every new turn — a chat that does not follow the
  // conversation is the fastest way to make a demo look broken.
  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'smooth' })
  }, [messages, sending])

  async function send() {
    const text = draft.trim()
    if (!text || sending) return

    setDraft('')
    setSending(true)
    setError(null)
    setStreamed('')

    // Optimistic echo: generation can take many seconds on a local model, and a
    // message that vanishes until the server answers feels like a dropped key.
    const optimistic: ChatMessage = {
      id: -Date.now(),
      conversation_id: activeId ?? -1,
      role: 'user',
      content: text,
      valence: 0,
      arousal: 0,
      dominant_emotion: 'neutral',
      emotion_scores: {},
      retrieved_memory_ids: [],
      created_at: new Date().toISOString(),
    }
    setMessages((current) => [...current, optimistic])

    try {
      let accumulated = ''
      let failed: string | null = null

      await api.chat.stream({ message: text, conversation_id: activeId ?? undefined }, (event) => {
        if (event.type === 'delta') {
          accumulated += event.text
          setStreamed(accumulated)
        } else if (event.type === 'start') {
          if (activeId !== event.conversation_id) setActiveId(event.conversation_id)
        } else if (event.type === 'done') {
          setFeeling(event.twin_feeling)
          setLastTurn({
            latency: event.latency_ms,
            memories: event.memories_created,
            reflected: event.reflection_triggered,
          })
        } else if (event.type === 'error') {
          failed = event.detail
        }
      })

      if (failed) throw new ApiError(500, 'stream_error', failed)

      // Reload the thread so the persisted rows (with emotion analysis and the
      // retrieval trace) replace the optimistic and streamed placeholders.
      const conversationId = activeId
      const page = await api.chat.conversations()
      setConversations(page.items)
      const target = conversationId ?? page.items[0]?.id
      if (target) {
        const thread = await api.chat.messages(target)
        setMessages(thread.items)
        setActiveId(target)
      }
      void refreshDebug(text)
    } catch (caught) {
      setMessages((current) => current.filter((message) => message.id !== optimistic.id))
      setDraft(text)
      setError(caught instanceof ApiError ? caught.message : 'The twin could not respond.')
    } finally {
      setStreamed('')
      setSending(false)
    }
  }

  /** Re-run retrieval for the inspector without spending another generation. */
  async function refreshDebug(query: string) {
    try {
      const retrieved = await api.memories.search({ query, limit: 8 })
      setDebug((current) =>
        current
          ? { ...current, retrieved }
          : {
              system_prompt: '',
              retrieved,
              provider: '',
              model: '',
              live: false,
              input_tokens: 0,
              output_tokens: 0,
              latency_ms: 0,
              memories_created: 0,
              reflection_triggered: false,
              exemplars_used: 0,
              behaviour_rules_used: 0,
              intent: 'blended',
              intent_reason: '',
            },
      )
    } catch {
      // The inspector is diagnostic; failing to populate it must not surface
      // as a chat error.
    }
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      void send()
    }
  }

  async function startNew() {
    const conversation = await api.chat.createConversation()
    setConversations((current) => [conversation, ...current])
    setActiveId(conversation.id)
    setDebug(null)
  }

  async function remove(id: number) {
    await api.chat.deleteConversation(id)
    setConversations((current) => current.filter((conversation) => conversation.id !== id))
    if (activeId === id) setActiveId(null)
  }

  return (
    <div className="chat-layout" style={{ gridTemplateColumns: '240px 1fr' }}>
      <aside className="chat-list">
        <button className="btn btn-primary btn-sm" style={{ width: '100%' }} onClick={startNew}>
          + New conversation
        </button>
        <div className="mt-2" style={{ display: 'grid', gap: 2 }}>
          {conversations.map((conversation) => (
            <div
              key={conversation.id}
              className={`chat-list-item${conversation.id === activeId ? ' active' : ''}`}
              onClick={() => setActiveId(conversation.id)}
            >
              <span className="chat-list-title">{conversation.title}</span>
              <button
                className="btn btn-danger btn-sm"
                style={{ padding: '0 4px' }}
                onClick={(event) => {
                  event.stopPropagation()
                  void remove(conversation.id)
                }}
                aria-label="Delete conversation"
              >
                ×
              </button>
            </div>
          ))}
          {!conversations.length && <p className="faint small mt-2">No conversations yet.</p>}
        </div>
      </aside>

      <div className="chat-with-inspector">
        <div className="chat-main">
          <header className="chat-header">
            <div>
              <h2 style={{ fontSize: 16 }}>
                {conversations.find((conversation) => conversation.id === activeId)?.title ??
                  'New conversation'}
              </h2>
              <p className="small faint">
                Your twin recalls from long-term memory, not just this thread.
              </p>
            </div>
            <button
              className="btn btn-ghost btn-sm"
              onClick={() => setShowInspector((current) => !current)}
            >
              {showInspector ? 'Hide' : 'Show'} inspector
            </button>
          </header>

          <div className="chat-scroll" ref={scrollRef}>
            <div className="chat-thread">
              {error && <ErrorNote message={error} />}
              {loadingThread && <Spinner />}

              {!loadingThread && !messages.length && (
                <div className="empty">
                  <div className="empty-icon">◆</div>
                  <div style={{ fontWeight: 600, color: 'var(--text-muted)' }}>
                    Say something to your twin
                  </div>
                  <p className="small mt-1">
                    Try “what have I been worrying about lately?” — it will pull from memory, not
                    from this thread.
                  </p>
                </div>
              )}

              {messages.map((message) => (
                <div
                  key={message.id}
                  className={`bubble-row ${message.role === 'user' ? 'from-user' : ''}`}
                >
                  <div className={`avatar ${message.role === 'user' ? 'user' : 'twin'}`}>
                    {message.role === 'user' ? 'You' : 'M'}
                  </div>
                  <div>
                    <div className={`bubble ${message.role === 'user' ? 'user' : 'twin'}`}>
                      {message.content}
                    </div>
                    <div className="bubble-meta">
                      <span>{clockTime(message.created_at)}</span>
                      {message.dominant_emotion !== 'neutral' && (
                        <EmotionBadge emotion={message.dominant_emotion} />
                      )}
                      {message.retrieved_memory_ids.length > 0 && (
                        <span>· {message.retrieved_memory_ids.length} memories recalled</span>
                      )}
                    </div>
                  </div>
                </div>
              ))}

              {sending && (
                <div className="bubble-row">
                  <div className="avatar twin">M</div>
                  <div className="bubble twin">
                    {streamed ? (
                      <>
                        {streamed}
                        <span className="caret" />
                      </>
                    ) : (
                      <span className="spinner" style={{ width: 14, height: 14 }} />
                    )}
                  </div>
                </div>
              )}
            </div>
          </div>

          <div className="composer">
            <div className="composer-inner">
              <textarea
                className="textarea"
                value={draft}
                onChange={(event) => setDraft(event.target.value)}
                onKeyDown={onKeyDown}
                placeholder="Talk to yourself… (Enter to send, Shift+Enter for a new line)"
                rows={1}
              />
              <button className="btn btn-primary" onClick={send} disabled={sending || !draft.trim()}>
                Send
              </button>
            </div>
          </div>
        </div>

        {showInspector && (
          <aside className="inspector">
            {feeling && (
              <>
                <div className="card-title">How your twin feels</div>
                <p className="small" style={{ marginBottom: 10 }}>
                  {feeling.note}.
                </p>
                <div className="score-bars" style={{ marginBottom: 16 }}>
                  {(
                    [
                      ['mood', (feeling.mood + 1) / 2, '#7c8cff'],
                      ['energy', feeling.energy, '#f5c451'],
                      ['closeness', feeling.rapport, '#f078b0'],
                    ] as const
                  ).map(([label, value, color]) => (
                    <div className="score-bar" key={label}>
                      <span>{label}</span>
                      <span className="score-track">
                        <span
                          className="score-value"
                          style={{ width: percent(value), background: color }}
                        />
                      </span>
                      <span className="mono">{value.toFixed(2)}</span>
                    </div>
                  ))}
                </div>
                {lastTurn && (
                  <div className="row wrap small faint" style={{ gap: 6, marginBottom: 16 }}>
                    <span className="chip">{lastTurn.latency} ms</span>
                    {lastTurn.memories > 0 && (
                      <span className="chip">+{lastTurn.memories} memories</span>
                    )}
                    {lastTurn.reflected && <span className="chip">reflection ran</span>}
                  </div>
                )}
              </>
            )}

            <div className="card-title">Why it said that</div>
            {!debug && (
              <p className="faint small">
                Send a message and this panel will show exactly what the twin retrieved, how each
                memory scored, and the system prompt it was given.
              </p>
            )}

            {debug && (
              <>
                {debug.intent && (
                  <div style={{ marginBottom: 14 }}>
                    <span
                      className="badge"
                      style={{
                        color: INTENT_COLOR[debug.intent],
                        background: `${INTENT_COLOR[debug.intent]}1f`,
                        borderColor: `${INTENT_COLOR[debug.intent]}44`,
                      }}
                    >
                      {INTENT_LABEL[debug.intent]}
                    </span>
                    <div className="small faint mt-1">{INTENT_HINT[debug.intent]}</div>
                  </div>
                )}
                {debug.model && (
                  <div className="row wrap small faint" style={{ gap: 6, marginBottom: 14 }}>
                    <span className="chip">{debug.live ? debug.model : 'mock model'}</span>
                    <span className="chip">{debug.output_tokens} out</span>
                    {debug.exemplars_used > 0 && (
                      <span className="chip">{debug.exemplars_used} voice exemplars</span>
                    )}
                  </div>
                )}

                <div className="card-title">Retrieved memories</div>
                {!debug.retrieved.length && (
                  <p className="faint small">Nothing passed the relevance threshold.</p>
                )}
                <div style={{ display: 'grid', gap: 12 }}>
                  {debug.retrieved.map((scored) => (
                    <div key={scored.memory.id}>
                      <div className="row wrap" style={{ gap: 6, marginBottom: 5 }}>
                        <KindBadge kind={scored.memory.kind} />
                        <span className="small faint">
                          {relativeTime(scored.memory.occurred_at)}
                        </span>
                        <span className="small mono grow" style={{ textAlign: 'right' }}>
                          {scored.score.toFixed(3)}
                        </span>
                      </div>
                      <div className="small">{scored.memory.content}</div>
                      <div className="score-bars">
                        {(['semantic', 'recency', 'importance', 'keyword'] as const).map((key) => (
                          <div className="score-bar" key={key}>
                            <span>{key}</span>
                            <span className="score-track">
                              <span
                                className="score-value"
                                style={{
                                  width: percent(scored[key]),
                                  background: SCORE_COLORS[key],
                                }}
                              />
                            </span>
                            <span className="mono">{scored[key].toFixed(2)}</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>

                {debug.system_prompt && (
                  <>
                    <div className="divider" />
                    <div className="card-title">System prompt</div>
                    <pre className="prompt-block">{debug.system_prompt}</pre>
                  </>
                )}
              </>
            )}
          </aside>
        )}
      </div>
    </div>
  )
}

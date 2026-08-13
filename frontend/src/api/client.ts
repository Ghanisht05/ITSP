/**
 * Typed HTTP client.
 *
 * One module owns the base URL, the auth header and error normalisation, so no
 * component ever touches `fetch` directly and every failure reaches the UI in
 * the same shape.
 */

import type {
  ChatResponse,
  Conversation,
  Dashboard,
  EmotionTimeline,
  Health,
  Memory,
  MemoryGraph,
  MemoryKind,
  MemoryStats,
  ChatMessage,
  Page,
  Profile,
  Questionnaire,
  Recommendation,
  RecommendationStatus,
  ScoredMemory,
  StreamEvent,
  TokenResponse,
  User,
  WritingSample,
} from './types'

const BASE = '/api/v1'
const TOKEN_KEY = 'mnemosyne.token'

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
    readonly details: Record<string, unknown> = {},
  ) {
    super(message)
    this.name = 'ApiError'
  }
}

export const tokenStore = {
  get: () => localStorage.getItem(TOKEN_KEY),
  set: (token: string) => localStorage.setItem(TOKEN_KEY, token),
  clear: () => localStorage.removeItem(TOKEN_KEY),
}

type Query = Record<string, string | number | boolean | undefined | null | string[]>

function buildUrl(path: string, query?: Query): string {
  const url = new URL(BASE + path, window.location.origin)
  if (query) {
    for (const [key, value] of Object.entries(query)) {
      if (value === undefined || value === null || value === '') continue
      if (Array.isArray(value)) value.forEach((entry) => url.searchParams.append(key, entry))
      else url.searchParams.set(key, String(value))
    }
  }
  return url.pathname + url.search
}

async function request<T>(
  method: string,
  path: string,
  options: { body?: unknown; query?: Query } = {},
): Promise<T> {
  const token = tokenStore.get()
  const headers: Record<string, string> = {}
  if (options.body !== undefined) headers['Content-Type'] = 'application/json'
  if (token) headers.Authorization = `Bearer ${token}`

  let response: Response
  try {
    response = await fetch(buildUrl(path, options.query), {
      method,
      headers,
      body: options.body === undefined ? undefined : JSON.stringify(options.body),
    })
  } catch {
    throw new ApiError(0, 'network_error', 'Cannot reach the server. Is the backend running?')
  }

  if (response.status === 204) return undefined as T

  const payload = await response.json().catch(() => null)

  if (!response.ok) {
    // A dead token should log the user out rather than leaving the UI in a
    // half-authenticated state that fails on every subsequent call.
    if (response.status === 401) tokenStore.clear()
    throw new ApiError(
      response.status,
      payload?.code ?? 'http_error',
      payload?.detail ?? `Request failed with status ${response.status}`,
      payload?.details ?? {},
    )
  }
  return payload as T
}

/**
 * Consume the SSE turn stream.
 *
 * `EventSource` cannot be used: it is GET-only and cannot carry an
 * `Authorization` header, so this reads the body with the streams API and
 * frames the events itself. SSE frames are separated by a blank line, and a
 * chunk boundary can land mid-frame — hence the buffer.
 */
async function streamChat(
  body: { message: string; conversation_id?: number },
  onEvent: (event: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const token = tokenStore.get()
  const response = await fetch(buildUrl('/chat/stream'), {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify(body),
    signal,
  })

  if (!response.ok || !response.body) {
    if (response.status === 401) tokenStore.clear()
    const payload = await response.json().catch(() => null)
    throw new ApiError(
      response.status,
      payload?.code ?? 'stream_error',
      payload?.detail ?? 'The twin could not start replying.',
    )
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })

    let boundary = buffer.indexOf('\n\n')
    while (boundary !== -1) {
      const frame = buffer.slice(0, boundary).trim()
      buffer = buffer.slice(boundary + 2)
      if (frame.startsWith('data:')) {
        try {
          onEvent(JSON.parse(frame.slice(5).trim()) as StreamEvent)
        } catch {
          // A malformed frame should not tear down a working stream.
        }
      }
      boundary = buffer.indexOf('\n\n')
    }
  }
}

export const api = {
  health: () => request<Health>('GET', '/health'),

  auth: {
    register: (body: { email: string; full_name: string; password: string }) =>
      request<TokenResponse>('POST', '/auth/register', { body }),
    login: (body: { email: string; password: string }) =>
      request<TokenResponse>('POST', '/auth/login', { body }),
    me: () => request<User>('GET', '/auth/me'),
  },

  personality: {
    profile: () => request<Profile>('GET', '/personality/profile'),
    updateProfile: (body: Partial<Profile>) =>
      request<Profile>('PATCH', '/personality/profile', { body }),
    questionnaire: () => request<Questionnaire>('GET', '/personality/questionnaire'),
    submitQuestionnaire: (answers: Record<string, number>) =>
      request<Profile>('POST', '/personality/questionnaire', { body: { answers } }),
    samples: () => request<WritingSample[]>('GET', '/personality/samples'),
    addSample: (body: { label: string; content: string }) =>
      request<WritingSample>('POST', '/personality/samples', { body }),
    deleteSample: (id: number) =>
      request<{ detail: string }>('DELETE', `/personality/samples/${id}`),
    onboarding: (body: {
      display_name: string
      bio: string
      answers: Record<string, number>
      writing_samples: { label: string; content: string }[]
      values: string[]
      interests: string[]
      seed_memories: string[]
    }) =>
      request<{ profile: Profile; memories_created: number }>('POST', '/personality/onboarding', {
        body,
      }),
  },

  chat: {
    send: (body: { message: string; conversation_id?: number; include_debug?: boolean }) =>
      request<ChatResponse>('POST', '/chat', { body }),
    stream: streamChat,
    conversations: () => request<Page<Conversation>>('GET', '/chat/conversations'),
    createConversation: (title?: string) =>
      request<Conversation>('POST', '/chat/conversations', { body: { title } }),
    messages: (conversationId: number) =>
      request<Page<ChatMessage>>('GET', `/chat/conversations/${conversationId}/messages`),
    deleteConversation: (conversationId: number) =>
      request<{ detail: string }>('DELETE', `/chat/conversations/${conversationId}`),
  },

  memories: {
    list: (query?: {
      kind?: string[]
      tag?: string
      search?: string
      order?: string
      limit?: number
      offset?: number
    }) => request<Page<Memory>>('GET', '/memories', { query }),
    create: (body: {
      content: string
      kind?: MemoryKind
      importance?: number
      tags?: string[]
    }) => request<Memory>('POST', '/memories', { body }),
    update: (id: number, body: Partial<Pick<Memory, 'content' | 'kind' | 'importance' | 'tags' | 'is_archived'>>) =>
      request<Memory>('PATCH', `/memories/${id}`, { body }),
    remove: (id: number) => request<{ detail: string }>('DELETE', `/memories/${id}`),
    stats: () => request<MemoryStats>('GET', '/memories/stats'),
    search: (body: { query: string; limit?: number; kinds?: MemoryKind[] }) =>
      request<ScoredMemory[]>('POST', '/memories/search', { body }),
    reflect: () => request<Memory[]>('POST', '/memories/reflect'),
  },

  insights: {
    dashboard: (days = 30) => request<Dashboard>('GET', '/insights/dashboard', { query: { days } }),
    emotions: (days = 30) =>
      request<EmotionTimeline>('GET', '/insights/emotions', { query: { days } }),
    memoryGraph: (limit = 60) =>
      request<MemoryGraph>('GET', '/insights/memory-graph', { query: { limit } }),
    recommendations: () => request<Recommendation[]>('GET', '/insights/recommendations'),
    generateRecommendations: () =>
      request<Recommendation[]>('POST', '/insights/recommendations/generate'),
    setRecommendationStatus: (id: number, status: RecommendationStatus) =>
      request<Recommendation>('PATCH', `/insights/recommendations/${id}`, { body: { status } }),
  },
}

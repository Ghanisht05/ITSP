# API reference

Base URL: `http://localhost:8000/api/v1`
Interactive docs: `http://localhost:8000/docs`

All routes except `/health`, `/auth/register` and `/auth/login` require:

```text
Authorization: Bearer <access_token>
```

## Error envelope

Every failure — domain error or validation error — returns the same shape:

```json
{ "code": "not_found", "detail": "Memory not found.", "details": {} }
```

| `code` | HTTP | Raised when |
| --- | --- | --- |
| `validation_error` | 422 | Request body failed schema validation |
| `authentication_error` | 401 | Missing, malformed or expired token |
| `permission_denied` | 403 | Authenticated but not permitted |
| `not_found` | 404 | Missing, or owned by someone else |
| `conflict` | 409 | Duplicate email |
| `provider_error` | 502 | Upstream LLM/embedding provider failed |

Resources owned by another user return **404, not 403** — existence itself is not disclosed.

---

## System

### `GET /health`

```json
{
  "status": "ok",
  "app": "Mnemosyne Digital Twin",
  "environment": "development",
  "database": "ok",
  "providers": {
    "llm_provider": "ollama",
    "llm_live": true,
    "llm_model": "llama3.1:8b",
    "llm_streaming": true,
    "llm_local": true,
    "embedding_provider": "ollama",
    "embedding_dim": 768,
    "embedding_semantic": true
  }
}
```

`llm_local` is true when nothing leaves the machine. `embedding_semantic` is false for the
built-in hashing embedder, which is lexical only — the UI uses it to warn that "dad" will not
match "father".

---

## Auth

| Method | Path | Body | Returns |
| --- | --- | --- | --- |
| POST | `/auth/register` | `{email, full_name, password}` | `201` `TokenResponse` |
| POST | `/auth/login` | `{email, password}` | `TokenResponse` |
| GET | `/auth/me` | — | `User` |

`password` must be ≥ 8 characters. Registration also creates the empty personality profile,
so nothing downstream has to handle a null profile.

```json
{
  "access_token": "eyJhbGciOi...",
  "token_type": "bearer",
  "expires_in": 86400,
  "user": { "id": 1, "email": "demo@twin.ai", "onboarded_at": null, "...": "..." }
}
```

---

## Personality

| Method | Path | Notes |
| --- | --- | --- |
| GET | `/personality/profile` | Traits, style metrics, generated voice rules |
| PATCH | `/personality/profile` | Partial update; edits re-derive the voice rules |
| GET | `/personality/questionnaire` | 25 items + the 5-point Likert scale |
| POST | `/personality/questionnaire` | `{answers: {"o1": 5, ...}}` → rescored profile |
| GET | `/personality/samples` | Writing samples |
| POST | `/personality/samples` | `{label, content}` — re-measures the fingerprint |
| DELETE | `/personality/samples/{id}` | Re-measures the fingerprint |
| POST | `/personality/onboarding` | One-shot setup, see below |

### `POST /personality/onboarding`

```json
{
  "display_name": "Arjun",
  "bio": "Final-year engineering student in Pune.",
  "answers": { "o1": 5, "o3": 2, "n1": 5 },
  "writing_samples": [{ "label": "journal", "content": "ok so today was…" }],
  "values": ["honesty", "curiosity"],
  "interests": ["trekking", "machine learning"],
  "seed_memories": ["My sister Aditi studies design in Bangalore."]
}
```

Runs in a single transaction: scores traits, stores samples, measures the style
fingerprint, generates voice rules, writes one memory per seed line **and** one per
interest, then stamps `user.onboarded_at`.

Returns `{ profile, memories_created }`.

---

## Chat

### `POST /chat`

```json
{ "message": "I'm feeling low about the deadline.",
  "conversation_id": 3, "include_debug": true }
```

`conversation_id` is optional — omit it to start a new conversation. Response:

```json
{
  "conversation_id": 3,
  "user_message": { "id": 12, "role": "user", "dominant_emotion": "fear", "...": "..." },
  "twin_message": { "id": 13, "role": "twin", "retrieved_memory_ids": [4, 9], "...": "..." },
  "emotion": { "valence": -0.62, "arousal": 0.75, "dominant_emotion": "fear",
               "emotion_scores": {"fear": 0.71, "...": 0}, "intensity": 0.44 },
  "debug": null
}
```

With `include_debug: true`, `debug` contains the full audit trail of the turn:

```json
{
  "system_prompt": "You are the digital twin of Arjun…",
  "retrieved": [
    { "memory": { "id": 4, "content": "I get anxious the week before any deadline." },
      "score": 0.612, "semantic": 0.71, "recency": 0.34,
      "importance": 0.80, "keyword": 0.25 }
  ],
  "provider": "mock", "model": "mock-twin-v1", "live": false,
  "input_tokens": 812, "output_tokens": 47, "latency_ms": 38,
  "memories_created": 1, "reflection_triggered": false
}
```

`retrieved[].{semantic,recency,importance,keyword}` are the **unweighted** components;
`score` is the weighted sum. The UI renders each as its own bar.

The response also carries `twin_feeling` — the twin's **own** state, not a reading of yours:

```json
{
  "mood": -0.21, "energy": 0.58, "rapport": 0.34, "restlessness": 0.0,
  "dominant_feeling": "sadness", "note": "I'm a bit flat"
}
```

### `POST /chat/stream`

Same body as `POST /chat`. Returns `text/event-stream`; each frame is `data: {json}`.

| Event | Payload |
| --- | --- |
| `start` | `conversation_id`, `user_message_id`, `emotion`, `retrieved` (count) |
| `delta` | `text` — a content fragment, appended in order |
| `done` | `twin_message_id`, `text`, `title`, `latency_ms`, `memories_created`, `reflection_triggered`, `twin_feeling` |
| `error` | `detail` |

The turn is persisted only after generation completes — a half-written reply is not a memory.

`EventSource` cannot be used from the browser here: it is GET-only and cannot send an
`Authorization` header, so the client reads the body with the streams API and frames events
itself.

### Conversations

| Method | Path | Returns |
| --- | --- | --- |
| GET | `/chat/conversations` | `Page<Conversation>` |
| POST | `/chat/conversations` | `201` `Conversation` |
| GET | `/chat/conversations/{id}/messages` | `Page<Message>` |
| DELETE | `/chat/conversations/{id}` | `{detail}` |

---

## Memories

| Method | Path | Notes |
| --- | --- | --- |
| GET | `/memories` | Filters: `kind[]`, `tag`, `search`, `include_archived`, `order`, `limit`, `offset` |
| POST | `/memories` | `201`; importance auto-scored if omitted |
| GET | `/memories/{id}` | |
| PATCH | `/memories/{id}` | Editing `content` re-embeds and re-analyses |
| DELETE | `/memories/{id}` | |
| GET | `/memories/stats` | Counts by kind, avg importance, top tags/entities |
| POST | `/memories/search` | Full retrieval with score breakdown |
| POST | `/memories/reflect` | Force a consolidation pass |
| POST | `/memories/reindex` | Re-embed everything after a provider change |

`order` ∈ `recent` \| `oldest` \| `important` \| `accessed`.

### `POST /memories/search`

```json
{ "query": "what am I anxious about?", "limit": 8, "kinds": ["episodic", "semantic"] }
```

Runs the **same** code path `POST /chat` uses, exposed directly so the retrieval model can
be inspected. Returns `ScoredMemory[]`, ranked. Unlike the chat path, this does not
increment `access_count`.

---

## Insights

| Method | Path | Notes |
| --- | --- | --- |
| GET | `/insights/dashboard?days=30` | Everything the dashboard needs in one call |
| GET | `/insights/emotions?days=30` | Mood timeline + summary + distribution |
| GET | `/insights/memory-graph?limit=60` | Similarity graph nodes and edges |
| GET | `/insights/recommendations` | Generates on first call if empty |
| POST | `/insights/recommendations/generate` | Force regeneration |
| PATCH | `/insights/recommendations/{id}` | `{status: "accepted" \| "dismissed"}` |

`twin_readiness` (0–1) plus `readiness_notes` tell the user what is still missing — a twin
with no samples and no memories is a chatbot, and the UI says so rather than pretending.

Accepted/dismissed recommendations are never auto-cleared: they are the feedback signal
that stops the engine repeating itself.

---

## Pagination

```json
{ "items": [], "total": 0, "limit": 50, "offset": 0 }
```

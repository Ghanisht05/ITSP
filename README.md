# Mnemosyne — AI Digital Twin of a Human Personality

A personalised AI that simulates a user's **communication style**, **long-term memory**,
**behaviour** and **emotional life**. You talk to an AI version of yourself that remembers your
history, adapts to how you feel, and replies in your own voice — and that has a mood of its own.

```text
┌──────────────────────────────────────────────────────────────────────────┐
│  React + TypeScript SPA  (chat · onboarding · memory explorer · insights) │
└───────────────────────────────┬──────────────────────────────────────────┘
                                │  REST + SSE / JSON  (JWT)
┌───────────────────────────────▼──────────────────────────────────────────┐
│  FastAPI application layer  —  routers → services → repositories          │
│                                                                          │
│   TwinService ── PersonaComposer ─────────────────── LLM provider         │
│        │              │                                                  │
│        │              ├── PersonalityService  (traits + style rules)      │
│        │              ├── BehaviourService    (how you actually chat)     │
│        │              ├── VoiceService        (your real sentences)       │
│        │              └── TwinStateService    (the twin's own feelings)   │
│        │                                                                 │
│        ├── MemoryService ── Retriever (semantic + recency + importance)   │
│        │        └── VectorStore (SQLite + NumPy cosine)                   │
│        ├── EmotionService (lexicon analyzer + mood tracker)               │
│        ├── ReflectionService (memory consolidation)                       │
│        └── RecommendationService                                          │
└───────────────────────────────┬──────────────────────────────────────────┘
                                │  SQLAlchemy 2.0
                         ┌──────▼───────┐
                         │  SQLite /    │
                         │  PostgreSQL  │
                         └──────────────┘
```

---

## Core features

| Feature | Where it lives |
| --- | --- |
| Personality-based conversational AI | `backend/app/services/twin_service.py`, `backend/app/ai/prompts/persona.py` |
| Long-term memory retrieval | `backend/app/services/memory_service.py`, `backend/app/ai/vector_store/` |
| Emotion-aware responses | `backend/app/ai/sentiment/analyzer.py`, `backend/app/services/emotion_service.py` |
| The twin's own feelings | `backend/app/services/twin_state_service.py` |
| Behavioural mimicry | `backend/app/services/behaviour_service.py`, `voice_service.py` |
| Personalised recommendations | `backend/app/services/recommendation_service.py` |
| Memory & personality dashboard | `frontend/src/pages/DashboardPage.tsx`, `MemoriesPage.tsx` |

### What makes the twin feel like *you*

1. **It has its own feelings.** A mirror reads your mood and reflects it back. The twin carries an
   inner state between conversations — mood, energy, closeness, restlessness — that decays toward
   a baseline derived from your Big Five, absorbs your mood by *contagion* rather than copying it,
   and gets restless when you disappear for a week. It is still a bit flat on Tuesday because
   Monday went badly.

2. **It answers real questions, not just questions about you.** Every turn is classified
   `personal` / `general` / `blended`, and the prompt contract changes accordingly. Ask about
   your internship and it may only use retrieved memories, and will say it doesn't remember
   rather than invent. Ask what a hash map is and it answers properly from the model's world
   knowledge -- in your voice, with your opinions, without pretending the answer was a memory.
   The inspector shows which mode each turn used.

3. **Style fingerprint.** Writing samples are parsed into measurable traits (sentence length,
   emoji rate, formality, punctuation habits, filler words, vocabulary richness) and injected into
   the system prompt as concrete, imitable instructions rather than vague adjectives.

4. **Behavioural fingerprint.** Pasted samples are always a slightly performed version of a
   person. This measures how you *actually chat* — turn length, how often you ask versus tell,
   whether you greet or dive straight in, whether you swear or trail off — and takes over from the
   samples as evidence accumulates.

5. **Voice exemplars.** Three real sentences of yours, retrieved to match both the current topic
   and your current emotional register. Showing a model how someone writes beats describing it.

6. **Big Five profile.** A 25-item reverse-balanced inventory produces `openness … neuroticism`
   scores that shape tone, risk appetite and verbosity — and, separately, how you reason about
   *external* topics, which is what keeps a general answer sounding like you.

7. **Weighted memory retrieval.** Every candidate is scored on four signals (cosine similarity,
   recency decay, importance, keyword overlap), each min-max normalised across the candidate set
   before weighting. The retrieval model from the *Generative Agents* line of work; the
   normalisation is what stops a high-importance memory from outranking an exact match.

8. **Reflection.** Once enough raw memories accumulate, the twin synthesises higher-level insights
   ("I tend to get anxious before deadlines") and stores them as first-class memories, linked to
   the evidence they rest on.

---

## Quick start

Prerequisites: **Python 3.11+**, **Node 18+**.

Both commands start from the **repository root** (`ITSP/`). If you are already inside `backend/`,
skip its `cd` line.

```bash
# 1. Backend — from ITSP/
cd backend
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
copy .env.example .env          # cp on macOS/Linux
python -m app.cli seed          # optional: demo user + memories
uvicorn app.main:app --reload   # http://localhost:8000/docs

# 2. Frontend — new terminal, from ITSP/
cd frontend
npm install
npm run dev                     # http://localhost:5173
```

Already set up? The two commands to restart it:

```bash
cd backend  && .venv\Scripts\activate && uvicorn app.main:app --reload
cd frontend && npm run dev
```

Demo credentials created by the seed script: `demo@twin.ai` / `demo1234`.

---

## Running it for real — free and local, with Ollama

The strongest configuration costs nothing and keeps every memory on your machine, which matters
more than usual for a corpus of somebody's personal history:

```bash
# 1. install Ollama from https://ollama.com, then:
ollama pull llama3.2:3b        # real conversational replies (~2 GB)
ollama pull nomic-embed-text   # real semantic memory retrieval (~0.3 GB)

# 2. that's it — LLM_PROVIDER=auto detects it on next start.
#    CLI commands run from backend/ with the venv active:
cd backend
python -m app.cli doctor       # confirms what you are running on
python -m app.cli reindex      # re-embed memories with the new model
```

> **All `python -m app.cli …` commands must be run from `backend/`** — that is where the `app`
> package lives. From the repository root you will get
> `ModuleNotFoundError: No module named 'app'`.

`nomic-embed-text` is the single biggest quality jump. The built-in embedder is **lexical**, so
"dad" and "father" are unrelated to it; real embeddings fix that. `doctor` tells you which you are
running and what to do next.

**Pick the chat model to match your RAM** — an 8B model on an 8 GB machine will swap and crawl:

| RAM | Model | Size |
| --- | --- | --- |
| 8 GB | `llama3.2:3b` or `qwen2.5:3b` | ~2 GB |
| 16 GB | `llama3.1:8b` — noticeably better persona adherence | ~4.7 GB |
| 32 GB+ | `qwen2.5:14b` | ~9 GB |

Set `OLLAMA_MODEL` in `.env` to whichever you pulled. If the configured model is missing, the
provider falls back to any usable chat model you do have rather than dropping to the mock.

Replies **stream token by token** (`POST /chat/stream`, server-sent events) — local models
generate at roughly reading speed, and progressive delivery is the difference between "alive" and
"frozen".

### Provider resolution

`LLM_PROVIDER=auto` (the default) picks, in order: a configured cloud key → a running Ollama →
the offline mock. Nothing is ever a hard failure — a missing key or a stopped Ollama logs a
warning and degrades.

| Setting | Options | Default |
| --- | --- | --- |
| `LLM_PROVIDER` | `auto`, `mock`, `ollama`, `anthropic`, `openai` | `auto` |
| `EMBEDDING_PROVIDER` | `auto`, `hashing`, `ollama`, `sentence_transformers`, `openai` | `auto` |
| `DATABASE_URL` | any SQLAlchemy URL | `sqlite:///./data/twin.db` |

With nothing installed the app still runs end to end on a deterministic **`MockLLMProvider`**.
Everything except final text generation is real logic — retrieval scoring, style extraction,
emotion analysis, the twin's own mood, reflection, recommendations — so the project is fully
demoable offline.

### Optional: a bigger emotion lexicon

The built-in affect lexicon is ~160 hand-curated entries. Drop a public lexicon into
`backend/data/lexicons/` to extend it to tens of thousands:

```bash
cd backend
python -m app.cli lexicon      # lists recognised filenames and where to get them
```

Supported: NRC-VAD, NRC EmoLex, VADER (MIT), or your own `custom.csv`. Curated entries always
override dataset values, so domain tuning survives the merge. Nothing downloads automatically —
check each licence yourself.

---

## Repository layout

```text
.
├── backend/
│   ├── app/
│   │   ├── ai/               # provider-agnostic AI layer
│   │   │   ├── embeddings/   # hashing · ollama · sentence-transformers · openai
│   │   │   ├── llm/          # mock · ollama · anthropic · openai
│   │   │   ├── prompts/      # persona, reflection, recommendation templates
│   │   │   ├── sentiment/    # lexicon, morphology, datasets, analyzer
│   │   │   └── vector_store/ # SQLite-backed cosine index
│   │   ├── api/v1/           # routers + dependency wiring
│   │   ├── core/             # settings, security, errors, logging
│   │   ├── db/               # engine, session, base
│   │   ├── models/           # SQLAlchemy ORM entities
│   │   ├── repositories/     # data access, no business logic
│   │   ├── schemas/          # Pydantic request/response contracts
│   │   └── services/         # business logic
│   └── tests/
├── frontend/
│   └── src/
│       ├── api/              # typed HTTP + SSE client
│       ├── components/       # UI, charts, memory graph
│       ├── context/          # auth store
│       ├── hooks/
│       └── pages/
└── docs/
    ├── ARCHITECTURE.md
    ├── API.md
    └── DATA_MODEL.md
```

---

## Testing

```bash
cd backend
pytest -q          # 128 tests
```

---

## License

MIT — see `LICENSE`.

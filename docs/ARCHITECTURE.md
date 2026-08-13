# Architecture

## 1. Layering

The backend is a strict four-layer stack. Each layer may only call the one below it.

```text
  routers/      HTTP concerns only: status codes, request/response models
      |
  services/     business logic - framework-free, no FastAPI import anywhere
      |
  repositories/ data access - every query lives here, ownership filters included
      |
  models/       SQLAlchemy ORM entities
```

Sideways from the services sits the **AI layer** (`app/ai/`), addressed only through abstract
interfaces resolved by `app/ai/registry.py`.

Two rules keep this honest:

1. **No HTTP below `routers/`.** Services raise `DomainError` subclasses; a single exception
   handler in `main.py` maps them onto status codes. This is what lets the CLI (`app/cli.py`) and
   the test suite drive the exact same services the API does, with no adapter in between.
2. **No vendor names below `registry.py`.** Nothing outside the registry imports
   `ollama_provider` or `anthropic_provider`. Switching providers is a `.env` edit.

## 2. The chat loop

`TwinService.chat()` is the spine. One call runs five phases:

```text
    message
       |
       v
 1. PERCEIVE
    EmotionAnalyzer -> valence, arousal, 7-way distribution
    MoodEntry persisted -> feeds the rolling user mood
       |
       v
 2. RECALL
    query = new message (x2) + last 4 user turns
    candidates = vector top-k  UNION  recent/important rows
    score = normalised(semantic, recency, importance, keyword), weighted
       |
       v
 3. COMPOSE
    identity + Big Five bands + measured style rules
    + behaviour rules + voice exemplars
    + retrieved memories
    + the user's mood AND the twin's own state
       |
       v
 4. GENERATE
    LLMProvider.complete() or .stream(), last N turns verbatim
    reply sanitised (preamble, stage directions, self-labelling stripped)
       |
       v
 5. CONSOLIDATE
    extract new memories from the turn (dedup-guarded)
    reflect if accumulated importance crossed the threshold
```

`chat_stream()` runs the identical pipeline but yields `start` -> `delta`* -> `done` events. The
turn is persisted only once generation finishes: a half-written reply is not a memory, and
committing one would corrupt the history the twin reasons over.

The full composed system prompt and the scored retrieval trace are returned in the `debug` payload
when `include_debug: true`. The UI renders them in a side panel. A system that claims to
"remember" is only trustworthy if you can see what it actually retrieved and what it was told.

## 3. Memory

### 3.1 Four kinds

| Kind | Meaning | Example |
| --- | --- | --- |
| `episodic` | Something that happened | "I shipped the parser on Friday" |
| `semantic` | A durable fact | "My sister Aditi studies design in Bangalore" |
| `preference` | A like, dislike or habit | "Cold brew is the only coffee I like" |
| `reflection` | A synthesised insight, linked to its evidence | "I do my best work when nobody is waiting on me" |

### 3.2 The retrieval model

Four raw signals per candidate:

```text
semantic   = cos(e_q, e_m)
recency    = 0.5 ^ (age_hours / 168)
importance = importance / 10
keyword    = jaccard(words(q), words(m))
```

each **min-max normalised across the candidate set**, then weighted:

```text
score(m) = 0.55*semantic + 0.15*recency + 0.20*importance + 0.10*keyword
```

The normalisation step is load-bearing, not cosmetic. Raw cosine over hashed features lands around
0.05-0.15 for a short query against a long memory, while `importance/10` sits near 0.85 for
anything significant. Weighting those directly lets a high-importance but irrelevant memory
outrank an exact name match - exactly what happened in end-to-end testing before this was fixed:

```text
 before   after
 0.268    0.780   "Aditi is my younger sister..."   <- the correct answer
 0.254    0.607   "I keep coming back to work..."
```

Rescaling makes each weight a statement about *relative influence*, and keeps the weights valid
when the embedding provider changes and the cosine scale moves with it. Regression test:
`test_importance_cannot_outrank_an_exact_match`.

When every candidate scores identically on a signal, that signal carries no information for the
query, so it collapses to a constant and drops out of the ranking.

Each term covers a specific failure of the others:

- **semantic** finds paraphrases the keyword term cannot see;
- **keyword** rescues rare proper nouns ("Mnemosyne", "Aditi") that a hashed embedding smears
  into noise;
- **recency** stops "what did I just say" from being buried under a year of history;
- **importance** is why a bereavement outranks a lunch order even when the lunch order is the
  closer lexical match.

Candidates come from a **union** of the vector top-k and the most recent/important rows. That is
not redundancy - it guarantees no memory is unreachable purely because its embedding landed in an
awkward corner of the space.

### 3.3 Importance

`ImportanceScorer` produces a 0-10 poignancy score from emotional intensity, life-event
vocabulary, named entities, commitment language and length. It runs unconditionally, and serves as
the fallback whenever the LLM path is unavailable or returns unparseable output.

### 3.4 Reflection

Raw memories are episodes; a self-model is made of the patterns *across* episodes.
`ReflectionService` reads everything accumulated since the last pass and writes back 2-4
higher-level memories with `parent_ids` pointing at their evidence.

The trigger is **cumulative importance**, not a row count: ten trivial memories should not force a
reflection, but a handful of significant ones should. The watermark is the previous reflection's
`created_at` - no bookkeeping column that can drift out of sync with the rows it describes.

## 3.5 Intent: what the twin is allowed to draw on

The twin was originally memory-locked. Rule 2 of the prompt said, in effect, *ground every
claim in the retrieved memories and say "I don't remember" otherwise*. That is exactly right
for "what happened with the internship?" and exactly wrong for "how do I fix a circular
import?" -- a twin that can only recite its own history is a search box with a personality.

`IntentClassifier` splits every turn three ways, and each gets a different contract:

| Intent | Source of truth | Memory budget | Failure mode it prevents |
| --- | --- | --- | --- |
| `personal` | retrieved memories only | 8 | inventing a past |
| `general` | the model's world knowledge | 3 | refusing an ordinary question |
| `blended` | both, kept distinct | 6 | either of the above |

Three things follow from the classification:

1. **Rule 2 of the prompt is swapped** (`_source_rule`). On `general` the "you do not know
   anything beyond this list" warning is removed entirely -- it is the single line that makes
   the twin stonewall -- and replaced with an instruction to answer properly from world
   knowledge while still never inventing a personal anecdote.
2. **The memory section is reframed.** On `general` the retrieved memories are labelled
   "background only ... do not treat them as the limit of what you know", so they colour the
   angle rather than bounding the answer.
3. **The retrieval budget shrinks.** A general question does not need eight autobiographical
   facts, and on local CPU inference every extra memory is prompt tokens the model must read
   before it can start generating.

Classification is heuristic -- a dozen regexes, microseconds. An LLM call per turn would
double latency to decide something rules get right.

Two distinctions the rules have to make, both found by failing tests:

- **"Do you remember that Python bug?"** contains a technical topic word but is a recall
  request. Explicit recall wins outright over topic detection.
- **"How do I reverse a linked list?"** contains "I" but is not about the user at all.
  Treating any first-person pronoun as autobiographical made every technical question
  `blended` and starved it of world knowledge, so `_PERSONAL_REF_RE` matches only genuine
  references (`my supervisor`, `I felt`, `I went`) and deliberately excludes the idiomatic
  "me" in "help me debug this".

### Sounding like them on a general question

Answering from world knowledge risks reverting to a neutral assistant voice. Two things
prevent that:

- **`_REASONING_BANDS`** -- a second trait mapping, separate from the one that shapes
  self-talk, describing how this person *reasons about external topics*. High openness reaches
  for analogies; low conscientiousness gives the gist and skips the caveats; low agreeableness
  says plainly when an idea is bad.
- **Opinion memories** -- the seed now carries stances ("most software is over-engineered",
  "I'd rather read the source than the documentation") alongside biography. These retrieve on
  technical questions and give the answer a point of view instead of a summary.

## 3.6 Latency on local hardware

A hosted model answers in ~2s; a local one on a RAM-constrained laptop takes minutes. That
gap changes what is worth spending a call on, so several decisions exist purely to protect
time-to-reply.

**One generation per turn, not two.** `extract_from_turn` used to make a second full LLM call
on every turn to distil memories, and `_title_for` a third on the first message. On a hosted
provider that is invisible; on a local model it roughly doubled the wait, for a quality gain
the user only ever sees later in the memory list. `registry.use_llm_for_auxiliary()` now gates
extraction, reflection and titling on `provider.is_live and not provider.is_local`. The
heuristic paths already existed and are separately tested, so nothing is lost — the twin still
learns from every turn. Configurable via `LLM_AUXILIARY_TASKS`; guarded by
`test_local_model_does_one_generation_per_turn`.

**Prompt size is latency.** Every prompt token must be read before the first output token
appears. Memory lines truncate at 180 chars (a memory's first sentence carries nearly all its
retrieval value), style rules cap at 8, behaviour rules at 5, exemplars at 2, and the general
intent retrieves 3 memories instead of 8. `test_a_full_persona_stays_within_budget` pins the
worst-case prompt under 6000 chars so it fits a 2048-token context.

**Ollama runtime options** (`_payload`):

| Option | Value | Why |
| --- | --- | --- |
| `num_thread` | physical cores | generation is memory-bandwidth bound; the second thread per core contends for cache rather than adding throughput |
| `keep_alive` | 30m | a reload on a swapping machine costs tens of seconds, and pausing to think is the worst time to pay it |
| `num_ctx` | 2048 | smaller KV cache, less RAM, less swapping |
| `num_predict` | 220 | the persona asks for 2-5 sentences; a large ceiling only buys rambling |

None of this fixes the underlying constraint. On a machine with 0.4 GB free RAM the model
runs from the page file, and that dominates every other factor by an order of magnitude.

## 4. The twin's own state

A mirror reads your mood and reflects it. A twin has an inner life. `TwinState` persists four
quantities per user and relaxes each toward a personal set-point between conversations:

| Quantity | Range | Half-life | Meaning |
| --- | --- | --- | --- |
| `mood` | -1..1 | 18 h | how good it feels |
| `energy` | 0..1 | 8 h | drives reply length and initiative |
| `rapport` | 0..1 | 45 d | how close it feels to you |
| `restlessness` | 0..1 | builds over 7 d | how much your silence is registering |

Baselines come from the Big Five - neuroticism pulls the resting mood down, extraversion lifts
resting energy - so two twins settle in different places.

The per-turn update:

```text
contagion = susceptibility * (0.45 + 0.55 * intensity)
mood     += (user_valence - mood) * contagion
tint      = min(0.08, contagion * 0.5)
mood     += (recalled_valence - mood) * tint
```

`susceptibility` is in [0.12, 0.55] and rises with agreeableness and neuroticism.

Two details are load-bearing. The **signal floor** (0.45) stops a calmly-worded "everything is
going wrong" from being ignored because its intensity score is low. The **tint cap** guarantees
recalled memories can never outweigh the person in front of it - without it, cheerful memories
retrieved mid-conversation lifted the twin's mood while the user described a terrible week
(regression: `test_consecutive_bad_news_keeps_pushing_mood_down`).

The result is injected as its own prompt section, separate from the user's mood, because the model
must hold two feelings at once. Merging them collapses the twin back into a mirror.

## 5. Voice and behaviour

Three independent sources of "sounds like you", in increasing order of fidelity:

1. **Style rules** from pasted writing samples - measurable and explicit.
2. **Behaviour rules** from actual chat turns (`BehaviourService`) - turn length, question ratio,
   greeting habits, laughter, swearing, trailing ellipses, topic gravitation. Samples are a
   performed version of a person; their real messages are not. Confidence ramps over 40 turns, so
   a new account leans on samples and a heavy user increasingly sounds like themselves.
3. **Voice exemplars** (`VoiceService`) - three real sentences of theirs, retrieved by embedding
   similarity to the current message and biased toward matching emotional register. Showing a
   model how someone writes beats describing it, and costs a few dozen tokens. Picks are
   de-duplicated so the model sees a range of cadence rather than one sentence three times.

### 5.1 Reply sanitising

Smaller local models emit "Here's my response:", `*sighs*`, and `Arjun:` self-labelling despite
being told not to. Prompting alone does not reliably suppress this on 7-8B models, and any one of
them instantly breaks the illusion of talking to a person. `TwinService._clean_reply` strips
preamble, stage directions, self-labelling and wrapping quotes.

## 6. Emotion

`EmotionAnalyzer` is lexicon + rules, kept in-repo so there is no download step and the lexicon
stays inspectable and extendable.

Rules that lift this above bag-of-words scoring:

| Rule | Why it matters |
| --- | --- |
| Negation scope (3-token window, flip + attenuate) | "not happy" is not "sad", but it is not positive either |
| Negation cancellers | "can't **stop** worrying" intensifies; naive negation inverts it |
| Intensifiers / downtoners | "extremely sad" must outscore "sad" |
| Contrastive clauses | "exhausted **but** the demo worked" is a positive message |
| ALL CAPS + repeated punctuation | raises arousal, which valence alone misses |
| Emoji | often the only affect signal in a short message |
| Morphological fallback | "worrying" must reach "worry" |

Three of these came from bugs found in testing:

- The intensifier was applied to the term's *voting weight*, which cancels out in the weighted
  mean - "extremely sad" scored identically to "sad".
- "I can't stop worrying" was scored **positive**, because the negation rule inverted an idiom
  that actually intensifies.
- "I can't stop worrying" then returned **no affect at all**, because "worrying" was absent from
  the lexicon while "worry" was present. `app/ai/sentiment/morphology.py` adds a small ordered set
  of suffix rules, applied only on a miss and accepted only if the result is itself a known entry -
  so a bad guess costs nothing.

Rolling user mood is an exponentially weighted mean over the last 5 readings (decay 0.65): one
turn is noise, a whole day washes out the thing the twin needs to respond to.

### 6.1 Optional dataset lexicons

`app/ai/sentiment/datasets.py` loads NRC-VAD, NRC EmoLex, VADER or a custom CSV *if present on
disk*, merged **underneath** the curated entries. Curated values always win: general-purpose norms
are frequently wrong in a chat context ("sick" is usually praise; "deadline" carries dread its
dictionary entry does not). Nothing downloads automatically, and a missing file is a silent no-op.

## 7. Personality

Two independent inputs, deliberately kept separate:

- **Big Five** - a 25-item IPIP-style inventory, 5 items per trait, each trait containing
  reverse-scored items so "agree with everything" cannot max out a profile.
- **Style fingerprint** - measured directly from the user's writing.

`StyleRuleGenerator` converts both into **imperatives**:

> Average about 9 words per sentence (clipped and punchy).
> Write almost entirely in lower-case, including sentence starts.
> Avoid em dashes; they are not part of your punctuation.

This is the core design bet of the persona layer: concrete, checkable instructions produce a
recognisable voice; adjectives like "casual" do not.

## 8. AI provider abstraction

| Interface | Implementations | Default |
| --- | --- | --- |
| `LLMProvider` | `mock`, `ollama`, `anthropic`, `openai` | `auto` |
| `EmbeddingProvider` | `hashing`, `ollama`, `sentence_transformers`, `openai` | `auto` |
| `VectorStore` | `SQLiteVectorStore` | - |

`auto` resolves: a configured cloud key -> a running Ollama (1.5s probe) -> the offline mock. A
misconfigured live provider **logs and degrades** rather than failing the boot. A demo that dies on
a missing environment variable is worse than one that runs offline.

### 8.1 Streaming is universal

`LLMProvider.stream()` has a default implementation that yields the completed text as a single
chunk. Every caller can therefore use the streaming path regardless of provider support;
`supports_streaming` reports whether it is genuinely incremental.

### 8.2 The mock provider is a probe, not a toy

`MockLLMProvider` parses the composed system prompt back out - the memory section, the mood line,
the voice rules - and assembles a reply from the same signals a real model would condition on. It
is obviously not a language model, but it makes the rest of the pipeline testable: if the mock's
reply cites the wrong memory or the wrong mood, the bug is upstream in retrieval or composition.

### 8.3 Embeddings

`hashing` is signed feature hashing over unigrams (sub-linear TF, stop-word damped), bigrams and
character 4-grams, L2-normalised. Deterministic, instant, dependency-free - and **lexical**, so
"car" and "automobile" stay apart. `ollama` + `nomic-embed-text` (768-dim) gives real semantic
similarity for free and locally; `python -m app.cli reindex` re-embeds everything after a switch.

## 9. Vector store

Embeddings live inline in `memories.embedding` as a float32 BLOB. One source of truth, no separate
index to keep in sync. Search stacks a user's vectors into one `(n, d)` matrix and scores with a
single matmul; `argpartition` keeps top-k selection O(n).

Two decisions worth defending:

**Callers pass their own `Session`.** Memories written earlier in the same request are not
committed yet. A store reading through its own connection is blind to them, and the twin fails to
recall what it was just told - the single worst failure this system can have. This was a real bug,
caught by `test_duplicate_extraction_is_suppressed`.

**The cache is validated, not trusted.** Each search runs a cheap `COUNT(*)/MAX(id)` probe and
rebuilds if the fingerprint moved. Writes can arrive from another session or be rolled back; a
silently stale index reads to the user as amnesia.

At 10^4-10^5 rows per user this beats operating a separate vector database. The `VectorStore`
interface exists so pgvector or FAISS can replace it without touching a service.

## 10. Security

- **Passwords** - `hashlib.scrypt` (n=2^14, r=8, p=1), per-password salt, parameters encoded in
  the hash string so they can be raised later without invalidating existing hashes. Chosen over
  bcrypt/argon2 bindings to remove a native build step that routinely fails on Windows.
- **Tokens** - HS256 JWT, `sub` + `exp` + `iat` + a `type` claim so a future refresh token can
  never be replayed as an access token.
- **Ownership** - enforced in repositories (`get_owned`) *and* at the vector-store boundary.
  `test_conversations_are_owner_scoped` and `test_retrieval_is_scoped_to_the_owner` cover both.
- **Error messages** - login failures are identical for unknown-email and wrong-password, so the
  endpoint is not an account-enumeration oracle.
- **Local by default** - with Ollama, no personal memory ever leaves the machine.

## 11. Known limits

Stated plainly, because a project that claims none is not being honest:

- `create_all()` instead of Alembic. Correct for a SQLite-default project; the moment the schema
  must survive a production upgrade, this needs migrations.
- Brute-force vector search is linear in memory count. Fine to ~10^5 rows per user.
- `extract_entities` is a capitalisation heuristic, not NER.
- The default hashing embedder is lexical, not semantic. One config line away from a real model.
- Reflection and memory extraction are synchronous inside the chat request. At real traffic these
  belong on a queue.
- The behavioural fingerprint needs ~40 turns before it is confident; below that it mostly defers
  to the writing samples.

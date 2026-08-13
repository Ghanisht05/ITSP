# Data model

```text
                              +----------------+
                              |     users      |
                              +-------+--------+
      +-----------+-----------+-------+-------+-------------+-------------+
      | 1:1       | 1:N       | 1:N           | 1:N         | 1:N         | 1:1
      v           v           v               v             v             v
+-----------+ +---------+ +-----------+ +----------+ +-------------+ +-------------+
|personality| |writing_ | |conversa-  | | memories | |mood_entries | |twin_states  |
| _profiles | |samples  | |  tions    | |          | |             | |             |
+-----------+ +---------+ +-----+-----+ +-----+----+ +-------------+ +-------------+
                                | 1:N         |
                                v             | source_message_id
                          +----------+<-------+  (SET NULL)
                          | messages |
                          +----------+

                              +-----------------+
                              | recommendations |  1:N from users
                              +-----------------+
```

Every child of `users` cascades on delete. `memories.source_message_id` is `SET NULL`, not
cascade -- deleting a conversation must not silently destroy the memories learned from it.

---

## `users`

| Column | Type | Notes |
| --- | --- | --- |
| `id` | int PK | |
| `email` | str(320) | unique, indexed, lower-cased on write |
| `full_name` | str(120) | |
| `hashed_password` | str(255) | `scrypt$n$r$p$salt$hash` |
| `is_active` | bool | soft deactivation |
| `onboarded_at` | datetime? | null means the SPA hard-routes to onboarding |
| `created_at` / `updated_at` | datetime | |

## `personality_profiles` -- 1:1 with `users`

| Column | Type | Notes |
| --- | --- | --- |
| `user_id` | FK unique | |
| `display_name`, `bio` | str / text | injected into the system prompt |
| `openness` ... `neuroticism` | float | 0-100, five columns |
| `style_metrics` | JSON | measured fingerprint (see below) |
| `style_rules` | JSON list | generated imperatives sent to the model |
| `signature_phrases` | JSON list | recurring 2-3 grams that are distinctively theirs |
| `values`, `interests` | JSON list | |
| `communication_dos` / `_donts` | JSON list | |
| `questionnaire_answers` | JSON | raw Likert answers, kept for re-scoring |
| `sample_word_count` | int | denormalised for the readiness meter |

Traits are **five float columns, not a JSON blob**: they are filtered, charted and averaged,
and a blob would make every one of those a scan.

`style_metrics` keys: `avg_sentence_length`, `avg_word_length`, `vocabulary_richness`,
`formality` (0-1), `emoji_rate`, `exclamation_rate`, `question_rate`, `ellipsis_rate`,
`dash_rate`, `contraction_rate`, `filler_rate`, `hedging_rate`, `profanity_rate`,
`first_person_rate`, `lowercase_ratio`, `sample_word_count`. All rates are per 100 words.

## `writing_samples`

`user_id`, `label`, `content` (text), `word_count`. Raw input to the style analyzer; kept so
the fingerprint can be recomputed whenever the analyzer improves.

## `conversations`

`user_id`, `title`, `message_count`, `last_message_at` (indexed), `is_archived`.

`message_count` and `last_message_at` are denormalised: the conversation list sorts and labels
by them on every page load, and a `COUNT(*)` per row would be wasted work.

## `messages`

| Column | Type | Notes |
| --- | --- | --- |
| `conversation_id`, `user_id` | FK indexed | `user_id` denormalised for cross-conversation queries |
| `role` | str(16) | `user` \| `twin` \| `system` |
| `content` | text | |
| `valence`, `arousal` | float | |
| `dominant_emotion` | str(16) | |
| `emotion_scores` | JSON | full 7-way distribution |
| `retrieved_memory_ids` | JSON list | **the audit trail** -- what the twin recalled for this turn |
| `meta` | JSON | provider, model, token counts |

Emotion columns live on the row rather than in a join table because every mood chart and every
prompt build reads them; a join per turn would be pure overhead.

## `memories`

| Column | Type | Notes |
| --- | --- | --- |
| `user_id` | FK indexed | |
| `kind` | str(16) | `episodic` \| `semantic` \| `preference` \| `reflection` |
| `source` | str(16) | `chat` \| `manual` \| `onboarding` \| `import` \| `reflection` |
| `content` | text | self-contained, first person |
| `summary` | str(300) | truncated for graph labels |
| `importance` | float indexed | 0-10 poignancy |
| `valence`, `dominant_emotion` | float / str | affect at write time |
| `tags`, `entities` | JSON list | |
| `parent_ids` | JSON list | for reflections: the evidence they rest on |
| `meta` | JSON | |
| `source_message_id` | FK, SET NULL | provenance |
| `occurred_at` | datetime | *when it happened* -- distinct from `created_at` |
| `embedding` | BLOB | float32, L2-normalised |
| `embedding_dim`, `embedding_model` | int / str | lets a dimension mismatch degrade instead of crash |
| `access_count`, `last_accessed_at` | int / datetime | recall statistics |
| `is_archived` | bool indexed | soft delete |

Indexes: `(user_id, kind)`, `(user_id, created_at)`, plus `importance` and `is_archived`.

Two columns deserve their own note:

- **`occurred_at` vs `created_at`.** "I moved to Pune in 2023" recorded today must decay by
  event age, not by entry age. Recency scoring reads `created_at`; the prompt's age label reads
  `occurred_at`.
- **`embedding_dim`.** Switching `EMBEDDING_PROVIDER` leaves old vectors at the old width.
  Storing the width lets the store skip stale rows and log a "run reindex" warning rather than
  throwing a shape error mid-conversation.

### What is not allowed into this table

A memory is a claim about the user's life, so it must originate in the user's own words. Three
guards run before any row is written, in `MemoryService.extract_from_turn`:

1. questions are rejected -- "do you remember X?" says nothing about them;
2. near-duplicates are rejected, so the twin does not re-learn the same fact every session;
3. **grounding** -- the extracted text must share content words with what the user actually
   said.

Guard 3 exists because a live model will otherwise extract from its *own* reply. Observed with
`llama3.2:3b`: it invented an interview anecdote, the extractor stored the invention, and the
next turn retrieved it as established fact. Hallucination must stop at the reply; if it reaches
this table it becomes permanent autobiography.

## `mood_entries`

`user_id`, `valence`, `arousal`, `dominant_emotion`, `emotion_scores` (JSON), `note`, `source`.
One row per analysed user turn plus manual check-ins.

Separate from `messages` because mood is not only produced by chat, and the timeline should
outlive any conversation that gets deleted.

## `twin_states` -- 1:1 with `users`

The twin's own affective state, as opposed to its reading of yours. This is the table that
makes it a twin rather than a mirror.

| Column | Type | Notes |
| --- | --- | --- |
| `user_id` | FK unique | one inner life per twin |
| `mood` | float | -1..1, half-life 18 h |
| `energy` | float | 0..1, half-life 8 h -- drives reply length and initiative |
| `rapport` | float | 0..1, half-life 45 d -- closeness, slow to build and slower to fade |
| `restlessness` | float | 0..1, saturates after ~7 d of silence |
| `baseline_mood` | float | resting point, derived from neuroticism |
| `baseline_energy` | float | resting point, derived from extraversion |
| `dominant_feeling` | str(16) | |
| `feeling_note` | str(300) | short self-description, for the UI only |
| `last_interaction_at` | datetime? | the clock every decay is measured against |
| `interaction_count` | int | |

Decay is computed **on read**, not written on a schedule. The stored `mood`/`energy` are the
state *as of* `last_interaction_at`; `TwinStateService._relaxed()` ages them forward whenever
they are used. That means no background job, and no possibility of the stored value drifting
away from what is actually true.

Baselines are recomputed from the profile on every turn, so editing your Big Five immediately
moves where the twin settles.

Note that `feeling_note` is deliberately *not* what goes into the prompt. A first-person line
sitting in a system prompt reads to a small model as dialogue to deliver -- `llama3.2:1b`
answered "I'm feeling low about the deadline" with exactly "i'm level". The prompt section is
rendered as second-person stage direction instead, by `SelfContext.render()`.

## `recommendations`

`user_id`, `category`, `title`, `body`, `rationale`, `score` (indexed), `status` (indexed),
`evidence_memory_ids` (JSON).

`rationale` and `evidence_memory_ids` are not decoration -- they are what makes each card
auditable, and the UI renders both.

---

## Schema management

`init_db()` calls `Base.metadata.create_all()` on startup -- the right call for a project that
ships SQLite by default and must run from a clean clone with no migration step.

Introducing Alembic is a one-command change and is the correct move as soon as the schema has
to survive a production upgrade with real data behind it.

## Portability

Nothing is SQLite-specific. JSON columns use SQLAlchemy's generic `JSON` type, embeddings are
`LargeBinary`, and the tag filter uses a portable `LIKE` over the serialised array rather than a
backend JSON operator. Pointing `DATABASE_URL` at PostgreSQL works unchanged; `pgvector` would
then be the natural replacement for `SQLiteVectorStore`.

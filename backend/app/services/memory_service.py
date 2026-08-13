"""Long-term memory: writing, scoring, retrieval and consolidation.

Retrieval is the heart of the project, so it is worth stating the model plainly.
Four raw signals are computed for every candidate memory `m` against query `q`::

    semantic   = cos(e_q, e_m)
    recency    = 0.5 ^ (age_hours / halflife)
    importance = importance / 10
    keyword    = jaccard(content_words(q), content_words(m))

each is **min-max normalised across the candidate set**, and the final score is
the weighted sum::

    score(m) = w_sem·ŝ + w_rec·r̂ + w_imp·î + w_key·k̂

The normalisation step is not cosmetic — it is what makes the weights mean
anything. Raw cosine over hashed features lands around 0.05–0.15 for a short
query against a long memory, while `importance/10` sits around 0.85 for anything
significant. Weighting those directly lets a high-importance but irrelevant
memory outrank an exact match, which is precisely the failure this guards
against. Rescaling each signal to [0,1] over the candidates makes the weights a
statement about *relative influence*, and keeps them valid when the embedding
provider changes and the cosine scale shifts with it. This is the retrieval
model from the *Generative Agents* line of work.

Each term covers a different failure mode of the others:

* **semantic** finds paraphrases the keyword term would miss;
* **keyword** rescues exact proper nouns the embedding smears away;
* **recency** keeps "what did I say ten minutes ago" from being buried under a
  year of history;
* **importance** is why a twin surfaces a bereavement over a lunch order even
  when the lunch order is a closer lexical match.

Candidates come from two sources unioned together — the top-k vector hits *and*
the most recent/important rows — so a memory can never be unreachable merely
because its embedding sits in an odd corner of the space.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
from sqlalchemy.orm import Session

from app.ai import registry
from app.ai.prompts.tasks import MEMORY_EXTRACTION_SYSTEM, memory_extraction_prompt
from app.ai.llm.base import ChatTurn
from app.ai.sentiment.analyzer import analyze_emotion
from app.core.config import get_settings
from app.core.exceptions import NotFoundError
from app.core.logging import get_logger
from app.models.enums import MemoryKind, MemorySource
from app.models.memory import Memory
from app.models.user import User
from app.repositories.memory_repository import MemoryRepository
from app.utils.json_parse import extract_json_list
from app.utils.text import (
    content_tokens,
    extract_entities,
    keyword_overlap,
    top_keywords,
    truncate,
)
from app.utils.time import as_utc, hours_since, utcnow

logger = get_logger(__name__)


@dataclass(slots=True)
class RetrievedMemory:
    memory: Memory
    score: float
    semantic: float
    recency: float
    importance: float
    keyword: float


class ImportanceScorer:
    """Heuristic poignancy scoring, 0-10.

    Used unconditionally for the base score and as the fallback whenever the LLM
    is offline or returns something unparseable. The signals are deliberately
    crude but well-chosen: emotional intensity, life-event vocabulary, presence
    of named entities, and first-person commitment language.
    """

    _LIFE_EVENTS = frozenset(
        """died death funeral wedding married engaged divorce born birth graduated
        graduation hired fired quit resigned promoted moved diagnosis surgery
        hospital accident breakup dumped proposal anniversary birthday""".split()
    )
    _COMMITMENT = frozenset(
        """decided promise promised will never always must need want plan going
        starting quitting choosing""".split()
    )
    _TRIVIA = frozenset("lunch coffee snack weather bus tired sleep nap".split())

    def score(self, content: str, *, kind: MemoryKind = MemoryKind.EPISODIC) -> float:
        lowered = content.lower()
        words = set(lowered.split())
        reading = analyze_emotion(content)

        score = 3.5
        score += 2.5 * min(1.0, abs(reading.valence) * reading.intensity * 2.0)
        score += 1.5 * min(1.0, reading.arousal)

        if words & self._LIFE_EVENTS:
            score += 3.0
        if words & self._COMMITMENT:
            score += 0.8
        if words & self._TRIVIA and not (words & self._LIFE_EVENTS):
            score -= 1.0

        entities = extract_entities(content)
        score += min(1.0, len(entities) * 0.3)

        length = len(content.split())
        if length < 5:
            score -= 1.0
        elif length > 40:
            score += 0.5

        # Semantic facts and reflections outlive the episodes that produced them.
        score += {
            MemoryKind.SEMANTIC: 1.0,
            MemoryKind.PREFERENCE: 0.5,
            MemoryKind.REFLECTION: 1.5,
            MemoryKind.EPISODIC: 0.0,
        }.get(kind, 0.0)

        return round(max(1.0, min(10.0, score)), 2)


class MemoryService:
    def __init__(self, session: Session) -> None:
        self.session = session
        self.repo = MemoryRepository(session)
        self.settings = get_settings()
        self.importance = ImportanceScorer()

    # -- write ---------------------------------------------------------------
    def create_memory(
        self,
        user: User,
        *,
        content: str,
        kind: MemoryKind = MemoryKind.SEMANTIC,
        source: MemorySource = MemorySource.MANUAL,
        importance: float | None = None,
        tags: list[str] | None = None,
        entities: list[str] | None = None,
        parent_ids: list[int] | None = None,
        occurred_at: datetime | None = None,
        source_message_id: int | None = None,
        meta: dict | None = None,
    ) -> Memory:
        content = content.strip()
        reading = analyze_emotion(content)
        embedder = registry.embeddings()
        vector = embedder.embed(content)

        memory = Memory(
            user_id=user.id,
            kind=kind,
            source=source,
            content=content,
            summary=truncate(content, 160),
            importance=(
                float(importance)
                if importance is not None
                else self.importance.score(content, kind=kind)
            ),
            valence=reading.valence,
            dominant_emotion=reading.dominant_emotion,
            tags=sorted({tag.lower().strip() for tag in (tags or top_keywords(content, 5)) if tag.strip()}),
            entities=entities if entities is not None else extract_entities(content),
            parent_ids=parent_ids or [],
            occurred_at=occurred_at or utcnow(),
            source_message_id=source_message_id,
            meta=meta or {},
            embedding=registry.vectors().encode(vector),
            embedding_dim=embedder.dimension,
            embedding_model=embedder.name,
        )
        self.repo.add(memory)
        registry.vectors().invalidate(user.id)
        return memory

    def update_memory(self, user: User, memory_id: int, **fields) -> Memory:  # type: ignore[no-untyped-def]
        memory = self.repo.get_owned(memory_id, user.id)
        if memory is None:
            raise NotFoundError("Memory not found.")

        content_changed = False
        for key, value in fields.items():
            if value is None:
                continue
            if key == "content" and value.strip() != memory.content:
                memory.content = value.strip()
                memory.summary = truncate(memory.content, 160)
                content_changed = True
            elif key == "tags":
                memory.tags = sorted({tag.lower().strip() for tag in value if tag.strip()})
            elif hasattr(memory, key):
                setattr(memory, key, value)

        if content_changed:
            reading = analyze_emotion(memory.content)
            memory.valence = reading.valence
            memory.dominant_emotion = reading.dominant_emotion
            memory.entities = extract_entities(memory.content)
            embedder = registry.embeddings()
            memory.embedding = registry.vectors().encode(embedder.embed(memory.content))
            memory.embedding_dim = embedder.dimension
            memory.embedding_model = embedder.name

        self.session.flush()
        registry.vectors().invalidate(user.id)
        return memory

    def delete_memory(self, user: User, memory_id: int) -> None:
        memory = self.repo.get_owned(memory_id, user.id)
        if memory is None:
            raise NotFoundError("Memory not found.")
        self.repo.delete(memory)
        registry.vectors().invalidate(user.id)

    def reindex(self, user: User) -> int:
        """Re-embed every memory — required after switching embedding provider."""
        embedder = registry.embeddings()
        memories, _ = self.repo.list_for_user(user.id, limit=100_000, include_archived=True)
        if not memories:
            return 0
        vectors = embedder.embed_batch([memory.content for memory in memories])
        for memory, vector in zip(memories, vectors):
            memory.embedding = registry.vectors().encode(vector)
            memory.embedding_dim = embedder.dimension
            memory.embedding_model = embedder.name
        self.session.flush()
        registry.vectors().invalidate(user.id)
        return len(memories)

    # -- read ----------------------------------------------------------------
    def list_memories(self, user: User, **kwargs) -> tuple[list[Memory], int]:  # type: ignore[no-untyped-def]
        return self.repo.list_for_user(user.id, **kwargs)

    def get_memory(self, user: User, memory_id: int) -> Memory:
        memory = self.repo.get_owned(memory_id, user.id)
        if memory is None:
            raise NotFoundError("Memory not found.")
        return memory

    def stats(self, user: User) -> dict:
        return self.repo.stats(user.id)

    # -- retrieval -----------------------------------------------------------
    def retrieve(
        self,
        user: User,
        query: str,
        *,
        limit: int | None = None,
        kinds: list[MemoryKind] | None = None,
        mark_accessed: bool = True,
    ) -> list[RetrievedMemory]:
        limit = limit or self.settings.memory_top_k
        weights = self.settings.retrieval_weights
        now = utcnow()

        candidates = self._candidate_set(user, query, kinds=kinds)
        if not candidates:
            return []

        similarities = self._similarities(query, candidates)
        halflife = max(1.0, self.settings.memory_recency_halflife_hours)

        raw: dict[str, list[float]] = {
            # cosine over hashed features is non-negative in practice, but clamp
            # so a negative similarity can never masquerade as a bonus.
            "semantic": [max(0.0, similarities.get(m.id, 0.0)) for m in candidates],
            "recency": [
                0.5 ** (hours_since(m.created_at, now=now) / halflife) for m in candidates
            ],
            "importance": [m.importance / 10.0 for m in candidates],
            "keyword": [keyword_overlap(query, m.content) for m in candidates],
        }
        norm = {key: self._rescale(values) for key, values in raw.items()}

        scored = [
            RetrievedMemory(
                memory=memory,
                score=round(
                    sum(weights[key] * norm[key][index] for key in weights),
                    5,
                ),
                semantic=round(norm["semantic"][index], 5),
                recency=round(norm["recency"][index], 5),
                importance=round(norm["importance"][index], 5),
                keyword=round(norm["keyword"][index], 5),
            )
            for index, memory in enumerate(candidates)
        ]

        scored.sort(key=lambda item: item.score, reverse=True)
        top = [item for item in scored[:limit] if item.score >= self.settings.memory_min_score]

        if mark_accessed and top:
            for item in top:
                item.memory.access_count += 1
                item.memory.last_accessed_at = now
            self.session.flush()
        return top

    @staticmethod
    def _rescale(values: list[float]) -> list[float]:
        """Min-max a signal onto [0, 1] across the candidate set.

        When every candidate scores the same, the signal carries no information
        for this query, so it collapses to a constant 0.5 and drops out of the
        ranking instead of arbitrarily favouring one end.
        """
        if not values:
            return []
        low, high = min(values), max(values)
        span = high - low
        if span < 1e-9:
            return [0.5] * len(values)
        return [(value - low) / span for value in values]

    def _candidate_set(
        self, user: User, query: str, *, kinds: list[MemoryKind] | None
    ) -> list[Memory]:
        pool_size = self.settings.memory_candidate_pool
        by_id: dict[int, Memory] = {}

        # 1. semantic neighbours
        embedder = registry.embeddings()
        hits = registry.vectors().search(
            user_id=user.id,
            query_vector=embedder.embed(query),
            limit=pool_size,
            kinds=[str(kind) for kind in kinds] if kinds else None,
            session=self.session,
        )
        if hits:
            for memory in self.repo.get_many(user.id, [hit.memory_id for hit in hits]):
                by_id[memory.id] = memory

        # 2. recent + important, so nothing is unreachable
        for memory in self.repo.candidates(user.id, limit=pool_size // 2, kinds=kinds):
            by_id.setdefault(memory.id, memory)

        return list(by_id.values())

    def _similarities(self, query: str, candidates: list[Memory]) -> dict[int, float]:
        embedder = registry.embeddings()
        query_vector = np.asarray(embedder.embed(query), dtype=np.float32).ravel()
        norm = float(np.linalg.norm(query_vector))
        if norm == 0:
            return {}
        query_vector = query_vector / norm

        similarities: dict[int, float] = {}
        for memory in candidates:
            if not memory.embedding or memory.embedding_dim != query_vector.shape[0]:
                continue
            vector = np.frombuffer(memory.embedding, dtype=np.float32)
            vector_norm = float(np.linalg.norm(vector))
            if vector_norm == 0:
                continue
            similarities[memory.id] = float(vector @ query_vector / vector_norm)
        return similarities

    # -- extraction from conversation ---------------------------------------
    def extract_from_turn(
        self,
        user: User,
        *,
        user_message: str,
        twin_reply: str,
        source_message_id: int | None = None,
    ) -> list[Memory]:
        """Distil a chat turn into durable memories.

        Live provider → LLM extraction (better recall of implicit facts).
        Offline/parse failure → sentence-level heuristic, so the memory system
        keeps growing either way.
        """
        provider = registry.llm()
        candidates: list[dict] = []

        # On a local model this call is a second full generation per turn, which
        # roughly doubles the time to reply for a quality gain the user only
        # sees later in the memory list. The heuristic path below is free.
        if registry.use_llm_for_auxiliary():
            try:
                known_tags = [tag for tag, _ in self.repo.stats(user.id)["top_tags"]]
                response = provider.complete(
                    system=MEMORY_EXTRACTION_SYSTEM,
                    messages=[
                        ChatTurn(
                            role="user",
                            content=memory_extraction_prompt(user_message, twin_reply, known_tags),
                        )
                    ],
                    max_tokens=600,
                    temperature=0.2,
                )
                candidates = extract_json_list(response.text)
            except Exception as exc:  # provider hiccup must not fail the chat turn
                logger.warning("LLM memory extraction failed (%s); using heuristics.", exc)

        if not candidates:
            candidates = self._heuristic_extraction(user_message)

        created: list[Memory] = []
        for candidate in candidates[:3]:
            content = str(candidate.get("content", "")).strip()
            if len(content) < 12:
                continue
            # These three guards apply to the LLM path as well as the heuristic
            # one. Without them a model that ignores "extract from THEM's turn"
            # will happily turn its own invented details into permanent
            # memories, which then retrieve as fact forever.
            if self._is_question(content):
                continue
            if not self._is_grounded(content, user_message):
                logger.debug("Dropping ungrounded extraction: %s", truncate(content, 80))
                continue
            if self._is_duplicate(user, content):
                continue
            kind = self._coerce_kind(candidate.get("kind"))
            raw_importance = candidate.get("importance")
            created.append(
                self.create_memory(
                    user,
                    content=content,
                    kind=kind,
                    source=MemorySource.CHAT,
                    importance=float(raw_importance) if raw_importance is not None else None,
                    tags=[str(tag) for tag in candidate.get("tags", [])] or None,
                    source_message_id=source_message_id,
                )
            )
        return created

    def _heuristic_extraction(self, user_message: str) -> list[dict]:
        """Sentence-level fallback extractor.

        Keeps declarative, first-person, information-bearing sentences and drops
        questions and pleasantries — a coarse filter, but one that reliably
        produces a usable memory trail without a model.
        """
        from app.utils.text import sentences

        results: list[dict] = []
        for sentence in sentences(user_message):
            text = sentence.strip()
            if len(text.split()) < 5 or self._is_question(text):
                continue
            lowered = text.lower()
            if not any(
                marker in f" {lowered} "
                for marker in (" i ", " i'm ", " im ", " my ", " me ", " we ", " our ")
            ):
                continue
            kind = (
                MemoryKind.PREFERENCE
                if any(word in lowered for word in ("love", "hate", "prefer", "favourite", "favorite", "always", "never"))
                else MemoryKind.EPISODIC
            )
            results.append(
                {
                    "content": text if text.endswith((".", "!", "…")) else text + ".",
                    "kind": str(kind),
                    "importance": self.importance.score(text, kind=kind),
                    "tags": top_keywords(text, 4),
                }
            )
            if len(results) >= 3:
                break
        return results

    #: Leading words that make a clause interrogative even without a "?" —
    #: people drop question marks constantly in chat, and "what should i do
    #: about it" is not a fact about them.
    _QUESTION_OPENERS = frozenset(
        """what why how when where who whom whose which should shall could would
        can can't cant do does did don't dont is are was were will have has had
        am any anyone anybody""".split()
    )

    #: Requests addressed *to the twin*. "Tell me what you remember about Aditi"
    #: is a prompt, not a fact about the speaker — storing it pollutes retrieval
    #: with the user's own questions echoed back as memories.
    _REQUEST_OPENERS = frozenset(
        """tell remind explain describe list show give summarise summarize repeat
        say write help""".split()
    )

    @classmethod
    def _is_question(cls, text: str) -> bool:
        if text.rstrip().endswith("?"):
            return True
        words = text.strip().lower().split()
        if not words:
            return False
        first = words[0].strip("\"'“‘")
        if first in cls._QUESTION_OPENERS:
            return True
        # "tell me …", "remind me …" — imperative aimed at the listener.
        return first in cls._REQUEST_OPENERS and len(words) > 1 and words[1] in {"me", "us"}

    @staticmethod
    def _is_grounded(content: str, user_message: str) -> bool:
        """Is this extraction traceable to what the *user* actually said?

        A memory is a claim about the user's life, so it must originate in their
        words — not in the twin's reply, and not in the model's imagination.
        Extractions are rewritten to stand alone, so exact overlap is not
        expected; requiring a couple of shared content words is enough to catch
        wholesale invention while leaving genuine paraphrase alone.
        """
        source = set(content_tokens(user_message))
        if not source:
            # Nothing to check against (e.g. "ok thanks"); such turns should not
            # be producing memories anyway.
            return False
        shared = source & set(content_tokens(content))
        if len(shared) >= 2:
            return True
        # Very short user turns legitimately share only one distinctive word.
        return len(shared) == 1 and len(source) <= 4

    def _is_duplicate(self, user: User, content: str, threshold: float = 0.86) -> bool:
        """Guard against the twin re-learning the same fact every session."""
        neighbours = registry.vectors().search(
            user_id=user.id,
            query_vector=registry.embeddings().embed(content),
            limit=3,
            session=self.session,
        )
        if not neighbours:
            return False
        if neighbours[0].similarity < threshold:
            return False
        existing = self.repo.get_many(user.id, [neighbours[0].memory_id])
        return bool(existing) and keyword_overlap(existing[0].content, content) > 0.6

    @staticmethod
    def _coerce_kind(raw: object) -> MemoryKind:
        try:
            return MemoryKind(str(raw))
        except ValueError:
            return MemoryKind.EPISODIC

    # -- graph ---------------------------------------------------------------
    def similarity_graph(
        self, user: User, *, limit: int = 60, threshold: float = 0.28
    ) -> tuple[list[Memory], list[tuple[int, int, float]]]:
        """Memory-to-memory similarity graph for the dashboard.

        Only the most important memories are included and only edges above a
        threshold are kept — a fully-connected graph of everything is a hairball,
        not a visualisation.
        """
        memories = self.repo.candidates(user.id, limit=limit)
        vectors: list[np.ndarray] = []
        kept: list[Memory] = []
        for memory in memories:
            if not memory.embedding:
                continue
            vector = np.frombuffer(memory.embedding, dtype=np.float32)
            norm = float(np.linalg.norm(vector))
            if norm == 0:
                continue
            vectors.append(vector / norm)
            kept.append(memory)

        if len(kept) < 2:
            return kept, []

        matrix = np.vstack(vectors)
        similarities = matrix @ matrix.T
        np.fill_diagonal(similarities, 0.0)

        edges: list[tuple[int, int, float]] = []
        for i in range(len(kept)):
            # cap the degree so hub memories do not swallow the layout
            neighbours = np.argsort(-similarities[i])[:4]
            for j in neighbours:
                if j <= i or similarities[i][j] < threshold:
                    continue
                edges.append((kept[i].id, kept[int(j)].id, float(similarities[i][int(j)])))
        return kept, edges

    # -- misc ----------------------------------------------------------------
    @staticmethod
    def age_label(memory: Memory) -> str:
        from app.utils.time import humanize_age

        return humanize_age(as_utc(memory.occurred_at) or as_utc(memory.created_at))

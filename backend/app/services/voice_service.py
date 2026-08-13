"""Voice exemplars — few-shot priming with the user's own sentences.

Style *rules* ("average 11 words, never use emoji") get a model most of the way.
Style *examples* get it the rest. Showing a model three sentences the person
actually wrote conveys rhythm, hedging habits and word choice that no list of
imperatives captures — and it costs a few dozen tokens.

Two refinements over dumping random samples into the prompt:

1. **Context-matched.** Exemplars are retrieved by similarity to the current
   message, so a question about work is primed with how they write about work,
   not how they write about their weekend.
2. **Register-matched.** When the user is upset, exemplars are biased toward
   their own negative-valence writing — people do not sound the same when
   they are struggling as when they are pleased.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai import registry
from app.ai.sentiment.analyzer import analyze_emotion
from app.models.conversation import Message
from app.models.enums import MessageRole
from app.models.user import User, WritingSample
from app.utils.text import sentences

_MIN_WORDS = 6
_MAX_WORDS = 60
_POOL_LIMIT = 400


@dataclass(slots=True)
class Exemplar:
    text: str
    source: str
    valence: float
    similarity: float


class VoiceService:
    def __init__(self, session: Session) -> None:
        self.session = session

    def exemplars(
        self,
        user: User,
        *,
        query: str,
        limit: int = 3,
        target_valence: float | None = None,
    ) -> list[Exemplar]:
        pool = self._pool(user)
        if not pool:
            return []

        embedder = registry.embeddings()
        query_vector = np.asarray(embedder.embed(query), dtype=np.float32).ravel()
        norm = float(np.linalg.norm(query_vector))
        if norm == 0:
            return pool[:limit]
        query_vector /= norm

        matrix = embedder.embed_batch([item.text for item in pool])
        similarities = matrix @ query_vector

        scored: list[tuple[float, Exemplar]] = []
        for candidate, similarity in zip(pool, similarities):
            candidate.similarity = float(similarity)
            score = float(similarity)
            if target_valence is not None:
                # Reward matching emotional register; the penalty is deliberately
                # gentle so topical relevance still leads.
                score -= 0.25 * abs(candidate.valence - target_valence)
            scored.append((score, candidate))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return self._diversify([candidate for _, candidate in scored], limit)

    # -- internals -----------------------------------------------------------
    def _pool(self, user: User) -> list[Exemplar]:
        """Candidate sentences from writing samples and the user's own turns."""
        candidates: list[Exemplar] = []
        seen: set[str] = set()

        def add(text: str, source: str) -> None:
            cleaned = " ".join(text.split())
            words = len(cleaned.split())
            if not (_MIN_WORDS <= words <= _MAX_WORDS):
                return
            key = cleaned.lower()
            if key in seen:
                return
            seen.add(key)
            candidates.append(
                Exemplar(
                    text=cleaned,
                    source=source,
                    valence=analyze_emotion(cleaned).valence,
                    similarity=0.0,
                )
            )

        for sample in self.session.execute(
            select(WritingSample).where(WritingSample.user_id == user.id)
        ).scalars():
            for sentence in sentences(sample.content):
                add(sentence, "sample")

        for message in self.session.execute(
            select(Message)
            .where(Message.user_id == user.id, Message.role == str(MessageRole.USER))
            .order_by(Message.id.desc())
            .limit(_POOL_LIMIT)
        ).scalars():
            add(message.content, "chat")

        return candidates

    @staticmethod
    def _diversify(ranked: list[Exemplar], limit: int) -> list[Exemplar]:
        """Avoid handing the model three near-identical sentences.

        Redundant exemplars waste prompt budget and teach one narrow cadence
        instead of a range, so skip anything that heavily overlaps a pick.
        """
        chosen: list[Exemplar] = []
        for candidate in ranked:
            words = set(candidate.text.lower().split())
            if any(
                len(words & set(picked.text.lower().split())) / max(1, len(words)) > 0.6
                for picked in chosen
            ):
                continue
            chosen.append(candidate)
            if len(chosen) >= limit:
                break
        return chosen

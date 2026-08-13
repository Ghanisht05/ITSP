"""Memory consolidation.

Raw memories are episodes; a person's self-model is made of the *patterns* over
those episodes. Reflection reads the batch accumulated since the last pass and
writes back a small number of higher-level memories that link to their evidence.

The trigger is a cumulative-importance threshold rather than a plain count: ten
trivial memories should not force a reflection, but three significant ones
should.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.ai import registry
from app.ai.llm.base import ChatTurn
from app.ai.prompts.tasks import REFLECTION_SYSTEM, reflection_prompt
from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.enums import MemoryKind, MemorySource
from app.models.memory import Memory
from app.models.user import User
from app.repositories.memory_repository import MemoryRepository
from app.services.memory_service import MemoryService
from app.utils.json_parse import extract_json_list
from app.utils.text import top_keywords

logger = get_logger(__name__)


@dataclass(slots=True)
class ReflectionResult:
    triggered: bool
    insights: list[Memory]
    considered: int


class ReflectionService:
    def __init__(self, session: Session) -> None:
        self.session = session
        self.settings = get_settings()
        self.repo = MemoryRepository(session)
        self.memories = MemoryService(session)

    def maybe_reflect(self, user: User) -> ReflectionResult:
        if not self.settings.reflection_enabled:
            return ReflectionResult(False, [], 0)

        batch = self.repo.since_last_reflection(user.id, limit=200)
        if len(batch) < self.settings.reflection_min_memories:
            return ReflectionResult(False, [], len(batch))

        accumulated = sum(memory.importance for memory in batch)
        threshold = self.settings.reflection_importance_threshold * self.settings.reflection_min_memories
        if accumulated < threshold:
            return ReflectionResult(False, [], len(batch))

        insights = self.reflect(user, batch)
        return ReflectionResult(bool(insights), insights, len(batch))

    def reflect(self, user: User, batch: list[Memory] | None = None) -> list[Memory]:
        batch = batch or self.repo.since_last_reflection(user.id, limit=200)
        if len(batch) < 3:
            return []

        provider = registry.llm()
        drafts: list[dict] = []

        if registry.use_llm_for_auxiliary():
            try:
                response = provider.complete(
                    system=REFLECTION_SYSTEM,
                    messages=[
                        ChatTurn(
                            role="user",
                            content=reflection_prompt(
                                [(m.id, m.content, m.importance) for m in batch[:40]]
                            ),
                        )
                    ],
                    max_tokens=800,
                    temperature=0.5,
                )
                drafts = extract_json_list(response.text)
            except Exception as exc:
                logger.warning("LLM reflection failed (%s); using heuristics.", exc)

        if not drafts:
            drafts = self._heuristic_insights(batch)

        valid_ids = {memory.id for memory in batch}
        created: list[Memory] = []
        for draft in drafts[:4]:
            content = str(draft.get("content", "")).strip()
            if len(content) < 15:
                continue
            evidence = [
                int(mid) for mid in draft.get("evidence", []) if str(mid).isdigit() and int(mid) in valid_ids
            ]
            created.append(
                self.memories.create_memory(
                    user,
                    content=content,
                    kind=MemoryKind.REFLECTION,
                    source=MemorySource.REFLECTION,
                    importance=float(draft.get("importance", 7.0)),
                    tags=[str(tag) for tag in draft.get("tags", [])] or ["reflection"],
                    parent_ids=evidence or [memory.id for memory in batch[:5]],
                    meta={"generated_by": provider.name},
                )
            )
        return created

    def _heuristic_insights(self, batch: list[Memory]) -> list[dict]:
        """Offline pattern-finder over the batch.

        Three signals a person would notice themselves: what they keep talking
        about, what emotion keeps recurring, and which named people/places keep
        appearing.
        """
        insights: list[dict] = []

        tag_counts: Counter[str] = Counter()
        for memory in batch:
            tag_counts.update(memory.tags or top_keywords(memory.content, 3))
        recurring = [tag for tag, count in tag_counts.most_common(3) if count >= 3]
        if recurring:
            evidence = [
                memory.id
                for memory in batch
                if set(memory.tags or []) & set(recurring)
            ][:6]
            insights.append(
                {
                    "content": f"I keep coming back to {', '.join(recurring)} — it is clearly occupying me right now.",
                    "importance": 7.0,
                    "evidence": evidence,
                    "tags": recurring,
                }
            )

        emotions = Counter(str(memory.dominant_emotion) for memory in batch if str(memory.dominant_emotion) != "neutral")
        if emotions:
            emotion, count = emotions.most_common(1)[0]
            if count >= max(3, len(batch) // 4):
                evidence = [m.id for m in batch if str(m.dominant_emotion) == emotion][:6]
                insights.append(
                    {
                        "content": f"A lot of what I have been recording carries {emotion} — that is the current emotional baseline, not a one-off.",
                        "importance": 7.5,
                        "evidence": evidence,
                        "tags": ["mood", emotion],
                    }
                )

        entity_counts: Counter[str] = Counter()
        for memory in batch:
            entity_counts.update(memory.entities or [])
        frequent = [entity for entity, count in entity_counts.most_common(3) if count >= 3]
        if frequent:
            evidence = [m.id for m in batch if set(m.entities or []) & set(frequent)][:6]
            insights.append(
                {
                    "content": f"{', '.join(frequent)} keep showing up in what I record — they matter more to me than I probably admit.",
                    "importance": 6.5,
                    "evidence": evidence,
                    "tags": ["people", "recurring"],
                }
            )

        return insights

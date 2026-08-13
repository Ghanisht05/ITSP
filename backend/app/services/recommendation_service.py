"""Personalised recommendations from memory + mood + profile.

Two engines behind one interface:

* **RuleEngine** — deterministic, always available, and fully explainable. Each
  rule fires on an observable condition (mood dipping, an interest gone quiet, a
  stalled commitment) and states its own evidence.
* **LLM engine** — used when a live provider is configured, for suggestions the
  rules cannot phrase.

Rule output is always merged in, so recommendations never silently disappear
when the network does, and every card carries a rationale the user can check.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.ai import registry
from app.ai.llm.base import ChatTurn
from app.ai.prompts.tasks import RECOMMENDATION_SYSTEM, recommendation_prompt
from app.core.exceptions import NotFoundError
from app.core.logging import get_logger
from app.models.enums import MemoryKind, RecommendationCategory, RecommendationStatus
from app.models.memory import Memory
from app.models.recommendation import Recommendation
from app.models.user import User
from app.repositories.memory_repository import MemoryRepository
from app.repositories.recommendation_repository import RecommendationRepository
from app.services.emotion_service import EmotionService, MoodState
from app.services.personality_service import PersonalityService
from app.utils.text import truncate
from app.utils.time import hours_since

logger = get_logger(__name__)


@dataclass(slots=True)
class Draft:
    title: str
    body: str
    category: RecommendationCategory
    rationale: str
    score: float
    evidence: list[int]


class RuleEngine:
    """Explainable, offline-safe recommendation rules."""

    def run(
        self,
        *,
        mood: MoodState,
        memories: list[Memory],
        interests: list[str],
        values: list[str],
    ) -> list[Draft]:
        drafts: list[Draft] = []
        drafts += self._mood_rules(mood, memories)
        drafts += self._memory_rules(memories)
        drafts += self._interest_rules(interests, memories)
        drafts += self._reflection_rules(memories, values)
        return drafts

    # -- rules ---------------------------------------------------------------
    def _mood_rules(self, mood: MoodState, memories: list[Memory]) -> list[Draft]:
        if mood.sample_size == 0:
            return []
        drafts: list[Draft] = []
        evidence = [memory.id for memory in memories[:3]]

        if mood.valence < -0.2 and mood.arousal > 0.55:
            drafts.append(
                Draft(
                    title="Break the loop before you solve anything",
                    body=(
                        "Your recent messages read as stressed and wound up. Step away for "
                        "twenty minutes — walk, shower, anything without a screen. The "
                        "problem will still be solvable afterwards, and you will be better at it."
                    ),
                    category=RecommendationCategory.WELLBEING,
                    rationale=(
                        f"Mood is negative and high-energy (valence {mood.valence:+.2f}, "
                        f"arousal {mood.arousal:.2f}) across your last {mood.sample_size} messages."
                    ),
                    score=0.92,
                    evidence=evidence,
                )
            )
        elif mood.valence < -0.2:
            drafts.append(
                Draft(
                    title="Do one small thing you can finish today",
                    body=(
                        "Low and flat is not the state to make big decisions in. Pick the "
                        "smallest item on your list and close it — momentum tends to come "
                        "back before motivation does."
                    ),
                    category=RecommendationCategory.WELLBEING,
                    rationale=f"Mood has been low (valence {mood.valence:+.2f}) and the trend is {mood.trend}.",
                    score=0.85,
                    evidence=evidence,
                )
            )
        elif mood.valence > 0.3 and mood.trend in {"lifting", "steady"}:
            drafts.append(
                Draft(
                    title="Spend the good mood on the hard thing",
                    body=(
                        "You are in a genuinely good stretch. This is the cheapest time to "
                        "start the task you have been putting off — it costs far less energy now."
                    ),
                    category=RecommendationCategory.PRODUCTIVITY,
                    rationale=f"Valence {mood.valence:+.2f} and trend {mood.trend}.",
                    score=0.78,
                    evidence=evidence,
                )
            )

        if mood.trend == "dipping":
            drafts.append(
                Draft(
                    title="Message someone before the week closes",
                    body=(
                        "Your mood has been sliding over the last several conversations. "
                        "Reach out to one person you already trust — you do not have to make it a thing."
                    ),
                    category=RecommendationCategory.SOCIAL,
                    rationale="Valence over your recent messages is trending downward.",
                    score=0.8,
                    evidence=evidence,
                )
            )
        return drafts

    def _memory_rules(self, memories: list[Memory]) -> list[Draft]:
        drafts: list[Draft] = []
        commitments = [
            memory
            for memory in memories
            if any(
                marker in memory.content.lower()
                for marker in ("i want to", "i should", "i'm going to", "i plan to", "i need to")
            )
            and hours_since(memory.created_at) > 72
        ]
        if commitments:
            target = commitments[0]
            drafts.append(
                Draft(
                    title="Revisit something you said you would do",
                    body=(
                        f"Three days ago you recorded: “{truncate(target.content, 120)}” "
                        "Either take the first ten-minute step on it, or decide out loud that it is off the list."
                    ),
                    category=RecommendationCategory.PRODUCTIVITY,
                    rationale="A stated intention has gone untouched for more than 72 hours.",
                    score=0.83,
                    evidence=[target.id],
                )
            )

        heavy = [memory for memory in memories if memory.importance >= 8 and memory.valence < -0.3]
        if heavy:
            target = heavy[0]
            drafts.append(
                Draft(
                    title="Write about the thing you keep circling",
                    body=(
                        "Something significant and unresolved is sitting in your memory. "
                        "Give it fifteen minutes of writing — not to fix it, just to get it out of your head."
                    ),
                    category=RecommendationCategory.REFLECTION,
                    rationale=(
                        f"High-importance ({target.importance:.0f}/10) memory with negative "
                        f"valence: “{truncate(target.content, 90)}”"
                    ),
                    score=0.79,
                    evidence=[target.id],
                )
            )
        return drafts

    def _interest_rules(self, interests: list[str], memories: list[Memory]) -> list[Draft]:
        if not interests:
            return []
        mentions: Counter[str] = Counter()
        for memory in memories:
            lowered = memory.content.lower()
            for interest in interests:
                if interest.lower() in lowered:
                    mentions[interest.lower()] += 1

        neglected = [interest for interest in interests if mentions[interest.lower()] == 0]
        if not neglected:
            return []
        target = neglected[0]
        return [
            Draft(
                title=f"Give an hour back to {target}",
                body=(
                    f"You listed {target} as something you care about, but it has not "
                    "appeared once in your recent memories. An hour this week is enough to re-open the door."
                ),
                category=RecommendationCategory.LEARNING
                if len(target) > 3
                else RecommendationCategory.CREATIVE,
                rationale=f"“{target}” is a stated interest with zero mentions in your recent memory.",
                score=0.72,
                evidence=[memory.id for memory in memories[:2]],
            )
        ]

    def _reflection_rules(self, memories: list[Memory], values: list[str]) -> list[Draft]:
        reflections = [m for m in memories if m.kind == MemoryKind.REFLECTION]
        if not reflections:
            return []
        target = reflections[0]
        return [
            Draft(
                title="Sit with what your twin noticed",
                body=(
                    f"Your twin synthesised this from your own memories: “{truncate(target.content, 130)}” "
                    "Worth deciding whether you agree with it."
                ),
                category=RecommendationCategory.REFLECTION,
                rationale="Derived from a reflection your twin generated across multiple memories.",
                score=0.7,
                evidence=[target.id] + list(target.parent_ids or [])[:3],
            )
        ]


class RecommendationService:
    def __init__(self, session: Session) -> None:
        self.session = session
        self.repo = RecommendationRepository(session)
        self.memories = MemoryRepository(session)
        self.emotions = EmotionService(session)
        self.personality = PersonalityService(session)
        self.rules = RuleEngine()

    def list_for_user(
        self, user: User, *, status: RecommendationStatus | None = None, limit: int = 20
    ) -> list[Recommendation]:
        return self.repo.list_for_user(user.id, status=status, limit=limit)

    def set_status(
        self, user: User, recommendation_id: int, status: RecommendationStatus
    ) -> Recommendation:
        row = self.repo.get_owned(recommendation_id, user.id)
        if row is None:
            raise NotFoundError("Recommendation not found.")
        row.status = status
        self.session.flush()
        return row

    def generate(self, user: User, *, limit: int = 6) -> list[Recommendation]:
        self.repo.clear_stale(user.id)

        profile = self.personality.get_profile(user)
        mood = self.emotions.current_state(user)
        memories = self.memories.candidates(user.id, limit=40)

        drafts = self.rules.run(
            mood=mood,
            memories=memories,
            interests=list(profile.interests or []),
            values=list(profile.values or []),
        )
        drafts += self._llm_drafts(user, profile, mood, memories)

        seen_titles = self.repo.recent_titles(user.id)
        created: list[Recommendation] = []
        for draft in sorted(drafts, key=lambda d: -d.score):
            key = draft.title.strip().lower()
            if key in seen_titles:
                continue
            seen_titles.add(key)
            created.append(
                self.repo.add(
                    Recommendation(
                        user_id=user.id,
                        category=draft.category,
                        title=draft.title[:200],
                        body=draft.body,
                        rationale=draft.rationale,
                        score=round(min(1.0, max(0.0, draft.score)), 4),
                        evidence_memory_ids=draft.evidence,
                    )
                )
            )
            if len(created) >= limit:
                break

        self.session.flush()
        return created

    def _llm_drafts(
        self, user: User, profile, mood: MoodState, memories: list[Memory]  # type: ignore[no-untyped-def]
    ) -> list[Draft]:
        provider = registry.llm()
        if not provider.is_live or not memories:
            return []
        try:
            response = provider.complete(
                system=RECOMMENDATION_SYSTEM,
                messages=[
                    ChatTurn(
                        role="user",
                        content=recommendation_prompt(
                            display_name=profile.display_name or user.full_name,
                            interests=list(profile.interests or []),
                            values=list(profile.values or []),
                            mood_summary=EmotionService.summarise(mood),
                            memories=[memory.content for memory in memories[:20]],
                        ),
                    )
                ],
                max_tokens=900,
                temperature=0.7,
            )
        except Exception as exc:
            logger.warning("LLM recommendation generation failed (%s); rules only.", exc)
            return []

        from app.utils.json_parse import extract_json_list

        drafts: list[Draft] = []
        for item in extract_json_list(response.text)[:5]:
            title = str(item.get("title", "")).strip()
            if not title:
                continue
            try:
                category = RecommendationCategory(str(item.get("category", "wellbeing")))
            except ValueError:
                category = RecommendationCategory.WELLBEING
            drafts.append(
                Draft(
                    title=title,
                    body=str(item.get("body", "")).strip(),
                    category=category,
                    rationale=str(item.get("rationale", "Generated from your recent memories.")),
                    score=float(item.get("score", 0.6)),
                    evidence=[memory.id for memory in memories[:3]],
                )
            )
        return drafts

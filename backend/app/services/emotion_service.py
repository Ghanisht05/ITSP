"""Mood tracking: per-turn readings, rolling state, and the timeline."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.ai.prompts.persona import MoodContext
from app.ai.sentiment.analyzer import EmotionReading, analyze_emotion
from app.models.enums import Emotion
from app.models.memory import MoodEntry
from app.models.user import User
from app.repositories.memory_repository import MoodRepository
from app.utils.time import as_utc

#: How many recent readings the "current mood" is averaged over. One turn is
#: noise; a whole day washes out the thing the twin needs to respond to.
_MOOD_WINDOW = 5

#: Exponential weighting inside the window — the latest turn dominates but does
#: not erase the preceding context.
_MOOD_DECAY = 0.65


@dataclass(slots=True)
class MoodState:
    valence: float
    arousal: float
    dominant_emotion: Emotion
    emotion_scores: dict[str, float]
    trend: str
    sample_size: int

    def to_context(self) -> MoodContext:
        return MoodContext(
            valence=self.valence,
            arousal=self.arousal,
            dominant_emotion=str(self.dominant_emotion),
            trend=self.trend,
        )


class EmotionService:
    def __init__(self, session: Session) -> None:
        self.session = session
        self.moods = MoodRepository(session)

    def analyze(self, text: str) -> EmotionReading:
        return analyze_emotion(text)

    def record(
        self, user: User, reading: EmotionReading, *, source: str = "chat", note: str = ""
    ) -> MoodEntry:
        entry = MoodEntry(
            user_id=user.id,
            valence=reading.valence,
            arousal=reading.arousal,
            dominant_emotion=reading.dominant_emotion,
            emotion_scores=reading.emotion_scores,
            note=note[:500],
            source=source,
        )
        self.moods.add(entry)
        return entry

    def current_state(self, user: User) -> MoodState:
        entries = self.moods.latest(user.id, limit=_MOOD_WINDOW)
        if not entries:
            return MoodState(0.0, 0.0, Emotion.NEUTRAL, {}, "unknown", 0)

        weights = [_MOOD_DECAY**index for index in range(len(entries))]
        total_weight = sum(weights)
        valence = sum(e.valence * w for e, w in zip(entries, weights)) / total_weight
        arousal = sum(e.arousal * w for e, w in zip(entries, weights)) / total_weight

        aggregate: Counter[str] = Counter()
        for entry, weight in zip(entries, weights):
            for emotion, value in (entry.emotion_scores or {}).items():
                aggregate[emotion] += value * weight
        normaliser = sum(aggregate.values()) or 1.0
        scores = {emotion: round(value / normaliser, 4) for emotion, value in aggregate.items()}

        non_neutral = {k: v for k, v in scores.items() if k != str(Emotion.NEUTRAL)}
        dominant = (
            Emotion(max(non_neutral, key=lambda key: non_neutral[key]))
            if non_neutral and max(non_neutral.values()) > 0.22
            else Emotion.NEUTRAL
        )

        return MoodState(
            valence=round(valence, 4),
            arousal=round(arousal, 4),
            dominant_emotion=dominant,
            emotion_scores=scores,
            trend=self._trend(user),
            sample_size=len(entries),
        )

    def timeline(self, user: User, *, days: int = 30) -> tuple[list[MoodEntry], dict[str, float]]:
        entries = self.moods.recent(user.id, days=days)
        counts: Counter[str] = Counter(str(entry.dominant_emotion) for entry in entries)
        total = sum(counts.values()) or 1
        distribution = {
            str(emotion): round(counts.get(str(emotion), 0) / total, 4) for emotion in Emotion
        }
        return entries, distribution

    def _trend(self, user: User) -> str:
        """Compare the last few readings against the ones before them."""
        entries = self.moods.latest(user.id, limit=12)
        if len(entries) < 6:
            return "steady"
        recent = entries[:4]
        earlier = entries[4:]
        delta = (sum(e.valence for e in recent) / len(recent)) - (
            sum(e.valence for e in earlier) / len(earlier)
        )
        if delta > 0.15:
            return "lifting"
        if delta < -0.15:
            return "dipping"
        return "steady"

    @staticmethod
    def summarise(state: MoodState) -> str:
        """One-line mood description used in prompts and the recommender."""
        if state.sample_size == 0:
            return "no readings yet"
        tone = (
            "positive"
            if state.valence > 0.15
            else "negative"
            if state.valence < -0.15
            else "neutral"
        )
        return (
            f"{state.dominant_emotion} / {tone} (valence {state.valence:+.2f}, "
            f"energy {state.arousal:.2f}, trend {state.trend})"
        )

    @staticmethod
    def entry_timestamp(entry: MoodEntry):  # type: ignore[no-untyped-def]
        return as_utc(entry.created_at)

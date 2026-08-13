"""Aggregations for the dashboard."""

from __future__ import annotations

from collections import defaultdict
from datetime import timedelta

from sqlalchemy.orm import Session

from app.models.conversation import Message
from app.models.user import User
from app.repositories.conversation_repository import (
    ConversationRepository,
    MessageRepository,
)
from app.repositories.memory_repository import MemoryRepository
from app.services.emotion_service import EmotionService
from app.services.memory_service import MemoryService
from app.services.personality_service import PersonalityService
from app.utils.text import truncate
from app.utils.time import as_utc, utcnow


class InsightsService:
    def __init__(self, session: Session) -> None:
        self.session = session
        self.memories = MemoryRepository(session)
        self.memory_service = MemoryService(session)
        self.conversations = ConversationRepository(session)
        self.messages = MessageRepository(session)
        self.emotions = EmotionService(session)
        self.personality = PersonalityService(session)

    def dashboard(self, user: User, *, days: int = 30) -> dict:
        profile = self.personality.get_profile(user)
        mood = self.emotions.current_state(user)
        _, distribution = self.emotions.timeline(user, days=days)
        readiness, notes = self.personality.readiness(user)
        _, conversation_count = self.conversations.list_for_user(user.id, limit=1)

        return {
            "display_name": profile.display_name or user.full_name,
            "big_five": profile.big_five,
            "memory_stats": self.memories.stats(user.id),
            "mood": mood,
            "emotion_distribution": distribution,
            "activity": self.activity(user, days=days),
            "conversation_count": conversation_count,
            "message_count": self.messages.count(Message.user_id == user.id),
            "twin_readiness": readiness,
            "readiness_notes": notes,
        }

    def activity(self, user: User, *, days: int = 30) -> list[dict]:
        """Per-day message and memory counts, gap-filled so charts stay honest."""
        since = utcnow() - timedelta(days=days)
        message_counts = self.messages.daily_counts(user.id, days=days)

        memory_counts: dict[str, int] = defaultdict(int)
        for memory in self.memories.recent_since(user.id, since):
            created = as_utc(memory.created_at)
            if created:
                memory_counts[created.date().isoformat()] += 1

        today = utcnow().date()
        series: list[dict] = []
        for offset in range(days, -1, -1):
            day = (today - timedelta(days=offset)).isoformat()
            series.append(
                {
                    "date": day,
                    "messages": int(message_counts.get(day, 0)),
                    "memories": int(memory_counts.get(day, 0)),
                }
            )
        return series

    def memory_graph(self, user: User, *, limit: int = 60) -> dict:
        memories, edges = self.memory_service.similarity_graph(user, limit=limit)
        return {
            "nodes": [
                {
                    "id": str(memory.id),
                    "label": truncate(memory.summary or memory.content, 60),
                    "kind": str(memory.kind),
                    "importance": memory.importance,
                    # 6-18px radius: importance is the only visual weight, so it
                    # has to be legible without a legend.
                    "size": round(6 + memory.importance * 1.2, 2),
                }
                for memory in memories
            ],
            "edges": [
                {"source": str(source), "target": str(target), "weight": round(weight, 4)}
                for source, target, weight in edges
            ],
        }

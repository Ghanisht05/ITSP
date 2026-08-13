"""Long-term memory records and their vector embeddings."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, utcnow
from app.models.enums import Emotion, MemoryKind, MemorySource

if TYPE_CHECKING:
    from app.models.user import User


class Memory(Base, TimestampMixin):
    """One retrievable unit of the twin's long-term memory.

    The embedding is stored inline as a float32 blob. For the scale this project
    targets (10^4–10^5 rows per user) a NumPy matmul over the candidate pool
    beats the operational cost of running a separate vector database, and it
    keeps the whole system in one file you can hand to an examiner. The
    :class:`app.ai.vector_store.base.VectorStore` interface exists so this can be
    swapped for pgvector/FAISS without touching the services.
    """

    __tablename__ = "memories"
    __table_args__ = (
        Index("ix_memories_user_kind", "user_id", "kind"),
        Index("ix_memories_user_created", "user_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )

    kind: Mapped[MemoryKind] = mapped_column(String(16), default=MemoryKind.EPISODIC)
    source: Mapped[MemorySource] = mapped_column(String(16), default=MemorySource.CHAT)
    content: Mapped[str] = mapped_column(Text)
    summary: Mapped[str] = mapped_column(String(300), default="")

    #: 0–10, how much this memory should bias retrieval regardless of relevance.
    importance: Mapped[float] = mapped_column(Float, default=5.0, index=True)
    valence: Mapped[float] = mapped_column(Float, default=0.0)
    dominant_emotion: Mapped[Emotion] = mapped_column(
        String(16), default=Emotion.NEUTRAL
    )

    tags: Mapped[list[str]] = mapped_column(JSON, default=list)
    entities: Mapped[list[str]] = mapped_column(JSON, default=list)
    parent_ids: Mapped[list[int]] = mapped_column(JSON, default=list)
    meta: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    source_message_id: Mapped[int | None] = mapped_column(
        ForeignKey("messages.id", ondelete="SET NULL"), default=None
    )
    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow
    )

    embedding: Mapped[bytes | None] = mapped_column(LargeBinary, default=None)
    embedding_dim: Mapped[int] = mapped_column(Integer, default=0)
    embedding_model: Mapped[str] = mapped_column(String(80), default="")

    access_count: Mapped[int] = mapped_column(Integer, default=0)
    last_accessed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), default=None
    )
    is_archived: Mapped[bool] = mapped_column(Boolean, default=False, index=True)

    user: Mapped["User"] = relationship(back_populates="memories")


class TwinState(Base, TimestampMixin):
    """The twin's *own* affective state — one row per user.

    This is the difference between a mirror and a twin. A mirror reads your mood
    and reflects it back. A twin carries its own state between conversations: it
    is still a bit flat on Tuesday because Monday went badly, it warms up the
    more you talk to it, and it gets restless when you disappear for a week.

    Four quantities, all persisted and all decaying toward a personal baseline:

    ``mood``     -1..1  how good it feels
    ``energy``    0..1  how activated — drives reply length and initiative
    ``rapport``   0..1  how close it feels to you; grows with contact
    ``restlessness`` 0..1 builds with silence, resets on contact
    """

    __tablename__ = "twin_states"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), unique=True, index=True
    )

    mood: Mapped[float] = mapped_column(Float, default=0.0)
    energy: Mapped[float] = mapped_column(Float, default=0.5)
    rapport: Mapped[float] = mapped_column(Float, default=0.25)
    restlessness: Mapped[float] = mapped_column(Float, default=0.0)

    #: Where mood returns to when nothing is happening. Derived from the user's
    #: Big Five, so a high-neuroticism twin settles somewhere lower than a calm one.
    baseline_mood: Mapped[float] = mapped_column(Float, default=0.0)
    baseline_energy: Mapped[float] = mapped_column(Float, default=0.5)

    dominant_feeling: Mapped[Emotion] = mapped_column(String(16), default=Emotion.NEUTRAL)
    #: Short first-person sentence the twin uses to describe its own state.
    feeling_note: Mapped[str] = mapped_column(String(300), default="")

    last_interaction_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), default=None
    )
    interaction_count: Mapped[int] = mapped_column(Integer, default=0)
    meta: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


class MoodEntry(Base, TimestampMixin):
    """A point on the user's emotional timeline.

    One row per analysed user turn (plus manual check-ins), which is what the
    dashboard's mood chart and the prompt's "current mood" line read from.
    """

    __tablename__ = "mood_entries"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    valence: Mapped[float] = mapped_column(Float, default=0.0)
    arousal: Mapped[float] = mapped_column(Float, default=0.0)
    dominant_emotion: Mapped[Emotion] = mapped_column(
        String(16), default=Emotion.NEUTRAL
    )
    emotion_scores: Mapped[dict[str, float]] = mapped_column(JSON, default=dict)
    note: Mapped[str] = mapped_column(String(500), default="")
    source: Mapped[str] = mapped_column(String(32), default="chat")

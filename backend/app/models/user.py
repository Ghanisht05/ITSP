"""User account + personality profile + raw writing samples."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin

if TYPE_CHECKING:
    from app.models.conversation import Conversation
    from app.models.memory import Memory


class User(Base, TimestampMixin):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(120))
    hashed_password: Mapped[str] = mapped_column(String(255))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    onboarded_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), default=None
    )

    profile: Mapped["PersonalityProfile | None"] = relationship(
        back_populates="user", cascade="all, delete-orphan", uselist=False
    )
    writing_samples: Mapped[list["WritingSample"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    conversations: Mapped[list["Conversation"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    memories: Mapped[list["Memory"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<User {self.id} {self.email}>"


class PersonalityProfile(Base, TimestampMixin):
    """The twin's identity model: traits, style fingerprint and values.

    Big Five scores are stored on a 0-100 scale. ``style_metrics`` holds the
    machine-measured fingerprint produced by
    :class:`app.services.personality_service.StyleAnalyzer`; ``style_rules``
    holds the human-readable imperatives derived from it and injected into the
    system prompt.
    """

    __tablename__ = "personality_profiles"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), unique=True, index=True
    )

    display_name: Mapped[str] = mapped_column(String(120), default="")
    bio: Mapped[str] = mapped_column(Text, default="")

    openness: Mapped[float] = mapped_column(Float, default=50.0)
    conscientiousness: Mapped[float] = mapped_column(Float, default=50.0)
    extraversion: Mapped[float] = mapped_column(Float, default=50.0)
    agreeableness: Mapped[float] = mapped_column(Float, default=50.0)
    neuroticism: Mapped[float] = mapped_column(Float, default=50.0)

    style_metrics: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    style_rules: Mapped[list[str]] = mapped_column(JSON, default=list)
    signature_phrases: Mapped[list[str]] = mapped_column(JSON, default=list)
    values: Mapped[list[str]] = mapped_column(JSON, default=list)
    interests: Mapped[list[str]] = mapped_column(JSON, default=list)
    communication_dos: Mapped[list[str]] = mapped_column(JSON, default=list)
    communication_donts: Mapped[list[str]] = mapped_column(JSON, default=list)

    questionnaire_answers: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    sample_word_count: Mapped[int] = mapped_column(Integer, default=0)

    user: Mapped["User"] = relationship(back_populates="profile")

    @property
    def big_five(self) -> dict[str, float]:
        return {
            "openness": self.openness,
            "conscientiousness": self.conscientiousness,
            "extraversion": self.extraversion,
            "agreeableness": self.agreeableness,
            "neuroticism": self.neuroticism,
        }


class WritingSample(Base, TimestampMixin):
    """Raw text the user provided so the twin can learn their voice."""

    __tablename__ = "writing_samples"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    label: Mapped[str] = mapped_column(String(120), default="sample")
    content: Mapped[str] = mapped_column(Text)
    word_count: Mapped[int] = mapped_column(Integer, default=0)

    user: Mapped["User"] = relationship(back_populates="writing_samples")

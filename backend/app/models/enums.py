"""Enumerations shared by the ORM, the schemas and the AI layer."""

from __future__ import annotations

from enum import StrEnum


class MessageRole(StrEnum):
    USER = "user"
    TWIN = "twin"
    SYSTEM = "system"


class MemoryKind(StrEnum):
    """The four memory types the twin distinguishes.

    ``EPISODIC``   — something that happened ("I shipped the parser on Friday").
    ``SEMANTIC``   — a durable fact ("I live in Pune", "my sister is Aditi").
    ``PREFERENCE`` — a like/dislike/habit used for recommendations.
    ``REFLECTION`` — a synthesised insight derived from other memories.
    """

    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PREFERENCE = "preference"
    REFLECTION = "reflection"


class MemorySource(StrEnum):
    CHAT = "chat"
    MANUAL = "manual"
    ONBOARDING = "onboarding"
    IMPORT = "import"
    REFLECTION = "reflection"


class Emotion(StrEnum):
    JOY = "joy"
    SADNESS = "sadness"
    ANGER = "anger"
    FEAR = "fear"
    SURPRISE = "surprise"
    LOVE = "love"
    NEUTRAL = "neutral"


class RecommendationStatus(StrEnum):
    NEW = "new"
    ACCEPTED = "accepted"
    DISMISSED = "dismissed"


class RecommendationCategory(StrEnum):
    WELLBEING = "wellbeing"
    PRODUCTIVITY = "productivity"
    LEARNING = "learning"
    SOCIAL = "social"
    CREATIVE = "creative"
    REFLECTION = "reflection"

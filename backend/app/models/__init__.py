"""ORM entity registry.

Importing this package registers every mapper with the declarative metadata,
which is what `init_db()` and Alembic autogenerate rely on.
"""

from app.models.conversation import Conversation, Message
from app.models.enums import (
    Emotion,
    MemoryKind,
    MemorySource,
    MessageRole,
    RecommendationCategory,
    RecommendationStatus,
)
from app.models.memory import Memory, MoodEntry, TwinState
from app.models.recommendation import Recommendation
from app.models.user import PersonalityProfile, User, WritingSample

__all__ = [
    "Conversation",
    "Emotion",
    "Memory",
    "MemoryKind",
    "MemorySource",
    "Message",
    "MessageRole",
    "MoodEntry",
    "PersonalityProfile",
    "Recommendation",
    "RecommendationCategory",
    "RecommendationStatus",
    "TwinState",
    "User",
    "WritingSample",
]

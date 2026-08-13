"""Conversation and chat-turn contracts."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from app.models.enums import Emotion, MessageRole
from app.schemas.common import ORMModel
from app.schemas.memory import ScoredMemory


class ConversationCreate(BaseModel):
    title: str | None = Field(None, max_length=200)


class ConversationResponse(ORMModel):
    id: int
    title: str
    message_count: int
    last_message_at: datetime | None
    is_archived: bool
    created_at: datetime


class EmotionReadingResponse(BaseModel):
    valence: float
    arousal: float
    dominant_emotion: Emotion
    emotion_scores: dict[str, float]
    intensity: float = 0.0


class MessageResponse(ORMModel):
    id: int
    conversation_id: int
    role: MessageRole
    content: str
    valence: float
    arousal: float
    dominant_emotion: Emotion
    emotion_scores: dict[str, float]
    retrieved_memory_ids: list[int]
    created_at: datetime


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    conversation_id: int | None = None
    #: Return the retrieval trace and prompt stats — used by the "why did it say
    #: that?" panel in the UI.
    include_debug: bool = False


class TwinFeelingResponse(BaseModel):
    """The twin's *own* state — not a reading of the user's mood."""

    mood: float
    energy: float
    rapport: float
    restlessness: float
    dominant_feeling: Emotion
    note: str


class ChatDebug(BaseModel):
    system_prompt: str
    retrieved: list[ScoredMemory]
    provider: str
    model: str
    live: bool
    input_tokens: int
    output_tokens: int
    latency_ms: int
    memories_created: int
    reflection_triggered: bool
    exemplars_used: int = 0
    behaviour_rules_used: int = 0
    #: "personal" | "general" | "blended" — which sources the twin was allowed
    #: to draw on for this turn, and why it was classified that way.
    intent: str = "blended"
    intent_reason: str = ""


class ChatResponse(BaseModel):
    conversation_id: int
    user_message: MessageResponse
    twin_message: MessageResponse
    emotion: EmotionReadingResponse
    twin_feeling: TwinFeelingResponse | None = None
    debug: ChatDebug | None = None

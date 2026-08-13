"""Dashboard / analytics contracts."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel

from app.models.enums import Emotion, RecommendationCategory, RecommendationStatus
from app.schemas.common import ORMModel
from app.schemas.memory import MemoryStats
from app.schemas.personality import BigFive


class MoodPoint(BaseModel):
    at: datetime
    valence: float
    arousal: float
    dominant_emotion: Emotion


class MoodSummary(BaseModel):
    valence: float
    arousal: float
    dominant_emotion: Emotion
    emotion_scores: dict[str, float]
    trend: str
    sample_size: int


class EmotionTimeline(BaseModel):
    points: list[MoodPoint]
    summary: MoodSummary
    distribution: dict[str, float]


class MemoryGraphNode(BaseModel):
    id: str
    label: str
    kind: str
    importance: float
    size: float


class MemoryGraphEdge(BaseModel):
    source: str
    target: str
    weight: float


class MemoryGraph(BaseModel):
    """Memory-to-memory similarity graph rendered by the dashboard."""

    nodes: list[MemoryGraphNode]
    edges: list[MemoryGraphEdge]


class ActivityPoint(BaseModel):
    date: str
    messages: int
    memories: int


class DashboardResponse(BaseModel):
    display_name: str
    big_five: BigFive
    memory_stats: MemoryStats
    mood: MoodSummary
    emotion_distribution: dict[str, float]
    activity: list[ActivityPoint]
    conversation_count: int
    message_count: int
    twin_readiness: float
    readiness_notes: list[str]


class RecommendationResponse(ORMModel):
    id: int
    category: RecommendationCategory
    title: str
    body: str
    rationale: str
    score: float
    status: RecommendationStatus
    evidence_memory_ids: list[int]
    created_at: datetime


class RecommendationStatusUpdate(BaseModel):
    status: RecommendationStatus

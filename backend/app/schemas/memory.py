"""Memory CRUD, search and retrieval-trace contracts."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from app.models.enums import Emotion, MemoryKind, MemorySource
from app.schemas.common import ORMModel


class MemoryCreate(BaseModel):
    content: str = Field(min_length=3, max_length=4000)
    kind: MemoryKind = MemoryKind.SEMANTIC
    importance: float | None = Field(None, ge=0, le=10)
    tags: list[str] = Field(default_factory=list)
    occurred_at: datetime | None = None


class MemoryUpdate(BaseModel):
    content: str | None = Field(None, min_length=3, max_length=4000)
    kind: MemoryKind | None = None
    importance: float | None = Field(None, ge=0, le=10)
    tags: list[str] | None = None
    is_archived: bool | None = None


class MemoryResponse(ORMModel):
    id: int
    kind: MemoryKind
    source: MemorySource
    content: str
    summary: str
    importance: float
    valence: float
    dominant_emotion: Emotion
    tags: list[str]
    entities: list[str]
    parent_ids: list[int]
    access_count: int
    last_accessed_at: datetime | None
    occurred_at: datetime
    created_at: datetime
    is_archived: bool


class ScoredMemory(BaseModel):
    """A memory plus the full breakdown of why it was retrieved.

    Exposing the components (not just the total) is what makes the retrieval
    model teachable — the UI renders this as a bar per signal.
    """

    memory: MemoryResponse
    score: float
    semantic: float
    recency: float
    importance: float
    keyword: float


class MemorySearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    limit: int = Field(8, ge=1, le=50)
    kinds: list[MemoryKind] | None = None


class MemoryStats(BaseModel):
    total: int
    by_kind: dict[str, int]
    archived: int
    avg_importance: float
    top_tags: list[tuple[str, int]]
    top_entities: list[tuple[str, int]]
    newest_at: datetime | None
    oldest_at: datetime | None

"""Memory CRUD, retrieval trace and statistics."""

from __future__ import annotations

from fastapi import APIRouter, Query, status

from app.api.deps import CurrentUser, DbSession
from app.models.enums import MemoryKind
from app.schemas.common import MessageResponse, Page
from app.schemas.memory import (
    MemoryCreate,
    MemoryResponse,
    MemorySearchRequest,
    MemoryStats,
    MemoryUpdate,
    ScoredMemory,
)
from app.services.memory_service import MemoryService
from app.services.reflection_service import ReflectionService

router = APIRouter(prefix="/memories", tags=["memories"])


@router.get("", response_model=Page[MemoryResponse])
def list_memories(
    user: CurrentUser,
    session: DbSession,
    kind: list[MemoryKind] | None = Query(None),
    tag: str | None = None,
    search: str | None = None,
    include_archived: bool = False,
    order: str = Query("recent", pattern="^(recent|oldest|important|accessed)$"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> Page[MemoryResponse]:
    rows, total = MemoryService(session).list_memories(
        user,
        kinds=kind,
        tag=tag,
        search=search,
        include_archived=include_archived,
        order=order,
        limit=limit,
        offset=offset,
    )
    return Page(
        items=[MemoryResponse.model_validate(row) for row in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post("", response_model=MemoryResponse, status_code=status.HTTP_201_CREATED)
def create_memory(
    payload: MemoryCreate, user: CurrentUser, session: DbSession
) -> MemoryResponse:
    memory = MemoryService(session).create_memory(
        user,
        content=payload.content,
        kind=payload.kind,
        importance=payload.importance,
        tags=payload.tags or None,
        occurred_at=payload.occurred_at,
    )
    return MemoryResponse.model_validate(memory)


@router.get("/stats", response_model=MemoryStats)
def memory_stats(user: CurrentUser, session: DbSession) -> MemoryStats:
    return MemoryStats.model_validate(MemoryService(session).stats(user))


@router.post("/search", response_model=list[ScoredMemory])
def search_memories(
    payload: MemorySearchRequest, user: CurrentUser, session: DbSession
) -> list[ScoredMemory]:
    """Run the twin's own retrieval and return the full score breakdown.

    This is the same code path `POST /chat` uses, exposed directly so the
    retrieval model can be inspected and demonstrated.
    """
    results = MemoryService(session).retrieve(
        user, payload.query, limit=payload.limit, kinds=payload.kinds, mark_accessed=False
    )
    return [
        ScoredMemory(
            memory=MemoryResponse.model_validate(item.memory),
            score=item.score,
            semantic=item.semantic,
            recency=item.recency,
            importance=item.importance,
            keyword=item.keyword,
        )
        for item in results
    ]


@router.post("/reflect", response_model=list[MemoryResponse])
def reflect_now(user: CurrentUser, session: DbSession) -> list[MemoryResponse]:
    """Force a consolidation pass instead of waiting for the threshold."""
    insights = ReflectionService(session).reflect(user)
    return [MemoryResponse.model_validate(memory) for memory in insights]


@router.post("/reindex", response_model=MessageResponse)
def reindex(user: CurrentUser, session: DbSession) -> MessageResponse:
    count = MemoryService(session).reindex(user)
    return MessageResponse(detail=f"Re-embedded {count} memories.")


@router.get("/{memory_id}", response_model=MemoryResponse)
def get_memory(memory_id: int, user: CurrentUser, session: DbSession) -> MemoryResponse:
    return MemoryResponse.model_validate(MemoryService(session).get_memory(user, memory_id))


@router.patch("/{memory_id}", response_model=MemoryResponse)
def update_memory(
    memory_id: int, payload: MemoryUpdate, user: CurrentUser, session: DbSession
) -> MemoryResponse:
    memory = MemoryService(session).update_memory(
        user, memory_id, **payload.model_dump(exclude_unset=True)
    )
    return MemoryResponse.model_validate(memory)


@router.delete("/{memory_id}", response_model=MessageResponse)
def delete_memory(memory_id: int, user: CurrentUser, session: DbSession) -> MessageResponse:
    MemoryService(session).delete_memory(user, memory_id)
    return MessageResponse(detail="Memory deleted.")

"""Conversation endpoints — the twin's front door."""

from __future__ import annotations

import json
from collections.abc import Iterator

from fastapi import APIRouter, Query, status
from fastapi.responses import StreamingResponse

from app.api.deps import CurrentUser, DbSession
from app.core.exceptions import DomainError
from app.core.logging import get_logger
from app.schemas.chat import (
    ChatDebug,
    ChatRequest,
    ChatResponse,
    ConversationCreate,
    ConversationResponse,
    EmotionReadingResponse,
    MessageResponse,
    TwinFeelingResponse,
)
from app.schemas.common import MessageResponse as DetailResponse
from app.schemas.common import Page
from app.schemas.memory import MemoryResponse, ScoredMemory
from app.services.twin_service import TwinService

logger = get_logger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("", response_model=ChatResponse)
def send_message(payload: ChatRequest, user: CurrentUser, session: DbSession) -> ChatResponse:
    outcome = TwinService(session).chat(
        user, message=payload.message, conversation_id=payload.conversation_id
    )

    debug = None
    if payload.include_debug:
        debug = ChatDebug(
            system_prompt=outcome.system_prompt,
            retrieved=[
                ScoredMemory(
                    memory=MemoryResponse.model_validate(item.memory),
                    score=item.score,
                    semantic=item.semantic,
                    recency=item.recency,
                    importance=item.importance,
                    keyword=item.keyword,
                )
                for item in outcome.retrieved
            ],
            provider=outcome.provider,
            model=outcome.model,
            live=outcome.live,
            input_tokens=outcome.input_tokens,
            output_tokens=outcome.output_tokens,
            latency_ms=outcome.latency_ms,
            memories_created=outcome.memories_created,
            reflection_triggered=outcome.reflection_triggered,
            exemplars_used=outcome.system_prompt.count('\n- (style only) "'),
            behaviour_rules_used=len(outcome.behaviour_rules),
            intent=outcome.intent,
            intent_reason=outcome.intent_reason,
        )

    feeling = None
    if outcome.twin_feeling is not None:
        feeling = TwinFeelingResponse(
            mood=outcome.twin_feeling.mood,
            energy=outcome.twin_feeling.energy,
            rapport=outcome.twin_feeling.rapport,
            restlessness=outcome.twin_feeling.restlessness,
            dominant_feeling=outcome.twin_feeling.dominant_feeling,
            note=outcome.twin_feeling.note,
        )

    return ChatResponse(
        conversation_id=outcome.conversation.id,
        user_message=MessageResponse.model_validate(outcome.user_message),
        twin_message=MessageResponse.model_validate(outcome.twin_message),
        emotion=EmotionReadingResponse(
            valence=outcome.emotion.valence,
            arousal=outcome.emotion.arousal,
            dominant_emotion=outcome.emotion.dominant_emotion,
            emotion_scores=outcome.emotion.emotion_scores,
            intensity=outcome.emotion.intensity,
        ),
        twin_feeling=feeling,
        debug=debug,
    )


@router.post("/stream")
def stream_message(payload: ChatRequest, user: CurrentUser, session: DbSession) -> StreamingResponse:
    """Server-sent events for a single turn: `start` → `delta`* → `done`.

    Local models generate at roughly reading speed, so progressive delivery is
    the difference between "alive" and "frozen". The turn is committed only
    after generation completes — the request session is committed explicitly
    here because the generator outlives the dependency's normal teardown.
    """

    def events() -> Iterator[str]:
        service = TwinService(session)
        try:
            for event in service.chat_stream(
                user, message=payload.message, conversation_id=payload.conversation_id
            ):
                yield f"data: {json.dumps(event)}\n\n"
            session.commit()
        except DomainError as exc:
            session.rollback()
            yield f"data: {json.dumps({'type': 'error', 'detail': exc.message})}\n\n"
        except Exception:
            session.rollback()
            logger.exception("Streaming chat failed")
            yield f"data: {json.dumps({'type': 'error', 'detail': 'Internal error.'})}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            # Without this, nginx buffers the whole stream and defeats the point.
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/conversations", response_model=Page[ConversationResponse])
def list_conversations(
    user: CurrentUser,
    session: DbSession,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    include_archived: bool = False,
) -> Page[ConversationResponse]:
    rows, total = TwinService(session).list_conversations(
        user, limit=limit, offset=offset, include_archived=include_archived
    )
    return Page(
        items=[ConversationResponse.model_validate(row) for row in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "/conversations", response_model=ConversationResponse, status_code=status.HTTP_201_CREATED
)
def create_conversation(
    payload: ConversationCreate, user: CurrentUser, session: DbSession
) -> ConversationResponse:
    conversation = TwinService(session).create_conversation(user, payload.title)
    return ConversationResponse.model_validate(conversation)


@router.get("/conversations/{conversation_id}/messages", response_model=Page[MessageResponse])
def list_messages(
    conversation_id: int,
    user: CurrentUser,
    session: DbSession,
    limit: int = Query(200, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> Page[MessageResponse]:
    rows, total = TwinService(session).list_messages(
        user, conversation_id, limit=limit, offset=offset
    )
    return Page(
        items=[MessageResponse.model_validate(row) for row in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.delete("/conversations/{conversation_id}", response_model=DetailResponse)
def delete_conversation(
    conversation_id: int, user: CurrentUser, session: DbSession
) -> DetailResponse:
    TwinService(session).delete_conversation(user, conversation_id)
    return DetailResponse(detail="Conversation deleted.")

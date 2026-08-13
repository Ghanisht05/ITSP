"""Dashboard: mood timeline, memory graph, activity, recommendations."""

from __future__ import annotations

from fastapi import APIRouter, Query

from app.api.deps import CurrentUser, DbSession
from app.models.enums import RecommendationStatus
from app.schemas.insights import (
    ActivityPoint,
    DashboardResponse,
    EmotionTimeline,
    MemoryGraph,
    MoodPoint,
    MoodSummary,
    RecommendationResponse,
    RecommendationStatusUpdate,
)
from app.schemas.memory import MemoryStats
from app.schemas.personality import BigFive
from app.services.emotion_service import EmotionService
from app.services.insights_service import InsightsService
from app.services.recommendation_service import RecommendationService

router = APIRouter(prefix="/insights", tags=["insights"])


def _mood_summary(state) -> MoodSummary:  # type: ignore[no-untyped-def]
    return MoodSummary(
        valence=state.valence,
        arousal=state.arousal,
        dominant_emotion=state.dominant_emotion,
        emotion_scores=state.emotion_scores,
        trend=state.trend,
        sample_size=state.sample_size,
    )


@router.get("/dashboard", response_model=DashboardResponse)
def dashboard(
    user: CurrentUser, session: DbSession, days: int = Query(30, ge=1, le=365)
) -> DashboardResponse:
    data = InsightsService(session).dashboard(user, days=days)
    return DashboardResponse(
        display_name=data["display_name"],
        big_five=BigFive(**data["big_five"]),
        memory_stats=MemoryStats.model_validate(data["memory_stats"]),
        mood=_mood_summary(data["mood"]),
        emotion_distribution=data["emotion_distribution"],
        activity=[ActivityPoint(**point) for point in data["activity"]],
        conversation_count=data["conversation_count"],
        message_count=data["message_count"],
        twin_readiness=data["twin_readiness"],
        readiness_notes=data["readiness_notes"],
    )


@router.get("/emotions", response_model=EmotionTimeline)
def emotion_timeline(
    user: CurrentUser, session: DbSession, days: int = Query(30, ge=1, le=365)
) -> EmotionTimeline:
    service = EmotionService(session)
    entries, distribution = service.timeline(user, days=days)
    return EmotionTimeline(
        points=[
            MoodPoint(
                at=entry.created_at,
                valence=entry.valence,
                arousal=entry.arousal,
                dominant_emotion=entry.dominant_emotion,
            )
            for entry in entries
        ],
        summary=_mood_summary(service.current_state(user)),
        distribution=distribution,
    )


@router.get("/memory-graph", response_model=MemoryGraph)
def memory_graph(
    user: CurrentUser, session: DbSession, limit: int = Query(60, ge=5, le=200)
) -> MemoryGraph:
    return MemoryGraph.model_validate(InsightsService(session).memory_graph(user, limit=limit))


@router.get("/recommendations", response_model=list[RecommendationResponse])
def list_recommendations(
    user: CurrentUser,
    session: DbSession,
    status: RecommendationStatus | None = None,
    limit: int = Query(20, ge=1, le=50),
) -> list[RecommendationResponse]:
    service = RecommendationService(session)
    rows = service.list_for_user(user, status=status, limit=limit)
    if not rows and status in (None, RecommendationStatus.NEW):
        # First visit: generate rather than showing an empty panel.
        rows = service.generate(user)
    return [RecommendationResponse.model_validate(row) for row in rows]


@router.post("/recommendations/generate", response_model=list[RecommendationResponse])
def generate_recommendations(
    user: CurrentUser, session: DbSession, limit: int = Query(6, ge=1, le=20)
) -> list[RecommendationResponse]:
    rows = RecommendationService(session).generate(user, limit=limit)
    return [RecommendationResponse.model_validate(row) for row in rows]


@router.patch("/recommendations/{recommendation_id}", response_model=RecommendationResponse)
def update_recommendation(
    recommendation_id: int,
    payload: RecommendationStatusUpdate,
    user: CurrentUser,
    session: DbSession,
) -> RecommendationResponse:
    row = RecommendationService(session).set_status(user, recommendation_id, payload.status)
    return RecommendationResponse.model_validate(row)

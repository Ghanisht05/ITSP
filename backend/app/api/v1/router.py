"""v1 API aggregation."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1.routers import auth, chat, health, insights, memories, personality

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(auth.router)
api_router.include_router(personality.router)
api_router.include_router(chat.router)
api_router.include_router(memories.router)
api_router.include_router(insights.router)

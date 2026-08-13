"""Liveness and provider-configuration reporting."""

from __future__ import annotations

from fastapi import APIRouter
from sqlalchemy import text

from app.ai import registry
from app.api.deps import DbSession
from app.core.config import get_settings

router = APIRouter(tags=["system"])


@router.get("/health")
def health(session: DbSession) -> dict:
    settings = get_settings()
    try:
        session.execute(text("SELECT 1"))
        database_ok = True
    except Exception:  # pragma: no cover - only on a broken DB
        database_ok = False

    return {
        "status": "ok" if database_ok else "degraded",
        "app": settings.app_name,
        "environment": settings.environment,
        "database": "ok" if database_ok else "unreachable",
        "providers": registry.describe(),
    }

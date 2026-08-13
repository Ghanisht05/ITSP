"""Recommendation persistence."""

from __future__ import annotations

from datetime import timedelta

from sqlalchemy import select

from app.models.enums import RecommendationStatus
from app.models.recommendation import Recommendation
from app.repositories.base import BaseRepository
from app.utils.time import utcnow


class RecommendationRepository(BaseRepository[Recommendation]):
    model = Recommendation

    def get_owned(self, recommendation_id: int, user_id: int) -> Recommendation | None:
        row = self.session.get(Recommendation, recommendation_id)
        return row if row and row.user_id == user_id else None

    def list_for_user(
        self,
        user_id: int,
        *,
        status: RecommendationStatus | None = None,
        limit: int = 20,
    ) -> list[Recommendation]:
        stmt = select(Recommendation).where(Recommendation.user_id == user_id)
        if status is not None:
            stmt = stmt.where(Recommendation.status == str(status))
        return list(
            self.session.execute(
                stmt.order_by(Recommendation.score.desc(), Recommendation.id.desc()).limit(limit)
            ).scalars()
        )

    def clear_stale(self, user_id: int, *, older_than_hours: int = 24) -> int:
        """Drop untouched suggestions before regenerating.

        Accepted/dismissed rows survive — they are the feedback signal the
        engine uses to stop repeating itself.
        """
        cutoff = utcnow() - timedelta(hours=older_than_hours)
        rows = list(
            self.session.execute(
                select(Recommendation).where(
                    Recommendation.user_id == user_id,
                    Recommendation.status == str(RecommendationStatus.NEW),
                    Recommendation.created_at < cutoff,
                )
            ).scalars()
        )
        for row in rows:
            self.session.delete(row)
        self.session.flush()
        return len(rows)

    def recent_titles(self, user_id: int, limit: int = 40) -> set[str]:
        rows = self.session.execute(
            select(Recommendation.title)
            .where(Recommendation.user_id == user_id)
            .order_by(Recommendation.id.desc())
            .limit(limit)
        ).scalars()
        return {title.strip().lower() for title in rows}

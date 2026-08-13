"""Memory and mood persistence."""

from __future__ import annotations

from datetime import datetime, timedelta

from sqlalchemy import Select, String, cast, func, or_, select

from app.models.enums import MemoryKind
from app.models.memory import Memory, MoodEntry
from app.repositories.base import BaseRepository
from app.utils.time import utcnow


class MemoryRepository(BaseRepository[Memory]):
    model = Memory

    def get_owned(self, memory_id: int, user_id: int) -> Memory | None:
        memory = self.session.get(Memory, memory_id)
        return memory if memory and memory.user_id == user_id else None

    def _base(self, user_id: int, *, include_archived: bool = False) -> Select:
        stmt = select(Memory).where(Memory.user_id == user_id)
        if not include_archived:
            stmt = stmt.where(Memory.is_archived.is_(False))
        return stmt

    def list_for_user(
        self,
        user_id: int,
        *,
        kinds: list[MemoryKind] | None = None,
        tag: str | None = None,
        search: str | None = None,
        include_archived: bool = False,
        limit: int = 50,
        offset: int = 0,
        order: str = "recent",
    ) -> tuple[list[Memory], int]:
        stmt = self._base(user_id, include_archived=include_archived)
        if kinds:
            stmt = stmt.where(Memory.kind.in_([str(kind) for kind in kinds]))
        if search:
            pattern = f"%{search.strip()}%"
            stmt = stmt.where(or_(Memory.content.ilike(pattern), Memory.summary.ilike(pattern)))
        if tag:
            # JSON array membership without depending on a backend JSON operator:
            # the tag list is small and always serialised as ["a","b"], so a LIKE
            # against the raw text is exact enough and portable.
            stmt = stmt.where(
                func.lower(cast(Memory.tags, String)).like(f'%"{tag.lower().strip()}"%')
            )

        total = int(
            self.session.execute(
                select(func.count()).select_from(stmt.subquery())
            ).scalar_one()
        )

        ordering = {
            "recent": Memory.created_at.desc(),
            "oldest": Memory.created_at.asc(),
            "important": Memory.importance.desc(),
            "accessed": Memory.access_count.desc(),
        }.get(order, Memory.created_at.desc())

        rows = list(
            self.session.execute(
                stmt.order_by(ordering, Memory.id.desc()).limit(limit).offset(offset)
            ).scalars()
        )
        return rows, total

    def count_for_user(self, user_id: int, *, include_archived: bool = False) -> int:
        conditions = [Memory.user_id == user_id]
        if not include_archived:
            conditions.append(Memory.is_archived.is_(False))
        return self.count(*conditions)

    def get_many(self, user_id: int, memory_ids: list[int]) -> list[Memory]:
        if not memory_ids:
            return []
        return list(
            self.session.execute(
                select(Memory).where(Memory.user_id == user_id, Memory.id.in_(memory_ids))
            ).scalars()
        )

    def candidates(
        self,
        user_id: int,
        *,
        limit: int,
        kinds: list[MemoryKind] | None = None,
    ) -> list[Memory]:
        """Recent + important memories used as the lexical/recency candidate pool.

        Vector search covers semantic relevance; this pool guarantees that very
        recent and very important memories are always *considered*, even when
        their embedding happens to sit far from the query.
        """
        stmt = self._base(user_id)
        if kinds:
            stmt = stmt.where(Memory.kind.in_([str(kind) for kind in kinds]))
        return list(
            self.session.execute(
                stmt.order_by(Memory.importance.desc(), Memory.created_at.desc()).limit(limit)
            ).scalars()
        )

    def recent_since(self, user_id: int, since: datetime) -> list[Memory]:
        return list(
            self.session.execute(
                self._base(user_id)
                .where(Memory.created_at >= since)
                .order_by(Memory.created_at.desc())
            ).scalars()
        )

    def last_reflection_at(self, user_id: int) -> datetime | None:
        return self.session.execute(
            select(func.max(Memory.created_at)).where(
                Memory.user_id == user_id, Memory.kind == str(MemoryKind.REFLECTION)
            )
        ).scalar_one_or_none()

    def since_last_reflection(self, user_id: int, limit: int = 200) -> list[Memory]:
        """Raw memories accumulated since the last reflection pass.

        Using the previous reflection's timestamp as the watermark keeps this
        portable — no JSON operators, no extra bookkeeping column that could
        drift out of sync with the rows it describes.
        """
        stmt = self._base(user_id).where(Memory.kind != str(MemoryKind.REFLECTION))
        watermark = self.last_reflection_at(user_id)
        if watermark is not None:
            stmt = stmt.where(Memory.created_at > watermark)
        return list(
            self.session.execute(
                stmt.order_by(Memory.created_at.desc()).limit(limit)
            ).scalars()
        )

    def stats(self, user_id: int) -> dict:
        rows = list(self.session.execute(self._base(user_id, include_archived=True)).scalars())
        active = [memory for memory in rows if not memory.is_archived]
        by_kind: dict[str, int] = {}
        tag_counts: dict[str, int] = {}
        entity_counts: dict[str, int] = {}
        for memory in active:
            by_kind[str(memory.kind)] = by_kind.get(str(memory.kind), 0) + 1
            for tag in memory.tags or []:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
            for entity in memory.entities or []:
                entity_counts[entity] = entity_counts.get(entity, 0) + 1

        timestamps = sorted(memory.created_at for memory in active) if active else []
        return {
            "total": len(active),
            "by_kind": by_kind,
            "archived": len(rows) - len(active),
            "avg_importance": (
                sum(memory.importance for memory in active) / len(active) if active else 0.0
            ),
            "top_tags": sorted(tag_counts.items(), key=lambda item: -item[1])[:12],
            "top_entities": sorted(entity_counts.items(), key=lambda item: -item[1])[:12],
            "newest_at": timestamps[-1] if timestamps else None,
            "oldest_at": timestamps[0] if timestamps else None,
        }


class MoodRepository(BaseRepository[MoodEntry]):
    model = MoodEntry

    def recent(self, user_id: int, *, days: int = 30, limit: int = 500) -> list[MoodEntry]:
        since = utcnow() - timedelta(days=days)
        return list(
            self.session.execute(
                select(MoodEntry)
                .where(MoodEntry.user_id == user_id, MoodEntry.created_at >= since)
                .order_by(MoodEntry.created_at.asc())
                .limit(limit)
            ).scalars()
        )

    def latest(self, user_id: int, limit: int = 5) -> list[MoodEntry]:
        return list(
            self.session.execute(
                select(MoodEntry)
                .where(MoodEntry.user_id == user_id)
                .order_by(MoodEntry.created_at.desc())
                .limit(limit)
            ).scalars()
        )

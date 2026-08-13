"""Conversation and message persistence."""

from __future__ import annotations

from datetime import datetime, timedelta

from sqlalchemy import func, select

from app.models.conversation import Conversation, Message
from app.models.enums import MessageRole
from app.repositories.base import BaseRepository
from app.utils.time import utcnow


class ConversationRepository(BaseRepository[Conversation]):
    model = Conversation

    def get_owned(self, conversation_id: int, user_id: int) -> Conversation | None:
        conversation = self.session.get(Conversation, conversation_id)
        return conversation if conversation and conversation.user_id == user_id else None

    def list_for_user(
        self, user_id: int, *, limit: int = 50, offset: int = 0, include_archived: bool = False
    ) -> tuple[list[Conversation], int]:
        stmt = select(Conversation).where(Conversation.user_id == user_id)
        if not include_archived:
            stmt = stmt.where(Conversation.is_archived.is_(False))
        total = int(
            self.session.execute(select(func.count()).select_from(stmt.subquery())).scalar_one()
        )
        rows = list(
            self.session.execute(
                stmt.order_by(
                    func.coalesce(Conversation.last_message_at, Conversation.created_at).desc()
                )
                .limit(limit)
                .offset(offset)
            ).scalars()
        )
        return rows, total

    def latest_for_user(self, user_id: int) -> Conversation | None:
        rows, _ = self.list_for_user(user_id, limit=1)
        return rows[0] if rows else None


class MessageRepository(BaseRepository[Message]):
    model = Message

    def list_for_conversation(
        self, conversation_id: int, *, limit: int = 200, offset: int = 0
    ) -> tuple[list[Message], int]:
        stmt = select(Message).where(Message.conversation_id == conversation_id)
        total = int(
            self.session.execute(select(func.count()).select_from(stmt.subquery())).scalar_one()
        )
        rows = list(
            self.session.execute(
                stmt.order_by(Message.id.asc()).limit(limit).offset(offset)
            ).scalars()
        )
        return rows, total

    def recent_turns(self, conversation_id: int, limit: int) -> list[Message]:
        """The last `limit` turns, oldest-first — the verbatim prompt window."""
        rows = list(
            self.session.execute(
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(Message.id.desc())
                .limit(limit)
            ).scalars()
        )
        return list(reversed(rows))

    def user_messages_since(self, user_id: int, since: datetime) -> list[Message]:
        return list(
            self.session.execute(
                select(Message)
                .where(
                    Message.user_id == user_id,
                    Message.role == str(MessageRole.USER),
                    Message.created_at >= since,
                )
                .order_by(Message.created_at.asc())
            ).scalars()
        )

    def daily_counts(self, user_id: int, days: int = 30) -> dict[str, int]:
        since = utcnow() - timedelta(days=days)
        rows = self.session.execute(
            select(func.date(Message.created_at), func.count())
            .where(Message.user_id == user_id, Message.created_at >= since)
            .group_by(func.date(Message.created_at))
        ).all()
        return {str(day): int(count) for day, count in rows}

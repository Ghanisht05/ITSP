"""Reflection triggering and the security primitives."""

from __future__ import annotations

import time

from sqlalchemy.orm import Session

from app.core.security import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from app.models.enums import MemoryKind
from app.models.user import User
from app.services.memory_service import MemoryService
from app.services.reflection_service import ReflectionService


class TestPasswordHashing:
    def test_roundtrip(self):
        encoded = hash_password("correct horse battery staple")
        assert verify_password("correct horse battery staple", encoded)
        assert not verify_password("wrong password", encoded)

    def test_salted_hashes_differ(self):
        assert hash_password("same") != hash_password("same")

    def test_malformed_hash_is_rejected_not_raised(self):
        assert verify_password("x", "not-a-real-hash") is False


class TestTokens:
    def test_roundtrip(self):
        payload = decode_access_token(create_access_token(42))
        assert payload is not None
        assert payload["sub"] == "42"

    def test_tampered_token_is_rejected(self):
        token = create_access_token(1)
        assert decode_access_token(token[:-2] + "xy") is None

    def test_expired_token_is_rejected(self):
        from datetime import timedelta

        token = create_access_token(1, expires_delta=timedelta(seconds=-1))
        time.sleep(0.01)
        assert decode_access_token(token) is None


class TestReflection:
    def _fill(self, session: Session, user: User, count: int) -> None:
        service = MemoryService(session)
        for index in range(count):
            service.create_memory(
                user,
                content=f"I spent another evening working on the parser, session {index}.",
                importance=8.0,
                tags=["parser", "work", "evening"],
            )

    def test_small_batches_do_not_trigger(self, session: Session, user: User):
        self._fill(session, user, 3)
        assert ReflectionService(session).maybe_reflect(user).triggered is False

    def test_threshold_triggers_and_writes_insights(self, session: Session, user: User):
        # conftest sets REFLECTION_MIN_MEMORIES=6
        self._fill(session, user, 10)
        result = ReflectionService(session).maybe_reflect(user)
        assert result.triggered
        assert result.insights
        insight = result.insights[0]
        assert insight.kind == MemoryKind.REFLECTION
        assert insight.parent_ids

    def test_watermark_prevents_immediate_re_reflection(self, session: Session, user: User):
        self._fill(session, user, 10)
        service = ReflectionService(session)
        assert service.maybe_reflect(user).triggered
        assert service.maybe_reflect(user).triggered is False

    def test_insights_are_retrievable_like_any_memory(self, session: Session, user: User):
        self._fill(session, user, 10)
        ReflectionService(session).maybe_reflect(user)
        results = MemoryService(session).retrieve(user, "parser work evenings", limit=10)
        assert any(item.memory.kind == MemoryKind.REFLECTION for item in results)

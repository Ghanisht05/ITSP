"""Embeddings, vector store, JSON recovery and the offline LLM stand-in."""

from __future__ import annotations

import numpy as np
from sqlalchemy.orm import Session

from app.ai.embeddings.hashing import HashingEmbeddingProvider
from app.ai.llm.base import ChatTurn
from app.ai.llm.mock import MockLLMProvider
from app.ai.prompts.persona import MemoryContext, MoodContext, PersonaContext, build_system_prompt
from app.ai import registry
from app.models.user import User
from app.services.memory_service import MemoryService
from app.utils.json_parse import extract_json_list


class TestHashingEmbeddings:
    provider = HashingEmbeddingProvider(256)

    def test_output_is_normalised(self):
        vector = self.provider.embed("the quick brown fox")
        assert vector.shape == (256,)
        assert abs(float(np.linalg.norm(vector)) - 1.0) < 1e-5

    def test_deterministic(self):
        assert np.allclose(self.provider.embed("hello world"), self.provider.embed("hello world"))

    def test_similar_text_scores_higher_than_unrelated(self):
        anchor = self.provider.embed("I went trekking in the mountains last weekend")
        near = self.provider.embed("Last weekend I was trekking up in the mountains")
        far = self.provider.embed("The compiler emitted a segmentation fault")
        assert float(anchor @ near) > float(anchor @ far)

    def test_empty_input_is_safe(self):
        assert self.provider.embed("").shape == (256,)
        assert self.provider.embed_batch([]).shape == (0, 256)


class TestVectorStore:
    def test_search_is_scoped_and_ranked(self, session: Session, user: User):
        service = MemoryService(session)
        target = service.create_memory(user, content="The keystore password is in my head only.")
        service.create_memory(user, content="I like walking in the rain.")
        session.flush()

        hits = registry.vectors().search(
            user_id=user.id,
            query_vector=registry.embeddings().embed("keystore password"),
            limit=2,
            session=session,
        )
        assert hits
        assert hits[0].memory_id == target.id
        assert -1.0 <= hits[0].similarity <= 1.0

    def test_unknown_user_returns_nothing(self, session: Session, user: User):
        MemoryService(session).create_memory(user, content="Something private.")
        session.flush()
        assert (
            registry.vectors().search(
                user_id=user.id + 999,
                query_vector=registry.embeddings().embed("something"),
                limit=5,
                session=session,
            )
            == []
        )


class TestMockProvider:
    provider = MockLLMProvider()

    def _prompt(self, valence: float) -> str:
        return build_system_prompt(
            PersonaContext(
                display_name="Sam",
                style_rules=["Never use emoji."],
                memories=[MemoryContext("I adopted a cat called Miso.", "episodic", "2w ago", 7.0, 0.8)],
                mood=MoodContext(valence, 0.6, "sadness" if valence < 0 else "joy"),
            )
        )

    def test_declares_itself_offline(self):
        assert self.provider.is_live is False

    def test_reply_grounds_in_the_retrieved_memory(self):
        response = self.provider.complete(
            system=self._prompt(0.5),
            messages=[ChatTurn(role="user", content="What have I been up to?")],
        )
        assert "Miso" in response.text

    def test_reply_tracks_mood_polarity(self):
        negative = self.provider.complete(
            system=self._prompt(-0.6), messages=[ChatTurn(role="user", content="rough day")]
        ).text
        positive = self.provider.complete(
            system=self._prompt(0.6), messages=[ChatTurn(role="user", content="rough day")]
        ).text
        assert negative != positive

    def test_style_rule_suppresses_emoji(self):
        assert "🙂" not in self.provider.complete(
            system=self._prompt(0.4), messages=[ChatTurn(role="user", content="hi")]
        ).text


class TestJsonRecovery:
    def test_plain_array(self):
        assert extract_json_list('[{"a": 1}]') == [{"a": 1}]

    def test_fenced_block(self):
        assert extract_json_list('```json\n[{"a": 1}]\n```') == [{"a": 1}]

    def test_array_wrapped_in_prose(self):
        assert extract_json_list('Sure! Here you go:\n[{"a": 1}]\nHope that helps.') == [{"a": 1}]

    def test_brackets_inside_strings_do_not_break_balancing(self):
        assert extract_json_list('[{"a": "closing ] bracket"}]') == [{"a": "closing ] bracket"}]

    def test_garbage_returns_empty(self):
        assert extract_json_list("no json at all here") == []

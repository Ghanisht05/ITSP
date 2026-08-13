"""Memory writing, scoring and the hybrid retrieval model."""

from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy.orm import Session

from app.models.enums import MemoryKind
from app.models.user import User
from app.services.memory_service import ImportanceScorer, MemoryService
from app.utils.time import utcnow


@pytest.fixture
def memories(session: Session) -> MemoryService:
    return MemoryService(session)


def test_created_memory_is_embedded_and_scored(memories: MemoryService, user: User):
    memory = memories.create_memory(user, content="I live in Pune with two friends.")
    assert memory.embedding is not None
    assert memory.embedding_dim > 0
    assert 1.0 <= memory.importance <= 10.0
    assert memory.summary


def test_retrieval_finds_the_relevant_memory(memories: MemoryService, user: User):
    memories.create_memory(user, content="My sister Aditi studies design in Bangalore.")
    memories.create_memory(user, content="I deployed the payment service on Tuesday.")
    memories.create_memory(user, content="Cold brew is the only coffee I actually like.")

    results = memories.retrieve(user, "tell me about Aditi", limit=3)
    assert results
    assert "Aditi" in results[0].memory.content


def test_keyword_term_rescues_exact_proper_nouns(memories: MemoryService, user: User):
    """A rare name must be retrievable even when the embedding is uninformative."""
    memories.create_memory(user, content="The project codename is Mnemosyne.")
    for index in range(10):
        memories.create_memory(user, content=f"Unrelated filler memory number {index}.")

    results = memories.retrieve(user, "Mnemosyne", limit=3)
    assert results[0].keyword > 0
    assert "Mnemosyne" in results[0].memory.content


def test_importance_biases_retrieval(memories: MemoryService, user: User):
    low = memories.create_memory(
        user, content="I had a sandwich for lunch today.", importance=1.0
    )
    high = memories.create_memory(
        user, content="I had a serious conversation about my future today.", importance=10.0
    )
    results = memories.retrieve(user, "today", limit=5)
    ranking = [item.memory.id for item in results]
    assert ranking.index(high.id) < ranking.index(low.id)


def test_recency_decays(memories: MemoryService, session: Session, user: User):
    old = memories.create_memory(user, content="I visited the coast last year.", importance=5.0)
    old.created_at = utcnow() - timedelta(days=365)
    session.flush()
    new = memories.create_memory(user, content="I visited the coast this weekend.", importance=5.0)

    results = {item.memory.id: item for item in memories.retrieve(user, "coast visit", limit=5)}
    assert results[new.id].recency > results[old.id].recency


def test_score_components_are_exposed(memories: MemoryService, user: User):
    memories.create_memory(user, content="I run every morning before work.")
    item = memories.retrieve(user, "morning run", limit=1)[0]
    for component in (item.semantic, item.recency, item.importance, item.keyword):
        assert 0.0 <= component <= 1.0
    assert item.score > 0


def test_retrieval_is_scoped_to_the_owner(memories: MemoryService, session: Session, user: User):
    from app.services.auth_service import AuthService

    other = AuthService(session).register(
        email="other@example.com", full_name="Other", password="password123"
    )
    memories.create_memory(user, content="My passport number is in the drawer.")
    assert memories.retrieve(other, "passport") == []


def test_duplicate_extraction_is_suppressed(memories: MemoryService, user: User):
    text = "I have been learning to play the guitar since January."
    memories.create_memory(user, content=text)
    created = memories.extract_from_turn(
        user, user_message=text, twin_reply="Nice, how is it going?"
    )
    assert created == []


def test_heuristic_extraction_keeps_declarative_first_person(
    memories: MemoryService, user: User
):
    created = memories.extract_from_turn(
        user,
        user_message="I finally submitted my thesis draft today. Did you see the news?",
        twin_reply="That's a relief.",
    )
    assert created
    assert all("?" not in memory.content for memory in created)
    assert any("thesis" in memory.content.lower() for memory in created)


def test_questions_are_never_stored_as_memories(memories: MemoryService, user: User):
    """A question is not a fact about the user.

    Regression: `sentences()` used to strip the terminator, so the `endswith("?")`
    guard never fired and "What should I do about it?" was learned as a memory.
    """
    created = memories.extract_from_turn(
        user,
        user_message="What should I do about the deadline? How do other people manage it?",
        twin_reply="Hard to say.",
    )
    assert created == []


def test_questions_without_a_question_mark_are_also_rejected(
    memories: MemoryService, user: User
):
    created = memories.extract_from_turn(
        user,
        user_message="what should i do about my thesis supervisor",
        twin_reply="Tricky one.",
    )
    assert created == []


def test_requests_to_the_twin_are_not_memories(memories: MemoryService, user: User):
    """Regression: "Tell me what you remember about Aditi." was stored as a
    memory and then retrieved as if it were a fact about the user."""
    for prompt in (
        "Tell me what you remember about Aditi.",
        "Remind me what I said about the deadline.",
        "Give me one honest sentence about how I have been lately.",
    ):
        assert memories.extract_from_turn(
            user, user_message=prompt, twin_reply="Sure."
        ) == [], prompt


def test_twin_inventions_never_become_memories(memories: MemoryService, user: User):
    """Regression: the twin's hallucinated details were stored as fact.

    Observed with llama3.2:3b — asked "do you remember the internship?", it
    invented an interview story, and the extractor promoted that invention into
    long-term memory, where it was retrieved as truth on every later turn.
    Hallucination has to stop at the reply; it must never compound into memory.
    """
    created = memories.extract_from_turn(
        user,
        user_message="Do you remember what happened with the internship?",
        twin_reply=(
            "I was so sure I'd gotten it that day, but afterwards found out they'd "
            "been in touch with all the candidates. It feels like a waste of time now."
        ),
    )
    assert created == []


def test_ungrounded_extractions_are_dropped(memories: MemoryService, user: User):
    """A memory must trace back to the user's own words."""
    assert memories._is_grounded("I adopted a cat called Miso.", "I adopted a cat called Miso") is True
    assert memories._is_grounded("I flew to Berlin for a conference.", "how are you today") is False


def test_paraphrased_extractions_survive_the_grounding_check(memories: MemoryService, user: User):
    """The guard must not reject legitimate rewriting."""
    assert (
        memories._is_grounded(
            "I submitted my thesis draft today.",
            "ok so i finally submitted the thesis draft today, huge relief",
        )
        is True
    )


def test_imperatives_about_the_user_are_still_kept(memories: MemoryService, user: User):
    """The filter targets requests aimed at the twin, not every imperative."""
    created = memories.extract_from_turn(
        user,
        user_message="I told my manager I need two more days on the migration.",
        twin_reply="Good call.",
    )
    assert created


def test_importance_cannot_outrank_an_exact_match(memories: MemoryService, user: User):
    """Signals are min-max normalised so weights mean relative influence.

    Regression: raw cosine (~0.13) against raw importance (~0.85) let a
    high-importance irrelevant memory beat the exact match.
    """
    target = memories.create_memory(
        user, content="My sister Aditi studies design in Bangalore.", importance=4.0
    )
    memories.create_memory(
        user, content="I got the biggest news of my life last week.", importance=10.0
    )
    memories.create_memory(user, content="I reorganised my desk drawers.", importance=9.5)

    results = memories.retrieve(user, "tell me about Aditi", limit=3)
    assert results[0].memory.id == target.id


def test_marking_access_updates_counters(memories: MemoryService, user: User):
    memory = memories.create_memory(user, content="I keep my notes in a paper notebook.")
    memories.retrieve(user, "notebook", limit=1)
    assert memory.access_count == 1
    assert memory.last_accessed_at is not None


class TestImportanceScorer:
    scorer = ImportanceScorer()

    def test_life_events_outrank_trivia(self):
        trivia = self.scorer.score("I had coffee this morning.")
        event = self.scorer.score("My grandmother died on Tuesday and the funeral is Friday.")
        assert event > trivia + 2

    def test_reflections_get_a_durability_bonus(self):
        text = "I avoid finishing things once the interesting part is over."
        assert self.scorer.score(text, kind=MemoryKind.REFLECTION) > self.scorer.score(
            text, kind=MemoryKind.EPISODIC
        )

    def test_scores_stay_in_range(self):
        for text in ("hi", "x" * 500, "I WON THE AWARD!!! 🎉🎉🎉"):
            assert 1.0 <= self.scorer.score(text) <= 10.0

"""Intent classification and the intent-aware prompt contract.

The twin used to be memory-locked: told to ground everything in retrieved
memories and to say "I don't remember" otherwise. Correct for "what happened
with the internship?", useless for "how do I fix a circular import?". These
tests pin the three-way split that makes both work.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.ai.prompts import sections
from app.ai.prompts.persona import MemoryContext, PersonaContext, build_system_prompt
from app.services.intent_service import Intent, classify

API = "/api/v1"


class TestClassification:
    @pytest.mark.parametrize(
        "message",
        [
            "Do you remember what happened with the internship?",
            "What did I say about the thesis last week?",
            "when did i move to pune",
            "tell me about my sister",
            "how are you feeling today?",
        ],
    )
    def test_personal(self, message: str):
        assert classify(message).intent is Intent.PERSONAL

    @pytest.mark.parametrize(
        "message",
        [
            "What is a circular import in Python?",
            "how do I reverse a linked list",
            "explain gradient descent",
            "who was Ada Lovelace",
            "what's the difference between a list and a tuple",
            "help me debug this SQL query",
        ],
    )
    def test_general(self, message: str):
        assert classify(message).intent is Intent.GENERAL

    @pytest.mark.parametrize(
        "message",
        [
            "Should I take the internship or finish the paper?",
            "what would you do about my supervisor",
            "any advice on the deadline?",
            "do you think i should quit",
        ],
    )
    def test_blended(self, message: str):
        assert classify(message).intent is Intent.BLENDED

    def test_recall_beats_a_technical_topic(self):
        """'Do you remember' is never a request for world knowledge."""
        assert classify("do you remember that python bug I had?").intent is Intent.PERSONAL

    def test_would_you_reach_for_is_not_advice(self):
        """Regression: bare 'would you' routed a general question to blended.

        "when would you reach for a hash map?" is asking about hash maps, not
        for advice about their life -- but it was classified BLENDED and given
        6 autobiographical memories it did not need.
        """
        result = classify("What actually is a hash map, and when would you reach for one?")
        assert result.intent is Intent.GENERAL

    def test_real_advice_forms_still_blend(self):
        for message in ("would you quit the job?", "what would you do about it?", "should i stay"):
            assert classify(message).intent is Intent.BLENDED

    def test_empty_message_is_safe(self):
        assert classify("").intent is Intent.PERSONAL

    def test_memory_budget_scales_with_need(self):
        personal = classify("do you remember the internship").memory_budget
        general = classify("what is a hash map").memory_budget
        blended = classify("should i take the job").memory_budget
        assert personal > blended > general


class TestSourceRules:
    def _prompt(self, intent: str, with_memories: bool = True) -> str:
        return build_system_prompt(
            PersonaContext(
                display_name="Arjun",
                big_five={"openness": 85.0, "conscientiousness": 20.0},
                interests=["Python", "trekking"],
                expertise=["Python", "trekking"],
                intent=intent,
                memories=(
                    [MemoryContext("I got rejected from an internship.", "episodic", "1mo ago", 8.0, 0.9)]
                    if with_memories
                    else []
                ),
            )
        )

    #: The closing memory caveat, in whatever wording it currently carries.
    CLOSED_WORLD = "everything you remember here"

    def test_personal_forbids_invention(self):
        prompt = self._prompt("personal")
        assert "NEVER invent a specific detail" in prompt
        assert self.CLOSED_WORLD in prompt

    def test_general_permits_world_knowledge(self):
        prompt = self._prompt("general")
        assert "using everything you know about the world" in prompt
        # The closed-world caveat must NOT be present, or the twin stonewalls.
        assert self.CLOSED_WORLD not in prompt
        assert "Background only" in prompt

    def test_general_still_forbids_invented_anecdotes(self):
        assert "never invent a personal anecdote" in self._prompt("general").lower()

    def test_blended_allows_both(self):
        prompt = self._prompt("blended")
        assert "this needs both" in prompt.lower()
        assert "never refuse a question merely because" in prompt.lower()

    def test_worldview_section_appears(self):
        prompt = self._prompt("general")
        assert sections.WORLDVIEW in prompt
        # openness 85 -> the high band
        assert "analogies" in prompt
        assert "Python" in prompt

    def test_no_memories_on_general_is_not_a_problem(self):
        prompt = self._prompt("general", with_memories=False)
        assert "not a memory question" in prompt
        assert "Do not invent a shared history" not in prompt

    def test_no_memories_on_personal_still_warns(self):
        assert "Do not invent a shared history" in self._prompt("personal", with_memories=False)


class TestIntentOverApi:
    def test_general_question_is_reported_as_general(self, auth_client: TestClient):
        body = auth_client.post(
            f"{API}/chat",
            json={"message": "What is a hash map and when would I use one?", "include_debug": True},
        ).json()
        assert body["debug"]["intent"] == "general"
        assert "using everything you know about the world" in body["debug"]["system_prompt"]

    def test_personal_question_is_reported_as_personal(self, auth_client: TestClient):
        auth_client.post(f"{API}/memories", json={"content": "I moved to Pune in 2023."})
        body = auth_client.post(
            f"{API}/chat",
            json={"message": "Do you remember when I moved?", "include_debug": True},
        ).json()
        assert body["debug"]["intent"] == "personal"
        assert "NEVER invent a specific detail" in body["debug"]["system_prompt"]

    def test_general_questions_retrieve_fewer_memories(self, auth_client: TestClient):
        for index in range(12):
            auth_client.post(f"{API}/memories", json={"content": f"I worked on project {index} in Pune."})

        general = auth_client.post(
            f"{API}/chat", json={"message": "what is a binary search tree", "include_debug": True}
        ).json()["debug"]
        personal = auth_client.post(
            f"{API}/chat", json={"message": "do you remember what I worked on in Pune?", "include_debug": True}
        ).json()["debug"]

        assert len(general["retrieved"]) <= len(personal["retrieved"])

"""Guards on the latency-critical paths.

Local generation is ~50-300x slower per token than a hosted API, so anything
that spends an extra call, or pads the prompt, is worth pinning down with a
test. These caught a real 2x: every turn was running a second full generation
for memory extraction on top of the reply.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.ai import registry
from app.ai.llm.base import ChatTurn, LLMProvider, LLMResponse
from app.ai.prompts.persona import MemoryContext, PersonaContext, build_system_prompt

API = "/api/v1"


class CountingProvider(LLMProvider):
    """Live provider that records how many generations it is asked for."""

    name = "counting"

    def __init__(self, local: bool) -> None:
        self.calls = 0
        self._local = local

    @property
    def is_local(self) -> bool:
        return self._local

    def complete(self, **kwargs):  # type: ignore[no-untyped-def]
        self.calls += 1
        return LLMResponse(text="sure, that tracks.", model="counting", provider=self.name)


@pytest.fixture
def counting_local():
    provider = CountingProvider(local=True)
    registry.set_overrides(llm=provider)
    yield provider
    registry.clear_overrides()


@pytest.fixture
def counting_hosted():
    provider = CountingProvider(local=False)
    registry.set_overrides(llm=provider)
    yield provider
    registry.clear_overrides()


class TestAuxiliaryCallSuppression:
    def test_local_model_does_one_generation_per_turn(
        self, auth_client: TestClient, counting_local: CountingProvider
    ):
        """Regression: a turn cost two generations — reply *and* extraction.

        On a local model that roughly doubled time-to-reply, for a quality gain
        the user only ever sees in the memory list.
        """
        auth_client.post(f"{API}/chat", json={"message": "I shipped the parser today."})
        assert counting_local.calls == 1

    def test_hosted_model_still_gets_the_richer_path(
        self, auth_client: TestClient, counting_hosted: CountingProvider
    ):
        """Where generation is cheap, spend the call — extraction is better with it."""
        auth_client.post(f"{API}/chat", json={"message": "I shipped the parser today."})
        assert counting_hosted.calls > 1

    def test_memories_are_still_extracted_without_the_llm(
        self, auth_client: TestClient, counting_local: CountingProvider
    ):
        """Suppressing the call must not silently stop the twin learning."""
        before = auth_client.get(f"{API}/memories").json()["total"]
        auth_client.post(
            f"{API}/chat",
            json={"message": "I finally submitted my thesis draft today after months."},
        )
        after = auth_client.get(f"{API}/memories").json()["total"]
        assert after > before

    def test_never_mode_suppresses_even_on_hosted(self, counting_hosted: CountingProvider):
        from app.core.config import get_settings

        settings = get_settings()
        original = settings.llm_auxiliary_tasks
        settings.llm_auxiliary_tasks = "never"
        try:
            assert registry.use_llm_for_auxiliary() is False
        finally:
            settings.llm_auxiliary_tasks = original


class TestPromptSize:
    def _prompt(self, **kwargs) -> str:  # type: ignore[no-untyped-def]
        return build_system_prompt(PersonaContext(display_name="Arjun", **kwargs))

    def test_memory_lines_are_truncated(self):
        prompt = self._prompt(
            memories=[MemoryContext("x" * 600, "episodic", "1d ago", 7.0, 0.9)]
        )
        assert "x" * 600 not in prompt
        assert len(prompt) < 3000

    def test_style_rules_are_capped(self):
        prompt = self._prompt(style_rules=[f"rule number {i}" for i in range(30)])
        assert "rule number 7" in prompt
        assert "rule number 20" not in prompt

    def test_behaviour_rules_are_capped(self):
        prompt = self._prompt(behaviour_rules=[f"habit {i}" for i in range(20)])
        assert "habit 4" in prompt
        assert "habit 12" not in prompt

    def test_a_full_persona_stays_within_budget(self):
        """A realistic worst case must still fit a small local context window."""
        prompt = self._prompt(
            bio="A student in Pune who builds things at night." * 3,
            big_five={"openness": 85.0, "neuroticism": 80.0, "extraversion": 20.0},
            style_rules=[f"style rule {i} about how they write" for i in range(12)],
            behaviour_rules=[f"behaviour rule {i} measured from chat" for i in range(10)],
            exemplars=["a sentence they actually wrote once" for _ in range(2)],
            interests=["machine learning", "trekking", "guitar"],
            expertise=["machine learning", "trekking", "guitar"],
            memories=[
                MemoryContext("A memory about their life. " * 8, "episodic", "2d ago", 8.0, 0.8)
                for _ in range(8)
            ],
        )
        # ~4 chars per token, and the default num_ctx is 2048.
        assert len(prompt) < 6000, f"prompt is {len(prompt)} chars"


class TestPromptBudget:
    """The prompt must never silently overflow the model's context window.

    Regression: with num_ctx=2048 the real prompt measured 6086 chars (~1740
    tokens) plus history plus a 220-token reply budget. Ollama truncates an
    over-long prompt with no error, typically taking the RULES section with it —
    producing a reply that ignores every instruction for no visible reason.
    """

    def _ctx(self, memory_count: int) -> PersonaContext:
        return PersonaContext(
            display_name="Arjun",
            bio="A student in Pune who builds things at night. " * 4,
            big_five={"openness": 85.0, "neuroticism": 80.0, "extraversion": 20.0},
            style_rules=[f"style rule {i} describing how they write" for i in range(12)],
            behaviour_rules=[f"behaviour rule {i} from their chat" for i in range(10)],
            exemplars=["a real sentence of theirs, reasonably long" for _ in range(2)],
            interests=["machine learning", "trekking", "guitar"],
            expertise=["machine learning", "trekking", "guitar"],
            memories=[
                MemoryContext(f"Memory {i}. " + "detail " * 30, "episodic", "2d ago", 8.0, 0.9)
                for i in range(memory_count)
            ],
        )

    def test_oversized_prompt_is_trimmed_to_fit(self):
        from app.ai.prompts.persona import estimate_tokens, fit_to_budget

        prompt, dropped = fit_to_budget(self._ctx(20), max_prompt_tokens=900)
        assert dropped > 0
        assert estimate_tokens(prompt) <= 900

    def test_a_fitting_prompt_is_left_alone(self):
        from app.ai.prompts.persona import fit_to_budget

        _, dropped = fit_to_budget(self._ctx(2), max_prompt_tokens=4000)
        assert dropped == 0

    def test_trimming_drops_the_lowest_ranked_first(self):
        """Memories arrive ranked; the weakest must be the ones sacrificed."""
        from app.ai.prompts.persona import fit_to_budget

        ctx = self._ctx(20)
        top = ctx.memories[0].content
        prompt, dropped = fit_to_budget(ctx, max_prompt_tokens=900)
        assert dropped > 0
        assert top[:20] in prompt

    def test_identity_and_rules_always_survive(self):
        """Even at an absurd budget, the parts that keep it grounded remain."""
        from app.ai.prompts.persona import fit_to_budget

        prompt, _ = fit_to_budget(self._ctx(20), max_prompt_tokens=100)
        assert "## RULES" in prompt
        assert "Arjun" in prompt

    def test_estimate_is_conservative(self):
        """Over-estimating trims a memory too many; under-estimating loses text."""
        from app.ai.prompts.persona import estimate_tokens

        text = "word " * 400  # ~400 real tokens
        assert estimate_tokens(text) >= 400


class TestOllamaPayload:
    def test_payload_pins_threads_and_keep_alive(self):
        from app.ai.llm.ollama_provider import OllamaLLMProvider

        provider = OllamaLLMProvider.__new__(OllamaLLMProvider)
        provider._model = "llama3.2:3b"
        provider._context_tokens = 2048
        provider._threads = 6
        provider._keep_alive = "30m"

        payload = provider._payload(
            "system", [ChatTurn(role="user", content="hi")], 220, 0.85, None, stream=False
        )
        assert payload["options"]["num_thread"] == 6
        assert payload["options"]["num_ctx"] == 2048
        assert payload["options"]["num_predict"] == 220
        assert payload["keep_alive"] == "30m"

    def test_physical_core_detection_is_sane(self):
        from app.ai.llm.ollama_provider import OllamaLLMProvider

        assert OllamaLLMProvider._physical_cores() >= 1

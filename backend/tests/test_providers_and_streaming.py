"""Provider resolution, the Ollama adapters, streaming and lexicon datasets."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.ai.llm.base import ChatTurn, LLMProvider, LLMResponse
from app.ai.llm.mock import MockLLMProvider
from app.ai.llm.ollama_provider import OllamaLLMProvider, _matches, probe
from app.ai.sentiment import datasets

API = "/api/v1"


class TestOllamaHelpers:
    def test_probe_on_a_dead_host_returns_empty(self):
        """Detection must never raise — it runs during provider resolution."""
        assert probe("http://127.0.0.1:1", timeout=0.2) == []

    def test_tag_resolution_matches_suffixed_models(self):
        available = ["llama3.1:8b", "nomic-embed-text:latest"]
        assert _matches(available, "llama3.1") == "llama3.1:8b"
        assert _matches(available, "nomic-embed-text") == "nomic-embed-text:latest"
        assert _matches(available, "llama3.1:8b") == "llama3.1:8b"
        assert _matches(available, "mistral") is None

    def test_version_bumps_do_not_strand_the_user(self):
        """Regression: pulling llama3.2 while configured for llama3.1 fell all
        the way through to the offline mock, because no prefix in PREFERRED
        matched and there was no last-resort pick."""
        assert OllamaLLMProvider._best_available(["llama3.2:3b"]) == "llama3.2:3b"

    def test_unknown_but_usable_models_are_accepted(self):
        assert OllamaLLMProvider._best_available(["some-new-model:7b"]) == "some-new-model:7b"

    def test_embedding_models_are_never_chosen_for_chat(self):
        available = ["nomic-embed-text:latest", "bge-m3:latest"]
        assert OllamaLLMProvider._best_available(available) is None

    def test_chat_model_wins_over_embedding_model(self):
        available = ["nomic-embed-text:latest", "qwen2.5:3b"]
        assert OllamaLLMProvider._best_available(available) == "qwen2.5:3b"


class TestStreamingContract:
    def test_default_stream_wraps_complete(self):
        """Every provider is streamable, even ones with no native support."""
        provider = MockLLMProvider()
        assert provider.supports_streaming is False
        chunks = list(
            provider.stream(system="s", messages=[ChatTurn(role="user", content="hi")])
        )
        assert len(chunks) == 1
        assert chunks[0]

    def test_native_streaming_is_advertised(self):
        class Streamer(LLMProvider):
            name = "streamer"

            def complete(self, **kwargs):  # type: ignore[no-untyped-def]
                return LLMResponse(text="whole", model="m", provider=self.name)

            def stream(self, **kwargs):  # type: ignore[no-untyped-def]
                yield "a"
                yield "b"

        assert Streamer().supports_streaming is True


class TestLexiconDatasets:
    def test_missing_directory_is_a_silent_no_op(self, tmp_path: Path):
        assert datasets.load_all(tmp_path / "nope") == {}

    def test_nrc_vad_is_parsed_and_rescaled(self, tmp_path: Path):
        path = tmp_path / "nrc-vad.tsv"
        path.write_text("joyful\t0.95\t0.80\t0.7\nbland\t0.52\t0.30\t0.5\n", encoding="utf-8")
        entries = datasets.load_nrc_vad(path)
        assert "joyful" in entries
        _, valence, arousal = entries["joyful"]
        assert 0.85 < valence <= 1.0  # [0,1] rescaled to [-1,1]
        assert 0.0 <= arousal <= 1.0
        # near-neutral words are dropped rather than diluting the mean
        assert "bland" not in entries

    def test_vader_is_parsed_and_rescaled(self, tmp_path: Path):
        path = tmp_path / "vader_lexicon.txt"
        path.write_text("terrible\t-2.6\t0.8\t[-3,-2]\nmeh\t-0.1\t0.3\t[0]\n", encoding="utf-8")
        entries = datasets.load_vader(path)
        assert entries["terrible"][1] < -0.5
        assert "meh" not in entries

    def test_curated_entries_win_over_dataset_values(self, tmp_path: Path, monkeypatch):
        """Domain tuning must survive a merge with general-purpose norms."""
        from app.ai.sentiment import analyzer
        from app.ai.sentiment.lexicon import EMOTION_LEXICON

        path = tmp_path / "nrc-vad.tsv"
        # "deadline" is curated as mildly negative/high-arousal; a general norm
        # would call it neutral-positive.
        path.write_text("deadline\t0.90\t0.20\t0.5\nquokka\t0.95\t0.60\t0.5\n", encoding="utf-8")

        monkeypatch.setattr(datasets, "LEXICON_DIR", tmp_path)
        monkeypatch.setitem(datasets.KNOWN_FILES, "nrc-vad.tsv", "nrc_vad")
        analyzer._effective_lexicon.cache_clear()
        try:
            merged = analyzer._effective_lexicon()
            assert merged["deadline"] == EMOTION_LEXICON["deadline"]
            assert "quokka" in merged  # dataset still extends coverage
        finally:
            analyzer._effective_lexicon.cache_clear()


class TestHealthReporting:
    def test_health_reports_the_extended_provider_fields(self, client: TestClient):
        providers = client.get(f"{API}/health").json()["providers"]
        for key in (
            "llm_provider",
            "llm_live",
            "llm_model",
            "llm_streaming",
            "llm_local",
            "embedding_provider",
            "embedding_semantic",
        ):
            assert key in providers


class TestStreamEndpoint:
    def test_stream_emits_start_delta_and_done(self, auth_client: TestClient):
        auth_client.post(f"{API}/memories", json={"content": "I love trekking in the hills."})

        with auth_client.stream(
            "POST", f"{API}/chat/stream", json={"message": "I'm feeling low today."}
        ) as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            body = "".join(response.iter_text())

        assert '"type": "start"' in body
        assert '"type": "delta"' in body
        assert '"type": "done"' in body
        assert '"twin_feeling"' in body

    def test_streamed_turn_is_persisted(self, auth_client: TestClient):
        with auth_client.stream(
            "POST", f"{API}/chat/stream", json={"message": "Remember that I bake sourdough."}
        ) as response:
            list(response.iter_text())

        conversations = auth_client.get(f"{API}/chat/conversations").json()
        assert conversations["total"] == 1
        conversation_id = conversations["items"][0]["id"]
        messages = auth_client.get(f"{API}/chat/conversations/{conversation_id}/messages").json()
        assert messages["total"] == 2
        assert messages["items"][1]["role"] == "twin"
        assert messages["items"][1]["content"]

    def test_stream_requires_auth(self, client: TestClient):
        assert client.post(f"{API}/chat/stream", json={"message": "hi"}).status_code == 401


class TestTwinFeelingInChatResponse:
    def test_chat_returns_the_twins_own_state(self, auth_client: TestClient):
        body = auth_client.post(
            f"{API}/chat", json={"message": "I'm having a rough week.", "include_debug": True}
        ).json()

        feeling = body["twin_feeling"]
        assert feeling is not None
        assert -1 <= feeling["mood"] <= 1
        assert 0 <= feeling["energy"] <= 1
        assert feeling["note"]
        assert "## HOW *YOU* FEEL RIGHT NOW" in body["debug"]["system_prompt"]

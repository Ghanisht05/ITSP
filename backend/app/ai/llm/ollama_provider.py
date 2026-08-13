"""Ollama provider — a real LLM, running locally, for free.

This is the recommended way to run the twin. Ollama exposes an OpenAI-shaped
chat API on `localhost:11434` with no key, no quota and no data leaving the
machine — which matters more than usual here, because the corpus is somebody's
personal memories.

    ollama serve
    ollama pull llama3.1:8b        # or qwen2.5:7b, mistral, phi4…
    ollama pull nomic-embed-text   # real semantic embeddings

Set `LLM_PROVIDER=ollama` in `.env`, or leave it on `auto` and it is detected.
"""

from __future__ import annotations

import json
from collections.abc import Iterator

import httpx

from app.ai.llm.base import ChatTurn, LLMProvider, LLMResponse
from app.core.exceptions import ProviderError
from app.core.logging import get_logger

logger = get_logger(__name__)

DEFAULT_HOST = "http://localhost:11434"


def probe(host: str = DEFAULT_HOST, timeout: float = 1.5) -> list[str]:
    """Return the locally installed model tags, or [] if Ollama is not up.

    Deliberately short-timeout and exception-free: this runs during provider
    resolution, and a machine without Ollama must not pay a startup penalty.
    """
    try:
        response = httpx.get(f"{host.rstrip('/')}/api/tags", timeout=timeout)
        response.raise_for_status()
        return [model["name"] for model in response.json().get("models", [])]
    except Exception:
        return []


def _matches(available: list[str], wanted: str) -> str | None:
    """Resolve `llama3.1` against `llama3.1:8b` — tags are usually suffixed."""
    if wanted in available:
        return wanted
    base = wanted.split(":")[0]
    for tag in available:
        if tag == base or tag.startswith(f"{base}:"):
            return tag
    return None


class OllamaLLMProvider(LLMProvider):
    name = "ollama"

    #: Tried in order when the configured model is not installed. Ordered by
    #: instruction-following quality at a size that fits ordinary hardware.
    PREFERRED = (
        "llama3.2",
        "llama3.1",
        "qwen2.5",
        "qwen3",
        "mistral",
        "gemma3",
        "gemma2",
        "phi4",
        "phi3.5",
        "phi3",
        "llama3",
    )

    #: Embedding-only models must never be selected as a chat model — they have
    #: no chat endpoint and would fail on every turn.
    _EMBEDDING_ONLY = ("embed", "bge-", "e5-", "gte-")

    def __init__(
        self,
        model: str = "llama3.2",
        host: str = DEFAULT_HOST,
        timeout: float = 600.0,
        context_tokens: int = 2048,
        threads: int | None = None,
        keep_alive: str = "30m",
    ) -> None:
        self._host = host.rstrip("/")
        self._timeout = timeout
        #: KV-cache size. On a RAM-constrained machine this is the difference
        #: between running in memory and swapping to disk, which costs an order
        #: of magnitude more than any other setting here.
        self._context_tokens = context_tokens
        self._threads = threads or self._physical_cores()
        self._keep_alive = keep_alive

        available = probe(self._host)
        if not available:
            raise ProviderError(
                f"Ollama is not reachable at {self._host}. Start it with `ollama serve`."
            )

        resolved = _matches(available, model)
        if resolved is None:
            resolved = self._best_available(available)
            if resolved:
                logger.warning(
                    "Ollama model %r not installed; using %r instead. "
                    "Pull the one you want with `ollama pull %s`.",
                    model,
                    resolved,
                    model,
                )
        if resolved is None:
            raise ProviderError(
                f"Ollama is running but has no usable chat model installed "
                f"(found: {', '.join(available) or 'none'}). Run `ollama pull llama3.2:3b`."
            )
        self._model = resolved

    @staticmethod
    def _physical_cores() -> int:
        """Best-effort physical core count, falling back to half the logical count.

        `os.cpu_count()` reports logical CPUs; using all of them for a
        memory-bound workload makes it slower, not faster.
        """
        import os

        logical = os.cpu_count() or 4
        try:  # pragma: no cover - platform dependent
            import psutil  # type: ignore[import-not-found]

            physical = psutil.cpu_count(logical=False)
            if physical:
                return int(physical)
        except Exception:
            pass
        return max(1, logical // 2)

    @classmethod
    def _best_available(cls, available: list[str]) -> str | None:
        """Pick a usable chat model when the configured one is absent.

        Falling back to `PREFERRED` alone is not enough: model families version
        their names ("llama3.2" does not match a "llama3.1" prefix), so a user
        who pulls a perfectly good model the list has not heard of would be told
        they have none and silently dropped to the offline mock. Anything that
        is not an embedding model is better than that.
        """
        for candidate in cls.PREFERRED:
            match = _matches(available, candidate)
            if match:
                return match
        for tag in available:
            if not any(marker in tag.lower() for marker in cls._EMBEDDING_ONLY):
                return tag
        return None

    @property
    def model(self) -> str:
        return self._model

    @property
    def is_local(self) -> bool:
        return True

    def complete(
        self,
        *,
        system: str,
        messages: list[ChatTurn],
        max_tokens: int = 800,
        temperature: float = 0.8,
        stop_sequences: list[str] | None = None,
    ) -> LLMResponse:
        data = self._post(
            self._payload(system, messages, max_tokens, temperature, stop_sequences, stream=False)
        )
        return LLMResponse(
            text=(data.get("message", {}).get("content") or "").strip(),
            model=data.get("model", self._model),
            provider=self.name,
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            meta={"done_reason": data.get("done_reason"), "local": True},
        )

    def stream(
        self,
        *,
        system: str,
        messages: list[ChatTurn],
        max_tokens: int = 800,
        temperature: float = 0.8,
        stop_sequences: list[str] | None = None,
    ) -> Iterator[str]:
        """Yield content deltas.

        Local models are slow enough that streaming is not a nicety — waiting
        20 seconds for a wall of text feels broken in a way that the same text
        arriving progressively does not.
        """
        payload = self._payload(
            system, messages, max_tokens, temperature, stop_sequences, stream=True
        )
        try:
            with httpx.stream(
                "POST", f"{self._host}/api/chat", json=payload, timeout=self._timeout
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    piece = chunk.get("message", {}).get("content")
                    if piece:
                        yield piece
                    if chunk.get("done"):
                        break
        except httpx.HTTPError as exc:
            raise ProviderError(f"Ollama streaming failed: {exc}") from exc

    # -- internals -----------------------------------------------------------
    def _payload(
        self,
        system: str,
        messages: list[ChatTurn],
        max_tokens: int,
        temperature: float,
        stop_sequences: list[str] | None,
        *,
        stream: bool,
    ) -> dict:
        options: dict = {
            "temperature": temperature,
            "num_predict": max_tokens,
            "num_ctx": self._context_tokens,
            # Physical cores, not logical. Token generation is memory-bandwidth
            # bound, so the second thread on each core contends for the same
            # cache rather than adding throughput — on a 6C/12T part the default
            # 12 threads is measurably slower than 6.
            "num_thread": self._threads,
        }
        if stop_sequences:
            options["stop"] = stop_sequences
        return {
            "model": self._model,
            "stream": stream,
            "options": options,
            # Keep the model resident between turns. A reload on a swapping
            # machine costs tens of seconds, and paying it because the user
            # paused to think is the worst possible time to pay it.
            "keep_alive": self._keep_alive,
            "messages": [{"role": "system", "content": system}]
            + [{"role": turn.role, "content": turn.content} for turn in messages],
        }

    def _post(self, payload: dict) -> dict:
        try:
            response = httpx.post(
                f"{self._host}/api/chat", json=payload, timeout=self._timeout
            )
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            logger.error("Ollama error %s: %s", exc.response.status_code, exc.response.text[:300])
            raise ProviderError(f"Ollama returned {exc.response.status_code}.") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"Could not reach Ollama at {self._host}: {exc}") from exc

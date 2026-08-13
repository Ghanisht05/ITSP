"""LLM provider contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Literal

Role = Literal["user", "assistant"]


@dataclass(slots=True)
class ChatTurn:
    role: Role
    content: str


@dataclass(slots=True)
class LLMResponse:
    text: str
    model: str
    provider: str
    input_tokens: int = 0
    output_tokens: int = 0
    meta: dict = field(default_factory=dict)


class LLMProvider(ABC):
    """Text generation, normalised across vendors.

    The service layer only ever sees ``system`` + a list of :class:`ChatTurn`;
    every vendor quirk (Anthropic's top-level ``system``, OpenAI's system
    message) is confined to the implementation.
    """

    name: str = "base"

    @abstractmethod
    def complete(
        self,
        *,
        system: str,
        messages: list[ChatTurn],
        max_tokens: int = 800,
        temperature: float = 0.8,
        stop_sequences: list[str] | None = None,
    ) -> LLMResponse: ...

    @property
    def is_live(self) -> bool:
        """False for offline stand-ins — surfaced in `/api/v1/health`."""
        return True

    @property
    def is_local(self) -> bool:
        """True when generation runs on this machine's CPU/GPU.

        Local generation is 50-300x slower per token than a hosted API, which
        changes what is worth spending a call on. Auxiliary work (memory
        extraction, reflection, conversation titles) has a heuristic fallback
        that costs microseconds; on a local model those calls can easily double
        the wall-clock time of a turn, so the services skip them.
        """
        return False

    @property
    def supports_streaming(self) -> bool:
        return type(self).stream is not LLMProvider.stream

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

        The default emits the completed text as a single chunk, so every caller
        can use the streaming path regardless of what the provider supports —
        non-streaming providers simply produce one large delta.
        """
        yield self.complete(
            system=system,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stop_sequences=stop_sequences,
        ).text

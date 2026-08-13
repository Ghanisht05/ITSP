"""Anthropic Messages API provider.

Talks to the REST endpoint through httpx rather than the SDK: one fewer
dependency, and the request shape stays visible in the source, which matters for
a project whose whole point is showing how the pieces fit.
"""

from __future__ import annotations

import httpx

from app.ai.llm.base import ChatTurn, LLMProvider, LLMResponse
from app.core.exceptions import ProviderError
from app.core.logging import get_logger

logger = get_logger(__name__)

_API_URL = "https://api.anthropic.com/v1/messages"
_API_VERSION = "2023-06-01"


class AnthropicLLMProvider(LLMProvider):
    name = "anthropic"

    def __init__(
        self,
        api_key: str | None,
        model: str = "claude-sonnet-5",
        timeout: float = 60.0,
    ) -> None:
        if not api_key:
            raise ProviderError(
                "LLM_PROVIDER=anthropic requires ANTHROPIC_API_KEY in backend/.env."
            )
        self._api_key = api_key
        self._model = model
        self._timeout = timeout

    def complete(
        self,
        *,
        system: str,
        messages: list[ChatTurn],
        max_tokens: int = 800,
        temperature: float = 0.8,
        stop_sequences: list[str] | None = None,
    ) -> LLMResponse:
        payload: dict = {
            "model": self._model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "system": system,
            "messages": [{"role": turn.role, "content": turn.content} for turn in messages],
        }
        if stop_sequences:
            payload["stop_sequences"] = stop_sequences

        try:
            response = httpx.post(
                _API_URL,
                headers={
                    "x-api-key": self._api_key,
                    "anthropic-version": _API_VERSION,
                    "content-type": "application/json",
                },
                json=payload,
                timeout=self._timeout,
            )
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:400]
            logger.error("Anthropic API error %s: %s", exc.response.status_code, detail)
            raise ProviderError(f"Anthropic API returned {exc.response.status_code}.") from exc
        except httpx.HTTPError as exc:
            logger.error("Anthropic request failed: %s", exc)
            raise ProviderError("Could not reach the Anthropic API.") from exc

        text = "".join(
            block.get("text", "") for block in data.get("content", []) if block.get("type") == "text"
        ).strip()
        usage = data.get("usage", {})
        return LLMResponse(
            text=text,
            model=data.get("model", self._model),
            provider=self.name,
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            meta={"stop_reason": data.get("stop_reason")},
        )

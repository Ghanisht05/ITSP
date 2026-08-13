"""OpenAI Chat Completions provider (kept for provider parity)."""

from __future__ import annotations

import httpx

from app.ai.llm.base import ChatTurn, LLMProvider, LLMResponse
from app.core.exceptions import ProviderError
from app.core.logging import get_logger

logger = get_logger(__name__)

_API_URL = "https://api.openai.com/v1/chat/completions"


class OpenAILLMProvider(LLMProvider):
    name = "openai"

    def __init__(self, api_key: str | None, model: str = "gpt-4o-mini", timeout: float = 60.0) -> None:
        if not api_key:
            raise ProviderError("LLM_PROVIDER=openai requires OPENAI_API_KEY in backend/.env.")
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
            "messages": [{"role": "system", "content": system}]
            + [{"role": turn.role, "content": turn.content} for turn in messages],
        }
        if stop_sequences:
            payload["stop"] = stop_sequences

        try:
            response = httpx.post(
                _API_URL,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json=payload,
                timeout=self._timeout,
            )
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as exc:
            logger.error("OpenAI API error %s: %s", exc.response.status_code, exc.response.text[:400])
            raise ProviderError(f"OpenAI API returned {exc.response.status_code}.") from exc
        except httpx.HTTPError as exc:
            raise ProviderError("Could not reach the OpenAI API.") from exc

        choice = (data.get("choices") or [{}])[0]
        usage = data.get("usage", {})
        return LLMResponse(
            text=(choice.get("message", {}).get("content") or "").strip(),
            model=data.get("model", self._model),
            provider=self.name,
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            meta={"finish_reason": choice.get("finish_reason")},
        )

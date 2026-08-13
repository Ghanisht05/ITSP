"""Deterministic offline stand-in for a hosted LLM.

Why this exists: every other part of the pipeline — retrieval scoring, style
extraction, emotion tracking, reflection triggers — is real logic that can be
demonstrated and graded without a paid API key. Only the final text generation
needs a model. This provider fills that slot by *reading the composed system
prompt back* and assembling a reply from the same signals a real model would
condition on: the retrieved memories, the detected mood, and the measured style
rules.

The result is obviously not a language model. It is, however, a faithful probe:
if the twin's reply here does not mention the right memory or match the right
mood, the bug is upstream in the pipeline, not in the model.
"""

from __future__ import annotations

import hashlib
import re

from app.ai.llm.base import ChatTurn, LLMProvider, LLMResponse
from app.ai.prompts import sections
from app.utils.text import truncate

_MEMORY_LINE = re.compile(r"^- \((?P<kind>\w+), (?P<age>[^,]+), importance [^)]*\)\s*(?P<body>.+)$")

_OPENERS_NEGATIVE = (
    "Yeah, that one sits heavy.",
    "Okay — that's a lot to be carrying.",
    "I hear it. That's the tired kind of hard.",
)
_OPENERS_POSITIVE = (
    "Okay, that's genuinely good.",
    "Ha — yes. That tracks.",
    "Love that.",
)
_OPENERS_NEUTRAL = (
    "Right, so —",
    "Let me think about that properly.",
    "Okay.",
)
_CLOSERS_NEGATIVE = (
    "What would make the next hour lighter?",
    "Do you want to talk it through, or just park it for tonight?",
    "You don't have to solve it today.",
)
_CLOSERS_POSITIVE = (
    "What's the next bit look like?",
    "Tell me more.",
    "Keep that going.",
)
_CLOSERS_NEUTRAL = (
    "What's your read on it?",
    "Where do you want to take it?",
    "Say more?",
)


def _section(prompt: str, heading: str) -> str:
    start = prompt.find(heading)
    if start == -1:
        return ""
    start += len(heading)
    end = prompt.find("\n## ", start)
    return prompt[start : end if end != -1 else len(prompt)].strip()


def _pick(options: tuple[str, ...], seed: str) -> str:
    digest = hashlib.blake2b(seed.encode("utf-8"), digest_size=4).digest()
    return options[int.from_bytes(digest, "big") % len(options)]


class MockLLMProvider(LLMProvider):
    name = "mock"

    @property
    def is_live(self) -> bool:
        return False

    def complete(
        self,
        *,
        system: str,
        messages: list[ChatTurn],
        max_tokens: int = 800,
        temperature: float = 0.8,
        stop_sequences: list[str] | None = None,
    ) -> LLMResponse:
        last_user = next(
            (turn.content for turn in reversed(messages) if turn.role == "user"), ""
        )
        text = self._compose(system, last_user)
        return LLMResponse(
            text=text,
            model="mock-twin-v1",
            provider=self.name,
            input_tokens=len(system.split()) + sum(len(m.content.split()) for m in messages),
            output_tokens=len(text.split()),
            meta={"offline": True},
        )

    # -- composition ---------------------------------------------------------
    def _compose(self, system: str, last_user: str) -> str:
        valence = self._valence(system)
        memories = self._memories(system)
        seed = last_user or system[:64]

        if valence < -0.15:
            opener, closer = _pick(_OPENERS_NEGATIVE, seed), _pick(_CLOSERS_NEGATIVE, seed)
        elif valence > 0.15:
            opener, closer = _pick(_OPENERS_POSITIVE, seed), _pick(_CLOSERS_POSITIVE, seed)
        else:
            opener, closer = _pick(_OPENERS_NEUTRAL, seed), _pick(_CLOSERS_NEUTRAL, seed)

        body: list[str] = [opener]
        if last_user:
            body.append(f"On “{truncate(last_user, 90)}” — I've got thoughts.")
        if memories:
            recalled = memories[0]
            body.append(f"It reminds me of when {truncate(recalled['body'], 140)} ({recalled['age']}).")
            if len(memories) > 1:
                body.append(f"There's also this: {truncate(memories[1]['body'], 120)}.")
        else:
            body.append("Nothing specific is coming back to me on this one yet.")
        body.append(closer)

        text = " ".join(body)
        return self._apply_style(text, system)

    def _apply_style(self, text: str, system: str) -> str:
        voice = _section(system, sections.VOICE).lower()
        if "lower-case" in voice or "lowercase" in voice:
            text = text.lower()
        if "emoji" in voice and "avoid emoji" not in voice and "never use emoji" not in voice:
            text += " 🙂"
        if "keep it short" in voice or "very short" in voice:
            text = ". ".join(text.split(". ")[:2]).rstrip(".") + "."
        return text

    def _memories(self, system: str) -> list[dict[str, str]]:
        found: list[dict[str, str]] = []
        for line in _section(system, sections.MEMORY).splitlines():
            match = _MEMORY_LINE.match(line.strip())
            if match:
                found.append(match.groupdict())
        return found

    def _valence(self, system: str) -> float:
        match = re.search(r"Valence ([+-]?\d*\.?\d+)", _section(system, sections.MOOD))
        return float(match.group(1)) if match else 0.0

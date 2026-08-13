"""Behavioural fingerprint — how you *act*, learned from how you actually chat.

The style analyzer measures writing samples: prose you chose to paste in, which
is always a slightly performed version of yourself. This module measures the
unperformed version — your real messages — and captures behaviour rather than
prose:

* how long your turns actually run,
* how often you ask rather than tell,
* whether you open with a greeting or dive straight in,
* how fast you swear, joke, or trail off,
* what you gravitate to talking about,
* when of day you tend to show up.

Samples are the cold start; behaviour takes over as evidence accumulates. The
two are blended by confidence, so a new account still sounds like its samples
and a heavy user increasingly sounds like their real self.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.models.conversation import Message
from app.models.enums import MessageRole
from app.models.user import User
from app.repositories.conversation_repository import MessageRepository
from app.utils.text import content_tokens, count_emoji, sentences, tokenize
from app.utils.time import as_utc

#: Turns needed before behaviour is trusted over the written samples.
_FULL_CONFIDENCE_TURNS = 40
_MIN_TURNS = 5

_GREETING_RE = re.compile(
    r"^\s*(hi|hey|hello|yo|morning|evening|good morning|good evening|sup|hii+|heyy+)\b",
    re.IGNORECASE,
)
_LAUGH_RE = re.compile(r"\b(lol|lmao|haha+|hehe+|rofl|xd)\b", re.IGNORECASE)
_SWEAR_RE = re.compile(r"\b(damn|hell|crap|shit|fuck\w*|bloody)\b", re.IGNORECASE)
_TRAILING_RE = re.compile(r"(\.{2,}|…)\s*$")


@dataclass(slots=True)
class BehaviourProfile:
    turns_observed: int = 0
    confidence: float = 0.0
    avg_words_per_turn: float = 0.0
    median_words_per_turn: float = 0.0
    turns_per_conversation: float = 0.0
    question_ratio: float = 0.0
    greeting_ratio: float = 0.0
    laughter_ratio: float = 0.0
    swearing_ratio: float = 0.0
    trailing_ratio: float = 0.0
    emoji_per_turn: float = 0.0
    multi_sentence_ratio: float = 0.0
    active_hours: list[int] = field(default_factory=list)
    favourite_topics: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "turns_observed": self.turns_observed,
            "confidence": round(self.confidence, 3),
            "avg_words_per_turn": round(self.avg_words_per_turn, 2),
            "median_words_per_turn": round(self.median_words_per_turn, 2),
            "turns_per_conversation": round(self.turns_per_conversation, 2),
            "question_ratio": round(self.question_ratio, 3),
            "greeting_ratio": round(self.greeting_ratio, 3),
            "laughter_ratio": round(self.laughter_ratio, 3),
            "swearing_ratio": round(self.swearing_ratio, 3),
            "trailing_ratio": round(self.trailing_ratio, 3),
            "emoji_per_turn": round(self.emoji_per_turn, 3),
            "multi_sentence_ratio": round(self.multi_sentence_ratio, 3),
            "active_hours": self.active_hours,
            "favourite_topics": self.favourite_topics,
        }


class BehaviourService:
    def __init__(self, session: Session) -> None:
        self.session = session
        self.messages = MessageRepository(session)

    def analyse(self, user: User, *, limit: int = 400) -> BehaviourProfile:
        turns = self._user_turns(user, limit=limit)
        profile = BehaviourProfile(turns_observed=len(turns))
        if len(turns) < _MIN_TURNS:
            return profile

        profile.confidence = min(1.0, len(turns) / _FULL_CONFIDENCE_TURNS)

        lengths = sorted(len(tokenize(turn.content)) for turn in turns)
        profile.avg_words_per_turn = sum(lengths) / len(lengths)
        profile.median_words_per_turn = float(lengths[len(lengths) // 2])

        conversations = {turn.conversation_id for turn in turns}
        profile.turns_per_conversation = len(turns) / max(1, len(conversations))

        counters = Counter()
        emoji_total = 0
        topics: Counter[str] = Counter()
        hours: Counter[int] = Counter()

        for turn in turns:
            text = turn.content
            if "?" in text:
                counters["question"] += 1
            if _GREETING_RE.search(text):
                counters["greeting"] += 1
            if _LAUGH_RE.search(text):
                counters["laughter"] += 1
            if _SWEAR_RE.search(text):
                counters["swearing"] += 1
            if _TRAILING_RE.search(text):
                counters["trailing"] += 1
            if len(sentences(text)) > 1:
                counters["multi"] += 1
            emoji_total += count_emoji(text)
            topics.update(content_tokens(text))
            moment = as_utc(turn.created_at)
            if moment:
                hours[moment.hour] += 1

        total = len(turns)
        profile.question_ratio = counters["question"] / total
        profile.greeting_ratio = counters["greeting"] / total
        profile.laughter_ratio = counters["laughter"] / total
        profile.swearing_ratio = counters["swearing"] / total
        profile.trailing_ratio = counters["trailing"] / total
        profile.multi_sentence_ratio = counters["multi"] / total
        profile.emoji_per_turn = emoji_total / total
        # Only words that recur are topics; a single mention is noise.
        profile.favourite_topics = [word for word, n in topics.most_common(12) if n >= 3]
        profile.active_hours = [hour for hour, _ in hours.most_common(4)]
        return profile

    def rules(self, profile: BehaviourProfile) -> list[str]:
        """Behavioural imperatives for the system prompt.

        Only emitted once there is enough evidence — inventing behaviour from
        four messages would be worse than saying nothing.
        """
        if profile.turns_observed < _MIN_TURNS:
            return []

        rules: list[str] = []
        median = profile.median_words_per_turn
        if median < 12:
            rules.append(
                f"They text in short bursts (~{median:.0f} words). Match that — "
                "do not answer a one-line message with a paragraph."
            )
        elif median > 45:
            rules.append(
                f"They write long, developed turns (~{median:.0f} words). "
                "Give them room; a clipped reply reads as disinterest."
            )
        else:
            rules.append(f"Their turns run ~{median:.0f} words. Stay in that range.")

        if profile.question_ratio > 0.5:
            rules.append("They ask questions constantly — think out loud and ask back.")
        elif profile.question_ratio < 0.15:
            rules.append("They rarely ask questions. Do not interrogate them.")

        if profile.greeting_ratio < 0.15:
            rules.append("They skip greetings and start mid-thought. Do the same.")
        if profile.laughter_ratio > 0.25:
            rules.append("They laugh in text (lol/haha) — that is part of their register.")
        if profile.swearing_ratio > 0.15:
            rules.append("They swear casually when something lands. It is in character.")
        if profile.trailing_ratio > 0.2:
            rules.append("They trail off mid-thought with ellipses…")
        if profile.emoji_per_turn > 0.5:
            rules.append("They use emoji naturally in conversation.")
        elif profile.emoji_per_turn == 0:
            rules.append("They never use emoji in conversation. Neither do you.")
        if profile.multi_sentence_ratio < 0.3:
            rules.append("They usually send one sentence at a time.")

        if profile.favourite_topics:
            rules.append(
                "What they keep returning to: " + ", ".join(profile.favourite_topics[:8]) + "."
            )
        return rules

    # -- internals -----------------------------------------------------------
    def _user_turns(self, user: User, *, limit: int) -> list[Message]:
        from sqlalchemy import select

        return list(
            self.session.execute(
                select(Message)
                .where(Message.user_id == user.id, Message.role == str(MessageRole.USER))
                .order_by(Message.id.desc())
                .limit(limit)
            ).scalars()
        )

"""Lexicon + rule based emotion analysis.

Produces a full affect reading for a piece of text:

* **valence** (-1…+1) — how pleasant,
* **arousal** (0…1)   — how activated,
* **emotion_scores**  — normalised distribution over 7 categories,
* **dominant_emotion**.

The rule layer is what lifts this above naive bag-of-words scoring. It handles
negation scope, intensifiers/downtoners, contrastive clauses ("tired *but*
happy" — the second clause wins), shouting (ALL CAPS), repeated punctuation, and
emoji. Those five rules cover the overwhelming majority of what a bag of words
gets wrong on conversational text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

from app.ai.sentiment import morphology
from app.ai.sentiment.lexicon import (
    CONTRASTIVES,
    EMOJI_AFFECT,
    EMOTION_LEXICON,
    INTENSIFIERS,
    NEGATIONS,
)
from app.models.enums import Emotion

_TOKEN_RE = re.compile(r"[A-Za-z']+")
_ALL_EMOTIONS = tuple(Emotion)

_NEGATION_WINDOW = 3
_CAPS_BOOST = 1.25
_EXCLAIM_BOOST = 0.12
_CONTRAST_DAMPING = 0.4

#: Where a negated word lands. Negating "happy" does not produce "sad"; it
#: produces a muted, slightly-negative reading — so we flip and attenuate.
_NEGATION_FLIP = -0.7


@dataclass(slots=True)
class EmotionReading:
    valence: float = 0.0
    arousal: float = 0.0
    dominant_emotion: Emotion = Emotion.NEUTRAL
    emotion_scores: dict[str, float] = field(default_factory=dict)
    intensity: float = 0.0
    matched_terms: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "valence": round(self.valence, 4),
            "arousal": round(self.arousal, 4),
            "dominant_emotion": str(self.dominant_emotion),
            "emotion_scores": {k: round(v, 4) for k, v in self.emotion_scores.items()},
            "intensity": round(self.intensity, 4),
            "matched_terms": self.matched_terms,
        }


@lru_cache(maxsize=1)
def _effective_lexicon() -> dict[str, tuple[Emotion, float, float]]:
    """Curated entries, optionally extended by any installed public lexicon.

    Curated values always win on conflict: they were tuned for this domain, and
    general-purpose norms are frequently wrong in a chat context ("sick" is
    usually praise, "deadline" carries dread that its dictionary entry does not).
    """
    from app.ai.sentiment.datasets import load_all

    extended = load_all()
    if not extended:
        return EMOTION_LEXICON
    merged = dict(extended)
    merged.update(EMOTION_LEXICON)
    return merged


def lexicon_size() -> tuple[int, int]:
    """(curated, total) — surfaced in the health endpoint."""
    return len(EMOTION_LEXICON), len(_effective_lexicon())


class EmotionAnalyzer:
    """Stateless; safe to share across requests."""

    def analyze(self, text: str) -> EmotionReading:
        if not text or not text.strip():
            return EmotionReading(emotion_scores={str(e): 0.0 for e in _ALL_EMOTIONS})

        lexicon = _effective_lexicon()
        clauses = self._split_clauses(text)
        totals: dict[Emotion, float] = {emotion: 0.0 for emotion in _ALL_EMOTIONS}
        valence_sum = 0.0
        arousal_sum = 0.0
        weight_sum = 0.0
        matched: list[str] = []

        for clause_index, (clause, clause_weight) in enumerate(clauses):
            tokens = _TOKEN_RE.findall(clause.lower())
            negators = self._negator_positions(tokens)
            caps_ratio = self._caps_ratio(clause)
            exclaims = clause.count("!")

            for position, token in enumerate(tokens):
                entry = morphology.lookup(token, lexicon)
                if entry is None:
                    continue
                emotion, valence, arousal = entry

                # An intensifier scales the *feeling*, not the term's voting
                # weight. Folding it into the weight instead would cancel out
                # entirely in the weighted mean, so "extremely sad" would score
                # identically to "sad" — which was exactly the bug this guards.
                intensifier = INTENSIFIERS.get(tokens[position - 1], 1.0) if position else 1.0
                valence *= intensifier
                arousal *= 0.6 + 0.4 * intensifier

                weight = clause_weight

                # negation anywhere in the preceding window
                start = max(0, position - _NEGATION_WINDOW)
                if any(index in negators for index in range(start, position)):
                    valence *= _NEGATION_FLIP
                    weight *= 0.8
                    emotion = self._flip_emotion(emotion)

                if caps_ratio > 0.6:
                    valence *= _CAPS_BOOST
                    arousal += 0.15
                if exclaims:
                    arousal += min(0.3, exclaims * _EXCLAIM_BOOST)

                valence = max(-1.5, min(1.5, valence))
                arousal = max(0.0, min(1.0, arousal))

                totals[emotion] += abs(valence) * weight
                valence_sum += valence * weight
                arousal_sum += arousal * weight
                weight_sum += weight
                matched.append(token)
                _ = clause_index  # clause position currently unused; kept for clarity

        for symbol, (emotion, valence, arousal) in EMOJI_AFFECT.items():
            occurrences = text.count(symbol)
            if not occurrences:
                continue
            weight = min(3, occurrences) * 1.2
            totals[emotion] += abs(valence) * weight
            valence_sum += valence * weight
            arousal_sum += arousal * weight
            weight_sum += weight
            matched.append(symbol)

        if weight_sum == 0:
            return EmotionReading(
                emotion_scores={str(e): 0.0 for e in _ALL_EMOTIONS},
                dominant_emotion=Emotion.NEUTRAL,
                arousal=self._baseline_arousal(text),
            )

        valence = self._squash(valence_sum / weight_sum)
        arousal = min(1.0, max(0.0, arousal_sum / weight_sum))
        arousal = min(1.0, arousal + min(0.2, text.count("!") * 0.05))

        total_mass = sum(totals.values()) or 1.0
        scores = {str(emotion): value / total_mass for emotion, value in totals.items()}
        dominant = max(totals.items(), key=lambda item: item[1])

        # A weak signal is not an emotion — it is noise.
        intensity = min(1.0, weight_sum / max(1.0, len(_TOKEN_RE.findall(text)) * 0.35))
        if dominant[1] / total_mass < 0.2 or intensity < 0.08:
            dominant_emotion = Emotion.NEUTRAL
        else:
            dominant_emotion = dominant[0]
        scores[str(Emotion.NEUTRAL)] = max(0.0, 1.0 - intensity)

        return EmotionReading(
            valence=valence,
            arousal=arousal,
            dominant_emotion=dominant_emotion,
            emotion_scores={k: round(v, 4) for k, v in scores.items()},
            intensity=intensity,
            matched_terms=matched[:20],
        )

    # -- helpers -------------------------------------------------------------
    #: Words that turn a negator into an intensifier. "I can't stop worrying"
    #: and "I couldn't help laughing" mean *more* of the emotion, not less —
    #: naive negation scoring flips them to the exact opposite of their meaning.
    _NEGATION_CANCELLERS = frozenset({"stop", "help", "helping", "stopped", "resist"})

    @classmethod
    def _negator_positions(cls, tokens: list[str]) -> set[int]:
        """Indices of tokens acting as genuine negations."""
        positions: set[int] = set()
        for index, token in enumerate(tokens):
            if token not in NEGATIONS:
                continue
            following = tokens[index + 1] if index + 1 < len(tokens) else ""
            if following in cls._NEGATION_CANCELLERS:
                continue
            positions.add(index)
        return positions

    @staticmethod
    def _split_clauses(text: str) -> list[tuple[str, float]]:
        """Split on contrastives and weight the trailing clause higher.

        "I'm exhausted but the demo worked" is a positive message; scoring it as
        one bag of words makes it negative.
        """
        parts = re.split(r"\b(" + "|".join(CONTRASTIVES) + r")\b", text, flags=re.IGNORECASE)
        clauses = [part for part in parts if part.lower().strip() not in CONTRASTIVES]
        clauses = [c for c in clauses if c.strip()]
        if len(clauses) <= 1:
            return [(text, 1.0)]
        weights = [_CONTRAST_DAMPING] * (len(clauses) - 1) + [1.0]
        return list(zip(clauses, weights))

    @staticmethod
    def _flip_emotion(emotion: Emotion) -> Emotion:
        return {
            Emotion.JOY: Emotion.SADNESS,
            Emotion.LOVE: Emotion.SADNESS,
            Emotion.SADNESS: Emotion.NEUTRAL,
            Emotion.ANGER: Emotion.NEUTRAL,
            Emotion.FEAR: Emotion.NEUTRAL,
        }.get(emotion, emotion)

    @staticmethod
    def _caps_ratio(text: str) -> float:
        letters = [ch for ch in text if ch.isalpha()]
        if len(letters) < 4:
            return 0.0
        return sum(1 for ch in letters if ch.isupper()) / len(letters)

    @staticmethod
    def _baseline_arousal(text: str) -> float:
        return min(0.4, 0.1 + text.count("!") * 0.08 + text.count("?") * 0.04)

    @staticmethod
    def _squash(value: float) -> float:
        """Keep valence inside (-1, 1) without clipping away the tails."""
        return max(-1.0, min(1.0, value / (1.0 + 0.25 * abs(value))))


_analyzer = EmotionAnalyzer()


def analyze_emotion(text: str) -> EmotionReading:
    """Module-level convenience wrapper around the shared analyzer."""
    return _analyzer.analyze(text)

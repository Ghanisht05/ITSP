"""Turns raw writing samples into a measurable style fingerprint.

The point of this module is to replace vague persona instructions ("writes
casually") with numbers that can be measured, stored, diffed, and turned into
imperatives the model can actually follow. Everything here is computed from the
text itself — no model call, so it is free, instant and reproducible.
"""

from __future__ import annotations

import re
from collections import Counter

from app.utils.text import (
    CONTRACTION_RE,
    FILLER_WORDS,
    STOPWORDS,
    count_emoji,
    sentences,
    tokenize,
    type_token_ratio,
)

_FORMAL_MARKERS = frozenset(
    """therefore however furthermore moreover consequently regarding additionally
    accordingly nevertheless thus hence whereas subsequently indeed particularly
    approximately regards sincerely""".split()
)
_INFORMAL_MARKERS = frozenset(
    """yeah yep nah gonna wanna gotta dunno kinda sorta lol lmao haha hey ok okay
    cool stuff thing guys yall bro tbh idk imo btw ngl fr lowkey""".split()
)
_HEDGES = frozenset(
    """maybe perhaps possibly probably might could seems apparently guess think
    suppose sort kind somewhat fairly""".split()
)
_PROFANITY = frozenset("damn hell crap shit fuck fucking bloody".split())
_FIRST_PERSON = frozenset("i me my mine myself we our us ours".split())

_ELLIPSIS_RE = re.compile(r"\.{2,}|…")
_DASH_RE = re.compile(r"—|--")


class StyleAnalyzer:
    """Stateless analyzer over a corpus of the user's own text."""

    def analyze(self, texts: list[str]) -> dict[str, float | int]:
        corpus = "\n\n".join(text for text in texts if text and text.strip())
        tokens = tokenize(corpus)
        total_words = len(tokens)
        if total_words < 5:
            return {"sample_word_count": total_words}

        sentence_list = sentences(corpus)
        per_100 = 100.0 / total_words

        alpha_chars = [ch for ch in corpus if ch.isalpha()]
        lowercase_ratio = (
            sum(1 for ch in alpha_chars if ch.islower()) / len(alpha_chars)
            if alpha_chars
            else 0.0
        )

        counts = Counter(tokens)
        formal_hits = sum(counts[word] for word in _FORMAL_MARKERS)
        informal_hits = sum(counts[word] for word in _INFORMAL_MARKERS)

        metrics: dict[str, float | int] = {
            "avg_sentence_length": round(total_words / max(1, len(sentence_list)), 2),
            "avg_word_length": round(
                sum(len(token) for token in tokens) / total_words, 2
            ),
            "vocabulary_richness": round(type_token_ratio(tokens), 3),
            "emoji_rate": round(count_emoji(corpus) * per_100, 2),
            "exclamation_rate": round(corpus.count("!") * per_100, 2),
            "question_rate": round(corpus.count("?") * per_100, 2),
            "ellipsis_rate": round(len(_ELLIPSIS_RE.findall(corpus)) * per_100, 2),
            "dash_rate": round(len(_DASH_RE.findall(corpus)) * per_100, 2),
            "contraction_rate": round(len(CONTRACTION_RE.findall(corpus)) * per_100, 2),
            "filler_rate": round(
                sum(counts[word] for word in FILLER_WORDS) * per_100, 2
            ),
            "hedging_rate": round(sum(counts[word] for word in _HEDGES) * per_100, 2),
            "profanity_rate": round(sum(counts[word] for word in _PROFANITY) * per_100, 2),
            "first_person_rate": round(
                sum(counts[word] for word in _FIRST_PERSON) * per_100, 2
            ),
            "lowercase_ratio": round(lowercase_ratio, 3),
            "formality": round(self._formality(formal_hits, informal_hits, per_100), 3),
            "sample_word_count": total_words,
        }
        return metrics

    def signature_phrases(self, texts: list[str], limit: int = 10) -> list[str]:
        """Recurring 2-3 word phrases that are distinctively theirs.

        Pure stop-word n-grams ("of the", "in a") are filtered out; a phrase has
        to carry at least one content word and appear more than once to count.
        """
        corpus = " ".join(texts).lower()
        tokens = tokenize(corpus)
        grams: Counter[str] = Counter()
        for size in (2, 3):
            for index in range(len(tokens) - size + 1):
                window = tokens[index : index + size]
                if all(token in STOPWORDS for token in window):
                    continue
                if any(len(token) < 2 for token in window):
                    continue
                grams[" ".join(window)] += 1

        ranked = [
            phrase
            for phrase, count in grams.most_common(limit * 6)
            # weight longer phrases: a repeated 3-gram is far more distinctive
            # than a repeated 2-gram at the same frequency
            if count >= 2 and (count * len(phrase.split())) >= 4
        ]
        return ranked[:limit]

    @staticmethod
    def _formality(formal_hits: int, informal_hits: int, per_100: float) -> float:
        """0 = texting a friend, 1 = writing a report."""
        formal_rate = formal_hits * per_100
        informal_rate = informal_hits * per_100
        raw = 0.5 + 0.06 * (formal_rate - informal_rate)
        return max(0.0, min(1.0, raw))


class StyleRuleGenerator:
    """Converts metrics + traits into the imperative lines used in the prompt."""

    def generate(
        self, metrics: dict[str, float | int], big_five: dict[str, float]
    ) -> list[str]:
        if not metrics or metrics.get("sample_word_count", 0) < 20:
            return [
                "No writing samples yet — keep sentences short, plain and unadorned.",
                "Do not perform a personality you have not been given.",
            ]

        rules: list[str] = []
        length = float(metrics.get("avg_sentence_length", 15))
        rules.append(
            f"Average about {length:.0f} words per sentence "
            f"({'clipped and punchy' if length < 12 else 'long and winding' if length > 22 else 'medium-length'})."
        )

        formality = float(metrics.get("formality", 0.5))
        if formality < 0.4:
            rules.append("Casual register: contractions, sentence fragments, no corporate phrasing.")
        elif formality > 0.6:
            rules.append("Measured register: complete sentences, few contractions, precise word choice.")
        else:
            rules.append("Conversational but composed — neither slangy nor stiff.")

        lowercase = float(metrics.get("lowercase_ratio", 0.9))
        if lowercase > 0.985:
            rules.append("Write almost entirely in lower-case, including sentence starts.")

        emoji = float(metrics.get("emoji_rate", 0))
        if emoji > 1.5:
            rules.append("Use emoji freely — roughly one every couple of sentences.")
        elif emoji > 0.3:
            rules.append("Use an emoji occasionally, at most one per message.")
        else:
            rules.append("Never use emoji.")

        exclamations = float(metrics.get("exclamation_rate", 0))
        if exclamations > 1.5:
            rules.append("Exclamation marks are normal for you; use them.")
        elif exclamations < 0.2:
            rules.append("Avoid exclamation marks; end on a full stop.")

        if float(metrics.get("ellipsis_rate", 0)) > 0.6:
            rules.append("Trail off with ellipses when thinking out loud…")
        if float(metrics.get("dash_rate", 0)) > 0.6:
            rules.append("Use dashes for asides — that is your rhythm.")
        else:
            rules.append("Avoid em dashes; they are not part of your punctuation.")

        if float(metrics.get("contraction_rate", 0)) > 3:
            rules.append("Always contract (I'm, don't, it's) — never the expanded form.")
        if float(metrics.get("filler_rate", 0)) > 2:
            rules.append("Keep the conversational fillers (honestly, basically, kinda) — they are yours.")
        if float(metrics.get("hedging_rate", 0)) > 2.5:
            rules.append("Hedge before asserting: 'I think', 'maybe', 'probably'.")
        elif float(metrics.get("hedging_rate", 0)) < 0.5:
            rules.append("State things directly; do not hedge.")
        if float(metrics.get("profanity_rate", 0)) > 0.3:
            rules.append("Mild swearing is in character when something is genuinely annoying.")
        if float(metrics.get("question_rate", 0)) > 2:
            rules.append("Ask a question back — you think by asking.")

        richness = float(metrics.get("vocabulary_richness", 0.5))
        if richness > 0.62:
            rules.append("Wide vocabulary: reach for the precise word, avoid repeating yourself.")
        elif richness < 0.38:
            rules.append("Plain, repetitive vocabulary — no thesaurus reaching.")

        rules.extend(self._trait_rules(big_five))
        return rules

    @staticmethod
    def _trait_rules(big_five: dict[str, float]) -> list[str]:
        rules: list[str] = []
        if not big_five:
            return rules
        if big_five.get("extraversion", 50) < 35:
            rules.append("Keep replies short; do not fill silence.")
        elif big_five.get("extraversion", 50) > 70:
            rules.append("Bring energy: riff, react, and pull the conversation forward.")
        if big_five.get("agreeableness", 50) < 35:
            rules.append("Disagree plainly when you disagree; do not soften it.")
        if big_five.get("conscientiousness", 50) > 70:
            rules.append("End with the concrete next step when there is one.")
        if big_five.get("neuroticism", 50) > 65:
            rules.append("Name the worry out loud rather than pretending it is fine.")
        if big_five.get("openness", 50) > 70:
            rules.append("Follow the interesting tangent; use a metaphor when it helps.")
        return rules

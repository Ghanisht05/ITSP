"""Light suffix stripping so inflected words still hit the lexicon.

A hand-curated lexicon lists base forms — "worry", "laugh", "excite". Real text
uses inflections — "worrying", "laughing", "excited". Without a fallback the
analyzer silently scores those as neutral, which is worse than being wrong: the
message looks emotionless rather than misread. That gap produced a real bug
where "I can't stop worrying about it" returned no affect at all.

This is not a linguistic stemmer. It is a small ordered set of English suffix
rules applied only when an exact lookup misses, and only accepted if the result
is itself a known lexicon entry — so a bad guess costs nothing.
"""

from __future__ import annotations

from functools import lru_cache

_VOWELS = frozenset("aeiou")


def _candidates(token: str) -> list[str]:
    """Plausible base forms, most likely first."""
    out: list[str] = []

    def add(*words: str) -> None:
        for word in words:
            if len(word) >= 3 and word not in out:
                out.append(word)

    if token.endswith("ing") and len(token) > 5:
        stem = token[:-3]
        add(stem, stem + "e")
        # "running" -> "run": undo consonant doubling
        if len(stem) > 2 and stem[-1] == stem[-2] and stem[-1] not in _VOWELS:
            add(stem[:-1])

    if token.endswith("ied") and len(token) > 4:
        add(token[:-3] + "y")
    elif token.endswith("ed") and len(token) > 4:
        stem = token[:-2]
        add(stem, token[:-1])  # "loved" -> "love"
        if len(stem) > 2 and stem[-1] == stem[-2] and stem[-1] not in _VOWELS:
            add(stem[:-1])

    if token.endswith("ies") and len(token) > 4:
        add(token[:-3] + "y")
    elif token.endswith("es") and len(token) > 3:
        add(token[:-2], token[:-1])
    elif token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        add(token[:-1])

    if token.endswith("ness") and len(token) > 6:
        add(token[:-4])
    if token.endswith("ly") and len(token) > 4:
        add(token[:-2])
    if token.endswith("ful") and len(token) > 5:
        add(token[:-3])

    return out


@lru_cache(maxsize=8192)
def stem_candidates(token: str) -> tuple[str, ...]:
    return tuple(_candidates(token))


def lookup(token: str, lexicon: dict):  # type: ignore[type-arg]
    """Exact match, else the first inflectional guess that is a real entry."""
    entry = lexicon.get(token)
    if entry is not None:
        return entry
    for candidate in stem_candidates(token):
        entry = lexicon.get(candidate)
        if entry is not None:
            return entry
    return None

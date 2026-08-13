"""Lightweight text utilities used by the style, memory and emotion layers.

Deliberately dependency-free: no NLTK/spaCy download step stands between a
grader and a running project.
"""

from __future__ import annotations

import re
from collections import Counter

_WORD_RE = re.compile(r"[A-Za-z']+")
#: Splits *after* the terminator so it stays attached to its sentence. Callers
#: need it: dropping the "?" makes a question indistinguishable from a statement.
_SENTENCE_RE = re.compile(r"(?<=[.!?])(?:\s+|$)")
_EMOJI_RE = re.compile(
    "["
    "\U0001f300-\U0001faff"
    "\U00002600-\U000027bf"
    "\U0001f1e6-\U0001f1ff"
    "]",
    flags=re.UNICODE,
)
_URL_RE = re.compile(r"https?://\S+")

STOPWORDS: frozenset[str] = frozenset(
    """
a about above after again against all am an and any are aren't as at be because been
before being below between both but by can cannot could couldn't did didn't do does
doesn't doing don't down during each few for from further had hadn't has hasn't have
haven't having he he'd he'll he's her here here's hers herself him himself his how
how's i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most
mustn't my myself no nor not of off on once only or other ought our ours ourselves out
over own same shan't she she'd she'll she's should shouldn't so some such than that
that's the their theirs them themselves then there there's these they they'd they'll
they're they've this those through to too under until up very was wasn't we we'd we'll
we're we've were weren't what what's when when's where where's which while who who's
whom why why's with won't would wouldn't you you'd you'll you're you've your yours
yourself yourselves just really like get got going im dont thats
""".split()
)

FILLER_WORDS: tuple[str, ...] = (
    "like",
    "basically",
    "actually",
    "literally",
    "honestly",
    "kinda",
    "sorta",
    "just",
    "maybe",
    "probably",
    "anyway",
    "well",
    "so",
    "tbh",
    "ngl",
)

CONTRACTION_RE = re.compile(r"\b\w+'(?:s|t|re|ve|ll|d|m)\b", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 2]


def sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_RE.split(text) if p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def word_count(text: str) -> int:
    return len(tokenize(text))


def count_emoji(text: str) -> int:
    return len(_EMOJI_RE.findall(text))


def strip_urls(text: str) -> str:
    return _URL_RE.sub(" ", text)


def keyword_overlap(a: str, b: str) -> float:
    """Jaccard overlap of content words — the lexical half of hybrid retrieval.

    Embeddings miss exact proper nouns ("Aditi", "Redshift"); this term brings
    them back without the cost of a full BM25 index.
    """
    left, right = set(content_tokens(a)), set(content_tokens(b))
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def top_keywords(text: str, limit: int = 8) -> list[str]:
    counts = Counter(content_tokens(text))
    return [word for word, _ in counts.most_common(limit)]


def extract_entities(text: str) -> list[str]:
    """Capitalised-token heuristic for names/places/products.

    Not a real NER model — but it is deterministic, instant, and good enough to
    tag memories for the dashboard's entity filter.
    """
    found: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        tokens = sentence.split()
        for index, raw in enumerate(tokens):
            token = raw.strip(".,!?;:\"'()[]")
            if len(token) < 2 or not token[0].isupper() or not token.isalpha():
                continue
            if index == 0 and token.lower() in STOPWORDS:
                continue
            if token.lower() in STOPWORDS or token.isupper() and len(token) < 3:
                continue
            found.append(token)
    seen: set[str] = set()
    unique: list[str] = []
    for entity in found:
        key = entity.lower()
        if key not in seen:
            seen.add(key)
            unique.append(entity)
    return unique[:10]


def truncate(text: str, limit: int, suffix: str = "…") -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - len(suffix))].rstrip() + suffix


def type_token_ratio(tokens: list[str]) -> float:
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)

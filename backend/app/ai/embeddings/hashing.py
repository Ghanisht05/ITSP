"""Dependency-free hashing embeddings (the offline default).

A signed feature-hashing vectoriser over three feature families:

* **unigrams** with sub-linear term weighting and stop-word damping,
* **bigrams**, which recover a little word order,
* **character 4-grams**, which give robustness to typos and morphology
  ("deadline" ≈ "deadlines").

It is not semantic — "car" and "automobile" stay far apart — but it is
deterministic, instant, requires no model download, and is genuinely useful for
recall on the kind of personal corpus this project stores. Swap in
`sentence_transformers` (same interface) for real semantic similarity.
"""

from __future__ import annotations

import hashlib

import numpy as np

from app.ai.embeddings.base import EmbeddingProvider
from app.utils.text import STOPWORDS, strip_urls, tokenize

_UNIGRAM_WEIGHT = 1.0
_BIGRAM_WEIGHT = 0.7
_CHARGRAM_WEIGHT = 0.35
_STOPWORD_DAMPING = 0.15
_CHAR_N = 4


def _hash(feature: str) -> int:
    return int.from_bytes(hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest(), "big")


class HashingEmbeddingProvider(EmbeddingProvider):
    name = "hashing"

    def __init__(self, dimension: int = 384) -> None:
        if dimension < 32:
            raise ValueError("embedding dimension must be >= 32")
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        rows = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for index, text in enumerate(texts):
            self._accumulate(rows[index], text or "")
        return self.normalize(rows)

    # -- internals -----------------------------------------------------------
    def _accumulate(self, row: np.ndarray, text: str) -> None:
        cleaned = strip_urls(text)
        tokens = tokenize(cleaned)
        if not tokens:
            return

        counts: dict[str, float] = {}
        for token in tokens:
            weight = _STOPWORD_DAMPING if token in STOPWORDS else _UNIGRAM_WEIGHT
            counts[token] = counts.get(token, 0.0) + weight

        for token, raw in counts.items():
            # sub-linear scaling: the 10th "deadline" says little the 2nd didn't
            self._add(row, f"u:{token}", 1.0 + np.log1p(raw))

        for left, right in zip(tokens, tokens[1:]):
            self._add(row, f"b:{left}_{right}", _BIGRAM_WEIGHT)

        squeezed = "".join(ch for ch in cleaned.lower() if ch.isalnum() or ch == " ")
        for start in range(0, max(0, len(squeezed) - _CHAR_N + 1)):
            self._add(row, f"c:{squeezed[start : start + _CHAR_N]}", _CHARGRAM_WEIGHT)

    def _add(self, row: np.ndarray, feature: str, weight: float) -> None:
        digest = _hash(feature)
        bucket = digest % self._dimension
        sign = 1.0 if (digest >> 63) & 1 else -1.0
        row[bucket] += sign * weight

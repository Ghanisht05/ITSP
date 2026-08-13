"""Embedding provider contract."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class EmbeddingProvider(ABC):
    """Turns text into unit-length vectors.

    Implementations must return L2-normalised float32 rows so that a dot product
    *is* cosine similarity — the vector store relies on this and never
    re-normalises.
    """

    name: str = "base"

    @property
    @abstractmethod
    def dimension(self) -> int: ...

    @abstractmethod
    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Return an ``(len(texts), dimension)`` float32 array."""

    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    @staticmethod
    def normalize(matrix: np.ndarray) -> np.ndarray:
        matrix = np.asarray(matrix, dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (matrix / norms).astype(np.float32)

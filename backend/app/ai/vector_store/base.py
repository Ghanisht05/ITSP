"""Vector store contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from sqlalchemy.orm import Session


@dataclass(slots=True, frozen=True)
class VectorHit:
    memory_id: int
    similarity: float


class VectorStore(ABC):
    """Namespaced approximate-nearest-neighbour lookup.

    Every method is namespaced by ``user_id``: one person's twin must never be
    able to retrieve another person's memories, and enforcing that at the store
    boundary is stronger than relying on every caller to add a filter.

    Callers pass their active :class:`Session`. That matters more than it looks:
    memories written earlier in the *same* request have not been committed yet,
    so a store reading through its own connection would be blind to them and the
    twin would fail to recall what it had just been told.
    """

    @abstractmethod
    def search(
        self,
        *,
        user_id: int,
        query_vector: np.ndarray,
        limit: int,
        kinds: list[str] | None = None,
        session: Session | None = None,
    ) -> list[VectorHit]: ...

    @abstractmethod
    def invalidate(self, user_id: int) -> None:
        """Drop any cached index for a user after a write."""

    @staticmethod
    def encode(vector: np.ndarray) -> bytes:
        return np.asarray(vector, dtype=np.float32).tobytes()

    @staticmethod
    def decode(blob: bytes) -> np.ndarray:
        return np.frombuffer(blob, dtype=np.float32)

"""SQL-backed brute-force vector index.

Embeddings live in the `memories.embedding` BLOB column, so there is exactly one
source of truth and no separate index to keep in sync with the database. On
search, a user's vectors are stacked into one contiguous `(n, d)` float32 matrix
and scored with a single matmul — for n in the tens of thousands that is
sub-millisecond, well past the scale of a personal twin.

The stacked matrix is cached per user. The cache is validated on every search
against a cheap `COUNT(*)/MAX(id)` probe rather than trusted blindly, because
writes can arrive from a different session (or be rolled back) and a silently
stale index would show up as the twin "forgetting" something it was just told —
the single worst failure this system can have.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.ai.vector_store.base import VectorHit, VectorStore
from app.core.logging import get_logger
from app.models.memory import Memory

logger = get_logger(__name__)


@dataclass(slots=True)
class _UserIndex:
    ids: np.ndarray
    kinds: np.ndarray
    matrix: np.ndarray
    #: (row_count, max_id) — the fingerprint this index was built from.
    version: tuple[int, int]


class SQLiteVectorStore(VectorStore):
    def __init__(self, session_factory: Callable[[], AbstractContextManager[Session]]) -> None:
        """`session_factory` yields a short-lived, self-closing Session.

        Only used when a caller does not supply its own session (CLI scripts,
        background jobs). Request paths always pass theirs.
        """
        self._session_factory = session_factory
        self._cache: dict[int, _UserIndex] = {}
        self._lock = threading.Lock()

    # -- public API ----------------------------------------------------------
    def search(
        self,
        *,
        user_id: int,
        query_vector: np.ndarray,
        limit: int,
        kinds: list[str] | None = None,
        session: Session | None = None,
    ) -> list[VectorHit]:
        index = self._get_index(user_id, session)
        if index is None or index.matrix.shape[0] == 0:
            return []

        query = np.asarray(query_vector, dtype=np.float32).ravel()
        if query.shape[0] != index.matrix.shape[1]:
            # Happens when EMBEDDING_PROVIDER changes without a re-index. Degrade
            # to "no semantic signal" rather than breaking the chat endpoint —
            # the lexical and recency terms still produce sane retrieval.
            logger.warning(
                "Embedding dimension mismatch for user %s (query=%d, index=%d). "
                "Re-embed with `python -m app.cli reindex`.",
                user_id,
                query.shape[0],
                index.matrix.shape[1],
            )
            return []

        norm = float(np.linalg.norm(query))
        if norm == 0:
            return []
        query = query / norm

        similarities = index.matrix @ query
        if kinds:
            mask = np.isin(index.kinds, np.array(kinds, dtype=object))
        else:
            mask = np.ones(similarities.shape[0], dtype=bool)

        positions = np.flatnonzero(mask)
        if positions.size == 0:
            return []

        take = min(limit, positions.size)
        # argpartition is O(n); fully sorting every memory would not be.
        top = positions[np.argpartition(-similarities[positions], take - 1)[:take]]
        top = top[np.argsort(-similarities[top])]
        return [VectorHit(int(index.ids[pos]), float(similarities[pos])) for pos in top]

    def invalidate(self, user_id: int) -> None:
        with self._lock:
            self._cache.pop(user_id, None)

    def invalidate_all(self) -> None:
        with self._lock:
            self._cache.clear()

    # -- internals -----------------------------------------------------------
    def _get_index(self, user_id: int, session: Session | None) -> _UserIndex | None:
        context = nullcontext(session) if session is not None else self._session_factory()
        with context as db:
            version = self._version(db, user_id)

            with self._lock:
                cached = self._cache.get(user_id)
            if cached is not None and cached.version == version:
                return cached

            rows = db.execute(
                select(Memory.id, Memory.kind, Memory.embedding, Memory.embedding_dim)
                .where(
                    Memory.user_id == user_id,
                    Memory.is_archived.is_(False),
                    Memory.embedding.is_not(None),
                )
                .order_by(Memory.id)
            ).all()

        index = self._build(rows, version)
        with self._lock:
            self._cache[user_id] = index
        return index

    @staticmethod
    def _version(session: Session, user_id: int) -> tuple[int, int]:
        row = session.execute(
            select(func.count(Memory.id), func.coalesce(func.max(Memory.id), 0)).where(
                Memory.user_id == user_id, Memory.is_archived.is_(False)
            )
        ).one()
        return int(row[0]), int(row[1])

    def _build(self, rows, version: tuple[int, int]) -> _UserIndex:  # type: ignore[no-untyped-def]
        empty = _UserIndex(
            ids=np.zeros(0, dtype=np.int64),
            kinds=np.zeros(0, dtype=object),
            matrix=np.zeros((0, 0), dtype=np.float32),
            version=version,
        )
        if not rows:
            return empty

        dimension = max(row.embedding_dim for row in rows)
        vectors: list[np.ndarray] = []
        ids: list[int] = []
        kinds: list[str] = []
        for row in rows:
            vector = self.decode(row.embedding)
            if vector.shape[0] != dimension:
                continue  # stale embedding from a previous provider
            vectors.append(vector)
            ids.append(int(row.id))
            kinds.append(str(row.kind))

        if not vectors:
            return empty

        matrix = np.vstack(vectors).astype(np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0

        return _UserIndex(
            ids=np.array(ids, dtype=np.int64),
            kinds=np.array(kinds, dtype=object),
            matrix=matrix / norms,
            version=version,
        )

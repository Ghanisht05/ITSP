"""Optional embedding providers that need an extra install or a network call.

Both are imported lazily so `pip install -r requirements.txt` stays small and
the app boots with zero optional dependencies present.
"""

from __future__ import annotations

import numpy as np

from app.ai.embeddings.base import EmbeddingProvider
from app.core.exceptions import ProviderError


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Local semantic embeddings via `sentence-transformers`.

    Requires ``pip install sentence-transformers``. The model is loaded once and
    cached on the instance; the instance itself is cached by the AI registry.
    """

    name = "sentence_transformers"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional path
            raise ProviderError(
                "EMBEDDING_PROVIDER=sentence_transformers requires "
                "`pip install sentence-transformers`."
            ) from exc
        self._model = SentenceTransformer(model_name)
        self._dimension = int(self._model.get_sentence_embedding_dimension())

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        vectors = self._model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return self.normalize(vectors)


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """Hosted embeddings via the OpenAI REST API (httpx, no SDK required)."""

    name = "openai"
    _MODEL_DIMENSIONS = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
    }

    def __init__(self, api_key: str | None, model: str = "text-embedding-3-small") -> None:
        if not api_key:
            raise ProviderError("EMBEDDING_PROVIDER=openai requires OPENAI_API_KEY.")
        self._api_key = api_key
        self._model = model
        self._dimension = self._MODEL_DIMENSIONS.get(model, 1536)

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        import httpx

        try:
            response = httpx.post(
                "https://api.openai.com/v1/embeddings",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={"model": self._model, "input": texts},
                timeout=30.0,
            )
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:  # pragma: no cover - network path
            raise ProviderError(f"OpenAI embedding request failed: {exc}") from exc

        ordered = sorted(payload["data"], key=lambda item: item["index"])
        return self.normalize(np.array([item["embedding"] for item in ordered], dtype=np.float32))

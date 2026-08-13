"""Ollama embeddings — real semantic vectors, locally, for free.

    ollama pull nomic-embed-text

This is the single highest-leverage upgrade to retrieval quality. The built-in
hashing embedder is lexical: "dad" and "father" are unrelated to it, and no
weight tuning fixes that. `nomic-embed-text` (768-dim) puts them next to each
other, which is what makes the twin feel like it *understands* the question
rather than pattern-matching it.

Switching provider invalidates every stored vector — run
`python -m app.cli reindex` afterwards. The store detects the width change and
degrades to lexical retrieval until you do, rather than crashing mid-chat.
"""

from __future__ import annotations

import numpy as np

from app.ai.embeddings.base import EmbeddingProvider
from app.core.exceptions import ProviderError
from app.core.logging import get_logger

logger = get_logger(__name__)

DEFAULT_HOST = "http://localhost:11434"

#: Known output widths, so the provider can report `dimension` without a probe.
KNOWN_DIMENSIONS = {
    "nomic-embed-text": 768,
    "mxbai-embed-large": 1024,
    "all-minilm": 384,
    "snowflake-arctic-embed": 1024,
    "bge-m3": 1024,
}


class OllamaEmbeddingProvider(EmbeddingProvider):
    name = "ollama"

    def __init__(
        self,
        model: str = "nomic-embed-text",
        host: str = DEFAULT_HOST,
        timeout: float = 60.0,
    ) -> None:
        from app.ai.llm.ollama_provider import _matches, probe

        self._host = host.rstrip("/")
        self._timeout = timeout

        available = probe(self._host)
        if not available:
            raise ProviderError(
                f"Ollama is not reachable at {self._host}. Start it with `ollama serve`."
            )

        resolved = _matches(available, model)
        if resolved is None:
            for candidate in KNOWN_DIMENSIONS:
                resolved = _matches(available, candidate)
                if resolved:
                    break
        if resolved is None:
            raise ProviderError(
                "Ollama has no embedding model installed. Run `ollama pull nomic-embed-text`."
            )
        self._model = resolved
        self._dimension = self._detect_dimension()

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        vectors = [self._embed_one(text) for text in texts]
        return self.normalize(np.vstack(vectors))

    # -- internals -----------------------------------------------------------
    def _detect_dimension(self) -> int:
        base = self._model.split(":")[0]
        if base in KNOWN_DIMENSIONS:
            return KNOWN_DIMENSIONS[base]
        # Unknown model: ask it once and measure. Cheaper than guessing wrong
        # and poisoning the whole index with mismatched widths.
        probe_vector = self._embed_one("dimension probe", dimension_hint=1)
        return int(probe_vector.shape[0])

    def _embed_one(self, text: str, dimension_hint: int | None = None) -> np.ndarray:
        import httpx

        try:
            response = httpx.post(
                f"{self._host}/api/embeddings",
                json={"model": self._model, "prompt": text or " "},
                timeout=self._timeout,
            )
            response.raise_for_status()
            embedding = response.json().get("embedding")
        except httpx.HTTPError as exc:
            raise ProviderError(f"Ollama embedding request failed: {exc}") from exc

        if not embedding:
            raise ProviderError(f"Ollama returned an empty embedding for model {self._model}.")

        vector = np.asarray(embedding, dtype=np.float32)
        if dimension_hint is None and vector.shape[0] != self._dimension:
            raise ProviderError(
                f"Ollama embedding width {vector.shape[0]} does not match the expected "
                f"{self._dimension}. Run `python -m app.cli reindex`."
            )
        return vector

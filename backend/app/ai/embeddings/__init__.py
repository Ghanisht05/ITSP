"""Embedding provider package."""

from app.ai.embeddings.base import EmbeddingProvider
from app.ai.embeddings.hashing import HashingEmbeddingProvider

__all__ = ["EmbeddingProvider", "HashingEmbeddingProvider"]

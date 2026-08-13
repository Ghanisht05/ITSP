"""Composition root for the AI layer.

Every provider is constructed exactly once, here, from settings — services ask
the registry for an interface and never import a concrete vendor class. That is
what makes `LLM_PROVIDER=mock → anthropic` a one-line config change instead of a
refactor, and what lets tests inject fakes with `set_overrides`.
"""

from __future__ import annotations

from functools import lru_cache

from app.ai.embeddings.base import EmbeddingProvider
from app.ai.embeddings.hashing import HashingEmbeddingProvider
from app.ai.llm.base import LLMProvider
from app.ai.llm.mock import MockLLMProvider
from app.ai.vector_store.base import VectorStore
from app.ai.vector_store.sqlite_store import SQLiteVectorStore
from app.core.config import get_settings
from app.core.exceptions import ProviderError
from app.core.logging import get_logger

logger = get_logger(__name__)

_overrides: dict[str, object] = {}


def set_overrides(
    *,
    llm: LLMProvider | None = None,
    embeddings: EmbeddingProvider | None = None,
    vector_store: VectorStore | None = None,
) -> None:
    """Test hook: pin any subset of providers to a supplied instance."""
    if llm is not None:
        _overrides["llm"] = llm
    if embeddings is not None:
        _overrides["embeddings"] = embeddings
    if vector_store is not None:
        _overrides["vector_store"] = vector_store


def clear_overrides() -> None:
    _overrides.clear()
    get_llm_provider.cache_clear()
    get_embedding_provider.cache_clear()
    get_vector_store.cache_clear()


def _resolve_llm_name(settings) -> str:  # type: ignore[no-untyped-def]
    """Pick a provider for `LLM_PROVIDER=auto`.

    Order: an explicitly configured cloud key wins (you paid for it and it is
    the best output), then a locally running Ollama (free and private), then the
    offline mock. Detection is a 1.5s probe that only runs in auto mode.
    """
    name = settings.llm_provider
    if name != "auto":
        return name
    if settings.anthropic_api_key:
        return "anthropic"
    if settings.openai_api_key:
        return "openai"

    from app.ai.llm.ollama_provider import probe

    if probe(settings.ollama_host):
        logger.info("Auto-detected a running Ollama at %s.", settings.ollama_host)
        return "ollama"

    logger.info(
        "No LLM configured — running offline with the mock provider. "
        "Install Ollama (https://ollama.com) and `ollama pull llama3.2:3b` for real replies."
    )
    return "mock"


@lru_cache(maxsize=1)
def get_llm_provider() -> LLMProvider:
    settings = get_settings()
    name = _resolve_llm_name(settings)

    if name == "ollama":
        from app.ai.llm.ollama_provider import OllamaLLMProvider

        try:
            return OllamaLLMProvider(
                model=settings.ollama_model,
                host=settings.ollama_host,
                timeout=settings.llm_timeout_seconds,
                context_tokens=settings.ollama_context_tokens,
                threads=settings.ollama_threads or None,
                keep_alive=settings.ollama_keep_alive,
            )
        except ProviderError as exc:
            logger.warning("%s Falling back to the offline mock provider.", exc.message)
            return MockLLMProvider()

    if name == "anthropic":
        from app.ai.llm.anthropic_provider import AnthropicLLMProvider

        try:
            return AnthropicLLMProvider(
                settings.anthropic_api_key,
                model=settings.llm_model,
                timeout=settings.llm_timeout_seconds,
            )
        except ProviderError as exc:
            # A missing key should degrade the demo, not break the server.
            logger.warning("%s Falling back to the offline mock provider.", exc.message)
            return MockLLMProvider()

    if name == "openai":
        from app.ai.llm.openai_provider import OpenAILLMProvider

        try:
            return OpenAILLMProvider(
                settings.openai_api_key,
                model=settings.llm_model,
                timeout=settings.llm_timeout_seconds,
            )
        except ProviderError as exc:
            logger.warning("%s Falling back to the offline mock provider.", exc.message)
            return MockLLMProvider()

    return MockLLMProvider()


def _resolve_embedding_name(settings) -> str:  # type: ignore[no-untyped-def]
    """Pick an embedder for `EMBEDDING_PROVIDER=auto`.

    Prefers a local Ollama embedding model over the hashing fallback: real
    semantic vectors are the single biggest retrieval-quality win available, and
    they cost nothing.
    """
    name = settings.embedding_provider
    if name != "auto":
        return name

    from app.ai.llm.ollama_provider import _matches, probe

    installed = probe(settings.ollama_host)
    if installed and _matches(installed, settings.ollama_embedding_model):
        return "ollama"
    return "hashing"


@lru_cache(maxsize=1)
def get_embedding_provider() -> EmbeddingProvider:
    settings = get_settings()
    name = _resolve_embedding_name(settings)

    if name == "ollama":
        from app.ai.embeddings.ollama import OllamaEmbeddingProvider

        try:
            return OllamaEmbeddingProvider(
                model=settings.ollama_embedding_model, host=settings.ollama_host
            )
        except ProviderError as exc:
            logger.warning("%s Falling back to hashing embeddings.", exc.message)

    elif name == "sentence_transformers":
        from app.ai.embeddings.remote import SentenceTransformerEmbeddingProvider

        try:
            return SentenceTransformerEmbeddingProvider(settings.embedding_model)
        except ProviderError as exc:
            logger.warning("%s Falling back to hashing embeddings.", exc.message)

    elif name == "openai":
        from app.ai.embeddings.remote import OpenAIEmbeddingProvider

        try:
            return OpenAIEmbeddingProvider(settings.openai_api_key)
        except ProviderError as exc:
            logger.warning("%s Falling back to hashing embeddings.", exc.message)

    return HashingEmbeddingProvider(settings.embedding_dim)


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    from app.db.session import session_scope

    return SQLiteVectorStore(session_scope)


def _resolve(key: str, factory):  # type: ignore[no-untyped-def]
    override = _overrides.get(key)
    return override if override is not None else factory()


def llm() -> LLMProvider:
    return _resolve("llm", get_llm_provider)  # type: ignore[return-value]


def embeddings() -> EmbeddingProvider:
    return _resolve("embeddings", get_embedding_provider)  # type: ignore[return-value]


def vectors() -> VectorStore:
    return _resolve("vector_store", get_vector_store)  # type: ignore[return-value]


def use_llm_for_auxiliary() -> bool:
    """Should memory extraction / reflection / titling spend an LLM call?

    Each of these has a heuristic implementation that costs microseconds. On a
    hosted model the LLM version is clearly better and the latency is invisible.
    On a local model it is a second full generation per turn — it roughly
    doubles the time to reply, for a quality gain the user never sees because
    the results only surface in the memory list.

    `auto` (the default) spends the call only when generation is cheap.
    """
    mode = get_settings().llm_auxiliary_tasks
    if mode == "never":
        return False
    provider = llm()
    if mode == "always":
        return provider.is_live
    return provider.is_live and not provider.is_local


def describe() -> dict[str, object]:
    """Provider snapshot for the health endpoint / dashboard footer."""
    settings = get_settings()
    provider = llm()
    embedder = embeddings()

    model = getattr(provider, "model", None) or (
        settings.llm_model if provider.is_live else "mock-twin-v1"
    )
    return {
        "llm_provider": provider.name,
        "llm_live": provider.is_live,
        "llm_model": model,
        "llm_streaming": provider.supports_streaming,
        "llm_local": provider.name == "ollama",
        "embedding_provider": embedder.name,
        "embedding_dim": embedder.dimension,
        "embedding_semantic": embedder.name != "hashing",
    }

"""Application settings.

All configuration is read from environment variables (or a `.env` file) exactly
once, at import time, and exposed through the cached :func:`get_settings`
accessor so that tests can override it via dependency injection.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]

LLMProviderName = Literal["auto", "mock", "ollama", "anthropic", "openai"]
EmbeddingProviderName = Literal[
    "auto", "hashing", "ollama", "sentence_transformers", "openai"
]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # -- Application ---------------------------------------------------------
    app_name: str = "Mnemosyne Digital Twin"
    api_v1_prefix: str = "/api/v1"
    environment: Literal["development", "test", "production"] = "development"
    debug: bool = True

    # -- Security ------------------------------------------------------------
    secret_key: str = "dev-only-insecure-secret-change-me"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60 * 24

    # -- Persistence ---------------------------------------------------------
    database_url: str = f"sqlite:///{(BACKEND_ROOT / 'data' / 'twin.db').as_posix()}"

    # -- CORS ----------------------------------------------------------------
    #: Comma-separated in the environment. Kept as a plain string because
    #: pydantic-settings JSON-decodes complex-typed fields *before* validators
    #: run, which would reject `a,b`. The parsed list is `cors_origins`.
    cors_origins_raw: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173",
        validation_alias="CORS_ORIGINS",
    )

    # -- LLM -----------------------------------------------------------------
    #: "auto" prefers a configured cloud key, then a running Ollama, then mock.
    llm_provider: LLMProviderName = "auto"
    llm_model: str = "claude-sonnet-5"
    #: The persona explicitly asks for 2-5 sentences, so a large ceiling buys
    #: nothing but generation time — which is the dominant cost on local CPU.
    llm_max_tokens: int = 320
    llm_temperature: float = 0.85
    llm_timeout_seconds: float = 600.0
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None

    # -- Ollama (local, free) ------------------------------------------------
    #: Whether memory extraction, reflection and titling may spend an LLM call.
    #: "auto" spends it only when generation is cheap (a hosted provider); on a
    #: local model it would be a second full generation per turn.
    llm_auxiliary_tasks: Literal["auto", "always", "never"] = "auto"

    ollama_host: str = "http://localhost:11434"
    #: 3B default: it fits comfortably in 8 GB of RAM, which an 8B model does
    #: not. Set OLLAMA_MODEL=llama3.1 if you have 16 GB or a real GPU.
    ollama_model: str = "llama3.2"
    ollama_embedding_model: str = "nomic-embed-text"
    #: 0 = auto-detect physical cores. Generation is memory-bandwidth bound, so
    #: using every logical thread is slower than using one per physical core.
    ollama_threads: int = 0
    #: How long Ollama keeps the model resident after a request. Reloading on a
    #: swapping machine costs tens of seconds.
    ollama_keep_alive: str = "30m"
    #: Context window. Every token here occupies KV cache; on a machine that is
    #: already short on RAM, an oversized context is what pushes inference into
    #: swap and turns 10 tok/s into 0.2 tok/s.
    ollama_context_tokens: int = 2048

    # -- Embeddings ----------------------------------------------------------
    embedding_provider: EmbeddingProviderName = "auto"
    embedding_dim: int = 384
    embedding_model: str = "all-MiniLM-L6-v2"

    # -- Memory retrieval ----------------------------------------------------
    #: Each retrieved memory is prompt tokens the model must read before it can
    #: answer. Five well-ranked memories beat eight mediocre ones, and cost less.
    memory_top_k: int = 5
    memory_candidate_pool: int = 200
    memory_weight_semantic: float = 0.55
    memory_weight_recency: float = 0.15
    memory_weight_importance: float = 0.20
    memory_weight_keyword: float = 0.10
    memory_recency_halflife_hours: float = 168.0
    memory_min_score: float = 0.05

    # -- Conversation --------------------------------------------------------
    chat_history_turns: int = 6
    """How many recent messages of the *current* conversation are replayed verbatim.

    Anything older is only reachable through long-term memory retrieval — that
    boundary is what makes the memory system observable rather than decorative.
    """

    # -- Reflection ----------------------------------------------------------
    reflection_enabled: bool = True
    reflection_importance_threshold: float = 6.0
    reflection_min_memories: int = 12

    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins_raw.split(",") if origin.strip()]

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")

    @property
    def retrieval_weights(self) -> dict[str, float]:
        return {
            "semantic": self.memory_weight_semantic,
            "recency": self.memory_weight_recency,
            "importance": self.memory_weight_importance,
            "keyword": self.memory_weight_keyword,
        }

    def ensure_data_dir(self) -> None:
        """Create the SQLite parent directory if it does not exist yet."""
        if not self.is_sqlite:
            return
        raw = self.database_url.split("///", 1)[-1]
        if raw == ":memory:" or not raw:
            return
        path = Path(raw)
        if not path.is_absolute():
            path = BACKEND_ROOT / path
        path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_data_dir()
    return settings

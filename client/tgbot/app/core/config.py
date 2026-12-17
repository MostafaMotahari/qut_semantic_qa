"""
Centralised settings — loaded from environment variables (or .env).
"""

from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Telegram ────────────────────────────────────────────────────────────
    bot_token: str = Field(..., alias="BOT_TOKEN")

    # ── Database (tgbot's own DB on the shared Postgres instance) ───────────
    db_host: str = Field("postgres", alias="DB_HOST")
    db_port: int = Field(5432, alias="DB_PORT")
    db_user: str = Field("postgres", alias="DB_USER")
    db_password: str = Field("postgres", alias="DB_PASSWORD")
    db_name: str = Field("tgbot", alias="DB_NAME")

    # ── AI Data DB (read-only — semantic search against the archive) ─────────
    ai_db_host: str = Field("postgres", alias="AI_DB_HOST")
    ai_db_port: int = Field(5432, alias="AI_DB_PORT")
    ai_db_user: str = Field("postgres", alias="AI_DB_USER")
    ai_db_password: str = Field("postgres", alias="AI_DB_PASSWORD")
    ai_db_name: str = Field("datasets", alias="AI_DB_NAME")

    # ── Redis (broker + FSM storage) ─────────────────────────────────────────
    redis_host: str = Field("redis", alias="REDIS_HOST")
    redis_port: int = Field(6379, alias="REDIS_PORT")
    redis_password: str | None = Field(None, alias="REDIS_PASSWORD")

    # ── TaskIQ ──────────────────────────────────────────────────────────────
    taskiq_concurrency: int = Field(20, alias="TASKIQ_CONCURRENCY")

    # ── Backend API (read-only queries against the semantic pipeline) ────────
    backend_api_url: str = Field("http://backend:8000", alias="BACKEND_API_URL")

    # ── TaskIQ Dashboard ─────────────────────────────────────────────────────
    taskiq_dashboard_url: str = Field("http://taskiq-dashboard:8000", alias="TASKIQ_DASHBOARD_URL")
    taskiq_dashboard_token: str = Field("changeme", alias="TASKIQ_DASHBOARD_TOKEN")

    # ── Decider / Pruning Model (routed via llm-proxy by default) ────────────
    decider_url: str = Field(
        "http://llm-proxy:8000/v1/systemone",
        validation_alias=AliasChoices("DECIDER_URL", "DECIDER_MODEL_URL", "MIZAN_DECIDER_URL", "MIZAN_URL"),
    )
    decider_model: str | None = Field(
        "general",
        validation_alias=AliasChoices("DECIDER_MODEL", "DECIDER_MODEL_NAME", "MIZAN_DECIDER_MODEL", "MIZAN_MODEL"),
    )

    # ── Diba-Embed Model (internal CPU endpoint, OpenAI schema) ───────────────
    diba_embed_url: str = Field(
        "http://diba-embed:8080/v1/embeddings",
        alias="DIBA_EMBED_URL",
    )

    # ── Text Generation / Chat Model (OpenAI schema, LLM proxy, local CPU, or external LLM) ──
    chat_url: str = Field(
        "http://llm-proxy:8000/v1/chat/completions",
        validation_alias=AliasChoices("CHAT_URL", "CHAT_MODEL_URL", "LLM_URL", "TEXT_GEN_URL", "IBNSINA_CHAT_URL"),
    )
    chat_model: str = Field(
        "general",
        validation_alias=AliasChoices("CHAT_MODEL", "CHAT_MODEL_NAME", "LLM_MODEL", "IBNSINA_CHAT_MODEL"),
    )

    # ── Query Planner & Claim-Graph RAG Settings ─────────────────────────────
    planner_url: str = Field(
        "http://llm-proxy:8000/v1/chat/completions",
        validation_alias=AliasChoices("PLANNER_URL", "PLANNER_MODEL_URL"),
    )
    planner_model: str = Field(
        "gemini-2.5-flash",
        validation_alias=AliasChoices("PLANNER_MODEL", "PLANNER_MODEL_NAME"),
    )
    planner_mode: Literal["adaptive", "always_llm", "deterministic_only"] = Field(
        "adaptive",
        alias="PLANNER_MODE",
    )
    planner_timeout_sec: float = Field(25.0, alias="PLANNER_TIMEOUT_SEC")
    planner_api_key: str | None = Field(
        None,
        validation_alias=AliasChoices("PLANNER_API_KEY", "PLANNER_MODEL_API_KEY"),
    )
    ambiguity_mode: Literal["interactive", "partition"] = Field(
        "interactive",
        alias="AMBIGUITY_MODE",
    )
    catalog_refresh_ttl_sec: int = Field(1800, alias="CATALOG_REFRESH_TTL_SEC")
    catalog_cache_dir: str = Field("/tmp/qut_rag_catalog_cache", alias="CATALOG_CACHE_DIR")
    use_decider_on_borderline: bool = Field(True, alias="USE_DECIDER_ON_BORDERLINE")

    # ── Stage 0B: Pre-Pipeline Intake Gate ──────────────────────────────────
    enable_intake_gate: bool = Field(True, alias="ENABLE_INTAKE_GATE")
    intake_gate_mode: Literal["auto", "chat", "decider"] = Field(
        "auto",
        alias="INTAKE_GATE_MODE",
    )
    intake_gate_url: str | None = Field(None, alias="INTAKE_GATE_URL")
    intake_gate_model: str | None = Field(None, alias="INTAKE_GATE_MODEL")
    intake_gate_api_key: str | None = Field(None, alias="INTAKE_GATE_API_KEY")
    intake_gate_timeout_sec: float = Field(10.0, alias="INTAKE_GATE_TIMEOUT_SEC")

    # ── Search & Retrieval Settings ──────────────────────────────────────────
    top_n_results: int = Field(
        8,
        validation_alias=AliasChoices("TOP_N_RESULTS", "TOP_N", "VECTOR_SEARCH_LIMIT", "SEARCH_TOP_N"),
    )

    # ── Optional API Keys for Pipelines (external APIs or proxies) ───────────
    # All are nullable; local CPU containers require no key.
    diba_embed_api_key: str | None = Field(
        None,
        validation_alias=AliasChoices("DIBA_EMBED_API_KEY", "EMBED_API_KEY", "EMBEDDER_API_KEY"),
    )
    decider_api_key: str | None = Field(
        None,
        validation_alias=AliasChoices("DECIDER_API_KEY", "DECIDER_MODEL_API_KEY", "MIZAN_DECIDER_API_KEY"),
    )
    chat_api_key: str | None = Field(
        None,
        validation_alias=AliasChoices("CHAT_API_KEY", "CHAT_MODEL_API_KEY", "LLM_API_KEY", "TEXT_GEN_API_KEY", "OPENAI_API_KEY", "IBNSINA_CHAT_API_KEY"),
    )
    # Global fallback API key if individual ones are not set
    api_key: str | None = Field(
        None,
        validation_alias=AliasChoices("API_KEY", "GLOBAL_API_KEY"),
    )

    @property
    def mizan_decider_url(self) -> str:
        """Backward-compatibility alias for decider_url."""
        return self.decider_url

    @property
    def mizan_decider_model(self) -> str | None:
        """Backward-compatibility alias for decider_model."""
        return self.decider_model

    @property
    def mizan_decider_api_key(self) -> str | None:
        """Backward-compatibility alias for decider_api_key."""
        return self.decider_api_key

    @property
    def ibnsina_chat_url(self) -> str:
        """Backward-compatibility alias for chat_url."""
        return self.chat_url

    @property
    def ibnsina_chat_model(self) -> str:
        """Backward-compatibility alias for chat_model."""
        return self.chat_model

    @property
    def ibnsina_chat_api_key(self) -> str | None:
        """Backward-compatibility alias for chat_api_key."""
        return self.chat_api_key

    @property
    def effective_embed_api_key(self) -> str | None:
        """API key for the embedding pipeline, falling back to global api_key."""
        return self.diba_embed_api_key or self.api_key

    @property
    def effective_decider_api_key(self) -> str | None:
        """API key for the decider pipeline, falling back to global api_key."""
        return self.decider_api_key or self.api_key

    @property
    def effective_chat_api_key(self) -> str | None:
        """API key for the text generation pipeline, falling back to global api_key."""
        return self.chat_api_key or self.api_key

    @property
    def effective_planner_api_key(self) -> str | None:
        """API key for the query planner model, falling back to chat_api_key / api_key."""
        return self.planner_api_key or self.chat_api_key or self.api_key

    @property
    def effective_intake_gate_api_key(self) -> str | None:
        """API key for Stage 0B intake gate, falling back to decider/planner/chat/global keys."""
        if self.intake_gate_api_key:
            return self.intake_gate_api_key
        url_l = (self.intake_gate_url or "").lower()
        model_l = (self.intake_gate_model or "").lower()
        wants_decider = self.intake_gate_mode == "decider" or (
            self.intake_gate_mode == "auto"
            and (
                "/systemone" in url_l
                or "/decisions" in url_l
                or any(tok in model_l for tok in ("decision", "mizan", "jev"))
            )
        )
        if wants_decider:
            return self.effective_decider_api_key
        return self.effective_planner_api_key

    @property
    def db_url(self) -> str:
        return (
            f"asyncpg://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )

    @property
    def ai_db_url(self) -> str:
        return (
            f"asyncpg://{self.ai_db_user}:{self.ai_db_password}"
            f"@{self.ai_db_host}:{self.ai_db_port}/{self.ai_db_name}"
        )

    @property
    def redis_url(self) -> str:
        auth = f":{self.redis_password}@" if self.redis_password else ""
        return f"redis://{auth}{self.redis_host}:{self.redis_port}"

    @property
    def chat_base_url(self) -> str:
        """Base URL for OpenAI SDK client (e.g. http://ibnsina-chat:8080/v1 or https://api.openai.com/v1)."""
        url = self.chat_url.rstrip("/")
        if url.endswith("/chat/completions"):
            return url[:-len("/chat/completions")]
        return url

    @property
    def ibnsina_base_url(self) -> str:
        """Backward-compatibility alias for chat_base_url."""
        return self.chat_base_url


# Single shared instance — import this everywhere.
settings = Settings()

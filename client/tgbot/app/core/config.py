"""
Centralised settings — loaded from environment variables (or .env).
"""

from pydantic import Field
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

    # ── Mizan Decider Model (internal CPU endpoint) ──────────────────────────
    mizan_decider_url: str = Field(
        "http://mizan-decider:8080/v1/systemone",
        alias="MIZAN_DECIDER_URL",
    )

    # ── Diba-Embed Model (internal CPU endpoint, OpenAI schema) ───────────────
    diba_embed_url: str = Field(
        "http://diba-embed:8080/v1/embeddings",
        alias="DIBA_EMBED_URL",
    )

    # ── IbnSina-3B Chat Model (internal CPU endpoint, OpenAI schema) ─────────
    ibnsina_chat_url: str = Field(
        "http://ibnsina-chat:8080/v1/chat/completions",
        alias="IBNSINA_CHAT_URL",
    )

    # ── Optional API Key for model endpoints (e.g. Cloudflare / Colab) ───────
    api_key: str | None = Field(None, alias="API_KEY")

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
    def ibnsina_base_url(self) -> str:
        """Base URL for OpenAI SDK client (e.g. http://ibnsina-chat:8080/v1)."""
        url = self.ibnsina_chat_url.rstrip("/")
        if url.endswith("/chat/completions"):
            return url[:-len("/chat/completions")]
        return url


# Single shared instance — import this everywhere.
settings = Settings()

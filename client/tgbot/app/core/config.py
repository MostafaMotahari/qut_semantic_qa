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

    @property
    def db_url(self) -> str:
        return (
            f"asyncpg://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )

    @property
    def redis_url(self) -> str:
        auth = f":{self.redis_password}@" if self.redis_password else ""
        return f"redis://{auth}{self.redis_host}:{self.redis_port}"


# Single shared instance — import this everywhere.
settings = Settings()

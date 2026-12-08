from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables.

    All environment variables are prefixed with LLM_PROXY_.
    """

    DATABASE_URL: str = "postgres://postgres:postgres@postgres:5432/llm_proxy"
    MAX_RETRIES: int = 3
    DEFAULT_TIMEOUT: int = 120

    # Per-key TPM / RPM pacing & cooldown defaults (0 = no proactive limit unless configured on section)
    DEFAULT_TPM_LIMIT: int = 0
    DEFAULT_RPM_LIMIT: int = 0
    TPM_COOLDOWN_SECONDS: int = 60
    MAX_COOLDOWN_SECONDS: int = 180
    RPD_COOLDOWN_SECONDS: int = 3600
    AUTH_ERROR_COOLDOWN_SECONDS: int = 1800
    TRANSIENT_COOLDOWN_SECONDS: int = 10
    PROXY_FAILURE_COOLDOWN_SECONDS: int = 120
    TPM_PACING_WAIT_SECONDS: float = 5.0
    COOLDOWN_WAIT_MAX_SECONDS: float = 0.0

    class Config:
        env_prefix = "LLM_PROXY_"

    @property
    def tortoise_db_url(self) -> str:
        """Ensure connection string format is compatible with Tortoise ORM."""
        url = self.DATABASE_URL
        if url.startswith("postgresql+asyncpg://"):
            return "postgres://" + url[len("postgresql+asyncpg://") :]
        elif url.startswith("postgres+asyncpg://"):
            return "postgres://" + url[len("postgres+asyncpg://") :]
        return url


settings = Settings()

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables.

    All environment variables are prefixed with LLM_PROXY_.
    """

    DATABASE_URL: str = "postgres://postgres:postgres@postgres:5432/llm_proxy"
    MAX_RETRIES: int = 3
    DEFAULT_TIMEOUT: int = 60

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

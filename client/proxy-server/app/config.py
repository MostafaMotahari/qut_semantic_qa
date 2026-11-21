from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables.

    All environment variables are prefixed with ``LLM_PROXY_``.
    """

    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@postgres:5432/llm_proxy"
    MAX_RETRIES: int = 3
    DEFAULT_TIMEOUT: int = 60

    class Config:
        env_prefix = "LLM_PROXY_"


settings = Settings()

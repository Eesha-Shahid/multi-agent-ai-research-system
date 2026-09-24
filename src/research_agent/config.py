"""Central configuration, loaded once from environment variables and .env."""

from functools import lru_cache

from pydantic import SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from .exceptions import ConfigError


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Secrets
    # mistral_api_key: SecretStr
    groq_api_key: SecretStr
    tavily_api_key: SecretStr

    # LLM
    # model_name: str = "mistral-small-latest"
    model_name: str = "openai/gpt-oss-120b"
    temperature: float = 0.0
    llm_max_retries: int = 3               # network errors (retried by the Mistral client)
    llm_rate_limit_retries: int = 4        # 429 and temporary server errors (retried by us)
    llm_requests_per_second: float = 1.0   # client-side pacing to stay under the rate limit

    # Search
    max_search_results: int = 5
    snippet_chars: int = 300

    # Reading / scraping
    reader_candidate_sources: int = 5
    scrape_timeout: float = 8.0
    scrape_max_chars: int = 3000


@lru_cache
def get_settings() -> Settings:
    """Return cached settings, with a friendly error if something is missing."""
    try:
        return Settings()
    except ValidationError as exc:
        fields = sorted({str(err["loc"][0]).upper() for err in exc.errors()})
        raise ConfigError(
            f"Missing or invalid settings: {', '.join(fields)}. Check your .env file."
        ) from exc

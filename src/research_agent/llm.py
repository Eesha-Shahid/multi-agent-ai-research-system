"""Lazily created, cached clients. Nothing connects at import time."""

from functools import lru_cache

from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_groq import ChatGroq
from tavily import TavilyClient

from .config import get_settings


@lru_cache
def get_llm() -> ChatGroq:
    s = get_settings()
    return ChatGroq(
        model=s.model_name,
        temperature=s.temperature,
        api_key=s.groq_api_key.get_secret_value(),
        max_retries=s.llm_max_retries,
        rate_limiter=InMemoryRateLimiter(
            requests_per_second=1.0, check_every_n_seconds=0.1, max_bucket_size=1
        ),
    )


@lru_cache
def get_tavily() -> TavilyClient:
    return TavilyClient(api_key=get_settings().tavily_api_key.get_secret_value())
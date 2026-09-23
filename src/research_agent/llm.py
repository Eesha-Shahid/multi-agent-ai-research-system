"""Lazily created, cached clients. Nothing connects at import time."""

from functools import lru_cache

from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_mistralai import ChatMistralAI
from tavily import TavilyClient

from .config import get_settings


@lru_cache
def get_llm() -> ChatMistralAI:
    s = get_settings()
    return ChatMistralAI(
        model=s.model_name,
        temperature=s.temperature,
        api_key=s.mistral_api_key.get_secret_value(),
        max_retries=s.llm_max_retries,
        # One shared limiter: the client is cached, so every agent, the writer and
        # the critic queue behind the same budget instead of bursting past the limit.
        rate_limiter=InMemoryRateLimiter(
            requests_per_second=s.llm_requests_per_second,
            check_every_n_seconds=0.1,
            max_bucket_size=1,
        ),
    )


@lru_cache
def get_tavily() -> TavilyClient:
    return TavilyClient(api_key=get_settings().tavily_api_key.get_secret_value())

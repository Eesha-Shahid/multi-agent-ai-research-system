"""Retry and rate-limit handling shared by every LLM call.

langchain-mistralai only retries network errors, so a 429 ("Rate limit exceeded")
fails instantly. This module adds:
  - is_rate_limit_error / is_retryable: recognise rate limits and temporary server errors
  - llm_retrying(): a tenacity policy with exponential backoff for chains
  - model_retry_middleware(): the same policy for create_agent agents
"""

import logging

import httpx
from langchain.agents.middleware import ModelRetryMiddleware
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from .config import get_settings
from .exceptions import StreamInterruptedError

logger = logging.getLogger(__name__)

RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def _chain(exc: BaseException):
    """Yield the exception and everything it was raised from."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def _status_code(exc: BaseException) -> int | None:
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None)
    return code if isinstance(code, int) else None


def is_rate_limit_error(exc: BaseException) -> bool:
    for e in _chain(exc):
        if _status_code(e) == 429:
            return True
        text = str(e).lower()
        if "429" in text or "rate limit" in text or "rate_limited" in text:
            return True
    return False


def is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, StreamInterruptedError):
        return False  # text was already shown; retrying would duplicate it
    if is_rate_limit_error(exc):
        return True
    for e in _chain(exc):
        if _status_code(e) in RETRYABLE_STATUS or isinstance(e, httpx.TransportError):
            return True
    return False


def _log_retry(retry_state) -> None:
    exc = retry_state.outcome.exception()
    reason = "rate limited" if is_rate_limit_error(exc) else type(exc).__name__
    logger.warning(
        "LLM call %s; retrying in %.1fs (attempt %d)",
        reason, retry_state.next_action.sleep, retry_state.attempt_number,
    )


def llm_retrying() -> Retrying:
    """Retry policy for plain chain calls (writer, critic)."""
    return Retrying(
        retry=retry_if_exception(is_retryable),
        wait=wait_exponential_jitter(initial=2, max=30),
        stop=stop_after_attempt(get_settings().llm_rate_limit_retries + 1),
        before_sleep=_log_retry,
        reraise=True,
    )


def model_retry_middleware() -> ModelRetryMiddleware:
    """The same policy for create_agent agents (searcher, reader)."""
    return ModelRetryMiddleware(
        max_retries=get_settings().llm_rate_limit_retries,
        retry_on=is_retryable,
        on_failure="error",
        initial_delay=2.0,
        backoff_factor=2.0,
        max_delay=30.0,
    )

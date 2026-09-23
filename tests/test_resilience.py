import httpx
import pytest

from research_agent.agents import writer
from research_agent.exceptions import PipelineError, StreamInterruptedError
from research_agent.resilience import is_rate_limit_error, is_retryable, llm_retrying


def _http_error(status: int) -> httpx.HTTPStatusError:
    """Shaped like the error langchain-mistralai raises."""
    request = httpx.Request("POST", "https://api.mistral.ai/v1/chat/completions")
    response = httpx.Response(status, request=request, text='{"message":"Rate limit exceeded"}')
    return httpx.HTTPStatusError(f"Error response {status} while fetching", request=request, response=response)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    """Keep backoff from slowing the tests down."""
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda s: None)


def test_detects_429_through_the_exception_chain():
    try:
        try:
            raise _http_error(429)
        except httpx.HTTPStatusError as exc:
            raise PipelineError("Search Agent", str(exc)) from exc
    except PipelineError as wrapped:
        assert is_rate_limit_error(wrapped)


def test_classifies_what_is_worth_retrying():
    assert is_retryable(_http_error(429))
    assert is_retryable(_http_error(503))
    assert not is_retryable(_http_error(401))  # a bad key won't fix itself
    assert not is_retryable(ValueError("bad input"))
    assert not is_retryable(StreamInterruptedError("half-streamed"))


def test_retry_policy_recovers_after_rate_limits():
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise _http_error(429)
        return "ok"

    assert llm_retrying()(flaky) == "ok"
    assert calls["n"] == 3


def test_retry_policy_gives_up_eventually():
    def always_limited():
        raise _http_error(429)

    with pytest.raises(httpx.HTTPStatusError):
        llm_retrying()(always_limited)


class _FakeChain:
    """Fails with 429 on the first `fail_first` calls, and optionally mid-stream."""

    def __init__(self, fail_first=0, fail_mid_stream=False):
        self.calls, self.fail_first, self.fail_mid_stream = 0, fail_first, fail_mid_stream

    def stream(self, inputs):
        self.calls += 1
        if self.calls <= self.fail_first:
            raise _http_error(429)
        yield "Hello "
        if self.fail_mid_stream:
            raise _http_error(429)
        yield "world"


def _write(monkeypatch, chain):
    monkeypatch.setattr(writer, "get_writer_chain", lambda: chain)
    tokens = []
    text = writer.write_report(topic="t", search_summary="s", scraped_content="c", sources=[], on_token=tokens.append)
    return text, tokens


def test_writer_retries_a_rate_limit_before_streaming_starts(monkeypatch):
    chain = _FakeChain(fail_first=2)
    text, tokens = _write(monkeypatch, chain)
    assert text == "Hello world"
    assert tokens == ["Hello ", "world"]  # nothing duplicated
    assert chain.calls == 3


def test_writer_does_not_retry_once_text_was_shown(monkeypatch):
    chain = _FakeChain(fail_mid_stream=True)
    with pytest.raises(StreamInterruptedError):
        _write(monkeypatch, chain)
    assert chain.calls == 1

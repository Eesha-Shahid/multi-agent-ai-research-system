"""Writer: turns the gathered research into a Markdown report (optionally streamed)."""

from collections.abc import Callable
from functools import lru_cache

from langchain_core.output_parsers import StrOutputParser

from ..exceptions import StreamInterruptedError
from ..llm import get_llm
from ..prompts import WRITER_PROMPT
from ..resilience import llm_retrying
from ..schemas import Source
from ..tools import format_sources

NO_SCRAPE_NOTE = "(No page could be read in depth. Rely on the search findings.)"


@lru_cache(maxsize=1)
def get_writer_chain():
    return WRITER_PROMPT | get_llm() | StrOutputParser()


def _stream_once(inputs: dict, on_token: Callable[[str], None]) -> str:
    parts: list[str] = []
    try:
        for chunk in get_writer_chain().stream(inputs):
            parts.append(chunk)
            on_token(chunk)
    except Exception as exc:
        if parts:  # text already reached the user: don't retry and duplicate it
            raise StreamInterruptedError(f"The report stream stopped part-way: {exc}") from exc
        raise
    return "".join(parts)


def write_report(
    *,
    topic: str,
    search_summary: str,
    scraped_content: str,
    sources: list[Source],
    on_token: Callable[[str], None] | None = None,
) -> str:
    """Write the report. If on_token is given, tokens are streamed to it as they arrive.
    Rate limits are retried with backoff as long as no text has been streamed yet."""
    inputs = {
        "topic": topic,
        "search_summary": search_summary,
        "scraped_content": scraped_content or NO_SCRAPE_NOTE,
        "sources": format_sources(sources),
    }
    if on_token is None:
        return llm_retrying()(get_writer_chain().invoke, inputs)
    return llm_retrying()(_stream_once, inputs, on_token)

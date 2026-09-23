"""Writer: turns the gathered research into a Markdown report (optionally streamed)."""

from collections.abc import Callable
from functools import lru_cache

from langchain_core.output_parsers import StrOutputParser

from ..llm import get_llm
from ..prompts import WRITER_PROMPT
from ..schemas import Source
from ..tools import format_sources

NO_SCRAPE_NOTE = "(No page could be read in depth. Rely on the search findings.)"


@lru_cache(maxsize=1)
def get_writer_chain():
    return WRITER_PROMPT | get_llm() | StrOutputParser()


def write_report(
    *,
    topic: str,
    search_summary: str,
    scraped_content: str,
    sources: list[Source],
    on_token: Callable[[str], None] | None = None,
) -> str:
    """Write the report. If on_token is given, tokens are streamed to it as they arrive."""
    inputs = {
        "topic": topic,
        "search_summary": search_summary,
        "scraped_content": scraped_content or NO_SCRAPE_NOTE,
        "sources": format_sources(sources),
    }
    chain = get_writer_chain()
    if on_token is None:
        return chain.invoke(inputs)

    parts: list[str] = []
    for chunk in chain.stream(inputs):
        parts.append(chunk)
        on_token(chunk)
    return "".join(parts)

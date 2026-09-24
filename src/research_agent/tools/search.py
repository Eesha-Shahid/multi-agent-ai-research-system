"""Web search via Tavily.

The tool uses response_format="content_and_artifact": the LLM sees readable text,
while the structured Source list travels alongside as the ToolMessage artifact.
That way the real URLs never depend on the LLM repeating them correctly.
"""

import logging

from langchain_core.tools import BaseTool, tool
from tenacity import retry, stop_after_attempt, wait_exponential

from ..config import get_settings
from ..llm import get_tavily
from ..schemas import Source

logger = logging.getLogger(__name__)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)
def _tavily_search(query: str, max_results: int) -> dict:
    return get_tavily().search(query=query, max_results=max_results)


def search_sources(query: str, max_results: int) -> list[Source]:
    """Plain search function (no LLM). Raises if Tavily keeps failing."""
    snippet_chars = get_settings().snippet_chars
    response = _tavily_search(query, max_results)
    return [
        Source(
            title=r.get("title") or "Untitled",
            url=r["url"],
            snippet=(r.get("content") or "")[:snippet_chars],
        )
        for r in response.get("results", [])
        if r.get("url")
    ]


def format_sources(sources: list[Source]) -> str:
    """Render sources as a numbered block for prompts."""
    return "\n\n".join(
        f"[{i}] {s.title}\nURL: {s.url}\nSnippet: {s.snippet}"
        for i, s in enumerate(sources, start=1)
    )


def make_web_search_tool(max_results: int) -> BaseTool:
    """Build the web_search tool with a configurable number of results."""

    @tool(response_format="content_and_artifact")
    def web_search(query: str = "") -> tuple[str, list[dict]]:
        """Search the web for recent and reliable information on a topic. Returns titles, URLs and snippets."""
        if not query.strip():
            return (
                'Error: web_search needs a "query" string, for example {"query": "solid-state batteries"}. '
                "There is no browser, so results cannot be opened by id. Search again with a new query instead.",
                [],
            )
        try:
            sources = search_sources(query, max_results)
        except Exception as exc:  # the agent should see the failure, not crash
            logger.warning("web_search failed for %r: %s", query, exc)
            return f"Search failed: {exc}", []
        if not sources:
            return "No results found. Try a different query.", []
        return format_sources(sources), [s.model_dump() for s in sources]

    return web_search

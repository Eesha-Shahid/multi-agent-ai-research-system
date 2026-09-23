"""Search agent: runs web searches and returns a brief plus structured sources."""

from functools import lru_cache

from langchain.agents import create_agent

from ..exceptions import NoSourcesFoundError
from ..llm import get_llm
from ..resilience import model_retry_middleware
from ..prompts import SEARCHER_SYSTEM_PROMPT, SEARCHER_TASK
from ..schemas import Source
from ..tools import make_web_search_tool
from .messages import final_text, tool_artifacts


@lru_cache(maxsize=8)
def build_search_agent(max_results: int):
    return create_agent(
        model=get_llm(),
        tools=[make_web_search_tool(max_results)],
        system_prompt=SEARCHER_SYSTEM_PROMPT,
        middleware=[model_retry_middleware()],
    )


def run_search(topic: str, max_results: int) -> tuple[str, list[Source]]:
    """Return (summary, sources). Raises NoSourcesFoundError if nothing usable came back."""
    agent = build_search_agent(max_results)
    result = agent.invoke({"messages": [("user", SEARCHER_TASK.format(topic=topic))]})

    seen: set[str] = set()
    sources: list[Source] = []
    for batch in tool_artifacts(result["messages"], "web_search"):
        for item in batch:
            if item["url"] not in seen:
                seen.add(item["url"])
                sources.append(Source(**item))

    if not sources:
        raise NoSourcesFoundError(f"No sources found for {topic!r}.")
    return final_text(result), sources

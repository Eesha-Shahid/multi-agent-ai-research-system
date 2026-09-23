"""Reader agent: picks the best source, scrapes it and extracts the substance."""

from functools import lru_cache

from langchain.agents import create_agent

from ..config import get_settings
from ..exceptions import ScrapeFailedError
from ..llm import get_llm
from ..resilience import model_retry_middleware
from ..prompts import READER_SYSTEM_PROMPT, READER_TASK
from ..schemas import Source
from ..tools import format_sources, scrape_url
from .messages import final_text, tool_artifacts


@lru_cache(maxsize=1)
def build_reader_agent():
    return create_agent(
        model=get_llm(),
        tools=[scrape_url],
        system_prompt=READER_SYSTEM_PROMPT,
        middleware=[model_retry_middleware()],
    )


def run_reader(topic: str, sources: list[Source]) -> tuple[str, str]:
    """Return (extracted_content, scraped_url). Raises ScrapeFailedError if every scrape failed."""
    candidates = sources[: get_settings().reader_candidate_sources]
    task = READER_TASK.format(topic=topic, sources=format_sources(candidates))
    result = build_reader_agent().invoke({"messages": [("user", task)]})

    successes = [a for a in tool_artifacts(result["messages"], "scrape_url") if a.get("ok")]
    if not successes:
        raise ScrapeFailedError("Could not scrape any of the candidate sources.")
    return final_text(result), successes[-1]["url"]

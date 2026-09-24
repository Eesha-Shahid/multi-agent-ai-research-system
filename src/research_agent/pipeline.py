"""Orchestrates the four agents and reports progress through callbacks.

The pipeline knows nothing about the CLI or Streamlit. Callers pass:
  on_step(StepEvent)      -> called when a step starts, finishes, fails or is skipped
  on_report_token(str)    -> called with each streamed token of the report

Failure policy:
  search, writer  -> required: a failure stops the run (raises PipelineError)
  reader, critic  -> optional: a failure is recorded in state.errors and the run continues
"""

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from .agents import review_report, run_reader, run_search, write_report
from .config import get_settings
from .exceptions import PipelineError
from .schemas import AgentName, ResearchState, StepEvent, StepStatus

logger = logging.getLogger(__name__)

StepCallback = Callable[[StepEvent], None]
TokenCallback = Callable[[str], None]


@dataclass(frozen=True)
class ResearchOptions:
    max_sources: int | None = None  # None -> MAX_SEARCH_RESULTS from settings
    run_critic: bool = True


@dataclass
class _StepContext:
    message: str = ""


@contextmanager
def _step(
    agent: AgentName, state: ResearchState, emit: StepCallback, *, required: bool
) -> Iterator[_StepContext]:
    ctx = _StepContext()
    emit(StepEvent(agent=agent, status=StepStatus.RUNNING))
    start = time.perf_counter()
    try:
        yield ctx
    except Exception as exc:
        elapsed = time.perf_counter() - start
        state.timings[agent.value] = elapsed
        state.errors[agent.value] = str(exc)
        logger.exception("%s failed after %.1fs", agent.label, elapsed)
        emit(StepEvent(agent=agent, status=StepStatus.FAILED, message=str(exc), elapsed=elapsed))
        if required:
            raise PipelineError(agent.label, str(exc)) from exc
        # optional step: swallow the error and let the pipeline continue
    else:
        elapsed = time.perf_counter() - start
        state.timings[agent.value] = elapsed
        logger.info("%s done in %.1fs", agent.label, elapsed)
        emit(StepEvent(agent=agent, status=StepStatus.DONE, message=ctx.message, elapsed=elapsed))


def _noop(_: StepEvent) -> None:
    pass


def run_research_pipeline(
    topic: str,
    options: ResearchOptions | None = None,
    on_step: StepCallback | None = None,
    on_report_token: TokenCallback | None = None,
) -> ResearchState:
    topic = topic.strip()
    if not topic:
        raise ValueError("Research topic must not be empty.")

    options = options or ResearchOptions()
    max_sources = options.max_sources or get_settings().max_search_results
    emit = on_step or _noop
    state = ResearchState(topic=topic)
    logger.info("Starting research on %r", topic)

    with _step(AgentName.SEARCH, state, emit, required=True) as step:
        state.search_summary, state.sources = run_search(topic, max_sources)
        step.message = f"Found {len(state.sources)} sources"

    with _step(AgentName.READER, state, emit, required=False) as step:
        state.scraped_content, state.scraped_url = run_reader(topic, state.sources)
        step.message = f"Read {state.scraped_url}"

    with _step(AgentName.WRITER, state, emit, required=True) as step:
        state.report = write_report(
            topic=topic,
            search_summary=state.search_summary,
            scraped_content=state.scraped_content,
            sources=state.sources,
            on_token=on_report_token,
        )
        step.message = f"Drafted ~{len(state.report.split())} words"

    if options.run_critic:
        with _step(AgentName.CRITIC, state, emit, required=False) as step:
            state.critique = review_report(state.report)
            step.message = f"Score {state.critique.score:g}/10"
    else:
        emit(StepEvent(agent=AgentName.CRITIC, status=StepStatus.SKIPPED, message="Critic disabled"))

    logger.info("Research finished in %.1fs", state.total_time)
    return state

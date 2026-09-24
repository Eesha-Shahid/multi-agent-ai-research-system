"""Typed data models shared by the pipeline, CLI and UI."""

from enum import Enum

from pydantic import BaseModel, Field


class AgentName(str, Enum):
    SEARCH = "search"
    READER = "reader"
    WRITER = "writer"
    CRITIC = "critic"

    @property
    def label(self) -> str:
        return _AGENT_LABELS[self.value]


_AGENT_LABELS = {
    "search": "Search Agent",
    "reader": "Reader Agent",
    "writer": "Writer",
    "critic": "Critic",
}


class StepStatus(str, Enum):
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


class StepEvent(BaseModel):
    """Emitted by the pipeline whenever a step starts, finishes or fails."""

    agent: AgentName
    status: StepStatus
    message: str = ""
    elapsed: float | None = None


class Source(BaseModel):
    title: str
    url: str
    snippet: str = ""


class Critique(BaseModel):
    score: float = Field(ge=0, le=10, description="Overall quality score out of 10, e.g. 7.5.")
    strengths: list[str] = Field(description="Specific strengths of the report.")
    improvements: list[str] = Field(description="Specific, actionable areas to improve.")
    verdict: str = Field(description="A one-line overall verdict.")


class ResearchState(BaseModel):
    """Everything produced by one pipeline run."""

    topic: str
    search_summary: str = ""
    sources: list[Source] = Field(default_factory=list)
    scraped_url: str | None = None
    scraped_content: str = ""
    report: str = ""
    critique: Critique | None = None
    timings: dict[str, float] = Field(default_factory=dict)
    errors: dict[str, str] = Field(default_factory=dict)

    @property
    def total_time(self) -> float:
        return sum(self.timings.values())

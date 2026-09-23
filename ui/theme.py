"""Visual identity: one accent colour, icon, and plain-language role per agent."""

from dataclasses import dataclass

from research_agent import AgentName


@dataclass(frozen=True)
class AgentStyle:
    name: str
    color: str
    role: str
    working: str  # shown while the agent is running
    icon: str     # inline SVG, drawn with currentColor


def _svg(paths: str) -> str:
    return (
        '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        f"{paths}</svg>"
    )


ICON_CHECK = _svg('<path d="M5 12.5l4.2 4.2L19 7"/>')
ICON_CROSS = _svg('<path d="M7.5 7.5l9 9M16.5 7.5l-9 9"/>')

AGENT_STYLES: dict[AgentName, AgentStyle] = {
    AgentName.SEARCH: AgentStyle(
        name="Searcher",
        color="#A78BFA",
        role="Finds recent, reliable sources on the web",
        working="Searching the web",
        icon=_svg('<circle cx="11" cy="11" r="6.5"/><path d="M20 20l-4.2-4.2"/>'),
    ),
    AgentName.READER: AgentStyle(
        name="Reader",
        color="#5EEAD4",
        role="Opens the strongest source and reads it closely",
        working="Reading the strongest source",
        icon=_svg('<path d="M3 5.5c2.8-1 5.6-1 9 1 3.4-2 6.2-2 9-1v13c-2.8-1-5.6-1-9 1-3.4-2-6.2-2-9-1z"/><path d="M12 6.5v13"/>'),
    ),
    AgentName.WRITER: AgentStyle(
        name="Writer",
        color="#FDBA8C",
        role="Turns the research into a sourced report",
        working="Writing the report",
        icon=_svg('<path d="M4 20l4-1 10.5-10.5a2.1 2.1 0 0 0-3-3L5 16z"/><path d="M13.5 7.5l3 3"/>'),
    ),
    AgentName.CRITIC: AgentStyle(
        name="Critic",
        color="#8FA8F8",
        role="Scores the report and flags weak spots",
        working="Reviewing the draft",
        icon=_svg('<path d="M12 3.5l2.4 5.1 5.6.7-4.1 3.8 1.1 5.5L12 15.9l-5 2.7 1.1-5.5L4 9.3l5.6-.7z"/>'),
    ),
}

PIPELINE_ORDER = [AgentName.SEARCH, AgentName.READER, AgentName.WRITER, AgentName.CRITIC]

EXAMPLE_TOPICS = [
    "How close are solid-state batteries to replacing lithium-ion in EVs?",
    "What does recent research say about microplastics in drinking water?",
    "How are hospitals using AI to detect cancer earlier?",
]

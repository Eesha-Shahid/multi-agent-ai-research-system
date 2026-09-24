"""Terminal interface. Run with:  research "your topic"   or   python -m research_agent.cli"""

import argparse
import sys

from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel

from . import ResearchAgentError, ResearchOptions, StepEvent, StepStatus, run_research_pipeline
from .logging_config import setup_logging
from .resilience import is_rate_limit_error

console = Console()

ICONS = {
    StepStatus.RUNNING: "[cyan]●[/]",
    StepStatus.DONE: "[green]✓[/]",
    StepStatus.FAILED: "[red]✗[/]",
    StepStatus.SKIPPED: "[dim]–[/]",
}


def print_event(event: StepEvent) -> None:
    detail = f" [dim]· {escape(event.message)}[/]" if event.message else ""
    timing = f" [dim]({event.elapsed:.1f}s)[/]" if event.elapsed is not None else ""
    console.print(f"{ICONS[event.status]} [bold]{event.agent.label}[/] {event.status.value}{detail}{timing}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-agent AI research system")
    parser.add_argument("topic", nargs="?", help="Research topic (prompted if omitted)")
    parser.add_argument("--sources", type=int, default=None, help="Max search results")
    parser.add_argument("--no-critic", action="store_true", help="Skip the critic step")
    parser.add_argument("-v", "--verbose", action="store_true", help="Show debug logs")
    args = parser.parse_args()

    setup_logging("INFO" if args.verbose else "WARNING")
    topic = args.topic or console.input("[bold]Research topic:[/] ")

    try:
        state = run_research_pipeline(
            topic,
            ResearchOptions(max_sources=args.sources, run_critic=not args.no_critic),
            on_step=print_event,
        )
    except ResearchAgentError as exc:
        console.print(f"\n[red]Research failed:[/] {escape(str(exc))}")
        if is_rate_limit_error(exc):
            console.print(
                "[dim]This is Mistral's rate limit. Wait a minute and try again, or set "
                "LLM_REQUESTS_PER_SECOND=0.5 in .env. Check your plan at console.mistral.ai.[/]"
            )
        return 1
    except KeyboardInterrupt:
        console.print("\n[dim]Cancelled.[/]")
        return 130

    console.print(Panel(Markdown(state.report), title=f"Report · {escape(state.topic)}", padding=(1, 2)))

    if state.critique:
        c = state.critique
        body = "\n".join(
            ["[bold]Strengths[/]", *(f"  + {escape(s)}" for s in c.strengths),
             "", "[bold]Areas to improve[/]", *(f"  - {escape(s)}" for s in c.improvements),
             "", f"[italic]{escape(c.verdict)}[/]"]
        )
        console.print(Panel(body, title=f"Critic · {c.score:g}/10", padding=(1, 2)))

    console.print(f"[dim]Finished in {state.total_time:.1f}s[/]")
    return 0


if __name__ == "__main__":
    sys.exit(main())

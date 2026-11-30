<p align="center">
  <img src="docs/images/banner.svg" alt="Research Studio: four AI agents search, read, write and review a sourced report" width="100%">
</p>

# Research Studio

A multi-agent AI research system. Ask a question and four agents work in sequence to produce a sourced research report:

1. **Searcher** searches the web with Tavily and collects structured sources.
2. **Reader** picks the strongest source, scrapes it and extracts the substance.
3. **Writer** drafts a Markdown report, streamed token by token.
4. **Critic** scores the report and returns structured feedback.

It comes with a Streamlit interface that shows each agent working live, and a command-line interface.

![Agents working live](docs/screenshots/running.png)

## Screenshots

| Finished report and critique           | Mobile                                              |
| -------------------------------------- | --------------------------------------------------- |
| ![Report](docs/screenshots/report.png) | <img src="docs/screenshots/mobile.png" width="260"> |

## Features

- **Live agent board.** Each agent's card shows when it's working, done or skipped, with an activity log and timings.
- **Streamed report.** The report appears as it's written, with Introduction, Key Findings, Conclusion and Sources sections.
- **Real, clickable sources.** Every link comes straight from the search results, with the page that was read in full marked.
- **A second opinion.** The critic gives a score out of 10, a one-line verdict, strengths and what could be stronger.
- **Your settings.** Choose 3–10 sources to search and switch the critic review on or off from the sidebar.
- **Keep your work.** Copy the report as Markdown or download it as a `.md` file, and reopen recent research from the sidebar.

## How it works

<p align="center">
  <img src="docs/images/agents.svg" alt="Searcher, Reader, Writer and Critic: what each one uses and hands on" width="100%">
</p>

| Agent        | Uses                                             | Hands on                                                    |
| ------------ | ------------------------------------------------ | ----------------------------------------------------------- |
| **Searcher** | `web_search` tool (Tavily, 5 results by default) | a short brief, plus sources with title, URL and snippet     |
| **Reader**   | `scrape_url` tool on the top 5 sources           | the clean text of the best page, up to 3,000 characters     |
| **Writer**   | a Markdown prompt, streamed                      | the report: Introduction, Key Findings, Conclusion, Sources |
| **Critic**   | structured output                                | a typed `Critique`: score, strengths, improvements, verdict |

### Real sources, not remembered ones

<p align="center">
  <img src="docs/images/sources.svg" alt="The web_search tool returns readable content for the model and the exact Source list as an artifact" width="100%">
</p>

The search tool uses LangChain's `content_and_artifact` response format. The model reads the results as text, while the structured `Source` list travels alongside as an artifact. URLs shown in the report come from Tavily, de-duplicated, not from the model repeating them.

### When something goes wrong

<p align="center">
  <img src="docs/images/failures.svg" alt="Searcher and Writer failures stop the run; Reader and Critic failures let it continue" width="100%">
</p>

Search and Writer are required: if either fails, a `PipelineError` is raised. Reader and Critic are optional: failures are recorded in `state.errors` and the run continues. Tavily searches and page fetches are retried with exponential backoff, and a page that returns an error status or isn't HTML is never treated as content.

### One pipeline, any interface

<p align="center">
  <img src="docs/images/interfaces.svg" alt="The Streamlit app, CLI and your own code all call run_research_pipeline with callbacks" width="100%">
</p>

The pipeline is independent of any interface. Callers pass callbacks to follow progress:

```python
from research_agent import run_research_pipeline, ResearchOptions

state = run_research_pipeline(
    "your topic",
    ResearchOptions(max_sources=5, run_critic=True),
    on_step=lambda event: ...,          # StepEvent: agent, status, message, elapsed
    on_report_token=lambda tok: ...,    # streamed report text
)
# state.report, state.sources, state.critique, state.timings, state.errors
```

Other design decisions worth knowing:

- **Structured critique.** The critic uses structured output, so the score and feedback are typed fields rather than text to parse.
- **No work at import time.** Clients are created lazily and cached, so a missing API key produces a clear message instead of a crash.

## Tech stack

LangChain agents on Mistral (`mistral-small-latest`), Tavily for web search, Requests and BeautifulSoup for scraping, Pydantic for typed data and settings, Tenacity for retries, Rich for the terminal output, and Streamlit for the UI.

## Setup

Requires **Python 3.10+**, a [Mistral API key](https://console.mistral.ai/) and a [Tavily API key](https://app.tavily.com/).

```bash
git clone https://github.com/Eesha-Shahid/multi-agent-ai-research-system.git
cd multi-agent-ai-research-system
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[ui,dev]"
cp .env.example .env               # then add your MISTRAL_API_KEY and TAVILY_API_KEY
```

## Usage

```bash
streamlit run app.py                               # web interface
research "impact of AI on healthcare"              # command line
research "topic" --sources 8 --no-critic -v        # CLI options
pytest                                             # tests (no API keys or network needed)
```

| CLI option        | Description                                                       |
| ----------------- | ----------------------------------------------------------------- |
| `topic`           | The research question; you're prompted for it if you leave it out |
| `--sources N`     | How many search results to collect                                |
| `--no-critic`     | Skip the critic review                                            |
| `-v`, `--verbose` | Show detailed logs                                                |

## Configuration

All settings live in `.env` (see [`.env.example`](.env.example)):

| Variable                   | Default                | Description                                             |
| -------------------------- | ---------------------- | ------------------------------------------------------- |
| `MISTRAL_API_KEY`          |                        | **Required.** Mistral API key                           |
| `TAVILY_API_KEY`           |                        | **Required.** Tavily API key                            |
| `MODEL_NAME`               | `mistral-small-latest` | Mistral model used by every agent                       |
| `TEMPERATURE`              | `0.0`                  | Model temperature                                       |
| `LLM_MAX_RETRIES`          | `3`                    | Retries for each model call                             |
| `MAX_SEARCH_RESULTS`       | `5`                    | Sources to collect when none is chosen in the UI or CLI |
| `SNIPPET_CHARS`            | `300`                  | Length of each source's snippet                         |
| `READER_CANDIDATE_SOURCES` | `5`                    | How many of the top sources the Reader may open         |
| `SCRAPE_TIMEOUT`           | `8`                    | Seconds to wait for a page                              |
| `SCRAPE_MAX_CHARS`         | `3000`                 | How much of the page text the Reader keeps              |

## Project structure

```
app.py                  Streamlit entry point
ui/
  theme.py              agent colours, icons and copy
  components.py         HTML builders and render helpers
  styles.css            the whole design system (CSS variables)
  styles.py             injects the stylesheet
src/research_agent/
  config.py             settings from .env (pydantic-settings)
  llm.py                lazily created, cached LLM and Tavily clients
  schemas.py            ResearchState, StepEvent, Source, Critique
  prompts.py            every prompt in one place
  tools/                web_search and scrape_url tools
  agents/               searcher, reader, writer, critic
  pipeline.py           orchestration with progress callbacks
  cli.py                terminal interface
tests/                  unit tests with mocked agents and HTTP
.streamlit/config.toml  dark theme matching the UI
```

## Testing

```bash
pytest
```

The tests mock the agents and HTTP, so they need no API keys or network. They cover the order of progress events, the failure policy (Reader and Critic failures don't stop the run, a Search failure does), turning the critic off, rejecting an empty topic, mapping search results to sources, and scraping (non-HTTP URLs rejected, page noise stripped, failures reported to the agent instead of crashing).

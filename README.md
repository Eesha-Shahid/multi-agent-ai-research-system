# Research Studio

A multi-agent AI research system. Ask a question and four agents work in sequence to produce a sourced research report:

1. **Searcher** searches the web with Tavily and collects structured sources.
2. **Reader** picks the strongest source, scrapes it and extracts the substance.
3. **Writer** drafts a Markdown report, streamed token by token.
4. **Critic** scores the report and returns structured feedback.

It comes with a Streamlit interface that shows each agent working live, and a command-line interface.

![Agents working live](docs/screenshots/running.png)

## Screenshots

| Finished report and critique | Mobile |
| --- | --- |
| ![Report](docs/screenshots/report.png) | <img src="docs/screenshots/mobile.png" width="260"> |

## Tech stack

LangChain agents on Mistral (`mistral-small-latest`), Tavily for web search, BeautifulSoup for scraping, Pydantic for typed data and settings, Tenacity for retries, and Streamlit for the UI.

## Setup

```bash
git clone <your-repo-url>
cd research-agent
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

## How it works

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

Design decisions worth knowing:

- **Real sources, not remembered ones.** The search tool returns its results as a structured artifact next to the text the LLM reads, so URLs shown in the report come from Tavily, not from the model repeating them.
- **Graceful failure.** Search and Writer are required: if either fails, a `PipelineError` is raised. Reader and Critic are optional: failures are recorded in `state.errors` and the run continues.
- **Structured critique.** The critic uses structured output, so the score and feedback are typed fields rather than text to parse.
- **Rate-limit aware.** All LLM calls share one client-side rate limiter, and HTTP 429 or temporary server errors are retried with exponential backoff. The writer only retries before any text has streamed, so the report is never duplicated.
- **No work at import time.** Clients are created lazily and cached, so a missing API key produces a clear message instead of a crash.

## Configuration

All settings live in `.env` (see `.env.example`). Besides the two API keys you can override `MODEL_NAME`, `TEMPERATURE`, `MAX_SEARCH_RESULTS`, `SCRAPE_MAX_CHARS`, `SCRAPE_TIMEOUT`, `LLM_REQUESTS_PER_SECOND` (lower it if you hit rate limits) and `LLM_RATE_LIMIT_RETRIES`.

# Research Studio

A multi-agent AI research system. Ask a question and four agents work in sequence to produce a sourced research report:

1. **Searcher** searches the web with Tavily and collects structured sources.
2. **Reader** picks the strongest source, scrapes it and extracts the substance.
3. **Writer** drafts a Markdown report, streamed token by token.
4. **Critic** scores the report and returns structured feedback.

## Setup

```bash
pip install -e ".[dev]"
cp .env.example .env    # then add your MISTRAL_API_KEY and TAVILY_API_KEY
```

## Usage

```bash
research "impact of AI on healthcare"
research "topic" --sources 8 --no-critic -v
pytest
```

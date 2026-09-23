"""Custom exceptions so callers (CLI, UI) can show friendly errors."""


class ResearchAgentError(Exception):
    """Base class for all errors raised by this package."""


class ConfigError(ResearchAgentError):
    """Required configuration (e.g. API keys) is missing or invalid."""


class NoSourcesFoundError(ResearchAgentError):
    """The search step finished without finding any usable sources."""


class ScrapeFailedError(ResearchAgentError):
    """The reader could not scrape any of the candidate sources."""


class StreamInterruptedError(ResearchAgentError):
    """The report stream failed after text was already shown, so it is not retried."""


class PipelineError(ResearchAgentError):
    """A required pipeline step failed, so the run could not continue."""

    def __init__(self, step: str, message: str):
        super().__init__(f"{step} step failed: {message}")
        self.step = step

import pytest

from research_agent.config import get_settings


@pytest.fixture(autouse=True)
def fake_env(monkeypatch):
    """Dummy keys so settings load without a real .env. No network calls are made."""
    monkeypatch.setenv("MISTRAL_API_KEY", "test-mistral")
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()

import pytest
from langchain_core.messages import ToolMessage

from research_agent.tools import scrape, search


def _call(tool, **args) -> ToolMessage:
    return tool.invoke({"name": tool.name, "args": args, "id": "call-1", "type": "tool_call"})


def test_search_maps_results_and_trims_snippets(monkeypatch):
    fake = {"results": [{"title": "T", "url": "https://t.example", "content": "x" * 1000}, {"title": "no url"}]}
    monkeypatch.setattr(search, "_tavily_search", lambda q, n: fake)
    sources = search.search_sources("q", 5)
    assert len(sources) == 1
    assert sources[0].url == "https://t.example"
    assert len(sources[0].snippet) == 300


def test_web_search_tool_returns_structured_artifact(monkeypatch):
    fake = {"results": [{"title": "T", "url": "https://t.example", "content": "hello"}]}
    monkeypatch.setattr(search, "_tavily_search", lambda q, n: fake)
    msg = _call(search.make_web_search_tool(5), query="q")
    assert "https://t.example" in msg.content
    assert msg.artifact == [{"title": "T", "url": "https://t.example", "snippet": "hello"}]


def test_web_search_tool_reports_failure_instead_of_crashing(monkeypatch):
    def boom(q, n):
        raise RuntimeError("tavily down")
    monkeypatch.setattr(search, "_tavily_search", boom)
    msg = _call(search.make_web_search_tool(5), query="q")
    assert "Search failed" in msg.content
    assert not msg.artifact


def test_scrape_rejects_non_http_urls():
    with pytest.raises(ValueError):
        scrape.fetch_page_text("file:///etc/passwd")


def test_scrape_strips_noise(monkeypatch):
    class FakeResp:
        headers = {"Content-Type": "text/html; charset=utf-8"}
        text = "<html><script>x()</script><nav>menu</nav><p>Hello world</p><footer>f</footer></html>"
    monkeypatch.setattr(scrape, "_get", lambda url, timeout: FakeResp())
    assert scrape.fetch_page_text("https://example.com") == "Hello world"


def test_scrape_tool_marks_failures(monkeypatch):
    def boom(url, timeout):
        raise ConnectionError("nope")
    monkeypatch.setattr(scrape, "_get", boom)
    msg = _call(scrape.scrape_url, url="https://example.com")
    assert msg.artifact == {"url": "https://example.com", "ok": False}

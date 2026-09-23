import pytest

from research_agent import pipeline
from research_agent.exceptions import NoSourcesFoundError, PipelineError, ScrapeFailedError
from research_agent.schemas import AgentName as A, Critique, Source, StepStatus as S

SOURCES = [Source(title="A", url="https://a.example", snippet="a")]
CRITIQUE = Critique(score=8, strengths=["clear"], improvements=["more data"], verdict="Solid.")


@pytest.fixture
def fake_agents(monkeypatch):
    monkeypatch.setattr(pipeline, "run_search", lambda topic, n: ("summary", SOURCES))
    monkeypatch.setattr(pipeline, "run_reader", lambda topic, sources: ("page text", "https://a.example"))
    monkeypatch.setattr(pipeline, "write_report", lambda **kw: "# Report\nBody")
    monkeypatch.setattr(pipeline, "review_report", lambda report: CRITIQUE)


def _raise(exc):
    def f(*args, **kwargs):
        raise exc
    return f


def test_happy_path_emits_events_in_order(fake_agents):
    events = []
    state = pipeline.run_research_pipeline("quantum computing", on_step=events.append)

    assert state.report.startswith("# Report")
    assert state.critique == CRITIQUE
    assert state.scraped_url == "https://a.example"
    assert [(e.agent, e.status) for e in events] == [
        (A.SEARCH, S.RUNNING), (A.SEARCH, S.DONE),
        (A.READER, S.RUNNING), (A.READER, S.DONE),
        (A.WRITER, S.RUNNING), (A.WRITER, S.DONE),
        (A.CRITIC, S.RUNNING), (A.CRITIC, S.DONE),
    ]
    assert set(state.timings) == {"search", "reader", "writer", "critic"}


def test_reader_failure_is_not_fatal(fake_agents, monkeypatch):
    monkeypatch.setattr(pipeline, "run_reader", _raise(ScrapeFailedError("blocked")))
    state = pipeline.run_research_pipeline("topic")
    assert state.report
    assert "reader" in state.errors


def test_critic_failure_is_not_fatal(fake_agents, monkeypatch):
    monkeypatch.setattr(pipeline, "review_report", _raise(RuntimeError("bad json")))
    state = pipeline.run_research_pipeline("topic")
    assert state.report and state.critique is None
    assert "critic" in state.errors


def test_search_failure_stops_the_run(fake_agents, monkeypatch):
    monkeypatch.setattr(pipeline, "run_search", _raise(NoSourcesFoundError("none")))
    events = []
    with pytest.raises(PipelineError):
        pipeline.run_research_pipeline("topic", on_step=events.append)
    assert events[-1].status == S.FAILED


def test_critic_can_be_disabled(fake_agents):
    events = []
    state = pipeline.run_research_pipeline(
        "topic", pipeline.ResearchOptions(run_critic=False), on_step=events.append
    )
    assert state.critique is None
    assert events[-1].status == S.SKIPPED


def test_empty_topic_is_rejected():
    with pytest.raises(ValueError):
        pipeline.run_research_pipeline("   ")

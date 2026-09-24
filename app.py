"""Research Studio: a Streamlit interface for the multi-agent research system.

Run with:  streamlit run app.py
"""

import logging
import time
import uuid
import hmac

import streamlit as st

from research_agent import (
    AgentName,
    ConfigError,
    ResearchAgentError,
    ResearchOptions,
    StepEvent,
    StepStatus,
    run_research_pipeline,
)
from research_agent.config import get_settings
from research_agent.logging_config import setup_logging
from ui import components as ui
from ui.styles import inject_styles
from ui.theme import EXAMPLE_TOPICS

st.set_page_config(page_title="Research Studio", page_icon="🌙", layout="centered")
setup_logging("INFO")
logger = logging.getLogger("research_studio")

HISTORY_LIMIT = 12
STREAM_INTERVAL = 0.06  # seconds between report redraws while streaming


# ---------------------------------------------------------------- state

def init_state() -> None:
    defaults = {"history": [], "current_id": None, "pending_topic": None, "topic_input": ""}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def current_entry() -> dict | None:
    return next((h for h in st.session_state.history if h["id"] == st.session_state.current_id), None)


def queue_example(topic: str) -> None:
    st.session_state.topic_input = topic
    st.session_state.pending_topic = topic


def open_entry(entry_id: str) -> None:
    st.session_state.current_id = entry_id


def start_fresh() -> None:
    st.session_state.current_id = None
    st.session_state.topic_input = ""


def clear_history() -> None:
    st.session_state.history = []
    st.session_state.current_id = None


@st.cache_data(show_spinner=False)
def load_settings() -> tuple[str | None, int, str | None]:
    """(model_name, default_sources, config_error_message)."""
    try:
        s = get_settings()
        return s.model_name, s.max_search_results, None
    except ConfigError as exc:
        return None, 5, str(exc)


# ---------------------------------------------------------------- sidebar

def render_sidebar(model: str | None, default_sources: int) -> ResearchOptions:
    with st.sidebar:
        st.button("New research", icon=":material/add:", on_click=start_fresh, width="stretch", key="new_research")

        ui.html('<div class="side-h">Settings</div>')
        sources = st.slider(
            "Sources to search",
            min_value=3,
            max_value=10,
            value=min(max(default_sources, 3), 10),
            key="opt_sources",
            help="How many web results the search agent collects per query.",
        )
        run_critic = st.toggle(
            "Critic review",
            value=True,
            key="opt_critic",
            help="Adds a score and feedback after the report is written.",
        )
        if model:
            ui.html(
                f'<div class="side-model"><span>Model</span><span>{ui.escape(model)}</span></div>'
                '<p class="side-note">Change it with <code>MODEL_NAME</code> in your .env file.</p>'
            )

        ui.html('<div class="side-h">Recent</div>')
        history = st.session_state.history
        if not history:
            ui.html('<p class="side-empty">Your past research will show up here.</p>')
        for entry in reversed(history):
            active = entry["id"] == st.session_state.current_id
            st.button(
                entry["topic"],
                key=f"hist_{'active_' if active else ''}{entry['id']}",
                on_click=open_entry,
                args=(entry["id"],),
                width="stretch",
                help=entry["topic"],
            )
        if history:
            st.button("Clear history", key="clear_history", on_click=clear_history)

    return ResearchOptions(max_sources=sources, run_critic=run_critic)


# ---------------------------------------------------------------- query input

def render_query_form(disabled: bool) -> str | None:
    """Return a topic to research on submit, else None."""
    with st.form("query_form", border=False, enter_to_submit=True):
        col_input, col_button = st.columns([5, 1.35], vertical_alignment="bottom", gap="small")
        with col_input:
            st.text_input(
                "Research question",
                key="topic_input",
                placeholder="Ask a research question, e.g. How is fusion energy progressing?",
                label_visibility="collapsed",
            )
        with col_button:
            submitted = st.form_submit_button("Research", type="primary", width="stretch", disabled=disabled)

    if submitted:
        topic = st.session_state.topic_input.strip()
        if topic:
            return topic
        ui.html(ui.callout_html("Type a question first", "Write what you want researched, then press Research.", kind="note"))
    return None


# ---------------------------------------------------------------- empty state

def render_empty_state() -> None:
    ui.html('<p class="empty-lead">Not sure where to start? Try one of these.</p>')
    with st.container(horizontal=True, key="examples"):
        for i, topic in enumerate(EXAMPLE_TOPICS):
            st.button(topic, key=f"example_{i}", on_click=queue_example, args=(topic,))
    markup, _ = ui.pipeline_html(ui.new_steps(), preview=True)
    ui.html(markup)


# ---------------------------------------------------------------- live run

def run_research(topic: str, options: ResearchOptions) -> dict:
    """Run the pipeline, drawing progress live. Returns a history entry."""
    steps = ui.new_steps()
    feed: list[dict] = []
    started = time.perf_counter()
    progress = {"pct": 0.0}
    tokens: list[str] = []
    last_draw = {"t": 0.0}

    pipeline_slot = st.empty()
    feed_slot = st.empty()
    with st.container(key="report_card"):
        head_slot = st.empty()
        body_slot = st.empty()

    def draw_pipeline(fresh: str | None = None) -> None:
        markup, progress["pct"] = ui.pipeline_html(steps, fresh=fresh, prev_pct=progress["pct"])
        pipeline_slot.markdown(markup, unsafe_allow_html=True)

    def draw_feed() -> None:
        feed_slot.markdown(ui.feed_html(feed, live=True), unsafe_allow_html=True)

    def on_step(event: StepEvent) -> None:
        steps[event.agent.value] = {"status": event.status.value, "message": event.message, "elapsed": event.elapsed}
        feed.append(ui.feed_entry(event, time.perf_counter() - started))
        draw_pipeline(fresh=event.agent.value)
        draw_feed()
        if event.agent is AgentName.WRITER and event.status is StepStatus.RUNNING:
            head_slot.markdown(ui.report_head_html("writing"), unsafe_allow_html=True)

    def on_token(token: str) -> None:
        tokens.append(token)
        now = time.perf_counter()
        if now - last_draw["t"] >= STREAM_INTERVAL:
            last_draw["t"] = now
            body_slot.markdown(ui.markdown_safe("".join(tokens)) + " ▍")

    draw_pipeline()
    draw_feed()
    head_slot.markdown(ui.report_head_html("waiting"), unsafe_allow_html=True)
    body_slot.markdown(ui.skeleton_html(), unsafe_allow_html=True)

    state, error = None, None
    try:
        state = run_research_pipeline(topic, options, on_step=on_step, on_report_token=on_token)
    except ResearchAgentError as exc:
        error = ui.describe_error(exc)
    except Exception as exc:  # never show a raw traceback in the UI
        logger.exception("Unexpected error while researching %r", topic)
        error = ui.describe_error(exc)

    return {
        "id": uuid.uuid4().hex[:10],
        "topic": topic,
        "state": state,
        "steps": steps,
        "feed": feed,
        "error": error,
        "total": time.perf_counter() - started,
    }


# ---------------------------------------------------------------- finished result

def render_result(entry: dict) -> None:
    state = entry["state"]
    total = state.total_time if state else entry["total"]

    markup, _ = ui.pipeline_html(entry["steps"], prev_pct=100, total=total)
    ui.html(markup)

    if entry["error"]:
        err = entry["error"]
        ui.html(ui.callout_html(err["title"], err["body"], detail=err["detail"]))
    if state is None:
        render_activity(entry)
        return

    for note in ui.optional_step_notices(state.errors):
        ui.html(note)

    with st.container(key="report_card"):
        ui.html(ui.report_head_html("done", sources=len(state.sources), total=total))
        st.markdown(ui.markdown_safe(ui.strip_sources_section(state.report)))
        ui.html(ui.sources_html(state.sources, state.scraped_url))
        with st.container(horizontal=True, key="report_actions"):
            ui.copy_button(state.report)
            st.download_button(
                "Download .md",
                data=state.report,
                file_name=f"{ui.slugify(state.topic)}.md",
                mime="text/markdown",
                icon=":material/download:",
                key="download_report",
            )

    if state.critique:
        ui.html(ui.critique_html(state.critique))

    render_activity(entry)


def render_activity(entry: dict) -> None:
    with st.expander("Activity log", icon=":material/timeline:"):
        ui.html(ui.feed_html(entry["feed"], live=False))

def check_password() -> bool:
    """Show a password screen until the right password is entered.
    The password lives in Streamlit secrets as APP_PASSWORD. If none is set
    (for example when running locally), the app opens without a password."""
    if st.session_state.get("authenticated"):
        return True
    try:
        expected = st.secrets.get("APP_PASSWORD")
    except Exception:  # no secrets file at all
        expected = None
    if not expected:
        return True

    ui.render_hero()
    with st.form("login", border=False):
        password = st.text_input("Password", type="password", placeholder="Enter the app password")
        submitted = st.form_submit_button("Enter", type="primary")
    if submitted:
        if hmac.compare_digest(password, expected):
            st.session_state.authenticated = True
            st.rerun()
        st.error("That password isn't right.")
    return False

# ---------------------------------------------------------------- main

def main() -> None:
    inject_styles()
    if not check_password():
        return
    init_state()

    model, default_sources, config_error = load_settings()
    options = render_sidebar(model, default_sources)

    ui.render_hero()
    topic = render_query_form(disabled=bool(config_error))

    if config_error:
        ui.html(ui.callout_html(
            "Your API keys aren't set up yet",
            "Add MISTRAL_API_KEY and TAVILY_API_KEY to the .env file in the project folder, then restart the app.",
            detail=config_error,
        ))
        return

    if st.session_state.pending_topic:
        topic, st.session_state.pending_topic = st.session_state.pending_topic, None

    if topic:
        entry = run_research(topic, options)
        st.session_state.history = (st.session_state.history + [entry])[-HISTORY_LIMIT:]
        st.session_state.current_id = entry["id"]
        st.rerun()

    entry = current_entry()
    if entry:
        render_result(entry)
    else:
        render_empty_state()


main()

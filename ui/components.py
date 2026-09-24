"""Small, focused render helpers.

HTML builders return strings (no leading indentation or blank lines, so Streamlit's
markdown parser never mistakes them for code blocks). Anything user- or model-
generated is escaped before it goes into HTML.
"""

import json
import re
from html import escape
from urllib.parse import urlparse

import streamlit as st
import streamlit.components.v1 as components

from research_agent import AgentName, Critique, PipelineError, ResearchAgentError, Source, StepEvent, StepStatus
from research_agent.exceptions import ConfigError
from research_agent.resilience import is_rate_limit_error

from .theme import AGENT_STYLES, ICON_CHECK, ICON_CROSS, PIPELINE_ORDER

RESOLVED = {"done", "failed", "skipped"}
REQUIRED = {AgentName.SEARCH.value, AgentName.WRITER.value}


# ---------------------------------------------------------------- helpers

def fmt_seconds(seconds: float | None) -> str:
    if seconds is None:
        return ""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(int(round(seconds)), 60)
    return f"{minutes}m {secs:02d}s"


def domain_of(url: str) -> str:
    host = urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def _shorten_urls(text: str) -> str:
    return re.sub(r"https?://\S+", lambda m: domain_of(m.group(0)) or m.group(0), text)


def failure_note(message: str) -> str:
    """Short, human text for a failed step instead of a raw API error."""
    if is_rate_limit_error(Exception(message)):
        return "Hit Mistral's rate limit"
    return _shorten_urls(message)


def markdown_safe(text: str) -> str:
    """Stop Streamlit from reading dollar amounts as LaTeX, and hide gpt-oss citation markers."""
    text = re.sub(r"【[^】]*】", "", text)
    return text.replace("$", r"\$")


_SOURCES_SECTION = re.compile(r"\n#{1,4}\s*(sources|references)\b.*\Z", re.IGNORECASE | re.DOTALL)


def strip_sources_section(report: str) -> str:
    """Hide the report's own trailing Sources list on screen, since the source chips
    below show the same links. The copied/downloaded markdown keeps it."""
    return _SOURCES_SECTION.sub("", report).rstrip()


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "report"


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


# ---------------------------------------------------------------- step state

def new_steps() -> dict[str, dict]:
    return {a.value: {"status": "waiting", "message": "", "elapsed": None} for a in PIPELINE_ORDER}


def feed_entry(event: StepEvent, t: float) -> dict:
    style = AGENT_STYLES[event.agent]
    if event.status is StepStatus.RUNNING:
        text = f"{style.working}…"
    elif event.status is StepStatus.DONE:
        text = _shorten_urls(event.message) or "Finished"
        if event.elapsed is not None:
            text += f" in {fmt_seconds(event.elapsed)}"
    elif event.status is StepStatus.FAILED:
        text = f"Couldn't finish: {failure_note(event.message)}"
    else:
        text = event.message or "Skipped"
    return {"agent": event.agent.value, "status": event.status.value, "text": text, "t": t}


# ---------------------------------------------------------------- hero

def render_hero() -> None:
    html(
        '<div class="hero">'
        '<div class="hero-row"><span class="orb" aria-hidden="true"></span>'
        '<div class="hero-title" role="heading" aria-level="1">Research Studio</div></div>'
        '<p class="hero-sub">Ask a question. Four agents search the web, read the strongest source, '
        "write a sourced report and review it for you.</p>"
        "</div>"
    )


# ---------------------------------------------------------------- pipeline

def _status_badge(status: str) -> str:
    if status == "running":
        return '<span class="badge is-running"><span class="badge-dot"></span>Thinking<span class="dots"></span></span>'
    if status == "done":
        return f'<span class="badge is-done"><span class="badge-icon">{ICON_CHECK}</span>Done</span>'
    if status == "failed":
        return f'<span class="badge is-failed"><span class="badge-icon">{ICON_CROSS}</span>Stopped</span>'
    if status == "skipped":
        return '<span class="badge is-skipped">Skipped</span>'
    return '<span class="badge is-waiting"><span class="badge-dot"></span>Waiting</span>'


def _summary_text(steps: dict[str, dict]) -> str:
    for agent in PIPELINE_ORDER:
        if steps[agent.value]["status"] == "running":
            return f"{AGENT_STYLES[agent].working}…"
    for agent in PIPELINE_ORDER:
        if steps[agent.value]["status"] == "failed" and agent.value in REQUIRED:
            return f"Stopped at the {AGENT_STYLES[agent].name.lower()}"
    statuses = [s["status"] for s in steps.values()]
    if all(s == "waiting" for s in statuses):
        return "Ready when you are"
    if all(s in RESOLVED for s in statuses):
        return "Report ready"
    return "Working…"


def pipeline_html(
    steps: dict[str, dict],
    *,
    fresh: str | None = None,
    prev_pct: float = 0.0,
    total: float | None = None,
    preview: bool = False,
) -> tuple[str, float]:
    """Return (html, progress_percent). `fresh` marks the card that just changed,
    so only its entrance/checkmark animation plays on re-render."""
    resolved = sum(1 for s in steps.values() if s["status"] in RESOLVED)
    pct = resolved / len(PIPELINE_ORDER) * 100

    cards = []
    for agent in PIPELINE_ORDER:
        style, step = AGENT_STYLES[agent], steps[agent.value]
        status = step["status"]
        classes = f"agent-card is-{status}" + (" is-fresh" if agent.value == fresh else "")

        if status == "running":
            note = f"{style.working}…"
        elif status == "failed":
            note = failure_note(step["message"])
        elif status in ("done", "skipped"):
            note = _shorten_urls(step["message"]) or ""
        else:
            note = ""
        elapsed = fmt_seconds(step["elapsed"])

        cards.append(
            f'<div class="{classes}" style="--agent:{style.color}">'
            f'<div class="agent-head"><span class="agent-icon">{style.icon}</span>{_status_badge(status)}</div>'
            f'<div class="agent-name">{style.name}</div>'
            f'<div class="agent-role">{style.role}</div>'
            f'<div class="agent-foot"><span class="agent-note" title="{escape(note)}">{escape(note)}</span>'
            f'<span class="agent-time">{elapsed}</span></div>'
            "</div>"
        )

    stopped = any(steps[a]["status"] == "failed" for a in REQUIRED)
    right = f"{fmt_seconds(total)} total" if total is not None else f"{resolved} of {len(PIPELINE_ORDER)}"
    if preview:
        right = "4 agents"
    markup = (
        f'<div class="pipeline{" is-preview" if preview else ""}{" is-stopped" if stopped else ""}">'
        f'<div class="pipeline-status"><span class="pipeline-summary">{escape(_summary_text(steps))}</span>'
        f'<span class="pipeline-count">{right}</span></div>'
        f'<div class="pipeline-track"><div class="pipeline-fill" style="--from:{prev_pct:.0f}%;--to:{pct:.0f}%"></div></div>'
        f'<div class="pipeline-grid">{"".join(cards)}</div>'
        "</div>"
    )
    return markup, pct


# ---------------------------------------------------------------- activity feed

def feed_html(entries: list[dict], *, live: bool) -> str:
    if not entries:
        rows = '<div class="feed-empty">Agent activity will appear here.</div>'
    else:
        items = []
        for i, e in enumerate(entries):
            agent = AgentName(e["agent"])
            style = AGENT_STYLES[agent]
            is_new = live and i == len(entries) - 1
            items.append(
                f'<div class="feed-item is-{e["status"]}{" is-new" if is_new else ""}" style="--agent:{style.color}">'
                f'<span class="feed-time">{fmt_seconds(e["t"])}</span>'
                f'<span class="feed-dot"></span>'
                f'<span class="feed-agent">{style.name}</span>'
                f'<span class="feed-text">{escape(e["text"])}</span>'
                "</div>"
            )
        # column-reverse keeps the newest entry pinned to the bottom of the scroll area
        rows = "".join(reversed(items))
    live_dot = '<span class="live-dot"></span>Live' if live else f"{len(entries)} events"
    return (
        '<div class="feed">'
        f'<div class="feed-head"><span>Activity</span><span class="feed-live">{live_dot}</span></div>'
        f'<div class="feed-scroll">{rows}</div>'
        "</div>"
    )


# ---------------------------------------------------------------- report

def report_head_html(status: str, *, sources: int = 0, total: float | None = None) -> str:
    if status == "writing":
        chips = '<span class="chip is-writing"><span class="chip-dot"></span>Writing</span>'
    elif status == "waiting":
        chips = '<span class="chip">Waiting for research</span>'
    else:
        chips = f'<span class="chip">{sources} source{"s" if sources != 1 else ""}</span>'
        if total is not None:
            chips += f'<span class="chip">{fmt_seconds(total)}</span>'
    return f'<div class="report-head"><span class="report-kicker">Research report</span><span class="report-meta">{chips}</span></div>'


def skeleton_html() -> str:
    widths = [58, 100, 96, 88, 0, 42, 100, 93, 97, 71]
    lines = "".join(
        '<div class="sk-gap"></div>' if w == 0 else f'<div class="sk{" sk-title" if i == 0 else ""}" style="width:{w}%"></div>'
        for i, w in enumerate(widths)
    )
    return f'<div class="skeleton" aria-label="Report loading">{lines}</div>'


def sources_html(sources: list[Source], scraped_url: str | None) -> str:
    chips = []
    for s in sources:
        if not s.url.startswith(("http://", "https://")):
            continue
        domain = domain_of(s.url)
        initial = escape((domain[:1] or "?").upper())
        read = s.url == scraped_url
        tag = '<span class="source-tag">Read in full</span>' if read else ""
        chips.append(
            f'<a class="source-chip{" is-read" if read else ""}" href="{escape(s.url, quote=True)}" '
            f'target="_blank" rel="noopener noreferrer" title="{escape(s.title)}">'
            f'<span class="source-fav">{initial}</span><span class="source-domain">{escape(domain)}</span>{tag}</a>'
        )
    if not chips:
        return ""
    return f'<div class="sources"><div class="sources-title">Sources</div><div class="source-list">{"".join(chips)}</div></div>'


def copy_button(text: str) -> None:
    """A copy-to-clipboard button. Runs in a tiny iframe because st.markdown can't run JS."""
    payload = json.dumps(text).replace("</", "<\\/")
    components.html(
        f"""<!doctype html><html><head><style>
html,body{{margin:0;background:transparent;overflow:hidden}}
button{{all:unset;box-sizing:border-box;display:inline-flex;white-space:nowrap;align-items:center;gap:8px;height:40px;padding:0 16px;
border-radius:12px;background:#1C202B;border:1px solid rgba(255,255,255,.08);color:#E6E6EB;cursor:pointer;
font:500 14px/1 Inter,system-ui,-apple-system,'Segoe UI',sans-serif;transition:transform .2s cubic-bezier(.2,.8,.2,1),border-color .2s,background .2s}}
button:hover{{transform:translateY(-1px);border-color:rgba(167,139,250,.45);background:#212534}}
button:active{{transform:scale(.97)}}
button:focus-visible{{outline:2px solid #A78BFA;outline-offset:2px}}
button.ok{{border-color:rgba(140,207,176,.5);color:#8CCFB0}}
svg{{width:16px;height:16px}}
</style></head><body>
<button id="b" type="button"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><rect x="8" y="8" width="12" height="12" rx="3"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/></svg><span id="l">Copy markdown</span></button>
<script>
const text = {payload};
const b = document.getElementById("b"), l = document.getElementById("l");
b.addEventListener("click", async () => {{
  try {{ await navigator.clipboard.writeText(text); }}
  catch (e) {{
    const ta = document.createElement("textarea"); ta.value = text; document.body.appendChild(ta);
    ta.select(); document.execCommand("copy"); ta.remove();
  }}
  b.classList.add("ok"); l.textContent = "Copied";
  setTimeout(() => {{ b.classList.remove("ok"); l.textContent = "Copy markdown"; }}, 1600);
}});
</script></body></html>""",
        height=44,
        width=178,
    )


# ---------------------------------------------------------------- critique

def critique_html(c: Critique) -> str:
    strengths = "".join(f"<li>{escape(s)}</li>" for s in c.strengths)
    improvements = "".join(f"<li>{escape(s)}</li>" for s in c.improvements)
    return (
        '<div class="critique" style="--agent:#8FA8F8">'
        f'<div class="score-ring" style="--score:{c.score}" role="img" aria-label="Score {c.score:g} out of 10">'
        f'<span class="score-num">{c.score:g}</span><span class="score-of">/10</span></div>'
        '<div class="critique-body">'
        '<div class="critique-kicker">The critic\'s review</div>'
        f'<p class="verdict">{escape(c.verdict)}</p>'
        '<div class="critique-cols">'
        f'<div class="critique-col is-good"><div class="critique-h">Strengths</div><ul>{strengths}</ul></div>'
        f'<div class="critique-col is-improve"><div class="critique-h">Could be stronger</div><ul>{improvements}</ul></div>'
        "</div></div></div>"
    )


# ---------------------------------------------------------------- messages

def callout_html(title: str, body: str, *, kind: str = "error", detail: str = "") -> str:
    icon = ICON_CROSS if kind == "error" else '<span class="callout-i">i</span>'
    detail_html = f'<div class="callout-detail">{escape(detail[:300])}</div>' if detail else ""
    return (
        f'<div class="callout is-{kind}" role="{"alert" if kind == "error" else "status"}">'
        f'<span class="callout-icon">{icon}</span>'
        f'<div><div class="callout-title">{escape(title)}</div><p>{escape(body)}</p>{detail_html}</div>'
        "</div>"
    )


def describe_error(exc: BaseException) -> dict:
    """Turn an exception into a friendly title, explanation and raw detail."""
    detail = str(exc)
    if is_rate_limit_error(exc):
        return {
            "title": "Mistral's rate limit was reached",
            "body": (
                "Your Mistral plan allows only a limited number of requests, and the app already "
                "waited and retried several times. Wait a minute and run it again. If it keeps "
                "happening, check your plan and usage at console.mistral.ai, or set "
                "LLM_REQUESTS_PER_SECOND=0.5 in your .env file."
            ),
            "detail": detail,
        }
    if isinstance(exc, ConfigError):
        return {
            "title": "Your API keys aren't set up yet",
            "body": "Add MISTRAL_API_KEY and TAVILY_API_KEY to the .env file in the project folder, then restart the app.",
            "detail": detail,
        }
    if isinstance(exc, PipelineError) and exc.step == AgentName.SEARCH.label:
        return {
            "title": "The search didn't find anything usable",
            "body": "Try wording your question differently. If it keeps happening, check that your Tavily key is valid.",
            "detail": detail,
        }
    if isinstance(exc, PipelineError) and exc.step == AgentName.WRITER.label:
        return {
            "title": "The report couldn't be written",
            "body": "This is usually a temporary problem reaching the Mistral API. Wait a moment and run it again.",
            "detail": detail,
        }
    if isinstance(exc, ResearchAgentError):
        return {"title": "The research stopped early", "body": "Run it again, or try a more specific question.", "detail": detail}
    return {
        "title": "Something unexpected went wrong",
        "body": "Run it again. If it keeps happening, the terminal running Streamlit has the full error log.",
        "detail": f"{type(exc).__name__}: {detail}",
    }


def optional_step_notices(errors: dict[str, str]) -> list[str]:
    notes = []
    if AgentName.READER.value in errors:
        notes.append(callout_html(
            "No source could be read in full",
            "Sites sometimes block automated reading, so this report is based on the search summaries.",
            kind="note",
        ))
    if AgentName.CRITIC.value in errors:
        notes.append(callout_html(
            "The critic couldn't review this report",
            "The report itself is complete. Run the research again if you want a score.",
            kind="note",
        ))
    return notes

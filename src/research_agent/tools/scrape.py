"""Fetch a web page and return clean, readable text."""

import logging
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from langchain_core.tools import tool
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from ..config import get_settings

logger = logging.getLogger(__name__)

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; ResearchAgent/1.0)"}
NOISE_TAGS = ["script", "style", "nav", "footer", "header", "aside", "form", "noscript"]


@retry(
    retry=retry_if_exception_type((requests.ConnectionError, requests.Timeout)),
    stop=stop_after_attempt(2),
    wait=wait_exponential(min=1, max=4),
    reraise=True,
)
def _get(url: str, timeout: float) -> requests.Response:
    resp = requests.get(url, timeout=timeout, headers=HEADERS)
    resp.raise_for_status()  # a 403/404 page should not be treated as content
    return resp


def fetch_page_text(url: str) -> str:
    """Return the readable text of a page. Raises on any failure."""
    if urlparse(url).scheme not in ("http", "https"):
        raise ValueError(f"Only http(s) URLs can be scraped, got: {url}")

    settings = get_settings()
    resp = _get(url, settings.scrape_timeout)

    content_type = resp.headers.get("Content-Type", "")
    if "html" not in content_type and "text" not in content_type:
        raise ValueError(f"Unsupported content type: {content_type or 'unknown'}")

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(NOISE_TAGS):
        tag.decompose()
    return soup.get_text(separator=" ", strip=True)[: settings.scrape_max_chars]


@tool(response_format="content_and_artifact")
def scrape_url(url: str = "") -> tuple[str, dict]:
    """Scrape and return clean text content from a given URL for deeper reading."""
    if not url.strip():
        return (
            'Error: scrape_url needs a "url" string copied from the source list, for example '
            '{"url": "https://example.com/article"}.',
            {"url": "", "ok": False},
        )
    try:
        text = fetch_page_text(url)
    except Exception as exc:
        logger.warning("scrape_url failed for %s: %s", url, exc)
        return f"Could not scrape {url}: {exc}", {"url": url, "ok": False}
    if not text:
        return f"The page at {url} had no readable text.", {"url": url, "ok": False}
    return text, {"url": url, "ok": True}

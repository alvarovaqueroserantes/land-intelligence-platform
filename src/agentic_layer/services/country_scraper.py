"""Tier-3 P3.2 — Country-specific government portal scrapers.

Enhances the existing ``_scrape_gov_portals()`` in ``catalyst_scout.py``
with structured HTML extraction via BeautifulSoup, per-country CSS
selectors from country packs, and domain-level rate limiting.

Flag-gated: ``REOS_COUNTRY_SCRAPER_ENABLED=0`` (default off — the basic
httpx + HTML strip in CatalystScout works already; this adds precision).
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# Per-domain rate limit (seconds between requests)
_DOMAIN_DELAY_S = 2.0
_LAST_REQUEST: dict[str, float] = {}


def _rate_limit(domain: str) -> None:
    """Simple per-domain rate limiting."""
    now = time.monotonic()
    last = _LAST_REQUEST.get(domain, 0.0)
    wait = _DOMAIN_DELAY_S - (now - last)
    if wait > 0:
        time.sleep(wait)
    _LAST_REQUEST[domain] = time.monotonic()


async def scrape_portal(
    portal: dict[str, Any],
    *,
    selectors: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> dict[str, Any] | None:
    """Scrape a single government portal with structured extraction.

    ``portal``: ``{name, url, type}`` from the country pack.
    ``selectors``: optional ``{title, body, date}`` CSS selectors.
    """
    if not _enabled():
        return None

    url = str(portal.get("url", ""))
    if not url.startswith("http"):
        return None

    from src.runtime.url_safety import is_fetch_allowed

    if not is_fetch_allowed(url):
        return None

    try:
        from urllib.parse import urlparse

        domain = urlparse(url).netloc
        _rate_limit(domain)
    except Exception:
        domain = "unknown"

    name = str(portal.get("name", domain))
    portal_type = str(portal.get("type", "planning"))

    title = name
    body = ""

    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            resp = await client.get(url, headers={
                "User-Agent": "Platform-LandIntel/1.0 (+)",
            })
            resp.raise_for_status()
            html = resp.text

        # Try BeautifulSoup for structured extraction
        try:
            from bs4 import BeautifulSoup

            soup = BeautifulSoup(html, "html.parser")
            # Remove script/style tags
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()

            sel = selectors or {}
            title_sel = sel.get("title", "h1, h2, title")
            body_sel = sel.get("body", "article, main, .content, #content, body")
            date_sel = sel.get("date", "time, .date, .published, [datetime]")

            title_elem = soup.select_one(title_sel)
            if title_elem:
                title = title_elem.get_text(strip=True)[:200]

            body_elem = soup.select_one(body_sel)
            if body_elem:
                body = body_elem.get_text(separator=" ", strip=True)[:3000]
            else:
                body = soup.get_text(separator=" ", strip=True)[:3000]

            date_str = ""
            date_elem = soup.select_one(date_sel)
            if date_elem:
                date_str = date_elem.get_text(strip=True)[:50]
        except ImportError:
            # Fallback: basic HTML strip (same as current CatalystScout)
            import re

            body = re.sub(r"<[^>]+>", " ", html)
            body = re.sub(r"\s+", " ", body).strip()[:3000]
    except Exception as exc:
        logger.debug("Scrape failed for %s (%s): %s", name, url, exc)
        return None

    return {
        "title": title,
        "url": url,
        "description": body[:2000],
        "source": name,
        "portal_type": portal_type,
    }


def _enabled() -> bool:
    return os.getenv("REOS_COUNTRY_SCRAPER_ENABLED", "1") in ("1", "true", "yes")


__all__ = ["scrape_portal"]

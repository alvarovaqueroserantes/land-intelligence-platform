"""Outbound fetch policy: SSRF-safe and never a portal whose terms forbid automated collection."""
from __future__ import annotations

import pytest

from src.runtime.url_safety import TOS_BLOCKED_DOMAINS, is_fetch_allowed, is_tos_blocked


@pytest.mark.parametrize(
    "target",
    [
        "https://www.funda.nl/koop/amsterdam/",
        "http://funda.nl",
        "https://api.funda.nl/v1/listings?x=1",
        "www.funda.nl",
        "FUNDA.NL",
    ],
)
def test_funda_is_blocked_in_every_form(target):
    assert is_tos_blocked(target)
    assert not is_fetch_allowed(target, resolve=False)


@pytest.mark.parametrize("target", ["https://www.pararius.nl/koophuizen", "https://notfunda.nl", "https://funda.nl.evil.example"])
def test_lookalikes_and_other_portals_are_not_tos_blocked(target):
    assert not is_tos_blocked(target)


@pytest.mark.parametrize(
    "target",
    ["http://169.254.169.254/latest/meta-data/", "http://127.0.0.1:8000/api", "file:///etc/passwd", "http://localhost/"],
)
def test_internal_targets_are_never_fetchable(target):
    assert not is_fetch_allowed(target, resolve=False)


def test_a_public_portal_is_fetchable():
    assert is_fetch_allowed("https://www.pararius.nl/koophuizen", resolve=False)


def test_funda_is_absent_from_the_listing_portal_registry():
    from src.agentic_layer.agents.market_sweep import _GLOBAL_PORTAL_REGISTRY

    for iso2, domains in _GLOBAL_PORTAL_REGISTRY.items():
        for domain in domains:
            assert not is_tos_blocked(domain), f"{domain} ({iso2}) is ToS-blocked but still registered"
    assert "funda.nl" in TOS_BLOCKED_DOMAINS


def test_listing_extractor_refuses_blocked_urls_before_any_request():
    import asyncio

    from src.agentic_layer.agents.listing_deep_extractor import ListingDeepExtractor

    extractor = ListingDeepExtractor()

    async def _must_not_be_called():
        raise AssertionError("an HTTP client was requested for a blocked URL")

    extractor._get_client = _must_not_be_called  # type: ignore[method-assign]
    assert asyncio.run(extractor._fetch_page("https://www.funda.nl/koop/example_city/")) is None
    assert asyncio.run(extractor._fetch_page("http://169.254.169.254/latest/")) is None

"""Phase 2 — SSRF outbound-URL guard (D-007)."""
from __future__ import annotations

import pytest

from src.runtime.url_safety import is_safe_outbound_url


@pytest.mark.parametrize("url", [
    "https://www.google.com/maps/search/foo/@1.0,2.0,12z",
    "https://api.brightdata.com/request",
    "http://example.com/path",
])
def test_public_https_allowed(url: str) -> None:
    assert is_safe_outbound_url(url, resolve=False) is True


@pytest.mark.parametrize("url", [
    "http://169.254.169.254/latest/meta-data/",   # cloud metadata (link-local)
    "http://127.0.0.1:8000/admin",                # loopback
    "http://10.0.0.5/internal",                   # private
    "http://192.168.1.1/",                        # private
    "http://172.16.0.1/",                         # private
    "http://[::1]/",                              # ipv6 loopback
    "http://0.0.0.0/",                            # unspecified
    "http://localhost/",                          # blocked hostname
    "http://metadata.google.internal/",           # gcp metadata host
])
def test_internal_targets_blocked(url: str) -> None:
    assert is_safe_outbound_url(url, resolve=False) is False


@pytest.mark.parametrize("url", [
    "ftp://example.com/x",       # non-http scheme
    "file:///etc/passwd",        # file scheme
    "gopher://x/",               # exotic scheme
    "",                          # empty
    "not a url",                 # no scheme/host
])
def test_bad_scheme_or_garbage_blocked(url: str) -> None:
    assert is_safe_outbound_url(url, resolve=False) is False

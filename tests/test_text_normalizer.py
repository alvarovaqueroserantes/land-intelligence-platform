"""S3 — text_normalizer tests (parity + transliteration + pack stopwords)."""
from __future__ import annotations

import pytest

from src.agentic_layer.services.text_normalizer import (
    _DEFAULT_CANONICAL_STOPWORDS,
    _DEFAULT_TOKEN_STOPWORDS,
    canonicalize,
    name_tokens,
    reset_cache,
    stopwords_for_country,
    transliterate_to_ascii,
)


@pytest.fixture(autouse=True)
def _clean():
    reset_cache()
    yield
    reset_cache()


# ── Byte-equal parity with legacy _canonical_name ──────────────────────────


@pytest.mark.parametrize("raw,expected", [
    ("Peer B Holdings Ltd Example Site",          "peerj holdings example_site"),
    ("Example Operator Ltd Example Site Mas",    "example_operator example example_site mas"),
    ("PeerL CityS",               "peerl citys"),
    ("PEERI Corporation Limited",             "peeri corporation"),
    ("PeerC & Plantations Co.",        "peerc plantations"),
    ("The Company Ltd",                 ""),
])
def test_canonicalize_legacy_parity(raw, expected):
    assert canonicalize(raw) == expected


def test_canonicalize_empty_inputs():
    assert canonicalize(None) == ""
    assert canonicalize("") == ""
    assert canonicalize("   ") == ""


# ── Transliteration ─────────────────────────────────────────────────────────


def test_transliteration_handles_diacritics():
    assert canonicalize("São Paulo Açúcar") == "sao paulo acucar"
    assert canonicalize("Café Münchner") == "cafe munchner"


def test_transliterate_to_ascii_passthrough_empty():
    assert transliterate_to_ascii("") == ""
    assert transliterate_to_ascii(None) == ""  # type: ignore[arg-type]


# ── Stopword sets diverge by purpose ────────────────────────────────────────


def test_default_stopword_sets_differ():
    assert _DEFAULT_CANONICAL_STOPWORDS != _DEFAULT_TOKEN_STOPWORDS
    assert _DEFAULT_TOKEN_STOPWORDS.issubset(_DEFAULT_CANONICAL_STOPWORDS)


def test_canonical_uses_broader_set():
    # "ltd" is in the canonical set but NOT in the token set.
    assert "ltd" in _DEFAULT_CANONICAL_STOPWORDS
    assert "ltd" not in _DEFAULT_TOKEN_STOPWORDS


# ── name_tokens parity ──────────────────────────────────────────────────────


def test_name_tokens_legacy_parity():
    tokens = name_tokens("Example Operator Ltd Example Site")
    assert tokens == {"example_operator", "example", "example_site"}


def test_name_tokens_short_fragments_dropped():
    tokens = name_tokens("a bc def ghi")
    # 'a' (1), 'bc' (2) both dropped (≤ 2 chars)
    assert tokens == {"def", "ghi"}


def test_name_tokens_handles_diacritics():
    tokens = name_tokens("São Paulo Açúcar Ltda")
    assert "sao" in tokens
    assert "paulo" in tokens
    assert "acucar" in tokens


# ── Pack-driven stopwords ──────────────────────────────────────────────────


def test_stopwords_for_my_default():
    """MY pack carries no `name_stopwords` block yet → falls back to default."""
    sw = stopwords_for_country("MY", purpose="canonical")
    assert sw == _DEFAULT_CANONICAL_STOPWORDS


def test_stopwords_for_unknown_country_falls_back_to_default():
    sw = stopwords_for_country("ZZ", purpose="canonical")
    assert sw == _DEFAULT_CANONICAL_STOPWORDS


def test_stopwords_for_country_none_returns_default():
    assert stopwords_for_country(None, purpose="canonical") == _DEFAULT_CANONICAL_STOPWORDS
    assert stopwords_for_country(None, purpose="tokens") == _DEFAULT_TOKEN_STOPWORDS


# ── Custom stopword set passed explicitly ──────────────────────────────────


def test_canonicalize_with_custom_stopwords():
    """Brazilian operator passes `{ltda, sa}` and the canonicalisation
    drops them appropriately."""
    custom = frozenset({"ltda", "sa", "the"})
    assert canonicalize("São Paulo Açúcar Ltda", stopwords=custom) == "sao paulo acucar"


def test_name_tokens_with_custom_stopwords():
    custom = frozenset({"corp", "inc"})
    tokens = name_tokens("ACME Corp Inc Manufacturing", stopwords=custom)
    assert "acme" in tokens
    assert "manufacturing" in tokens
    assert "corp" not in tokens
    assert "inc" not in tokens


# ── Idempotency ────────────────────────────────────────────────────────────


def test_canonicalize_idempotent():
    raw = "Peer B Holdings Ltd Example Site"
    once = canonicalize(raw)
    twice = canonicalize(once)
    # Idempotent: re-canonicalising an already-canonical string yields itself.
    assert once == twice

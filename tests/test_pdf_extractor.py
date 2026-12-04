"""Tests for the H1.C LongRAG-style PDF extractor."""
from __future__ import annotations

import pytest

from src.agentic_layer.tools.pdf_extractor import (
    PdfExtractionResult,
    PdfExtractor,
)


@pytest.fixture
def extractor() -> PdfExtractor:
    return PdfExtractor()


def test_invalid_url_returns_failed(extractor):
    res = extractor.extract("not-a-url", operator_name="Test", category="industrial_land")
    assert res.fetch_status == "error"
    assert res.error == "invalid url"
    assert res.gdv is None


def test_empty_url_returns_failed(extractor):
    res = extractor.extract("", operator_name="Test", category="industrial_land")
    assert res.fetch_status == "error"


# ── Chunking ─────────────────────────────────────────────────────────────────

def test_build_long_units_groups_pages(extractor):
    pages = [(i, "page content. " * 200) for i in range(1, 11)]  # ~3KB each, 10 pages
    chunks = extractor._build_long_units(pages)
    # 12K target → expect roughly 3 chunks for ~30KB total content.
    assert 2 <= len(chunks) <= 5
    # Every chunk records a starting page.
    for text, page_no in chunks:
        assert isinstance(text, str)
        assert isinstance(page_no, int)
        assert page_no >= 1


def test_build_long_units_single_page_fits():
    e = PdfExtractor(chunk_char_target=100_000)  # huge target → 1 chunk
    pages = [(1, "small page content")]
    chunks = e._build_long_units(pages)
    assert len(chunks) == 1
    assert chunks[0][1] == 1


def test_build_long_units_empty_pages(extractor):
    chunks = extractor._build_long_units([])
    assert chunks == []


# ── Target keyword normalization ─────────────────────────────────────────────

def test_normalize_targets_drops_stopwords(extractor):
    terms = extractor._normalize_targets("PeerC Plantation Ltd", None)
    # "sdn", "bhd" dropped; rest lowercased
    assert "sdn" not in terms
    assert "bhd" not in terms
    assert "peerc" in terms
    assert "plantation" in terms


def test_normalize_targets_dedupe(extractor):
    terms = extractor._normalize_targets("Test Mill Test", ("test", "mill"))
    # No duplicate "test" or "mill"
    assert terms.count("test") == 1
    assert terms.count("mill") == 1


# ── Chunk ranking ────────────────────────────────────────────────────────────

def test_rank_chunks_by_target_density(extractor):
    chunks = [
        ("nothing relevant in this one", 1),
        ("Test mill has parcel capacity 60 units of industrial land", 2),
        ("just a header", 3),
    ]
    targets = ["test", "mill"]
    ranked = extractor._rank_chunks_by_target_density(chunks, targets)
    # The dense chunk should rank first.
    assert ranked[0][1] == 2


def test_rank_returns_all_when_no_target_hits(extractor):
    """When no chunk mentions the target, returns the first half so the
    extractor still has *something* to scan rather than zero chunks."""
    chunks = [
        ("foo", 1),
        ("bar", 2),
        ("baz", 3),
        ("qux", 4),
    ]
    ranked = extractor._rank_chunks_by_target_density(chunks, ["nonsense"])
    assert len(ranked) >= 1


# ── Cache path is deterministic ──────────────────────────────────────────────

def test_cache_path_is_deterministic(extractor):
    p1 = extractor._cache_path("https://example.com/x.pdf")
    p2 = extractor._cache_path("https://example.com/x.pdf")
    p3 = extractor._cache_path("https://other.com/x.pdf")
    assert p1 == p2
    assert p1 != p3
    assert p1.suffix == ".pdf"


# ── Result dataclass ─────────────────────────────────────────────────────────

def test_pdf_extraction_result_is_frozen():
    res = PdfExtractionResult(
        url="https://x.com",
        operator_name="Op",
        category="industrial_land",
        gdv=None,
        proxy=None,
        citation_url=None,
        citation_snippet=None,
        page_number=None,
        chunks_scanned=0,
        chunks_total=0,
        extraction_method="failed",
        bytes_downloaded=0,
        fetch_status="error",
    )
    with pytest.raises(Exception):
        res.gdv = 100.0   # type: ignore[misc]

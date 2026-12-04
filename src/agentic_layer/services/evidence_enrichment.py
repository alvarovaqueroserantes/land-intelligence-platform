"""H1.B — Active Evidence Enrichment.

Wraps the existing Brave-Search-snippet web-evidence pipeline with three
research-grounded improvements:

  1. CRAG-style retrieval grading on the merged snippet blob.
  2. FLARE-style **active re-search** (capped at 1 extra hop) when the
     grade comes back GENERIC_LISTING. The follow-up Brave query is
     asset-class-aware (industrial_land → area/price-per-sqm keywords,
     residential_land → plot-size/price keywords, etc.).
  3. LongRAG-style **PDF reading** for any PDF URL surfaced by the search
     stages. The PDF extractor runs in a parallel asyncio fan-out.

The enrichment result is encoded back into the evidence blob as a small
set of structured `[VERDICT: ...]` and `[PDF: ...]` headers that the
downstream LLM/specialist hook can parse to lift candidates directly to
Tier-1 (`web_evidence_cited`) without paying for another LLM call.

References:
  - CRAG (arXiv:2401.15884) — Corrective RAG with retrieval evaluator.
  - FLARE (arXiv:2305.06983) — Forward-looking active retrieval.
  - LongRAG (arXiv:2406.15319) — Long-context PDF reading.
"""
from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Callable

from src.agentic_layer.services.retrieval_evaluator import (
    EvidenceGrade,
    EvidenceVerdict,
    get_retrieval_evaluator,
)
from src.agentic_layer.tools.pdf_extractor import (
    PdfExtractionResult,
    get_pdf_extractor,
)
from src.config.logger import get_logger

logger = get_logger("EvidenceEnrichment")


# Per-asset-class value-bearing keyword tails for the FLARE re-search hop.
_CATEGORY_RESEARCH_KEYWORDS: dict[str, str] = {
    "industrial_land":        "land area sqm price per sqm for sale plot size title",
    "residential_land":       "plot size sqm price per sqm development land for sale",
    "commercial_land":        "land area sqm price per sqm frontage commercial site for sale",
    "agricultural_land":      "land area acres hectares price per acre farmland for sale",
    "mixed_development_land":  "land area sqm gross development value mixed use site for sale",
    "transit_oriented_land":   "land area sqm price per sqm plot ratio near station for sale",
}

# Verdict headers — prefixed onto the evidence blob so they survive the
# string-based pipeline without breaking any caller.
HEADER_PREFIX_VERDICT = "[H1_VERDICT"
HEADER_PREFIX_PDF     = "[H1_PDF"

# Parser regexes (used by the qualify-time consumer to decode the headers).
# TODO(land): deep — the header field name `gdv` is the kept
# cross-module serialization slot (it carries a GDV/valuation scalar in the
# land domain; renaming requires changing the writer, this regex, and
# `parse_structured_verdict` in lockstep, plus `test_evidence_enrichment.py`).
_VERDICT_HEADER_REGEX = re.compile(
    r"\[H1_VERDICT\s+grade=(?P<grade>[a-z_]+)"
    r"(?:\s+gdv=(?P<gdv>[\d.eE+-]+))?"
    r"(?:\s+confidence=(?P<confidence>[\d.eE+-]+))?"
    r"(?:\s+source=(?P<source>[A-Za-z0-9_]+))?"
    r"(?:\s+citation_url=(?P<citation_url>\S+))?"
    r"\s*\]"
)

_PDF_HEADER_REGEX = re.compile(
    r"\[H1_PDF\s+url=(?P<url>\S+)"
    r"\s+gdv=(?P<gdv>[\d.eE+-]+|None)"
    r"(?:\s+page=(?P<page>\d+))?"
    r"(?:\s+method=(?P<method>[a-z_]+))?"
    r"\s*\]"
)


@dataclass(frozen=True)
class EnrichedEvidence:
    """Result of running the H1 pipeline over a single candidate's blob."""
    blob: str
    verdict: EvidenceVerdict
    pdf_results: tuple[PdfExtractionResult, ...] = field(default_factory=tuple)
    research_hops_used: int = 0
    research_queries_used: tuple[str, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class StructuredVerdictFromBlob:
    """Parsed form of the H1 headers — read by the specialist override
    when deciding whether to skip its own scan."""
    grade: str
    gdv: float | None
    confidence: float | None
    source: str | None
    citation_url: str | None
    pdf_gdv: float | None
    pdf_citation_url: str | None
    pdf_page: int | None
    pdf_method: str | None


# ── Public API ──────────────────────────────────────────────────────────────

def enrich_evidence_blob(
    blob: str,
    *,
    candidate: dict[str, Any],
    category: str | None,
    search_callback: Callable[[str], list[dict[str, Any]]] | None,
    snippet_max_chars: int = 600,
    enable_active_research: bool = True,
    enable_pdf_extraction: bool = True,
    max_pdf_fetches: int | None = None,
    research_hops_budget: int = 1,
) -> EnrichedEvidence:
    """Run the H1 enrichment pipeline on a single candidate's evidence blob.

    Returns an :class:`EnrichedEvidence` with the (possibly augmented)
    blob containing structured `[H1_VERDICT ...]` / `[H1_PDF ...]` headers
    that downstream LLM and specialist code can parse.

    Parameters
    ----------
    blob
        The current evidence string (Brave Stage 1+2 output).
    candidate
        The discovery candidate listing (for name + lat/lon).
    category
        Asset class (e.g. 'industrial_land', 'residential_land'). Drives the
        FLARE re-search keyword tail and the retrieval-evaluator land-signal regex.
    search_callback
        Function `query → list[result_dict]` from the agent's web search.
        When `None`, the active-research stage is skipped.
    enable_active_research
        When False, skip the FLARE re-search hop entirely.
    enable_pdf_extraction
        When False, skip the LongRAG PDF stage.
    """
    evaluator = get_retrieval_evaluator()
    cat = (category or "").strip().lower()
    company_name = (candidate.get("company_name") or candidate.get("name") or "").strip()

    # ── 1. CRAG grading on the as-given blob ────────────────────────────
    verdict = evaluator.evaluate(blob, category=cat, candidate=candidate)

    # ── 2. FLARE active research — only on GENERIC_LISTING / NOISE ──────
    research_hops_used = 0
    research_queries_used: list[str] = []
    warnings: list[str] = []

    if (
        enable_active_research
        and search_callback is not None
        and verdict.grade in (EvidenceGrade.GENERIC_LISTING, EvidenceGrade.NOISE)
        and research_hops_budget > 0
        and company_name
    ):
        keyword_tail = _CATEGORY_RESEARCH_KEYWORDS.get(cat) or "capacity tonnes annual report"
        followup_query = f'"{company_name}" {keyword_tail}'
        try:
            extra_results = search_callback(followup_query) or []
        except Exception as exc:  # noqa: BLE001
            logger.debug("FLARE re-search failed for %s: %s", company_name, exc)
            extra_results = []
            warnings.append(f"re_search_failed:{type(exc).__name__}")
        research_hops_used = 1
        research_queries_used.append(followup_query)

        if extra_results:
            extra_parts: list[str] = []
            for item in extra_results[:3]:
                title = str(item.get("title", "")).strip()
                url = str(item.get("url", item.get("href", ""))).strip()
                body = str(item.get("description", item.get("body", ""))).strip()
                if body:
                    trimmed = body[:snippet_max_chars]
                    if len(body) > snippet_max_chars:
                        trimmed += " […]"
                    extra_parts.append(f"- {title} ({url}): {trimmed}")
            if extra_parts:
                augmented = "[FLARE_ACTIVE_RESEARCH — category-aware follow-up query]\n" + "\n".join(extra_parts)
                blob = (blob + "\n\n" + augmented) if blob else augmented
                # Re-evaluate now that the blob has more content.
                verdict = evaluator.evaluate(blob, category=cat, candidate=candidate)

    # ── 3. LongRAG PDF stage — pull any PDF URLs found in the blob ──────
    pdf_results: list[PdfExtractionResult] = []
    if enable_pdf_extraction:
        pdf_urls = _extract_pdf_urls(blob)
        budget = int(os.getenv("REOS_PDF_FETCH_MAX_PER_CANDIDATE",
                                str(max_pdf_fetches or 2)))
        pdf_urls = pdf_urls[: max(0, budget)]
        if pdf_urls:
            extractor = get_pdf_extractor()
            # Parallel fetch — bounded so we don't open 10 sockets.
            workers = min(len(pdf_urls), 3)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(
                        extractor.extract,
                        url,
                        operator_name=company_name,
                        category=cat,
                    ): url
                    for url in pdf_urls
                }
                for fut in as_completed(futures):
                    try:
                        res = fut.result()
                        pdf_results.append(res)
                    except Exception as exc:  # noqa: BLE001
                        url = futures[fut]
                        logger.debug("PDF extract failed for %s: %s", url, exc)
                        warnings.append(f"pdf_extract_failed:{type(exc).__name__}")

        # If a PDF surfaced an explicit valuation figure, *upgrade* the verdict.
        pdf_hit = next(
            (p for p in pdf_results if p.gdv is not None),
            None,
        )
        if pdf_hit is not None and verdict.grade not in (
            EvidenceGrade.CONTAINS_EXPLICIT_GDV,
        ):
            verdict = EvidenceVerdict(
                grade=EvidenceGrade.CONTAINS_EXPLICIT_GDV,
                confidence=0.88,
                extracted_gdv=pdf_hit.gdv,
                extracted_proxy=None,
                citation_url=pdf_hit.citation_url,
                citation_snippet=pdf_hit.citation_snippet,
                reasoning=(
                    f"PDF extraction found GDV {pdf_hit.gdv:.0f} on "
                    f"page {pdf_hit.page_number} via {pdf_hit.extraction_method}"
                ),
            )
        elif pdf_hit is None and verdict.grade == EvidenceGrade.GENERIC_LISTING:
            # See if a PDF gave us a proxy instead.
            proxy_hit = next(
                (p for p in pdf_results if p.proxy is not None),
                None,
            )
            if proxy_hit is not None:
                verdict = EvidenceVerdict(
                    grade=EvidenceGrade.CONTAINS_CAPACITY_PROXY,
                    confidence=0.78,
                    extracted_gdv=None,
                    extracted_proxy=proxy_hit.proxy,
                    citation_url=proxy_hit.citation_url,
                    citation_snippet=proxy_hit.citation_snippet,
                    reasoning=(
                        f"PDF extraction surfaced a capacity proxy on page "
                        f"{proxy_hit.page_number} via {proxy_hit.extraction_method}"
                    ),
                )

    # ── 4. Encode verdict + PDF results as structured headers ───────────
    headers: list[str] = [_format_verdict_header(verdict)]
    for pdf in pdf_results:
        headers.append(_format_pdf_header(pdf))
    enriched_blob = "\n".join(headers) + ("\n" + blob if blob else "")

    return EnrichedEvidence(
        blob=enriched_blob,
        verdict=verdict,
        pdf_results=tuple(pdf_results),
        research_hops_used=research_hops_used,
        research_queries_used=tuple(research_queries_used),
        warnings=tuple(warnings),
    )


def parse_structured_verdict(blob: str | None) -> StructuredVerdictFromBlob | None:
    """Parse the `[H1_VERDICT ...]` and (optionally) `[H1_PDF ...]`
    headers out of an enriched blob. Returns None if the blob has no
    H1 headers.
    """
    if not blob:
        return None
    m = _VERDICT_HEADER_REGEX.search(blob)
    if not m:
        return None
    gd = m.groupdict()
    pdf_m = _PDF_HEADER_REGEX.search(blob)
    pdf_t = None
    pdf_url = None
    pdf_page = None
    pdf_method = None
    if pdf_m:
        pdf_gd = pdf_m.groupdict()
        pdf_t_raw = pdf_gd.get("gdv")
        if pdf_t_raw and pdf_t_raw != "None":
            try:
                pdf_t = float(pdf_t_raw)
            except ValueError:
                pdf_t = None
        pdf_url = pdf_gd.get("url")
        try:
            pdf_page = int(pdf_gd.get("page")) if pdf_gd.get("page") else None
        except (TypeError, ValueError):
            pdf_page = None
        pdf_method = pdf_gd.get("method")

    return StructuredVerdictFromBlob(
        grade=gd.get("grade") or "unknown",
        gdv=_safe_float(gd.get("gdv")),
        confidence=_safe_float(gd.get("confidence")),
        source=gd.get("source"),
        citation_url=gd.get("citation_url"),
        pdf_gdv=pdf_t,
        pdf_citation_url=pdf_url,
        pdf_page=pdf_page,
        pdf_method=pdf_method,
    )


# ── Internals ──────────────────────────────────────────────────────────────

_URL_REGEX = re.compile(r"https?://\S+", re.IGNORECASE)
_PDF_URL_REGEX = re.compile(r"https?://\S+\.pdf(?:[?#]\S*)?", re.IGNORECASE)


def _extract_pdf_urls(blob: str) -> list[str]:
    if not blob:
        return []
    raw = _PDF_URL_REGEX.findall(blob)
    out: list[str] = []
    seen: set[str] = set()
    for url in raw:
        clean = url.rstrip(").,;]")
        if clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


def _format_verdict_header(verdict: EvidenceVerdict) -> str:
    parts = [f"{HEADER_PREFIX_VERDICT} grade={verdict.grade.value}"]
    if verdict.extracted_gdv is not None:
        parts.append(f"gdv={verdict.extracted_gdv:.1f}")
    parts.append(f"confidence={verdict.confidence:.2f}")
    parts.append("source=retrieval_evaluator")
    if verdict.citation_url:
        # Trim trailing brackets / whitespace.
        cite = verdict.citation_url.strip().split()[0]
        parts.append(f"citation_url={cite}")
    return " ".join(parts) + "]"


def _format_pdf_header(pdf: PdfExtractionResult) -> str:
    url = pdf.url or "?"
    t = pdf.gdv
    t_str = f"{t:.1f}" if t is not None else "None"
    out = f"{HEADER_PREFIX_PDF} url={url} gdv={t_str}"
    if pdf.page_number is not None:
        out += f" page={pdf.page_number}"
    out += f" method={pdf.extraction_method}"
    return out + "]"


def _safe_float(s: str | None) -> float | None:
    if not s:
        return None
    try:
        return float(s)
    except (TypeError, ValueError):
        return None

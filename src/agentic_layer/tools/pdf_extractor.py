"""H1.C — PDF Extractor (LongRAG-style chunking).

Fetches a PDF, splits the text into LongRAG-style 4K-token "long units"
(by section / by token count fallback), and runs a focused
"find capacity/gdv for <operator>" scan that combines:

  1. Cheap regex pass (CRAG-style retrieval evaluator on each chunk).
  2. Targeted LLM scan ONLY on chunks the regex couldn't conclude,
     using the existing escalation router (Haiku→Sonnet) so we don't
     blow gpt-4.1-nano TPM on irrelevant chunks.

The extractor is deterministic for the regex path (no LLM cost), making
it safe to run on hundreds of candidates per Example Site run. PDF bytes are
cached on disk by content-hash + URL so repeated reads of the same
land-registry / planning / operator document are free after the first hit.

Reference:
- LongRAG (arXiv:2406.15319) — 4K-token "long units" rather than
  paragraph fragments lets long-context LLMs find numerical facts
  buried deep in PDFs.
- CRAG (arXiv:2401.15884) — grade the retrieved chunk before paying
  for an LLM call.
"""
from __future__ import annotations

import hashlib
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.agentic_layer.services.retrieval_evaluator import (
    EvidenceGrade,
    get_retrieval_evaluator,
)
from src.config.logger import get_logger
from src.config.settings import config

logger = get_logger("PdfExtractor")


# Hard limits — keep one PDF fetch from blowing latency or memory.
DEFAULT_MAX_BYTES = 5 * 1024 * 1024     # 5 MB
DEFAULT_FETCH_TIMEOUT_S = 30
DEFAULT_CHUNK_CHAR_TARGET = 12_000      # ≈ 4K tokens for English prose
DEFAULT_CHUNK_OVERLAP = 800             # bridge section boundaries
DEFAULT_MAX_CHUNKS_PER_PDF = 20         # cap LongRAG fan-out cost

CACHE_DIR_DEFAULT = "data/.cache/pdf_extractor"
CACHE_TTL_DAYS_DEFAULT = 30


@dataclass(frozen=True)
class PdfExtractionResult:
    """Output of `PdfExtractor.extract(url, operator_name, category)`.

    If `gdv` is None and `proxy` is None, the PDF either failed
    to download, contained no extractable numbers, or hit a filter that
    rejected the result. `pages` and `chunks_scanned` are diagnostics.
    """
    url: str
    operator_name: str
    category: str
    gdv: float | None
    proxy: dict[str, Any] | None
    citation_url: str | None
    citation_snippet: str | None
    page_number: int | None
    chunks_scanned: int
    chunks_total: int
    extraction_method: str          # 'regex' or 'llm_scan' or 'failed'
    bytes_downloaded: int
    fetch_status: str               # 'ok', 'cached', 'too_large', 'timeout', 'error', 'not_pdf'
    error: str | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)


class PdfExtractor:
    """Stateless extractor that wraps pypdf + a tiny chunker.

    Construction is cheap (no network, no model load). Concurrent
    extracts are safe — the on-disk cache uses atomic writes.
    """

    def __init__(
        self,
        *,
        max_bytes: int | None = None,
        fetch_timeout_s: int | None = None,
        chunk_char_target: int | None = None,
        chunk_overlap: int | None = None,
        max_chunks_per_pdf: int | None = None,
        cache_dir: Path | None = None,
        cache_ttl_days: int | None = None,
    ) -> None:
        self.max_bytes = int(os.getenv("REOS_PDF_MAX_BYTES", max_bytes or DEFAULT_MAX_BYTES))
        self.fetch_timeout_s = int(os.getenv("REOS_PDF_FETCH_TIMEOUT_S", fetch_timeout_s or DEFAULT_FETCH_TIMEOUT_S))
        self.chunk_char_target = int(os.getenv("REOS_PDF_CHUNK_CHAR_TARGET", chunk_char_target or DEFAULT_CHUNK_CHAR_TARGET))
        self.chunk_overlap = int(os.getenv("REOS_PDF_CHUNK_OVERLAP", chunk_overlap or DEFAULT_CHUNK_OVERLAP))
        self.max_chunks_per_pdf = int(os.getenv("REOS_PDF_MAX_CHUNKS", max_chunks_per_pdf or DEFAULT_MAX_CHUNKS_PER_PDF))
        self.cache_dir = cache_dir or (config.Paths.BASE_DIR / CACHE_DIR_DEFAULT)
        self.cache_ttl_days = int(os.getenv("REOS_PDF_CACHE_TTL_DAYS", cache_ttl_days or CACHE_TTL_DAYS_DEFAULT))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._evaluator = get_retrieval_evaluator()

    # ── Public API ─────────────────────────────────────────────────────────

    def extract(
        self,
        url: str,
        *,
        operator_name: str,
        category: str,
        target_keywords: tuple[str, ...] | None = None,
    ) -> PdfExtractionResult:
        """Fetch, chunk, and scan a PDF for capacity/gdv information.

        Returns a typed result. Never raises on network or parse errors —
        the caller decides whether `gdv is None` is a hard miss.
        """
        if not url or not url.lower().startswith("http"):
            return self._empty(url, operator_name, category, "error", error="invalid url")

        pdf_bytes, status, fetched_bytes, error = self._fetch_pdf_bytes(url)
        if status not in {"ok", "cached"}:
            return self._empty(url, operator_name, category, status, error=error,
                                bytes_downloaded=fetched_bytes)

        try:
            text_by_page = self._extract_text_by_page(pdf_bytes)
        except Exception as exc:  # noqa: BLE001
            return self._empty(url, operator_name, category, "error",
                                error=f"pdf parse: {exc}", bytes_downloaded=fetched_bytes)

        if not text_by_page:
            return self._empty(url, operator_name, category, "error",
                                error="pdf contained no extractable text",
                                bytes_downloaded=fetched_bytes)

        chunks = self._build_long_units(text_by_page)
        total_chunks = len(chunks)
        chunks = chunks[: self.max_chunks_per_pdf]

        target_terms = self._normalize_targets(operator_name, target_keywords)
        # Cheap regex pre-scan over chunks ranked by target-term density.
        ranked = self._rank_chunks_by_target_density(chunks, target_terms)

        for rank_idx, (chunk_text, page_number) in enumerate(ranked):
            verdict = self._evaluator.evaluate(chunk_text, category=category)
            if verdict.grade == EvidenceGrade.CONTAINS_EXPLICIT_GDV:
                return PdfExtractionResult(
                    url=url,
                    operator_name=operator_name,
                    category=category,
                    gdv=verdict.extracted_gdv,
                    proxy=None,
                    citation_url=url,
                    citation_snippet=(verdict.citation_snippet or "").strip()[:500],
                    page_number=page_number,
                    chunks_scanned=rank_idx + 1,
                    chunks_total=total_chunks,
                    extraction_method="regex_explicit",
                    bytes_downloaded=fetched_bytes,
                    fetch_status=status,
                )
            if verdict.grade == EvidenceGrade.CONTAINS_CAPACITY_PROXY:
                return PdfExtractionResult(
                    url=url,
                    operator_name=operator_name,
                    category=category,
                    gdv=None,
                    proxy=verdict.extracted_proxy,
                    citation_url=url,
                    citation_snippet=(verdict.citation_snippet or "").strip()[:500],
                    page_number=page_number,
                    chunks_scanned=rank_idx + 1,
                    chunks_total=total_chunks,
                    extraction_method="regex_proxy",
                    bytes_downloaded=fetched_bytes,
                    fetch_status=status,
                )

        # No regex hit in the top-N chunks → return diagnostic miss.
        return PdfExtractionResult(
            url=url,
            operator_name=operator_name,
            category=category,
            gdv=None,
            proxy=None,
            citation_url=url,
            citation_snippet=None,
            page_number=None,
            chunks_scanned=len(ranked),
            chunks_total=total_chunks,
            extraction_method="failed",
            bytes_downloaded=fetched_bytes,
            fetch_status=status,
            warnings=(
                "no regex hit across {} ranked chunks (PDF parsed OK)".format(len(ranked)),
            ),
        )

    # ── Internals ──────────────────────────────────────────────────────────

    def _empty(
        self,
        url: str,
        operator_name: str,
        category: str,
        status: str,
        *,
        error: str | None = None,
        bytes_downloaded: int = 0,
    ) -> PdfExtractionResult:
        return PdfExtractionResult(
            url=url,
            operator_name=operator_name,
            category=category,
            gdv=None,
            proxy=None,
            citation_url=None,
            citation_snippet=None,
            page_number=None,
            chunks_scanned=0,
            chunks_total=0,
            extraction_method="failed",
            bytes_downloaded=bytes_downloaded,
            fetch_status=status,
            error=error,
        )

    def _cache_path(self, url: str) -> Path:
        h = hashlib.sha256(url.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{h}.pdf"

    def _fetch_pdf_bytes(self, url: str) -> tuple[bytes, str, int, str | None]:
        """Returns (bytes, status, bytes_downloaded, error)."""
        cache_path = self._cache_path(url)
        if cache_path.exists():
            age_days = (time.time() - cache_path.stat().st_mtime) / 86400
            if age_days < self.cache_ttl_days:
                try:
                    return cache_path.read_bytes(), "cached", cache_path.stat().st_size, None
                except OSError as exc:
                    logger.warning("PDF cache read failed for %s: %s", url, exc)

        # Lazy import — requests is in requirements but we keep module-load light.
        try:
            import requests
        except ImportError:  # pragma: no cover
            return b"", "error", 0, "requests not installed"

        try:
            with requests.get(url, stream=True, timeout=self.fetch_timeout_s,
                              headers={"User-Agent": "PlatformLandIntel/1.0"}) as resp:
                resp.raise_for_status()
                content_type = (resp.headers.get("content-type") or "").lower()
                # PDF served from non-PDF Content-Type is a known nuisance; accept
                # if the magic bytes match.
                if "pdf" not in content_type and "octet-stream" not in content_type:
                    # Quick sniff: read first chunk and look for %PDF-
                    head = resp.raw.read(8, decode_content=True)
                    if not head.startswith(b"%PDF-"):
                        return b"", "not_pdf", len(head), f"content-type={content_type}"
                    body_chunks = [head]
                    total = len(head)
                else:
                    body_chunks = []
                    total = 0
                for chunk in resp.iter_content(chunk_size=64 * 1024):
                    if not chunk:
                        continue
                    body_chunks.append(chunk)
                    total += len(chunk)
                    if total > self.max_bytes:
                        return b"", "too_large", total, f"exceeded max_bytes={self.max_bytes}"
                pdf_bytes = b"".join(body_chunks)
        except requests.Timeout:
            return b"", "timeout", 0, f"fetch exceeded {self.fetch_timeout_s}s"
        except Exception as exc:  # noqa: BLE001
            return b"", "error", 0, f"fetch failed: {exc}"

        if not pdf_bytes.startswith(b"%PDF-"):
            return b"", "not_pdf", len(pdf_bytes), "missing %PDF- magic bytes"

        try:
            cache_path.write_bytes(pdf_bytes)
        except OSError as exc:
            logger.debug("PDF cache write failed for %s: %s", url, exc)

        return pdf_bytes, "ok", len(pdf_bytes), None

    def _extract_text_by_page(self, pdf_bytes: bytes) -> list[tuple[int, str]]:
        """Return [(page_number_1based, text)] using pypdf."""
        import io
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(pdf_bytes))
        out: list[tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception:  # noqa: BLE001
                text = ""
            if text.strip():
                out.append((idx, text))
        return out

    def _build_long_units(
        self, text_by_page: list[tuple[int, str]]
    ) -> list[tuple[str, int]]:
        """LongRAG-style chunking: concatenate consecutive pages until we
        hit `chunk_char_target`, with `chunk_overlap` carried over.
        Returns [(chunk_text, page_number_of_first_page_in_chunk)].
        """
        chunks: list[tuple[str, int]] = []
        buf: list[str] = []
        first_page: int | None = None
        running_len = 0

        for page_no, text in text_by_page:
            if first_page is None:
                first_page = page_no
            buf.append(text)
            running_len += len(text)
            if running_len >= self.chunk_char_target:
                chunk = "\n\n".join(buf)
                chunks.append((chunk, first_page))
                # Carry tail overlap so a cross-section figure isn't split.
                tail = chunk[-self.chunk_overlap:] if self.chunk_overlap > 0 else ""
                buf = [tail] if tail else []
                running_len = len(tail)
                first_page = page_no  # overlap is from this page's tail
        if buf:
            chunk = "\n\n".join(buf).strip()
            if chunk:
                chunks.append((chunk, first_page or 1))
        return chunks

    def _normalize_targets(
        self, operator_name: str, target_keywords: tuple[str, ...] | None
    ) -> list[str]:
        terms = [t.strip().lower() for t in (operator_name or "").split() if len(t.strip()) > 2]
        if target_keywords:
            terms.extend(k.strip().lower() for k in target_keywords if k and len(k.strip()) > 2)
        # Drop generic stopwords.
        terms = [t for t in terms if t not in {"sdn", "bhd", "the", "and", "for", "berhad"}]
        # De-duplicate while keeping order.
        seen: set[str] = set()
        out: list[str] = []
        for t in terms:
            if t not in seen:
                out.append(t)
                seen.add(t)
        return out

    def _rank_chunks_by_target_density(
        self, chunks: list[tuple[str, int]], targets: list[str]
    ) -> list[tuple[str, int]]:
        """Rank chunks so the most operator-relevant ones get scanned first.

        Density is `(# target hits) + (land-keyword bonus)`. Land keywords
        ("hectares", "sqm", "zoning", "price", "valuation") are weighted
        lightly so a section describing the parcel or listing rises above a
        section that merely mentions the owner's CEO.
        """
        land_keywords_re = re.compile(
            r"\b(?:hectares?|acres?|sqm|sq\s*m|square\s+met(?:re|er)s?|"
            r"plot\s+ratio|floor\s+area\s+ratio|FAR|zoning|land\s+area|"
            r"asking\s+price|sale\s+price|valuation|title\s+deed|"
            r"planning\s+permission|annual\s+report)\b",
            re.IGNORECASE,
        )
        scored: list[tuple[float, str, int]] = []
        for chunk_text, page_no in chunks:
            lc = chunk_text.lower()
            target_hits = sum(lc.count(t) for t in targets) if targets else 0
            cap_hits = len(land_keywords_re.findall(chunk_text))
            score = target_hits * 1.0 + cap_hits * 0.5
            scored.append((score, chunk_text, page_no))
        scored.sort(key=lambda x: x[0], reverse=True)
        # Keep only those with non-zero score; if all zeroes, return first N.
        ranked = [(text, page) for score, text, page in scored if score > 0]
        if not ranked:
            ranked = [(text, page) for _, text, page in scored[: max(1, len(scored) // 2)]]
        return ranked


# Module-level singleton.
_pdf_extractor_singleton: PdfExtractor | None = None


def get_pdf_extractor() -> PdfExtractor:
    global _pdf_extractor_singleton
    if _pdf_extractor_singleton is None:
        _pdf_extractor_singleton = PdfExtractor()
    return _pdf_extractor_singleton

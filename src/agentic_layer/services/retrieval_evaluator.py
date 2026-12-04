"""H1.A — Retrieval Evaluator (CRAG-style).

Grades a web-evidence snippet against four categories so the qualify
path can branch:

    1. `contains_explicit_gdv`  → fast path: regex extracts a number,
       LLM only confirms unit. In the land domain this is an explicit
       valuation / area / price figure cited in the snippet. Caller emits
       Tier-1 (web_evidence_cited).
    2. `contains_capacity_proxy`    → snippet carries a land-scale signal
       (parcel area in sqm/acre/hectare and/or a price per sqm) rather than
       a finished gross development value. The land-signal scanner converts
       the proxy → a GDV estimate using the specialist's factor block. Caller
       can still emit Tier-1 because the citation is sourced.
    3. `generic_listing`            → snippet is a property-portal card or a
       directory entry with no numerical signal. Trigger active re-search
       (H1.B). On miss, fall through to specialist factor scaling (Tier-3).
    4. `noise`                      → snippet is irrelevant (different
       listing, unrelated text). Skip LLM call entirely; go to specialist.

The scalar carried by this verdict (`extracted_gdv`) is, in the
land domain, a **gross development value (GDV)** estimate — the field name
is retained because it is the cross-module contract.

The evaluator is deterministic and CPU-only — no LLM call required —
which keeps it inside the gpt-4.1-nano TPM budget. It can be wrapped by
a small-model verifier in the future if regex precision proves too low.

Reference: CRAG (arXiv:2401.15884) — Yan et al. 2024.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.agentic_layer.specialists._base import (
    _VOLUME_REGEX,
    _VOLUME_SHORTHAND_REGEX,
    _UNIT_TO_MULTIPLIER,
)
from src.config.logger import get_logger

logger = get_logger("RetrievalEvaluator")


class EvidenceGrade(str, Enum):
    """CRAG-style retrieval grade for a single snippet or merged blob.

    The enum VALUE `contains_explicit_gdv` is the cross-module grading
    contract (parsed by `evidence_enrichment` + `land_intel_agent` +
    `test_evidence_enrichment.py`). In the land domain it means "an explicit
    valuation / area / price figure was cited". The grade is an internal
    branch token — nothing here is shown to operators.
    """
    CONTAINS_EXPLICIT_GDV = "contains_explicit_gdv"
    CONTAINS_CAPACITY_PROXY   = "contains_capacity_proxy"
    GENERIC_LISTING           = "generic_listing"
    NOISE                     = "noise"


# ── Land-scale proxy patterns ───────────────────────────────────────────────
# A "proxy" here is a partial land signal (parcel area and/or price per square
# metre) that the scanner combines into a gross development value estimate, as
# opposed to an explicit GDV figure cited verbatim in the snippet.

# "5,000 sqm", "5000 m2", "2.5 acres", "1.2 hectares", "3 ha" → area in m².
_AREA_REGEX = re.compile(
    r"""
    (?P<value>\d{1,3}(?:[,\d]{0,9})?(?:\.\d+)?)        # 1 — 999,999,999.99
    \s*
    (?P<unit>sq\s?m|sqm|m2|m²|square\smet(?:re|er)s?|
             acres?|hectares?|ha)\b
    """,
    re.IGNORECASE | re.VERBOSE,
)

# "RM 1,200 per sqm", "$850/m2", "price per sqm 1,500" → price per m².
_PRICE_PER_SQM_REGEX = re.compile(
    r"""
    (?:(?:rm|myr|usd|sgd|idr|thb|vnd|php|\$|€|£)\s*)?   # optional currency
    (?P<value>\d{1,3}(?:[,\d]{0,9})?(?:\.\d+)?)
    \s*
    (?:per\s*|/)\s*
    (?:sq\s?m|sqm|m2|m²|square\smet(?:re|er)s?)\b
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Area-unit → square-metre multiplier (1 acre = 4046.86 m², 1 ha = 10,000 m²).
_AREA_UNIT_TO_SQM = {
    "sqm": 1.0,
    "sq m": 1.0,
    "m2": 1.0,
    "m²": 1.0,
    "square metre": 1.0,
    "square metres": 1.0,
    "square meter": 1.0,
    "square meters": 1.0,
    "acre": 4046.86,
    "acres": 4046.86,
    "hectare": 10_000.0,
    "hectares": 10_000.0,
    "ha": 10_000.0,
}

# Snippet-level "noise" indicators — when present in dominance, downgrade.
_NOISE_INDICATORS = (
    re.compile(r"\b(?:cookie|privacy\s+policy|terms\s+of\s+service)\b", re.IGNORECASE),
    re.compile(r"\b(?:404|page\s+not\s+found|access\s+denied)\b", re.IGNORECASE),
    re.compile(r"\b(?:lorem\s+ipsum)\b", re.IGNORECASE),
)

# Generic-listing indicators — property-portal card, directory pages.
_LISTING_INDICATORS = (
    re.compile(r"\bGoogle\s+Maps\b", re.IGNORECASE),
    re.compile(r"\bdirections?\b", re.IGNORECASE),
    re.compile(r"\b(?:rating|reviews?|stars)\b", re.IGNORECASE),
    re.compile(r"\b(?:phone|telephone|fax|address)\s*:", re.IGNORECASE),
)


@dataclass(frozen=True)
class EvidenceVerdict:
    """Output of the retrieval evaluator. Carries enough context that the
    downstream LLM/specialist can act without re-scanning the blob.

    `extracted_gdv` holds the GDV scalar in the land domain; the field
    name is part of the cross-module contract and is intentionally preserved.
    """
    grade: EvidenceGrade
    confidence: float                       # 0..1
    extracted_gdv: float | None     # GDV; populated when grade=CONTAINS_EXPLICIT_GDV
    extracted_proxy: dict[str, Any] | None  # land signals; populated when grade=CONTAINS_CAPACITY_PROXY
    citation_url: str | None
    citation_snippet: str | None
    reasoning: str
    warnings: tuple[str, ...] = field(default_factory=tuple)


class RetrievalEvaluator:
    """CRAG-style retrieval evaluator.

    Stateless. Subclass `evaluate(blob, *, category, candidate)` returns
    the verdict in O(len(blob)) regex scans plus a small amount of
    bookkeeping. No LLM call is required — the upstream qualify path may
    invoke an LLM to *act on* the verdict, but the grade itself is
    deterministic so it stays cheap.
    """

    NOISE_DENSITY_THRESHOLD = 2  # ≥2 noise patterns → call it noise
    LISTING_DENSITY_THRESHOLD = 2

    def evaluate(
        self,
        blob: str | None,
        *,
        category: str | None = None,
        candidate: dict[str, Any] | None = None,
    ) -> EvidenceVerdict:
        if not blob or not blob.strip():
            return EvidenceVerdict(
                grade=EvidenceGrade.NOISE,
                confidence=1.0,
                extracted_gdv=None,
                extracted_proxy=None,
                citation_url=None,
                citation_snippet=None,
                reasoning="empty or missing evidence blob",
            )

        # Trim to a sane scan window so we don't run regex on a 100KB blob.
        sample = blob[:8000]

        # 1. Explicit valuation figure in any unit (highest precedence).
        verdict = self._scan_explicit_gdv(sample)
        if verdict is not None:
            return verdict

        # 1b. Multilingual fallback (S3.5) — when the English regex
        # missed, scan in every non-English language declared in
        # `config/multilingual/unit_synonyms.yaml`. Lets a Spanish /
        # Mandarin / CountryB / Arabic snippet produce a Tier-1
        # verdict the same way an English one does.
        verdict = self._scan_multilingual_gdv(sample)
        if verdict is not None:
            return verdict

        # 2. Land-scale proxy (parcel area + price per sqm → GDV).
        cat = (category or "").strip().lower()
        proxy = self._scan_category_proxy(sample, category=cat)
        if proxy is not None:
            return proxy

        # 3. Noise vs generic-listing classification.
        noise_hits = sum(1 for r in _NOISE_INDICATORS if r.search(sample))
        if noise_hits >= self.NOISE_DENSITY_THRESHOLD:
            return EvidenceVerdict(
                grade=EvidenceGrade.NOISE,
                confidence=min(0.4 + 0.2 * noise_hits, 0.9),
                extracted_gdv=None,
                extracted_proxy=None,
                citation_url=None,
                citation_snippet=None,
                reasoning=f"{noise_hits} noise indicators (cookie/404/lorem) dominate the blob",
            )

        listing_hits = sum(1 for r in _LISTING_INDICATORS if r.search(sample))
        if listing_hits >= self.LISTING_DENSITY_THRESHOLD:
            return EvidenceVerdict(
                grade=EvidenceGrade.GENERIC_LISTING,
                confidence=min(0.5 + 0.15 * listing_hits, 0.95),
                extracted_gdv=None,
                extracted_proxy=None,
                citation_url=self._extract_first_url(sample),
                citation_snippet=sample[:240],
                reasoning=(
                    f"{listing_hits} directory/listing indicators (rating, "
                    "address, directions) suggest a property-portal card — no "
                    "extractable land-scale signal in this snippet"
                ),
            )

        # 4. Default — generic listing with no strong signal.
        return EvidenceVerdict(
            grade=EvidenceGrade.GENERIC_LISTING,
            confidence=0.4,
            extracted_gdv=None,
            extracted_proxy=None,
            citation_url=self._extract_first_url(sample),
            citation_snippet=sample[:240],
            reasoning="no explicit valuation and no land-scale proxy detected",
        )

    # ── Scanners ──────────────────────────────────────────────────────────

    def _scan_multilingual_gdv(self, blob: str) -> EvidenceVerdict | None:
        """S3.5 — Fallback multilingual scan.

        Returns the first plausible explicit-figure hit across non-English
        languages. Output mirrors `_scan_explicit_gdv` for downstream
        parity. The hit's scalar is carried as the GDV estimate.
        """
        try:
            from src.agentic_layer.services.multilingual_unit_extractor import scan
        except ImportError:
            return None
        try:
            hits = scan(blob, skip_english=True)
        except Exception:  # noqa: BLE001
            return None
        if not hits:
            return None
        hit = hits[0]
        ctx_start = max(0, hit.span[0] - 80)
        ctx_end = min(len(blob), hit.span[1] + 80)
        return EvidenceVerdict(
            grade=EvidenceGrade.CONTAINS_EXPLICIT_GDV,
            confidence=0.85,
            extracted_gdv=hit.gdv,
            extracted_proxy=None,
            citation_url=self._extract_url_near(blob, hit.span[0]),
            citation_snippet=blob[ctx_start:ctx_end].strip(),
            reasoning=(
                f"multilingual regex ({hit.iso_639_1}) matched "
                f"{hit.raw_match!r} → GDV {hit.gdv:.0f} "
                f"(unit={hit.time_unit})"
            ),
        )

    def _scan_explicit_gdv(self, blob: str) -> EvidenceVerdict | None:
        """Tier-1 — explicit valuation / area / price figure cited verbatim.

        Reuses the shared numeric regexes from `specialists._base`; the parsed
        scalar is carried as the GDV estimate in `extracted_gdv`.
        """
        for regex in (_VOLUME_REGEX, _VOLUME_SHORTHAND_REGEX):
            match = regex.search(blob)
            if not match:
                continue
            raw_value = match.group("value").replace(",", "")
            try:
                value = float(raw_value)
            except ValueError:
                continue
            unit = match.group("unit").lower()
            multiplier = _UNIT_TO_MULTIPLIER.get(unit)
            if multiplier is None:
                continue
            gdv = value * multiplier
            # Sanity floor — refuse 0 or wildly malformed values.
            if gdv <= 0 or gdv > 1_000_000:
                continue
            ctx_start = max(0, match.start() - 80)
            ctx_end = min(len(blob), match.end() + 80)
            return EvidenceVerdict(
                grade=EvidenceGrade.CONTAINS_EXPLICIT_GDV,
                confidence=0.90,
                extracted_gdv=gdv,
                extracted_proxy=None,
                citation_url=self._extract_url_near(blob, match.start()),
                citation_snippet=blob[ctx_start:ctx_end].strip(),
                reasoning=(
                    f"regex matched '{match.group(0)}' → GDV {gdv:.0f} "
                    f"(unit={unit}, multiplier={multiplier})"
                ),
            )
        return None

    def _scan_category_proxy(
        self, blob: str, *, category: str
    ) -> EvidenceVerdict | None:
        """Land-scale proxy scan — parcel area and/or price per sqm → GDV.

        Mirrors `LandValuationSpecialist._scan_evidence_for_land_signals`:
        normalises area to square metres (acre/hectare aware) and reads a
        price-per-sqm figure, then combines them into a gross development
        value when both are present. Asset-class agnostic — a partial signal
        (area-only or price-only) still grades as a capacity proxy so the
        downstream specialist can complete the estimate from its factor block.
        """
        area_sqm: float | None = None
        price_per_sqm: float | None = None
        anchor_pos: int | None = None

        pm = _PRICE_PER_SQM_REGEX.search(blob)
        if pm:
            try:
                price_per_sqm = float(pm.group("value").replace(",", ""))
                anchor_pos = pm.start()
            except ValueError:
                price_per_sqm = None

        am = _AREA_REGEX.search(blob)
        if am:
            try:
                value = float(am.group("value").replace(",", ""))
                unit = am.group("unit").lower().replace("  ", " ")
                mult = _AREA_UNIT_TO_SQM.get(unit)
                if mult is not None:
                    area_sqm = value * mult
                    if anchor_pos is None:
                        anchor_pos = am.start()
            except ValueError:
                area_sqm = None

        if area_sqm is None and price_per_sqm is None:
            return None

        gdv: float | None = None
        if area_sqm is not None and price_per_sqm is not None:
            gdv = area_sqm * price_per_sqm
            confidence = 0.75
            method = (
                f"area {area_sqm:,.0f} m² × {price_per_sqm:,.0f}/m² "
                f"→ GDV {gdv:,.0f}"
            )
            reasoning = f"land-scale proxy: {method}"
        elif area_sqm is not None:
            confidence = 0.60
            method = f"parcel area {area_sqm:,.0f} m² (price per sqm not cited)"
            reasoning = f"land-scale proxy (area only): {method}"
        else:
            confidence = 0.55
            method = f"price {price_per_sqm:,.0f}/m² (parcel area not cited)"
            reasoning = f"land-scale proxy (price only): {method}"

        pos = anchor_pos if anchor_pos is not None else 0
        ctx_start = max(0, pos - 80)
        ctx_end = min(len(blob), pos + 160)
        proxy: dict[str, Any] = {"method": method}
        if area_sqm is not None:
            proxy["area_sqm"] = area_sqm
        if price_per_sqm is not None:
            proxy["price_per_sqm"] = price_per_sqm
        if gdv is not None:
            proxy["gdv"] = gdv
        return EvidenceVerdict(
            grade=EvidenceGrade.CONTAINS_CAPACITY_PROXY,
            confidence=confidence,
            extracted_gdv=None,
            extracted_proxy=proxy,
            citation_url=self._extract_url_near(blob, pos),
            citation_snippet=blob[ctx_start:ctx_end].strip(),
            reasoning=reasoning,
        )

    # ── Utilities ─────────────────────────────────────────────────────────

    _URL_REGEX = re.compile(r"https?://\S+")
    _TRAILING_PUNCT = ").,;:]>\"'"

    def _clean_url(self, url: str) -> str:
        out = url
        while out and out[-1] in self._TRAILING_PUNCT:
            out = out[:-1]
        return out

    def _extract_first_url(self, blob: str) -> str | None:
        m = self._URL_REGEX.search(blob)
        return self._clean_url(m.group(0)) if m else None

    def _extract_url_near(self, blob: str, position: int) -> str | None:
        """Find the URL closest to the regex hit (look back then forward)."""
        # Look back from `position` for the nearest "URL:" marker / http(s) link.
        window_start = max(0, position - 600)
        prefix = blob[window_start:position]
        # Scan back for last URL pattern in prefix.
        candidates = list(self._URL_REGEX.finditer(prefix))
        if candidates:
            return self._clean_url(candidates[-1].group(0))
        # Fall through to first URL after position.
        suffix = blob[position : position + 600]
        m = self._URL_REGEX.search(suffix)
        return self._clean_url(m.group(0)) if m else None


# Module-level singleton — stateless so safe to reuse.
_evaluator_singleton: RetrievalEvaluator | None = None


def get_retrieval_evaluator() -> RetrievalEvaluator:
    global _evaluator_singleton
    if _evaluator_singleton is None:
        _evaluator_singleton = RetrievalEvaluator()
    return _evaluator_singleton

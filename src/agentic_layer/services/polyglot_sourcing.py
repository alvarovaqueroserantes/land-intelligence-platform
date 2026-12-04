"""Polyglot Sourcing — native-language web query translation.

Web search providers (Brave, DDGS) return notably poorer results when the
target geography is non-Anglophone and the query is English. A search
for "industrial land Sevilla" returns thinner snippets than "terreno
industrial Sevilla"; the same gap is wider for Mandarin, Bahasa, CountryB,
or CountryE. Polyglot Sourcing closes that gap by:

  1. Detecting the native *commercial* language of the anchor's region
     (the language operators / industry websites actually publish in,
     which is sometimes the official language and sometimes a regional
     lingua franca).
  2. Translating the agent's English query list into that language for
     the outbound web search.
  3. Letting the evidence-synthesis LLM read the native-language
     snippets but write the executive reasoning in English so the
     Decision Room remains English-first.

Defensive on every path: missing LLM, missing API keys, translation
failure, unknown country — fall back to the original English queries so
the run never breaks. Per-run telemetry surfaces into the registry's
`polyglot_telemetry` block so operators can confirm the layer actually
ran.

Reference: post-completion enhancement #1.
"""
from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Documented English fallback
# ---------------------------------------------------------------------------

ENGLISH_LANGUAGE_CODE: str = "en"
ENGLISH_LANGUAGE_NAME: str = "English"


@dataclass(frozen=True)
class LanguageProfile:
    """Resolved (country, region) → language metadata."""

    code: str  # ISO-639-1 lowercase
    name: str  # Native display name (e.g. "Bahasa Melayu")
    confidence: float  # 0.0–1.0
    source: str  # "llm" | "cached" | "english_default"

    @property
    def is_english(self) -> bool:
        return self.code == ENGLISH_LANGUAGE_CODE

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "name": self.name,
            "confidence": float(self.confidence),
            "source": self.source,
        }


_ENGLISH_PROFILE = LanguageProfile(
    code=ENGLISH_LANGUAGE_CODE,
    name=ENGLISH_LANGUAGE_NAME,
    confidence=1.0,
    source="english_default",
)


# Coarse static map for the most common cases — used as a fast path
# *and* as a fallback when no LLM is wired. Operators can override
# anything via the LLM path; this is a defensive baseline.
_COUNTRY_LANGUAGE_HINTS: dict[str, tuple[str, str]] = {
    "MY": ("ms", "Bahasa Melayu"),
    "ID": ("id", "Bahasa CountryD"),
    "TH": ("th", "ภาษาไทย"),
    "VN": ("vi", "Tiếng Việt"),
    "PH": ("en", "English"),
    "SG": ("en", "English"),
    "IN": ("en", "English"),
    "CN": ("zh", "中文"),
    "JP": ("ja", "日本語"),
    "KR": ("ko", "한국어"),
    "ES": ("es", "Español"),
    "PT": ("pt", "Português"),
    "BR": ("pt", "Português (Brasil)"),
    "FR": ("fr", "Français"),
    "DE": ("de", "Deutsch"),
    "IT": ("it", "Italiano"),
    "NL": ("nl", "Nederlands"),
    "PL": ("pl", "Polski"),
    "TR": ("tr", "Türkçe"),
    "AR": ("es", "Español"),  # Argentina
    "MX": ("es", "Español (México)"),
    "CL": ("es", "Español (Chile)"),
    "CO": ("es", "Español (Colombia)"),
    "PE": ("es", "Español (Perú)"),
    "EG": ("ar", "العربية"),
    "SA": ("ar", "العربية"),
    "AE": ("ar", "العربية"),
}

# W14 — Secondary languages per country (operator comment #10).
# Each entry is a list of ``(lang_code, native_name, demographic_share)``
# tuples ordered by share descending. The pipeline reads
# REOS_LANDINTEL_POLYGLOT_LANGUAGES (env) for the explicit override; this
# table is consulted by landintel_polyglot when the env var is unset.
_COUNTRY_SECONDARY_LANGUAGE_HINTS: dict[str, list[tuple[str, str, float]]] = {
    "MY": [
        ("zh", "中文", 0.33),     # ~33% Mandarin-speaking community in Region A
        ("ta", "தமிழ்", 0.08),    # ~5-10% Tamil
        ("hi", "हिन्दी", 0.05),  # ~5-10% Hindi (Punjabi/Hindi overlap)
    ],
    "ID": [("zh", "中文", 0.05)],
    "SG": [
        ("zh", "中文", 0.74),
        ("ms", "Bahasa Melayu", 0.13),
        ("ta", "தமிழ்", 0.09),
    ],
    "IN": [
        ("hi", "हिन्दी", 0.43),
        ("ta", "தமிழ்", 0.06),
        ("bn", "বাংলা", 0.08),
    ],
}


def get_secondary_languages(country_iso2: str | None) -> list[tuple[str, str, float]]:
    """Return secondary language hints for a country (W14).

    Used by the discovery layer when no explicit polyglot list is set
    via env / deployment manifest.
    """
    if not country_iso2:
        return []
    return list(_COUNTRY_SECONDARY_LANGUAGE_HINTS.get(country_iso2.upper(), []))


# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------


@dataclass
class PolyglotTelemetry:
    enabled: bool = True
    languages_resolved: int = 0
    queries_translated: int = 0
    queries_passed_through_english: int = 0
    fallback_count: int = 0
    languages_seen: list[str] = field(default_factory=list)

    def record_resolution(self, language_code: str) -> None:
        self.languages_resolved += 1
        if language_code not in self.languages_seen:
            self.languages_seen.append(language_code)

    def record_translation(self, *, success: bool, count: int) -> None:
        if success:
            self.queries_translated += int(count)
        else:
            self.fallback_count += 1
            self.queries_passed_through_english += int(count)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "languages_resolved": self.languages_resolved,
            "queries_translated": self.queries_translated,
            "queries_passed_through_english": self.queries_passed_through_english,
            "fallback_count": self.fallback_count,
            "languages_seen": list(self.languages_seen),
        }


# ---------------------------------------------------------------------------
# PolyglotSourcing
# ---------------------------------------------------------------------------


_ISO_LANG_RE = re.compile(r"^[a-z]{2}$")


def _normalize_country(value: str | None) -> str:
    return (value or "").strip().upper()[:2]


def _coerce_iso_lang(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    cleaned = value.strip().lower()
    if _ISO_LANG_RE.match(cleaned):
        return cleaned
    return ""


def _extract_first_json_object(text: str) -> dict[str, Any] | None:
    """Pull the first balanced JSON object from an LLM response.

    LLMs occasionally wrap structured output in prose / code fences;
    this scans for `{...}` and parses defensively."""
    if not isinstance(text, str):
        return None
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    blob = text[start : i + 1]
                    try:
                        return json.loads(blob)
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


class PolyglotSourcing:
    """Per-run language resolver + query translator.

    Stateless across runs; per-run cache is in-process so the same
    `(country, region)` doesn't pay the LLM cost twice.
    """

    def __init__(
        self,
        *,
        llm: Any | None = None,
        enabled: bool = True,
    ) -> None:
        self._llm = llm
        self._enabled = bool(enabled)
        self._cache: dict[tuple[str, str], LanguageProfile] = {}
        self._lock = threading.Lock()
        self._telemetry = PolyglotTelemetry(enabled=self._enabled)

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def telemetry(self) -> PolyglotTelemetry:
        return self._telemetry

    def set_llm(self, llm: Any | None) -> None:
        """Allow the agent to inject the LLM lazily (after auth check)."""
        self._llm = llm

    # ------------------------------------------------------------------
    # Language resolution
    # ------------------------------------------------------------------

    def resolve_language(
        self,
        *,
        country: str | None,
        region_label: str | None = None,
    ) -> LanguageProfile:
        """Identify the native commercial language for an anchor.

        Order: (1) per-run cache, (2) LLM detection when available,
        (3) static country hints, (4) English default. Never raises.
        """
        if not self._enabled:
            return _ENGLISH_PROFILE
        normalized_country = _normalize_country(country)
        cache_key = (normalized_country, (region_label or "").strip().lower())
        with self._lock:
            cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        profile = self._resolve_uncached(
            country=normalized_country, region_label=region_label
        )
        with self._lock:
            self._cache[cache_key] = profile
        self._telemetry.record_resolution(profile.code)
        return profile

    def _resolve_uncached(
        self, *, country: str, region_label: str | None
    ) -> LanguageProfile:
        # LLM path takes precedence — the operator may have a region
        # whose commercial language differs from the national default
        # (e.g. Catalan in Barcelona, Quebec French in Montreal).
        llm_profile = self._resolve_via_llm(country=country, region_label=region_label)
        if llm_profile is not None:
            return llm_profile

        # Static hint fallback.
        hint = _COUNTRY_LANGUAGE_HINTS.get(country)
        if hint:
            code, name = hint
            return LanguageProfile(
                code=code, name=name, confidence=0.75, source="static_hint"
            )

        return _ENGLISH_PROFILE

    def _resolve_via_llm(
        self, *, country: str, region_label: str | None
    ) -> LanguageProfile | None:
        if self._llm is None or not country:
            return None
        prompt = (
            "You are a localization analyst. Identify the *commercial* "
            "language that industrial / agro-industrial websites use in "
            "the region named below — this may differ from the official "
            "language. Return STRICT JSON only, no prose:\n\n"
            '{"code": "<ISO-639-1 lowercase, e.g. ms>", '
            '"name": "<native display name>", '
            '"confidence": <0.0-1.0>}\n\n'
            f"Country ISO-2: {country}\n"
            f"Region: {region_label or 'unspecified'}\n"
        )
        try:
            from src.runtime.llm_telemetry import llm_context

            with llm_context(role="polyglot_sourcing"):
                response = self._llm.invoke(prompt)
            content = getattr(response, "content", str(response))
        except Exception as exc:  # noqa: BLE001
            logger.debug("PolyglotSourcing LLM resolve failed: %s", exc)
            return None
        payload = _extract_first_json_object(content)
        if not payload:
            return None
        code = _coerce_iso_lang(payload.get("code"))
        if not code:
            return None
        name = str(payload.get("name") or code).strip() or code
        try:
            confidence = float(payload.get("confidence", 0.7))
        except (TypeError, ValueError):
            confidence = 0.7
        confidence = max(0.0, min(1.0, confidence))
        return LanguageProfile(
            code=code, name=name, confidence=confidence, source="llm"
        )

    # ------------------------------------------------------------------
    # Query translation
    # ------------------------------------------------------------------

    def translate_queries(
        self,
        queries: list[str],
        *,
        target: LanguageProfile,
    ) -> list[str]:
        """Translate English queries into the target language for web
        search. Returns a list parallel to the input; on failure each
        slot falls back to the original English query so the caller's
        loop is unchanged.

        S3.6 — Cascade:
          1. **NLLB-200** (`REOS_USE_NLLB=true`) — bulk translation,
             zero LLM token cost. Default off; opt-in per env.
          2. **LLM-based** (W11 legacy) — used when NLLB is off, when
             a specific query isn't covered by NLLB's 200 languages,
             or when NLLB falls back (model not loaded, timeout).
          3. **Passthrough** — when both layers fall back, return the
             input English. Existing call sites stay unchanged.
        """
        if not self._enabled or not queries:
            return list(queries)
        if target.is_english:
            self._telemetry.record_translation(success=True, count=0)
            return list(queries)

        # S3.6 — NLLB path (fast + free when the model is loaded).
        nllb_translated = self._try_nllb(queries, target=target)
        if nllb_translated is not None:
            self._telemetry.record_translation(success=True, count=len(queries))
            return nllb_translated

        if self._llm is None:
            self._telemetry.record_translation(success=False, count=len(queries))
            return list(queries)

        translated = self._translate_via_llm(queries, target=target)
        if translated is None or len(translated) != len(queries):
            self._telemetry.record_translation(success=False, count=len(queries))
            return list(queries)
        self._telemetry.record_translation(success=True, count=len(queries))
        return translated

    def _try_nllb(
        self, queries: list[str], *, target: LanguageProfile,
    ) -> list[str] | None:
        """S3.6 — Try NLLB-200 for bulk translation. Returns the full
        translated list on success, None when NLLB is off, the target
        language isn't supported, or any query fell back.
        """
        try:
            from src.agentic_layer.services.nllb_translator import (
                get_nllb_translator,
                nllb_enabled,
            )
        except ImportError:
            return None
        if not nllb_enabled():
            return None
        translator = get_nllb_translator()
        results = translator.translate_batch(
            queries, target_iso_639_1=target.code,
        )
        if not all(r.used_model for r in results):
            # Any single fall-back triggers a clean retreat to LLM path
            # — NLLB's outputs would be heterogeneous otherwise.
            return None
        return [r.text for r in results]

    def _translate_via_llm(
        self,
        queries: list[str],
        *,
        target: LanguageProfile,
    ) -> list[str] | None:
        prompt_lines = [
            "You are a commercial-search translator. Translate the following "
            f"English web-search queries into {target.name} ({target.code}). "
            "Preserve proper nouns, industry jargon, and any quoted phrases "
            "verbatim. Return STRICT JSON only, no prose:",
            '{"translations": ["<query 1 translated>", "<query 2 translated>", ...]}',
            "",
            "Queries:",
        ]
        for idx, query in enumerate(queries, start=1):
            prompt_lines.append(f"{idx}. {query}")
        prompt = "\n".join(prompt_lines)
        try:
            from src.runtime.llm_telemetry import llm_context

            with llm_context(role="polyglot_sourcing"):
                response = self._llm.invoke(prompt)
            content = getattr(response, "content", str(response))
        except Exception as exc:  # noqa: BLE001
            logger.debug("PolyglotSourcing LLM translate failed: %s", exc)
            return None
        payload = _extract_first_json_object(content)
        if not payload:
            return None
        translations = payload.get("translations")
        if not isinstance(translations, list):
            return None
        out: list[str] = []
        for original, translated in zip(queries, translations):
            cleaned = str(translated).strip()
            out.append(cleaned or original)
        return out


__all__ = (
    "ENGLISH_LANGUAGE_CODE",
    "ENGLISH_LANGUAGE_NAME",
    "LanguageProfile",
    "PolyglotSourcing",
    "PolyglotTelemetry",
)

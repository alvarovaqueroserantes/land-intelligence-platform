"""S3 — XLM-RoBERTa cross-lingual NER.

Cross-lingual Named-Entity Recognition for non-Latin-script snippets.
When the H1 retrieval evaluator encounters a snippet in Cyrillic /
Devanagari / Chinese / Arabic / CountryE, the regex gdv scan can still
hit (units are in the multilingual config), but the **operator name**
inside the snippet may be in the local script. XLM-RoBERTa pulls those
ORG entities out into a list of canonical names the downstream
fuzzy-matcher can transliterate via `text_normalizer.transliterate_to_ascii`.

Reference: *XLM-RoBERTa* — "Unsupervised Cross-lingual Representation
Learning at Scale" (Conneau et al. 2020, arXiv:1911.02116). Default
checkpoint: `Davlan/xlm-roberta-large-finetuned-conll03-multilingual`
which produces 4-class outputs (PER, ORG, LOC, MISC).

Design constraints (mirror the NLLB wrapper):

  - **Lazy load**: free at construction; the ~1.3 GB checkpoint only
    loads on the first `extract_orgs()` call.
  - **Env-gated**: defaults OFF. `REOS_USE_XLM_R_NER=true` opts in.
  - **Mockable**: a `_pipeline_impl` hook lets tests inject synthetic
    entity outputs without loading the real model.
  - **Latin-script short-circuit**: snippets in Latin script return
    empty (the regex path is already adequate) — saves the ~50 ms
    inference per snippet on the common case.
"""
from __future__ import annotations

import os
import re
import threading
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable

from src.config.logger import get_logger

logger = get_logger("XLMRobertaNER")


DEFAULT_MODEL_ID = "Davlan/xlm-roberta-large-finetuned-conll03-multilingual"
DEFAULT_TIMEOUT_S = 5.0
DEFAULT_MAX_CACHE_ENTRIES = 4096


def xlm_r_ner_enabled() -> bool:
    v = os.getenv("REOS_USE_XLM_R_NER", "false").strip().lower()
    return v in {"1", "true", "yes", "on"}


# ── Result types ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class NerEntity:
    """One extracted entity."""
    text: str
    label: str               # ORG / PER / LOC / MISC
    start: int               # char offset in input
    end: int                 # char offset in input
    score: float             # model confidence in [0, 1]


@dataclass(frozen=True)
class NerResult:
    """The output of one `extract()` call."""
    entities: tuple[NerEntity, ...] = field(default_factory=tuple)
    used_model: bool = False
    skipped_reason: str | None = None      # set when extract returns []
                                            # without invoking the model

    @property
    def orgs(self) -> tuple[str, ...]:
        return tuple(e.text for e in self.entities if e.label == "ORG")


# ── Script detection (short-circuit for Latin) ────────────────────────────


# Latin script: ASCII letters, basic Latin-with-diacritics blocks.
_LATIN_BLOCK = re.compile(
    r"[A-Za-zÀ-ɏḀ-ỿ]",
)


def looks_latin_script(text: str) -> bool:
    """Returns True when the text is predominantly Latin script
    (ASCII / Latin-1 / Latin Extended). When True, the regex gdv
    scan + ASCII transliteration in `text_normalizer` already handle
    operator names well, so XLM-R NER adds no value.

    Threshold: ≥ 60 % of letters are Latin → "Latin-dominant".
    """
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return True   # numbers / punctuation only — no need for NER
    latin_count = sum(1 for c in letters if _LATIN_BLOCK.match(c))
    return latin_count / len(letters) >= 0.6


def detect_script_hint(text: str) -> str:
    """Crude script bucket — used for telemetry + cache keying."""
    for ch in text:
        if not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        if name.startswith("LATIN"):    return "latin"
        if name.startswith("CYRILLIC"): return "cyrillic"
        if name.startswith("ARABIC"):   return "arabic"
        if name.startswith("DEVANAGARI"): return "devanagari"
        if name.startswith("HIRAGANA") or name.startswith("KATAKANA"): return "japanese"
        if name.startswith("HANGUL"):   return "korean"
        if name.startswith("CJK"):      return "han"
        if name.startswith("THAI"):     return "thai"
        if name.startswith("TAMIL"):    return "tamil"
        return "other"
    return "punct_only"


# ── XLM-RoBERTa wrapper ───────────────────────────────────────────────────


class XlmRobertaNER:
    """Lazy-loaded XLM-RoBERTa NER pipeline."""

    def __init__(
        self,
        *,
        model_id: str | None = None,
        pipeline_impl: Callable[[str], list[dict[str, Any]]] | None = None,
        force_for_latin: bool = False,
    ) -> None:
        self.model_id = model_id or os.getenv("REOS_XLM_R_NER_MODEL_ID", DEFAULT_MODEL_ID)
        self._pipeline: Any = None
        self._pipeline_lock = threading.Lock()
        self._load_attempted = False
        self._load_error: str | None = None
        # Test hook: replaces the real HF pipeline. Should return a list
        # of dicts in `transformers.pipeline("ner")` shape:
        #   [{ "entity_group": "ORG", "word": "Peer B", "start": 0, "end": 3,
        #      "score": 0.99 }, ...]
        self._pipeline_impl = pipeline_impl
        self.force_for_latin = force_for_latin

    # ── Public API ───────────────────────────────────────────────────────

    def extract(self, text: str) -> NerResult:
        """Extract named entities from `text`.

        Behavior:
          - Empty / whitespace-only input → empty `NerResult`.
          - `REOS_USE_XLM_R_NER` off → empty result, `skipped_reason=feature_disabled`.
          - Latin-dominant text → empty result unless `force_for_latin=True`.
          - Otherwise: invoke the pipeline (real or test hook), return entities.
        """
        if not text or not text.strip():
            return NerResult(skipped_reason="empty_input")
        if not xlm_r_ner_enabled():
            return NerResult(skipped_reason="feature_disabled")
        if not self.force_for_latin and looks_latin_script(text):
            return NerResult(skipped_reason="latin_script_skip")

        try:
            raw_entities = self._invoke(text)
        except Exception as exc:  # noqa: BLE001
            logger.debug("XLM-R NER inference failed: %s", exc)
            return NerResult(skipped_reason=f"pipeline_failed:{type(exc).__name__}")

        entities = tuple(_parse_entity(e) for e in raw_entities if _is_valid_entity(e))
        return NerResult(entities=entities, used_model=True)

    def extract_orgs(self, text: str) -> tuple[str, ...]:
        """Convenience: return only the ORG mentions, deduplicated, sorted."""
        result = self.extract(text)
        seen: set[str] = set()
        out: list[str] = []
        for org in result.orgs:
            key = org.strip().lower()
            if key and key not in seen:
                seen.add(key)
                out.append(org.strip())
        return tuple(out)

    # ── Internals ────────────────────────────────────────────────────────

    def _invoke(self, text: str) -> list[dict[str, Any]]:
        if self._pipeline_impl is not None:
            return list(self._pipeline_impl(text) or [])
        if not self._ensure_pipeline_loaded():
            raise RuntimeError(self._load_error or "pipeline_unavailable")
        return list(self._pipeline(text) or [])

    def _ensure_pipeline_loaded(self) -> bool:
        if self._pipeline is not None:
            return True
        with self._pipeline_lock:
            if self._pipeline is not None:
                return True
            if self._load_attempted:
                return False
            self._load_attempted = True
            try:
                from transformers import pipeline  # type: ignore
            except ImportError:
                self._load_error = "transformers_not_installed"
                logger.warning("XLM-R NER: transformers not installed")
                return False
            try:
                self._pipeline = pipeline(
                    "ner",
                    model=self.model_id,
                    aggregation_strategy="simple",
                )
            except Exception as exc:  # noqa: BLE001
                self._load_error = f"pipeline_load_failed: {exc}"
                logger.warning("XLM-R NER: pipeline load failed: %s", exc)
                self._pipeline = None
                return False
            return True


# ── Entity parsing ────────────────────────────────────────────────────────


def _is_valid_entity(raw: dict[str, Any]) -> bool:
    if not isinstance(raw, dict):
        return False
    label = raw.get("entity_group") or raw.get("entity")
    return bool(label and raw.get("word"))


def _parse_entity(raw: dict[str, Any]) -> NerEntity:
    label = str(raw.get("entity_group") or raw.get("entity") or "MISC").upper()
    # Normalise B-ORG / I-ORG → ORG.
    if "-" in label:
        label = label.split("-", 1)[-1]
    return NerEntity(
        text=str(raw.get("word", "")).strip(),
        label=label,
        start=int(raw.get("start", 0) or 0),
        end=int(raw.get("end", 0) or 0),
        score=float(raw.get("score", 0.0) or 0.0),
    )


# ── Module singleton ──────────────────────────────────────────────────────


_singleton: XlmRobertaNER | None = None
_singleton_lock = threading.Lock()


def get_xlm_roberta_ner() -> XlmRobertaNER:
    global _singleton
    if _singleton is None:
        with _singleton_lock:
            if _singleton is None:
                _singleton = XlmRobertaNER()
    return _singleton


def reset_xlm_roberta_ner_singleton() -> None:
    global _singleton
    with _singleton_lock:
        _singleton = None

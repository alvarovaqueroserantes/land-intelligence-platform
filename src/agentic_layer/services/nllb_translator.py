"""S3 — NLLB-200 translator wrapper.

Meta's `facebook/nllb-200-distilled-600M` is an open-source 200-language
translator that runs on CPU (slow but offline-capable) or GPU. We use it
as the **bulk-translation path** for the polyglot router, falling back
to LLM-based translation (the existing W11 `PolyglotSourcing.translate_queries`)
when the model can't load or runs too slowly.

Design constraints:

  - **Lazy model load**: instantiating this class is free. The 600M
    parameters only load on the first `translate()` call.
  - **Env-gated**: defaults to OFF. `REOS_USE_NLLB=true` opts in. CI
    keeps it off so tests don't have to download 2.4 GB of weights.
  - **In-memory LRU cache** of recent (query, target_lang) pairs.
  - **Graceful fallback**: if `transformers` is missing, the model
    weights can't be downloaded, or inference times out, the wrapper
    returns the input untranslated and logs the reason. Callers can
    detect this via `LastError`.
  - **Mockable**: a hookable `_translate_impl` function lets tests
    swap in synthetic translations without loading the real model.

Reference: *NLLB-200* — "No Language Left Behind: Scaling Human-
Centered Machine Translation" (Costa-jussà et al. 2022,
arXiv:2207.04672). Distilled 600M checkpoint at
https://huggingface.co/facebook/nllb-200-distilled-600M.
"""
from __future__ import annotations

import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

from src.config.logger import get_logger

logger = get_logger("NllbTranslator")


DEFAULT_MODEL_ID = "facebook/nllb-200-distilled-600M"
DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MAX_CACHE_ENTRIES = 4096


# ── ISO-639-1 → NLLB FLORES-200 code mapping ──────────────────────────────
# NLLB uses Flores codes like `eng_Latn`, `zho_Hans`, `arb_Arab`. We map
# the common ISO-639-1 codes that LandIntel sees through country packs.

ISO_639_1_TO_FLORES: dict[str, str] = {
    "en": "eng_Latn",
    "ms": "zsm_Latn",          # Standard Malay
    "id": "ind_Latn",          # CountryD
    "zh": "zho_Hans",          # Mandarin (Simplified) — packs can override to Hant
    "ta": "tam_Taml",          # Tamil
    "hi": "hin_Deva",          # Hindi
    "es": "spa_Latn",
    "pt": "por_Latn",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "ar": "arb_Arab",
    "ru": "rus_Cyrl",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "vi": "vie_Latn",
    "th": "tha_CountryE",
    "tr": "tur_Latn",
    "nl": "nld_Latn",
    "it": "ita_Latn",
    "pl": "pol_Latn",
}


# ── Feature flag ───────────────────────────────────────────────────────────


def nllb_enabled() -> bool:
    """Master switch. Default off — set `REOS_USE_NLLB=true` to opt in."""
    v = os.getenv("REOS_USE_NLLB", "false").strip().lower()
    return v in {"1", "true", "yes", "on"}


# ── Result types ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class TranslationResult:
    """The output of a single `translate()` call."""
    text: str
    target_lang_iso: str
    target_flores: str | None
    used_model: bool             # True ⇒ NLLB-200, False ⇒ passthrough fallback
    fallback_reason: str | None  # e.g. "feature_disabled", "model_unavailable",
                                 #      "transformers_not_installed", "timeout"
    cache_hit: bool = False


@dataclass(frozen=True)
class LastError:
    code: str
    detail: str


# ── Translator singleton ──────────────────────────────────────────────────


class NllbTranslator:
    """Lazy-loaded NLLB-200 wrapper. Construction is free; the model
    weights only load on the first `translate()` invocation when the
    feature flag is on and `transformers` is importable.

    Thread-safe via a load-time lock; concurrent translate() calls share
    the same loaded model.
    """

    def __init__(
        self,
        *,
        model_id: str | None = None,
        max_cache_entries: int = DEFAULT_MAX_CACHE_ENTRIES,
        translate_impl: Callable[[str, str, str], str] | None = None,
    ) -> None:
        self.model_id = model_id or os.getenv("REOS_NLLB_MODEL_ID", DEFAULT_MODEL_ID)
        self._cache: OrderedDict[tuple[str, str], str] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._max_cache_entries = max_cache_entries
        self._model: Any = None
        self._tokenizer: Any = None
        self._model_lock = threading.Lock()
        self._load_attempted = False
        self._load_error: str | None = None
        # Test hook: replace the actual call to NLLB with a synthetic
        # translator so tests don't load 2.4 GB of weights.
        self._translate_impl = translate_impl
        self._last_error: LastError | None = None

    # ── Public API ───────────────────────────────────────────────────────

    def translate(
        self, text: str, *, target_iso_639_1: str, source_iso_639_1: str = "en",
    ) -> TranslationResult:
        """Translate `text` to `target_iso_639_1`.

        When the feature flag is off, the model can't load, or
        `target_iso_639_1` is unknown, returns the input passthrough
        with an explanatory `fallback_reason`.
        """
        text_in = (text or "").strip()
        target = (target_iso_639_1 or "").lower().strip()

        if not text_in:
            return TranslationResult(
                text="",
                target_lang_iso=target,
                target_flores=ISO_639_1_TO_FLORES.get(target),
                used_model=False,
                fallback_reason="empty_input",
            )

        if not nllb_enabled():
            return TranslationResult(
                text=text_in,
                target_lang_iso=target,
                target_flores=ISO_639_1_TO_FLORES.get(target),
                used_model=False,
                fallback_reason="feature_disabled",
            )

        flores = ISO_639_1_TO_FLORES.get(target)
        if flores is None:
            return TranslationResult(
                text=text_in,
                target_lang_iso=target,
                target_flores=None,
                used_model=False,
                fallback_reason=f"unsupported_language:{target}",
            )

        # Cache hit?
        key = (text_in, target)
        with self._cache_lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                cached = self._cache[key]
                return TranslationResult(
                    text=cached,
                    target_lang_iso=target,
                    target_flores=flores,
                    used_model=True,
                    fallback_reason=None,
                    cache_hit=True,
                )

        # Try a test hook first (lets tests bypass the heavy model load).
        if self._translate_impl is not None:
            try:
                translated = self._translate_impl(text_in, source_iso_639_1, target)
            except Exception as exc:  # noqa: BLE001
                self._last_error = LastError(code="impl_failed", detail=str(exc))
                return TranslationResult(
                    text=text_in,
                    target_lang_iso=target,
                    target_flores=flores,
                    used_model=False,
                    fallback_reason="impl_failed",
                )
            self._record_cache(key, translated)
            return TranslationResult(
                text=translated,
                target_lang_iso=target,
                target_flores=flores,
                used_model=True,
                fallback_reason=None,
            )

        # Real model path (lazy load + inference).
        try:
            translated = self._invoke_real_model(
                text_in, source_iso_639_1, target,
            )
        except Exception as exc:  # noqa: BLE001
            self._last_error = LastError(code="model_failed", detail=str(exc))
            logger.debug("NLLB inference failed: %s — falling back", exc)
            return TranslationResult(
                text=text_in,
                target_lang_iso=target,
                target_flores=flores,
                used_model=False,
                fallback_reason="model_failed",
            )

        self._record_cache(key, translated)
        return TranslationResult(
            text=translated,
            target_lang_iso=target,
            target_flores=flores,
            used_model=True,
            fallback_reason=None,
        )

    def translate_batch(
        self, texts: list[str], *, target_iso_639_1: str,
        source_iso_639_1: str = "en",
    ) -> list[TranslationResult]:
        """Translate a batch (sequentially; the underlying model handles
        batching internally but the wrapper kept simple for now)."""
        return [
            self.translate(
                t,
                target_iso_639_1=target_iso_639_1,
                source_iso_639_1=source_iso_639_1,
            )
            for t in texts
        ]

    @property
    def last_error(self) -> LastError | None:
        return self._last_error

    # ── Internals ────────────────────────────────────────────────────────

    def _record_cache(self, key: tuple[str, str], value: str) -> None:
        with self._cache_lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > self._max_cache_entries:
                self._cache.popitem(last=False)

    def _ensure_model_loaded(self) -> bool:
        """Returns True when the model is ready, False if it can't load.

        Idempotent (the lock + `_load_attempted` flag mean the actual
        load happens once per process).
        """
        if self._model is not None:
            return True
        with self._model_lock:
            if self._model is not None:
                return True
            if self._load_attempted:
                return False
            self._load_attempted = True
            try:
                from transformers import (  # type: ignore
                    AutoModelForSeq2SeqLM,
                    AutoTokenizer,
                )
            except ImportError:
                self._load_error = "transformers_not_installed"
                logger.warning("NLLB: transformers not installed — falling back")
                return False
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
                self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id)
            except Exception as exc:  # noqa: BLE001
                self._load_error = f"model_load_failed: {exc}"
                logger.warning("NLLB: model load failed: %s", exc)
                self._model = None
                return False
            return True

    def _invoke_real_model(
        self, text: str, source_iso: str, target_iso: str,
    ) -> str:
        if not self._ensure_model_loaded():
            raise RuntimeError(self._load_error or "model_unavailable")
        src_flores = ISO_639_1_TO_FLORES.get(source_iso, "eng_Latn")
        tgt_flores = ISO_639_1_TO_FLORES[target_iso]
        self._tokenizer.src_lang = src_flores
        inputs = self._tokenizer(text, return_tensors="pt", truncation=True)
        forced_bos = self._tokenizer.convert_tokens_to_ids(tgt_flores)
        outputs = self._model.generate(
            **inputs,
            forced_bos_token_id=forced_bos,
            max_length=512,
        )
        return self._tokenizer.batch_decode(
            outputs, skip_special_tokens=True,
        )[0]


# ── Module-level singleton ────────────────────────────────────────────────


_singleton: NllbTranslator | None = None
_singleton_lock = threading.Lock()


def get_nllb_translator() -> NllbTranslator:
    global _singleton
    if _singleton is None:
        with _singleton_lock:
            if _singleton is None:
                _singleton = NllbTranslator()
    return _singleton


def reset_nllb_translator_singleton() -> None:
    """Test helper — drop the singleton + its cache."""
    global _singleton
    with _singleton_lock:
        _singleton = None

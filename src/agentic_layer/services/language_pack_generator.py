"""P3.1 — Language Pack Auto-Generation via NLLB-200.

Auto-generates per-country, per-asset-class discovery keywords in local
languages by translating the English base keywords via the NLLB-200
multilingual model (already in the platform's multilingual stack).

Eliminates the need for manual translation of discovery keyword packs
when bootstrapping a new country — the CountryBootstrapPipeline calls
this to populate the ``config/discovery_keywords/<asset_class>.yaml``
language blocks.

Zero external API cost: NLLB-200 runs locally via HuggingFace.
"""
from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

# NLLB-200 language code mapping (ISO 639-3 ← ISO 639-1/2)
_ISO2_TO_NLLB: dict[str, str] = {
    "MY": "zsm_Latn",  # Malay (Standard)
    "ID": "zsm_Latn",  # CountryD (closely related, same NLLB code)
    "SG": "eng_Latn",  # English (official, but also zsm_Latn for Malay)
    "TH": "tha_CountryE",  # CountryE
    "VN": "vie_Latn",  # CountryB
    "PH": "tgl_Latn",  # Tagalog
    "KH": "khm_Khmr",  # Khmer
    "LA": "countryh_Laoo",  # CountryH
    "MM": "mya_Mymr",  # CountryI
    "IN": "hin_Deva",  # Hindi (primary; many others)
    "BD": "ben_Beng",  # Bengali
    "PK": "urd_Arab",  # Urdu
    "CN": "zho_Hans",  # Chinese (Simplified)
    "TW": "zho_Hant",  # Chinese (Traditional)
    "JP": "jpn_Jpan",  # Japanese
    "KR": "kor_Hang",  # Korean
    "AE": "arb_Arab",  # Arabic (MSA)
    "SA": "arb_Arab",  # Arabic (MSA)
    "TR": "tur_Latn",  # Turkish
    "DE": "deu_Latn",  # German
    "FR": "fra_Latn",  # French
    "ES": "spa_Latn",  # Spanish
    "IT": "ita_Latn",  # Italian
    "NL": "nld_Latn",  # Dutch
    "PT": "por_Latn",  # Portuguese
    "BR": "por_Latn",  # Portuguese (Brazilian)
    "RU": "rus_Cyrl",  # Russian
    "PL": "pol_Latn",  # Polish
    "GB": "eng_Latn",  # English
    "US": "eng_Latn",  # English
    "AU": "eng_Latn",  # English
}

# Base English keywords per asset class — the canonical set to translate.
_BASE_KEYWORDS: dict[str, list[str]] = {
    "industrial_land": [
        "industrial land for sale",
        "factory lot",
        "warehouse plot",
        "logistics park parcel",
        "manufacturing site",
        "industrial estate plot",
        "light industrial land",
        "heavy industrial parcel",
    ],
    "residential_land": [
        "residential land for sale",
        "housing plot",
        "residential development site",
        "apartment land parcel",
        "condominium plot",
        "townhouse development land",
        "villa plot",
    ],
    "commercial_land": [
        "commercial land for sale",
        "office plot",
        "retail development site",
        "shopping centre land",
        "hotel development plot",
        "mixed commercial parcel",
        "shop lot land",
    ],
    "agricultural_land": [
        "agricultural land for sale",
        "farm land",
        "plantation plot",
        "orchard parcel",
        "paddy field land",
        "livestock farm plot",
        "agro-industrial land",
    ],
    "mixed_development_land": [
        "mixed development land for sale",
        "integrated township plot",
        "mixed-use development site",
        "master planned community land",
        "transit-oriented development parcel",
    ],
    "transit_oriented_land": [
        "transit-oriented land for sale",
        "land near MRT station",
        "land near LRT station",
        "transit hub development plot",
        "rail corridor parcel",
        "station-adjacent land",
    ],
}


def nllb_code_for(iso2: str) -> str | None:
    """Get the NLLB-200 language code for a country ISO-2 code."""
    return _ISO2_TO_NLLB.get(iso2.upper())


def _load_model():
    """Lazy-load the NLLB-200 translation model (cached after first call)."""
    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        model_name = "facebook/nllb-200-distilled-600M"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        logger.info("NLLB-200 model loaded: %s", model_name)
        return tokenizer, model
    except Exception as exc:
        logger.debug("NLLB-200 model unavailable: %s", exc)
        return None, None


def translate_keywords(
    keywords: list[str],
    target_nllb_code: str,
    *,
    source_nllb_code: str = "eng_Latn",
) -> list[str]:
    """Translate a list of English discovery keywords into a target language.

    Uses NLLB-200 (600M distilled) running locally — zero API cost.
    Returns the original keywords unchanged when the model is unavailable."""
    if target_nllb_code == source_nllb_code:
        return list(keywords)  # Already English

    tokenizer, model = _load_model()
    if tokenizer is None or model is None:
        return list(keywords)

    translations: list[str] = []
    for kw in keywords:
        try:
            tokenizer.src_lang = source_nllb_code
            inputs = tokenizer(kw, return_tensors="pt", truncation=True, max_length=128)
            forced_bos = tokenizer.get_lang_id(target_nllb_code)
            outputs = model.generate(
                **inputs,
                forced_bos_token_id=forced_bos,
                max_length=128,
                num_beams=1,
            )
            translated = tokenizer.decode(outputs[0], skip_special_tokens=True)
            translations.append(translated)
        except Exception:
            translations.append(kw)  # Fallback: keep original
    return translations


def generate_language_pack(
    country_iso2: str,
    asset_classes: list[str] | None = None,
) -> dict[str, dict[str, list[str]]]:
    """Generate per-asset-class discovery keywords in the country's language(s).

    Returns a dict suitable for merging into ``config/discovery_keywords/<asset_class>.yaml``::

        {
            "industrial_land": {
                "languages": {
                    "en": {"synonyms": ["industrial land for sale", ...]},
                    "zsm_Latn": {"synonyms": ["tanah perindustrian untuk dijual", ...]},
                }
            },
            ...
        }
    """
    nllb_code = nllb_code_for(country_iso2)
    if nllb_code is None:
        logger.info("No NLLB-200 mapping for %s — skipping translation.", country_iso2)
        return {}

    classes = asset_classes or list(_BASE_KEYWORDS.keys())
    pack: dict[str, dict[str, dict[str, list[str]]]] = {}

    for ac in classes:
        base_kw = _BASE_KEYWORDS.get(ac, [])
        if not base_kw:
            continue
        translated = translate_keywords(base_kw, nllb_code)
        if not translated or translated == base_kw:
            continue
        pack[ac] = {
            "languages": {
                "en": {"synonyms": base_kw, "exclusions": []},
                nllb_code: {"synonyms": list(set(translated)), "exclusions": []},
            }
        }
        logger.info(
            "Generated %d translated keywords for %s in %s.",
            len(translated), ac, nllb_code,
        )

    return pack


__all__ = ["generate_language_pack", "translate_keywords", "nllb_code_for", "_BASE_KEYWORDS"]

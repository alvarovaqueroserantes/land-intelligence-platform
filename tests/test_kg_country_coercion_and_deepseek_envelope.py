"""Two real bug fixes surfaced while completing the cross-run KG on DeepSeek.

1. **DeepSeek structured-output envelope.** DeepSeek's OpenAI-compatible
   ``with_structured_output`` sometimes echoes the JSON-*schema* shape — the real
   values land nested under a top-level ``"properties"`` key — instead of a flat
   instance. ``_parse_structured_response`` must unwrap that, or every structured
   DeepSeek call (e.g. candidate qualification) falls back to the deterministic
   floor.

2. **Country ``[:2]`` mis-keying.** Deriving an entity id from
   ``"CountryA"[:2] == "MA"`` (Morocco) forked the KG into a duplicate node per
   facility. ``coerce_country_iso2`` resolves full names properly so the seed and
   the discovery write-back key the same facility to one node.
"""

from __future__ import annotations

import json

from pydantic import BaseModel

from src.agentic_layer.claude_provider import _parse_structured_response
from src.agentic_layer.schemas.knowledge_graph import (
    coerce_country_iso2,
    derive_entity_id,
)


class _Sample(BaseModel):
    company_name: str
    land_relevance_score: float
    reasoning: str


_FIELDS = {
    "company_name": "Test Mill",
    "land_relevance_score": 0.8,
    "reasoning": "Evidence: large industrial land source. Conclusion: strong fit.",
}


# ── DeepSeek structured-output envelope ─────────────────────────────────────
def test_parses_flat_instance():
    out = _parse_structured_response(json.dumps(_FIELDS), _Sample)
    assert out.company_name == "Test Mill" and out.land_relevance_score == 0.8


def test_unwraps_properties_envelope():
    enveloped = json.dumps({"properties": _FIELDS})
    out = _parse_structured_response(enveloped, _Sample)
    assert out.company_name == "Test Mill" and out.land_relevance_score == 0.8


def test_unwraps_double_wrapped_and_noisy():
    noisy = "Here is the JSON:\n" + json.dumps({"properties": {"properties": _FIELDS}})
    out = _parse_structured_response(noisy, _Sample)
    assert out.company_name == "Test Mill"


def test_real_properties_field_is_not_mistaken_for_envelope():
    # A model whose own schema HAS a `properties` field must keep it, not unwrap.
    class _HasProps(BaseModel):
        properties: dict
        name: str

    data = json.dumps({"properties": {"a": 1}, "name": "x"})
    out = _parse_structured_response(data, _HasProps)
    assert out.name == "x" and out.properties == {"a": 1}


# ── country coercion ─────────────────────────────────────────────────────────
def test_coerce_full_names():
    assert coerce_country_iso2("CountryA") == "MY"
    assert coerce_country_iso2("CountryD") == "ID"
    assert coerce_country_iso2("CountryE") == "TH"


def test_coerce_passthrough_and_defaults():
    assert coerce_country_iso2("MY") == "MY"
    assert coerce_country_iso2("") == "MY"          # inventory's home country
    assert coerce_country_iso2(None) == "MY"
    assert coerce_country_iso2("Atlantis") == "MY"  # unknown → default, never "AT"


def test_coerce_never_takes_first_two_letters():
    # The bug was "CountryA"[:2] == "MA" (Morocco).
    assert coerce_country_iso2("CountryA") != "MA"


def test_seed_and_writeback_key_to_the_same_node():
    # A "CountryA" facility (seed) and an "MY" facility (write-back) must derive
    # the SAME entity_id once coerced — otherwise the KG forks.
    seed_id = derive_entity_id(country_iso2=coerce_country_iso2("CountryA"), canonical_name="Ace Oil Mill")
    run_id = derive_entity_id(country_iso2="MY", canonical_name="Ace Oil Mill")
    assert seed_id == run_id

"""P6.3 — Fail-soft per candidate on transient TPM 429 tests.

The HARD ZERO forced-inference run ``20260530T161130Z`` died because a
single OpenAI 429 inside ``_qualify_candidate`` raised
``CognitiveProviderError`` and tore down 906 already-completed qualify
results. P6.3 changes that: transient TPM 429s mark the failing
candidate as ``no_info_extracted`` and let the rest of the batch finish.

Locked invariants:

  1. ``_is_transient_tpm_failure`` recognises the OpenAI 429 message
     shape AND the Anthropic 429 message shape — provider-agnostic.
  2. ``_is_transient_tpm_failure`` rejects messages without "429" so
     real auth failures still bubble up as
     :class:`CognitiveProviderError`.
  3. Fail-soft branch returns ``(QualifiedDiscoveryCandidate,
     "deterministic_fallback_tpm", err_str)`` — caller code can keep
     counting candidates instead of breaking.
"""
from __future__ import annotations

import pytest

from src.agentic_layer.land_intel_agent import LandIntelAgent


_OPENAI_429 = (
    "OpenAI API request failed (429): Rate limit reached for gpt-4.1-nano "
    "in organization org-XXX on tokens per min (TPM): Limit 200000, Used "
    "197612, Requested 2803. Please try again in 124ms."
)
_ANTHROPIC_429 = (
    "Anthropic API request failed (429 Too Many Requests): rate_limit "
    "reached. Please try again in 6.5s."
)
_OPENAI_AUTH = (
    "OpenAI API request failed (401): You didn't provide an API key. "
    "Authentication failed."
)
_NETWORK_ERROR = "ConnectionError: timed out after 30s"


@pytest.mark.parametrize("msg", [_OPENAI_429, _ANTHROPIC_429])
def test_transient_tpm_failure_matches_known_429_shapes(msg):
    exc = RuntimeError(msg)
    assert LandIntelAgent._is_transient_tpm_failure(exc) is True


@pytest.mark.parametrize("msg", [_OPENAI_AUTH, _NETWORK_ERROR, "some unrelated traceback"])
def test_transient_tpm_failure_rejects_non_429(msg):
    exc = RuntimeError(msg)
    assert LandIntelAgent._is_transient_tpm_failure(exc) is False


def test_429_without_rate_limit_keyword_is_rejected():
    """Bare HTTP 429 without context isn't safe to classify as transient
    — return False so the legacy path runs (raises CognitiveProviderError
    under strict mode)."""
    exc = RuntimeError("HTTP/1.1 429")
    # No "rate limit" / "tokens per min" / "too many requests" tokens.
    assert LandIntelAgent._is_transient_tpm_failure(exc) is False

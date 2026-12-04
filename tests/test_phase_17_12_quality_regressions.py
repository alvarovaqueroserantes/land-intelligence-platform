"""Phase 17.12 — Polish pass after the 4-run parallel sweep on 2026-05-12.

Four fixes:

  17.12-A  BrightData's Google Maps schema names the merchant URL
           `open_website` (not `website` or `site`). Without this lookup
           ALL 300 candidates across the 4-run parallel sweep ended up
           with `website=None`. Both the enrichment normalizer AND the
           discovery normalizer now check `open_website` first.
  17.12-B  Per-run OpenAI budget isolation: replace the agent's
           `guard.reset()` with `clear_degraded_flag()` so a new run's
           entrypoint clears the 429 cooldown WITHOUT wiping sibling
           runs' token-usage entries. The cross-run token bucket stays
           intact for the org-wide TPM-200k ceiling.
  17.12-C  Qualifier prompt now teaches Haiku to use the listing's
           `reviews` count + `is_claimed` + `phone` as scale signals
           for the gdv `scaled_estimate` tier (target ≥70% non-null
           gdv; previous run was at 43%).
  17.12-D  Qualify-LLM timeout default raised from 90 s → 120 s to
           absorb the queueing window under parallel-run load.
"""
from __future__ import annotations

from typing import Any
from unittest.mock import patch


# ---------------------------------------------------------------------------
# 17.12-A — open_website field extraction
# ---------------------------------------------------------------------------


def test_enrichment_normalizer_picks_open_website() -> None:
    """Phase 17.12-A — verified via direct inspection of run 20260512T075011Z
    that BrightData returns the merchant URL under `open_website`. The
    normalizer must promote it to the canonical `website` field."""
    from src.agentic_layer.maps_provider import BrightDataPlacesEnrichmentProvider

    record = {
        "place_id": "abc",
        "phone_number": "+60 7-123 4567",
        "open_website": "https://example.com",
        "rating": 4.2,
        "reviews_count": 87,
    }
    normalized = BrightDataPlacesEnrichmentProvider._normalize(record)
    assert normalized["website"] == "https://example.com"


def test_enrichment_normalizer_still_falls_back_to_legacy_names() -> None:
    """If a future BrightData schema returns `website` or `site` instead,
    the normalizer must still pick it up (no regression on legacy data)."""
    from src.agentic_layer.maps_provider import BrightDataPlacesEnrichmentProvider

    for raw_key in ("website", "site", "homepage"):
        record = {"place_id": "abc", raw_key: "https://legacy.example/"}
        normalized = BrightDataPlacesEnrichmentProvider._normalize(record)
        assert normalized["website"] == "https://legacy.example/", (
            f"Fallback failed for raw key {raw_key!r}"
        )


def test_discovery_normalizer_picks_open_website() -> None:
    """Same `open_website` fix applied to the discovery dataset
    normalizer — otherwise the listing JSON the qualifier receives
    carries `website=None` and the qualifier can't reference it in
    the gdv scaled_estimate rule."""
    from src.agentic_layer.maps_provider import BrightDataDatasetProvider

    record = {
        "name": "Test Mill",
        "lat": 1.5, "lon": 103.7,
        "main_category": "prime land mill",
        "rating": 4.5, "reviews": 87,
        "open_website": "https://example.com",
        "is_claimed": True,
    }
    normalized = BrightDataDatasetProvider._normalize(record)
    assert normalized["website"] == "https://example.com"
    # Phase 17.12-C — `is_claimed` must surface on the listing too.
    assert normalized["is_claimed"] is True


def test_discovery_normalizer_handles_missing_is_claimed() -> None:
    """When the BrightData record doesn't include `is_claimed` at all
    (older schema), the normalized listing must show `None` — not crash
    and not default to False."""
    from src.agentic_layer.maps_provider import BrightDataDatasetProvider

    normalized = BrightDataDatasetProvider._normalize({"name": "X", "lat": 1.5, "lon": 103.7})
    assert normalized["is_claimed"] is None


# ---------------------------------------------------------------------------
# 17.12-B — Per-run OpenAI budget bucket preservation
# ---------------------------------------------------------------------------


def test_clear_degraded_flag_preserves_token_usage() -> None:
    """Phase 17.12-B — `clear_degraded_flag()` must reset the cooldown
    state but KEEP the rolling token-usage bucket. This is the parallel-
    run safety contract: run 1's tokens stay charged against the org-
    wide TPM cap while run 4 starts up."""
    from src.agentic_layer.services.openai_budget_guard import OpenAIBudgetGuard

    g = OpenAIBudgetGuard(tokens_per_minute=200_000)
    g.acquire(estimated_tokens=50_000)
    g.mark_degraded(retry_after_seconds=5.0)
    assert g.is_degraded()
    assert g.current_usage() == 50_000

    g.clear_degraded_flag()

    assert not g.is_degraded(), "Degraded flag must clear."
    assert g.degraded_window_remaining() == 0.0, "Cooldown must zero out."
    # Critical: the token usage must NOT be wiped.
    assert g.current_usage() == 50_000, (
        "Phase 17.12-B — clear_degraded_flag must NOT wipe the rolling "
        "token-usage bucket. Parallel runs share that bucket and rely "
        "on its continuity for the org-wide TPM cap."
    )


def test_reset_still_wipes_everything() -> None:
    """The legacy `reset()` is preserved for tests and emergency
    operator use, but is now off the hot path."""
    from src.agentic_layer.services.openai_budget_guard import OpenAIBudgetGuard

    g = OpenAIBudgetGuard(tokens_per_minute=200_000)
    g.acquire(estimated_tokens=50_000)
    g.mark_degraded(retry_after_seconds=5.0)

    g.reset()

    assert not g.is_degraded()
    assert g.current_usage() == 0


def test_qualification_uses_clear_degraded_flag_not_reset() -> None:
    """Static-analysis lock: the qualification entrypoint
    (`_qualify_all_candidates_concurrent`) MUST call the new
    `clear_degraded_flag()` (not the destructive `reset()`) so parallel
    runs preserve each other's token-usage entries."""
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src" / "agentic_layer" / "land_intel_agent.py"
    ).read_text(encoding="utf-8")
    start = src.index("def _qualify_all_candidates_concurrent(")
    end = src.find("\n    def ", start + 1)
    body = src[start:end] if end > 0 else src[start:]
    assert "guard.clear_degraded_flag()" in body, (
        "Phase 17.12-B — qualification entrypoint must call clear_degraded_flag()."
    )
    # Hard rule: the destructive reset MUST NOT live in the run hot path.
    assert "guard.reset()" not in body, (
        "Phase 17.12-B — guard.reset() must NOT be called from the "
        "qualification entrypoint. It wipes sibling runs' token usage. "
        "Use clear_degraded_flag() instead."
    )


# ---------------------------------------------------------------------------
# 17.12-C — GDV prompt feeds enrichment signals
# ---------------------------------------------------------------------------


def test_gdv_prompt_references_reviews_and_is_claimed_signals() -> None:
    """The qualifier system prompt must teach Haiku to use `reviews`,
    `is_claimed`, `rating`, and `phone` from the listing JSON as
    scale signals for the SCALED ESTIMATE tier."""
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src" / "agentic_layer" / "land_intel_agent.py"
    ).read_text(encoding="utf-8")
    for marker in (
        # Land vocabulary: the SCALED ESTIMATE tier now teaches the LLM to
        # read `reviews` count / listing prominence as a scale proxy, and
        # `is_claimed`/`phone`/`rating` as validity signals, with an
        # explicit tier-coverage target.
        "`reviews` count and listing prominence as a proxy",
        "is_claimed",
        "Target: ≥ 70%",
    ):
        assert marker in src, f"GDV prompt missing the {marker!r} signal."


def test_gdv_prompt_uses_listing_field_names_not_enrichment_names() -> None:
    """Qualification runs BEFORE enrichment, so the prompt must reference
    the discovery-stage field names (`reviews`), NOT the post-enrichment
    field names (`reviews_count`). Otherwise Haiku looks for fields
    that don't exist in the listing JSON yet."""
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src" / "agentic_layer" / "land_intel_agent.py"
    ).read_text(encoding="utf-8")
    # The gdv prompt's scaled_estimate rule must talk about `reviews`,
    # not `reviews_count` (the count comes in via the discovery normalize
    # as the field called `reviews`).
    start = src.index("SCALED ESTIMATE")
    end = src.find("NO INFO", start)
    rule_3 = src[start:end]
    assert "`reviews` count" in rule_3, (
        "Phase 17.12-C — scaled_estimate rule must reference `reviews` "
        "(the discovery-stage field name), not `reviews_count`."
    )


# ---------------------------------------------------------------------------
# 17.12-D — Qualify timeout 120 s
# ---------------------------------------------------------------------------


def test_qualify_timeout_default_is_120_seconds(monkeypatch) -> None:
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    monkeypatch.delenv("REOS_LANDINTEL_QUALIFY_TIMEOUT_SECONDS", raising=False)
    captured: dict[str, Any] = {}

    def _fake_build(*, model=None, fallback_model=None, temperature=0.0,
                    timeout_seconds=None, **_kw):
        captured["timeout_seconds"] = timeout_seconds
        return object()

    monkeypatch.setattr(
        "src.agentic_layer.land_intel_agent.build_claude_chat_model", _fake_build
    )

    agent = LandIntelAgent.__new__(LandIntelAgent)
    agent.qualify_llm = None
    agent.llm = None
    _ = agent._ensure_qualify_llm()
    assert captured["timeout_seconds"] == 120.0, (
        f"Phase 17.12-D — qualify default must be 120 s; got {captured.get('timeout_seconds')}."
    )


def test_env_qualify_timeout_default_is_120() -> None:
    """`.env` ships 120 as the new default."""
    from _config_helpers import require_env_value
    value = require_env_value("REOS_LANDINTEL_QUALIFY_TIMEOUT_SECONDS")
    assert value == "120"

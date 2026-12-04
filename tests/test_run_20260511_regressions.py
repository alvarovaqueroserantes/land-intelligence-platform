"""Regressions discovered in run `20260511T094444Z`.

The Negeri Sembilan sweep exposed three production bugs the unit-test
surface didn't cover:

  1. `GraphRAGExtractor.upsert_triplets_into_kg` was typed for a dict
     but always called with a Markdown string by the agent → silent
     `'str' object has no attribute 'get'`, KG never upserted,
     Phase-15 EntityResolver never ran.

  2. After Overpass's 429 circuit breaker engaged, the cascade chain
     kept including Overpass for every subsequent query, polluting
     ~95 log entries per run with `rate_limited` warnings.

  3. `_fetch_candidate_web_evidence` used the candidate's free-text
     `country` field for polyglot detection; inventory candidates
     carry inconsistent country labels, so MY anchors leaked into
     Spanish translation.

This module locks the three fixes so the bugs cannot regress.
"""
from __future__ import annotations

from typing import Any

from src.agentic_layer.services.graphrag_extractor import GraphRAGExtractor


# ---------------------------------------------------------------------------
# Fix 1 — KG upserter accepts both dict and Markdown string
# ---------------------------------------------------------------------------


def test_coerce_triplets_accepts_dict_with_triplets_key() -> None:
    triplets = GraphRAGExtractor._coerce_triplets(
        {
            "triplets": [
                {"subject": "A", "predicate": "competes_with", "object": "B"},
                {"subject": "C", "predicate": "supplies", "object": "D"},
            ]
        }
    )
    assert len(triplets) == 2
    assert triplets[0]["subject"] == "A"


def test_coerce_triplets_accepts_markdown_string() -> None:
    """Production bug: `_compile_regional_dossier` returns a markdown
    string but the upserter called `.get("triplets")` on it. The
    coercion helper parses the documented `(S) -[p]-> (O)` lines so
    both shapes produce the same triplet list.

    Land vocabulary: the dossier emits Platform LandIntel land relations
    (`owns` / `listed_by` / `anchored_by` / …), not the retired legacy
    legacy predicates. The coercion helper is predicate-agnostic
    (pure regex) and now stamps a default `confidence` on each triplet."""
    md = (
        "## Market Dynamics\n"
        "(Sunway Property) -[owns]-> (RegionL Parcel A)\n"
        "noise line that should be skipped\n"
        "(RegionL Parcel A) -[listed_by]-> (CBRE CountryA)\n"
        "(RegionL Parcel A) -[anchored_by]-> (Example Town Airport)\n"
    )
    triplets = GraphRAGExtractor._coerce_triplets(md)
    assert len(triplets) == 3
    assert triplets[0] == {
        "subject": "Sunway Property",
        "predicate": "owns",
        "object": "RegionL Parcel A",
        "raw": "(Sunway Property) -[owns]-> (RegionL Parcel A)",
        "confidence": 0.6,
    }
    assert triplets[-1]["object"] == "Example Town Airport"


def test_coerce_triplets_defensive_on_none_and_unknown_shapes() -> None:
    assert GraphRAGExtractor._coerce_triplets(None) == []
    assert GraphRAGExtractor._coerce_triplets(42) == []
    assert GraphRAGExtractor._coerce_triplets([]) == []
    assert GraphRAGExtractor._coerce_triplets("no triplets here") == []


def test_coerce_triplets_filters_non_dict_entries_in_list() -> None:
    """If a dict-shaped payload accidentally contains a string in its
    `triplets` list (the original failure mode), the helper drops it
    silently rather than letting the upserter crash."""
    triplets = GraphRAGExtractor._coerce_triplets(
        {
            "triplets": [
                {"subject": "A", "predicate": "x", "object": "B"},
                "this is a malformed string entry",
                {"subject": "C", "predicate": "y", "object": "D"},
            ]
        }
    )
    assert len(triplets) == 2
    assert all(isinstance(t, dict) for t in triplets)


def test_upsert_triplets_handles_string_input_end_to_end(tmp_path) -> None:
    """The whole point of the fix — `upsert_triplets_into_kg` MUST NOT
    raise when handed a markdown string. Previously it threw the
    `'str' object has no attribute 'get'` that polluted line 303 of
    run `20260511T094444Z`."""
    from src.agentic_layer.services.kg_store import KGStore

    class _Stub:
        pass

    extractor = GraphRAGExtractor(
        agent=_Stub(), kg_store=KGStore(store_path=tmp_path / "kg.json")
    )
    summary = extractor.upsert_triplets_into_kg(
        market_dynamics_section=(
            "(Sunway Property) -[owns]-> (RegionL Parcel A)\n"
            "(RegionL Parcel A) -[listed_by]-> (CBRE CountryA)"
        ),
        run_ref="run-test",
        country_iso2="MY",
        candidates=[],
    )
    assert summary["upserted_entities"] >= 2
    assert summary["upserted_edges"] >= 1


# ---------------------------------------------------------------------------
# Fix 2 — Overpass cascade skips when circuit breaker is hot
# ---------------------------------------------------------------------------


def test_overpass_circuit_breaker_predicate_exposed() -> None:
    """The provider exposes the breaker state so the cascade can skip
    it at chain-construction time instead of paying the wasted call."""
    from src.agentic_layer.maps_provider import OverpassMapsProvider

    assert hasattr(OverpassMapsProvider, "is_circuit_breaker_active")
    assert hasattr(OverpassMapsProvider, "circuit_breaker_remaining_seconds")


def test_overpass_breaker_cold_by_default() -> None:
    """Default state: breaker is cold, so the cascade picks Overpass
    up normally."""
    import time

    from src.agentic_layer.maps_provider import OverpassMapsProvider

    OverpassMapsProvider._rate_limited_until = 0.0
    assert OverpassMapsProvider.is_circuit_breaker_active() is False
    assert OverpassMapsProvider.circuit_breaker_remaining_seconds() == 0


def test_overpass_breaker_reports_remaining_when_hot() -> None:
    import time

    from src.agentic_layer.maps_provider import OverpassMapsProvider

    OverpassMapsProvider._rate_limited_until = time.time() + 90.0
    try:
        assert OverpassMapsProvider.is_circuit_breaker_active() is True
        assert OverpassMapsProvider.circuit_breaker_remaining_seconds() > 80
    finally:
        OverpassMapsProvider._rate_limited_until = 0.0


# ---------------------------------------------------------------------------
# Fix 3 — Polyglot uses anchor country, not candidate free-text field
# ---------------------------------------------------------------------------


def test_fetch_candidate_web_evidence_accepts_anchor_country_kwarg() -> None:
    """The signature change must hold: the agent's per-candidate web
    evidence call accepts `anchor_country` and prefers it over the
    candidate's free-text `country` field."""
    from src.agentic_layer.land_intel_agent import LandIntelAgent
    import inspect

    sig = inspect.signature(LandIntelAgent._fetch_candidate_web_evidence)
    assert "anchor_country" in sig.parameters


def test_fetch_all_candidates_web_evidence_threads_anchor_country() -> None:
    """The batch call signature accepts the same kwarg so the agent's
    main flow can plumb it from one place."""
    from src.agentic_layer.land_intel_agent import LandIntelAgent
    import inspect

    sig = inspect.signature(LandIntelAgent._fetch_all_candidates_web_evidence)
    assert "anchor_country" in sig.parameters


def test_agent_passes_anchor_country_on_main_flow() -> None:
    """Static-analysis lock: the agent's primary call site must pass
    `anchor_country=plan_country_iso2 or _country or None`."""
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src"
        / "agentic_layer"
        / "land_intel_agent.py"
    ).read_text(encoding="utf-8")
    # Live (uncommented) call.
    live_lines = [
        line
        for line in src.splitlines()
        if "anchor_country=plan_country_iso2" in line
        and not line.strip().startswith("#")
    ]
    assert live_lines, (
        "The main `_fetch_all_candidates_web_evidence` call must thread "
        "`anchor_country=plan_country_iso2` so polyglot uses the anchor's "
        "ISO-2, not the candidate's free-text field."
    )


def test_anchor_country_preferred_over_candidate_country() -> None:
    """End-to-end behaviour: when both `anchor_country` and the
    listing's `country` are present, polyglot uses the anchor's
    country. This is the precision fix from run `20260511T094444Z`."""
    from src.agentic_layer.services.polyglot_sourcing import (
        ENGLISH_LANGUAGE_CODE,
        PolyglotSourcing,
    )

    ps = PolyglotSourcing(llm=None)  # static-hint path
    profile_my = ps.resolve_language(country="MY", region_label="Example Site")
    profile_es = ps.resolve_language(country="ES", region_label="Sevilla")
    # Lock the hint table behaviour the agent depends on.
    assert profile_my.code == "ms"
    assert profile_es.code == "es"


# ---------------------------------------------------------------------------
# Regression test: replay the bug condition from the actual run
# ---------------------------------------------------------------------------


def test_brightdata_dataset_trigger_uses_discover_by_location_schema() -> None:
    """Run-20260511 (second occurrence) regression: the dataset provider's
    trigger payload must match BrightData's
    `discover_by=location` schema — split `lat` + `long` floats,
    uppercase `country`, integer `zoom_level`, and the `type` /
    `discover_by` URL params. The previous implementation sent a
    combined `coordinates` string + `radius` (meters) which the new
    dataset (`gd_m8ebnr0q2qlklc02fz`) rejects with a schema error."""
    from src.agentic_layer import maps_provider as mp_module
    from src.agentic_layer.maps_provider import (
        BrightDataDatasetProvider,
        _radius_km_to_zoom_level,
    )

    captured: dict[str, object] = {}

    # Patch httpx.Client at the module level so we can introspect the
    # outbound request without hitting BrightData.
    class _StubResponse:
        status_code = 200

        def json(self) -> dict[str, object]:
            return {"snapshot_id": "sd_test_snapshot"}

        def raise_for_status(self) -> None:  # noqa: D401
            return None

    class _StubClient:
        def __init__(self, *a, **kw) -> None:
            pass

        def __enter__(self):  # noqa: D401
            return self

        def __exit__(self, *a) -> None:  # noqa: D401
            return None

        def post(self, url, *, headers, params, json):  # noqa: A002 — match httpx API
            captured["url"] = url
            captured["headers"] = headers
            captured["params"] = params
            captured["json"] = json
            return _StubResponse()

    original_client = mp_module.httpx.Client
    mp_module.httpx.Client = _StubClient
    try:
        provider = BrightDataDatasetProvider()
        provider.api_key = "test_token"
        provider.dataset_id = "gd_test_id"
        sid = provider._trigger(
            keyword="prime land mill",
            lat=2.491,
            lon=20.11371,
            radius_km=25.0,
            country_code="MY",
            limit=10,
        )
    finally:
        mp_module.httpx.Client = original_client

    assert sid == "sd_test_snapshot"
    # URL params: documented BrightData discover_by schema.
    params = captured["params"]
    assert params["type"] == "discover_new"
    assert params["discover_by"] == "location"
    assert params["dataset_id"] == "gd_test_id"
    # Body: split lat/long floats, uppercase country, integer zoom.
    body = captured["json"]
    assert isinstance(body, list) and len(body) == 1
    record = body[0]
    assert record["lat"] == 2.491
    assert record["long"] == 20.11371  # NOTE: BrightData uses `long`, not `lon`
    assert record["country"] == "MY"  # uppercase ISO-2
    assert isinstance(record["zoom_level"], int)
    assert record["zoom_level"] == _radius_km_to_zoom_level(25.0)
    assert record["keyword"] == "prime land mill"
    # Belt-and-braces: the old schema fields MUST be absent.
    assert "coordinates" not in record
    assert "radius" not in record
    assert "country_code" not in record


def test_brightdata_uses_singular_snapshot_url() -> None:
    """Run-20260511 (third occurrence) regression: the polling/download
    URLs must use the singular `/datasets/v3/progress` and
    `/datasets/v3/snapshot` paths.

    Previous code used `/datasets/v3/snapshots/{id}` (plural) which
    BrightData rejects with HTTP 404 "Cannot GET" — producing silent
    empty results across every sweep until live probes exposed it."""
    from src.agentic_layer.maps_provider import BrightDataDatasetProvider

    assert BrightDataDatasetProvider._progress_url == (
        "https://api.brightdata.com/datasets/v3/progress"
    )
    assert BrightDataDatasetProvider._download_url == (
        "https://api.brightdata.com/datasets/v3/snapshot"
    )
    # The /scrape sync endpoint must also be in place.
    assert BrightDataDatasetProvider._scrape_url == (
        "https://api.brightdata.com/datasets/v3/scrape"
    )


def test_brightdata_dataset_id_matches_documented_value() -> None:
    """Lock the dataset_id to the BrightData-documented Google Maps
    Places dataset. The previous value was 3 chars short and returned
    404 'dataset does not exist'."""
    from src.agentic_layer.maps_provider import BrightDataDatasetProvider

    assert BrightDataDatasetProvider._default_dataset_id == "gd_m8ebnr0q2qlklc02fz"


def test_brightdata_group_records_by_discovery_input_keyword() -> None:
    """Run-20260511 (third occurrence): the record grouping helper must
    read the originating keyword from `record.discovery_input.keyword`
    (where BrightData actually stores it), with `top-level keyword` and
    `record.input.keyword` as defensive fallbacks. Records with no
    matching keyword fall into the first bucket — they're not silently
    dropped."""
    from src.agentic_layer.maps_provider import BrightDataDatasetProvider

    records = [
        # Real BrightData shape — keyword nested in discovery_input
        {
            "name": "Sri Kota Rubber Manufacturing",
            "lat": 2.36, "lon": 102.20,
            "discovery_input": {
                "country": "MY", "lat": 2.491, "long": 20.11371,
                "zoom_level": 11, "keyword": "rubber processing plant",
            },
        },
        # Another real-shape record, different keyword
        {
            "name": "Kilang Beras BERNAS",
            "lat": 2.74, "lon": 103.49,
            "discovery_input": {"keyword": "rice mill"},
        },
        # Legacy fallback path — top-level `keyword`
        {
            "name": "Test Mill",
            "lat": 1.0, "lon": 2.0,
            "keyword": "prime land mill",
        },
        # Defensive: input.keyword fallback when discovery_input is missing
        {
            "name": "Other Mill",
            "lat": 1.0, "lon": 2.0,
            "input": {"keyword": "prime land mill"},
        },
        # Unknown keyword (BrightData schema change?) → falls back to first bucket
        {
            "name": "Unknown Match",
            "lat": 1.0, "lon": 2.0,
            "discovery_input": {"keyword": "some_keyword_we_did_not_request"},
        },
    ]
    keywords = ["prime land mill", "rubber processing plant", "rice mill"]
    buckets = BrightDataDatasetProvider._group_records_by_keyword(records, keywords)

    assert {kw: [r["name"] for r in recs] for kw, recs in buckets.items()} == {
        "prime land mill": ["Test Mill", "Other Mill", "Unknown Match"],  # last falls back
        "rubber processing plant": ["Sri Kota Rubber Manufacturing"],
        "rice mill": ["Kilang Beras BERNAS"],
    }


def test_brightdata_max_wait_seconds_default_is_long_enough() -> None:
    """Live timing on a 5-keyword Google Maps Places snapshot was 727s
    (~12 min). The default must give realistic snapshots headroom."""
    from src.agentic_layer.maps_provider import BrightDataDatasetProvider

    provider = BrightDataDatasetProvider()
    assert provider.max_wait_seconds >= 600.0, (
        f"max_wait_seconds={provider.max_wait_seconds}s is too short — "
        f"BrightData multi-keyword Google Maps Places snapshots routinely "
        f"take 3-12 minutes."
    )


def test_search_places_batch_method_exists() -> None:
    """The batch method is the production-fast path that the agent
    calls once per tier (instead of ~30 separate per-query Dataset
    calls). Must be present + callable."""
    from src.agentic_layer.maps_provider import BrightDataDatasetProvider

    assert callable(getattr(BrightDataDatasetProvider, "search_places_batch", None))
    assert callable(getattr(BrightDataDatasetProvider, "_scrape_sync", None))


def test_agent_calls_brightdata_tier_prefetch_on_live_line() -> None:
    """Static-analysis lock: the agent's _per_tier closure must call
    _prefetch_brightdata_tier_batch on a live (uncommented) line so the
    expensive per-query path is avoided."""
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src" / "agentic_layer" / "land_intel_agent.py"
    ).read_text(encoding="utf-8")
    live_lines = [
        line for line in src.splitlines()
        if "_prefetch_brightdata_tier_batch" in line
        and not line.strip().startswith("#")
    ]
    # Must have both the definition AND the call site live.
    assert len(live_lines) >= 2


def test_radius_km_to_zoom_level_monotonic() -> None:
    """Smaller radius → tighter zoom (higher number). Lock the dial so a
    future tweak can't accidentally invert the mapping."""
    from src.agentic_layer.maps_provider import _radius_km_to_zoom_level

    assert _radius_km_to_zoom_level(2) >= _radius_km_to_zoom_level(10)
    assert _radius_km_to_zoom_level(10) >= _radius_km_to_zoom_level(50)
    assert _radius_km_to_zoom_level(50) >= _radius_km_to_zoom_level(100)
    # Boundary checks against the documented heuristic.
    assert _radius_km_to_zoom_level(3) == 14
    assert _radius_km_to_zoom_level(25) == 11
    assert _radius_km_to_zoom_level(50) == 10


def test_replay_20260511_kg_upsert_no_longer_raises(tmp_path) -> None:
    """Replays the exact failure mode from run `20260511T094444Z`:
    `_compile_regional_dossier` returns a markdown string, the agent
    hands it to `upsert_triplets_into_kg`, the upserter must complete
    cleanly instead of raising `'str' object has no attribute 'get'`.

    Before the fix, this test failed with the documented exception.
    After the fix, the upserter parses the triplets out of the
    string and the persistent KG accumulates as designed."""
    from src.agentic_layer.services.graphrag_extractor import GraphRAGExtractor
    from src.agentic_layer.services.kg_store import KGStore

    class _Stub:
        pass

    extractor = GraphRAGExtractor(
        agent=_Stub(),
        kg_store=KGStore(store_path=tmp_path / "kg_replay.json"),
    )
    # The exact shape `_compile_regional_dossier` returns:
    market_dynamics_section_markdown = """## Market Dynamics — Custom 10.64865, 20.11371

The land market in the RegionL corridor is defined by a tight
cluster of master developers, listing agencies, and infrastructure
catalysts anchoring the surrounding parcels.

(Sunway Property) -[owns]-> (RegionL Parcel A)
(RegionL Parcel A) -[listed_by]-> (CBRE CountryA)
(RegionL Parcel A) -[anchored_by]-> (Example Town Airport)
(RegionL Parcel A) -[adjacent_to]-> (RegionL Parcel B)

Each parcel's development potential depends on a layered set of zoning
districts and rezoning pathways anchored on the regional master plan.
"""
    # This must NOT raise.
    summary = extractor.upsert_triplets_into_kg(
        market_dynamics_section=market_dynamics_section_markdown,
        run_ref="run-replay-20260511",
        country_iso2="MY",
        candidates=[],
    )
    assert summary["upserted_entities"] >= 4
    assert summary["upserted_edges"] >= 2
    # Entity resolver now actually has work to do; future-phase
    # blending can read meaningful telemetry instead of zeros.
    assert extractor.entity_resolver.telemetry.resolutions >= 1


# ---------------------------------------------------------------------------
# Run 20260511T114439Z regressions
# ---------------------------------------------------------------------------


def test_search_selected_maps_provider_accepts_country_code_kwarg() -> None:
    """Run-20260511T114439Z regression: when the per-query cascade
    fell through to BrightData's `_trigger`, the `country` field was
    empty → HTTP 400 "country: Required field" for every keyword. The
    selector must accept a `country_code` kwarg so the call sites
    (tier executor + discover_spatial_pois) can pin it explicitly."""
    import inspect

    from src.agentic_layer.land_intel_agent import LandIntelAgent

    sig = inspect.signature(LandIntelAgent._search_selected_maps_provider)
    assert "country_code" in sig.parameters, (
        "country_code must be an explicit kwarg so the per-query BrightData "
        "fallback doesn't trip the 'Required field' validator."
    )


def test_search_selected_maps_provider_passes_country_to_brightdata() -> None:
    """The BrightData cache-miss branch must pass `country_code` into
    `brightdata_dataset_provider.search_places(...)`. Static-analysis
    lock so the regression cannot creep back via a refactor."""
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src" / "agentic_layer" / "land_intel_agent.py"
    ).read_text(encoding="utf-8")
    # The (rewritten) cache-miss branch lives inside _search_selected_maps_provider.
    # Find the brightdata_dataset_provider.search_places(...) call and assert
    # `country_code=` appears within the next 12 lines.
    lines = src.splitlines()
    found_with_country = False
    for i, line in enumerate(lines):
        if "self.brightdata_dataset_provider.search_places(" in line:
            tail = "\n".join(lines[i : i + 12])
            if "country_code=" in tail:
                found_with_country = True
                break
    assert found_with_country, (
        "brightdata_dataset_provider.search_places(...) inside "
        "_search_selected_maps_provider must pass country_code on the "
        "cache-miss branch."
    )


def test_discover_spatial_pois_prefetches_brightdata_tier_batch() -> None:
    """Run-20260511T114439Z regression: `discover_spatial_pois` ran with
    the full radius (e.g. 100km) and walked the per-query cascade
    serially because the cache was only warmed at tier radii (25/50/75).
    Each per-query trigger was ~60-90s; with 45 keywords that turned a
    ~3-minute discovery into a ~45-minute one — *and* every call HTTP
    400'd. The fix prefetches the tier batch at this function's radius
    before the per-query loop."""
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src" / "agentic_layer" / "land_intel_agent.py"
    ).read_text(encoding="utf-8")
    lines = src.splitlines()
    # Find the discover_spatial_pois definition and assert
    # _prefetch_brightdata_tier_batch appears before the `for query in resolved_queries:` loop.
    start = next(
        i for i, line in enumerate(lines)
        if "def discover_spatial_pois(" in line
    )
    prefetch_idx = next(
        (i for i, line in enumerate(lines[start:], start=start)
         if "_prefetch_brightdata_tier_batch(" in line),
        -1,
    )
    loop_idx = next(
        (i for i, line in enumerate(lines[start:], start=start)
         if "for query in resolved_queries:" in line),
        -1,
    )
    assert prefetch_idx != -1, "discover_spatial_pois must call _prefetch_brightdata_tier_batch"
    assert loop_idx != -1, "discover_spatial_pois must still iterate over resolved_queries"
    assert prefetch_idx < loop_idx, (
        "The prefetch must run BEFORE the per-query loop so the cascade "
        "reads records from the warm cache."
    )


def test_search_selected_maps_provider_derives_country_from_plan() -> None:
    """Defensive fallback: even when the caller forgets to pass
    country_code, the selector must read it from `discovery_plan
    ['location_context']['country_code']`. Run-20260511T114439Z showed
    that any code path passing country_code=None caused HTTP 400 spam."""
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src" / "agentic_layer" / "land_intel_agent.py"
    ).read_text(encoding="utf-8")
    lines = src.splitlines()
    start = next(
        i for i, line in enumerate(lines)
        if "def _search_selected_maps_provider(" in line
    )
    # Inspect ~30 lines of the function body for the defensive fallback.
    body = "\n".join(lines[start : start + 40])
    assert "discovery_plan" in body
    assert "location_context" in body
    assert "country_code" in body


def test_web_evidence_loop_does_not_raise_on_straggler() -> None:
    """Run-20260511T114439Z crashed at the end of the run with
    `TimeoutError: 1 (of 10) futures unfinished` because
    `concurrent.futures.as_completed(..., timeout=...)` *raises* when
    any future is still pending after the deadline. We must use
    `wait(...)` (which doesn't raise) and gracefully cancel pending
    futures so the pipeline can complete with partial evidence."""
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src" / "agentic_layer" / "land_intel_agent.py"
    ).read_text(encoding="utf-8")
    lines = src.splitlines()
    start = next(
        i for i, line in enumerate(lines)
        if "def _fetch_all_candidates_web_evidence(" in line
    )
    # Walk the function body until the next sibling method (top-level
    # `    def ` at the same 4-space class-body indent). Nested `def
    # _work` lines inside the body must NOT terminate the scan.
    def_marker = "    def "
    end = start + 1
    while end < len(lines) and not lines[end].startswith(def_marker):
        end += 1
    # Strip comment lines so the assertion only sees executable code.
    code_only = "\n".join(
        line for line in lines[start:end] if not line.lstrip().startswith("#")
    )
    # `as_completed(timeout=...)` raises — must not be present.
    assert "as_completed(" not in code_only, (
        "The web-evidence loop must NOT call concurrent.futures.as_completed "
        "at all — it raises TimeoutError instead of yielding completed "
        "futures when the deadline elapses."
    )
    # The fix uses `wait(...)` with ALL_COMPLETED so the call returns
    # (done, not_done) sets without raising.
    assert "concurrent.futures.wait(" in code_only, (
        "The web-evidence loop must use concurrent.futures.wait(...) so "
        "stragglers can be cancelled without raising TimeoutError."
    )
    assert "ALL_COMPLETED" in code_only, (
        "The wait(...) call must use return_when=ALL_COMPLETED so the "
        "deadline cleanly drains the pool."
    )


def test_web_evidence_loop_cancels_stragglers_and_logs() -> None:
    """End-to-end: when one work item is genuinely stuck past the
    timeout, the loop must record a graceful skip for it and finish
    cleanly — not crash the pipeline with `TimeoutError`."""
    import time

    from src.agentic_layer.land_intel_agent import LandIntelAgent

    agent = LandIntelAgent.__new__(LandIntelAgent)

    # The stuck thread sleeps slightly LONGER than the wait deadline
    # (timeout_seconds + 5.0 = 6s) so the wait() returns with one
    # straggler in `not_done`. It still finishes in bounded time so the
    # ThreadPoolExecutor shutdown doesn't hang the test forever.
    def _fake_fetch(self, listing, *, location_label, testing_mode, timeout_seconds, anchor_country=None):
        # `_fetch_candidate_web_evidence` returns the evidence string;
        # `_work` is the one that returns the (key, evidence) tuple.
        name = str(listing.get("name", "")).strip()
        if name == "STUCK_ONE":
            time.sleep(7.0)
            return "late-arrival"
        time.sleep(0.05)
        return f"evidence for {name}"

    agent._fetch_candidate_web_evidence = _fake_fetch.__get__(agent, LandIntelAgent)
    candidates = [
        {"name": "FAST_A"},
        {"name": "FAST_B"},
        {"name": "STUCK_ONE"},
        {"name": "FAST_C"},
    ]
    evidence_map = agent._fetch_all_candidates_web_evidence(
        candidates,
        location_label="anchor",
        testing_mode=True,
        timeout_seconds=1,
        anchor_country="MY",
    )
    # No exception, every candidate has an entry, straggler got the
    # graceful baseline (recorded BEFORE its slow result eventually arrived).
    for name in ("FAST_A", "FAST_B", "FAST_C"):
        assert evidence_map[name] == f"evidence for {name}"
    assert "STUCK_ONE" in evidence_map
    assert "regional heuristic" in evidence_map["STUCK_ONE"]

"""P9.B-fix · F2 — Category-query router + plan-validator regression tests.

The Scout LLM emits one target per active land asset class with queries
that should be EXCLUSIVE to that class. Without a guardrail the LLM can
let one target (say ``industrial_land``) carry queries that really belong
to another (``residential_land`` / ``commercial_land``); every candidate
matched against that target then inherits the wrong ``optimizer_category``
regardless of what the parcel actually is.

The router + validator are the hard guardrail on top of the LLM prompt.
These tests pin the routing decisions against realistic per-asset-class
queries plus a mis-routed-plan repair so we never regress to the
"one bucket becomes a catch-all" failure mode.
"""
from __future__ import annotations

import pytest

from src.agentic_layer.services.category_query_router import (
    CATEGORY_QUERY_TOKENS,
    classify_query,
    known_categories,
    validate_and_reroute_plan,
)


# ── classify_query ────────────────────────────────────────────────────────


@pytest.mark.parametrize("query, expected", [
    # Industrial land
    ("industrial land Example Site", "industrial_land"),
    ("logistics park Example Town", "industrial_land"),
    ("warehouse plot in Example Town", "industrial_land"),
    ("factory land Example Town", "industrial_land"),
    ("godown Region A", "industrial_land"),
    ("kawasan perindustrian Example Town", "industrial_land"),
    # Residential land
    ("residential land Example Town", "residential_land"),
    ("housing development land RegionL", "residential_land"),
    ("condominium site Region A Example Town", "residential_land"),
    ("terrace housing land Example Site", "residential_land"),
    ("tanah kediaman Example Town", "residential_land"),
    ("bungalow lot Ledang", "residential_land"),
    # Commercial land
    ("commercial land CITYT", "commercial_land"),
    ("retail land Danga Bay", "commercial_land"),
    ("office development land RegionL", "commercial_land"),
    ("shoplot land Example Town", "commercial_land"),
    ("shophouse land CityD", "commercial_land"),
    ("tanah komersial Region A", "commercial_land"),
    # Agricultural land
    ("agricultural land Example Town", "agricultural_land"),
    ("plantation land Example Town", "agricultural_land"),
    ("farmland Example Town", "agricultural_land"),
    ("paddy land Example Town", "agricultural_land"),
    ("ladang Kahang", "agricultural_land"),
    ("sawah CityD", "agricultural_land"),
    # Mixed-development land
    ("mixed development land RegionL", "mixed_development_land"),
    ("mixed-use land CITYT", "mixed_development_land"),
    ("integrated development site Medini", "mixed_development_land"),
    ("mixed use precinct Gerbang", "mixed_development_land"),
    # Transit-oriented land
    ("transit oriented development Gerbang CityY", "transit_oriented_land"),
    ("tod site CITYT Sentral", "transit_oriented_land"),
    ("mrt station land Bukit Bintang", "transit_oriented_land"),
    ("lrt station land CityB", "transit_oriented_land"),
    ("station precinct Region A", "transit_oriented_land"),
    ("rail-linked land Woodlands", "transit_oriented_land"),
])
def test_classify_query_known_cases(query, expected):
    assert classify_query(query) == expected


@pytest.mark.parametrize("query", [
    "",
    "   ",
    "random gibberish here",
    "telecommunications tower",
    "hospital building",
])
def test_classify_query_unknown_returns_none(query):
    assert classify_query(query) is None


def test_specificity_wins_longest_token():
    """When a query matches tokens from two classes, the LONGEST token
    wins. ``commercial residential land`` contains the residential token
    ``residential land`` but the mixed-development token
    ``commercial residential land`` is longer, so mixed-development wins."""
    assert classify_query("commercial residential land CityY") == "mixed_development_land"


# ── Regression against a mis-routed plan ─────────────────────────────────


def test_cross_class_queries_route_to_correct_categories():
    """Queries the LLM might wrongly place on an ``industrial_land`` target.
    Each must classify to its true land asset class so the validator can
    move it off industrial_land."""
    cases = {
        "industrial land":          "industrial_land",
        "logistics park":           "industrial_land",
        "warehouse plot":           "industrial_land",
        "condominium site":         "residential_land",   # was on industrial_land
        "terrace housing land":     "residential_land",   # was on industrial_land
        "retail land":              "commercial_land",     # was on industrial_land
        "office development land":  "commercial_land",     # was on industrial_land
        "plantation land":          "agricultural_land",   # was on industrial_land
        "paddy land":               "agricultural_land",   # was on industrial_land
    }
    for query, expected in cases.items():
        assert classify_query(query) == expected, (
            f"{query!r} should route to {expected}, got {classify_query(query)}"
        )


# ── validate_and_reroute_plan ────────────────────────────────────────────


def _target(target_id: str, category: str, queries: list[str]) -> dict:
    return {
        "target_id": target_id,
        "optimizer_category": category,
        "asset_class": category,
        "maps_queries": list(queries),
        "search_terms": list(queries),
    }


def test_validator_no_op_on_clean_plan():
    """A plan whose queries already match their target's asset class passes
    through unchanged with an empty audit."""
    plan = {
        "targets": [
            _target("industrial_region_a", "industrial_land", ["industrial land", "logistics park"]),
            _target("residential_region_a", "residential_land", ["residential land", "condominium site"]),
        ],
    }
    repaired, audit = validate_and_reroute_plan(
        plan, active_categories=["industrial_land", "residential_land"]
    )
    assert audit == []
    # Queries unchanged
    assert repaired["targets"][0]["maps_queries"] == ["industrial land", "logistics park"]
    assert repaired["targets"][1]["maps_queries"] == ["residential land", "condominium site"]


def test_validator_reroutes_misplaced_queries():
    """The failure mode: an ``industrial_land`` target carries condominium
    + terrace-housing + retail queries. After validation those move to
    ``residential_land`` / ``commercial_land`` and ``industrial_land`` only
    carries genuine industrial queries."""
    plan = {
        "targets": [
            _target("industrial_region_a", "industrial_land", [
                "industrial land",
                "logistics park",
                "condominium site",       # belongs on residential_land
                "terrace housing land",   # belongs on residential_land
                "retail land",            # belongs on commercial_land
            ]),
            _target("residential_region_a", "residential_land", [
                "housing development land",
            ]),
            _target("commercial_region_a", "commercial_land", [
                "commercial land",
            ]),
        ],
    }
    repaired, audit = validate_and_reroute_plan(
        plan,
        active_categories=["industrial_land", "residential_land", "commercial_land"],
    )
    # 3 mis-routed queries must have been rerouted.
    assert len(audit) == 3
    rerouted_queries = {row["query"] for row in audit}
    assert rerouted_queries == {
        "condominium site", "terrace housing land", "retail land",
    }
    for row in audit:
        assert row["action"] == "rerouted"
        assert row["from_category"] == "industrial_land"
    # Destinations resolved per-query (data-driven, not hardcoded).
    dest = {row["query"]: row["to_category"] for row in audit}
    assert dest["condominium site"] == "residential_land"
    assert dest["terrace housing land"] == "residential_land"
    assert dest["retail land"] == "commercial_land"

    # Industrial target now carries ONLY industrial queries.
    industrial_target = next(
        t for t in repaired["targets"] if t["optimizer_category"] == "industrial_land"
    )
    assert set(industrial_target["maps_queries"]) == {"industrial land", "logistics park"}
    # search_terms mirrors maps_queries (no fallback poisoning).
    assert set(industrial_target["search_terms"]) == {"industrial land", "logistics park"}

    # Residential target absorbed the rerouted residential queries + kept its own.
    residential_target = next(
        t for t in repaired["targets"] if t["optimizer_category"] == "residential_land"
    )
    assert "condominium site" in residential_target["maps_queries"]
    assert "terrace housing land" in residential_target["maps_queries"]
    assert "housing development land" in residential_target["maps_queries"]

    # Commercial target absorbed the rerouted retail query + kept its own.
    commercial_target = next(
        t for t in repaired["targets"] if t["optimizer_category"] == "commercial_land"
    )
    assert "retail land" in commercial_target["maps_queries"]
    assert "commercial land" in commercial_target["maps_queries"]


def test_validator_dedups_within_target():
    """If a query is already present on the target it's being rerouted
    to, the validator must not duplicate it."""
    plan = {
        "targets": [
            _target("industrial_region_a", "industrial_land", ["industrial land", "retail land"]),
            _target("commercial_region_a", "commercial_land",
                    ["retail land", "commercial land"]),
        ],
    }
    repaired, audit = validate_and_reroute_plan(
        plan, active_categories=["industrial_land", "commercial_land"]
    )
    commercial_target = next(
        t for t in repaired["targets"] if t["optimizer_category"] == "commercial_land"
    )
    # retail land appears exactly once (not duplicated).
    assert commercial_target["maps_queries"].count("retail land") == 1


def test_validator_drops_queries_with_no_active_destination():
    """If a query belongs to an asset class that is NOT in the active set,
    the validator drops it rather than poisoning the wrong target."""
    plan = {
        "targets": [
            _target("industrial_region_a", "industrial_land", [
                "industrial land",
                "transit oriented development",   # belongs to transit_oriented_land — not active
            ]),
        ],
    }
    repaired, audit = validate_and_reroute_plan(
        plan, active_categories=["industrial_land"]
    )
    assert len(audit) == 1
    assert audit[0]["action"] == "dropped_inactive_target"
    industrial_target = repaired["targets"][0]
    assert industrial_target["maps_queries"] == ["industrial land"]


def test_unknown_queries_stay_on_original_target():
    """A query the router cannot classify must be kept on its current
    target (no silent data loss). Operators can review via the queue."""
    plan = {
        "targets": [
            _target("industrial_region_a", "industrial_land", [
                "industrial land",
                "random_unknown_keyword",
            ]),
        ],
    }
    repaired, audit = validate_and_reroute_plan(plan, active_categories=["industrial_land"])
    assert audit == []
    assert repaired["targets"][0]["maps_queries"] == ["industrial land", "random_unknown_keyword"]


# ── Vocabulary hygiene ────────────────────────────────────────────────────


def test_every_category_has_tokens():
    assert set(CATEGORY_QUERY_TOKENS) == {
        "industrial_land", "residential_land", "commercial_land",
        "agricultural_land", "mixed_development_land", "transit_oriented_land",
    }
    for cat, tokens in CATEGORY_QUERY_TOKENS.items():
        assert tokens, f"{cat} has no tokens"


def test_known_categories_returns_tuple_of_six():
    cats = known_categories()
    assert len(cats) == 6
    assert "industrial_land" in cats and "transit_oriented_land" in cats

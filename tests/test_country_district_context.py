"""Phase 11 (G-19) — CountryDistrictContextService unit tests.

Locks the documented cache + lazy-generation contract, the four documented
source labels, the ±2σ Phase-11 acceptance (different sub-districts → distinct
references), and the defensive paths (corrupt cache, missing generator,
generator failure).

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-19,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §14.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.agentic_layer.services.country_district_context import (
    ALL_SOURCES,
    SOURCE_COUNTRY_DEFAULT,
    SOURCE_DEGRADED,
    SOURCE_FRESH,
    SOURCE_GLOBAL,
    SOURCE_PER_DISTRICT,
    ContextLookupResult,
    CountryDistrictContextService,
    cache_filename,
    cache_key,
    normalize_country_iso2,
    slugify_district,
    stable_context_hash,
)


def _payload(*, country: str = "MY", district: str | None = None, **overrides: Any) -> dict[str, Any]:
    base = {
        "country": country,
        "district": district or "",
        "electricity_tariff_eur_mwh": 78.0,
        "corporate_tax_rate_pct": 0.24,
        "secondary_servicing_cost_eur_sqm": 25.0,
        "primary_servicing_cost_eur_sqm": 12.0,
        "subsidies_available": True,
        "fit_rate_myr_kwh": 0.31,
        "land_price_myr_acre": 60000.0,
        "carbon_credit_price_myr_tco2": 15.0,
        "eur_myr_exchange_rate": 4.70,
        "market_insights": "Simulated insights for tests.",
    }
    base.update(overrides)
    return base


def _service(
    tmp_path: Path,
    *,
    country_lookup: Any = None,
    enabled: bool = True,
) -> CountryDistrictContextService:
    return CountryDistrictContextService(
        cache_root=tmp_path / "cache",
        country_lookup=country_lookup,
        enabled=enabled,
        repo_root=tmp_path,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("input,expected", [
    ("my", "MY"),
    ("MY", "MY"),
    (" us ", "US"),
    ("USA", ""),
    ("", ""),
    (None, ""),
    ("12", ""),
])
def test_normalize_country_iso2(input: str | None, expected: str) -> None:
    assert normalize_country_iso2(input) == expected


@pytest.mark.parametrize("input,expected", [
    ("Sevilla", "sevilla"),
    ("CityA", "citya"),
    ("São Paulo", "s_o_paulo"),
    (" Some-District! ", "some_district"),
    ("", ""),
    (None, ""),
])
def test_slugify_district(input: str | None, expected: str) -> None:
    assert slugify_district(input) == expected


def test_cache_filename_with_district() -> None:
    assert cache_filename(country_iso2="MY", district="Example Site") == "my_example_site_business_context.json"


def test_cache_filename_country_only() -> None:
    assert cache_filename(country_iso2="MY", district=None) == "my_business_context.json"


def test_cache_key_normalizes() -> None:
    a = cache_key(country_iso2="my", district="Sevilla")
    b = cache_key(country_iso2="MY", district="sevilla")
    assert a == b == ("MY", "sevilla")


def test_all_sources_exported() -> None:
    assert set(ALL_SOURCES) == {
        "per_district",
        "country_default",
        "fresh",
        "global_default",
        "degraded",
    }


def test_stable_context_hash_is_deterministic() -> None:
    p1 = _payload(country="MY", district="Sevilla")
    p2 = _payload(country="MY", district="Sevilla")
    assert stable_context_hash(p1) == stable_context_hash(p2)
    p3 = _payload(country="MY", district="Sevilla", electricity_tariff_eur_mwh=99.9)
    assert stable_context_hash(p3) != stable_context_hash(p1)


# ---------------------------------------------------------------------------
# Cache miss → generation
# ---------------------------------------------------------------------------


def test_cache_miss_invokes_generator(tmp_path: Path) -> None:
    invocations: list[tuple[str, str | None]] = []

    def stub(*, country: str, district: str | None) -> dict[str, Any]:
        invocations.append((country, district))
        return _payload(country=country, district=district)

    svc = _service(tmp_path, country_lookup=stub)
    result = svc.lookup_or_generate(country_iso2="MY", district="Sevilla")
    assert isinstance(result, ContextLookupResult)
    assert result.source == SOURCE_FRESH
    assert result.cache_hit is False
    assert result.country_iso2 == "MY"
    assert result.district == "Sevilla"
    assert invocations == [("MY", "Sevilla")]


def test_cache_miss_writes_file(tmp_path: Path) -> None:
    svc = _service(
        tmp_path,
        country_lookup=lambda **kw: _payload(**kw),
    )
    result = svc.lookup_or_generate(country_iso2="MY", district="Example Site")
    expected_path = tmp_path / "cache" / "my_example_site_business_context.json"
    assert expected_path.exists()
    assert result.cache_path == expected_path


def test_cache_path_relative_to_repo_root(tmp_path: Path) -> None:
    """When no explicit cache_root is supplied, the service should write under
    `<repo_root>/data/04_external/synthetic_contexts/` so the documented
    artifact location is honored. The relative path must be repo-root anchored."""
    svc = CountryDistrictContextService(
        country_lookup=lambda **kw: _payload(**kw),
        repo_root=tmp_path,
    )
    result = svc.lookup_or_generate(country_iso2="MY", district="Example Site")
    assert result.cache_path_relative is not None
    assert "synthetic_contexts" in result.cache_path_relative


# ---------------------------------------------------------------------------
# Cache hit
# ---------------------------------------------------------------------------


def test_cache_hit_per_district(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    persisted = _payload(country="MY", district="Example Site")
    (cache_root / "my_example_site_business_context.json").write_text(
        json.dumps(persisted), encoding="utf-8"
    )

    invocations: list[Any] = []

    def fail_if_called(**kw):
        invocations.append(kw)
        raise AssertionError("generator must not be called on cache hit")

    svc = _service(tmp_path, country_lookup=fail_if_called)
    result = svc.lookup_or_generate(country_iso2="MY", district="Example Site")
    assert result.source == SOURCE_PER_DISTRICT
    assert result.cache_hit is True
    assert invocations == []
    assert result.context["district"] == "Example Site"


def test_cache_hit_country_default_when_no_district(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    persisted = _payload(country="MY")
    (cache_root / "my_business_context.json").write_text(
        json.dumps(persisted), encoding="utf-8"
    )

    svc = _service(tmp_path, country_lookup=lambda **kw: _payload(**kw))
    result = svc.lookup_or_generate(country_iso2="MY", district=None)
    assert result.source == SOURCE_COUNTRY_DEFAULT
    assert result.cache_hit is True


def test_district_call_does_not_fall_back_to_country_cache(tmp_path: Path) -> None:
    """G-19 acceptance criterion 1: two different sub-districts get DISTINCT
    references. A district-specific lookup must NOT fall back to the
    country-only cache — that would collapse two anchors to the same context."""
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    (cache_root / "my_business_context.json").write_text(
        json.dumps(_payload(country="MY")), encoding="utf-8"
    )

    invocations = []

    def stub(**kw):
        invocations.append(kw)
        return _payload(**kw)

    svc = _service(tmp_path, country_lookup=stub)
    result = svc.lookup_or_generate(country_iso2="MY", district="Example Site")
    # Generator MUST be invoked because the country-only cache doesn't
    # satisfy a district-specific request.
    assert invocations == [{"country": "MY", "district": "Example Site"}]
    assert result.source == SOURCE_FRESH


def test_two_districts_get_distinct_cache_paths(tmp_path: Path) -> None:
    """G-19.1: two anchored runs in different sub-districts have distinct
    `country_district_context` references."""
    svc = _service(tmp_path, country_lookup=lambda **kw: _payload(**kw))

    a = svc.lookup_or_generate(country_iso2="MY", district="Example Site")
    b = svc.lookup_or_generate(country_iso2="MY", district="Sevilla")
    assert a.cache_path != b.cache_path
    assert a.cache_path_relative != b.cache_path_relative
    # Both rows reference per-district artifacts (post-generation, the
    # next lookup hits the cache as per_district).
    assert a.source == SOURCE_FRESH
    assert b.source == SOURCE_FRESH


def test_repeat_lookup_for_same_district_uses_cache(tmp_path: Path) -> None:
    invocations = []

    def stub(**kw):
        invocations.append(kw)
        return _payload(**kw)

    svc = _service(tmp_path, country_lookup=stub)
    svc.lookup_or_generate(country_iso2="MY", district="Example Site")
    svc.lookup_or_generate(country_iso2="MY", district="Example Site")
    # Generator called once; second lookup hits in-process memo.
    assert len(invocations) == 1


# ---------------------------------------------------------------------------
# Defensive paths
# ---------------------------------------------------------------------------


def test_no_generator_returns_global_default(tmp_path: Path) -> None:
    svc = _service(tmp_path)  # no country_lookup
    result = svc.lookup_or_generate(country_iso2="MY", district="Example Site")
    assert result.source == SOURCE_GLOBAL
    assert result.context == {}


def test_disabled_service_returns_global_default(tmp_path: Path) -> None:
    svc = _service(
        tmp_path,
        country_lookup=lambda **kw: _payload(**kw),
        enabled=False,
    )
    result = svc.lookup_or_generate(country_iso2="MY", district="Example Site")
    assert result.source == SOURCE_GLOBAL


def test_invalid_country_iso2_returns_global_default(tmp_path: Path) -> None:
    svc = _service(tmp_path, country_lookup=lambda **kw: _payload(**kw))
    result = svc.lookup_or_generate(country_iso2="MYS", district="Example Site")
    assert result.source == SOURCE_GLOBAL
    assert result.country_iso2 == ""


def test_generator_failure_returns_degraded(tmp_path: Path) -> None:
    def boom(**kw):
        raise RuntimeError("LLM unavailable")

    svc = _service(tmp_path, country_lookup=boom)
    result = svc.lookup_or_generate(country_iso2="MY", district="Example Site")
    assert result.source == SOURCE_DEGRADED
    assert result.degradation is not None
    assert "LLM unavailable" in result.degradation
    assert result.context == {}


def test_generator_returning_non_dict_is_degraded(tmp_path: Path) -> None:
    svc = _service(tmp_path, country_lookup=lambda **kw: "not a dict")
    result = svc.lookup_or_generate(country_iso2="MY", district="Example Site")
    assert result.source == SOURCE_DEGRADED
    assert "expected dict" in result.degradation


def test_corrupt_cache_file_is_skipped_not_raised(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    (cache_root / "my_example_site_business_context.json").write_text(
        "not-json", encoding="utf-8"
    )

    invocations = []

    def stub(**kw):
        invocations.append(kw)
        return _payload(**kw)

    svc = _service(tmp_path, country_lookup=stub)
    result = svc.lookup_or_generate(country_iso2="MY", district="Example Site")
    # Corrupt cache → fall through to generation.
    assert result.source == SOURCE_FRESH
    assert len(invocations) == 1


# ---------------------------------------------------------------------------
# Result serialization
# ---------------------------------------------------------------------------


def test_lookup_result_to_dict_has_documented_keys(tmp_path: Path) -> None:
    svc = _service(tmp_path, country_lookup=lambda **kw: _payload(**kw))
    result = svc.lookup_or_generate(country_iso2="MY", district="Example Site")
    payload = result.to_dict()
    expected = {
        "country_iso2",
        "district",
        "cache_path",
        "cache_path_relative",
        "source",
        "context",
        "degradation",
        "cache_hit",
        "generated_at",
    }
    assert expected.issubset(payload.keys())
    assert payload["source"] in ALL_SOURCES

"""Phase 13 (G-24) — schema_version validator unit tests.

Locks the producer-floor, the documented `KNOWN_SCHEMA_VERSIONS` list,
the structured `SchemaVersionUnsupported` error, and both the throwing
and non-throwing validation paths.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-24,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §16.4.
"""
from __future__ import annotations

import pytest

from src.agentic_layer.land_intel_agent import LANDINTEL_REGISTRY_SCHEMA_VERSION
from src.agentic_layer.services.schema_version_validator import (
    KNOWN_SCHEMA_VERSIONS,
    MINIMUM_SUPPORTED_SCHEMA_VERSION,
    SchemaVersionUnsupported,
    ValidationResult,
    validate_schema_version,
    validate_schema_version_strict,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


def test_known_schema_versions_includes_producer_floor() -> None:
    """Producer-emitted version must always be a member of the consumer's
    known list — otherwise the consumer would refuse every fresh artifact."""
    assert LANDINTEL_REGISTRY_SCHEMA_VERSION in KNOWN_SCHEMA_VERSIONS


def test_minimum_supported_version_matches_phase_1_floor() -> None:
    """Phase 1 introduced `2.0.0` as the first stamped version; the
    consumer floor must not drift below it."""
    assert MINIMUM_SUPPORTED_SCHEMA_VERSION == "2.0.0"


def test_known_versions_are_unique() -> None:
    assert len(set(KNOWN_SCHEMA_VERSIONS)) == len(KNOWN_SCHEMA_VERSIONS)


def test_known_versions_are_monotonic() -> None:
    """The list is documented in reading order; tests + diffs benefit when
    that order is also semver-monotonic."""
    parsed = [tuple(int(x) for x in v.split(".")) for v in KNOWN_SCHEMA_VERSIONS]
    assert parsed == sorted(parsed)


# ---------------------------------------------------------------------------
# Non-throwing validator
# ---------------------------------------------------------------------------


def test_accepts_known_version() -> None:
    payload = {"schema_version": KNOWN_SCHEMA_VERSIONS[-1], "candidates": []}
    result = validate_schema_version(payload, source="maps_candidate_registry")
    assert isinstance(result, ValidationResult)
    assert result.accepted is True
    assert result.observed == KNOWN_SCHEMA_VERSIONS[-1]
    assert result.source == "maps_candidate_registry"


def test_accepts_missing_with_reason() -> None:
    """The non-throwing variant must NOT refuse missing schema_version —
    legacy producers emitted nothing and the read pipeline still flows."""
    result = validate_schema_version({"candidates": []}, source="legacy")
    assert result.accepted is True
    assert result.observed is None
    assert result.reason and "missing" in result.reason.lower()


def test_rejects_below_floor() -> None:
    result = validate_schema_version(
        {"schema_version": "1.9.9"}, source="maps_candidate_registry"
    )
    assert result.accepted is False
    assert result.observed == "1.9.9"
    assert result.reason and "below" in result.reason.lower()


def test_rejects_unknown_future_version() -> None:
    result = validate_schema_version(
        {"schema_version": "9.9.9"}, source="maps_candidate_registry"
    )
    assert result.accepted is False
    assert result.observed == "9.9.9"
    assert result.reason and "not in known_schema_versions" in result.reason.lower()


def test_rejects_malformed_version_value() -> None:
    """A non-semver string is treated as unknown — the consumer doesn't
    know whether it's compatible so it must refuse."""
    result = validate_schema_version(
        {"schema_version": "not-a-version"}, source="maps_candidate_registry"
    )
    assert result.accepted is False


def test_extracts_int_schema_version() -> None:
    """Defensive — older producers occasionally stamped an int. The
    extractor must coerce to string so the validator can compare."""
    result = validate_schema_version(
        {"schema_version": 2}, source="maps_candidate_registry"
    )
    # "2" doesn't parse as semver; rejected.
    assert result.accepted is False


def test_to_dict_shape() -> None:
    result = validate_schema_version(
        {"schema_version": KNOWN_SCHEMA_VERSIONS[0]}, source="x"
    )
    payload = result.to_dict()
    assert {"accepted", "observed", "source", "known_versions"}.issubset(payload.keys())


# ---------------------------------------------------------------------------
# Throwing validator
# ---------------------------------------------------------------------------


def test_strict_accepts_known_version() -> None:
    payload = {"schema_version": KNOWN_SCHEMA_VERSIONS[-1]}
    result = validate_schema_version_strict(payload, source="x")
    assert result.accepted is True


def test_strict_raises_on_missing() -> None:
    """Strict variant enforces G-24 acceptance criterion 1 on the
    consumer side: every artifact MUST stamp `schema_version`."""
    with pytest.raises(SchemaVersionUnsupported) as exc_info:
        validate_schema_version_strict({}, source="maps_candidate_registry")
    assert exc_info.value.observed is None
    assert exc_info.value.source == "maps_candidate_registry"
    assert "missing" in exc_info.value.reason.lower()


def test_strict_raises_on_below_floor() -> None:
    with pytest.raises(SchemaVersionUnsupported) as exc_info:
        validate_schema_version_strict(
            {"schema_version": "1.0.0"}, source="maps_candidate_registry"
        )
    assert exc_info.value.observed == "1.0.0"
    assert "below" in exc_info.value.reason.lower()


def test_strict_raises_on_unknown_future() -> None:
    with pytest.raises(SchemaVersionUnsupported) as exc_info:
        validate_schema_version_strict(
            {"schema_version": "9.9.9"}, source="maps_candidate_registry"
        )
    assert exc_info.value.observed == "9.9.9"


def test_exception_to_dict_has_documented_keys() -> None:
    """The structured error must serialize to a dict with the documented
    G-24 fields so MCP tools can return it on the wire without further
    transformation."""
    try:
        validate_schema_version_strict({"schema_version": "9.9.9"}, source="x")
    except SchemaVersionUnsupported as exc:
        payload = exc.to_dict()
        for key in (
            "error",
            "source",
            "observed",
            "reason",
            "known_versions",
            "doc_reference",
        ):
            assert key in payload
        assert payload["error"] == "SCHEMA_VERSION_UNSUPPORTED"
        assert payload["doc_reference"].endswith("§15")
    else:
        pytest.fail("strict validator did not raise on unknown version")


# ---------------------------------------------------------------------------
# Defensive paths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("payload", [None, "string", 42, ["list"], 3.14])
def test_non_dict_payload_treated_as_missing(payload) -> None:
    result = validate_schema_version(payload, source="x")
    assert result.accepted is True
    assert result.observed is None


def test_strict_non_dict_payload_raises_missing() -> None:
    with pytest.raises(SchemaVersionUnsupported):
        validate_schema_version_strict("not a dict", source="x")


def test_whitespace_only_version_treated_as_missing() -> None:
    result = validate_schema_version(
        {"schema_version": "   "}, source="x"
    )
    # Whitespace-only is normalized to None and accepted by the
    # non-throwing variant. The strict variant rejects.
    assert result.accepted is True
    with pytest.raises(SchemaVersionUnsupported):
        validate_schema_version_strict({"schema_version": "   "}, source="x")

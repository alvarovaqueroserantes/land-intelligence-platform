"""Phase 13 (G-24) — consumer-side schema_version validation.

Producer side landed in Phase 1 (every registry now stamps a
`schema_version` field). Phase 13 is the *consumer* contract: every
read-side reader (MCP tools, FastAPI dashboard loader, frontend
transformer, MCP `read_artifact` paths) must reject artifacts whose
`schema_version` is unknown to the running tool with an explicit
structured error.

This module owns:

  • `KNOWN_SCHEMA_VERSIONS` — the immutable list of versions this build
    of the consumer recognizes. Producers may stamp newer versions; the
    consumer must refuse them rather than silently mis-parse fields it
    doesn't understand. Adding a row to §15 of docs/architecture/registry-schema-changelog.md and
    bumping `LANDINTEL_REGISTRY_SCHEMA_VERSION` go hand-in-hand with
    extending this list.
  • `MINIMUM_SUPPORTED_SCHEMA_VERSION` — the floor below which the
    consumer refuses to read; protects against a downgraded producer
    that doesn't emit the documented blocks at all (Phase 0 / Phase 1
    pre-bump artifacts).
  • `SchemaVersionUnsupported` exception — the structured error that
    every refusal raises. Carries the offending version, the documented
    list, and a hint pointing at §15 of docs/architecture/registry-schema-changelog.md.
  • `validate_schema_version(payload, *, source)` — pure function. The
    `source` kwarg names the artifact (e.g. `"maps_candidate_registry"`)
    so the error tells operators which file refused to load.
  • `validate_schema_version_strict(payload, *, source)` — variant that
    *also* refuses missing `schema_version` (i.e. enforces G-24
    acceptance criterion 1 on the consumer side, not just the producer).

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-24,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §16.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# ---------------------------------------------------------------------------
# Known versions — extend in lockstep with the producer (Phase 1 onwards)
# ---------------------------------------------------------------------------

# Every version stamped by `LANDINTEL_REGISTRY_SCHEMA_VERSION` from Phase 1
# through the current head. The consumer accepts only members of this list
# (plus future versions documented as backwards-compatible by §15 of
# docs/architecture/registry-schema-changelog.md; G-24 requires that Phase-13 consumers refuse anything
# outside).
KNOWN_SCHEMA_VERSIONS: tuple[str, ...] = (
    "2.0.0",  # Phase 1 — location_identity + schema_version + counts.completeness_gate_rejected
    "2.0.1",  # Phase 2 — rag_status + rag_citations
    "2.0.2",  # Phase 3 — provenance_bundle + priority_score + dedup_clusters
    "2.0.3",  # Phase 4 — sweep_tiers + progressive sweep telemetry
    "2.1.0",  # Phase 6 — landintel_health + qualification_warning + critique_was_revised
    "2.1.1",  # Phase 7 — kg_links + kg_telemetry + KG cross-run accumulation
    "2.1.2",  # Phase 9 — streaming_artifact + streaming sidecar
    "2.2.0",  # Phase 11 — discovery_plan.country_district_context
    "3.0.0",  # Phase 14 — verification block on top-N candidates + verification_telemetry
)


# Floor below which we hard-refuse. Pre-Phase-1 producers didn't stamp
# `schema_version` at all, and their on-disk shape is missing every block
# the consumer now depends on. The floor is exposed so tests can lock the
# value without re-importing private state.
MINIMUM_SUPPORTED_SCHEMA_VERSION: str = "2.0.0"


# ---------------------------------------------------------------------------
# Structured error
# ---------------------------------------------------------------------------


class SchemaVersionUnsupported(Exception):
    """Raised when a consumer reads an artifact whose `schema_version` is
    unknown to the running build.

    Carries the offending version, the documented `KNOWN_SCHEMA_VERSIONS`
    list, the artifact name (from the caller's `source` kwarg), and a
    pointer to §15 of docs/architecture/registry-schema-changelog.md so the on-call engineer sees
    *exactly* what to do.
    """

    def __init__(
        self,
        *,
        observed: str | None,
        source: str,
        reason: str,
    ) -> None:
        self.observed = observed
        self.source = source
        self.reason = reason
        self.known_versions = list(KNOWN_SCHEMA_VERSIONS)
        message = (
            f"{source}: schema_version={observed!r} is not supported by this "
            f"build. {reason} Known versions: {self.known_versions}. "
            f"See docs/architecture/registry-schema-changelog.md §15."
        )
        super().__init__(message)

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": "SCHEMA_VERSION_UNSUPPORTED",
            "source": self.source,
            "observed": self.observed,
            "reason": self.reason,
            "known_versions": list(self.known_versions),
            "doc_reference": (
                "docs/architecture/registry-schema-changelog.md §15"
            ),
        }


# ---------------------------------------------------------------------------
# Validation surface
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of a non-throwing validation call.

    `accepted=True` → the payload is safe to consume.
    `accepted=False` → the caller should refuse to render / further-process.

    The dataclass exists so non-throwing call sites (e.g. the Phase-9
    SSE poller) can branch without exception handling, while throwing
    call sites (e.g. MCP tools) still get the structured error.
    """

    accepted: bool
    observed: str | None
    source: str
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "observed": self.observed,
            "source": self.source,
            "reason": self.reason,
            "known_versions": list(KNOWN_SCHEMA_VERSIONS),
        }


def _extract_schema_version(payload: Any) -> str | None:
    if not isinstance(payload, dict):
        return None
    raw = payload.get("schema_version")
    if raw is None:
        return None
    if isinstance(raw, str):
        value = raw.strip()
        return value or None
    # Defensive — some legacy producers emitted ints; normalize.
    return str(raw).strip() or None


def _parse_semver(value: str) -> tuple[int, int, int] | None:
    parts = value.split(".")
    if len(parts) != 3:
        return None
    try:
        return tuple(int(p) for p in parts)  # type: ignore[return-value]
    except ValueError:
        return None


def _is_version_known(observed: str) -> bool:
    return observed in KNOWN_SCHEMA_VERSIONS


def _is_version_below_floor(observed: str) -> bool:
    parsed = _parse_semver(observed)
    floor = _parse_semver(MINIMUM_SUPPORTED_SCHEMA_VERSION)
    if parsed is None or floor is None:
        return False
    return parsed < floor


def validate_schema_version(
    payload: Any,
    *,
    source: str,
) -> ValidationResult:
    """Non-throwing variant. Missing `schema_version` is *accepted* with a
    `reason` set so degraded producers (Phase 0, pre-Phase-1 fixtures)
    still flow through the read pipeline without rendering nothing — the
    documented G-24 acceptance criterion 1 is enforced by the throwing
    variant `validate_schema_version_strict`."""
    observed = _extract_schema_version(payload)
    if observed is None:
        return ValidationResult(
            accepted=True,
            observed=None,
            source=source,
            reason="schema_version missing — treating as legacy producer; "
            "downstream consumers may refuse if blocks are missing.",
        )
    if _is_version_below_floor(observed):
        return ValidationResult(
            accepted=False,
            observed=observed,
            source=source,
            reason=(
                f"observed version {observed} is below the documented floor "
                f"{MINIMUM_SUPPORTED_SCHEMA_VERSION}; producer is too old."
            ),
        )
    if not _is_version_known(observed):
        return ValidationResult(
            accepted=False,
            observed=observed,
            source=source,
            reason=(
                f"observed version {observed} is not in KNOWN_SCHEMA_VERSIONS; "
                f"the consumer build does not understand the new shape."
            ),
        )
    return ValidationResult(accepted=True, observed=observed, source=source)


def validate_schema_version_strict(
    payload: Any,
    *,
    source: str,
) -> ValidationResult:
    """Throwing variant. Refuses missing `schema_version` *and* unknown
    versions. Used by MCP tools whose responses must reflect the exact
    G-24 contract: the producer is required to stamp the field, and any
    deviation is structurally surfaced."""
    observed = _extract_schema_version(payload)
    if observed is None:
        raise SchemaVersionUnsupported(
            observed=None,
            source=source,
            reason="payload is missing the required `schema_version` field.",
        )
    if _is_version_below_floor(observed):
        raise SchemaVersionUnsupported(
            observed=observed,
            source=source,
            reason=(
                f"observed version {observed} is below the documented floor "
                f"{MINIMUM_SUPPORTED_SCHEMA_VERSION}; producer is too old."
            ),
        )
    if not _is_version_known(observed):
        raise SchemaVersionUnsupported(
            observed=observed,
            source=source,
            reason=(
                f"observed version {observed} is not in KNOWN_SCHEMA_VERSIONS; "
                f"the consumer build does not understand the new shape."
            ),
        )
    return ValidationResult(accepted=True, observed=observed, source=source)


__all__ = (
    "KNOWN_SCHEMA_VERSIONS",
    "MINIMUM_SUPPORTED_SCHEMA_VERSION",
    "SchemaVersionUnsupported",
    "ValidationResult",
    "validate_schema_version",
    "validate_schema_version_strict",
)

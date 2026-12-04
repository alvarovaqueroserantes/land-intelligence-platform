"""Approval Gate — explicit checkpoint between Phase 0 and Phase 1.

In the new workflow architecture every candidate that reaches the
optimizer must have been *explicitly* accepted by either a human
operator or an audit-trail manifest. The gate is the place where this
decision is materialised into the canonical
``04_agentic/approved_candidate_registry.json`` that
:class:`src.spatial_metric.poi_registry.PoiRegistryBuilder` consumes.

Four modes are supported (D1 / D2 / D3 of the implementation plan):

  * ``AUTO_APPROVE_ALL`` — every candidate is marked approved. Used by
    batch demos, dev runs, and CI. Default for CLI invocations because
    it preserves current ergonomics; explicit modes are still available
    via flags.

  * ``MANIFEST`` — a pre-curated JSON manifest of
    ``{"approved_ids": [...], "rejected_ids": [...]}`` is applied to
    the source registry. Unknown candidate IDs default to
    ``pending_review`` and are *not* promoted. This mode is meant for
    reproducible audit runs where the approvals are version-controlled.

  * ``INTERACTIVE_CLI`` — renders candidates as a table in stdout and
    prompts ``y/n/skip`` per candidate. Writes a manifest as a
    by-product so the run can be re-played non-interactively.

  * ``API_CALLBACK`` — blocks the workflow (with a configurable
    timeout) until the cockpit calls ``PUT /api/v1/runs/{run_ref}
    /candidates/finalize``. Polls a sentinel file written by the
    existing :func:`src.api.service.update_candidate_reviews` flow.

The output registry schema is intentionally a *subset* of the source
registry: every candidate retains all upstream fields plus
``approval_state`` and ``promote_to_optimizer``. Existing consumers
(``PoiRegistryBuilder._merge_approved_maps_candidates``) read these
exact fields today, so this gate is drop-in compatible.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable

from src.config.logger import get_logger
from src.config.runtime import RunContext

logger = get_logger("ApprovalGate")


class ApprovalGateError(RuntimeError):
    """Raised when the gate cannot satisfy the spec (e.g. minimum threshold not met)."""


class ApprovalGateTimeout(ApprovalGateError):
    """Raised when an ``API_CALLBACK`` gate exceeded its timeout."""


class ApprovalMode(str, Enum):
    AUTO_APPROVE_ALL = "auto_approve_all"
    MANIFEST = "manifest"
    INTERACTIVE_CLI = "interactive_cli"
    API_CALLBACK = "api_callback"


@dataclass(frozen=True)
class ApprovalSpec:
    mode: ApprovalMode = ApprovalMode.AUTO_APPROVE_ALL
    manifest_path: Path | None = None
    callback_timeout_seconds: int = 1800
    callback_poll_interval_seconds: float = 2.0
    minimum_approved: int = 1
    promote_to_optimizer_default: bool = True
    # When True and the source registry was emitted by a Phase 0 run
    # with ``cognitive_failure: True``, the gate refuses to approve
    # anything (short-circuits to a clear error). This is the safer
    # default: a degraded LLM stack should never silently produce a
    # green-lit set of candidates.
    refuse_on_cognitive_failure: bool = True

    # ── W5 — Stratified per-category quotas ──────────────────────────────
    # Per-category caps applied during candidate selection. When empty,
    # behaviour is byte-identical to today (no stratification). When
    # populated, the gate buckets candidates by ``optimizer_category``
    # (falling back to ``category``) and accepts up to ``quotas[cat]`` per
    # bucket, ordered by ``priority_score`` descending.
    per_category_quotas: dict[str, int] = field(default_factory=dict)
    # Hard ceiling on the total approved set, applied AFTER per-category
    # quotas. ``None`` means "no global cap beyond what quotas sum to".
    global_safety_ceiling: int | None = None
    # Strategy when one bucket fills before others:
    #   strict       — never exceed per-category quota even if global ceiling has room
    #   fill_down    — once a bucket is full, redistribute its remaining slots to
    #                  the next-priority bucket until ceiling is reached (default)
    #   proportional — re-scale all quotas to match the global ceiling
    quota_strategy: str = "fill_down"
    # The anchor candidate (matched by ``candidate_id`` or ``source_id``)
    # is approved unconditionally — it cannot be pruned by quota.
    anchor_poi_id: str | None = None
    anchor_poi_id_bypass: bool = True

    @classmethod
    def auto_approve_all(
        cls,
        *,
        minimum_approved: int = 1,
        per_category_quotas: dict[str, int] | None = None,
        global_safety_ceiling: int | None = None,
        quota_strategy: str = "fill_down",
        anchor_poi_id: str | None = None,
    ) -> "ApprovalSpec":
        return cls(
            mode=ApprovalMode.AUTO_APPROVE_ALL,
            minimum_approved=minimum_approved,
            per_category_quotas=dict(per_category_quotas or {}),
            global_safety_ceiling=global_safety_ceiling,
            quota_strategy=quota_strategy,
            anchor_poi_id=anchor_poi_id,
        )

    @classmethod
    def from_manifest(cls, manifest_path: Path, *, minimum_approved: int = 1) -> "ApprovalSpec":
        return cls(mode=ApprovalMode.MANIFEST, manifest_path=Path(manifest_path), minimum_approved=minimum_approved)

    @classmethod
    def interactive(cls, *, minimum_approved: int = 1) -> "ApprovalSpec":
        return cls(mode=ApprovalMode.INTERACTIVE_CLI, minimum_approved=minimum_approved)

    @classmethod
    def api_callback(
        cls,
        *,
        timeout_seconds: int = 1800,
        poll_interval_seconds: float = 2.0,
        minimum_approved: int = 1,
    ) -> "ApprovalSpec":
        return cls(
            mode=ApprovalMode.API_CALLBACK,
            callback_timeout_seconds=int(timeout_seconds),
            callback_poll_interval_seconds=float(poll_interval_seconds),
            minimum_approved=minimum_approved,
        )


@dataclass
class ApprovalResult:
    approved_registry_path: Path
    source_registry_path: Path
    mode: ApprovalMode
    approved_count: int = 0
    rejected_count: int = 0
    needs_review_count: int = 0
    pending_review_count: int = 0
    unknown_ids_in_manifest: list[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0

    def to_summary(self) -> dict[str, Any]:
        return {
            "approved_registry_path": str(self.approved_registry_path),
            "source_registry_path": str(self.source_registry_path),
            "mode": self.mode.value,
            "approved_count": int(self.approved_count),
            "rejected_count": int(self.rejected_count),
            "needs_review_count": int(self.needs_review_count),
            "pending_review_count": int(self.pending_review_count),
            "unknown_ids_in_manifest": list(self.unknown_ids_in_manifest),
            "elapsed_seconds": float(round(self.elapsed_seconds, 3)),
        }


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ApprovalGateError(f"Source registry not found at {path}") from exc
    except json.JSONDecodeError as exc:
        raise ApprovalGateError(f"Source registry at {path} is not valid JSON: {exc}") from exc


def _candidate_id(candidate: dict[str, Any]) -> str:
    """Resolve the stable ID we use for approval bookkeeping.

    LandIntel writes ``candidate_id`` consistently but older registry
    versions used ``source_id`` or ``id``. We accept any of them and
    fall back to a deterministic hash of name+lat+lon for very old
    payloads — that way the manifest path keeps working across
    schema bumps.
    """
    for key in ("candidate_id", "source_id", "id"):
        value = str(candidate.get(key, "")).strip()
        if value:
            return value
    import hashlib

    raw = "|".join(
        str(candidate.get(key, ""))
        for key in ("company_name", "name", "lat", "lon")
    )
    return "synthetic:" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


class ApprovalGate:
    """Materialises the curated registry consumed by Phase 1."""

    APPROVED_REGISTRY_FILENAME = "approved_candidate_registry.json"

    def __init__(self, run_context: RunContext, source_registry: Path, *, telemetry: Any | None = None):
        self.run_context = run_context
        self.source_registry = Path(source_registry)
        self.approved_registry_path = (
            run_context.run_dir / "04_agentic" / self.APPROVED_REGISTRY_FILENAME
        )
        self.approved_registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.telemetry = telemetry

    # ── Public entry point ────────────────────────────────────────────────

    def apply(self, spec: ApprovalSpec) -> ApprovalResult:
        t_start = time.time()
        source = _read_json(self.source_registry)
        candidates = source.get("candidates", [])
        if not isinstance(candidates, list):
            raise ApprovalGateError(
                f"Source registry at {self.source_registry} has a malformed `candidates` field."
            )

        # Safety: never approve anything if Phase 0 reported a failure.
        if spec.refuse_on_cognitive_failure and bool(source.get("cognitive_failure", False)):
            raise ApprovalGateError(
                "ApprovalGate refuses to approve candidates because Phase 0 "
                "reported cognitive_failure=True (LLM provider stack degraded). "
                "Investigate logs/landintel.log, fix the credentials or "
                "model IDs, and re-run Phase 0 before re-applying the gate. "
                "Set ApprovalSpec.refuse_on_cognitive_failure=False to "
                "override (NOT recommended)."
            )

        if self.telemetry is not None:
            self.telemetry.emit(
                "gate.approval_required",
                {
                    "mode": spec.mode.value,
                    "candidate_count": len(candidates),
                    "minimum_approved": spec.minimum_approved,
                },
            )

        # E3 — Human-in-the-Loop: flag high-value/high-risk candidates for review
        # even in auto-approve mode. Candidates flagged for review are NOT rejected;
        # they are approved but marked with `needs_review: true` so the operator
        # can manually verify them in the cockpit.
        hirl_flagged = 0
        for c in candidates:
            gdv = float(c.get("gdv", 0) or 0)
            confidence = float(c.get("confidence_score", 1.0) or 1.0)
            cross_border = (
                c.get("country_iso2", "") != source.get("country_iso2", "")
                and c.get("country_iso2")
            )
            # Flag conditions:
            #   1. High-value parcel ($1M+ GDV equivalent)
            #   2. Low-confidence LLM extraction
            #   3. Cross-border country mismatch
            if gdv > 1_000_000 or confidence < 0.3 or cross_border:
                c["needs_review"] = True
                c.setdefault("review_reasons", [])
                if gdv > 1_000_000:
                    c["review_reasons"].append(f"high_value_gdv={gdv:,.0f}")
                if confidence < 0.3:
                    c["review_reasons"].append(f"low_confidence={confidence:.2f}")
                if cross_border:
                    c["review_reasons"].append(
                        f"cross_border:{c.get('country_iso2','?')}!={source.get('country_iso2','?')}"
                    )
                hirl_flagged += 1
        if hirl_flagged > 0:
            logger.info(
                "ApprovalGate HITL: flagged %d candidates for human review "
                "(high-value / low-confidence / cross-border).", hirl_flagged
            )

        # Dispatch to the correct strategy.
        if spec.mode == ApprovalMode.AUTO_APPROVE_ALL:
            result = self._auto_approve_all(source, candidates, spec)
        elif spec.mode == ApprovalMode.MANIFEST:
            result = self._apply_manifest(source, candidates, spec)
        elif spec.mode == ApprovalMode.INTERACTIVE_CLI:
            result = self._interactive(source, candidates, spec)
        elif spec.mode == ApprovalMode.API_CALLBACK:
            result = self._wait_for_callback(source, candidates, spec)
        else:
            raise ApprovalGateError(f"Unsupported ApprovalMode: {spec.mode}")  # pragma: no cover

        result.elapsed_seconds = time.time() - t_start

        if result.approved_count < spec.minimum_approved:
            raise ApprovalGateError(
                f"ApprovalGate produced {result.approved_count} approved "
                f"candidates but the spec requires at least "
                f"{spec.minimum_approved}. Inspect "
                f"{self.approved_registry_path} or re-run discovery with a "
                "wider radius / polyglot enabled."
            )

        if self.telemetry is not None:
            self.telemetry.emit("gate.approval_received", result.to_summary())

        logger.info(
            "Approval Gate (%s): approved=%d rejected=%d needs_review=%d pending=%d (elapsed=%.2fs).",
            spec.mode.value,
            result.approved_count,
            result.rejected_count,
            result.needs_review_count,
            result.pending_review_count,
            result.elapsed_seconds,
        )
        return result

    # ── Mode 1 · auto-approve everything ──────────────────────────────────

    def _auto_approve_all(
        self,
        source: dict[str, Any],
        candidates: list[dict[str, Any]],
        spec: ApprovalSpec,
    ) -> ApprovalResult:
        # Backwards-compat fast path: no quotas and no ceiling → behave exactly
        # as the historical "approve everything" implementation.
        if not spec.per_category_quotas and spec.global_safety_ceiling is None:
            approved: list[dict[str, Any]] = []
            for candidate in candidates:
                if not isinstance(candidate, dict):
                    continue
                approved.append({
                    **candidate,
                    "approval_state": "approved",
                    "promote_to_optimizer": bool(spec.promote_to_optimizer_default),
                })
            self._write_approved_registry(source, approved, mode=spec.mode)
            return ApprovalResult(
                approved_registry_path=self.approved_registry_path,
                source_registry_path=self.source_registry,
                mode=spec.mode,
                approved_count=len(approved),
            )

        # Stratified path (W5).
        return self._auto_approve_stratified(source, candidates, spec)

    def _auto_approve_stratified(
        self,
        source: dict[str, Any],
        candidates: list[dict[str, Any]],
        spec: ApprovalSpec,
    ) -> ApprovalResult:
        """Bucket candidates by ``optimizer_category`` and apply per-category quotas.

        Resolution order:
          1. Anchor candidate (matched by ``candidate_id`` / ``source_id``) is
             always approved when ``spec.anchor_poi_id_bypass`` is true.
          2. Within each bucket, candidates are sorted by ``priority_score`` desc
             and the top ``quotas[cat]`` are admitted.
          3. ``global_safety_ceiling`` truncates the accepted total.
          4. ``quota_strategy`` controls behaviour when a bucket has unfilled
             slots:
                strict       — leave them empty
                fill_down    — give them to the highest-priority unfilled buckets
                proportional — pre-scale quotas to fit the ceiling
        """
        anchor_id = (spec.anchor_poi_id or "").strip() if spec.anchor_poi_id_bypass else ""

        # --- Step 1: bucket by category, preserving priority_score order
        buckets: dict[str, list[dict[str, Any]]] = {}
        anchor_candidate: dict[str, Any] | None = None
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            cid = _candidate_id(candidate)
            if anchor_id and cid == anchor_id:
                anchor_candidate = candidate
                continue
            cat = str(
                candidate.get("optimizer_category")
                or candidate.get("category")
                or "unknown"
            ).strip().lower() or "unknown"
            buckets.setdefault(cat, []).append(candidate)
        for cat, items in buckets.items():
            items.sort(
                key=lambda c: float(c.get("priority_score") or 0.0),
                reverse=True,
            )

        quotas = dict(spec.per_category_quotas or {})
        ceiling = spec.global_safety_ceiling

        # If no per-category quotas were supplied but a ceiling exists, treat the
        # ceiling as "approve up to N total, top priority globally".
        if not quotas and ceiling is not None:
            flat = [c for items in buckets.values() for c in items]
            flat.sort(key=lambda c: float(c.get("priority_score") or 0.0), reverse=True)
            keep = flat[: max(0, int(ceiling))]
            approved = self._emit_approved(anchor_candidate, keep, spec)
            self._write_approved_registry(source, approved, mode=spec.mode)
            return ApprovalResult(
                approved_registry_path=self.approved_registry_path,
                source_registry_path=self.source_registry,
                mode=spec.mode,
                approved_count=len(approved),
            )

        # Proportional rescale (optional)
        if spec.quota_strategy == "proportional" and ceiling is not None and quotas:
            total_quota = sum(int(v) for v in quotas.values())
            if total_quota > ceiling and total_quota > 0:
                quotas = {
                    cat: max(1, int(round(int(v) * ceiling / total_quota)))
                    for cat, v in quotas.items()
                }

        # --- Step 2: take top-N per bucket
        kept: list[dict[str, Any]] = []
        leftover_buckets: list[str] = []
        for cat, items in buckets.items():
            cap = int(quotas.get(cat, 0))
            if cap <= 0:
                continue
            kept.extend(items[:cap])
            if len(items) < cap:
                leftover_buckets.append(cat)

        # --- Step 3: fill_down — redistribute unused slots
        if spec.quota_strategy == "fill_down" and ceiling is not None and len(kept) < ceiling:
            already = {_candidate_id(c) for c in kept}
            shortfall = ceiling - len(kept)
            remaining = [
                c
                for items in buckets.values()
                for c in items
                if _candidate_id(c) not in already
            ]
            remaining.sort(key=lambda c: float(c.get("priority_score") or 0.0), reverse=True)
            kept.extend(remaining[: max(0, shortfall)])

        # --- Step 4: global ceiling truncation
        if ceiling is not None and len(kept) > ceiling:
            kept.sort(key=lambda c: float(c.get("priority_score") or 0.0), reverse=True)
            kept = kept[:ceiling]

        approved = self._emit_approved(anchor_candidate, kept, spec)
        # Stamp candidates that did NOT make the cut as "rejected" so the
        # downstream registry is a complete decision record.
        approved_ids = {_candidate_id(c) for c in approved}
        for items in buckets.values():
            for c in items:
                if _candidate_id(c) in approved_ids:
                    continue
                approved.append({
                    **c,
                    "approval_state": "rejected",
                    "promote_to_optimizer": False,
                    "rejection_reason": "quota_exceeded",
                })

        self._write_approved_registry(source, approved, mode=spec.mode)
        rejected_count = sum(1 for c in approved if c.get("approval_state") == "rejected")
        approved_count = sum(1 for c in approved if c.get("approval_state") == "approved")
        return ApprovalResult(
            approved_registry_path=self.approved_registry_path,
            source_registry_path=self.source_registry,
            mode=spec.mode,
            approved_count=approved_count,
            rejected_count=rejected_count,
        )

    @staticmethod
    def _emit_approved(
        anchor_candidate: dict[str, Any] | None,
        kept: list[dict[str, Any]],
        spec: ApprovalSpec,
    ) -> list[dict[str, Any]]:
        approved: list[dict[str, Any]] = []
        if anchor_candidate is not None:
            approved.append({
                **anchor_candidate,
                "approval_state": "approved",
                "promote_to_optimizer": True,
                "is_anchor": True,
            })
        for c in kept:
            approved.append({
                **c,
                "approval_state": "approved",
                "promote_to_optimizer": bool(spec.promote_to_optimizer_default),
            })
        return approved

    # ── Mode 2 · manifest ─────────────────────────────────────────────────

    def _apply_manifest(
        self,
        source: dict[str, Any],
        candidates: list[dict[str, Any]],
        spec: ApprovalSpec,
    ) -> ApprovalResult:
        if spec.manifest_path is None:
            raise ApprovalGateError("ApprovalMode.MANIFEST requires manifest_path.")
        if not spec.manifest_path.exists():
            raise ApprovalGateError(f"Manifest not found at {spec.manifest_path}")
        manifest = _read_json(spec.manifest_path)

        approved_ids = {str(x) for x in manifest.get("approved_ids", []) if str(x).strip()}
        rejected_ids = {str(x) for x in manifest.get("rejected_ids", []) if str(x).strip()}
        needs_review_ids = {str(x) for x in manifest.get("needs_review_ids", []) if str(x).strip()}

        ids_seen_in_source: set[str] = set()
        next_candidates: list[dict[str, Any]] = []
        approved_count = rejected_count = needs_review_count = pending_count = 0

        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            cid = _candidate_id(candidate)
            ids_seen_in_source.add(cid)
            if cid in approved_ids:
                state = "approved"
                promote = True
                approved_count += 1
            elif cid in rejected_ids:
                state = "rejected"
                promote = False
                rejected_count += 1
            elif cid in needs_review_ids:
                state = "needs_review"
                promote = False
                needs_review_count += 1
            else:
                state = "pending_review"
                promote = False
                pending_count += 1
            next_candidates.append({**candidate, "approval_state": state, "promote_to_optimizer": promote})

        unknown_ids = sorted((approved_ids | rejected_ids | needs_review_ids) - ids_seen_in_source)
        if unknown_ids:
            logger.warning(
                "Approval manifest references %d candidate IDs not present in the source registry "
                "(they will be ignored): %s",
                len(unknown_ids),
                unknown_ids[:5],
            )

        self._write_approved_registry(source, next_candidates, mode=spec.mode)
        return ApprovalResult(
            approved_registry_path=self.approved_registry_path,
            source_registry_path=self.source_registry,
            mode=spec.mode,
            approved_count=approved_count,
            rejected_count=rejected_count,
            needs_review_count=needs_review_count,
            pending_review_count=pending_count,
            unknown_ids_in_manifest=unknown_ids,
        )

    # ── Mode 3 · interactive CLI ──────────────────────────────────────────

    def _interactive(
        self,
        source: dict[str, Any],
        candidates: list[dict[str, Any]],
        spec: ApprovalSpec,
    ) -> ApprovalResult:
        # Note: this mode is meant for developer-driven runs without
        # the cockpit. It writes a manifest as a side-effect so the
        # decisions are reproducible.
        approved_ids: list[str] = []
        rejected_ids: list[str] = []
        next_candidates: list[dict[str, Any]] = []
        approved_count = rejected_count = pending_count = 0

        print(
            f"\nInteractive approval — {len(candidates)} candidates to review "
            f"(y=approve, n=reject, s=skip / pending_review).",
            file=sys.stderr,
        )
        for idx, candidate in enumerate(candidates, start=1):
            if not isinstance(candidate, dict):
                continue
            cid = _candidate_id(candidate)
            label = candidate.get("company_name") or candidate.get("name") or cid
            category = candidate.get("optimizer_category") or candidate.get("category") or "?"
            lat = candidate.get("lat")
            lon = candidate.get("lon")
            print(
                f"\n[{idx}/{len(candidates)}] id={cid} | category={category} | "
                f"name={label} | coords=({lat},{lon})",
                file=sys.stderr,
            )
            try:
                choice = input("  approve? [y/n/s] ").strip().lower()
            except EOFError:
                # No tty — fall through to pending_review.
                choice = "s"
            if choice in {"y", "yes", "a"}:
                state = "approved"
                promote = True
                approved_ids.append(cid)
                approved_count += 1
            elif choice in {"n", "no", "r"}:
                state = "rejected"
                promote = False
                rejected_ids.append(cid)
                rejected_count += 1
            else:
                state = "pending_review"
                promote = False
                pending_count += 1
            next_candidates.append({**candidate, "approval_state": state, "promote_to_optimizer": promote})

        # Write the manifest by-product so the same decisions can be replayed.
        manifest_path = self.run_context.run_dir / "04_agentic" / "interactive_approval_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {"approved_ids": approved_ids, "rejected_ids": rejected_ids},
                indent=2,
            ),
            encoding="utf-8",
        )
        logger.info("Interactive approval manifest persisted at %s", manifest_path)

        self._write_approved_registry(source, next_candidates, mode=spec.mode)
        return ApprovalResult(
            approved_registry_path=self.approved_registry_path,
            source_registry_path=self.source_registry,
            mode=spec.mode,
            approved_count=approved_count,
            rejected_count=rejected_count,
            pending_review_count=pending_count,
        )

    # ── Mode 4 · API callback (blocking with timeout) ─────────────────────

    def _wait_for_callback(
        self,
        source: dict[str, Any],
        candidates: list[dict[str, Any]],
        spec: ApprovalSpec,
    ) -> ApprovalResult:
        """Block until the cockpit signals the run is finalised.

        The signalling mechanism is the existing
        :func:`src.api.service.update_candidate_reviews` endpoint, which
        already mutates the source registry in-place. We poll the file
        for a ``status: 'review_complete'`` marker and re-read the
        candidates from the latest version on every tick.
        """
        deadline = time.time() + spec.callback_timeout_seconds
        finalize_marker = self.run_context.run_dir / "04_agentic" / "approval_finalized.json"
        last_mtime = self.source_registry.stat().st_mtime if self.source_registry.exists() else 0.0

        while time.time() < deadline:
            if finalize_marker.exists():
                logger.info("Approval finalize marker received at %s", finalize_marker)
                break
            if self.source_registry.exists():
                mtime = self.source_registry.stat().st_mtime
                if mtime > last_mtime:
                    last_mtime = mtime
                    refreshed = _read_json(self.source_registry)
                    if str(refreshed.get("status", "")).lower() == "review_complete":
                        break
            time.sleep(spec.callback_poll_interval_seconds)
        else:
            raise ApprovalGateTimeout(
                "ApprovalMode.API_CALLBACK timed out after "
                f"{spec.callback_timeout_seconds}s without receiving a finalize signal. "
                f"The run is marked awaiting_approval_expired; resume by calling "
                f"PUT /api/v1/runs/{self.run_context.run_ref}/candidates/finalize."
            )

        # Re-read the latest version of the candidates and curate.
        refreshed = _read_json(self.source_registry)
        refreshed_candidates = refreshed.get("candidates", [])
        approved_count = rejected_count = needs_review_count = pending_count = 0
        next_candidates: list[dict[str, Any]] = []
        for candidate in refreshed_candidates:
            if not isinstance(candidate, dict):
                continue
            state = str(candidate.get("approval_state", "pending_review")).lower()
            promote = bool(candidate.get("promote_to_optimizer", state == "approved"))
            next_candidates.append({**candidate, "approval_state": state, "promote_to_optimizer": promote})
            if state == "approved":
                approved_count += 1
            elif state == "rejected":
                rejected_count += 1
            elif state == "needs_review":
                needs_review_count += 1
            else:
                pending_count += 1

        self._write_approved_registry(refreshed, next_candidates, mode=spec.mode)
        return ApprovalResult(
            approved_registry_path=self.approved_registry_path,
            source_registry_path=self.source_registry,
            mode=spec.mode,
            approved_count=approved_count,
            rejected_count=rejected_count,
            needs_review_count=needs_review_count,
            pending_review_count=pending_count,
        )

    # ── Output serialisation ──────────────────────────────────────────────

    def _write_approved_registry(
        self,
        source: dict[str, Any],
        next_candidates: Iterable[dict[str, Any]],
        *,
        mode: ApprovalMode,
    ) -> None:
        """Persist the curated registry to ``approved_candidate_registry.json``.

        The output is a superset of the source so downstream readers
        (``PoiRegistryBuilder._merge_approved_maps_candidates``) don't
        need any changes. The extra fields exist for audit:

          * ``approval_mode`` — which strategy produced the file.
          * ``approval_gate_version`` — schema bump marker.
          * ``counts`` — recomputed from the curated candidates.
        """
        candidates_list = list(next_candidates)
        counts = {
            "total_candidates": len(candidates_list),
            "approved": sum(
                1 for c in candidates_list if isinstance(c, dict) and c.get("approval_state") == "approved"
            ),
            "rejected": sum(
                1 for c in candidates_list if isinstance(c, dict) and c.get("approval_state") == "rejected"
            ),
            "needs_review": sum(
                1 for c in candidates_list if isinstance(c, dict) and c.get("approval_state") == "needs_review"
            ),
            "pending_review": sum(
                1
                for c in candidates_list
                if isinstance(c, dict) and c.get("approval_state") == "pending_review"
            ),
        }
        payload = {
            **source,
            "candidates": candidates_list,
            "counts": counts,
            "approval_mode": mode.value,
            "approval_gate_version": "1.0.0",
            "source_registry_path": str(self.source_registry),
        }
        self.approved_registry_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def signal_approval_finalized(run_context: RunContext, *, notes: str | None = None) -> Path:
    """Helper for the API layer to drop the finalize marker.

    The cockpit calls this once the operator clicks "Finalise approvals"
    in the UI, releasing the blocking :meth:`ApprovalGate._wait_for_callback`.
    """
    marker = run_context.run_dir / "04_agentic" / "approval_finalized.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "review_complete",
        "finalised_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "notes": notes,
    }
    marker.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return marker

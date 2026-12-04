"""Unit tests for :mod:`src.agentic_layer.approval_gate`.

These tests exercise the four approval modes without any LLM, network,
or BrightData access. Each test asserts both the on-disk output schema
(so downstream consumers don't break) and the in-memory result object.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

from src.agentic_layer.approval_gate import (
    ApprovalGate,
    ApprovalGateError,
    ApprovalGateTimeout,
    ApprovalMode,
    ApprovalSpec,
    signal_approval_finalized,
)


def test_auto_approve_all_promotes_every_candidate(workflow_run_context, sample_maps_candidate_registry):
    gate = ApprovalGate(workflow_run_context, sample_maps_candidate_registry)
    result = gate.apply(ApprovalSpec.auto_approve_all())
    assert result.approved_count == 3
    assert result.rejected_count == 0
    assert result.pending_review_count == 0

    written = json.loads(result.approved_registry_path.read_text(encoding="utf-8"))
    assert written["approval_mode"] == "auto_approve_all"
    assert all(c["approval_state"] == "approved" for c in written["candidates"])
    assert all(c["promote_to_optimizer"] for c in written["candidates"])


def test_manifest_mode_partitions_candidates(workflow_run_context, sample_maps_candidate_registry, tmp_path):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"approved_ids": ["c1"], "rejected_ids": ["c2"], "needs_review_ids": ["c999"]}),
        encoding="utf-8",
    )
    gate = ApprovalGate(workflow_run_context, sample_maps_candidate_registry)
    result = gate.apply(ApprovalSpec.from_manifest(manifest_path))
    assert result.approved_count == 1
    assert result.rejected_count == 1
    assert result.pending_review_count == 1  # c3 was not mentioned
    # c999 doesn't exist in source, so it surfaces as an unknown id
    assert "c999" in result.unknown_ids_in_manifest


def test_manifest_missing_path_raises(workflow_run_context, sample_maps_candidate_registry, tmp_path):
    gate = ApprovalGate(workflow_run_context, sample_maps_candidate_registry)
    with pytest.raises(ApprovalGateError, match="Manifest not found"):
        gate.apply(ApprovalSpec.from_manifest(tmp_path / "does_not_exist.json"))


def test_minimum_approved_floor_is_enforced(workflow_run_context, sample_maps_candidate_registry, tmp_path):
    """Manifest with zero approved + minimum_approved=1 must raise."""
    manifest_path = tmp_path / "manifest_zero.json"
    manifest_path.write_text(json.dumps({"approved_ids": [], "rejected_ids": ["c1", "c2", "c3"]}), encoding="utf-8")
    gate = ApprovalGate(workflow_run_context, sample_maps_candidate_registry)
    with pytest.raises(ApprovalGateError, match="approved candidates but the spec requires"):
        gate.apply(ApprovalSpec.from_manifest(manifest_path, minimum_approved=1))


def test_refuses_on_cognitive_failure(workflow_run_context):
    """When Phase 0 reports cognitive_failure=True the gate must refuse."""
    failed = {
        "status": "failed",
        "cognitive_failure": True,
        "error": "Anthropic API key invalid",
        "candidates": [],
    }
    path = workflow_run_context.run_dir / "04_agentic" / "maps_candidate_registry.json"
    path.write_text(json.dumps(failed, indent=2), encoding="utf-8")
    gate = ApprovalGate(workflow_run_context, path)
    with pytest.raises(ApprovalGateError, match="cognitive_failure"):
        gate.apply(ApprovalSpec.auto_approve_all())


def test_interactive_mode_with_no_tty_falls_through(workflow_run_context, sample_maps_candidate_registry, monkeypatch):
    """When stdin is closed (typical CI scenario) the interactive mode marks
    everything as pending_review and writes a manifest by-product."""
    monkeypatch.setattr("builtins.input", lambda *args, **kwargs: (_ for _ in ()).throw(EOFError()))
    gate = ApprovalGate(workflow_run_context, sample_maps_candidate_registry)
    with pytest.raises(ApprovalGateError):
        gate.apply(ApprovalSpec.interactive(minimum_approved=1))
    manifest_path = workflow_run_context.run_dir / "04_agentic" / "interactive_approval_manifest.json"
    assert manifest_path.exists()


def test_api_callback_completes_when_marker_dropped(workflow_run_context, sample_maps_candidate_registry):
    """The API callback path should release as soon as the finalize marker arrives.

    We pre-write the marker so the gate sees it on its very first poll
    iteration and returns without blocking the test.
    """
    signal_approval_finalized(workflow_run_context, notes="test-finalize")
    # Pre-mark all candidates approved so minimum_approved is satisfied.
    payload = json.loads(sample_maps_candidate_registry.read_text(encoding="utf-8"))
    for c in payload["candidates"]:
        c["approval_state"] = "approved"
        c["promote_to_optimizer"] = True
    sample_maps_candidate_registry.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    gate = ApprovalGate(workflow_run_context, sample_maps_candidate_registry)
    result = gate.apply(
        ApprovalSpec.api_callback(timeout_seconds=2, poll_interval_seconds=0.1, minimum_approved=1)
    )
    assert result.approved_count == 3


def test_api_callback_times_out(workflow_run_context, sample_maps_candidate_registry):
    """No finalize marker -> ApprovalGateTimeout after the configured deadline."""
    gate = ApprovalGate(workflow_run_context, sample_maps_candidate_registry)
    with pytest.raises(ApprovalGateTimeout, match="timed out"):
        gate.apply(
            ApprovalSpec.api_callback(timeout_seconds=1, poll_interval_seconds=0.2, minimum_approved=1)
        )

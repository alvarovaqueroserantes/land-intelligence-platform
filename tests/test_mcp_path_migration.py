"""Phase 10 (G-17 / TD-013) — MCP path-migration tests.

The MCP server's path resolution must use `RunRepository` exclusively.
Acceptance criteria:
  G-17.1 — Every MCP tool resolves run paths via `RunRepository`/`LocalArtifactStore`.
  G-17.2 — Tests cover both `/site/runs/...` (canonical) and legacy
           `/data/scenarios/<legacy_slug>/...` layouts.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-17.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Static-analysis: the migration removed all direct call sites
# ---------------------------------------------------------------------------


def test_mcp_server_no_longer_uses_resolve_run_paths_from_api_service() -> None:
    """Phase 10 G-17.1 — the legacy import path `from src.api.service import
    resolve_run_paths` must NOT appear in the MCP server's path-resolution
    helpers. (It may still appear inside the `_resolve_city_slug` fallback
    branch, which is a one-line emergency fallback.)"""
    source = (REPO_ROOT / "src" / "agentic_layer" / "mcp" / "server.py").read_text(
        encoding="utf-8"
    )
    # The resolve_run_paths import should only appear in the city-slug fallback.
    # Specifically: the old call site in _resolve_run_dir is gone.
    occurrences = [
        line for line in source.splitlines()
        if "from src.api.service import" in line and "resolve_run_paths" in line
    ]
    assert occurrences == [], (
        "Phase-10 migration: `_resolve_run_dir` must use `RunRepository` directly. "
        "The legacy `resolve_run_paths` import is forbidden."
    )


def test_mcp_server_imports_run_repository() -> None:
    source = (REPO_ROOT / "src" / "agentic_layer" / "mcp" / "server.py").read_text(
        encoding="utf-8"
    )
    assert "from src.runtime.runs.repository import RunRepository" in source


def test_mcp_resolve_run_dir_calls_run_repository() -> None:
    """The `_resolve_run_dir` helper must invoke `repo.resolve_run_paths(...)`."""
    source = (REPO_ROOT / "src" / "agentic_layer" / "mcp" / "server.py").read_text(
        encoding="utf-8"
    )
    body_start = source.index("def _resolve_run_dir(")
    body_end = source.index("\ndef ", body_start + 1)
    body = source[body_start:body_end]
    assert "repo.resolve_run_paths(" in body


def test_mcp_read_helpers_use_repository_layer() -> None:
    """`_read_json` and `_read_text` must go through `RunRepository.read_*`
    so the LocalArtifactStore defensive behaviour (corrupt JSON → {}, missing
    file → None) is consistent with the rest of the runtime layer."""
    source = (REPO_ROOT / "src" / "agentic_layer" / "mcp" / "server.py").read_text(
        encoding="utf-8"
    )
    json_idx = source.index("def _read_json(")
    json_end = source.index("\ndef ", json_idx + 1)
    json_body = source[json_idx:json_end]
    assert "repo.read_json(" in json_body

    text_idx = source.index("def _read_text(")
    text_end = source.index("\ndef ", text_idx + 1)
    text_body = source[text_idx:text_end]
    assert "repo.read_text(" in text_body


# ---------------------------------------------------------------------------
# Live functional tests — both layouts resolve cleanly
# ---------------------------------------------------------------------------


def _seed_canonical_layout(tmp_path: Path, *, slug: str, run_ref: str) -> Path:
    """Build a `data/scenarios/<slug>/` tree with one run and a city manifest."""
    scenarios_root = tmp_path / "data" / "scenarios"
    scenario_dir = scenarios_root / slug
    runs_dir = scenario_dir / "runs" / run_ref
    (runs_dir / "02_interim").mkdir(parents=True)
    (runs_dir / "03_processed").mkdir(parents=True)
    (runs_dir / "04_agentic").mkdir(parents=True)
    (runs_dir / "manifests").mkdir(parents=True)

    # Minimal city_manifest.json — RunRepository keys on this.
    (scenario_dir / "city_manifest.json").write_text(
        json.dumps(
            {
                "city_name": "Test City",
                "city_slug": slug,
                "active_run_ref": run_ref,
                "latest_successful_run_ref": run_ref,
                "available_runs": [run_ref],
            }
        ),
        encoding="utf-8",
    )

    # Plant a sample artifact the MCP tools read.
    (runs_dir / "04_agentic" / "maps_candidate_registry.json").write_text(
        json.dumps(
            {
                "schema_version": "2.1.2",
                "status": "completed",
                "run_ref": run_ref,
                "candidates": [{"company_name": "Test Mill"}],
            }
        ),
        encoding="utf-8",
    )
    return runs_dir


def test_run_repository_resolves_canonical_layout(tmp_path: Path) -> None:
    """The new canonical slug works end-to-end through `RunRepository`."""
    from src.runtime.runs.repository import RunRepository

    run_dir = _seed_canonical_layout(
        tmp_path, slug="global_coordinate_anchor", run_ref="20260510T100000Z"
    )

    repo = RunRepository(data_root=tmp_path / "data")
    paths = repo.resolve_run_paths("global_coordinate_anchor", "20260510T100000Z")
    # `RunRepository.__init__` resolves data_root to absolute; compare absolutes.
    assert paths.run_dir.resolve() == run_dir.resolve()
    assert paths.run_ref == "20260510T100000Z"

    payload = repo.read_json(run_dir / "04_agentic" / "maps_candidate_registry.json")
    assert payload["candidates"][0]["company_name"] == "Test Mill"


def test_run_repository_resolves_legacy_slug(tmp_path: Path) -> None:
    """The legacy `region_a_countryc_regional_link` slug must still resolve via
    `candidate_city_slugs` — the documented Phase-0 backwards-compat path."""
    from src.runtime.runs.repository import RunRepository

    run_dir = _seed_canonical_layout(
        tmp_path, slug="region_a_countryc_regional_link", run_ref="20260101T000000Z"
    )
    repo = RunRepository(data_root=tmp_path / "data")
    paths = repo.resolve_run_paths(
        "region_a_countryc_regional_link", "20260101T000000Z"
    )
    assert paths.run_dir.resolve() == run_dir.resolve()


def test_run_repository_falls_back_to_legacy_when_canonical_missing(
    tmp_path: Path,
) -> None:
    """If the user passes the canonical slug but only the legacy directory
    exists, `candidate_city_slugs` resolves through the legacy fallback."""
    from src.runtime.runs.repository import RunRepository

    _seed_canonical_layout(
        tmp_path, slug="region_a_countryc_regional_link", run_ref="20260101T000000Z"
    )
    # Configure the repo with the canonical_city_slug as something else;
    # asking for a non-existent slug should still find the legacy one in the
    # `candidate_city_slugs` chain.
    repo = RunRepository(
        data_root=tmp_path / "data",
        canonical_city_name="Brand New City",  # generates a different slug
        legacy_city_slug="region_a_countryc_regional_link",
    )
    resolved = repo.resolve_existing_city_slug("nonexistent_canonical")
    # The repository walks: requested → canonical → legacy.
    # When canonical_city_name="Brand New City" doesn't have a matching dir
    # AND the legacy slug DOES, the legacy slug is returned.
    assert resolved == "region_a_countryc_regional_link"


def test_mcp_resolve_run_dir_returns_canonical_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Phase-10 acceptance: `_resolve_run_dir` returns the canonical run dir
    via the repository."""
    from src.config.settings import config
    from src.agentic_layer.mcp import server as mcp_server

    run_dir = _seed_canonical_layout(
        tmp_path, slug="global_coordinate_anchor", run_ref="20260510T100000Z"
    )
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.setenv("REOS_CITY_SLUG", "global_coordinate_anchor")
    monkeypatch.setenv("REOS_ACTIVE_RUN_REF", "20260510T100000Z")

    resolved = mcp_server._resolve_run_dir()
    assert resolved.resolve() == run_dir.resolve()


def test_mcp_resolve_run_dir_works_with_legacy_slug(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.config.settings import config
    from src.agentic_layer.mcp import server as mcp_server

    run_dir = _seed_canonical_layout(
        tmp_path, slug="region_a_countryc_regional_link", run_ref="20260101T000000Z"
    )
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.setenv("REOS_CITY_SLUG", "region_a_countryc_regional_link")
    monkeypatch.setenv("REOS_ACTIVE_RUN_REF", "20260101T000000Z")

    resolved = mcp_server._resolve_run_dir()
    assert resolved.resolve() == run_dir.resolve()


def test_mcp_read_json_returns_payload_through_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.config.settings import config
    from src.agentic_layer.mcp import server as mcp_server

    run_dir = _seed_canonical_layout(
        tmp_path, slug="global_coordinate_anchor", run_ref="20260510T100000Z"
    )
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    payload = mcp_server._read_json(run_dir / "04_agentic" / "maps_candidate_registry.json")
    assert payload["candidates"][0]["company_name"] == "Test Mill"


def test_mcp_read_json_recovers_from_corrupt_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Phase-0 invariant: MCP read helpers never raise on bad input."""
    from src.config.settings import config
    from src.agentic_layer.mcp import server as mcp_server

    bad = tmp_path / "garbage.json"
    bad.write_text("not-json", encoding="utf-8")
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    assert mcp_server._read_json(bad) == {}


def test_mcp_read_text_returns_empty_for_missing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.config.settings import config
    from src.agentic_layer.mcp import server as mcp_server

    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    assert mcp_server._read_text(tmp_path / "absent.txt") == ""


def test_mcp_resolve_city_slug_honors_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.agentic_layer.mcp import server as mcp_server

    monkeypatch.setenv("REOS_CITY_SLUG", "explicit_override")
    assert mcp_server._resolve_city_slug() == "explicit_override"

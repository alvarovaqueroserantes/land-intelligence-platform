from __future__ import annotations

import json
from pathlib import Path
import shutil
import time

from src.config.cache_manager import StageCacheManager, materialize_file
from src.config.performance import (
    PipelineProgressEstimator,
    detect_interactive_terminal,
    format_eta,
    resolve_stage_thread_budget,
    summarize_bottlenecks,
)


def test_stage_cache_manager_detects_hits(tmp_path: Path) -> None:
    manager = StageCacheManager(cache_root=tmp_path / "cache", policy="reuse")
    entry = manager.entry("raw_topology", {"city": "Sevilla"})
    entry.directory.mkdir(parents=True, exist_ok=True)
    entry.artifact_path("raw_topology.graphml").write_text("graph", encoding="utf-8")
    entry.manifest_path.write_text("{}", encoding="utf-8")

    assert manager.is_hit(entry, ["raw_topology.graphml"]) is True


def test_materialize_file_creates_destination(tmp_path: Path) -> None:
    src = tmp_path / "source.txt"
    dst = tmp_path / "nested" / "target.txt"
    src.write_text("payload", encoding="utf-8")

    mode = materialize_file(src, dst)

    assert mode in {"hardlink", "copy"}
    assert dst.read_text(encoding="utf-8") == "payload"


def test_resolve_stage_thread_budget_uses_stage_defaults() -> None:
    assert resolve_stage_thread_budget("extraction", "auto") == 12
    assert resolve_stage_thread_budget("projection", "auto") == 10
    assert resolve_stage_thread_budget("topology", "auto") == 8
    assert resolve_stage_thread_budget("heuristics", "16") == 16


def test_format_eta_handles_unknown_and_known_values() -> None:
    assert format_eta(None) == "estimating"
    assert format_eta(65) == "01:05"
    assert format_eta(3661) == "1:01:01"


def test_detect_interactive_terminal_respects_env_overrides(monkeypatch) -> None:
    monkeypatch.setenv("REOS_FORCE_TERMINAL_PROGRESS", "1")
    assert detect_interactive_terminal() is True

    monkeypatch.delenv("REOS_FORCE_TERMINAL_PROGRESS", raising=False)
    monkeypatch.setenv("REOS_DISABLE_TERMINAL_PROGRESS", "1")
    assert detect_interactive_terminal() is False


def test_pipeline_progress_estimator_uses_historical_stage_timings() -> None:
    root = Path("cache") / "test_progress_estimator"
    if root.exists():
        shutil.rmtree(root)

    manifest_dir = root / "data" / "scenarios" / "sevilla_spain" / "runs" / "run-prev" / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.joinpath("run_manifest.json").write_text(
        json.dumps(
            {
                "run_ref": "run-prev",
                "status": "completed",
                "updated_at": "2026-04-17T18:00:00Z",
                "telemetry": {
                    "extraction": {"duration_seconds": 10.0},
                    "projection": {"duration_seconds": 20.0},
                    "topology": {"duration_seconds": 25.0},
                    "gnn": {"duration_seconds": 15.0},
                    "heuristics": {"duration_seconds": 12.0},
                },
            }
        ),
        encoding="utf-8",
    )

    estimator = PipelineProgressEstimator(
        scenario_dir=root / "data" / "scenarios" / "sevilla_spain",
        current_run_ref="run-current",
    )
    estimator.start_stage("extraction", "Extracting")
    time.sleep(0.01)
    snapshot = estimator.snapshot()

    assert estimator.expected_stage_durations["projection"] == 20.0
    assert snapshot["eta_text"] != "estimating"
    assert snapshot["progress_pct"] >= 0


def test_summarize_bottlenecks_reports_slowest_stage() -> None:
    summary = summarize_bottlenecks(
        {
            "extraction": {"duration_seconds": 5.0},
            "projection": {"duration_seconds": 12.5},
            "topology": {"duration_seconds": 9.0},
        }
    )

    assert summary["slowest_stage"] == "projection"
    assert summary["top_stages"][0]["duration_seconds"] == 12.5

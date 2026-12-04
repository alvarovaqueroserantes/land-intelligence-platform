"""Tests for Swarm Overnight Consolidation & LLM Wiki Store."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.runtime.swarm.consolidation_daemon import (
    LLMWikiStore,
    ConsolidationDaemon,
    clean_markdown,
)


class DummyModel:
    def __init__(self, response_text: str):
        self.response_text = response_text
        self.invocations = []

    def invoke(self, prompt: str) -> Any:
        self.invocations.append(prompt)
        class Response:
            content = self.response_text
        return Response()


class DummyRouter:
    def __init__(self, model: DummyModel):
        self.model = model

    def build_for_role(self, role: str) -> Any:
        return self.model


def test_clean_markdown_strips_fences() -> None:
    # No fences
    assert clean_markdown("Hello world") == "Hello world"
    
    # Standard markdown fence
    content = "```markdown\n# Title\nHello\n```"
    assert clean_markdown(content) == "# Title\nHello"
    
    # Generic code block fence
    content_generic = "```\n# Title\nHello\n```"
    assert clean_markdown(content_generic) == "# Title\nHello"


def test_llm_wiki_store_read_write_search(tmp_path: Path) -> None:
    store = LLMWikiStore(wiki_dir=tmp_path)
    
    # Write
    store.write_section("root", "heuristics", "Heuristic rules here.")
    store.write_section("regions", "MY", "CountryA profile here.")
    
    # Read
    assert store.get_section("root", "heuristics") == "Heuristic rules here."
    assert store.get_section("regions", "MY") == "CountryA profile here."
    assert store.get_section("regions", "SG") is None
    
    # Search
    results = store.search_wiki("CountryA")
    assert len(results) == 1
    assert results[0]["name"] == "MY"
    assert results[0]["section"] == "regions"
    assert "CountryA profile" in results[0]["content"]


def test_consolidation_daemon_runs_successfully(tmp_path: Path, monkeypatch) -> None:
    wiki_dir = tmp_path / "wiki"
    wiki_store = LLMWikiStore(wiki_dir=wiki_dir)
    
    # Write mock input files (lessons, tips, reports)
    cache_dir = tmp_path / "data/.cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    lessons_file = cache_dir / "lessons_learned.jsonl"
    with lessons_file.open("w", encoding="utf-8") as fp:
        fp.write(json.dumps({"country_iso2": "MY", "asset_class": "industrial_land", "lesson": "A good lesson"}) + "\n")
        
    swarm_dir = tmp_path / "data/runtime/swarm"
    swarm_dir.mkdir(parents=True, exist_ok=True)
    tips_file = swarm_dir / "trajectory_tips.jsonl"
    with tips_file.open("w", encoding="utf-8") as fp:
        fp.write(json.dumps({"country_iso2": "TH", "asset_class": "residential_land", "tip": "A good tip"}) + "\n")
        
    reports_file = swarm_dir / "swarm.jsonl"
    with reports_file.open("w", encoding="utf-8") as fp:
        fp.write(json.dumps({"cycleId": "c1", "reports": []}) + "\n")

    # Patch config paths
    class MockPaths:
        BASE_DIR = tmp_path
    
    # Patch config.Paths.BASE_DIR
    from src.config.settings import config as real_config
    monkeypatch.setattr(real_config.Paths, "BASE_DIR", tmp_path)

    # Patch dedup script mock to avoid database/Neo4j dependency in tests
    monkeypatch.setattr("scripts.dedup_kg.main", lambda args: None, raising=False)

    model = DummyModel("```markdown\n# Compiled Content\n```")
    router = DummyRouter(model)
    daemon = ConsolidationDaemon(router=router, wiki_store=wiki_store)
    
    report = daemon.run_consolidation(force=True)
    
    assert report["status"] == "success"
    # heuristics should be compiled
    assert "heuristics" in report["sections_compiled"]
    assert "regions/MY" in report["sections_compiled"]
    assert "regions/TH" in report["sections_compiled"]
    # Land vocabulary: per-vertical wiki sections are now grouped by
    # `asset_class` under the `asset_classes/` prefix (the daemon reads the
    # `asset_class` key, falling back to the retired `category`).
    assert "asset_classes/industrial_land" in report["sections_compiled"]
    assert "asset_classes/residential_land" in report["sections_compiled"]
    
    # Check that they were cleaned of markdown fences
    heuristics_content = wiki_store.get_section("root", "heuristics")
    assert heuristics_content == "# Compiled Content"

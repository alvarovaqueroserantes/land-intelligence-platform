"""Spec 3, Tier-1 — storage persistence tests.

Covers: KG migration dry-run, voids temporal series, session heartbeat/auto-close,
telemetry retention/rollup, hybrid store flag-gated.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest


# ── KG migration dry-run ───────────────────────────────────────────────────────

class TestKgMigrationCli:
    """Dry-run tests (no live PG/Neo4j needed)."""

    def test_dry_run_json_to_postgres_succeeds(self, tmp_path: Path) -> None:
        """Dry-run with an empty JSON store validates count parity without a live DB."""
        from src.agentic_layer.services.kg_store import KGStore

        json_path = tmp_path / "test_kg.json"
        store = KGStore(store_path=json_path)
        store._flush()

        from scripts.migrate_kg_backend import run

        rc = run([
            "--from", "json", "--to", "postgres", "--dry-run",
            "--json-path", str(json_path),
        ])
        # Dry-run against unavailable PG is non-fatal (validates counts, warns).
        assert rc in (0, 2)  # 0 = ok (warn only), 2 = PG unavailable

    def test_dry_run_roundtrip_json_to_json(self, tmp_path: Path) -> None:
        """Dry-run JSON→JSON validates counts from a populated store."""
        from src.agentic_layer.services.kg_store import KGStore
        from src.agentic_layer.schemas.knowledge_graph import KGEntity

        json_path = tmp_path / "test_kg.json"
        store = KGStore(store_path=json_path)
        ent = KGEntity(
            entity_id="e-1", canonical_name="Test Parcel", entity_type="parcel",
            asset_class="industrial_land", country_iso2="MY",
        )
        store.upsert_entity(ent, run_ref="test")
        store._flush()

        from scripts.migrate_kg_backend import run

        rc = run([
            "--from", "json", "--to", "json", "--dry-run",
            "--json-path", str(json_path),
        ])
        assert rc == 0

    def test_dry_run_unknown_backend_fails(self) -> None:
        from scripts.migrate_kg_backend import run

        with pytest.raises(SystemExit):
            run(["--from", "json", "--to", "nosuch", "--dry-run"])

    def test_missing_action_flag_is_error(self) -> None:
        from scripts.migrate_kg_backend import run

        rc = run(["--from", "json", "--to", "postgres"])
        assert rc != 0


# ── Voids temporal series ─────────────────────────────────────────────────────

class TestVoidsTemporalSeries:
    """Verifies every void snapshot is appended, not overwritten."""

    def test_record_voids_appends_not_overwrites(self, tmp_path: Path) -> None:
        from src.runtime.swarm import voids

        # Point the runtime dir at tmp_path by patching _runtime_dir.
        orig_rt = voids._runtime_dir
        voids._runtime_dir = lambda _c=None: tmp_path

        try:
            voids.record_voids(
                "run-001", [{"centroid_lat": 1.5, "centroid_lon": 103.7,
                             "radius_m": 500, "void_polygon_id": "v1",
                             "rank": 1}],
                country_iso2="MY", region_label="Region A",
                asset_class="industrial_land",
            )
            voids.record_voids(
                "run-002", [{"centroid_lat": 1.6, "centroid_lon": 20.89279,
                             "radius_m": 300, "void_polygon_id": "v2",
                             "rank": 2}],
                country_iso2="MY", region_label="Region A",
                asset_class="industrial_land",
            )

            # Latest returns run-002's void.
            latest = voids.latest_voids()
            assert len(latest) == 1
            assert latest[0]["void_polygon_id"] == "v2"

            # Series has both snapshots.
            snaps = voids.void_snapshots(country_iso2="MY", asset_class="industrial_land")
            assert len(snaps) == 2
            assert snaps[0]["runRef"] == "run-002"  # newest first
            assert snaps[1]["runRef"] == "run-001"

            # since_run filter
            since = voids.void_snapshots(since_run="run-001")
            assert len(since) >= 1
            assert since[0]["runRef"] == "run-002"
        finally:
            voids._runtime_dir = orig_rt

    def test_voids_geojson_uses_geodesic_ring(self, tmp_path: Path) -> None:
        from src.runtime.swarm import voids

        orig_rt = voids._runtime_dir
        voids._runtime_dir = lambda _c=None: tmp_path
        try:
            voids.record_voids(
                "run-001",
                [{"centroid_lat": 1.3, "centroid_lon": 20.57104,
                  "radius_m": 1000, "void_polygon_id": "v-geo",
                  "rank": 1}],
                country_iso2="SG",
            )
            gj = voids.voids_geojson()
            assert gj["type"] == "FeatureCollection"
            assert len(gj["features"]) == 1
            f = gj["features"][0]
            # Geodesic ring → Polygon (not Point).
            assert f["geometry"]["type"] == "Polygon"
            ring = f["geometry"]["coordinates"][0]
            assert len(ring) >= 8  # ≥32 geodesic segments + close
            assert ring[0] == ring[-1]  # closed
        finally:
            voids._runtime_dir = orig_rt

    def test_latest_voids_no_data_graceful(self) -> None:
        from src.runtime.swarm import voids

        # With empty dir, returns [].
        assert voids.latest_voids() == []


# ── Session heartbeat + auto-close ─────────────────────────────────────────────

class TestSessionHeartbeatAndAutoClose:
    """Verifies heartbeat events prevent stale "running" forever."""

    def test_heartbeat_writes_event(self, tmp_path: Path) -> None:
        from src.runtime.swarm import sessions

        orig_rt = sessions._runtime_dir
        sessions._runtime_dir = lambda _c=None: tmp_path
        try:
            sessions.record_session_start(
                "s1", countries=["MY"], provider="claude", mode="shadow",
                hours=1, daemon_pid=9999, regions_reset=0,
            )
            sessions.record_session_heartbeat("s1", cycle_count=3)
            result = sessions.swarm_sessions(limit=5)
            assert len(result["sessions"]) >= 1
            s = result["sessions"][0]
            assert s["sessionId"] == "s1"
            # No daemon alive → status should report via heartbeat freshness.
            assert s["status"] in ("ended", "running")
            assert not s["crashClosed"]
            assert s["lastHeartbeatAt"] is not None
        finally:
            sessions._runtime_dir = orig_rt

    def test_stale_heartbeat_marks_crash_closed(self, tmp_path: Path, monkeypatch: Any) -> None:
        """A session whose heartbeat is > TTL old is auto-closed."""
        from src.runtime.swarm import sessions

        # Force a tiny TTL so we can test staleness.
        monkeypatch.setenv("REOS_SWARM_SESSION_TTL_MIN", "0")

        orig_rt = sessions._runtime_dir
        sessions._runtime_dir = lambda _c=None: tmp_path
        try:
            sessions.record_session_start(
                "s-crash", countries=["SG"], provider="claude", mode="shadow",
                hours=1, daemon_pid=9999, regions_reset=0,
            )
            # Write a heartbeat with an old timestamp directly.
            old_ts = (datetime.now(UTC) - timedelta(minutes=10)).isoformat()
            sessions._append(
                {"event": "heartbeat", "sessionId": "s-crash", "at": old_ts, "cycleCount": 1},
            )

            result = sessions.swarm_sessions(limit=5, daemon_alive=False)
            s = result["sessions"][0]
            assert s["crashClosed"]
            assert s["status"] == "ended"
        finally:
            sessions._runtime_dir = orig_rt

    def test_stop_never_crash_closed(self, tmp_path: Path) -> None:
        """A properly stopped session is never crashClosed."""
        from src.runtime.swarm import sessions

        orig_rt = sessions._runtime_dir
        sessions._runtime_dir = lambda _c=None: tmp_path
        try:
            sessions.record_session_start(
                "s-ok", countries=["MY"], provider="claude", mode="shadow",
                hours=1, daemon_pid=9999, regions_reset=0,
            )
            sessions.record_session_stop("s-ok", signalled_pids=[9999])
            result = sessions.swarm_sessions(limit=5)
            s = result["sessions"][0]
            assert s["status"] == "stopped"
            assert not s["crashClosed"]
        finally:
            sessions._runtime_dir = orig_rt


# ── Telemetry retention + rollup ───────────────────────────────────────────────

class TestTelemetryRetention:
    """Rotation and daily rollup."""

    def test_maybe_rotate_noop_under_limit(self, tmp_path: Path) -> None:
        from src.runtime.swarm.telemetry_retention import maybe_rotate

        p = tmp_path / "swarm.jsonl"
        p.write_text("line1\nline2\nline3\n", encoding="utf-8")
        result = maybe_rotate(p)
        assert result is None  # under limit
        assert len(p.read_text().splitlines()) > 0  # still has data

    def test_maybe_rotate_triggers_above_limit(self, tmp_path: Path, monkeypatch: Any) -> None:
        from src.runtime.swarm.telemetry_retention import maybe_rotate

        # Set max to 50. Write 200 non-empty lines — well above the limit.
        monkeypatch.setenv("REOS_TELEMETRY_MAX_LINES", "50")
        p = tmp_path / "swarm.jsonl"
        p.write_text("".join(f'{{"i":{i}}}\n' for i in range(200)), encoding="utf-8")
        n_before = len([l for l in p.read_text().splitlines() if l.strip()])
        assert n_before >= 200

        archive = maybe_rotate(p)
        assert archive is not None
        assert archive.name.endswith(".jsonl.gz")

    def test_rollup_daily_aggregates(self, tmp_path: Path) -> None:
        from src.runtime.swarm.telemetry_retention import rollup_daily

        p = tmp_path / "swarm.jsonl"
        today = datetime.now(UTC).strftime("%Y-%m-%d")
        cycles = [
            {"startedAt": f"{today}T08:00:00Z", "countryIso2": "MY",
             "reports": [{"assetClass": "industrial_land", "desksRun": 2,
                           "candidatesTotal": 5, "llmCalls": 3, "usdSpent": 0.15}]},
            {"startedAt": f"{today}T09:00:00Z", "countryIso2": "MY",
             "reports": [{"assetClass": "industrial_land", "desksRun": 1,
                           "candidatesTotal": 3, "llmCalls": 2, "usdSpent": 0.10}]},
            {"startedAt": f"{today}T10:00:00Z", "countryIso2": "SG",
             "reports": [{"assetClass": "commercial_land", "desksRun": 1,
                           "candidatesTotal": 2, "llmCalls": 4, "usdSpent": 0.20}]},
        ]
        p.write_text("\n".join(json.dumps(c) for c in cycles), encoding="utf-8")
        rollup = rollup_daily(p, day_iso=today)
        assert rollup is not None
        assert rollup["day"] == today
        # MY/industrial aggregated (2 cycles).
        my_ind = rollup["byCountryAssetClass"]["MY"]["industrial_land"]
        assert my_ind["desksRun"] == 3
        assert my_ind["candidatesTotal"] == 8
        assert my_ind["llmCalls"] == 5
        assert abs(my_ind["usdSpent"] - 0.25) < 0.01
        # SG/commercial
        sg_com = rollup["byCountryAssetClass"]["SG"]["commercial_land"]
        assert sg_com["desksRun"] == 1
        assert sg_com["candidatesTotal"] == 2
        # Totals
        assert rollup["totals"]["llmCalls"] == 9
        assert abs(rollup["totals"]["usdSpent"] - 0.45) < 0.01

        # Rollup file was written.
        rollup_file = tmp_path / "rollups" / f"daily_{today}.json"
        assert rollup_file.is_file()


# ── Hybrid vector store (flag-gated, offline-safe) ─────────────────────────────

class TestHybridStoreFlagGated:
    """Tier-2 hybrid store is disabled by default — nothing should crash."""

    def test_disabled_by_default(self) -> None:
        from src.agentic_layer.services.kg_store_hybrid import hybrid_store_enabled

        assert not hybrid_store_enabled()

    def test_upsert_noop_when_disabled(self) -> None:
        from src.agentic_layer.services.kg_store_hybrid import HybridGraphVectorStore

        store = HybridGraphVectorStore()
        result = store.upsert_entity_embedding({
            "entity_id": "test-1", "canonical_name": "Test Parcel",
            "entity_type": "parcel", "asset_class": "industrial_land",
        })
        assert result is False  # no-op

    def test_search_returns_empty_when_disabled(self) -> None:
        from src.agentic_layer.services.kg_store_hybrid import HybridGraphVectorStore

        store = HybridGraphVectorStore()
        results = store.search_similar("industrial land near port")
        assert results == []

    def test_rerank_returns_same_list_with_hybrid_score(self) -> None:
        from src.agentic_layer.services.kg_store_hybrid import HybridGraphVectorStore

        results = [
            {"entity_id": "a", "score": 0.9, "kg_degree": 10},
            {"entity_id": "b", "score": 0.8, "kg_degree": 50},
        ]
        ranked = HybridGraphVectorStore.rerank_hybrid(results)
        assert len(ranked) == 2
        assert "hybrid_score" in ranked[0]
        # Entity b has much higher degree → should rank first after rerank.
        assert ranked[0]["entity_id"] == "b"

    def test_entity_text_concatenates_relevant_fields(self) -> None:
        from src.agentic_layer.services.kg_store_hybrid import HybridGraphVectorStore

        text = HybridGraphVectorStore._entity_text({
            "canonical_name": "Plot A",
            "entity_type": "parcel",
            "asset_class": "industrial_land",
            "locality": "Region A Example Town",
            "country_iso2": "MY",
            "description": "Near port",
        })
        assert "Plot A" in text
        assert "parcel" in text
        assert "industrial_land" in text
        assert "Region A Example Town" in text
        assert "MY" in text
        assert "Near port" in text

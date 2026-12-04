#!/usr/bin/env python
"""P4.6 — KGStore latency benchmark.

Synthesizes a 5,000-entity KG with realistic 0.5° spatial spread + a
sparse edge graph (each entity touches ~3 edges on average), then times
three workloads in two modes:

  workload A → `get_hints_for_geography(country, category)`
  workload B → `iter_entities_near(lat, lon, 50 km)`
  workload C → `get_hints_for_geography_near(lat, lon, 50 km, category)`

  mode "legacy" → indexes disabled (force re-invalidation before every
                  call so each query rebuilds the structures on demand)
  mode "indexed" → indexes warmed once before the first call (steady
                   state — what production sees once the singleton
                   has run >0 upserts)

Emits a JSON line per (workload, mode) tuple. Used by
``KG_OPTIMIZATION_REPORT.md``.
"""
from __future__ import annotations

import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agentic_layer.schemas.knowledge_graph import (  # noqa: E402
    KGEdge,
    KGEntity,
    derive_edge_id,
    derive_entity_id,
)
from src.agentic_layer.services.kg_store import KGStore  # noqa: E402


def _synth_entity(idx: int, rng: random.Random) -> KGEntity:
    name = f"mill_{idx:05d}"
    lat = rng.uniform(-5.0, 7.0)        # ASEAN-ish band
    lon = rng.uniform(95.0, 120.0)
    eid = derive_entity_id(country_iso2="MY", canonical_name=name)
    return KGEntity(
        entity_id=eid,
        canonical_name=name,
        entity_type="company",
        country_iso2="MY",
        asset_class="industrial_land",
        latitude=lat,
        longitude=lon,
        first_seen_run_ref="bench",
        last_seen_run_ref="bench",
    )


def _synth_edge(subj: str, obj: str) -> KGEdge:
    return KGEdge(
        edge_id=derive_edge_id(
            subject_id=subj,
            predicate="COMPETES_FOR_ASSET_WITH",
            object_id=obj,
        ),
        subject_id=subj,
        predicate="COMPETES_FOR_ASSET_WITH",
        object_id=obj,
        confidence=0.7,
        evidence_run_refs=["bench"],
    )


def _build_store(n: int, tmp: Path, rng: random.Random) -> KGStore:
    store = KGStore(store_path=tmp / "bench.json")
    entities = [_synth_entity(i, rng) for i in range(n)]
    # Bulk-load directly into the in-memory dict — we don't need the
    # idempotent flush + merge logic; we just need a populated store.
    for e in entities:
        store._entities[e.entity_id] = e
    # Sparse edge graph: each entity edges to ~3 others.
    eids = [e.entity_id for e in entities]
    for subj in eids:
        for _ in range(3):
            obj = rng.choice(eids)
            if obj == subj:
                continue
            edge = _synth_edge(subj, obj)
            store._edges[edge.edge_id] = edge
    store._invalidate_indexes()
    return store


def _percentiles(samples: list[float]) -> dict[str, float]:
    s = sorted(samples)
    n = len(s)

    def pct(p: float) -> float:
        if not s:
            return 0.0
        k = max(0, min(n - 1, int(p * (n - 1))))
        return s[k]

    return {
        "p50_ms": round(pct(0.50) * 1000, 4),
        "p95_ms": round(pct(0.95) * 1000, 4),
        "mean_ms": round(statistics.mean(s) * 1000, 4) if s else 0.0,
    }


def run_workload(store: KGStore, workload: str, iters: int = 50) -> list[float]:
    samples: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        if workload == "country_hints":
            store.get_hints_for_geography(country_iso2="MY", asset_class="industrial_land")
        elif workload == "near":
            store.iter_entities_near(latitude=1.8, longitude=20.65958, radius_km=50.0)
        elif workload == "country_hints_near":
            store.get_hints_for_geography_near(
                latitude=1.8, longitude=20.65958, radius_km=50.0, asset_class="industrial_land"
            )
        samples.append(time.perf_counter() - t0)
    return samples


def main() -> int:
    rng = random.Random(2026_05_30)
    n = 5_000
    iters = 50
    tmp = Path("/tmp") / "kg_bench"
    tmp.mkdir(parents=True, exist_ok=True)
    store = _build_store(n=n, tmp=tmp, rng=rng)

    results: list[dict[str, Any]] = []
    for workload in ("country_hints", "near", "country_hints_near"):
        # legacy: force invalidation before every call so each query
        # rebuilds the index (worst case for the new code path).
        legacy_samples: list[float] = []
        for _ in range(iters):
            store._invalidate_indexes()
            t0 = time.perf_counter()
            if workload == "country_hints":
                store.get_hints_for_geography(country_iso2="MY", asset_class="industrial_land")
            elif workload == "near":
                store.iter_entities_near(latitude=1.8, longitude=20.65958, radius_km=50.0)
            elif workload == "country_hints_near":
                store.get_hints_for_geography_near(
                    latitude=1.8, longitude=20.65958, radius_km=50.0, asset_class="industrial_land"
                )
            legacy_samples.append(time.perf_counter() - t0)
        # indexed: warm the index then measure steady state.
        store._invalidate_indexes()
        store._ensure_indexes()
        indexed_samples = run_workload(store, workload, iters=iters)

        legacy = _percentiles(legacy_samples)
        indexed = _percentiles(indexed_samples)
        speedup_p50 = (
            round(legacy["p50_ms"] / indexed["p50_ms"], 2) if indexed["p50_ms"] else 0
        )
        results.append({
            "workload": workload,
            "n_entities": n,
            "iters": iters,
            "legacy": legacy,
            "indexed": indexed,
            "speedup_p50": speedup_p50,
        })

    for row in results:
        print(json.dumps(row, separators=(",", ":")))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

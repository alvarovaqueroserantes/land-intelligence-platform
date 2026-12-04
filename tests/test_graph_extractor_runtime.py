from __future__ import annotations

from pathlib import Path

import networkx as nx
import pytest

from src.config.runtime import build_run_context
from src.config.settings import config
from src.spatial_metric.graph_extractor import TopologyExtractor, build_direct_overpass_query


def test_build_direct_overpass_query_uses_strict_bbox_order() -> None:
    query = build_direct_overpass_query(
        south=1.15,
        west=21.07366,
        north=2.7,
        east=104.3,
        timeout_seconds=1800,
        memory_bytes=2_000_000_000,
    )

    assert "[out:xml][timeout:1800][maxsize:2000000000];" in query
    assert 'way["highway"~"motorway|motorway_link|trunk|trunk_link|primary|primary_link|secondary|secondary_link"](1.15,21.07366,2.7,104.3);' in query
    assert query.strip().endswith("out body;")


def test_fetch_overpass_xml_directly_streams_bbox_payload_to_disk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.setattr(config.Paths, "SCENARIOS_DIR", tmp_path / "data" / "scenarios")
    # Isolate the persisted last-successful-endpoint cache to tmp_path so a
    # sibling test's saved endpoint can't leak in and override DIRECT_ENDPOINT.
    monkeypatch.setattr(config.Paths, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config.OSMnx, "DIRECT_ENDPOINT", "https://lz4.overpass-api.de/api/interpreter")
    monkeypatch.setattr(config.OSMnx, "TIMEOUT_SECONDS", 1800)
    monkeypatch.setattr(config.OSMnx, "MEMORY_BYTES", 2_000_000_000)
    monkeypatch.setattr(config.OSMnx, "HTTP_RETRY_COUNT", 1)
    monkeypatch.setattr(config.OSMnx, "HTTP_BACKOFF_SECONDS", 0.0)
    monkeypatch.setattr(config.OSMnx, "HTTP_CHUNK_BYTES", 4)
    monkeypatch.setattr(config.OSMnx, "HTTP_USER_AGENT", "Platform-Test-Agent/1.0")

    run_context = build_run_context(city_name="Region A Test", storage_mode="versioned", run_id="run-direct")
    extractor = TopologyExtractor(run_context=run_context)

    captured: dict[str, object] = {}

    class FakeResponse:
        status_code = 200
        text = ""

        def iter_content(self, chunk_size: int):
            captured["chunk_size"] = chunk_size
            yield b"<osm>"
            yield b"<way id='1'/>"
            yield b"</osm>"

        def close(self) -> None:
            captured["closed"] = True

    def fake_post(url: str, *, data, headers, timeout, stream):
        captured["url"] = url
        captured["data"] = data
        captured["headers"] = headers
        captured["timeout"] = timeout
        captured["stream"] = stream
        return FakeResponse()

    monkeypatch.setattr("src.spatial_metric.graph_extractor.requests.post", fake_post)

    extractor._fetch_overpass_xml_directly()

    assert extractor.raw_xml_path.exists()
    assert extractor.raw_xml_path.read_text(encoding="utf-8") == "<osm><way id='1'/></osm>"
    assert captured["url"] == "https://lz4.overpass-api.de/api/interpreter"
    assert captured["stream"] is True
    assert captured["timeout"] == (60, 1800)
    assert captured["chunk_size"] == 4
    assert captured["headers"] == {"User-Agent": "Platform-Test-Agent/1.0"}
    bbox = run_context.resolved_bbox
    assert f"({bbox['south']},{bbox['west']},{bbox['north']},{bbox['east']});" in str(captured["data"]["data"])


def test_fetch_overpass_xml_directly_rotates_to_next_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.setattr(config.Paths, "SCENARIOS_DIR", tmp_path / "data" / "scenarios")
    # Isolate the persisted last-successful-endpoint cache to tmp_path so this
    # test's saved endpoint never pollutes the real cache for sibling tests.
    monkeypatch.setattr(config.Paths, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config.OSMnx, "TIMEOUT_SECONDS", 1800)
    monkeypatch.setattr(config.OSMnx, "MEMORY_BYTES", 2_000_000_000)
    monkeypatch.setattr(config.OSMnx, "HTTP_RETRY_COUNT", 1)
    monkeypatch.setattr(config.OSMnx, "HTTP_BACKOFF_SECONDS", 0.0)
    monkeypatch.setattr(config.OSMnx, "HTTP_CHUNK_BYTES", 4)
    monkeypatch.setattr(config.OSMnx, "HTTP_USER_AGENT", "Platform-Test-Agent/1.0")

    run_context = build_run_context(city_name="Region A Test", storage_mode="versioned", run_id="run-rotate")
    extractor = TopologyExtractor(run_context=run_context)
    monkeypatch.setattr(
        extractor,
        "_candidate_overpass_endpoints",
        lambda: [
            "https://first.overpass/api/interpreter",
            "https://second.overpass/api/interpreter",
        ],
    )

    called_urls: list[str] = []

    class FakeResponse:
        def __init__(self, status_code: int, body: bytes):
            self.status_code = status_code
            self.text = body.decode("utf-8", errors="ignore")
            self._body = body

        def iter_content(self, chunk_size: int):
            yield self._body

        def close(self) -> None:
            return None

    def fake_post(url: str, *, data, headers, timeout, stream):
        called_urls.append(url)
        if "first.overpass" in url:
            return FakeResponse(504, b"gateway timeout")
        return FakeResponse(200, b"<osm></osm>")

    monkeypatch.setattr("src.spatial_metric.graph_extractor.requests.post", fake_post)

    extractor._fetch_overpass_xml_directly()

    assert extractor.raw_xml_path.exists()
    assert called_urls == [
        "https://first.overpass/api/interpreter",
        "https://second.overpass/api/interpreter",
    ]
    assert extractor.last_overpass_endpoint == "https://second.overpass/api/interpreter"


def test_execute_uses_osmnx_bbox_fallback_for_anchored_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.setattr(config.Paths, "SCENARIOS_DIR", tmp_path / "data" / "scenarios")
    monkeypatch.setattr(config.Paths, "CACHE_DIR", tmp_path / "cache")
    run_context = build_run_context(
        city_name="Region A Test",
        storage_mode="versioned",
        run_id="run-fallback",
        anchor_site=(40.307, -3.351),
        anchor_radius_km=50.0,
    )
    extractor = TopologyExtractor(run_context=run_context)

    monkeypatch.setattr(extractor.cache_manager, "is_hit", lambda *args, **kwargs: False)
    monkeypatch.setattr(extractor.cache_manager, "write_manifest", lambda *args, **kwargs: None)
    monkeypatch.setattr(extractor, "_fetch_overpass_xml_directly", lambda: (_ for _ in ()).throw(ConnectionError("504")))

    graph = nx.MultiDiGraph()
    graph.add_node(1, x=-3.351, y=40.307)
    graph.add_node(2, x=-3.349, y=40.308)
    graph.add_edge(1, 2)
    graph.add_edge(2, 1)

    captured: dict[str, object] = {}

    def fake_graph_from_bbox(**kwargs):
        captured.update(kwargs)
        return graph

    monkeypatch.setattr("src.spatial_metric.graph_extractor.ox.graph_from_bbox", fake_graph_from_bbox)
    monkeypatch.setattr(extractor, "_inject_3d_elevation", lambda value: (value, {"synthetic": 2}))
    monkeypatch.setattr(
        "src.spatial_metric.graph_extractor.ox.save_graphml",
        lambda value, filepath: filepath.write_text("graph", encoding="utf-8"),
    )

    result = extractor.execute()

    assert len(result.nodes) == 2
    assert result.graph["extraction_backend"] in {"direct_overpass_bbox", "osmnx_bbox_fallback"}
    assert captured["bbox"] == (run_context.resolved_bbox["north"], run_context.resolved_bbox["south"], run_context.resolved_bbox["east"], run_context.resolved_bbox["west"])
    assert captured["network_type"] == "drive"

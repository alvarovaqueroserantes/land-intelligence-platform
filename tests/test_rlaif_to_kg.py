"""RLAIF → KG (FAISS) injection unit tests."""
from __future__ import annotations

from typing import Any
from unittest.mock import patch


class _StubKB:
    """Stand-in for CorporateKnowledgeBase that captures inject calls."""

    def __init__(self) -> None:
        self.injections: list[dict[str, Any]] = []
        self.enabled = True
        self.vector_store = object()
        self.embeddings = object()

    def inject_text_into_store(
        self, text: str, *, metadata: dict[str, Any] | None = None
    ) -> bool:
        self.injections.append({"text": text, "metadata": metadata or {}})
        return True


def test_inject_human_correction_builds_documented_markdown(tmp_path) -> None:
    """The injected markdown must include the exact phrase
    'HUMAN FIELD VERIFICATION: ... Ignore previous AI estimates.'"""
    from src.agentic_layer.rag_knowledge_base import CorporateKnowledgeBase

    kb = _StubKB()
    # Bind the real method to our stub via `__get__` so we test the
    # actual implementation while avoiding the full FAISS init.
    inject = CorporateKnowledgeBase.inject_human_correction.__get__(kb, _StubKB)
    result = inject(
        facility_name="PeerC Example Site Mill",
        lat=1.6593,
        lon=20.5,
        actual_gdv_local=500.0,
        notes="Verified during Q1 field audit",
        submitted_by="alvaro@arx",
        run_ref="run-2026-05-11-001",
    )
    assert result is True
    assert len(kb.injections) == 1
    blob = kb.injections[0]
    text = blob["text"]
    # Documented phrasing — operators grep for these strings.
    assert "HUMAN FIELD VERIFICATION" in text
    assert "PeerC Example Site Mill" in text
    assert "[1.659300, 20.5]" in text
    # `actual_gdv_local` is the stable feedback-schema slot; in the land domain
    # it carries the field-verified valuation signal (GDV / value proxy).
    assert "field-verified valuation signal of 500.00" in text
    assert "Ignore previous AI estimates" in text
    assert "alvaro@arx" in text
    assert "Q1 field audit" in text
    # Metadata must tag ground truth so the retriever can prioritize.
    meta = blob["metadata"]
    assert meta["source"] == "human_field_correction"
    assert meta["priority"] == "ground_truth"
    assert meta["facility_name"] == "PeerC Example Site Mill"
    assert meta["facility_name_lower"] == "peerc example_site mill"
    assert meta["actual_gdv_local"] == 500.0
    assert meta["run_ref"] == "run-2026-05-11-001"


def test_inject_human_correction_handles_missing_gdv() -> None:
    """When gdv isn't supplied, the text still carries a valid
    'field-verified' clause — the operator may correct location or
    name without supplying a number."""
    from src.agentic_layer.rag_knowledge_base import CorporateKnowledgeBase

    kb = _StubKB()
    inject = CorporateKnowledgeBase.inject_human_correction.__get__(kb, _StubKB)
    result = inject(
        facility_name="ACME Palm Mill",
        lat=1.0,
        lon=2.0,
        actual_gdv_local=None,
        notes="",
        submitted_by="ops",
        run_ref="run-2",
    )
    assert result is True
    text = kb.injections[0]["text"]
    assert "field-verified" in text
    assert "tons per day" not in text  # numeric clause skipped
    assert kb.injections[0]["metadata"]["actual_gdv_local"] is None


def test_inject_human_correction_handles_unknown_coordinates() -> None:
    from src.agentic_layer.rag_knowledge_base import CorporateKnowledgeBase

    kb = _StubKB()
    inject = CorporateKnowledgeBase.inject_human_correction.__get__(kb, _StubKB)
    result = inject(
        facility_name="Unknown Coord Facility",
        lat=None,
        lon=None,
        actual_gdv_local=10.0,
        notes="",
        submitted_by="ops",
        run_ref="r",
    )
    assert result is True
    assert "[unknown, unknown]" in kb.injections[0]["text"]


def test_inject_human_correction_refuses_empty_facility_name() -> None:
    from src.agentic_layer.rag_knowledge_base import CorporateKnowledgeBase

    kb = _StubKB()
    inject = CorporateKnowledgeBase.inject_human_correction.__get__(kb, _StubKB)
    result = inject(
        facility_name="   ",
        lat=1.0,
        lon=2.0,
        actual_gdv_local=10.0,
        notes="",
        submitted_by="ops",
        run_ref="r",
    )
    assert result is False
    assert kb.injections == []


# ---------------------------------------------------------------------------
# FastAPI route end-to-end
# ---------------------------------------------------------------------------


def test_feedback_route_injects_into_kb_on_verified(tmp_path) -> None:
    """Verified feedback → SQLite + RAG injection. The response carries
    `rag_injected: true`."""
    from fastapi.testclient import TestClient

    import src.api.app as app_module

    # Stub the memory manager so the SQLite write doesn't need a real
    # cache file in CI; capture the call to confirm it still runs.
    class _StubMem:
        def __init__(self) -> None:
            self.records: list[dict[str, Any]] = []

        def store_field_feedback(self, payload: dict[str, Any]) -> int:
            self.records.append(payload)
            return 42

    stub_mem = _StubMem()
    captured_kb_calls: list[dict[str, Any]] = []

    class _StubKBCtor:
        def __init__(self) -> None:
            self._enabled = True

        def inject_human_correction(self, **kw: Any) -> bool:
            captured_kb_calls.append(kw)
            return True

    with patch(
        "src.agentic_layer.graph.memory.get_memory_manager",
        return_value=stub_mem,
    ), patch(
        "src.agentic_layer.rag_knowledge_base.CorporateKnowledgeBase",
        _StubKBCtor,
    ):
        client = TestClient(app_module.app)
        response = client.post(
            "/api/v1/field-feedback",
            json={
                "run_ref": "run-2026-05-11",
                "task_index": 0,
                "target": "PeerC Example Site Mill",
                "coordinates": "1.6593, 20.5",
                "verified": True,
                "actual_gdv_local": 500.0,
                "notes": "verified during Q1 audit",
                "submitted_by": "alvaro",
            },
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["stored"] is True
    assert payload["rag_injected"] is True
    assert payload["reward_signal"] == 1.0
    # The injection captured the right kwargs.
    assert len(captured_kb_calls) == 1
    call = captured_kb_calls[0]
    assert call["facility_name"] == "PeerC Example Site Mill"
    assert call["lat"] == 1.6593
    assert call["lon"] == 20.5
    assert call["actual_gdv_local"] == 500.0
    assert call["run_ref"] == "run-2026-05-11"
    # SQLite write also happened.
    assert len(stub_mem.records) == 1


def test_feedback_route_skips_kb_on_unverified(tmp_path) -> None:
    """Unverified feedback (`verified: false`) is a *rejection* signal —
    we don't want to inject negative observations as ground truth."""
    from fastapi.testclient import TestClient

    import src.api.app as app_module

    class _StubMem:
        def store_field_feedback(self, payload: dict[str, Any]) -> int:
            return 7

    captured: list[Any] = []

    class _StubKBCtor:
        def inject_human_correction(self, **kw: Any) -> bool:
            captured.append(kw)
            return True

    with patch(
        "src.agentic_layer.graph.memory.get_memory_manager",
        return_value=_StubMem(),
    ), patch(
        "src.agentic_layer.rag_knowledge_base.CorporateKnowledgeBase",
        _StubKBCtor,
    ):
        client = TestClient(app_module.app)
        response = client.post(
            "/api/v1/field-feedback",
            json={
                "run_ref": "r",
                "task_index": 0,
                "target": "X",
                "coordinates": "1, 2",
                "verified": False,
                "actual_gdv_local": None,
                "notes": "",
                "submitted_by": "ops",
            },
        )
    assert response.status_code == 200
    assert response.json()["rag_injected"] is False
    assert captured == []  # KB never touched


def test_feedback_route_recovers_from_kb_failure(tmp_path) -> None:
    """Rule of engagement: zero downtime. If the KB injection raises,
    the SQLite write still completes and the route returns 200 with
    `rag_injected: false`."""
    from fastapi.testclient import TestClient

    import src.api.app as app_module

    class _StubMem:
        def store_field_feedback(self, payload: dict[str, Any]) -> int:
            return 1

    class _BoomKB:
        def inject_human_correction(self, **kw: Any) -> bool:
            raise RuntimeError("FAISS write failed")

    with patch(
        "src.agentic_layer.graph.memory.get_memory_manager",
        return_value=_StubMem(),
    ), patch(
        "src.agentic_layer.rag_knowledge_base.CorporateKnowledgeBase",
        _BoomKB,
    ):
        client = TestClient(app_module.app)
        response = client.post(
            "/api/v1/field-feedback",
            json={
                "run_ref": "r",
                "task_index": 0,
                "target": "X",
                "coordinates": "1, 2",
                "verified": True,
                "actual_gdv_local": 100.0,
                "notes": "",
                "submitted_by": "ops",
            },
        )
    assert response.status_code == 200
    body = response.json()
    assert body["stored"] is True  # SQLite still wrote
    assert body["rag_injected"] is False  # RAG path failed gracefully


def test_feedback_route_parses_various_coordinate_formats(tmp_path) -> None:
    """The operator may type `"1.5, 103.7"`, `"1.5,103.7"`, or
    `"1.5; 103.7"` — all should parse to the same (lat, lon)."""
    from fastapi.testclient import TestClient

    import src.api.app as app_module

    class _StubMem:
        def store_field_feedback(self, payload: dict[str, Any]) -> int:
            return 1

    captured_lats: list[float | None] = []
    captured_lons: list[float | None] = []

    class _StubKBCtor:
        def inject_human_correction(self, **kw: Any) -> bool:
            captured_lats.append(kw.get("lat"))
            captured_lons.append(kw.get("lon"))
            return True

    with patch(
        "src.agentic_layer.graph.memory.get_memory_manager",
        return_value=_StubMem(),
    ), patch(
        "src.agentic_layer.rag_knowledge_base.CorporateKnowledgeBase",
        _StubKBCtor,
    ):
        client = TestClient(app_module.app)
        for coords in ("1.5, 103.7", "1.5,103.7", "1.5; 103.7"):
            client.post(
                "/api/v1/field-feedback",
                json={
                    "run_ref": "r",
                    "task_index": 0,
                    "target": "X",
                    "coordinates": coords,
                    "verified": True,
                    "actual_gdv_local": 10.0,
                    "notes": "",
                    "submitted_by": "ops",
                },
            )
    assert captured_lats == [1.5, 1.5, 1.5]
    assert captured_lons == [103.7, 103.7, 103.7]

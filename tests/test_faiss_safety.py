"""Phase 2 — FAISS pickle-deserialization gate (D-033)."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.runtime.faiss_safety import _REPO_ROOT, faiss_pickle_allowed


def test_auto_allows_trusted_cache_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REOS_FAISS_ALLOW_PICKLE", raising=False)
    assert faiss_pickle_allowed(_REPO_ROOT / "cache" / "faiss_index") is True


def test_auto_blocks_untrusted_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REOS_FAISS_ALLOW_PICKLE", raising=False)
    assert faiss_pickle_allowed(Path("/tmp/attacker/faiss_index")) is False


def test_never_blocks_even_trusted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REOS_FAISS_ALLOW_PICKLE", "0")
    assert faiss_pickle_allowed(_REPO_ROOT / "cache" / "faiss_index") is False


def test_always_allows_even_untrusted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REOS_FAISS_ALLOW_PICKLE", "1")
    assert faiss_pickle_allowed(Path("/tmp/attacker/faiss_index")) is True

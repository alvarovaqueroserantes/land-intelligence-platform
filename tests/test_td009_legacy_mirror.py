"""TD-009 — legacy flat-mirror deprecation tests.

Verifies the opt-out flag works end-to-end:

  • `REOS_DISABLE_LEGACY_MIRROR=1` makes `materialize_legacy_outputs` a no-op.
  • Default behavior (flag unset) still mirrors to the flat directories
    (preserves backward compat during the deprecation window).
  • A one-time `DeprecationWarning` is emitted on the first write when
    the flag is unset.
  • `snapshot_legacy_outputs` honors the same flag without touching the
    deprecated flat directories.
  • Static-analysis: no internal caller of the flat layout exists in
    `src/` (only ``materialize_legacy_outputs`` writes; nothing reads).
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import pytest

from src.config import runtime as runtime_module
from src.config.runtime import (
    _reset_legacy_mirror_deprecation_flag,
    build_run_context,
    legacy_mirror_disabled,
    materialize_legacy_outputs,
    snapshot_legacy_outputs,
)
from src.config.settings import config


REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Flag detection
# ---------------------------------------------------------------------------


def test_legacy_mirror_disabled_defaults_to_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REOS_DISABLE_LEGACY_MIRROR", raising=False)
    assert legacy_mirror_disabled() is False


def test_legacy_mirror_disabled_honors_truthy_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for value in ("1", "true", "True", "yes", "on", "enabled"):
        monkeypatch.setenv("REOS_DISABLE_LEGACY_MIRROR", value)
        assert legacy_mirror_disabled() is True, value


def test_legacy_mirror_disabled_rejects_garbage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REOS_DISABLE_LEGACY_MIRROR", "maybe")
    assert legacy_mirror_disabled() is False


# ---------------------------------------------------------------------------
# materialize_legacy_outputs behavior
# ---------------------------------------------------------------------------


def _seed_run_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Build a non-legacy RunContext in a tmp tree with one processed file."""
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.setattr(config.Paths, "DATA_RAW", tmp_path / "data" / "01_raw")
    monkeypatch.setattr(config.Paths, "DATA_INTERIM", tmp_path / "data" / "02_interim")
    monkeypatch.setattr(config.Paths, "DATA_PROCESSED", tmp_path / "data" / "03_processed")
    monkeypatch.setattr(config.Paths, "SCENARIOS_DIR", tmp_path / "data" / "scenarios")
    ctx = build_run_context(city_name="Test City", storage_mode="versioned")
    ctx.create_dirs()
    (ctx.processed_dir / "demo.json").write_text('{"ok": true}', encoding="utf-8")
    return ctx


def test_materialize_legacy_outputs_no_op_when_flag_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REOS_DISABLE_LEGACY_MIRROR", "1")
    ctx = _seed_run_context(tmp_path, monkeypatch)
    result = materialize_legacy_outputs(ctx)
    # No writes, no mappings.
    assert result == {}
    assert not (tmp_path / "data" / "03_processed").exists() or not any(
        (tmp_path / "data" / "03_processed").iterdir()
    )


def test_materialize_legacy_outputs_writes_when_flag_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("REOS_DISABLE_LEGACY_MIRROR", raising=False)
    _reset_legacy_mirror_deprecation_flag()
    ctx = _seed_run_context(tmp_path, monkeypatch)
    # Suppress the deprecation warning here; the next test asserts it.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        result = materialize_legacy_outputs(ctx)
    # The legacy mirror got the file.
    assert (tmp_path / "data" / "03_processed" / "demo.json").exists()
    assert any("demo.json" in path for path in result.keys())


def test_first_materialize_emits_deprecation_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("REOS_DISABLE_LEGACY_MIRROR", raising=False)
    _reset_legacy_mirror_deprecation_flag()
    ctx = _seed_run_context(tmp_path, monkeypatch)

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", DeprecationWarning)
        materialize_legacy_outputs(ctx)

    dep_warnings = [
        w for w in captured if issubclass(w.category, DeprecationWarning)
    ]
    assert dep_warnings, "Expected a DeprecationWarning on the first mirror write."
    assert re.search(r"TD-009", str(dep_warnings[0].message))


def test_deprecation_warning_only_emitted_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("REOS_DISABLE_LEGACY_MIRROR", raising=False)
    _reset_legacy_mirror_deprecation_flag()
    ctx = _seed_run_context(tmp_path, monkeypatch)

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", DeprecationWarning)
        materialize_legacy_outputs(ctx)
        materialize_legacy_outputs(ctx)
        materialize_legacy_outputs(ctx)

    dep_warnings = [
        w for w in captured if issubclass(w.category, DeprecationWarning)
        and "TD-009" in str(w.message)
    ]
    # Three writes, exactly one warning (idempotent once-flag).
    assert len(dep_warnings) == 1


# ---------------------------------------------------------------------------
# snapshot_legacy_outputs honors the same flag
# ---------------------------------------------------------------------------


def test_snapshot_legacy_outputs_short_circuits_when_flag_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REOS_DISABLE_LEGACY_MIRROR", "1")
    ctx = _seed_run_context(tmp_path, monkeypatch)
    # Seed the flat dir; with flag on, snapshot should NOT copy from it.
    (tmp_path / "data" / "01_raw").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "01_raw" / "from_flat.json").write_text("[]", encoding="utf-8")
    snapshot_legacy_outputs(ctx)
    assert not (ctx.raw_dir / "from_flat.json").exists()


# ---------------------------------------------------------------------------
# Static analysis — only one writer
# ---------------------------------------------------------------------------


def test_no_internal_callers_read_from_flat_mirror() -> None:
    """No `src/*` module (other than runtime.py, which owns the mirror)
    reads from `config.Paths.DATA_RAW` / `DATA_INTERIM` / `DATA_PROCESSED`.

    This is the core invariant that makes TD-009 safe: nothing reads
    from the flat mirror, so disabling the writes can never break a
    consumer. If a future caller starts reading the flat mirror, this
    test fires and the deprecation gets re-litigated."""
    src_root = REPO_ROOT / "src"
    offenders: list[str] = []
    pattern = re.compile(r"config\.Paths\.(DATA_RAW|DATA_INTERIM|DATA_PROCESSED)")
    for py_file in src_root.rglob("*.py"):
        if py_file.name == "runtime.py":
            continue  # owns the mirror — allowed
        text = py_file.read_text(encoding="utf-8")
        if pattern.search(text):
            offenders.append(str(py_file.relative_to(REPO_ROOT)))
    assert not offenders, (
        "The flat mirror is supposed to be write-only legacy. "
        f"Unexpected internal readers found: {offenders}"
    )


def test_no_internal_callers_reference_flat_directory_strings() -> None:
    """No `src/*` module (other than runtime.py / settings.py) references
    the bare `data/01_raw|02_interim|03_processed` directory prefix."""
    src_root = REPO_ROOT / "src"
    offenders: list[str] = []
    pattern = re.compile(r'["\']data/(?:01_raw|02_interim|03_processed)/')
    for py_file in src_root.rglob("*.py"):
        if py_file.name in {"runtime.py", "settings.py"}:
            continue
        text = py_file.read_text(encoding="utf-8")
        if pattern.search(text):
            offenders.append(str(py_file.relative_to(REPO_ROOT)))
    assert not offenders, (
        f"Internal modules still reference the flat directory layout: {offenders}"
    )

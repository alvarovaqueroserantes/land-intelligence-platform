from __future__ import annotations

import os as _real_os
from pathlib import Path
import shutil

from src.config import performance
from src.config.performance import prepare_machine_defaults


class _WindowsOs:
    """A stand-in for the ``os`` module that reports ``os.name == 'nt'``.

    ``prepare_machine_defaults`` short-circuits with reason ``"non_windows"``
    off Windows, so its env-skip / script-path branches only run when
    ``os.name == "nt"``. We patch the ``os`` reference *inside*
    ``src.config.performance`` (not the global module) so the Windows-only
    behaviour is exercised on any host — and, crucially, ``pathlib`` keeps
    using the real ``os`` module, so ``Path`` stays a ``PosixPath`` instead of
    flipping to a non-instantiable ``WindowsPath``. All other attributes
    delegate to the real ``os`` module.
    """

    name = "nt"

    def __getattr__(self, item):
        return getattr(_real_os, item)


def test_prepare_machine_defaults_skips_when_disabled(monkeypatch) -> None:
    monkeypatch.setattr(performance, "os", _WindowsOs())
    monkeypatch.setenv("REOS_SKIP_MACHINE_PREP", "1")

    result = prepare_machine_defaults(Path.cwd())

    assert result["attempted"] is False
    assert result["reason"] == "disabled_by_env"


def test_prepare_machine_defaults_reports_missing_script(monkeypatch) -> None:
    monkeypatch.setattr(performance, "os", _WindowsOs())
    monkeypatch.delenv("REOS_SKIP_MACHINE_PREP", raising=False)
    root = Path("cache") / "test_machine_prep_missing_script"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    result = prepare_machine_defaults(root)

    assert result["attempted"] is False
    assert result["reason"] == "script_unavailable"

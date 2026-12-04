"""Phase-0 security hardening regression guards.

Covers:
  - D-004: TLS verification is centralized + secure-by-default; no `verify=False`
    remains in executable source.
  - D-009: `run_ref` is validated against path traversal before it builds a
    filesystem path / drives `shutil.rmtree`.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.runtime.net import tls_verify

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# D-004 — TLS verification
# ---------------------------------------------------------------------------


def test_no_verify_false_in_executable_source() -> None:
    """No production code path may hard-code `verify=False`.

    `src/runtime/net.py` is exempted: it mentions the literal in its module
    docstring while defining the secure replacement.
    """
    offenders: list[str] = []
    for path in (REPO_ROOT / "src").rglob("*.py"):
        if path.name == "net.py" and path.parent.name == "runtime":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "verify=False" in text:
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert offenders == [], f"hard-coded verify=False found in: {offenders}"


def test_tls_verify_default_is_true(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REOS_VERIFY_SSL", raising=False)
    monkeypatch.delenv("REOS_CORP_CA_PEM", raising=False)
    assert tls_verify() is True


def test_tls_verify_refuses_disable_in_production(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REOS_ENV", "production")
    monkeypatch.setenv("REOS_VERIFY_SSL", "false")
    monkeypatch.delenv("REOS_CORP_CA_PEM", raising=False)
    with pytest.raises(RuntimeError):
        tls_verify()


def test_tls_verify_allows_disable_in_development(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REOS_ENV", "development")
    monkeypatch.setenv("REOS_VERIFY_SSL", "false")
    monkeypatch.delenv("REOS_CORP_CA_PEM", raising=False)
    assert tls_verify() is False


def test_tls_verify_corp_ca_takes_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REOS_ENV", "production")
    monkeypatch.setenv("REOS_VERIFY_SSL", "false")  # would otherwise raise
    monkeypatch.setenv("REOS_CORP_CA_PEM", "/etc/ssl/corp-ca.pem")
    assert tls_verify() == "/etc/ssl/corp-ca.pem"


# ---------------------------------------------------------------------------
# D-009 — run_ref path-traversal validation
# ---------------------------------------------------------------------------


def test_validate_run_ref_accepts_valid_ids() -> None:
    from src.api.service import validate_run_ref

    for ok in ("20260530T161057Z", "run_1", "a.b-c_2"):
        assert validate_run_ref(ok) == ok


@pytest.mark.parametrize(
    "bad",
    ["", "   ", "../etc", "..", "a/b", "a\\b", "foo/../bar", "; rm -rf"],
)
def test_validate_run_ref_rejects_traversal(bad: str) -> None:
    from fastapi import HTTPException

    from src.api.service import validate_run_ref

    with pytest.raises(HTTPException) as excinfo:
        validate_run_ref(bad)
    assert excinfo.value.status_code == 400

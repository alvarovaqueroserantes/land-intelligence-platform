"""Phase 3 — centralized verdict-marker extraction (D-012)."""
from __future__ import annotations

import pytest

from src.runtime import verdict_parse as V

_CFO = [("[proceed]", "PROCEED"), ("[halt]", "HALT")]
_CHEM = [("[haldane_fail]", "critical"), ("[confidence_fail]", "critical"),
         ("[critical]", "critical"), ("[warning]", "warning")]


@pytest.fixture(autouse=True)
def _clean():
    V.reset_missing_verdict_counts()
    yield
    V.reset_missing_verdict_counts()


# ── behavior-identical to the old substring chains ──────────────────────────


@pytest.mark.parametrize("content,expected", [
    ("Strong case. [PROCEED]", "PROCEED"),
    ("Too risky. [HALT]", "HALT"),
    ("Balanced analysis.", "CONDITIONAL"),          # no marker → default
])
def test_cfo_verdict_matches_old_behavior(content: str, expected: str) -> None:
    assert V.extract_labeled_verdict(content, _CFO, "CONDITIONAL", context="cfo", record_default=True) == expected


def test_cfo_precedence_proceed_before_halt() -> None:
    # Old code checked [proceed] first; preserve that precedence.
    assert V.extract_labeled_verdict("[proceed] ... [halt]", _CFO, "CONDITIONAL") == "PROCEED"


@pytest.mark.parametrize("content,expected", [
    ("Haldane breach [HALDANE_FAIL]", "critical"),
    ("Low confidence [CONFIDENCE_FAIL]", "critical"),
    ("[CRITICAL] issue", "critical"),
    ("minor [WARNING]", "warning"),
    ("All nominal.", "ok"),                          # no marker → ok (normal)
])
def test_chemistry_status_matches_old_behavior(content: str, expected: str) -> None:
    assert V.extract_labeled_verdict(content, _CHEM, "ok", context="chem") == expected


# ── observability of the silent fallback (the D-012 fix) ────────────────────


def test_missing_verdict_is_recorded_when_flagged() -> None:
    V.extract_labeled_verdict("no marker here", _CFO, "CONDITIONAL", context="cfo_agent", record_default=True)
    assert V.get_missing_verdict_counts().get("cfo_agent") == 1


def test_default_not_recorded_for_chemistry_ok() -> None:
    # Chemistry's "ok" default is the healthy case → must NOT inflate the counter.
    V.extract_labeled_verdict("all nominal", _CHEM, "ok", context="chemistry_agent", record_default=False)
    assert V.get_missing_verdict_counts() == {}

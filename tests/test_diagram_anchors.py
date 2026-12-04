"""P3.4 — Diagram-anchor regression test.

Mirrors the CI guard at ``scripts/ci_check_diagram_anchors.py`` inside the
pytest suite, so the legend in the LandIntel architecture diagram stays
in sync with the code even when contributors skip the CI step.

Locked-in P3 contract: the legend table maps every Mermaid node to a
file:line. If the symbol moves and the legend isn't updated, this test
fails — and so does the merge.

The diagram path is resolved by the guard itself (see
``_DIAGRAM_CANDIDATES`` in the script) so this test stays correct
through future doc-tree reorganisations.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.ci_check_diagram_anchors import (  # noqa: E402
    DIAGRAM,
    LINK_RE,
    _check_anchor,
    _extract_legend_block,
    main as run_guard,
)


def test_diagram_exists():
    assert DIAGRAM.is_file(), "LANDINTEL_ARCHITECTURE.md must exist"


def test_legend_block_non_empty():
    legend = _extract_legend_block(DIAGRAM.read_text(encoding="utf-8"))
    assert legend.strip(), "## 6. Legend section must exist and be non-empty"


def test_legend_anchors_resolve():
    legend = _extract_legend_block(DIAGRAM.read_text(encoding="utf-8"))
    anchors = [
        (m.group(1), int(m.group(2)) if m.group(2) else None)
        for m in LINK_RE.finditer(legend)
    ]
    assert anchors, "legend table must contain at least one (path[#Lnnn]) link"

    failures: list[tuple[str, int | None, str]] = []
    for path, line_no in anchors:
        ok, detail = _check_anchor(path, line_no)
        if not ok:
            failures.append((path, line_no, detail))

    assert not failures, "stale legend anchors:\n" + "\n".join(
        f"  {p}:{ln} — {detail}" if ln else f"  {p} — {detail}"
        for p, ln, detail in failures
    )


def test_ci_guard_main_exits_zero():
    assert run_guard([]) == 0


def test_link_regex_matches_expected_shapes():
    assert LINK_RE.search("[`src/foo.py:42`](../../src/foo.py#L42)")
    assert LINK_RE.search("[`src/foo.py`](../../src/foo.py)")
    assert not LINK_RE.search("[external](https://example.com)")


@pytest.mark.parametrize("missing_line", [10_000_000])
def test_check_anchor_rejects_past_eof(missing_line):
    ok, detail = _check_anchor("scripts/ci_check_diagram_anchors.py", missing_line)
    assert ok is False
    assert "past EOF" in detail


def test_check_anchor_rejects_missing_file():
    ok, detail = _check_anchor("does/not/exist.py", None)
    assert ok is False
    assert "file not found" in detail

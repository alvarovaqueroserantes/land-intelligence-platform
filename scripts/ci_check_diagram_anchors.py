#!/usr/bin/env python
"""P3 CI guard — assert every legend row in the architecture diagram resolves.

Parses the legend table of `reports/deliverable/LANDINTEL_ARCHITECTURE.md`
and verifies that every `(path#Lnnn)` (or bare `(path)`) reference points
to an existing file at an existing line. Fails with non-zero exit if any
anchor goes stale.

Locked-in P3 contract: the Mermaid diagrams are the contract, the legend
is the proof. If a symbol is renamed or moved without updating the
diagram, this guard catches it before merge.

Usage:
    python scripts/ci_check_diagram_anchors.py
    # exits 0 if every anchor resolves, 1 if any row is stale
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Diagram file moved into the deliverable-4 docs tree. We keep a small
# resolver instead of a constant so a future reorganisation can drop
# another candidate path without code churn.
_DIAGRAM_CANDIDATES: tuple[Path, ...] = (
    ROOT / "docs" / "deliverables" / "deliverable-4" / "landintel-architecture.md",
    ROOT / "reports" / "deliverable" / "LANDINTEL_ARCHITECTURE.md",
)


def _resolve_diagram_path() -> Path:
    for candidate in _DIAGRAM_CANDIDATES:
        if candidate.is_file():
            return candidate
    # Return the first candidate so the error message points at the
    # canonical location.
    return _DIAGRAM_CANDIDATES[0]


DIAGRAM = _resolve_diagram_path()

# Legend section starts at the H2 "## 6. Legend" heading and runs until
# the next H2 heading. We scan only within that window so links elsewhere
# in the document (intro, sub-diagram prose, footer) don't trip the guard.
LEGEND_HEADING_RE = re.compile(r"^\s*##\s+6\.\s+Legend\b", re.IGNORECASE)
NEXT_H2_RE        = re.compile(r"^\s*##\s+\d")

# A legend cell looks like:  [`src/foo.py:42`](../../src/foo.py#L42)
# We extract the (path, line) pair from the URL parens. The leading
# ``../`` count is depth-agnostic so the same regex matches whether the
# diagram lives at depth 2 (`reports/deliverable/...`) or depth 3
# (`docs/deliverables/deliverable-4/...`).
LINK_RE = re.compile(r"\((?:\.\./)+([^()#)\s]+)(?:#L(\d+))?\)")


def _extract_legend_block(text: str) -> str:
    lines = text.splitlines()
    start: int | None = None
    end: int | None = None
    for i, line in enumerate(lines):
        if start is None and LEGEND_HEADING_RE.match(line):
            start = i + 1
            continue
        if start is not None and NEXT_H2_RE.match(line) and i > start:
            end = i
            break
    if start is None:
        return ""
    return "\n".join(lines[start: end if end is not None else len(lines)])


def _check_anchor(path: str, line_no: int | None) -> tuple[bool, str]:
    """Return (ok, detail)."""
    rel = Path(path)
    abs_path = ROOT / rel
    if not abs_path.is_file():
        return False, f"file not found: {rel}"
    if line_no is None:
        return True, "file exists"
    try:
        with abs_path.open("r", encoding="utf-8") as fh:
            for current_line, content in enumerate(fh, start=1):
                if current_line == line_no:
                    stripped = content.rstrip("\n")
                    return True, f"line {line_no}: {stripped[:80]}"
        return False, f"line {line_no} past EOF (file has fewer lines)"
    except (OSError, UnicodeDecodeError) as exc:
        return False, f"unreadable: {exc!r}"


def main(argv: list[str] | None = None) -> int:
    _ = argv
    if not DIAGRAM.is_file():
        print(f"ci_check_diagram_anchors: diagram missing at {DIAGRAM.relative_to(ROOT)}")
        return 1

    text = DIAGRAM.read_text(encoding="utf-8")
    legend = _extract_legend_block(text)
    if not legend.strip():
        print("ci_check_diagram_anchors: legend section (## 6. Legend) is empty or missing")
        return 1

    anchors: list[tuple[str, int | None]] = []
    for match in LINK_RE.finditer(legend):
        path = match.group(1)
        line_no = int(match.group(2)) if match.group(2) else None
        anchors.append((path, line_no))

    if not anchors:
        print("ci_check_diagram_anchors: legend table parsed 0 anchors — table format may have drifted")
        return 1

    failures: list[tuple[str, int | None, str]] = []
    for path, line_no in anchors:
        ok, detail = _check_anchor(path, line_no)
        if not ok:
            failures.append((path, line_no, detail))

    if failures:
        print("ci_check_diagram_anchors: STALE ANCHORS in LANDINTEL_ARCHITECTURE.md legend")
        print()
        for path, line_no, detail in failures:
            anchor = f"{path}:{line_no}" if line_no is not None else path
            print(f"  {anchor}  →  {detail}")
        print()
        print(f"Total stale anchors: {len(failures)} / {len(anchors)}")
        print("Update reports/deliverable/LANDINTEL_ARCHITECTURE.md §6 with the new file:line.")
        return 1

    print(
        f"ci_check_diagram_anchors: clean — {len(anchors)} legend anchors all resolve."
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

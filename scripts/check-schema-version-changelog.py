#!/usr/bin/env python3
"""Phase 13 (G-24) — CI guard for schema_version changelog discipline.

Contract:

  • If `LANDINTEL_REGISTRY_SCHEMA_VERSION` in
    `src/agentic_layer/land_intel_agent.py` is set to a value, that exact
    value MUST appear as a row in
    `docs/architecture/registry-schema-changelog.md` §15.

  • If `KNOWN_SCHEMA_VERSIONS` in
    `src/agentic_layer/services/schema_version_validator.py` includes a
    version, that version MUST also have a §15 row (and the producer MUST
    include it in `KNOWN_SCHEMA_VERSIONS`).

  • The Python `KNOWN_SCHEMA_VERSIONS` and the TS counterpart in
    `frontend/src/lib/schemaVersion.ts` MUST be the same set of versions
    (consumer-side enforcement is symmetric).

Exit code 0 → all invariants hold. Non-zero → at least one invariant
broken; the printed lines tell the engineer exactly what to fix.

Wire as a CI step:

    python scripts/check-schema-version-changelog.py

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-24,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §16.3.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
AGENT_PATH = REPO_ROOT / "src" / "agentic_layer" / "land_intel_agent.py"
VALIDATOR_PATH = (
    REPO_ROOT / "src" / "agentic_layer" / "services" / "schema_version_validator.py"
)
PLAN_PATH = REPO_ROOT / "docs" / "architecture" / "registry-schema-changelog.md"
TS_VALIDATOR_PATH = REPO_ROOT / "frontend" / "src" / "lib" / "schemaVersion.ts"

# §15 registry-changelog table rows look like:
#   | 2.1.2 | 2026-05-10 | ... | Phase N |
CHANGELOG_ROW_RE = re.compile(
    r"^\|\s*(\d+\.\d+\.\d+)\s*\|", re.MULTILINE
)
PYTHON_TUPLE_VERSION_RE = re.compile(r'"(\d+\.\d+\.\d+)"')
TS_ARRAY_VERSION_RE = re.compile(r"'(\d+\.\d+\.\d+)'")


def _read(path: Path) -> str:
    if not path.exists():
        sys.exit(f"check-schema-version-changelog: missing required file: {path}")
    return path.read_text(encoding="utf-8")


def extract_producer_version() -> str:
    text = _read(AGENT_PATH)
    match = re.search(
        r'LANDINTEL_REGISTRY_SCHEMA_VERSION\s*=\s*"(\d+\.\d+\.\d+)"', text
    )
    if not match:
        sys.exit(
            "check-schema-version-changelog: could not find "
            "LANDINTEL_REGISTRY_SCHEMA_VERSION in land_intel_agent.py."
        )
    return match.group(1)


def extract_python_known_versions() -> list[str]:
    text = _read(VALIDATOR_PATH)
    block_match = re.search(
        r"KNOWN_SCHEMA_VERSIONS:\s*tuple\[str,\s*\.\.\.\]\s*=\s*\((.*?)\)",
        text,
        flags=re.DOTALL,
    )
    if not block_match:
        sys.exit(
            "check-schema-version-changelog: could not find "
            "KNOWN_SCHEMA_VERSIONS tuple in schema_version_validator.py."
        )
    return PYTHON_TUPLE_VERSION_RE.findall(block_match.group(1))


def extract_ts_known_versions() -> list[str]:
    text = _read(TS_VALIDATOR_PATH)
    block_match = re.search(
        r"KNOWN_SCHEMA_VERSIONS:\s*readonly\s+string\[\]\s*=\s*\[(.*?)\];",
        text,
        flags=re.DOTALL,
    )
    if not block_match:
        sys.exit(
            "check-schema-version-changelog: could not find "
            "KNOWN_SCHEMA_VERSIONS array in frontend/src/lib/schemaVersion.ts."
        )
    return TS_ARRAY_VERSION_RE.findall(block_match.group(1))


def extract_changelog_versions() -> set[str]:
    text = _read(PLAN_PATH)
    # Slice the text from the §15 heading downward so we don't accidentally
    # match version strings elsewhere in the doc.
    section_idx = text.find("## 15. Registry Changelog")
    if section_idx == -1:
        sys.exit(
            "check-schema-version-changelog: §15 Registry Changelog header not "
            "found in the registry schema changelog."
        )
    section_text = text[section_idx:]
    # Stop at the next top-level §-header.
    end_idx = section_text.find("\n## ", 1)
    if end_idx != -1:
        section_text = section_text[:end_idx]
    return set(CHANGELOG_ROW_RE.findall(section_text))


def main() -> int:
    failures: list[str] = []

    producer_version = extract_producer_version()
    python_known = extract_python_known_versions()
    ts_known = extract_ts_known_versions()
    changelog_versions = extract_changelog_versions()

    # 1. Producer version must have a §15 row.
    if producer_version not in changelog_versions:
        failures.append(
            f"FAIL: LANDINTEL_REGISTRY_SCHEMA_VERSION = {producer_version!r} "
            f"has no §15 Registry Changelog row in {PLAN_PATH.relative_to(REPO_ROOT)}. "
            f"Add a row before merging."
        )

    # 2. Every Python KNOWN_SCHEMA_VERSIONS entry must have a §15 row.
    for version in python_known:
        if version not in changelog_versions:
            failures.append(
                f"FAIL: schema_version_validator.KNOWN_SCHEMA_VERSIONS includes "
                f"{version!r} but §15 has no matching row."
            )

    # 3. Producer version must be in the Python KNOWN_SCHEMA_VERSIONS list.
    if producer_version not in python_known:
        failures.append(
            f"FAIL: producer emits schema_version={producer_version!r} but the "
            f"Python KNOWN_SCHEMA_VERSIONS list does not include it. Update "
            f"src/agentic_layer/services/schema_version_validator.py."
        )

    # 4. TS KNOWN_SCHEMA_VERSIONS must mirror Python KNOWN_SCHEMA_VERSIONS.
    if set(python_known) != set(ts_known):
        only_py = sorted(set(python_known) - set(ts_known))
        only_ts = sorted(set(ts_known) - set(python_known))
        details = []
        if only_py:
            details.append(f"present only in Python: {only_py}")
        if only_ts:
            details.append(f"present only in TS: {only_ts}")
        failures.append(
            "FAIL: KNOWN_SCHEMA_VERSIONS drift between Python validator and "
            f"frontend/src/lib/schemaVersion.ts — {'; '.join(details)}. The "
            "two lists must be identical so consumer-side enforcement is "
            "symmetric across MCP and the Decision Room."
        )

    if failures:
        for line in failures:
            print(line)
        print()
        print(
            "Reference: docs/architecture/registry-schema-changelog.md §15 + "
            "docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §16."
        )
        return 1

    print(
        f"OK: producer schema_version={producer_version}; "
        f"Python KNOWN_SCHEMA_VERSIONS={python_known}; "
        f"TS KNOWN_SCHEMA_VERSIONS={ts_known}; "
        f"§15 changelog versions={sorted(changelog_versions)}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

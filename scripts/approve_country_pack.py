#!/usr/bin/env python
"""S4.6 — CLI approval workflow for country-pack drafts.

Locked-in policy (2026-05-26 PO decision): unknown countries BLOCK the
pipeline. The bootstrap agent (S4.5) writes a draft to
`config/country_packs/_drafts/<ISO2>.yaml`; the operator reviews + approves
via this CLI, after which the pipeline accepts that anchor.

Usage:
    # Bootstrap + approve in one go
    python scripts/approve_country_pack.py BR

    # List every pending draft
    python scripts/approve_country_pack.py --list

    # Approve a specific draft (skip bootstrap)
    python scripts/approve_country_pack.py BR --no-bootstrap

    # Dry-run: show the YAML diff without prompting
    python scripts/approve_country_pack.py BR --dry-run

The CLI prints the YAML side-by-side, prompts per section, and on
operator approval moves the draft from `_drafts/<ISO2>.yaml` to
`<ISO2>.yaml` so the loader treats it as an approved pack.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agentic_layer.agents.country_pack_discovery_agent import (  # noqa: E402
    get_country_pack_discovery_agent,
)
from src.agentic_layer.services.country_pack import (  # noqa: E402
    list_approved_packs,
    list_draft_packs,
    pack_path,
)


# ── Helpers ────────────────────────────────────────────────────────────────


def _safe_rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def _read_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


# ── Sub-commands ───────────────────────────────────────────────────────────


def cmd_list(_args: argparse.Namespace) -> int:
    approved = list_approved_packs()
    drafts = list_draft_packs()
    print(f"Approved packs ({len(approved)}):")
    for iso in approved:
        print(f"  - {iso}")
    print()
    print(f"Drafts awaiting approval ({len(drafts)}):")
    for iso in drafts:
        path = pack_path(iso, in_drafts=True)
        print(f"  - {iso}  ({_safe_rel(path)})")
    if not drafts:
        print("  (none)")
    return 0


def cmd_approve(args: argparse.Namespace) -> int:
    iso = (args.iso or "").upper().strip()
    if not iso or len(iso) != 2:
        print(f"ERROR: invalid ISO-2 code: {args.iso!r}", file=sys.stderr)
        return 2

    # Already approved? Stop unless `--re-approve` is passed.
    approved_path = pack_path(iso)
    if approved_path.exists() and not args.re_approve:
        print(
            f"Country '{iso}' already has an approved pack at "
            f"{_safe_rel(approved_path)}. Pass --re-approve to overwrite.",
        )
        return 0

    # Bootstrap if no draft exists.
    draft_path = pack_path(iso, in_drafts=True)
    if not draft_path.exists() and not args.no_bootstrap:
        print(f"No draft for '{iso}' — running discovery agent...")
        agent = get_country_pack_discovery_agent()
        result = agent.discover(
            country_iso2=iso,
            country_name=args.country_name,
            country_iso3=args.country_iso3,
            write_draft=True,
        )
        if not result.success or result.draft_path is None:
            print(
                f"Bootstrap failed for '{iso}': "
                f"{result.warnings}", file=sys.stderr,
            )
            return 3
        draft_path = result.draft_path
        print(f"Draft written to {_safe_rel(draft_path)}")

    if not draft_path.exists():
        print(
            f"No draft at {_safe_rel(draft_path)}. Run without --no-bootstrap "
            f"to invoke the discovery agent first.", file=sys.stderr,
        )
        return 4

    draft = _read_yaml(draft_path)
    existing = _read_yaml(approved_path)

    # Dry-run: print + exit
    if args.dry_run:
        print()
        print(f"--- DRY RUN: {iso} ---")
        print(f"draft:    {_safe_rel(draft_path)}")
        print(f"approved: {_safe_rel(approved_path)} {'(exists)' if approved_path.exists() else '(new)'}")
        print()
        print("=== DRAFT PACK CONTENT (preview) ===")
        print(yaml.safe_dump(draft, sort_keys=False, allow_unicode=True)[:2000])
        return 0

    # Per-section approval flow
    print()
    print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f" Country-pack approval — {iso}")
    print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f" Draft:    {_safe_rel(draft_path)}")
    if approved_path.exists():
        print(f" Existing: {_safe_rel(approved_path)} (will be overwritten)")
    print()

    approved_sections: dict = {}
    section_order = (
        "schema_version", "country_iso2", "country_name",
        "currency", "border_pairs", "languages",
        "registries", "categories",
    )
    for key in section_order:
        if key not in draft:
            continue
        approved_sections[key] = _approve_section(
            key, draft[key], existing.get(key),
            auto_yes=args.yes,
        )

    # Carry the provenance block (audit trail) without prompting.
    if "_provenance" in draft:
        approved_sections["_provenance"] = draft["_provenance"]
    approved_sections.setdefault("_provenance", {})
    approved_sections["_provenance"]["approved_at_utc"] = _utc_now_iso()
    approved_sections["_provenance"]["approved_by"] = args.operator or "cli_operator"

    # Confirm + write.
    print()
    if not args.yes:
        confirm = input(f"Approve pack for '{iso}'? [y/N] ").strip().lower()
        if confirm != "y":
            print("Approval declined. Draft preserved.")
            return 5

    _write_yaml(approved_path, approved_sections)
    draft_path.unlink(missing_ok=True)
    print()
    print(f"✓ Approved pack written to {_safe_rel(approved_path)}")
    print(f"✓ Draft removed from {_safe_rel(draft_path)}")
    print(f"  Future runs anchored in {iso} will use this pack.")
    return 0


def _approve_section(
    key: str, draft_value, existing_value, *, auto_yes: bool,
):
    print()
    print(f"── Section: {key} ──")
    print(yaml.safe_dump({key: draft_value}, sort_keys=False, allow_unicode=True))
    if existing_value is not None and existing_value != draft_value:
        print(f"(existing approved pack had:)")
        print(yaml.safe_dump({key: existing_value}, sort_keys=False, allow_unicode=True))
    if auto_yes:
        return draft_value
    while True:
        choice = input(
            f"[A]ccept / [k]eep existing / [s]kip / [e]dit (write to file & re-run): "
        ).strip().lower()
        if choice in ("", "a", "y"):
            return draft_value
        if choice in ("k",) and existing_value is not None:
            return existing_value
        if choice == "s":
            return None
        if choice == "e":
            print("Edit the draft file manually, then re-run the CLI. Aborting.")
            sys.exit(6)
        print("Please enter A / k / s / e.")


def cmd_delete_draft(args: argparse.Namespace) -> int:
    iso = (args.iso or "").upper()
    path = pack_path(iso, in_drafts=True)
    if not path.exists():
        print(f"No draft at {_safe_rel(path)}")
        return 0
    if not args.yes:
        confirm = input(f"Delete draft for {iso}? [y/N] ").strip().lower()
        if confirm != "y":
            print("Skipped.")
            return 0
    path.unlink()
    print(f"Deleted {_safe_rel(path)}")
    return 0


# ── Utilities ──────────────────────────────────────────────────────────────


def _utc_now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


# ── CLI plumbing ───────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)

    # `approve_country_pack.py BR` style — default action
    parser.add_argument("iso", nargs="?", default=None,
                        help="ISO-3166 alpha-2 country code (e.g. BR, ID, VN).")
    parser.add_argument("--list", action="store_true",
                        help="List every approved pack + every draft.")
    parser.add_argument("--country-name", default=None,
                        help="Human-readable country name (drafting only).")
    parser.add_argument("--country-iso3", default=None,
                        help="ISO-3 code for FAOSTAT lookups (e.g. BRA, IDN).")
    parser.add_argument("--no-bootstrap", action="store_true",
                        help="Skip the discovery-agent bootstrap; require an existing draft.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the draft + planned changes; don't write.")
    parser.add_argument("--re-approve", action="store_true",
                        help="Overwrite an existing approved pack.")
    parser.add_argument("--yes", action="store_true",
                        help="Auto-accept every section + final confirm.")
    parser.add_argument("--operator", default=None,
                        help="Name to record in the approved pack's provenance block.")
    parser.add_argument("--delete-draft", action="store_true",
                        help="Delete a draft instead of approving it.")

    args = parser.parse_args(argv)

    if args.list:
        return cmd_list(args)
    if args.delete_draft:
        return cmd_delete_draft(args)
    if not args.iso:
        parser.print_help()
        return 1
    return cmd_approve(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

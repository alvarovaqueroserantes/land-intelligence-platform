"""S4.6 — approve_country_pack.py CLI tests."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.approve_country_pack as cli  # noqa: E402
from src.agentic_layer.services.country_pack import pack_path, reset_cache  # noqa: E402


@pytest.fixture(autouse=True)
def _cleanup():
    """Remove any draft/approved test packs left behind."""
    reset_cache()
    yield
    drafts_dir = ROOT / "config" / "country_packs" / "_drafts"
    approved_dir = ROOT / "config" / "country_packs"
    for iso in ("BR", "TT", "ZZ", "XX"):
        for d in (drafts_dir, approved_dir):
            p = d / f"{iso}.yaml"
            if p.exists():
                p.unlink()
    reset_cache()


# ── --list ────────────────────────────────────────────────────────────────


def test_list_includes_my_baseline(capsys):
    rc = cli.main(["--list"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "MY" in out


# ── Approval — dry-run with auto-bootstrap ────────────────────────────────


def test_dry_run_auto_bootstraps_when_no_draft(capsys):
    rc = cli.main(["TT", "--dry-run", "--country-iso3", "TTO", "--country-name", "Trinidad"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "DRY RUN" in out
    assert "TT" in out


def test_dry_run_without_bootstrap_fails_when_no_draft(capsys):
    rc = cli.main(["TT", "--dry-run", "--no-bootstrap"])
    captured = capsys.readouterr()
    assert rc != 0
    # The "No draft" message goes to stderr (CLI uses sys.stderr).
    assert "No draft" in (captured.out + captured.err)


# ── Approval — auto-yes accepts ──────────────────────────────────────────


def test_approve_with_yes_writes_approved_pack(capsys):
    rc = cli.main([
        "TT", "--yes", "--country-iso3", "TTO",
        "--country-name", "Trinidad and Tobago", "--operator", "ci_test",
    ])
    out = capsys.readouterr().out
    approved_path = pack_path("TT")
    draft_path = pack_path("TT", in_drafts=True)
    assert rc == 0
    assert "Approved pack written" in out
    assert approved_path.exists()
    assert not draft_path.exists()
    body = yaml.safe_load(approved_path.read_text())
    assert body["country_iso2"] == "TT"
    assert "_provenance" in body
    assert body["_provenance"]["approved_by"] == "ci_test"


def test_re_approve_requires_flag(capsys):
    cli.main(["TT", "--yes", "--country-iso3", "TTO"])
    capsys.readouterr()
    rc = cli.main(["TT", "--yes"])      # no --re-approve
    out = capsys.readouterr().out
    assert rc == 0
    assert "already has an approved pack" in out


def test_re_approve_with_flag_overwrites(capsys):
    cli.main(["TT", "--yes", "--country-iso3", "TTO"])
    capsys.readouterr()
    rc = cli.main(["TT", "--yes", "--re-approve", "--country-iso3", "TTO",
                   "--country-name", "T&T"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Approved pack written" in out


# ── Invalid input ─────────────────────────────────────────────────────────


def test_invalid_iso_returns_nonzero(capsys):
    rc = cli.main(["X"])
    assert rc != 0


def test_no_arg_prints_help(capsys):
    rc = cli.main([])
    out = capsys.readouterr().out
    assert rc != 0
    assert "usage" in out.lower() or "ISO" in out


# ── --delete-draft ────────────────────────────────────────────────────────


def test_delete_draft_removes_file(capsys):
    # Bootstrap a draft first.
    cli.main(["TT", "--dry-run", "--country-iso3", "TTO"])   # writes the draft
    capsys.readouterr()
    draft = pack_path("TT", in_drafts=True)
    assert draft.exists()
    rc = cli.main(["TT", "--delete-draft", "--yes"])
    assert rc == 0
    assert not draft.exists()


def test_delete_draft_noop_when_missing(capsys):
    rc = cli.main(["ZZ", "--delete-draft", "--yes"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "No draft" in out

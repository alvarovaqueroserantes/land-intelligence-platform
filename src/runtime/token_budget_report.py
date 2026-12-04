"""W12 — Token-budget report parser.

Reads a run's ``logs/workflow.jsonl`` plus the ``data/.llm_provider_status.json``
snapshot and produces a per-provider × per-model × per-stage breakdown
of token usage and cache-hit rate. Emitted into
``<run_dir>/manifests/token_budget_report.json``.

Used by the operator to track spend per run and identify expensive stages
that could benefit from the escalation router (Haiku → Sonnet only when
confidence < 0.6).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from src.config.logger import get_logger

logger = get_logger("TokenBudgetReport")


@dataclass
class StageUsage:
    provider: str = ""
    model: str = ""
    stage: str = ""
    calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cache_hits: int = 0
    failures: int = 0

    def total_tokens(self) -> int:
        return int(self.tokens_in) + int(self.tokens_out)

    def cache_hit_rate(self) -> float:
        return self.cache_hits / self.calls if self.calls else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "stage": self.stage,
            "calls": self.calls,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "total_tokens": self.total_tokens(),
            "cache_hits": self.cache_hits,
            "failures": self.failures,
            "cache_hit_rate": round(self.cache_hit_rate(), 3),
        }


@dataclass
class TokenBudgetReport:
    run_ref: str = ""
    workflow_jsonl_path: str | None = None
    stages: list[StageUsage] = field(default_factory=list)
    primary_provider: str = "claude"
    fallback_provider: str = "openai"

    def total_calls(self) -> int:
        return sum(s.calls for s in self.stages)

    def total_tokens(self) -> int:
        return sum(s.total_tokens() for s in self.stages)

    def cache_hits(self) -> int:
        return sum(s.cache_hits for s in self.stages)

    def cache_hit_rate(self) -> float:
        return self.cache_hits() / self.total_calls() if self.total_calls() else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0.0",
            "run_ref": self.run_ref,
            "workflow_jsonl_path": self.workflow_jsonl_path,
            "totals": {
                "calls": self.total_calls(),
                "tokens": self.total_tokens(),
                "cache_hits": self.cache_hits(),
                "cache_hit_rate": round(self.cache_hit_rate(), 3),
            },
            "by_stage": [s.to_dict() for s in self.stages],
        }


# ── Parser ──────────────────────────────────────────────────────────────────

def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def parse_workflow_jsonl(path: Path) -> dict[str, StageUsage]:
    """Aggregate ``workflow.token_usage`` events emitted via
    :func:`src.runtime.workflow_telemetry.emit_token_usage` into a
    {key → StageUsage} map keyed by ``provider|model|stage``.
    """
    buckets: dict[str, StageUsage] = {}
    for event in _iter_jsonl(path):
        if event.get("event") != "workflow.token_usage":
            continue
        payload = event.get("payload", {}) or {}
        provider = str(payload.get("provider", "unknown"))
        model = str(payload.get("model", "unknown"))
        stage = str(payload.get("stage", "unknown"))
        key = f"{provider}|{model}|{stage}"
        s = buckets.setdefault(
            key, StageUsage(provider=provider, model=model, stage=stage)
        )
        s.calls += int(payload.get("calls", 1))
        s.tokens_in += int(payload.get("tokens_in", 0))
        s.tokens_out += int(payload.get("tokens_out", 0))
        s.cache_hits += int(payload.get("cache_hits", 0))
        s.failures += int(payload.get("failures", 0))
    return buckets


def build_report(
    workflow_jsonl: Path,
    *,
    run_ref: str = "",
) -> TokenBudgetReport:
    """Build a complete TokenBudgetReport from a run's workflow.jsonl."""
    buckets = parse_workflow_jsonl(workflow_jsonl)
    report = TokenBudgetReport(
        run_ref=run_ref,
        workflow_jsonl_path=str(workflow_jsonl) if workflow_jsonl else None,
    )
    report.stages = sorted(buckets.values(), key=lambda s: s.total_tokens(), reverse=True)
    return report


def write_report(report: TokenBudgetReport, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return output_path


# ── CLI ─────────────────────────────────────────────────────────────────────

def _latest_run_dir(scenarios_root: Path) -> Path | None:
    """Pick the most-recent run across all scenarios."""
    candidates = []
    if not scenarios_root.exists():
        return None
    for slug_dir in scenarios_root.iterdir():
        runs_dir = slug_dir / "runs"
        if not runs_dir.exists():
            continue
        for run_dir in runs_dir.iterdir():
            if run_dir.is_dir():
                candidates.append(run_dir)
    return max(candidates, key=lambda p: p.stat().st_mtime, default=None)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Aggregate per-run token spend by provider × model × stage."
    )
    parser.add_argument("run_ref", nargs="?", default=None,
                        help="Run-ref directory under data/scenarios/<slug>/runs/. "
                             "If omitted, uses --latest.")
    parser.add_argument("--latest", action="store_true",
                        help="Use the most-recently-modified run across all scenarios.")
    parser.add_argument("--scenarios-root", default="data/scenarios",
                        help="Root of the scenarios directory (default: data/scenarios).")
    parser.add_argument("--json", action="store_true", help="Emit JSON; default human-readable.")
    args = parser.parse_args(argv)

    if args.latest:
        run_dir = _latest_run_dir(Path(args.scenarios_root))
        if run_dir is None:
            print("No runs found.")
            return 1
    elif args.run_ref:
        # Best-effort search across scenarios
        for slug_dir in Path(args.scenarios_root).iterdir():
            cand = slug_dir / "runs" / args.run_ref
            if cand.exists():
                run_dir = cand
                break
        else:
            print(f"Run ref '{args.run_ref}' not found.")
            return 1
    else:
        parser.print_help()
        return 2

    workflow_jsonl = run_dir / "logs" / "workflow.jsonl"
    report = build_report(workflow_jsonl, run_ref=run_dir.name)
    output_path = run_dir / "manifests" / "token_budget_report.json"
    write_report(report, output_path)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        d = report.to_dict()
        t = d["totals"]
        print(f"Run: {report.run_ref}")
        print(f"  Total calls       : {t['calls']:>10,}")
        print(f"  Total tokens      : {t['tokens']:>10,}")
        print(f"  Cache hits        : {t['cache_hits']:>10,}")
        print(f"  Cache hit rate    : {t['cache_hit_rate']:>10.1%}")
        print()
        print(f"{'PROVIDER':<10} {'MODEL':<22} {'STAGE':<24} {'CALLS':>6} {'TOKENS':>10}")
        for s in d["by_stage"]:
            print(f"{s['provider']:<10} {s['model']:<22} {s['stage']:<24} {s['calls']:>6} {s['total_tokens']:>10,}")
        print(f"\nReport written to: {output_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

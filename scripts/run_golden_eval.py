#!/usr/bin/env python
"""Run the swarm golden evaluation (MLflow-style scored report).

Runs the REAL hierarchical swarm against `tests/eval/golden/golden_dataset.json`,
scores each case (routing recall · tool coverage · model-policy · grounding · LLM-judge
correlation/confidence), prints a table, and writes a JSON report to
`data/runtime/golden_eval/`. Logs to MLflow when `mlflow` is installed.

Usage:
  python scripts/run_golden_eval.py                      # all cases
  python scripts/run_golden_eval.py --cases asset_simulation,kg_visualize_distribution
  python scripts/run_golden_eval.py --limit 3 --no-judge # quick/cheap subset
  python scripts/run_golden_eval.py --provider deepseek  # force all-DeepSeek
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

# Make `src` + the repo importable, and load .env for API keys.
_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))
try:
    from dotenv import load_dotenv

    load_dotenv(_REPO / ".env")
except Exception:  # noqa: BLE001
    pass

from tests.eval.golden.runner import aggregate, load_dataset, run_case  # noqa: E402


def _select(cases: list[dict], ids: str | None, limit: int | None) -> list[dict]:
    if ids:
        wanted = {c.strip() for c in ids.split(",") if c.strip()}
        cases = [c for c in cases if c["id"] in wanted]
    if limit:
        cases = cases[:limit]
    return cases


def _print_table(results) -> None:
    header = f"{'case':28} {'pass':4} {'wf':4} {'tool':4} {'mdl':3} {'grnd':4} {'corr':4} {'conf':4} {'s':>5}"
    print("\n" + header)
    print("-" * len(header))
    for r in results:
        if r.error:
            print(f"{r.id:28} ERR  {r.error[:60]}")
            continue
        print(
            f"{r.id:28} {'✓' if r.passed else '✗':4} "
            f"{r.workflow_recall:<4.2f} {r.tool_recall:<4.2f} {'ok' if r.model_policy_ok else 'no':3} "
            f"{r.grounding_score:<4.2f} {r.judge_correlation:<4.2f} {r.judge_confidence:<4.2f} {r.duration_s:>5.1f}"
        )


def _maybe_mlflow(dataset_name: str, results, agg: dict) -> None:
    try:
        import mlflow
    except Exception:  # noqa: BLE001
        return
    mlflow.set_experiment(f"golden:{dataset_name}")
    for r in results:
        with mlflow.start_run(run_name=r.id):
            mlflow.log_param("capability", r.capability)
            mlflow.log_param("query", r.query[:240])
            mlflow.log_param("engaged_workflows", ",".join(r.engaged_workflows))
            for k in ("workflow_recall", "agent_recall", "tool_recall", "grounding_score",
                      "judge_correlation", "judge_confidence", "duration_s"):
                mlflow.log_metric(k, float(getattr(r, k)))
            mlflow.log_metric("model_policy_ok", 1.0 if r.model_policy_ok else 0.0)
            mlflow.log_metric("passed", 1.0 if r.passed else 0.0)
    with mlflow.start_run(run_name="AGGREGATE"):
        for k, v in agg.items():
            if isinstance(v, (int, float)):
                mlflow.log_metric(k, float(v))
    print("  (logged to MLflow)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Swarm golden evaluation")
    ap.add_argument("--cases", default=None, help="comma-separated case ids to run")
    ap.add_argument("--limit", type=int, default=None, help="run only the first N cases")
    ap.add_argument("--provider", default="auto", help="auto | deepseek | claude")
    ap.add_argument("--no-judge", action="store_true", help="skip the LLM judge (cheaper)")
    ap.add_argument("--report-dir", default=str(_REPO / "data" / "runtime" / "golden_eval"))
    args = ap.parse_args()

    data = load_dataset()
    thresholds = data.get("thresholds", {})
    cases = _select(data["cases"], args.cases, args.limit)
    print(f"Golden eval '{data['name']}' v{data.get('version')} — {len(cases)} case(s), "
          f"provider={args.provider}, judge={not args.no_judge}")

    # Reuse one judge model across cases (cheaper).
    judge_model = None
    if not args.no_judge:
        try:
            from src.agentic_layer.claude_provider import build_claude_chat_model

            judge_model = build_claude_chat_model(model="claude-opus-4-8", temperature=0.0)
        except Exception as exc:  # noqa: BLE001
            print(f"  judge unavailable ({exc}); continuing without judge")

    results = []
    for case in cases:
        print(f"  running {case['id']} …", flush=True)
        results.append(run_case(
            case, thresholds, provider=args.provider,
            judge=not args.no_judge and judge_model is not None, judge_model=judge_model,
        ))

    agg = aggregate(results)
    _print_table(results)
    print("\nAGGREGATE:", json.dumps(agg, indent=2))

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    report = {"dataset": data["name"], "version": data.get("version"), "timestamp": ts,
              "provider": args.provider, "thresholds": thresholds,
              "aggregate": agg, "cases": [r.to_dict() for r in results]}
    report_path = report_dir / f"golden_{ts}.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nReport → {report_path}")
    _maybe_mlflow(data["name"], results, agg)

    return 0 if agg["passed"] == agg["cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

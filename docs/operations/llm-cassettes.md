# LLM Cassettes — Deterministic Offline Replay

**Last Updated:** 2026-06-16
**Audience:** engineers refactoring the agent path; CI maintainers.
**Source files:** `src/runtime/llm_cassette.py`, `src/agentic_layer/claude_provider.py` (`build_claude_chat_model`), `tests/test_llm_cassette.py`.

> **TL;DR** — LLM cassettes record real model responses once, then replay them deterministically so the full discovery → qualify → tribunal path runs offline in CI with no live API. The wrap is a no-op unless cassette mode is enabled, so dev/prod behaviour is unchanged. This is the safe-refactor unlock for the `land_intel_agent.py` god-file decomposition (D-011 / D-012 / D-051).

The god-file decomposition (and the deferred typed-verdict / structured-output
changes) must be validated by **behavior**, not source text, and without a live
API. LLM cassettes record real model responses once, then replay them
deterministically so the full discovery→qualify→tribunal path runs offline in CI.

## How it works
Every model is built through `claude_provider.build_claude_chat_model`, whose
return is wrapped by `src/runtime/llm_cassette.py:maybe_wrap`. That wrap is a
**no-op unless** cassette mode is enabled, so normal dev/prod behavior is
unchanged.

- `REOS_LLM_CASSETTE_MODE` = `off` (default) | `record` | `replay`
- `REOS_LLM_CASSETTE` = path to the cassette JSON

Recordings are keyed by a stable hash of (role, messages[, structured schema]),
and cover both `.invoke()` (string content) and `.with_structured_output().invoke()`
(Pydantic results, round-tripped via `model_dump`/`model_validate`).

## 1. Record once (against live providers — needs your keys)
```bash
export REOS_LLM_CASSETTE=cassettes/agent_region_a.json
export REOS_LLM_CASSETTE_MODE=record
# run a representative end-to-end agent flow, e.g. a small land-intel sweep
python -m src.pipeline_orchestrator --city "<your anchor>" ...
# (or drive the tribunal / qualify path you want to lock)
unset REOS_LLM_CASSETTE_MODE
```
Commit the resulting `cassettes/*.json` (responses only — no secrets).

## 2. Replay deterministically (offline, in CI)
```bash
export REOS_LLM_CASSETTE=cassettes/agent_region_a.json
export REOS_LLM_CASSETTE_MODE=replay
pytest tests/integration -q          # the decomposition's behavioral integration tests
```
A request with no recording raises `CassetteMiss` (so missing coverage is loud,
never silently mocked).

## 3. Why this unlocks the decomposition
With a recorded cassette, the 5,246-line `land_intel_agent.py` can be split
behind its facades and the 16 brittle `*_wiring.py` source-text tests replaced
with integration tests that assert the **registry/verdict output is unchanged**
across the refactor — the safe, verifiable path to D-011 / D-012 / D-051.

`make cassette-help` prints the commands. The mechanism itself is covered by
`tests/test_llm_cassette.py` (validated offline with a stand-in model).

## See Also

- Testing (docs-vault record, 2026-07-06) — the broader test inventory and CI gate.
- Remediation Handoff (docs-vault record of the WTB original, 2026-06-16) — why cassettes are the decomposition unlock (D-051).
- [Postgres Everywhere](postgres-everywhere.md) — the sibling deferred-live-step guide.
- [AI-Assistant Instructions](../contributing/ai-assistant-instructions.md) — operating rules for refactors.

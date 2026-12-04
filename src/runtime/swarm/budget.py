"""Autonomous Land Swarm — daily budget governor.

A 24/7 autonomous discovery loop is a money pump unless something bounds its
spend. ``BudgetGovernor`` enforces three complementary ceilings:

1. **Cost units** (the original gate) — the same currency the
   ``CostAwareRouter`` uses (google_places=2, brightdata=3-5, brave=1, free=0).
   :meth:`can_spend` / :meth:`record` pre-gate provider calls against
   ``daily_ceiling_units``.
2. **US dollars** (M2) — a real-money ledger fed by LLM telemetry
   (DeepSeek/Claude $) and provider $, with a **daily kill-switch**
   (:meth:`kill_switch_tripped`) that pauses the swarm when the day's spend
   crosses ``daily_usd_ceiling`` or any per-provider envelope.
3. **Per-run and per-cycle USD caps** (M10 Tier-1) — independent ceilings for
   the *current run* and *current cycle* that live alongside the daily ledger.
   :meth:`check_run_budget` / :meth:`check_cycle_budget` gate continuation;
   :meth:`record_run_cycle_usd` is called automatically by :meth:`record_usd`.

State is a tiny per-day JSON file (``budget_<YYYY-MM-DD>.json``) written
atomically and shared by all ledgers. The governor is deliberately
conservative: any error reading the ledger is treated as "spend not
authorised" / "kill-switch tripped" rather than fail-open.

In SHADOW mode the ceilings are typically 0, so :meth:`can_spend` returns False
for every positive request and the kill-switch never matters — the loop runs
but never spends.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.config.logger import get_logger

logger = get_logger("Swarm.Budget")


def _utc_day() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


class BudgetGovernor:
    """Per-day cost-unit + USD ceilings with a durable ledger + kill-switch."""

    def __init__(
        self,
        *,
        daily_ceiling_units: float,
        state_dir: Path,
        daily_usd_ceiling: float = 0.0,
        provider_usd_ceilings: dict[str, float] | None = None,
        telemetry_path: Path | None = None,
        run_budget_usd: float = 0.0,
        cycle_budget_usd: float = 0.0,
        usd_per_cost_unit: float = 0.0,
    ) -> None:
        self._ceiling = max(0.0, float(daily_ceiling_units))
        self._state_dir = Path(state_dir)
        self._usd_ceiling = max(0.0, float(daily_usd_ceiling))
        self._provider_usd_ceilings = {
            str(k): max(0.0, float(v)) for k, v in (provider_usd_ceilings or {}).items()
        }
        self._telemetry_path = Path(telemetry_path) if telemetry_path else None
        self._run_budget_usd = max(0.0, float(run_budget_usd))
        self._cycle_budget_usd = max(0.0, float(cycle_budget_usd))
        # Make the daily USD cap a HARD, near-real-time gate. The USD kill-switch
        # is only evaluated at cycle *start* and `spent_usd` is synced at cycle
        # *end*, so a single cycle (esp. the parallel fan-out) could overshoot the
        # dollar cap before the switch ever sees it — inside a cycle the only hard,
        # per-call gate is `try_spend` on the cost-UNIT ceiling. Deriving a unit
        # ceiling from the USD cap routes the dollar limit through that pre-gate so
        # spend stops at ~the cap in real time. Google dominates spend and units
        # track Google $ (`usd_per_cost_unit`); LLM $ is tiny and still caught by
        # the cycle-end kill-switch. Errs slightly conservative (a safe cap should).
        rate = max(0.0, float(usd_per_cost_unit))
        if self._usd_ceiling > 0 and rate > 0:
            usd_derived_units = self._usd_ceiling / rate
            self._ceiling = (
                usd_derived_units
                if self._ceiling <= 0
                else min(self._ceiling, usd_derived_units)
            )
        # M3 — serialize read-modify-write spend recording under parallel fan-out.
        self._lock = threading.RLock()

    @property
    def ceiling_units(self) -> float:
        return self._ceiling

    @property
    def usd_ceiling(self) -> float:
        return self._usd_ceiling

    @property
    def run_budget_usd(self) -> float:
        return self._run_budget_usd

    @property
    def cycle_budget_usd(self) -> float:
        return self._cycle_budget_usd

    # ── Ledger I/O (shared by units + USD + run/cycle) ────────────────

    def _ledger_path(self, day: str | None = None) -> Path:
        return self._state_dir / f"budget_{day or _utc_day()}.json"

    def _read_ledger(self) -> dict[str, Any]:
        path = self._ledger_path()
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception as exc:  # noqa: BLE001 — corrupt ledger handled by callers
            logger.warning("Could not read budget ledger %s: %s", path, exc)
            return {"__corrupt__": True}

    def _write_ledger(self, ledger: dict[str, Any]) -> None:
        self._state_dir.mkdir(parents=True, exist_ok=True)
        path = self._ledger_path()
        tmp = path.with_suffix(".json.tmp")
        ledger["day"] = _utc_day()
        ledger["ceiling_units"] = self._ceiling
        ledger["usd_ceiling"] = self._usd_ceiling
        ledger["updated_at"] = datetime.now(UTC).isoformat()
        tmp.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
        os.replace(tmp, path)  # atomic on POSIX

    def _flock_path(self) -> Path:
        return self._state_dir / "budget.lock"

    def _acquire_file_lock(self):
        """Return an open file object holding an exclusive flock, or None on Windows."""
        if sys.platform == "win32":
            return None  # os.replace is atomic on Windows; no fcntl available
        import fcntl
        self._state_dir.mkdir(parents=True, exist_ok=True)
        fh = open(self._flock_path(), "a")  # noqa: SIM115 — kept open intentionally
        fcntl.flock(fh, fcntl.LOCK_EX)
        return fh

    @staticmethod
    def _release_file_lock(fh) -> None:
        if fh is None:
            return
        import fcntl
        fcntl.flock(fh, fcntl.LOCK_UN)
        fh.close()

    # ── Cost-unit ledger (original gate; behaviour preserved) ─────────

    def spent_today(self) -> float:
        ledger = self._read_ledger()
        if ledger.get("__corrupt__"):
            return self._ceiling  # conservative: report fully spent
        try:
            return max(0.0, float(ledger.get("spent_units", 0.0)))
        except (TypeError, ValueError):
            return self._ceiling

    def remaining(self) -> float:
        return max(0.0, self._ceiling - self.spent_today())

    def can_spend(self, units: float) -> bool:
        """True only if ``units`` (a positive request) fits under the ceiling."""
        request = float(units)
        if request <= 0:
            return False
        return self.remaining() >= request

    def record(self, units: float) -> float:
        """Persist ``units`` of spend for today and return the new total.

        Refuses to record a request that would exceed the ceiling (the caller
        should have gated with :meth:`can_spend` first); returns the unchanged
        total in that case so spend can never silently overrun."""
        request = float(units)
        if request <= 0:
            return self.spent_today()
        with self._lock:
            ledger = self._read_ledger()
            current = (
                0.0
                if ledger.get("__corrupt__")
                else max(0.0, float(ledger.get("spent_units", 0.0) or 0.0))
            )
            if current + request > self._ceiling:
                logger.warning(
                    "Refusing to record %.2f units — would breach daily ceiling "
                    "(%.2f spent / %.2f cap).",
                    request,
                    current,
                    self._ceiling,
                )
                return current
            new_total = current + request
            ledger.pop("__corrupt__", None)
            ledger["spent_units"] = round(new_total, 4)
            self._write_ledger(ledger)
            return new_total

    def try_spend(self, units: float) -> bool:
        """Atomically gate **and** record ``units`` of spend under one lock.

        Returns True iff the request fit under the daily ceiling and was
        recorded; False otherwise. ``can_spend`` followed by ``record`` leaves a
        check-then-act gap that lets two concurrent desks/regions both pass the
        gate and overspend (only one ``record`` would then succeed, but the
        loser has *already* issued its paid call). Routing the live spend through
        this single critical section closes that race — a desk that loses the
        race is told "no" *before* it spends, not after."""
        request = float(units)
        if request <= 0:
            return False
        fh = self._acquire_file_lock()
        try:
            with self._lock:
                ledger = self._read_ledger()
                current = (
                    0.0
                    if ledger.get("__corrupt__")
                    else max(0.0, float(ledger.get("spent_units", 0.0) or 0.0))
                )
                if current + request > self._ceiling:
                    return False
                ledger.pop("__corrupt__", None)
                ledger["spent_units"] = round(current + request, 4)
                self._write_ledger(ledger)
                return True
        finally:
            self._release_file_lock(fh)

    # ── USD ledger (M2 — real money for the kill-switch) ──────────────

    def spent_usd_today(self) -> float:
        ledger = self._read_ledger()
        if ledger.get("__corrupt__"):
            return self._usd_ceiling or float("inf")  # conservative: trip the switch
        try:
            return max(0.0, float(ledger.get("spent_usd", 0.0) or 0.0))
        except (TypeError, ValueError):
            return self._usd_ceiling or float("inf")

    def spent_usd_by_provider(self) -> dict[str, float]:
        ledger = self._read_ledger()
        raw = ledger.get("usd_by_provider", {})
        if not isinstance(raw, dict):
            return {}
        out: dict[str, float] = {}
        for k, v in raw.items():
            try:
                out[str(k)] = float(v)
            except (TypeError, ValueError):
                continue
        return out

    def record_usd(self, usd: float, *, provider: str = "llm") -> float:
        """Add ``usd`` of real spend (from telemetry) under ``provider`` and
        return the new daily total. Unlike units, USD is *tracked* not
        pre-gated — the kill-switch is the gate.

        Also accrues against the run and cycle USD caps via
        :meth:`record_run_cycle_usd`, so per-run/cycle gating is automatic."""
        amount = float(usd)
        if amount <= 0:
            return self.spent_usd_today()
        with self._lock:
            ledger = self._read_ledger()
            ledger.pop("__corrupt__", None)
            current = max(0.0, float(ledger.get("spent_usd", 0.0) or 0.0))
            by_provider = ledger.get("usd_by_provider")
            if not isinstance(by_provider, dict):
                by_provider = {}
            prov_current = max(0.0, float(by_provider.get(provider, 0.0) or 0.0))
            new_total = round(current + amount, 6)
            by_provider[provider] = round(prov_current + amount, 6)
            ledger["spent_usd"] = new_total
            ledger["usd_by_provider"] = by_provider
            # Accrue against run + cycle counters in the same atomic write.
            run_current = max(0.0, float(ledger.get("run_spent_usd", 0.0) or 0.0))
            cycle_current = max(0.0, float(ledger.get("cycle_spent_usd", 0.0) or 0.0))
            ledger["run_spent_usd"] = round(run_current + amount, 6)
            ledger["cycle_spent_usd"] = round(cycle_current + amount, 6)
            self._write_ledger(ledger)
            return new_total

    def kill_switch_tripped(self) -> bool:
        """True when the day's USD spend has crossed the daily ceiling or any
        per-provider envelope — the swarm should pause. When no USD ceiling is
        configured (default 0), the kill-switch is inert (returns False)."""
        if self._usd_ceiling > 0 and self.spent_usd_today() >= self._usd_ceiling:
            logger.warning(
                "Daily USD kill-switch TRIPPED: %.4f spent / %.4f cap.",
                self.spent_usd_today(),
                self._usd_ceiling,
            )
            return True
        if self._provider_usd_ceilings:
            by_provider = self.spent_usd_by_provider()
            for provider, cap in self._provider_usd_ceilings.items():
                if cap > 0 and by_provider.get(provider, 0.0) >= cap:
                    logger.warning(
                        "Provider USD envelope TRIPPED for %s: %.4f spent / %.4f cap.",
                        provider,
                        by_provider.get(provider, 0.0),
                        cap,
                    )
                    return True
        return False

    # ── Run / cycle USD caps (M10 Tier-1) ─────────────────────────────

    def spent_usd_this_run(self) -> float:
        """USD spent so far in the current *run* (from the shared ledger)."""
        ledger = self._read_ledger()
        if ledger.get("__corrupt__"):
            return self._run_budget_usd or float("inf")
        try:
            return max(0.0, float(ledger.get("run_spent_usd", 0.0) or 0.0))
        except (TypeError, ValueError):
            return self._run_budget_usd or float("inf")

    def spent_usd_this_cycle(self) -> float:
        """USD spent so far in the current *cycle* (from the shared ledger)."""
        ledger = self._read_ledger()
        if ledger.get("__corrupt__"):
            return self._cycle_budget_usd or float("inf")
        try:
            return max(0.0, float(ledger.get("cycle_spent_usd", 0.0) or 0.0))
        except (TypeError, ValueError):
            return self._cycle_budget_usd or float("inf")

    def check_run_budget(self) -> bool:
        """True if the run is still under its USD cap (or no cap is set)."""
        if self._run_budget_usd <= 0:
            return True  # no cap → always under budget
        return self.spent_usd_this_run() < self._run_budget_usd

    def check_cycle_budget(self) -> bool:
        """True if the cycle is still under its USD cap (or no cap is set)."""
        if self._cycle_budget_usd <= 0:
            return True  # no cap → always under budget
        return self.spent_usd_this_cycle() < self._cycle_budget_usd

    def record_run_cycle_usd(self, usd: float) -> tuple[float, float]:
        """Add ``usd`` of spend to both the run-level and cycle-level counters
        and return ``(new_run_total, new_cycle_total)``. Never raises.

        Called automatically by :meth:`record_usd` so every dollar that hits the
        daily ledger also accrues against the run and cycle caps."""
        amount = float(usd)
        if amount <= 0:
            return (self.spent_usd_this_run(), self.spent_usd_this_cycle())
        with self._lock:
            ledger = self._read_ledger()
            ledger.pop("__corrupt__", None)
            run_current = max(0.0, float(ledger.get("run_spent_usd", 0.0) or 0.0))
            cycle_current = max(0.0, float(ledger.get("cycle_spent_usd", 0.0) or 0.0))
            new_run = round(run_current + amount, 6)
            new_cycle = round(cycle_current + amount, 6)
            ledger["run_spent_usd"] = new_run
            ledger["cycle_spent_usd"] = new_cycle
            self._write_ledger(ledger)
            return (new_run, new_cycle)

    def reset_run_cycle_counters(self) -> None:
        """Reset both run-level and cycle-level USD counters to zero.

        Call at the start of a new run. The cycle counter is typically also
        reset between cycles within a run (set it to 0 via the ledger)."""
        with self._lock:
            ledger = self._read_ledger()
            ledger.pop("__corrupt__", None)
            ledger["run_spent_usd"] = 0.0
            ledger["cycle_spent_usd"] = 0.0
            self._write_ledger(ledger)

    def reset_cycle_counter(self) -> None:
        """Reset only the cycle-level USD counter (between cycles within a run)."""
        with self._lock:
            ledger = self._read_ledger()
            ledger.pop("__corrupt__", None)
            ledger["cycle_spent_usd"] = 0.0
            self._write_ledger(ledger)

    # ── Telemetry bus (swarm_telemetry.jsonl) ─────────────────────────

    def emit_event(self, event: dict[str, Any]) -> None:
        """Append a structured telemetry event to the swarm telemetry bus
        (no-op when no telemetry_path is configured). Never raises."""
        if self._telemetry_path is None:
            return
        try:
            self._telemetry_path.parent.mkdir(parents=True, exist_ok=True)
            enriched = {"ts": datetime.now(UTC).isoformat(), **event}
            with self._telemetry_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(enriched) + "\n")
        except Exception as exc:  # noqa: BLE001 — telemetry must never break a run
            logger.debug("Swarm telemetry emit failed: %s", exc)

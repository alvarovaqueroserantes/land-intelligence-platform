"""W8 — Debt/equity financing schedule.

Builds an amortisation schedule for the debt portion of a project's
CAPEX. Two schedule types are supported:

* **linear** — principal paid in equal instalments after the grace period.
* **annuity** — constant period payment computed via the standard
  PMT(r, n, P) formula.

Both schedules support a grace period during which only interest accrues
(optionally capitalised onto principal at first repayment).

Public surface
==============
``FinancingSchedule`` — typed view of the debt schedule
``build_schedule(capex_eur, *, scenario, drawdown_year)`` — factory

Each schedule exposes:
    annual_interest(year) -> float
    annual_principal(year) -> float
    outstanding(year) -> float
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FinancingSchedule:
    drawdown_year: int            # year (DCF index) when debt is drawn
    principal_eur: float          # total debt raised at drawdown
    interest_pct: float           # cost of debt (decimal)
    tenor_y: int                  # repayment horizon, years (excl. grace)
    grace_y: int                  # interest-only years before principal repayment starts
    schedule_type: str            # "linear" | "annuity"
    capitalize_grace_interest: bool = False

    def __post_init__(self) -> None:
        if self.principal_eur < 0:
            object.__setattr__(self, "principal_eur", 0.0)
        if self.interest_pct < 0:
            object.__setattr__(self, "interest_pct", 0.0)
        if self.tenor_y < 0:
            object.__setattr__(self, "tenor_y", 0)
        if self.grace_y < 0:
            object.__setattr__(self, "grace_y", 0)
        if self.schedule_type not in ("linear", "annuity"):
            object.__setattr__(self, "schedule_type", "linear")

    # ── Derived ────────────────────────────────────────────────────────

    @property
    def first_repayment_year(self) -> int:
        return self.drawdown_year + max(self.grace_y, 0)

    @property
    def last_repayment_year(self) -> int:
        return self.first_repayment_year + max(self.tenor_y, 0) - 1

    @property
    def adjusted_principal(self) -> float:
        """Principal after optional grace-period interest capitalisation."""
        if not self.capitalize_grace_interest or self.grace_y <= 0:
            return self.principal_eur
        # Simple capitalisation: interest accrues on principal during grace
        return self.principal_eur * ((1.0 + self.interest_pct) ** self.grace_y)

    @property
    def annuity_payment(self) -> float:
        """PMT for an annuity schedule; 0 if no debt or no tenor."""
        if self.schedule_type != "annuity" or self.principal_eur <= 0 or self.tenor_y <= 0:
            return 0.0
        p = self.adjusted_principal
        r = self.interest_pct
        n = self.tenor_y
        if r == 0:
            return p / n
        return p * (r * (1.0 + r) ** n) / ((1.0 + r) ** n - 1.0)

    # ── Year-by-year breakdown ─────────────────────────────────────────

    def outstanding_at_start_of(self, year: int) -> float:
        """Outstanding principal at the start of ``year`` (after prior payments)."""
        if year < self.drawdown_year:
            return 0.0
        principal = self.adjusted_principal
        if year <= self.first_repayment_year:
            return principal
        # Walk forward year-by-year to compute the outstanding balance.
        balance = principal
        for y in range(self.first_repayment_year, year):
            balance = max(0.0, balance - self.annual_principal(y))
        return balance

    def annual_interest(self, year: int) -> float:
        """Interest payment in ``year``. During grace, only interest accrues
        (and is paid in cash unless capitalised); after grace, interest is
        computed on the start-of-year balance."""
        if self.principal_eur <= 0 or year < self.drawdown_year:
            return 0.0
        # Grace years: interest on full principal (paid as cash unless capitalised)
        if year < self.first_repayment_year:
            if self.capitalize_grace_interest:
                return 0.0
            return self.principal_eur * self.interest_pct
        if year > self.last_repayment_year:
            return 0.0
        return self.outstanding_at_start_of(year) * self.interest_pct

    def annual_principal(self, year: int) -> float:
        """Principal repayment in ``year``."""
        if self.principal_eur <= 0 or year < self.first_repayment_year or year > self.last_repayment_year:
            return 0.0
        if self.tenor_y <= 0:
            return 0.0
        if self.schedule_type == "linear":
            return self.adjusted_principal / self.tenor_y
        # annuity
        annuity = self.annuity_payment
        interest = self.outstanding_at_start_of(year) * self.interest_pct
        return max(0.0, annuity - interest)

    def total_debt_service(self, year: int) -> float:
        return self.annual_interest(year) + self.annual_principal(year)


def build_schedule(
    capex_eur: float,
    *,
    scenario: dict[str, Any],
    drawdown_year: int = 2,
) -> FinancingSchedule:
    """Construct a FinancingSchedule from a resolved scenario dict.

    Args:
        capex_eur: total project CAPEX (debt + equity sum to this).
        scenario: dict from ``resolve_financing_scenario(...)``. Required
            keys: ``debt_equity_ratio``, ``cost_of_debt_pct``,
            ``tenor_years``, ``grace_period_years``, ``schedule_type``.
        drawdown_year: DCF-index year when debt is drawn (defaults to 2,
            matching the legacy CAPEX_DEPLOY_YEAR).
    """
    ratio = float(scenario.get("debt_equity_ratio", 0.0) or 0.0)
    principal = max(0.0, float(capex_eur)) * max(0.0, min(1.0, ratio))
    return FinancingSchedule(
        drawdown_year=int(drawdown_year),
        principal_eur=principal,
        interest_pct=float(scenario.get("cost_of_debt_pct", 0.0) or 0.0),
        tenor_y=int(scenario.get("tenor_years", 0) or 0),
        grace_y=int(scenario.get("grace_period_years", 0) or 0),
        schedule_type=str(scenario.get("schedule_type", "linear")),
        capitalize_grace_interest=bool(scenario.get("capitalize_grace_interest", False)),
    )


def equity_eur(capex_eur: float, scenario: dict[str, Any]) -> float:
    """Convenience: equity portion = CAPEX × (1 - debt_equity_ratio)."""
    ratio = float(scenario.get("debt_equity_ratio", 0.0) or 0.0)
    return max(0.0, float(capex_eur)) * max(0.0, 1.0 - ratio)

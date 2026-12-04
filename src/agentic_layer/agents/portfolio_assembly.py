"""PortfolioAssemblyAgent — Genetic Algorithm portfolio optimizer (Sprint 4 / E15).

Selects the optimal K-site portfolio from all discovered modular housing candidates
and clusters, maximizing a multi-objective fitness function under a capital budget
constraint. Implements the E15 improvement from the research roadmap.

Fitness function (per portfolio P of K sites):
  fitness(P) = (
    w1 × sharpe_ratio(P)              +   # risk-adjusted return
    w2 × avg_modular_suitability(P)   +   # modular-specific fit
    w3 × (1 - size_deviation(P))      +   # portfolio balance
    w4 × avg_demand_score(P)          +   # market demand
    w5 × (1 - avg_correlation(P))         # geographic diversification
  )

Weights: w1=0.35, w2=0.25, w3=0.15, w4=0.15, w5=0.10

GA parameters:
  Population: 50 chromosomes (each = K-length index vector into candidates)
  Generations: up to 100 (early stop when |Δfitness| < 1e-5 for 5 gens)
  Selection: tournament (size 3)
  Crossover: two-point crossover on sorted chromosome (no duplicates)
  Mutation: swap two sites with probability 0.05 per gene
  Elitism: keep top-2 unchanged across generations

Budget constraint: sum(equity_required_eur) ≤ REOS_PORTFOLIO_BUDGET_EUR
                  (default: unconstrained, but reports budget utilization)

Output:
  state["optimal_portfolio"] — list of selected candidate/cluster dicts,
    ranked by individual fitness contribution.
  state["portfolio_summary"] — {total_equity_eur, total_capex_eur, portfolio_irr,
    portfolio_dscr, fitness_score, generation_count, sites_selected}.

Flag:  ``REOS_PORTFOLIO_ASSEMBLY_ENABLED`` (default "1").
Model: None — pure Python/numpy (numpy optional; falls back to pure Python).
"""
from __future__ import annotations

import math
import os
import random
from typing import Any

from src.agentic_layer.agents._land_stage_base import LandStageAgent
from src.config.logger import get_logger

logger = get_logger("PortfolioAssemblyAgent")

# ── GA hyperparameters ─────────────────────────────────────────────────────────
_POP_SIZE = 50
_MAX_GENS = 100
_CONVERGENCE_DELTA = 1e-5
_CONVERGENCE_PATIENCE = 5
_MUTATION_RATE = 0.05
_TOURNAMENT_SIZE = 3
_ELITE_K = 2

# ── Fitness weights ────────────────────────────────────────────────────────────
_W_SHARPE = 0.35
_W_MODULAR = 0.25
_W_BALANCE = 0.15
_W_DEMAND = 0.15
_W_DIVERSITY = 0.10

# ── Default portfolio K ────────────────────────────────────────────────────────
_DEFAULT_K = int(os.getenv("REOS_PORTFOLIO_K", "5"))
_BUDGET_EUR = float(os.getenv("REOS_PORTFOLIO_BUDGET_EUR", "0"))  # 0 = unconstrained


def _enabled() -> bool:
    return os.getenv("REOS_PORTFOLIO_ASSEMBLY_ENABLED", "1") in ("1", "true", "yes")


class PortfolioAssemblyAgent(LandStageAgent):
    """Genetic Algorithm portfolio optimizer for modular housing sites.

    Combines candidates + clusters into a single pool, scores each item,
    then runs the GA to find the optimal portfolio.
    """

    _agent_name = "portfolio_assembly"

    def __init__(self) -> None:
        super().__init__(rpm=120, daily_budget_usd=0.0)  # pure computation

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        if not _enabled():
            return {
                "optimal_portfolio": [],
                "portfolio_summary": {},
                "agent_reports": self._report(
                    status="skipped",
                    summary="Portfolio assembly disabled (REOS_PORTFOLIO_ASSEMBLY_ENABLED=0).",
                ),
            }

        candidates: list[dict[str, Any]] = state.get("land_candidates", []) or []
        clusters: list[dict[str, Any]] = state.get("clusters", []) or []
        demand_profile: dict[str, Any] = state.get("demand_profile") or {}

        # ── Build investable pool (candidates that passed modular suitability) ──
        pool = _build_pool(candidates, clusters)
        if len(pool) < 2:
            return {
                "optimal_portfolio": pool,
                "portfolio_summary": {"sites_selected": len(pool), "pool_too_small": True},
                "agent_reports": self._report(
                    status="ok",
                    summary=f"Portfolio assembly: pool too small ({len(pool)} items), returning all.",
                    data={"pool_size": len(pool)},
                ),
            }

        # ── Score each item ────────────────────────────────────────────────────
        scores = [_item_scores(item, demand_profile) for item in pool]

        # ── Run GA ────────────────────────────────────────────────────────────
        k = min(_DEFAULT_K, len(pool))
        best_portfolio, best_fitness, gens = _run_ga(pool, scores, k=k)

        # ── Budget constraint check ────────────────────────────────────────────
        total_equity = sum(
            _sf(item.get("financing_scenario", {}).get("equity_required_eur")) or
            _sf(item.get("modular_capex_profile", {}).get("total_capex_eur", 0)) or 0
            for item in best_portfolio
        )

        if _BUDGET_EUR > 0 and total_equity > _BUDGET_EUR:
            # Greedily remove lowest-fitness items until under budget
            best_portfolio = _budget_trim(best_portfolio, scores, pool, _BUDGET_EUR)
            total_equity = sum(
                _sf(item.get("financing_scenario", {}).get("equity_required_eur")) or 0
                for item in best_portfolio
            )

        # ── Portfolio-level metrics ────────────────────────────────────────────
        summary = _portfolio_metrics(best_portfolio, best_fitness, gens, total_equity)

        # Annotate each selected item
        for rank, item in enumerate(best_portfolio, start=1):
            item["portfolio_rank"] = rank
            item["in_optimal_portfolio"] = True

        logger.info(
            "PortfolioAssemblyAgent: k=%d selected from pool=%d, fitness=%.4f, gens=%d.",
            len(best_portfolio), len(pool), best_fitness, gens,
        )
        return {
            "optimal_portfolio": best_portfolio,
            "portfolio_summary": summary,
            "land_candidates": candidates,  # passthrough (with portfolio_rank annotations)
            "agent_reports": self._report(
                status="ok",
                summary=(
                    f"Portfolio: {len(best_portfolio)} sites selected from {len(pool)}, "
                    f"fitness={best_fitness:.4f}, {gens} generations."
                ),
                data=summary,
            ),
        }


# ── Pool building ─────────────────────────────────────────────────────────────

def _build_pool(
    candidates: list[dict[str, Any]],
    clusters: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Investable pool = viable candidates + multi-parcel clusters."""
    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    # Add clusters first (they represent land assemblies — higher priority)
    for c in clusters:
        cid = str(c.get("cluster_id", ""))
        if cid and cid not in seen_ids:
            items.append({**c, "_pool_type": "cluster"})
            seen_ids.add(cid)
            # Mark constituent candidates as already in a cluster
            for pid in c.get("candidate_ids", []):
                seen_ids.add(str(pid))

    # Add individual viable candidates not already absorbed into a cluster
    for c in candidates:
        if c.get("dropped_by_geo_audit"):
            continue
        if not (c.get("modular_suitable", True)):
            continue
        cid = str(c.get("candidate_id") or c.get("name", ""))
        if cid not in seen_ids:
            items.append({**c, "_pool_type": "candidate"})
            seen_ids.add(cid)

    return items


# ── Item scoring (pre-compute for GA) ─────────────────────────────────────────

def _item_scores(item: dict[str, Any], demand: dict[str, Any]) -> dict[str, float]:
    modular = _sf(
        item.get("modular_suitability_score")
        or item.get("assembly_potential")  # for clusters
    ) or 0.50

    # IRR from financing scenario or arbitrage
    irr = _sf((item.get("financing_scenario") or {}).get("equity_irr_pct")) or 0.0
    margin = _sf((item.get("arbitrage_analysis") or {}).get("gross_margin_pct")) or 0.0
    expected_return = max(irr, margin) / 100.0

    # Risk proxy: high construction risk → higher variance
    sv_risk = str((item.get("street_view_audit") or {}).get("construction_risk", "none"))
    risk_map = {"none": 0.05, "minor": 0.10, "major": 0.20, "disqualifying": 0.35, "unknown": 0.15}
    sigma = risk_map.get(sv_risk, 0.15)

    sharpe = expected_return / sigma if sigma > 0 else 0.0

    demand_score = _sf(demand.get("demand_score")) or 0.50

    lat = _sf(item.get("latitude") or item.get("centroid_lat") or item.get("lat")) or 0.0
    lon = _sf(item.get("longitude") or item.get("centroid_lon") or item.get("lon")) or 0.0

    return {
        "sharpe": sharpe,
        "modular": modular,
        "demand": demand_score,
        "lat": lat,
        "lon": lon,
    }


# ── GA ────────────────────────────────────────────────────────────────────────

def _run_ga(
    pool: list[dict[str, Any]],
    scores: list[dict[str, float]],
    k: int,
) -> tuple[list[dict[str, Any]], float, int]:
    n = len(pool)

    def fitness(chrom: list[int]) -> float:
        return _fitness(chrom, scores)

    # Initialize population: random K-subsets of the pool
    population: list[list[int]] = []
    for _ in range(_POP_SIZE):
        population.append(sorted(random.sample(range(n), k)))

    best_chrom = population[0]
    best_fit = fitness(best_chrom)
    no_improve = 0
    prev_best = -math.inf

    for gen in range(_MAX_GENS):
        # Evaluate
        ranked = sorted(population, key=fitness, reverse=True)
        current_best_fit = fitness(ranked[0])

        if current_best_fit > best_fit:
            best_fit = current_best_fit
            best_chrom = ranked[0][:]

        # Convergence check
        if abs(current_best_fit - prev_best) < _CONVERGENCE_DELTA:
            no_improve += 1
        else:
            no_improve = 0
        prev_best = current_best_fit

        if no_improve >= _CONVERGENCE_PATIENCE:
            logger.debug("GA converged at generation %d (fitness=%.6f).", gen, best_fit)
            return [pool[i] for i in best_chrom], best_fit, gen

        # Next generation
        next_gen: list[list[int]] = []
        # Elitism
        next_gen.extend(ranked[i][:] for i in range(min(_ELITE_K, len(ranked))))

        while len(next_gen) < _POP_SIZE:
            parent_a = _tournament(ranked, scores)
            parent_b = _tournament(ranked, scores)
            child = _crossover(parent_a, parent_b, n)
            child = _mutate(child, n)
            next_gen.append(child)

        population = next_gen

    return [pool[i] for i in best_chrom], best_fit, _MAX_GENS


def _fitness(chrom: list[int], scores: list[dict[str, float]]) -> float:
    if not chrom:
        return 0.0
    s = [scores[i] for i in chrom]

    # Sharpe: average of individual Sharpes (simplification; portfolio diversification handled separately)
    sharpe = sum(x["sharpe"] for x in s) / len(s)
    sharpe_norm = min(1.0, max(0.0, sharpe / 3.0))  # 3.0 = perfect Sharpe

    modular = sum(x["modular"] for x in s) / len(s)

    # Portfolio size balance: penalize portfolios skewed to one region
    lats = [x["lat"] for x in s if x["lat"] != 0]
    lons = [x["lon"] for x in s if x["lon"] != 0]
    balance = 1.0
    if len(lats) >= 2:
        lat_range = max(lats) - min(lats)
        lon_range = max(lons) - min(lons)
        balance = min(1.0, (lat_range + lon_range) / 2.0)  # higher range = more balanced

    demand = sum(x["demand"] for x in s) / len(s)

    # Geographic diversification: average pairwise distance / max distance
    diversity = _pairwise_diversity(s)

    return (
        _W_SHARPE * sharpe_norm
        + _W_MODULAR * modular
        + _W_BALANCE * balance
        + _W_DEMAND * demand
        + _W_DIVERSITY * diversity
    )


def _pairwise_diversity(scores: list[dict[str, float]]) -> float:
    if len(scores) < 2:
        return 0.0
    n = len(scores)
    total = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            lat1, lon1 = scores[i]["lat"], scores[i]["lon"]
            lat2, lon2 = scores[j]["lat"], scores[j]["lon"]
            if lat1 == 0 and lon1 == 0:
                continue
            d = _haversine_km(lat1, lon1, lat2, lon2)
            total += d
            count += 1
    if count == 0:
        return 0.0
    avg_km = total / count
    return min(1.0, avg_km / 100.0)  # 100 km avg = full diversity


def _tournament(ranked: list[list[int]], scores: list[dict[str, float]]) -> list[int]:
    contestants = random.sample(ranked, min(_TOURNAMENT_SIZE, len(ranked)))
    return max(contestants, key=lambda c: _fitness(c, scores))[:]


def _crossover(a: list[int], b: list[int], n: int) -> list[int]:
    """Two-point crossover producing a valid K-subset (no duplicates)."""
    k = len(a)
    # Merge genes from both parents, deduplicate, pick K
    combined = list(dict.fromkeys(a + b))
    if len(combined) >= k:
        return sorted(random.sample(combined, k))
    # Pad with random new indices if needed
    pool_idx = list(set(range(n)) - set(combined))
    random.shuffle(pool_idx)
    combined.extend(pool_idx[:k - len(combined)])
    return sorted(combined[:k])


def _mutate(chrom: list[int], n: int) -> list[int]:
    result = chrom[:]
    for i in range(len(result)):
        if random.random() < _MUTATION_RATE:
            # Swap with a random index not in the chromosome
            available = list(set(range(n)) - set(result))
            if available:
                result[i] = random.choice(available)
    return sorted(result)


def _budget_trim(
    portfolio: list[dict[str, Any]],
    scores: list[dict[str, float]],
    pool: list[dict[str, Any]],
    budget: float,
) -> list[dict[str, Any]]:
    """Remove lowest-fitness items until total equity ≤ budget."""
    result = list(portfolio)
    while result:
        total = sum(
            _sf((item.get("financing_scenario") or {}).get("equity_required_eur")) or 0
            for item in result
        )
        if total <= budget:
            break
        # Find index of worst item (by individual score)
        worst_idx = min(
            range(len(result)),
            key=lambda i: _item_scores(result[i], {}).get("sharpe", 0.0),
        )
        result.pop(worst_idx)
    return result


# ── Portfolio metrics ─────────────────────────────────────────────────────────

def _portfolio_metrics(
    portfolio: list[dict[str, Any]],
    fitness: float,
    gens: int,
    total_equity: float,
) -> dict[str, Any]:
    irrs = [
        _sf((item.get("financing_scenario") or {}).get("equity_irr_pct")) or 0.0
        for item in portfolio
    ]
    dscrs = [
        _sf((item.get("financing_scenario") or {}).get("dscr")) or 0.0
        for item in portfolio
    ]
    capex_total = sum(
        _sf((item.get("modular_capex_profile") or {}).get("total_capex_eur")) or 0
        for item in portfolio
    )
    avg_irr = sum(irrs) / len(irrs) if irrs else 0.0
    avg_dscr = sum(dscrs) / len(dscrs) if dscrs else 0.0

    return {
        "sites_selected": len(portfolio),
        "total_equity_eur": round(total_equity, 0),
        "total_capex_eur": round(capex_total, 0),
        "portfolio_irr_pct": round(avg_irr, 2),
        "portfolio_dscr": round(avg_dscr, 2),
        "fitness_score": round(fitness, 6),
        "generation_count": gens,
        "budget_utilization_pct": round(total_equity / _BUDGET_EUR * 100, 1) if _BUDGET_EUR > 0 else None,
    }


# ── Geometry ──────────────────────────────────────────────────────────────────

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return 2 * r * math.asin(math.sqrt(max(0.0, a)))


def _sf(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
        return f if f == f else None  # noqa: PLR0124
    except (TypeError, ValueError):
        return None


__all__ = ["PortfolioAssemblyAgent"]

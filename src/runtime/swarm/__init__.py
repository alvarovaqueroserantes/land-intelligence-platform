"""Platform LandIntel Asset-Class Swarm (experimental, OFF by default).

A *conductor* + per-asset-class *desks* that turn the platform's existing
building blocks (specialists, cross-run KG, Academy bus, RLAIF writeback) into
a 24/7 self-supervised discovery loop. Each desk owns one land asset class
(``industrial_land``, ``residential_land``, ``commercial_land``, …).

Phase 1 ships the conductor + the industrial-land desk in shadow mode: the loop
runs end-to-end, reads KG priors, and plans discovery, but spends nothing and
submits no jobs until an operator opts into live mode + a budget ceiling.

Gated by ``REOS_SWARM_ENABLED`` (default off) and ``REOS_SWARM_MODE`` (default
``shadow``). See docs/technical/autonomous-land-swarm.md.
"""

from __future__ import annotations

from src.runtime.swarm.asset_class_desk import AssetClassDesk
from src.runtime.swarm.audit_log import read_audit_log, record_audit_event
from src.runtime.swarm.budget import BudgetGovernor
from src.runtime.swarm.conductor import SwarmConductor
from src.runtime.swarm.config import SwarmConfig, SwarmMode
from src.runtime.swarm.discovery import JobBusDiscovery
from src.runtime.swarm.region_sampler import Region, RegionSampler
from src.runtime.swarm.schemas import (
    DeskCycleReport,
    DiscoveryPlan,
    SwarmCycleReport,
    WatchlistCell,
)

__all__ = [
    "AssetClassDesk",
    "BudgetGovernor",
    "DeskCycleReport",
    "DiscoveryPlan",
    "JobBusDiscovery",
    "Region",
    "read_audit_log",
    "record_audit_event",
    "RegionSampler",
    "SwarmConductor",
    "SwarmConfig",
    "SwarmCycleReport",
    "SwarmMode",
    "WatchlistCell",
]

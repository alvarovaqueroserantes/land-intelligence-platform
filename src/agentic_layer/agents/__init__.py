"""LandIntel agents — 5-step Discovery DAG + higher-order agents (ReAct, planner)."""
from src.agentic_layer.agents._land_stage_base import (
    LandStageAgent,
    TokenBucketRateLimiter,
)
from src.agentic_layer.agents.catalyst_scout import CatalystScoutAgent
from src.agentic_layer.agents.market_sweep import MarketSweepAgent
from src.agentic_layer.agents.geo_audit_vision import GeoAuditVisionAgent
from src.agentic_layer.agents.relational_kg_graft import (
    RelationalKGGraftAgent,
    parcel_uuid5,
)
from src.agentic_layer.agents.country_pack_discovery_agent import (
    CountryPackDiscoveryAgent,
    DiscoveryAction,
    DiscoveryResult,
    DiscoveryStep,
    discovery_agent_enabled,
    get_country_pack_discovery_agent,
)
from src.agentic_layer.agents.landintel_react_agent import (
    LandIntelReActAgent,
    ReActAction,
    ReActResult,
    ReActStep,
    get_landintel_react_agent,
)

def __getattr__(name: str):
    # ``TopologyVoidAgent`` lives in ``src.pipeline.spatial`` (Stage 2 reuses the
    # topology engine there). It's re-exported here for convenience, but imported
    # LAZILY: an eager import couples this package's __init__ to the pipeline
    # package and creates a circular import when the pipeline module is imported
    # first (it imports ``_land_stage_base`` from this package).
    if name == "TopologyVoidAgent":
        from src.pipeline.spatial.topology_void_detector import TopologyVoidAgent

        return TopologyVoidAgent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # LandIntel 5-step Discovery DAG
    "LandStageAgent",
    "TokenBucketRateLimiter",
    "CatalystScoutAgent",
    "TopologyVoidAgent",
    "MarketSweepAgent",
    "GeoAuditVisionAgent",
    "RelationalKGGraftAgent",
    "parcel_uuid5",
    # Higher-order agents
    "LandIntelReActAgent",
    "ReActAction",
    "ReActResult",
    "ReActStep",
    "get_landintel_react_agent",
    "CountryPackDiscoveryAgent",
    "DiscoveryAction",
    "DiscoveryResult",
    "DiscoveryStep",
    "discovery_agent_enabled",
    "get_country_pack_discovery_agent",
]

"""S4 — Country-bootstrap discovery tools.

Each tool exposes a single `lookup(...)` method that returns a typed
result the `CountryPackDiscoveryAgent` consumes. All tools are:

  - Stateless + cached via the same on-disk cache pattern as the
    universal entity resolver (7-day TTL by default).
  - Mockable via constructor `fetch_impl=...` injection so tests
    don't hit live endpoints.
  - Env-flag gated for safety — the master switch lives on the agent.
"""
from src.agentic_layer.agents.tools.eu_open_data_search import EuOpenDataTool
from src.agentic_layer.agents.tools.faostat_query import FaostatTool
from src.agentic_layer.agents.tools.isic_subtree_lookup import IsicSubtreeTool
from src.agentic_layer.agents.tools.open_data_portals import OpenDataPortalsTool
from src.agentic_layer.agents.tools.world_bank_query import WorldBankTool

__all__ = [
    "EuOpenDataTool",
    "FaostatTool",
    "IsicSubtreeTool",
    "OpenDataPortalsTool",
    "WorldBankTool",
]

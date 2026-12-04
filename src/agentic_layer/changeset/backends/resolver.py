"""Resolve the single :class:`MutationBackend` a change-set targets.

v1 rule: a change-set must target **one** backend. KG ops (``kg_entity`` /
``kg_edge``) route to the active KG store's backend (JSON / Neo4j / Postgres, via
the platform's own ``resolve_kg_backend`` + type probe); registry ops
(``candidate`` / ``portfolio_artifact``) route to the JSON registry backend. A
change-set that mixes the two is rejected at dry-run with a clear error.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.agentic_layer.changeset.backends.base import MultiBackendError, MutationBackend
from src.agentic_layer.changeset.ops import ChangeSet

_KG_ENTITIES = {"kg_entity", "kg_edge"}
_REGISTRY_ENTITIES = {"candidate", "portfolio_artifact"}


def _family(entity: str) -> str:
    if entity in _KG_ENTITIES:
        return "kg"
    if entity in _REGISTRY_ENTITIES:
        return "registry"
    raise MultiBackendError(f"unknown change entity {entity!r}")  # pragma: no cover


def _build_kg_backend(store: Any) -> MutationBackend:
    cls_name = type(store).__name__
    if cls_name == "PostgresKGStore":
        from src.agentic_layer.changeset.backends.kg_postgres import KGPostgresMutationBackend

        return KGPostgresMutationBackend(store)
    if cls_name == "Neo4jKGStore":
        from src.agentic_layer.changeset.backends.kg_neo4j import KGNeo4jMutationBackend

        return KGNeo4jMutationBackend(store)
    # Default: the JSON KGStore (and anything test-injected that quacks like it).
    from src.agentic_layer.changeset.backends.kg_json import KGJsonMutationBackend

    return KGJsonMutationBackend(store)


def resolve_backend_for_changeset(
    cs: ChangeSet,
    *,
    kg_store: Any | None = None,
    registry_path: str | Path | None = None,
) -> MutationBackend:
    families = {_family(op.entity) for op in cs.ops}
    if len(families) != 1:
        raise MultiBackendError(
            "A change-set must target a single backend; this set spans "
            f"{sorted(families)}. Split it into one change-set per backend."
        )
    family = next(iter(families))
    if family == "kg":
        store = kg_store
        if store is None:
            from src.agentic_layer.services.kg_store import get_default_kg_store

            store = get_default_kg_store()
        return _build_kg_backend(store)
    # registry
    from src.agentic_layer.changeset.backends.registry_json import RegistryJsonMutationBackend

    return RegistryJsonMutationBackend(registry_path)


__all__ = ["resolve_backend_for_changeset"]

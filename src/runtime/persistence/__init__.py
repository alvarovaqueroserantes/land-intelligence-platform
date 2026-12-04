"""Persistence adapters for production read models."""

from src.runtime.persistence.postgres import PostgresPersistence, POSTGRES_SCHEMA_SQL

__all__ = ["POSTGRES_SCHEMA_SQL", "PostgresPersistence"]


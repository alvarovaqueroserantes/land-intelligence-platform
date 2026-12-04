"""H2.B — Entity Valuation Knowledge Graph (GraphRAG-style persistence).

Persists verified `(owner/developer, valuation, source, confidence, citation)`
tuples across runs so future runs can answer "what is owner X's parcel
valuation / development potential?" without re-extracting from the web.

NOTE: the SQL column names (`estimated_gdv`, `valuation_tier`) are kept
as the stable on-disk schema + cross-module contract; in the land domain they
carry a gross development value (GDV) estimate and its provenance tier.
TODO(land): deep-rename the columns once a schema migration is in place.

Storage:
  - SQLite (default, zero-deps, file-based) at
    `data/.cache/entity_capacity_kg.sqlite3`.
  - Postgres (optional, opt-in via REOS_ENTITY_CAPACITY_KG_BACKEND=postgres)
    sharing the existing DATABASE_URL from the project settings.

Schema:
  CREATE TABLE entity_capacity_kg (
    canonical_name      TEXT,
    h3_r10_cell         TEXT,
    category            TEXT,
    estimated_gdv REAL,
    confidence          REAL,
    valuation_tier      TEXT,
    citation            TEXT,
    sources             TEXT,           -- JSON list of registries
    first_seen_utc      TEXT,
    last_seen_utc       TEXT,
    run_ref             TEXT,
    PRIMARY KEY (canonical_name, h3_r10_cell, category)
  )

Ingestion is idempotent: the same `(canonical_name, h3_cell, category)`
triple is upserted, keeping the highest-confidence record on the
WEB_EVIDENCE_CITED → PUBLIC_REGISTRY_LOOKUP → SCALED_ESTIMATE ladder.

The seed-on-load path returns the best prior record for a candidate.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from src.config.logger import get_logger
from src.config.settings import config

logger = get_logger("EntityCapacityKG")

DEFAULT_DB_FILENAME = "data/.cache/entity_capacity_kg.sqlite3"

# Tier priority (higher index ⇒ stronger provenance).
_TIER_RANK: dict[str, int] = {
    "no_info_extracted":      0,
    "scaled_estimate":        1,
    "density_model":          1,
    "industry_code_inferred": 2,
    "satellite_size_proxy":   2,
    "public_registry_lookup": 3,
    "inventory_gdv":   4,
    "web_evidence_cited":     5,
}


# ── S2 v2 migration — universal-ID columns ────────────────────────────────


def _migration_v2_universal_ids(conn: sqlite3.Connection) -> None:
    """Add 4 nullable columns for universal operator IDs.

    All ADDs are idempotent via try/except on `sqlite3.OperationalError`
    ("duplicate column name"), so re-running on an already-migrated DB
    is a no-op. The index is wrapped in `IF NOT EXISTS`.
    """
    add_cols = [
        ("wikidata_qid",       "TEXT"),
        ("opencorporates_id",  "TEXT"),
        ("gleif_lei",          "TEXT"),
        ("ror_id",             "TEXT"),
    ]
    for col, col_type in add_cols:
        try:
            conn.execute(f"ALTER TABLE entity_capacity_kg ADD COLUMN {col} {col_type}")
        except sqlite3.OperationalError as exc:
            # Column already exists — idempotent skip.
            if "duplicate column name" not in str(exc).lower():
                raise
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_entity_capacity_wikidata_qid "
        "ON entity_capacity_kg(wikidata_qid)"
    )


# Module-level migration registry — appended to as the schema evolves.
# Imported by `EntityCapacityKG._apply_migrations()`.
def _build_migrations():
    from src.agentic_layer.services.schema_migrations import Migration
    return (
        Migration(
            version=2,
            name="universal_ids",
            description="Add wikidata_qid + opencorporates_id + gleif_lei + ror_id columns.",
            apply=_migration_v2_universal_ids,
        ),
    )


_MIGRATIONS = _build_migrations()


@dataclass(frozen=True)
class CapacityRecord:
    """One row in the entity capacity KG."""
    canonical_name: str
    h3_r10_cell: str
    category: str
    estimated_gdv: float
    confidence: float
    valuation_tier: str
    citation: str | None
    sources: tuple[str, ...]
    first_seen_utc: str
    last_seen_utc: str
    run_ref: str
    # S2 — Universal Entity Resolver (additive, nullable).
    # All four IDs are independent: an entity may have a Wikidata Q-number
    # but no LEI, etc. The resolver fills them in opportunistically.
    wikidata_qid: str | None = None
    opencorporates_id: str | None = None
    gleif_lei: str | None = None
    ror_id: str | None = None


class EntityCapacityKG:
    """Singleton-style entity capacity store. Thread-safe via a single
    write lock; SQLite's connection-per-thread handles reads.
    """

    _SCHEMA = """
        CREATE TABLE IF NOT EXISTS entity_capacity_kg (
            canonical_name         TEXT NOT NULL,
            h3_r10_cell            TEXT NOT NULL,
            category               TEXT NOT NULL,
            estimated_gdv  REAL NOT NULL,
            confidence             REAL NOT NULL,
            valuation_tier         TEXT NOT NULL,
            citation               TEXT,
            sources                TEXT NOT NULL DEFAULT '[]',
            first_seen_utc         TEXT NOT NULL,
            last_seen_utc          TEXT NOT NULL,
            run_ref                TEXT NOT NULL,
            PRIMARY KEY (canonical_name, h3_r10_cell, category)
        );
        CREATE INDEX IF NOT EXISTS idx_entity_capacity_name ON entity_capacity_kg(canonical_name);
        CREATE INDEX IF NOT EXISTS idx_entity_capacity_h3 ON entity_capacity_kg(h3_r10_cell);
        CREATE INDEX IF NOT EXISTS idx_entity_capacity_category ON entity_capacity_kg(category);
    """

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or self._default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()
        self._ensure_schema()
        # S2 — Apply versioned migrations after the base schema exists.
        self._apply_migrations()

    @staticmethod
    def _default_db_path() -> Path:
        override = os.getenv("REOS_ENTITY_CAPACITY_KG_PATH")
        if override:
            return Path(override).expanduser().resolve()
        return config.Paths.BASE_DIR / DEFAULT_DB_FILENAME

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(self._SCHEMA)

    def _apply_migrations(self) -> None:
        """S2 — Apply every pending versioned migration."""
        from src.agentic_layer.services.schema_migrations import apply_all
        with self._write_lock, self._connect() as conn:
            apply_all(conn, db_path=self.db_path, migrations=_MIGRATIONS)

    # ── Public API ────────────────────────────────────────────────────────

    def upsert(
        self,
        *,
        canonical_name: str,
        h3_r10_cell: str,
        category: str,
        estimated_gdv: float,
        confidence: float,
        valuation_tier: str,
        citation: str | None,
        sources: Iterable[str] = (),
        run_ref: str = "unknown",
        # S2 — Universal Entity Resolver IDs (optional).
        wikidata_qid: str | None = None,
        opencorporates_id: str | None = None,
        gleif_lei: str | None = None,
        ror_id: str | None = None,
    ) -> CapacityRecord:
        """Insert or update one entity capacity record.

        Conflict resolution: keep the row whose `valuation_tier` has the
        higher tier rank. On equal tier, keep the higher confidence.
        On equal confidence, prefer the newer record (last write wins).

        Universal IDs (wikidata_qid, opencorporates_id, gleif_lei, ror_id)
        are merged additively: existing non-NULL values are preserved,
        new non-NULL values overwrite NULL slots. This means an ID
        established in run-1 survives a run-2 upsert that didn't
        rediscover it.
        """
        now_utc = datetime.now(timezone.utc).isoformat()
        new_rank = _TIER_RANK.get(valuation_tier, 0)
        new_conf = float(confidence)
        sources_json = json.dumps(list(sources))

        # Final values that survive merge — start with the new ones; on
        # the conflict path we override with the kept (stronger) values.
        kept_wikidata_qid = wikidata_qid
        kept_opencorporates_id = opencorporates_id
        kept_gleif_lei = gleif_lei
        kept_ror_id = ror_id

        with self._write_lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM entity_capacity_kg WHERE canonical_name=? AND h3_r10_cell=? AND category=?",
                (canonical_name, h3_r10_cell, category),
            ).fetchone()

            if row is None:
                conn.execute(
                    "INSERT INTO entity_capacity_kg "
                    "(canonical_name, h3_r10_cell, category, estimated_gdv, "
                    " confidence, valuation_tier, citation, sources, first_seen_utc, "
                    " last_seen_utc, run_ref, "
                    " wikidata_qid, opencorporates_id, gleif_lei, ror_id) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        canonical_name, h3_r10_cell, category,
                        float(estimated_gdv), new_conf,
                        valuation_tier, citation, sources_json,
                        now_utc, now_utc, run_ref,
                        wikidata_qid, opencorporates_id, gleif_lei, ror_id,
                    ),
                )
                first_seen = now_utc
            else:
                old_rank = _TIER_RANK.get(row["valuation_tier"], 0)
                old_conf = float(row["confidence"])
                first_seen = row["first_seen_utc"]
                # Merge universal IDs: prefer existing non-NULL.
                row_keys = row.keys()
                old_wiki = row["wikidata_qid"] if "wikidata_qid" in row_keys else None
                old_oc = row["opencorporates_id"] if "opencorporates_id" in row_keys else None
                old_gleif = row["gleif_lei"] if "gleif_lei" in row_keys else None
                old_ror = row["ror_id"] if "ror_id" in row_keys else None
                merged_wikidata_qid = old_wiki or wikidata_qid
                merged_opencorporates_id = old_oc or opencorporates_id
                merged_gleif_lei = old_gleif or gleif_lei
                merged_ror_id = old_ror or ror_id

                # Decide whether to overwrite the gdv block.
                if new_rank > old_rank or (
                    new_rank == old_rank and new_conf >= old_conf
                ):
                    conn.execute(
                        "UPDATE entity_capacity_kg SET "
                        "estimated_gdv=?, confidence=?, valuation_tier=?, "
                        "citation=?, sources=?, last_seen_utc=?, run_ref=?, "
                        "wikidata_qid=?, opencorporates_id=?, gleif_lei=?, ror_id=? "
                        "WHERE canonical_name=? AND h3_r10_cell=? AND category=?",
                        (
                            float(estimated_gdv), new_conf,
                            valuation_tier, citation, sources_json,
                            now_utc, run_ref,
                            merged_wikidata_qid, merged_opencorporates_id,
                            merged_gleif_lei, merged_ror_id,
                            canonical_name, h3_r10_cell, category,
                        ),
                    )
                else:
                    # Keep the stronger gdv record; still let universal IDs
                    # get filled in (additively) so a weaker upsert that knew
                    # the QID can persist that knowledge.
                    conn.execute(
                        "UPDATE entity_capacity_kg SET "
                        "last_seen_utc=?, "
                        "wikidata_qid=?, opencorporates_id=?, gleif_lei=?, ror_id=? "
                        "WHERE canonical_name=? AND h3_r10_cell=? AND category=?",
                        (
                            now_utc,
                            merged_wikidata_qid, merged_opencorporates_id,
                            merged_gleif_lei, merged_ror_id,
                            canonical_name, h3_r10_cell, category,
                        ),
                    )
                    estimated_gdv = row["estimated_gdv"]
                    confidence = row["confidence"]
                    valuation_tier = row["valuation_tier"]
                    citation = row["citation"]
                    sources_json = row["sources"]
                    new_conf = float(row["confidence"])

                kept_wikidata_qid = merged_wikidata_qid
                kept_opencorporates_id = merged_opencorporates_id
                kept_gleif_lei = merged_gleif_lei
                kept_ror_id = merged_ror_id

        return CapacityRecord(
            canonical_name=canonical_name,
            h3_r10_cell=h3_r10_cell,
            category=category,
            estimated_gdv=float(estimated_gdv),
            confidence=float(new_conf),
            valuation_tier=str(valuation_tier),
            citation=citation,
            sources=tuple(json.loads(sources_json)) if sources_json else (),
            first_seen_utc=first_seen,
            last_seen_utc=now_utc,
            run_ref=run_ref,
            wikidata_qid=kept_wikidata_qid,
            opencorporates_id=kept_opencorporates_id,
            gleif_lei=kept_gleif_lei,
            ror_id=kept_ror_id,
        )

    def seed_from_kg(
        self, candidate: dict[str, Any]
    ) -> CapacityRecord | None:
        """Return the best prior record for this candidate.

        Resolution: try `(canonical_name, h3_r10, category)` first. On
        miss, try `(canonical_name, category)` across any cell.
        On miss, try `(h3_r10, category)` across any name. Returns None
        if no prior record matches.
        """
        canonical = _canonical_name(candidate)
        cell = _candidate_h3_cell(candidate)
        category = (
            candidate.get("category")
            or candidate.get("optimizer_category")
            or ""
        ).strip().lower()
        if not canonical or not category:
            return None

        with self._connect() as conn:
            # Tier 1: exact (name, cell, category).
            if cell:
                row = conn.execute(
                    "SELECT * FROM entity_capacity_kg WHERE canonical_name=? AND h3_r10_cell=? AND category=?",
                    (canonical, cell, category),
                ).fetchone()
                if row:
                    return _row_to_record(row)
            # Tier 2: (name, category) across any cell — operator moved or geocode shifted.
            row = conn.execute(
                "SELECT * FROM entity_capacity_kg WHERE canonical_name=? AND category=? "
                "ORDER BY confidence DESC LIMIT 1",
                (canonical, category),
            ).fetchone()
            if row:
                return _row_to_record(row)
            # Tier 3: (cell, category) any name — co-located operator.
            if cell:
                row = conn.execute(
                    "SELECT * FROM entity_capacity_kg WHERE h3_r10_cell=? AND category=? "
                    "ORDER BY confidence DESC LIMIT 1",
                    (cell, category),
                ).fetchone()
                if row:
                    return _row_to_record(row)
        return None

    def count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM entity_capacity_kg").fetchone()[0])

    def list_for_category(self, category: str, *, limit: int = 1000) -> list[CapacityRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM entity_capacity_kg WHERE category=? ORDER BY confidence DESC LIMIT ?",
                (category, int(limit)),
            ).fetchall()
        return [_row_to_record(r) for r in rows]

    def list_all(self, *, limit: int = 5000) -> list[CapacityRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM entity_capacity_kg ORDER BY confidence DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [_row_to_record(r) for r in rows]

    # ── P4 — universal-ID enrichment by canonical name ─────────────────────

    def universal_ids_for_canonical_name(
        self,
        canonical_name: str,
        *,
        category: str | None = None,
    ) -> dict[str, str | None]:
        """Return the highest-confidence universal IDs we've ever stored
        for ``canonical_name`` (case-insensitive). Optionally narrow by
        ``category``.

        Used by `discovery_plan_service.seed_from_kg` to enrich the cross-
        run seed dossier with QIDs / LEIs / OC IDs so the qualify path
        can short-circuit to a prior verdict for the same operator under
        a different name spelling or country.

        Returns a dict with the four canonical fields; missing ones are
        None. Empty input → all-None dict.
        """
        result: dict[str, str | None] = {
            "wikidata_qid": None,
            "opencorporates_id": None,
            "gleif_lei": None,
            "ror_id": None,
        }
        name = (canonical_name or "").strip().lower()
        if not name:
            return result
        clauses = ["LOWER(canonical_name) = ?"]
        params: list[Any] = [name]
        if category and category.strip():
            clauses.append("category = ?")
            params.append(category.strip().lower())
        clauses.append(
            "(wikidata_qid IS NOT NULL OR opencorporates_id IS NOT NULL "
            "OR gleif_lei IS NOT NULL OR ror_id IS NOT NULL)"
        )
        sql = (
            "SELECT wikidata_qid, opencorporates_id, gleif_lei, ror_id "
            "FROM entity_capacity_kg WHERE "
            + " AND ".join(clauses)
            + " ORDER BY confidence DESC LIMIT 1"
        )
        with self._connect() as conn:
            row = conn.execute(sql, params).fetchone()
        if row is None:
            return result
        result["wikidata_qid"] = row[0]
        result["opencorporates_id"] = row[1]
        result["gleif_lei"] = row[2]
        result["ror_id"] = row[3]
        return result

    # ── S2 — Universal Entity Resolver queries ─────────────────────────────

    def lookup_by_universal_id(
        self,
        *,
        wikidata_qid: str | None = None,
        opencorporates_id: str | None = None,
        gleif_lei: str | None = None,
        ror_id: str | None = None,
    ) -> list[CapacityRecord]:
        """Return every record matching any of the provided IDs.

        Used by the universal-entity resolver to find prior records for
        an operator that may have appeared under a different
        canonical_name + cell + category in a previous run (e.g. PeerC Plantation in CountryA vs PeerC in CountryD — same
        Wikidata Q-number, different rows).
        """
        clauses: list[str] = []
        params: list[Any] = []
        if wikidata_qid:
            clauses.append("wikidata_qid = ?")
            params.append(wikidata_qid)
        if opencorporates_id:
            clauses.append("opencorporates_id = ?")
            params.append(opencorporates_id)
        if gleif_lei:
            clauses.append("gleif_lei = ?")
            params.append(gleif_lei)
        if ror_id:
            clauses.append("ror_id = ?")
            params.append(ror_id)
        if not clauses:
            return []
        sql = (
            "SELECT * FROM entity_capacity_kg WHERE "
            + " OR ".join(clauses)
            + " ORDER BY confidence DESC"
        )
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_record(r) for r in rows]

    def seed_from_universal_id(
        self,
        *,
        wikidata_qid: str | None = None,
        opencorporates_id: str | None = None,
        gleif_lei: str | None = None,
        ror_id: str | None = None,
        category: str | None = None,
    ) -> CapacityRecord | None:
        """Same as `lookup_by_universal_id` but returns the single
        highest-confidence record (or None when no match). Filters by
        asset class when supplied — the resolver uses this to prevent an
        industrial_land match leaking into a residential_land seed."""
        candidates = self.lookup_by_universal_id(
            wikidata_qid=wikidata_qid,
            opencorporates_id=opencorporates_id,
            gleif_lei=gleif_lei,
            ror_id=ror_id,
        )
        if not candidates:
            return None
        if category:
            cat = category.strip().lower()
            candidates = [r for r in candidates if r.category == cat]
        return candidates[0] if candidates else None

    def reset(self) -> None:
        """Drop and recreate (for tests / one-shot rebuilds).

        S2 — after recreating the base schema, re-apply versioned
        migrations so the table comes back at the current schema
        version, not the original v1.
        """
        with self._write_lock, self._connect() as conn:
            conn.execute("DROP TABLE IF EXISTS entity_capacity_kg")
            conn.execute("DROP TABLE IF EXISTS _kg_schema_version")
            conn.executescript(self._SCHEMA)
        # Re-apply migrations so the universal-ID columns come back.
        self._apply_migrations()


# ── Helpers ────────────────────────────────────────────────────────────────

# S3.7 — Canonicalisation delegates to the central `text_normalizer`.
# The legacy stopword set is kept here as documentation but the live
# default lives in `text_normalizer._DEFAULT_CANONICAL_STOPWORDS`.
_NAME_NORMALISE_TOKENS_TO_DROP = {"sdn", "bhd", "berhad", "the", "and",
                                  "&", "ltd", "limited", "co", "company"}


def _canonical_name(candidate: dict[str, Any]) -> str:
    """Canonicalise an operator name for KG primary-key use.

    S3.7 — delegates to `services/text_normalizer.canonicalize()` so
    the same transliteration + stopword logic applies everywhere. The
    output is byte-equal to the pre-S3 path for Latin-script inputs,
    plus transliterates non-Latin scripts into ASCII when `unidecode`
    is installed (graceful fallback to `unicodedata.NFKD` otherwise).
    """
    from src.agentic_layer.services.text_normalizer import canonicalize
    raw = candidate.get("company_name") or candidate.get("name") or ""
    return canonicalize(raw)


def _candidate_h3_cell(candidate: dict[str, Any]) -> str | None:
    """Resolve a r10 H3 cell from candidate coordinates. Returns None
    on missing/bad coords or when the h3 package is unavailable.
    """
    lat = candidate.get("lat")
    lon = candidate.get("lon")
    if lat is None or lon is None:
        return None
    try:
        lat_f = float(lat)
        lon_f = float(lon)
    except (TypeError, ValueError):
        return None
    try:
        import h3  # noqa: PLC0415
    except ImportError:
        # h3 is in requirements but we don't want a hard fail if it's
        # missing — fall back to a coarse coordinate-based string.
        return f"{lat_f:.4f},{lon_f:.4f}"
    try:
        return h3.latlng_to_cell(lat_f, lon_f, 10)
    except Exception:  # noqa: BLE001
        return None


def _row_to_record(row: sqlite3.Row) -> CapacityRecord:
    try:
        sources = tuple(json.loads(row["sources"]))
    except (TypeError, ValueError):
        sources = ()
    # S2 — Universal IDs are added by the v2 migration; rows from old
    # DBs (pre-migration) may lack these columns. `row.keys()` makes
    # the access tolerant.
    keys = set(row.keys())
    return CapacityRecord(
        canonical_name=row["canonical_name"],
        h3_r10_cell=row["h3_r10_cell"],
        category=row["category"],
        estimated_gdv=float(row["estimated_gdv"]),
        confidence=float(row["confidence"]),
        valuation_tier=row["valuation_tier"],
        citation=row["citation"],
        sources=sources,
        first_seen_utc=row["first_seen_utc"],
        last_seen_utc=row["last_seen_utc"],
        run_ref=row["run_ref"],
        wikidata_qid=row["wikidata_qid"] if "wikidata_qid" in keys else None,
        opencorporates_id=row["opencorporates_id"] if "opencorporates_id" in keys else None,
        gleif_lei=row["gleif_lei"] if "gleif_lei" in keys else None,
        ror_id=row["ror_id"] if "ror_id" in keys else None,
    )


# ── Singleton ──────────────────────────────────────────────────────────────

_singleton: EntityCapacityKG | None = None
_singleton_lock = threading.Lock()


def get_entity_capacity_kg() -> EntityCapacityKG:
    global _singleton
    if _singleton is None:
        with _singleton_lock:
            if _singleton is None:
                _singleton = EntityCapacityKG()
    return _singleton


def reset_entity_capacity_kg_singleton() -> None:
    global _singleton
    with _singleton_lock:
        _singleton = None

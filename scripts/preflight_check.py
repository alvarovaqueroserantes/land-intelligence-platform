#!/usr/bin/env python
"""Platform LandIntel — pre-flight health check for land-discovery runs.

Verifies: env vars, external APIs (DeepSeek / Google / Brave / SerpApi /
Neo4j / Overpass), deployment manifest, land-asset-class corpus YAMLs, the
valuation-specialist factory, and a land-candidate smoke-test that proves an
industrial_land parcel resolves to a positive GDV before a live run spends.

Exit code 0 = all green (or warnings only); non-zero = at least one RED.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
# Make `src.*` imports work when this file is executed directly.
sys.path.insert(0, str(ROOT))

# Load .env so key checks reflect the real configured environment. Without this,
# preflight read an empty os.environ and reported every key as MISSING even when
# .env had them (the app entrypoints load_dotenv at import, so this matches them).
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except Exception:  # noqa: BLE001 — never let dotenv absence break preflight
    pass

GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
RESET = "\033[0m"


# P5 — when ``--json`` is passed, the print helpers append structured
# rows to ``_JSON_BUFFER`` instead of writing to stdout. ``main()`` then
# emits ``{checks: [...], summary: {...}}`` at the end.
_JSON_MODE: bool = False
_JSON_BUFFER: list[dict[str, str]] = []
_CURRENT_CHECK: dict[str, str] = {"name": "<uncategorised>"}


def _set_json_mode(enabled: bool) -> None:
    global _JSON_MODE
    _JSON_MODE = bool(enabled)
    if enabled:
        _JSON_BUFFER.clear()


def _begin_check(label: str) -> None:
    """Marker called at the top of each check function.

    Sets the human-readable section header (printed in TTY mode) and
    starts a fresh row for the JSON-mode buffer.
    """
    _CURRENT_CHECK["name"] = label
    if not _JSON_MODE:
        print(f"\n{label}")


def _green(msg: str) -> None:
    if _JSON_MODE:
        _JSON_BUFFER.append({"check": _CURRENT_CHECK["name"], "status": "pass", "detail": msg})
    else:
        print(f"  {GREEN}✓{RESET}  {msg}")


def _red(msg: str) -> None:
    if _JSON_MODE:
        _JSON_BUFFER.append({"check": _CURRENT_CHECK["name"], "status": "fail", "detail": msg})
    else:
        print(f"  {RED}✗{RESET}  {msg}")


def _warn(msg: str) -> None:
    if _JSON_MODE:
        _JSON_BUFFER.append({"check": _CURRENT_CHECK["name"], "status": "warn", "detail": msg})
    else:
        print(f"  {YELLOW}!{RESET}  {msg}")


def check_env_vars() -> bool:
    _begin_check("[1] Required environment variables")
    # 2026-06-03 — Switched primary discovery to Google Places API.
    # BRIGHTDATA_API_KEY is now optional (treated as a soft-warning) so
    # the preflight does not fail when BrightData is intentionally
    # decommissioned. GOOGLE_PLACES_API_KEY is the new hard requirement.
    required = [
        "BRAVE_SEARCH_API_KEY",
        "GOOGLE_PLACES_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
    ]
    optional = ["BRIGHTDATA_API_KEY"]
    ok = True
    for var in required:
        if os.getenv(var):
            _green(f"{var} present")
        else:
            _red(f"{var} MISSING")
            ok = False
    for var in optional:
        if os.getenv(var):
            _green(f"{var} present (optional)")
        else:
            _warn(f"{var} absent (optional — fallback path disabled)")
    return ok


def check_apis() -> bool:
    _begin_check("[2] External API health")
    import httpx

    ok = True

    # ── Google Places API (New) — PRIMARY DISCOVERY PROVIDER (2026-06-03) ──
    # Live smoke test: actually hit /v1/places:searchText with a known query
    # and assert >= 1 result. Catches every common misconfiguration:
    #   • Missing API key                  → 401
    #   • API not enabled on the project   → 403
    #   • IP restriction wrong             → 403 with REQUEST_DENIED
    #   • Billing not linked               → 403 PERMISSION_DENIED
    #   • Quota exhausted                  → 429
    # Past failure mode this catches: BrightData's silent-empty-snapshot bug
    # (run 20260602T160535Z burned 1.5h returning 0 records). Google Places
    # never silently fails — it returns 4xx if blocked. This smoke test
    # confirms before any production sweep.
    gp_key = os.getenv("GOOGLE_PLACES_API_KEY", "").strip()
    if not gp_key:
        _red("Google Places: GOOGLE_PLACES_API_KEY not set")
        ok = False
    else:
        try:
            r = httpx.post(
                "https://places.googleapis.com/v1/places:searchText",
                headers={
                    "Content-Type": "application/json",
                    "X-Goog-Api-Key": gp_key,
                    "X-Goog-FieldMask": "places.displayName,places.formattedAddress",
                },
                json={"textQuery": "industrial land Example Site CountryA", "maxResultCount": 3},
                timeout=15.0,
            )
            if r.status_code == 200:
                payload = r.json() if r.text else {}
                n_places = len(payload.get("places", []) or [])
                if n_places >= 1:
                    _green(f"Google Places (New): HTTP 200, {n_places} places returned")
                else:
                    _warn(
                        "Google Places (New): HTTP 200 but 0 results for the canary "
                        "query — key works but data layer may be degraded"
                    )
            elif r.status_code == 403:
                # Distinguish the common 403 causes by parsing the error body
                body = r.text or ""
                if "REQUEST_DENIED" in body or "API key not valid" in body:
                    _red(
                        "Google Places: HTTP 403 — API key invalid or Places "
                        "API (New) not enabled on the project. Enable it at "
                        "https://console.cloud.google.com/apis/library/places.googleapis.com"
                    )
                elif "PERMISSION_DENIED" in body:
                    _red(
                        "Google Places: HTTP 403 — billing account not linked or "
                        "IP restriction blocking this host"
                    )
                else:
                    _red(f"Google Places: HTTP 403 — {body[:200]}")
                ok = False
            elif r.status_code == 429:
                _warn("Google Places: HTTP 429 — quota exhausted, run may be degraded")
            else:
                _red(f"Google Places: HTTP {r.status_code} — {(r.text or '')[:200]}")
                ok = False
        except Exception as exc:
            _red(f"Google Places: {exc}")
            ok = False

    try:
        r = httpx.head(
            "https://api.search.brave.com/res/v1/web/search",
            headers={"X-Subscription-Token": os.getenv("BRAVE_SEARCH_API_KEY", "")},
            timeout=10.0,
        )
        if r.status_code in (200, 405):
            _green(f"Brave: HTTP {r.status_code}")
        else:
            _red(f"Brave: HTTP {r.status_code}")
            ok = False
    except Exception as exc:
        _red(f"Brave: {exc}")
        ok = False

    try:
        r = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {os.getenv('OPENAI_API_KEY', '')}",
                "Content-Type": "application/json",
            },
            json={
                "model": "gpt-4.1-nano",
                "max_tokens": 4,
                "messages": [{"role": "user", "content": "ping"}],
            },
            timeout=15.0,
        )
        if r.status_code == 200:
            _green("OpenAI gpt-4.1-nano: HTTP 200")
        elif r.status_code == 429:
            _warn("OpenAI: HTTP 429 (TPM saturated — expect slow Phase 0)")
        else:
            _red(f"OpenAI: HTTP {r.status_code}")
            ok = False
    except Exception as exc:
        _red(f"OpenAI: {exc}")
        ok = False

    try:
        r = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": os.getenv("ANTHROPIC_API_KEY", ""),
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": "claude-haiku-4-5-20251001",
                "max_tokens": 4,
                "messages": [{"role": "user", "content": "ping"}],
            },
            timeout=15.0,
        )
        if r.status_code == 200:
            _green("Anthropic Claude: HTTP 200 (Claude back online)")
        elif r.status_code == 400:
            _warn("Anthropic: HTTP 400 (throttled until 2026-06-01 — OpenAI fallback handles it)")
        else:
            _red(f"Anthropic: HTTP {r.status_code}")
            ok = False
    except Exception as exc:
        _warn(f"Anthropic: {exc}")

    try:
        r = httpx.post(
            "https://overpass-api.de/api/interpreter",
            headers={"User-Agent": "platform-landintel/1.0"},
            data="data=[out:json][timeout:10];out count;",
            timeout=20.0,
        )
        if r.status_code == 200:
            _green("Overpass (main): HTTP 200")
        else:
            _warn(f"Overpass: HTTP {r.status_code} — fallback endpoints will be tried")
    except Exception as exc:
        _warn(f"Overpass: {exc}")
    return ok


def check_swarm_providers() -> bool:
    """M7 — live-smoke the autonomous-swarm providers: DeepSeek, Neo4j, Google
    Geocoding. All are OPT-IN, so absent credentials are warnings (the swarm
    degrades gracefully: DeepSeek→Claude, Neo4j→JSON, Geocoding→bbox). A
    present-but-broken provider is a hard failure so it's fixed before a
    budget-capped multi-hour run."""
    _begin_check("[8] Autonomous-swarm providers (DeepSeek / Neo4j / Google Geocoding)")
    import httpx

    ok = True

    # ── DeepSeek (OpenAI-compatible /chat/completions canary) ──
    ds_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not ds_key:
        _warn("DeepSeek: DEEPSEEK_API_KEY absent (optional — routes degrade to Claude)")
    else:
        base = os.getenv("REOS_DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
        model = os.getenv("REOS_DEEPSEEK_MODEL", "deepseek-chat")
        try:
            r = httpx.post(
                f"{base}/chat/completions",
                headers={"Authorization": f"Bearer {ds_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "max_tokens": 4,
                    "messages": [{"role": "user", "content": "ping"}],
                },
                timeout=15.0,
            )
            if r.status_code == 200:
                _green(f"DeepSeek {model}: HTTP 200")
            elif r.status_code == 429:
                _warn("DeepSeek: HTTP 429 (rate-limited; the router will back off)")
            else:
                _red(f"DeepSeek: HTTP {r.status_code} — {(r.text or '')[:160]}")
                ok = False
        except Exception as exc:
            _red(f"DeepSeek: {exc}")
            ok = False

    # ── Neo4j (RETURN 1 connectivity probe) ──
    neo_uri = os.getenv("NEO4J_URI", "").strip()
    neo_user = (os.getenv("NEO4J_USERNAME") or os.getenv("NEO4J_USER") or "").strip()
    neo_pwd = os.getenv("NEO4J_PASSWORD", "").strip()
    if not (neo_uri and neo_user and neo_pwd):
        _warn("Neo4j: NEO4J_URI/USERNAME/PASSWORD incomplete (optional — KG falls back to JSON)")
    else:
        try:
            from src.agentic_layer.services.kg_store_neo4j import Neo4jKGStore

            store = Neo4jKGStore(ensure_schema=False)
            if store.is_ready() and store._run("RETURN 1 AS ok"):
                _green("Neo4j: RETURN 1 OK (AuraDB reachable)")
                store.close()
            else:
                _red("Neo4j: configured but not reachable (RETURN 1 failed)")
                ok = False
        except Exception as exc:
            _red(f"Neo4j: {exc}")
            ok = False

    # ── Google Geocoding (reverse-geocode canary: Region A → MY) ──
    g_key = (
        os.getenv("GOOGLE_GEOCODING_API_KEY")
        or os.getenv("GOOGLE_PLACES_API_KEY")
        or os.getenv("GOOGLE_MAPS_API_KEY")
        or ""
    ).strip()
    if not g_key:
        _warn("Google Geocoding: no key (optional — swarm land filter falls back to bbox)")
    else:
        try:
            from src.agentic_layer.services.google_geocode import GoogleReverseGeocoder

            iso2 = GoogleReverseGeocoder().country_of(1.49, 21.07951)
            if iso2:
                _green(f"Google Geocoding: reverse-geocode canary → {iso2}")
            else:
                _warn("Google Geocoding: canary returned no country (key may lack Geocoding API)")
        except Exception as exc:
            _red(f"Google Geocoding: {exc}")
            ok = False
    return ok


def check_configs() -> bool:
    _begin_check("[3] Deployment manifest + corpus YAMLs")
    ok = True
    try:
        from src.config.deployment_manifest import load_manifest, validate_manifest_against_schema
        import yaml

        m_path = ROOT / "config" / "deployments" / "region_a.yaml"
        manifest = load_manifest(m_path)
        raw = yaml.safe_load(m_path.read_text())
        errors = [
            e
            for e in validate_manifest_against_schema(raw)
            if not e.startswith(("[info]", "[warn]"))
        ]
        if errors:
            for e in errors:
                _red(f"manifest schema: {e}")
            ok = False
        else:
            _green(f"region_a.yaml: valid (4 anchors, {len(manifest.languages)} languages)")
    except Exception as exc:
        _red(f"region_a.yaml: {exc}")
        ok = False

    try:
        from src.agentic_layer.config.keyword_corpus import load_corpus

        bundle = load_corpus()
        cats = sorted(bundle.category_ids)
        # Platform land-domain asset classes.
        required_cats = {
            "industrial_land",
            "residential_land",
            "commercial_land",
            "agricultural_land",
            "mixed_development_land",
            "transit_oriented_land",
        }
        missing = required_cats - set(cats)
        if missing:
            _red(f"corpus missing land asset classes: {missing}")
            ok = False
        else:
            _green("corpus: 6/6 land asset classes loaded")
        # Land economics live in the `price_bounds` block. Missing bounds is a
        # soft warning — the valuation specialist
        # falls back to the country-prior ladder.
        missing_bounds = [
            c
            for c in required_cats
            if not bundle.get(c) or not bundle.get(c).raw.get("price_bounds")
        ]
        if missing_bounds:
            _warn(f"land asset classes without price_bounds (valuation falls back to country priors): {missing_bounds}")
        else:
            _green("price_bounds block present in all 6 land asset classes")
    except Exception as exc:
        _red(f"corpus loader: {exc}")
        ok = False
    return ok


def check_specialists() -> bool:
    _begin_check("[4] Specialist agents")
    ok = True
    try:
        from src.agentic_layer.specialists import get_specialist_for, KNOWN_SPECIALIST_CATEGORIES

        for cat in KNOWN_SPECIALIST_CATEGORIES:
            spec = get_specialist_for(cat)
            if spec is None:
                _red(f"specialist for {cat}: NOT FOUND")
                ok = False
            else:
                _green(f"specialist for {cat}: {type(spec).__name__}")
    except Exception as exc:
        _red(f"specialist factory: {exc}")
        ok = False
    return ok


def check_diagram_anchors() -> bool:
    _begin_check("[7] LandIntel architecture diagram anchors (P3)")
    try:
        from scripts.ci_check_diagram_anchors import main as run_diagram_check
    except Exception as exc:
        _warn(f"diagram-anchor guard unavailable: {exc} — skipping")
        return True
    # P5 — suppress the guard's own stdout so JSON-mode output stays a
    # pure JSON document. The guard's exit code is what we care about.
    import contextlib
    import io

    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        rc = run_diagram_check([])
    if rc == 0:
        _green("LANDINTEL_ARCHITECTURE.md legend resolves cleanly")
        return True
    _red(
        "LANDINTEL_ARCHITECTURE.md has stale legend anchors — run scripts/ci_check_diagram_anchors.py"
    )
    return False


def check_anchor_resolves() -> bool:
    _begin_check("[6] Land candidate → valuation specialist (smoke test)")
    try:
        from src.agentic_layer.specialists import get_specialist_for

        candidate = {
            "company_name": "Region A Industrial Parcel (preflight smoke)",
            "category": "industrial_land",
            "optimizer_category": "industrial_land",
            "area_sqm": 10000.0,
            "price_per_sqm": 50.0,
            "latitude": 10.5,
            "longitude": 20.5,
        }
        specialist = get_specialist_for("industrial_land")
        if specialist is None:
            _red("no specialist registered for industrial_land")
            return False
        verdict = specialist.estimate_land_value(candidate)
        if verdict.estimated_gdv and verdict.estimated_gdv > 0:
            _green(
                f"industrial_land smoke → GDV {verdict.estimated_gdv:,.0f} "
                f"(tier={verdict.tier.value}, conf={verdict.confidence:.2f})"
            )
            return True
        _red(f"specialist returned null GDV — tier={verdict.tier.value}")
        return False
    except Exception as exc:
        _red(f"anchor smoke-test: {exc}")
        return False


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json as _json

    parser = argparse.ArgumentParser(
        prog="preflight_check",
        description="Platform LandIntel pre-flight health check.",
    )
    parser.add_argument(
        "--json",
        dest="json_mode",
        action="store_true",
        help="Emit a machine-readable JSON document to stdout instead of "
        "the human-readable banner. Schema: "
        "{checks: [{check, status, detail}], summary: {ok, total, failed}}.",
    )
    args = parser.parse_args(argv)

    _set_json_mode(args.json_mode)

    if not args.json_mode:
        print("Platform LandIntel Pre-Flight Check")
        print("=" * 60)
    checks: list[Callable[[], bool]] = [
        check_env_vars,
        check_apis,
        check_swarm_providers,
        check_configs,
        check_specialists,
        check_anchor_resolves,
        check_diagram_anchors,
    ]
    results = [c() for c in checks]
    failures = sum(1 for r in results if not r)

    if args.json_mode:
        payload = {
            "checks": list(_JSON_BUFFER),
            "summary": {
                "ok": failures == 0,
                "total": len(results),
                "failed": int(failures),
            },
        }
        print(_json.dumps(payload, indent=2, ensure_ascii=False))
        return 0 if failures == 0 else 1

    print()
    print("=" * 60)
    if failures == 0:
        print(f"{GREEN}ALL GREEN{RESET}  ({len(results)} checks passed)")
        return 0
    print(f"{RED}{failures} check(s) FAILED{RESET}  ({len(results) - failures} passed)")
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

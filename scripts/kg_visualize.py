#!/usr/bin/env python3
"""Phase 17.13-C — Knowledge-Graph visualization CLI.

Renders the persistent KG (cache/kg_store/v1.json) as an interactive
HTML force-directed graph + a static SVG snapshot. Re-runs on demand
after every LandIntel sweep.

Usage::

    # Default — render with the default KG store and write next to it.
    python scripts/kg_visualize.py

    # Explicit input + output.
    python scripts/kg_visualize.py \\
        --kg cache/kg_store/v1.json \\
        --html cache/kg_store/kg_visualization.html \\
        --svg  cache/kg_store/kg_snapshot.svg

    # Filter by country and asset class for a focused subgraph.
    python scripts/kg_visualize.py --country MY --asset-class industrial_land

    # Only include entities with degree >= 5 (declutter the view).
    python scripts/kg_visualize.py --min-degree 5

    # Print stats only, don't render.
    python scripts/kg_visualize.py --stats-only

Outputs:
  • <html-path>  — interactive D3.js graph (drag, zoom, hover for details)
  • <svg-path>   — print-ready static snapshot grouped by country
  • STDOUT       — top-line stats + summary table
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path


COUNTRY_COLORS = {
    "MY": "#e76f51", "ES": "#2a9d8f", "ID": "#f4a261", "TH": "#e9c46a",
    "VN": "#264653", "PH": "#bc4749", "IN": "#a8dadc", "ZZ": "#999999",
}
PRED_COLORS = {
    "ADJACENT_TO": "#e63946",
    "SHARES_LOGISTICS_CORRIDOR_WITH": "#457b9d",
    "REZONING_CANDIDATE_OF": "#f4a261",
    "DOWNSTREAM_OF": "#a8dadc",
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parent.parent
    ap.add_argument("--kg", type=Path, default=here / "cache" / "kg_store" / "v1.json",
                    help="Input KG JSON path (default: cache/kg_store/v1.json)")
    ap.add_argument("--html", type=Path, default=None,
                    help="Output HTML path (default: <kg>/../kg_visualization.html)")
    ap.add_argument("--svg", type=Path, default=None,
                    help="Output SVG path (default: <kg>/../kg_snapshot.svg)")
    ap.add_argument("--country", type=str, default=None,
                    help="Filter by ISO-2 country code (case-insensitive). E.g. MY, ES")
    ap.add_argument("--asset-class", type=str, default=None,
                    help="Filter by asset_class. E.g. industrial_land, residential_land, commercial_land")
    ap.add_argument("--min-degree", type=int, default=0,
                    help="Include only entities whose edge degree >= N (declutters the view)")
    ap.add_argument("--stats-only", action="store_true",
                    help="Print stats and exit without rendering")
    ap.add_argument("--quiet", action="store_true",
                    help="Suppress the per-entity summary table on STDOUT")
    return ap.parse_args()


def load_kg(path: Path) -> dict:
    if not path.exists():
        print(f"ERROR: KG file not found: {path}", file=sys.stderr)
        sys.exit(2)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"ERROR: KG file is not valid JSON: {exc}", file=sys.stderr)
        sys.exit(3)


def compute_degree(edges: list[dict]) -> dict[str, int]:
    deg: dict[str, int] = defaultdict(int)
    for e in edges:
        deg[e["subject_id"]] += 1
        deg[e["object_id"]] += 1
    return deg


def filter_kg(kg: dict, *, country: str | None, asset_class: str | None,
              min_degree: int) -> tuple[dict, list]:
    """Return (filtered_entities, filtered_edges)."""
    entities = kg.get("entities", {})
    edges = kg.get("edges", [])
    if isinstance(edges, dict):
        edges = list(edges.values())

    deg = compute_degree(edges)
    keep = {}
    country_filter = country.upper() if country else None
    asset_class_filter = asset_class.lower() if asset_class else None
    for eid, ent in entities.items():
        if country_filter and (ent.get("country_iso2") or "").upper() != country_filter:
            continue
        if asset_class_filter and (ent.get("asset_class") or "").lower() != asset_class_filter:
            continue
        if deg.get(eid, 0) < min_degree:
            continue
        keep[eid] = ent
    keep_ids = set(keep)
    keep_edges = [e for e in edges if e["subject_id"] in keep_ids and e["object_id"] in keep_ids]
    return keep, keep_edges


def print_stats(kg_all: dict, entities: dict, edges: list, deg: dict[str, int],
                quiet: bool = False) -> None:
    all_ent = kg_all.get("entities", {})
    all_edges = kg_all.get("edges", [])
    if isinstance(all_edges, dict):
        all_edges = list(all_edges.values())

    print(f"\n📊 Knowledge Graph snapshot")
    print(f"   File schema:     {kg_all.get('schema_version', '?')}")
    print(f"   Entities (all):  {len(all_ent)}    | after filter: {len(entities)}")
    print(f"   Edges    (all):  {len(all_edges)} | after filter: {len(edges)}")

    country_counts = Counter((e.get("country_iso2") or "?") for e in entities.values())
    fc_counts = Counter((e.get("asset_class") or "?") for e in entities.values())
    pred_counts = Counter(e.get("predicate", "?") for e in edges)

    print(f"\n   Countries:       {dict(country_counts)}")
    print(f"   Asset classes:   {dict(fc_counts)}")
    print(f"   Predicates:      {dict(pred_counts)}")

    if not deg:
        return
    print(f"\n   Entities with degree ≥ 1:  {sum(1 for v in deg.values() if v >= 1)}")
    print(f"   Highest-degree (top 10):")
    top = sorted(((eid, d) for eid, d in deg.items() if eid in entities),
                 key=lambda x: -x[1])[:10]
    for eid, d in top:
        ent = entities.get(eid, {})
        lat = ent.get("latitude")
        lon = ent.get("longitude")
        coord = f"({lat:.4f},{lon:.4f})" if lat is not None and lon is not None else "(no coords)"
        ic = ent.get("industry_code") or "—"
        vol = ent.get("volume_tpd_known")
        vol_s = f"{vol:.1f}tpd" if vol else "—"
        print(f"     deg={d:3d}  ic={ic:6s}  {coord:23s}  vol={vol_s:9s}  {ent.get('canonical_name','?')[:55]}")


def render_html(entities: dict, edges: list, deg: dict[str, int],
                out_path: Path) -> None:
    nodes = []
    for eid, ent in entities.items():
        nodes.append({
            "id": eid,
            "label": ent.get("canonical_name", "?"),
            "country": ent.get("country_iso2", "?"),
            "category": ent.get("asset_class", "?"),
            "first_seen": ent.get("first_seen_run_ref", "?"),
            "industry_code": ent.get("industry_code") or "",
            "latitude": ent.get("latitude"),
            "longitude": ent.get("longitude"),
            "volume_tpd_known": ent.get("volume_tpd_known"),
            "degree": deg.get(eid, 0),
            "color": COUNTRY_COLORS.get((ent.get("country_iso2") or "ZZ").upper(), "#999"),
        })
    links = [{
        "source": e["subject_id"], "target": e["object_id"],
        "predicate": e.get("predicate", "?"),
        "confidence": e.get("confidence", 0),
        "color": PRED_COLORS.get(e.get("predicate", ""), "#cccccc"),
    } for e in edges]

    html = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"/>
<title>Platform LandIntel — Knowledge Graph</title>
<style>
  body { font-family: -apple-system, system-ui, sans-serif; margin:0; background:#fafafa; color:#222; }
  header { padding: 16px 24px; background: #1a1a2e; color:#fff; }
  h1 { margin:0; font-size:18px; font-weight:900; letter-spacing:.05em; }
  .stats { display:flex; gap: 24px; margin-top:10px; font-size:12px; flex-wrap:wrap; }
  .stat { background: rgba(255,255,255,.08); padding:6px 12px; border-radius:8px; }
  .stat b { color: #f4a261; font-size: 16px; display:block; }
  .stat span { color:#bbb; text-transform:uppercase; letter-spacing:.1em; font-size: 10px; }
  .legend { display:flex; gap:18px; margin-top:10px; font-size:12px; flex-wrap:wrap; }
  .legend-item { display:flex; align-items:center; gap:6px; }
  .swatch { width:14px; height:14px; border-radius:50%; display:inline-block; }
  .swatch.edge { border-radius:0; height:3px; width:30px; }
  #graph { width:100vw; height: calc(100vh - 200px); }
  .node:hover { stroke:#000; stroke-width:2px; cursor:pointer; }
  .link { stroke-opacity:0.45; }
  .tooltip { position:absolute; padding:10px 12px; background:rgba(0,0,0,.85); color:#fff; border-radius:6px; font-size:12px; pointer-events:none; max-width:340px; line-height:1.5; }
  .label { font-size:9px; fill:#333; pointer-events:none; }
</style>
<script src="https://d3js.org/d3.v7.min.js"></script>
</head><body>
<header>
  <h1>🌐 Platform LandIntel — Knowledge Graph (Phase 17.13)</h1>
  <div class="stats" id="stats"></div>
  <div class="legend" id="legend"></div>
</header>
<svg id="graph"></svg>
<div class="tooltip" id="tip" style="display:none"></div>
<script>
const NODES = __NODES__;
const LINKS = __LINKS__;
const COUNTRY_COLORS = __COUNTRY_COLORS__;
const PRED_COLORS = __PRED_COLORS__;

// Header stats
const statsEl = document.getElementById('stats');
const runs = new Set(NODES.map(n => n.first_seen).filter(r => r));
const cs = new Set(NODES.map(n => n.country).filter(c => c));
function statBox(b, label){ const d=document.createElement('div'); d.className='stat'; d.innerHTML=`<b>${b}</b><span>${label}</span>`; statsEl.appendChild(d); }
statBox(NODES.length, 'Entities');
statBox(LINKS.length, 'Edges');
statBox(runs.size, 'Runs feeding the KG');
statBox(cs.size, 'Countries');
statBox(NODES.filter(n => n.degree > 0).length, 'Connected entities');
statBox(NODES.filter(n => n.industry_code).length, 'With industry_code');
statBox(NODES.filter(n => n.latitude != null).length, 'With coords');
statBox(NODES.filter(n => n.volume_tpd_known != null).length, 'With known volume');

// Legend
const legendEl = document.getElementById('legend');
for (const [c, col] of Object.entries(COUNTRY_COLORS)){
  legendEl.insertAdjacentHTML('beforeend', `<span class="legend-item"><span class="swatch" style="background:${col}"></span> ${c}</span>`);
}
legendEl.insertAdjacentHTML('beforeend', '&nbsp;|&nbsp;');
for (const [p, col] of Object.entries(PRED_COLORS)){
  legendEl.insertAdjacentHTML('beforeend', `<span class="legend-item"><span class="swatch edge" style="background:${col}"></span> ${p}</span>`);
}

const svg = d3.select("#graph"), w = window.innerWidth, h = window.innerHeight - 220;
svg.attr("width", w).attr("height", h);
const zoom = d3.zoom().scaleExtent([0.1, 5]).on("zoom", e => g.attr("transform", e.transform));
svg.call(zoom);
const g = svg.append("g");

const sim = d3.forceSimulation(NODES)
  .force("link", d3.forceLink(LINKS).id(d => d.id).distance(60).strength(0.25))
  .force("charge", d3.forceManyBody().strength(-120))
  .force("center", d3.forceCenter(w/2, h/2))
  .force("collide", d3.forceCollide().radius(d => Math.max(7, Math.sqrt(d.degree)*2.4)));

const link = g.append("g").selectAll("line").data(LINKS).join("line")
  .attr("class","link").attr("stroke", d => d.color).attr("stroke-width", 1.2);

const node = g.append("g").selectAll("circle").data(NODES).join("circle")
  .attr("class","node")
  .attr("r", d => Math.max(4, Math.sqrt(d.degree)*2.4))
  .attr("fill", d => d.color)
  .attr("stroke","#fff").attr("stroke-width",1)
  .call(d3.drag()
    .on("start", (e,d) => { if (!e.active) sim.alphaTarget(.3).restart(); d.fx=d.x; d.fy=d.y; })
    .on("drag",  (e,d) => { d.fx=e.x; d.fy=e.y; })
    .on("end",   (e,d) => { if (!e.active) sim.alphaTarget(0); d.fx=null; d.fy=null; }));

const labels = g.append("g").selectAll("text").data(NODES.filter(n => n.degree >= 15)).join("text")
  .attr("class","label").attr("dx", 8).attr("dy", 3)
  .text(d => d.label.substring(0,30));

const tip = document.getElementById("tip");
node.on("mouseover", (e, d) => {
  tip.style.display = "block";
  tip.style.left = (e.pageX + 12) + "px";
  tip.style.top  = (e.pageY + 12) + "px";
  const coord = d.latitude != null ? `${d.latitude.toFixed(4)}, ${d.longitude.toFixed(4)}` : '—';
  const vol = d.volume_tpd_known != null ? `${d.volume_tpd_known} t/day` : '—';
  tip.innerHTML = `<b>${d.label}</b><br>Country: ${d.country}<br>Category: ${d.category}<br>Industry code: ${d.industry_code||'—'}<br>Coords: ${coord}<br>Known volume: ${vol}<br>Degree: ${d.degree}<br>First seen: ${d.first_seen}`;
}).on("mouseout", () => tip.style.display = "none");

sim.on("tick", () => {
  link.attr("x1", d => d.source.x).attr("y1", d => d.source.y)
      .attr("x2", d => d.target.x).attr("y2", d => d.target.y);
  node.attr("cx", d => d.x).attr("cy", d => d.y);
  labels.attr("x", d => d.x).attr("y", d => d.y);
});
</script></body></html>
"""
    html = (html.replace("__NODES__", json.dumps(nodes))
                .replace("__LINKS__", json.dumps(links))
                .replace("__COUNTRY_COLORS__", json.dumps(COUNTRY_COLORS))
                .replace("__PRED_COLORS__", json.dumps(PRED_COLORS)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")


def render_svg(entities: dict, edges: list, deg: dict[str, int],
               out_path: Path) -> None:
    """Country-grouped static SVG."""
    groups: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for eid, ent in entities.items():
        groups[(ent.get("country_iso2") or "ZZ").upper()].append((eid, ent))
    W, H = 1400, 800
    cols = list(groups.keys())
    col_x = {c: 200 + i*(W-400)/max(1, len(cols)-1) for i, c in enumerate(cols)}
    pos = {}
    for c, items in groups.items():
        items.sort(key=lambda x: -deg.get(x[0], 0))
        for i, (eid, ent) in enumerate(items):
            angle = i * 0.5
            radius = 40 + i * 4
            cx = col_x[c]
            pos[eid] = (cx + math.cos(angle)*radius, H/2 + math.sin(angle)*radius)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="background:#fafafa">']
    out.append(f'<text x="20" y="30" font-family="system-ui" font-size="18" font-weight="900">Platform Knowledge Graph — {len(entities)} entities, {len(edges)} edges</text>')
    for c, x in col_x.items():
        col = COUNTRY_COLORS.get(c, "#999")
        out.append(f'<text x="{x}" y="80" text-anchor="middle" font-family="system-ui" font-size="14" font-weight="700" fill="{col}">{c}: {len(groups[c])} entities</text>')
    for e in edges:
        s, t = pos.get(e["subject_id"]), pos.get(e["object_id"])
        if s and t:
            color = PRED_COLORS.get(e.get("predicate", ""), "#ccc")
            out.append(f'<line x1="{s[0]:.1f}" y1="{s[1]:.1f}" x2="{t[0]:.1f}" y2="{t[1]:.1f}" stroke="{color}" stroke-width="0.5" opacity="0.4"/>')
    for eid, ent in entities.items():
        x, y = pos[eid]
        r = max(3, math.sqrt(deg.get(eid, 0))*2)
        fill = COUNTRY_COLORS.get((ent.get("country_iso2") or "ZZ").upper(), "#999")
        title = f"{ent.get('canonical_name')} | {ent.get('country_iso2')} | {ent.get('asset_class')} | degree={deg.get(eid,0)}"
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{fill}" stroke="#fff" stroke-width="1"><title>{title}</title></circle>')
    # Legend
    out.append(f'<g transform="translate(20,{H-100})">')
    out.append('<text font-family="system-ui" font-size="11" font-weight="700">Predicates:</text>')
    y_pos = 18
    for p, color in PRED_COLORS.items():
        out.append(f'<line x1="0" y1="{y_pos}" x2="30" y2="{y_pos}" stroke="{color}" stroke-width="3"/><text x="36" y="{y_pos+4}" font-size="11" font-family="system-ui">{p}</text>')
        y_pos += 18
    out.append('</g>')
    out.append('</svg>')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out), encoding="utf-8")


def main() -> int:
    args = parse_args()
    if args.html is None:
        args.html = args.kg.parent / "kg_visualization.html"
    if args.svg is None:
        args.svg = args.kg.parent / "kg_snapshot.svg"

    kg = load_kg(args.kg)
    entities, edges = filter_kg(
        kg,
        country=args.country,
        asset_class=args.asset_class,
        min_degree=args.min_degree,
    )
    deg = compute_degree(edges)
    print_stats(kg, entities, edges, deg, quiet=args.quiet)

    if args.stats_only:
        return 0

    if not entities:
        print("\n⚠  No entities matched filters; nothing to render.", file=sys.stderr)
        return 1

    render_html(entities, edges, deg, args.html)
    render_svg(entities, edges, deg, args.svg)
    print(f"\n✓ Rendered:")
    print(f"    HTML:  {args.html}")
    print(f"    SVG:   {args.svg}")
    print(f"\n   open '{args.html}'  # opens in default browser")
    return 0


if __name__ == "__main__":
    sys.exit(main())

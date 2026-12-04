"""Focus-aware region sampling — the country launcher must work for any country.

Two failure modes the global walk had:
  * a country outside the profile's continent order (Australia = oceania) → 0 cells;
  * a country smaller than one res-2 cell (CountryC) → 0 cells.

`country_geo` fixes both by generating bounded, per-country-resolution cells.
"""

from __future__ import annotations

import h3

from src.runtime.swarm import country_geo
from src.runtime.swarm.region_sampler import RegionSampler


# ── resolution + radius scaling ─────────────────────────────────────────────
def test_countryc_gets_a_finer_resolution_than_res2():
    res = country_geo.recommended_resolution("SG", base_res=2)
    assert res >= 4  # a res-2 cell (~365 km) can't fit inside CountryC


def test_australia_stays_coarse():
    assert country_geo.recommended_resolution("AU", base_res=2) == 2


def test_radius_scales_down_for_fine_cells():
    fine = country_geo.recommended_radius_km(5, base_radius_km=100.0)
    coarse = country_geo.recommended_radius_km(2, base_radius_km=100.0)
    assert fine < coarse
    assert coarse == 100.0  # a continent keeps the profile radius
    # Fine cells now track the cell size (no 15 km floor that over-swept — the
    # old floor made a res-5 cell sweep ~15 km, swallowing whole neighbours).
    edge5 = h3.average_hexagon_edge_length(5, unit="km")
    assert abs(fine - edge5) < 1e-6  # radius == cell edge, not the old 15 km floor


def test_radius_never_over_reaches_the_cell():
    """The radius must never exceed the cell's own circumradius (= edge): a bigger
    circle only re-scans neighbouring cells and makes them rediscover the same
    parcels (wasted Google/web spend). Reproduces the old-floor regression: at
    res ≥ 5 the removed max(15,·) floor swept far past the cell."""
    for res in range(2, 8):
        edge = h3.average_hexagon_edge_length(res, unit="km")
        radius = country_geo.recommended_radius_km(res, base_radius_km=100.0)
        # radius == min(edge, 100 km cap); crucially never the old 15 km floor.
        assert radius <= edge + 1e-6, (
            f"res={res}: radius {radius:.2f} over-reaches edge {edge:.2f}"
        )
        assert radius == min(edge, 100.0)


# ── continent derivation ────────────────────────────────────────────────────
def test_continents_for_codes_puts_australia_in_oceania():
    assert "oceania" in country_geo.continents_for_codes(["AU"])
    assert "asia" not in country_geo.continents_for_codes(["AU"])


def test_continents_for_codes_countryc_is_asia():
    assert country_geo.continents_for_codes(["SG"]) == ("asia",)


# ── bounded cell generation (stubbed geocoder — no network) ─────────────────
def _bbox_geocoder(code: str):
    """A fake country_of that returns `code` for any point inside that country's
    bbox, else None — lets us exercise cells_for_countries hermetically."""
    bbox = country_geo.bbox_for(code)
    assert bbox is not None
    lat_min, lat_max, lon_min, lon_max = bbox

    def _country_of(lat: float, lon: float) -> str | None:
        if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
            return code
        return None

    return _country_of


def test_countryc_yields_cells_when_bounded():
    cells, radii = country_geo.cells_for_countries(
        ["SG"], country_of=_bbox_geocoder("SG"), base_res=2
    )
    total = sum(len(v) for v in cells.values())
    assert total >= 1  # the global res-2 walk produced ZERO; bounded gen fixes it
    assert "asia" in cells
    # every emitted cell carries a (small) per-cell radius
    assert radii and all(r <= 100.0 for r in radii.values())


def test_australia_yields_oceania_cells_when_bounded():
    cells, radii = country_geo.cells_for_countries(
        ["AU"], country_of=_bbox_geocoder("AU"), base_res=2
    )
    assert cells.get("oceania")  # AU lands in oceania, not asia
    assert "asia" not in cells
    assert country_geo.continent_order_for(cells) == ("oceania",)


def test_cells_are_confirmed_inside_the_country():
    # The geocoder only claims SG; cells outside SG's bbox must be dropped.
    cells, _ = country_geo.cells_for_countries(
        ["SG"], country_of=_bbox_geocoder("SG"), base_res=2
    )
    bbox = country_geo.bbox_for("SG")
    for continent_cells in cells.values():
        for cell in continent_cells:
            lat, lon = h3.cell_to_latlng(cell)
            assert bbox[0] <= lat <= bbox[1] and bbox[2] <= lon <= bbox[3]


# ── sampler honours per-cell radius ─────────────────────────────────────────
def test_sampler_uses_injected_per_cell_radius(tmp_path):
    cells, radii = country_geo.cells_for_countries(
        ["SG"], country_of=_bbox_geocoder("SG"), base_res=2
    )
    sampler = RegionSampler(
        state_dir=tmp_path,
        continent_order=country_geo.continent_order_for(cells),
        cells_by_continent=cells,
        cell_radius_km=radii,
        radius_km=100.0,
        seed=1,
    )
    regions = sampler.next_regions(3)
    assert regions
    for r in regions:
        # SG cells got the scaled-down radius, not the 100 km default.
        assert r.radius_km == radii[r.h3_index] < 100.0

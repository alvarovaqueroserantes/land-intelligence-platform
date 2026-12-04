"""Country-pack overrides must actually reach the four land agents that document them.

`CountryPack` is a frozen dataclass whose YAML blocks live in `.raw`. Four agents called
`pack.get(...)` / `pack[...]`, which raised inside a broad `except`, so a pack's `modular_capex`,
`financing`, `modular_fast_track` or `country_name` never took effect and every country silently got
the static (mostly CountryA) tables. These tests feed a pack with those blocks and require them used.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

import src.agentic_layer.services.country_pack as country_pack


@pytest.fixture
def fake_pack(monkeypatch):
    base = country_pack.load_country_pack("MY", allow_bootstrap=False)
    raw = dict(base.raw)
    raw["land_economics"] = {
        **(raw.get("land_economics") or {}),
        "modular_capex": {"factory_gate_eur_per_sqm": 777.0, "transport_eur_per_sqm": 11.0},
        # `benchmark_rate_pct` switches the pack path on; only keys the base profile knows are merged.
        "financing": {"benchmark_rate_pct": 2.75, "base_rate_pct": 3.1, "ltv_max": 0.7},
    }
    raw["modular_fast_track"] = {"program_name": "Test Fast Track", "fast_track_confidence": 0.9}
    pack = replace(base, country_iso2="XX", country_name="Testland", raw=raw)
    monkeypatch.setattr(country_pack, "load_country_pack", lambda *_a, **_k: pack)
    return pack


def test_construction_cost_uses_the_pack_modular_capex(fake_pack):
    from src.agentic_layer.agents.construction_cost_intelligence import _capex_prior_for

    prior = _capex_prior_for("XX")
    assert prior["factory_gate"] == 777.0
    assert prior["transport"] == 11.0


def test_financing_uses_the_pack_benchmark_rate(fake_pack):
    from src.agentic_layer.agents.financing_structure import _financing_profile_for

    profile = _financing_profile_for("XX")
    assert profile["base_rate_pct"] == 3.1
    assert profile["ltv_max"] == 0.7


def test_fast_track_uses_the_pack_program(fake_pack):
    from src.agentic_layer.agents.regulatory_zoning_fast_track import _program_for

    program = _program_for("XX")
    assert program is not None
    assert program["program_name"] == "Test Fast Track"


def test_macro_regime_uses_the_pack_country_name(fake_pack, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def _no_pycountry(name, *args, **kwargs):
        if name == "pycountry":
            raise ImportError("pycountry disabled for this test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_pycountry)
    from src.agentic_layer.agents.macro_regime import _country_name

    assert _country_name("XX") == "Testland"

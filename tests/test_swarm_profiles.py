"""M8 tests — swarm run profiles + SE-Asia profile → config + shadow dry-run."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from src.runtime.swarm import profiles
from src.runtime.swarm.conductor import SwarmConductor
from src.runtime.swarm.config import SwarmConfig, SwarmMode


def test_se_asia_profile_listed_and_loads():
    assert "se_asia" in profiles.list_profiles()
    env = profiles.load_profile("se_asia")
    assert env["REOS_SWARM_REGION_SOURCE"] == "global"
    assert env["REOS_SWARM_CONTINENT_ORDER"] == "asia"
    assert env["REOS_SWARM_MODE"] == "shadow"  # safe default
    assert env["REOS_SWARM_DAILY_BUDGET_UNITS"] == "3000"
    assert env["REOS_SWARM_DAILY_USD_CEILING"] == "25"


def test_unknown_profile_raises():
    with pytest.raises(FileNotFoundError):
        profiles.load_profile("does_not_exist")


def test_se_asia_full_is_exhaustive_self_extending_time_bounded():
    env = profiles.load_profile("se_asia_full")
    assert set(env["REOS_SWARM_ASSET_CLASSES"].split(",")) == {
        "industrial_land", "residential_land", "commercial_land",
        "agricultural_land", "mixed_development_land", "transit_oriented_land",
    }
    assert env["REOS_SWARM_ASSET_CLASS_UNION"] == "1"   # all six everywhere
    assert env["REOS_SWARM_TYPE_DETECTION"] == "1"    # + detect novel
    assert env["REOS_SWARM_AUTO_CREATE_EXPERTS"] == "1"  # + A3 build experts
    assert env["REOS_SWARM_DAILY_USD_CEILING"] == "50"   # protective $ money-fuse on by default (0 = uncapped)
    assert env["REOS_SWARM_MAX_RUNTIME_HOURS"] == "12"   # stop by time
    # SE-Asia focus + cross-run Neo4j accumulation are wired in.
    assert set(env["REOS_SWARM_COUNTRY_ALLOWLIST"].split(",")) == {
        "MY", "ID", "TH", "VN", "PH", "SG", "KH", "LA", "MM", "BN", "TL",
    }
    assert env["REOS_KG_CROSS_RUN_WRITEBACK"] == "1"
    assert env["REOS_KG_REVERSE_GEOCODE"] == "1"


def test_asset_class_union_runs_all_configured_plus_flags_novel():
    cfg = SwarmConfig(
        enabled=True,
        mode=SwarmMode.SHADOW,
        asset_classes=(
            "industrial_land", "residential_land", "commercial_land",
            "agricultural_land", "mixed_development_land", "transit_oriented_land",
        ),
        country_iso2="MY",
        type_detection=True,
        asset_class_union=True,
    )

    class _Detector:
        def detect(self, **_kw):
            return [
                SimpleNamespace(category="industrial_land"),     # known → already in the union
                SimpleNamespace(category="data_center_land"),    # novel → A3 queue
            ]

    conductor = SwarmConductor(
        cfg,
        kg_store=SimpleNamespace(get_hints_for_geography=lambda **_k: []),
        type_detector=_Detector(),
    )
    asset_classes = conductor._asset_classes_for(
        latitude=1.5, longitude=103.7, country_iso2="MY", continent="asia"
    )
    assert len(asset_classes) == 6  # every configured specialist runs
    assert "data_center_land" in conductor._cycle_unsupported  # novel → A3


def test_profile_maps_to_swarm_config(monkeypatch):
    for key, value in profiles.load_profile("se_asia").items():
        monkeypatch.setenv(key, value)
    cfg = SwarmConfig.from_env()
    assert cfg.enabled is True
    assert cfg.mode is SwarmMode.SHADOW
    assert cfg.region_source == "global"
    assert cfg.continent_order[0] == "asia"
    assert cfg.land_filter == "google"
    assert cfg.country_allowlist == frozenset({"MY", "ID", "TH", "VN", "PH", "SG", "KH", "LA", "MM", "BN", "TL"})
    assert cfg.type_detection is True
    assert cfg.auto_create_experts is True
    assert cfg.region_concurrency == 3
    assert cfg.desk_concurrency == 2
    assert cfg.subagent_dag is True
    assert cfg.daily_budget_units == 3000.0  # raised so the $ kill-switch is the binding cap
    assert cfg.daily_budget_usd == 25.0


def test_apply_profile_setdefault_lets_operator_win():
    snapshot = dict(os.environ)
    try:
        os.environ["REOS_SWARM_MODE"] = "live"  # operator override set first
        applied = profiles.apply_profile("se_asia")  # setdefault — must not clobber
        assert applied["REOS_SWARM_MODE"] == "shadow"  # the profile's value
        assert os.environ["REOS_SWARM_MODE"] == "live"  # but the env keeps the override
        assert os.environ["REOS_SWARM_REGION_SOURCE"] == "global"  # unset key took the profile
    finally:
        os.environ.clear()
        os.environ.update(snapshot)


def test_as_shell_exports_uses_setdefault_form():
    text = profiles.as_shell_exports("se_asia")
    lines = text.splitlines()
    assert all(line.startswith("export ") for line in lines)
    # setdefault semantics: ${VAR:-value} so an operator-set var wins.
    assert 'export REOS_SWARM_REGION_SOURCE="${REOS_SWARM_REGION_SOURCE:-global}"' in lines
    assert 'export REOS_SWARM_MODE="${REOS_SWARM_MODE:-shadow}"' in lines


def test_shell_exports_let_operator_override_in_a_subshell():
    import subprocess

    exports = profiles.as_shell_exports("se_asia")
    # Operator sets MODE=live BEFORE sourcing the profile → live must survive.
    script = f'export REOS_SWARM_MODE=live\n{exports}\necho "$REOS_SWARM_MODE $REOS_SWARM_REGION_SOURCE"'
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "live global"  # operator's mode wins; unset region takes the profile


def test_cli_list_and_export(capsys):
    assert profiles.main(["--list"]) == 0
    assert "se_asia" in capsys.readouterr().out
    assert profiles.main(["--export", "se_asia"]) == 0
    assert 'export REOS_SWARM_MODE="${REOS_SWARM_MODE:-shadow}"' in capsys.readouterr().out
    assert profiles.main(["--show", "nope"]) == 1


# ── shadow dry-run: prove the loop runs with the profile knobs, zero spend ──
class _StubKG:
    def get_hints_for_geography(self, *, country_iso2=None, asset_class=None):
        return [SimpleNamespace(canonical_name="Known Parcel")]


def test_shadow_dry_run_with_profile_knobs(tmp_path, monkeypatch):
    # Apply the profile, then force the safe/offline knobs for a hermetic cycle:
    # fixed region source (no H3/Google), no expert writes, parallel + DAG on.
    for key, value in profiles.load_profile("se_asia").items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("REOS_SWARM_REGION_SOURCE", "fixed")
    monkeypatch.setenv("REOS_SWARM_AUTO_CREATE_EXPERTS", "0")
    monkeypatch.setenv("REOS_SWARM_TYPE_DETECTION", "0")
    monkeypatch.setenv("REOS_SWARM_ASSET_CLASSES", "industrial_land,commercial_land")
    # Defensive: keep the profile's paid geo enrichers off for this offline cycle.
    monkeypatch.setenv("REOS_KG_REVERSE_GEOCODE", "0")
    monkeypatch.setenv("REOS_SWARM_GEO_ENRICH", "0")
    # Isolate this unit test from the PROCESS-GLOBAL LLM telemetry meter. The
    # conductor attributes all process-wide LLM $ (``get_llm_metrics_snapshot``)
    # to its budget via ``_sync_llm_usd``. Sibling tests and collection-time
    # imports call ``load_dotenv()`` and can construct a live LLM client (cached
    # at import, so unsetting keys here can't undo it) whose calls land in that
    # shared meter — which would then be misattributed to this shadow cycle and
    # break the zero-spend invariant below. Pinning the meter to zero keeps the
    # real shadow gates intact (unit/provider spend, jobs, all reports "planned")
    # while measuring only the swarm's OWN spend decisions, not unrelated
    # process-wide LLM usage.
    monkeypatch.setattr(
        "src.runtime.llm_telemetry.get_llm_metrics_snapshot",
        lambda: {"totals": {"cost_usd": 0.0}, "providers": {}, "by_provider": {}, "by_role": {}, "by_region": {}},
    )

    cfg = SwarmConfig.from_env()
    cfg = SwarmConfig(**{**cfg.__dict__, "runtime_dir": tmp_path})
    conductor = SwarmConductor(cfg, kg_store=_StubKG())
    cycle = conductor.run_cycle()

    assert cycle.mode == "shadow"
    assert cycle.desks_run >= 1
    assert all(r.action == "planned" for r in cycle.reports)
    # zero spend in shadow; the DAG annotation is present (subagent_dag=1)
    assert conductor._budget.spent_usd_today() == 0.0
    assert all(len(r.subagents) == 4 for r in cycle.reports)

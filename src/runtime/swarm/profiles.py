"""Swarm run profiles (M8) — named env-var bundles for autonomous runs.

A profile is a small YAML under `config/swarm_profiles/<name>.yaml` with an
`env:` block of `REOS_SWARM_*` (and related) settings. It bundles the knobs for a
specific run — e.g. the SE-Asia multi-hour validation walk — so the operator
launches with one switch instead of a wall of env vars, and the run is
reproducible + reviewable in version control.

The launcher (`scripts/run_swarm.sh`) sources a profile via
`eval "$(python -m src.runtime.swarm.profiles --export <name>)"`. Profiles are
SHADOW + budget-capped by default; the operator overrides `REOS_SWARM_MODE=live`
(and provides keys) for the real run. `apply_profile` uses `setdefault`
semantics by default, so an explicit env override always wins over the profile.

CLI::

    python -m src.runtime.swarm.profiles --list
    python -m src.runtime.swarm.profiles --show se_asia
    python -m src.runtime.swarm.profiles --export se_asia   # shell `export` lines
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

PROFILES_DIR = Path(__file__).resolve().parents[3] / "config" / "swarm_profiles"


def list_profiles() -> list[str]:
    if not PROFILES_DIR.is_dir():
        return []
    return sorted(p.stem for p in PROFILES_DIR.glob("*.yaml"))


def _profile_path(name: str) -> Path:
    return PROFILES_DIR / f"{name}.yaml"


def load_profile(name: str) -> dict[str, str]:
    """Return the profile's `env` block as a `{VAR: value}` string map.

    Raises `FileNotFoundError` for an unknown profile, `ValueError` for a
    malformed file."""
    path = _profile_path(name)
    if not path.is_file():
        raise FileNotFoundError(f"Unknown swarm profile {name!r}. Available: {list_profiles()}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    env = data.get("env", {})
    if not isinstance(env, dict):
        raise ValueError(f"Profile {name!r} has no valid `env:` mapping.")
    return {str(k): str(v) for k, v in env.items()}


def apply_profile(name: str, *, override: bool = False) -> dict[str, str]:
    """Apply the profile to `os.environ` and return the map that was applied.

    Default (`override=False`) uses `setdefault` so an env var already set by
    the operator wins over the profile (explicit > profile)."""
    env = load_profile(name)
    for key, value in env.items():
        if override:
            os.environ[key] = value
        else:
            os.environ.setdefault(key, value)
    return env


def as_shell_exports(name: str) -> str:
    """Render the profile as POSIX `export VAR="${VAR:-value}"` lines.

    The `${VAR:-value}` form gives **setdefault** semantics in the shell (same as
    `apply_profile`): a variable the operator already set in the environment wins
    over the profile. This is what makes
    `SWARM_PROFILE=se_asia REOS_SWARM_MODE=live make swarm-run` actually run LIVE —
    a plain `export VAR=value` would clobber the operator's `live` with the
    profile's `shadow`."""
    env = load_profile(name)
    lines: list[str] = []
    for key, value in env.items():
        # Keys are env-var identifiers; values in our profiles are simple tokens.
        # Quote the fallback so spaces/specials survive; the ${VAR:-...} wrapper
        # preserves any operator-set value.
        lines.append(f'export {key}="${{{key}:-{value}}}"')
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="swarm.profiles", description="Swarm run profiles.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true", help="List available profiles.")
    group.add_argument("--show", metavar="NAME", help="Print a profile's env map.")
    group.add_argument("--export", metavar="NAME", help="Print shell `export` lines.")
    args = parser.parse_args(argv)

    if args.list:
        for name in list_profiles():
            print(name)
        return 0
    try:
        if args.show:
            for key, value in load_profile(args.show).items():
                print(f"{key}={value}")
        else:
            print(as_shell_exports(args.export))
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

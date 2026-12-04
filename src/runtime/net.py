"""Network security helpers shared across provider clients.

Single source of truth for TLS verification. **Secure by default**: every HTTP
client in the codebase must pass ``verify=tls_verify()`` instead of a hard-coded
``verify=False``. Verification can only be relaxed in a development environment,
and even then only via an explicit env flag — never silently in production.

Resolves D-004 (TLS verification disabled on external clients carrying API keys).
"""
from __future__ import annotations

import os

_FALSEY = {"0", "false", "no", "off", ""}
_DEV_ENVS = {"development", "dev", "local"}


def is_development() -> bool:
    """True when ``REOS_ENV`` names a development environment (default: production)."""
    return os.getenv("REOS_ENV", "production").strip().lower() in _DEV_ENVS


def tls_verify() -> bool | str:
    """Return the ``verify`` argument for an httpx/requests client.

    Resolution order:
      1. ``REOS_CORP_CA_PEM`` — path to a corporate CA bundle (returned as-is so
         clients behind a TLS-inspecting proxy still verify against the corp CA).
      2. ``REOS_VERIFY_SSL`` — set falsey ("0"/"false"/"no"/"off") to DISABLE
         verification. Disabling is **refused** unless ``REOS_ENV`` is a
         development environment.
      3. Default: ``True`` (verification on).
    """
    ca_bundle = os.getenv("REOS_CORP_CA_PEM", "").strip()
    if ca_bundle:
        return ca_bundle

    raw = os.getenv("REOS_VERIFY_SSL", "true").strip().lower()
    verify = raw not in _FALSEY
    if not verify and not is_development():
        raise RuntimeError(
            "TLS verification cannot be disabled outside development: "
            "REOS_VERIFY_SSL is falsey but REOS_ENV is not 'development'. "
            "Set REOS_CORP_CA_PEM to a custom CA bundle, or enable verification."
        )
    return verify

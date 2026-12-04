"""TD-001 / Phase-0 — route-level RBAC + fail-closed auth tests.

`require_role` is the single authorization enforcement point for FastAPI
routes. The Phase-0 contract:

  - Auth is **fail-closed**: open modes ("off"/"none"/"dev") are permitted only
    when ``REOS_ENV`` is a development environment. In production an open posture
    must be rejected (`assert_secure_auth`) — resolves D-002.
  - OIDC tokens are **verified against the IdP JWKS** (signature + alg + exp +
    aud + iss). There is no unverified-decode fallback — resolves D-003. The
    verification call (`_verified_oidc_claims`) is isolated so role-intersection
    logic can be unit-tested by monkeypatching it.

Tests drive the dependency directly with a stub Request (no HTTP client).
"""
from __future__ import annotations

from typing import Any

import pytest
from fastapi import HTTPException

import src.runtime.security.auth as auth_mod
from src.runtime.security.auth import (
    AuthContext,
    assert_secure_auth,
    auth_enforced,
    auth_mode,
    require_role,
)


class _StubRequest:
    """Minimal Request stand-in: only `.headers` is read by the auth resolver."""

    def __init__(self, headers: dict[str, str] | None = None) -> None:
        self.headers = headers or {}


# ---------------------------------------------------------------------------
# Mode resolution + fail-closed startup guard
# ---------------------------------------------------------------------------


def test_auth_mode_defaults_to_off_in_development(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REOS_ENV", "development")
    monkeypatch.delenv("REOS_AUTH_MODE", raising=False)
    assert auth_mode() == "off"
    assert auth_enforced() is False


def test_auth_mode_defaults_to_oidc_in_production(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REOS_ENV", "production")
    monkeypatch.delenv("REOS_AUTH_MODE", raising=False)
    assert auth_mode() == "oidc"
    assert auth_enforced() is True


def test_assert_secure_auth_raises_when_open_in_production(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REOS_ENV", "production")
    monkeypatch.setenv("REOS_AUTH_MODE", "off")
    with pytest.raises(RuntimeError):
        assert_secure_auth()


def test_assert_secure_auth_ok_in_development(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REOS_ENV", "development")
    monkeypatch.setenv("REOS_AUTH_MODE", "off")
    assert_secure_auth()  # must not raise


def test_assert_secure_auth_ok_when_enforced_in_production(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REOS_ENV", "production")
    monkeypatch.setenv("REOS_AUTH_MODE", "oidc")
    assert_secure_auth()  # enforced → fine


def test_auth_enforced_true_for_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REOS_AUTH_MODE", "api_key")
    assert auth_enforced() is True


# ---------------------------------------------------------------------------
# Open (development) mode: pass-through
# ---------------------------------------------------------------------------


def test_require_role_off_mode_passes_through(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REOS_ENV", "development")
    monkeypatch.delenv("REOS_AUTH_MODE", raising=False)
    guard = require_role("operator")
    ctx = guard(_StubRequest())  # type: ignore[arg-type]
    assert isinstance(ctx, AuthContext)
    assert "operator" in ctx.roles


def test_open_mode_rejected_in_production(monkeypatch: pytest.MonkeyPatch) -> None:
    """Defence in depth: even if startup is bypassed, resolving an open context
    in production must not silently grant access."""
    monkeypatch.setenv("REOS_ENV", "production")
    monkeypatch.setenv("REOS_AUTH_MODE", "off")
    guard = require_role("operator")
    with pytest.raises(HTTPException) as excinfo:
        guard(_StubRequest())  # type: ignore[arg-type]
    assert excinfo.value.status_code == 500


# ---------------------------------------------------------------------------
# API key mode (constant-time compare)
# ---------------------------------------------------------------------------


def test_require_role_api_key_missing_key_raises_401(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REOS_AUTH_MODE", "api_key")
    monkeypatch.setenv("REOS_API_KEY", "secret-value")
    guard = require_role("operator")
    with pytest.raises(HTTPException) as excinfo:
        guard(_StubRequest())  # type: ignore[arg-type]
    assert excinfo.value.status_code == 401


def test_require_role_api_key_accepts_when_key_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REOS_AUTH_MODE", "api_key")
    monkeypatch.setenv("REOS_API_KEY", "secret-value")
    guard = require_role("operator")
    ctx = guard(_StubRequest({"x-api-key": "secret-value"}))  # type: ignore[arg-type]
    assert "operator" in ctx.roles


# ---------------------------------------------------------------------------
# OIDC mode — signature verification + role intersection
# ---------------------------------------------------------------------------


def _patch_claims(monkeypatch: pytest.MonkeyPatch, claims: dict[str, Any]) -> None:
    """Stub the verified-claims extraction (signature checked elsewhere)."""
    monkeypatch.setattr(auth_mod, "_verified_oidc_claims", lambda _token: claims)


def test_require_role_oidc_accepts_matching_role(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REOS_AUTH_MODE", "oidc")
    _patch_claims(monkeypatch, {"sub": "test-user", "roles": ["operator", "viewer"]})
    guard = require_role("operator", "admin")
    ctx = guard(_StubRequest({"authorization": "Bearer h.p.s"}))  # type: ignore[arg-type]
    assert ctx.subject == "test-user"
    assert "operator" in ctx.roles


def test_require_role_oidc_rejects_missing_role(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REOS_AUTH_MODE", "oidc")
    _patch_claims(monkeypatch, {"sub": "test-user", "roles": ["viewer"]})
    guard = require_role("operator", "admin")
    with pytest.raises(HTTPException) as excinfo:
        guard(_StubRequest({"authorization": "Bearer h.p.s"}))  # type: ignore[arg-type]
    assert excinfo.value.status_code == 403
    detail: Any = excinfo.value.detail
    assert isinstance(detail, dict)
    assert detail.get("requiredRoles") == ["operator", "admin"]


def test_require_role_oidc_rejects_when_no_bearer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REOS_AUTH_MODE", "oidc")
    guard = require_role("operator")
    with pytest.raises(HTTPException) as excinfo:
        guard(_StubRequest())  # type: ignore[arg-type]
    assert excinfo.value.status_code == 401


def test_require_role_oidc_role_match_is_case_insensitive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REOS_AUTH_MODE", "oidc")
    _patch_claims(monkeypatch, {"sub": "u", "roles": ["Operator"]})
    guard = require_role("OPERATOR")
    ctx = guard(_StubRequest({"authorization": "Bearer h.p.s"}))  # type: ignore[arg-type]
    assert any(role.lower() == "operator" for role in ctx.roles)


def test_oidc_missing_jwks_config_is_5xx(monkeypatch: pytest.MonkeyPatch) -> None:
    """With OIDC enabled but no JWKS/audience/issuer (or no PyJWT), the verifier
    must fail with a 500 — never fall back to trusting an unverified token."""
    monkeypatch.setenv("REOS_AUTH_MODE", "oidc")
    for var in ("REOS_OIDC_JWKS_URL", "REOS_OIDC_AUDIENCE", "REOS_OIDC_ISSUER"):
        monkeypatch.delenv(var, raising=False)
    guard = require_role("operator")
    with pytest.raises(HTTPException) as excinfo:
        guard(_StubRequest({"authorization": "Bearer h.p.s"}))  # type: ignore[arg-type]
    assert excinfo.value.status_code == 500


def test_unverified_jwt_decoder_is_gone() -> None:
    """Regression guard for D-003: the unverified decoder must not exist."""
    assert not hasattr(auth_mod, "_decode_unverified_jwt_payload")

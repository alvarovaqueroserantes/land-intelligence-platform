"""API-key / OIDC auth helpers — **fail-closed in production**.

Auth posture is governed by two environment variables:

  * ``REOS_ENV`` — ``"development"`` (also ``"dev"``/``"local"``) permits an open
    auth posture for local work. Anything else (default ``"production"``) is
    treated as production and **requires** an enforced mode.
  * ``REOS_AUTH_MODE`` — ``"off"``/``"none"``/``"dev"`` (open), ``"api_key"`` or
    ``"oidc"``. When unset it defaults to ``"off"`` in development and
    ``"oidc"`` in production.

``assert_secure_auth()`` is called at FastAPI startup and refuses to boot an
open auth posture in a non-development environment (resolves D-002). OIDC tokens
are verified against the IdP's JWKS — signature + ``alg`` + ``exp`` + ``aud`` +
``iss`` — with **no unverified fallback** (resolves D-003).

Route-level RBAC (TD-001): use ``Depends(require_role("operator", ...))`` on any
route that mutates state.
"""
from __future__ import annotations

import hmac
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Iterable

from fastapi import HTTPException, Request


@dataclass(frozen=True)
class AuthContext:
    subject: str
    roles: tuple[str, ...]
    tenant_id: str = "default"
    workspace_id: str = "default"
    project_id: str = "default"


_OPEN_MODES = {"", "off", "none", "dev"}
_DEV_ENVS = {"development", "dev", "local"}


def _environment() -> str:
    return os.getenv("REOS_ENV", "production").strip().lower()


def is_development() -> bool:
    return _environment() in _DEV_ENVS


def auth_mode() -> str:
    """Resolve the active auth mode.

    Honors an explicit ``REOS_AUTH_MODE``; otherwise defaults to ``off`` in a
    development environment and ``oidc`` in production (secure default).
    """
    raw = os.getenv("REOS_AUTH_MODE", "").strip().lower()
    if raw:
        return raw
    return "off" if is_development() else "oidc"


def auth_enforced() -> bool:
    """Whether route-level RBAC is enforced for the current process."""
    return auth_mode() not in _OPEN_MODES


def assert_secure_auth() -> None:
    """Fail-closed startup guard — refuse to run open auth outside development.

    Call once at application startup. Raising here means a production deploy
    that forgets to configure auth fails fast and loud instead of silently
    serving every endpoint to anonymous callers (D-002).
    """
    if not is_development() and not auth_enforced():
        raise RuntimeError(
            "Refusing to start with open auth in a non-development environment. "
            f"REOS_AUTH_MODE resolved to '{auth_mode() or 'off'}' while "
            f"REOS_ENV='{_environment()}'. Set REOS_AUTH_MODE=oidc (or api_key) "
            "for production, or REOS_ENV=development for local use."
        )


def _bearer_token(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    if not auth.lower().startswith("bearer "):
        return None
    return auth.split(" ", 1)[1].strip()


@lru_cache(maxsize=8)
def _jwks_client(jwks_url: str):
    """Cache one PyJWKClient per JWKS URL (it caches signing keys internally)."""
    from jwt import PyJWKClient  # lazy: only OIDC mode needs PyJWT

    return PyJWKClient(jwks_url)


def _verified_oidc_claims(token: str) -> dict[str, Any]:
    """Verify a JWT against the configured IdP JWKS. No unverified fallback (D-003).

    Isolated from :func:`resolve_auth_context` so that role-intersection logic
    can be unit-tested by monkeypatching this function, while signature
    verification is exercised directly.
    """
    try:
        import jwt  # PyJWT[crypto]
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise HTTPException(
            status_code=500,
            detail="OIDC mode requires the 'pyjwt[crypto]' package.",
        ) from exc

    jwks_url = os.getenv("REOS_OIDC_JWKS_URL", "").strip()
    audience = os.getenv("REOS_OIDC_AUDIENCE", "").strip()
    issuer = os.getenv("REOS_OIDC_ISSUER", "").strip()
    if not (jwks_url and audience and issuer):
        raise HTTPException(
            status_code=500,
            detail=(
                "OIDC misconfigured: set REOS_OIDC_JWKS_URL, REOS_OIDC_AUDIENCE "
                "and REOS_OIDC_ISSUER."
            ),
        )
    try:
        signing_key = _jwks_client(jwks_url).get_signing_key_from_jwt(token)
        return jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256", "ES256"],  # never accept "none"
            audience=audience,
            issuer=issuer,
            options={"require": ["exp", "aud", "iss"]},
        )
    except HTTPException:
        raise
    except Exception as exc:  # invalid signature / expired / wrong aud or iss
        raise HTTPException(status_code=401, detail="Invalid or untrusted token") from exc


def resolve_auth_context(request: Request) -> AuthContext:
    mode = auth_mode()

    if mode in _OPEN_MODES:
        # Only reachable in development; assert_secure_auth blocks prod at boot.
        if not is_development():
            raise HTTPException(
                status_code=500,
                detail="Auth misconfigured: open mode resolved in production.",
            )
        return AuthContext(
            subject="local-dev",
            roles=("admin", "operator", "analyst", "viewer"),
        )

    if mode == "api_key":
        expected = os.getenv("REOS_API_KEY")
        provided = request.headers.get("x-api-key")
        if not expected or not provided or not hmac.compare_digest(str(provided), str(expected)):
            raise HTTPException(status_code=401, detail="Invalid API key")
        return AuthContext(subject="api-key", roles=("admin", "operator", "analyst", "viewer"))

    if mode == "oidc":
        token = _bearer_token(request)
        if not token:
            raise HTTPException(status_code=401, detail="Missing bearer token")
        claims = _verified_oidc_claims(token)
        roles = claims.get("roles") or claims.get("groups") or ["viewer"]
        if isinstance(roles, str):
            roles = [roles]
        return AuthContext(
            subject=str(claims.get("sub", "oidc-user")),
            roles=tuple(str(role) for role in roles),
            tenant_id=str(claims.get("tenant_id", "default")),
            workspace_id=str(claims.get("workspace_id", "default")),
            project_id=str(claims.get("project_id", "default")),
        )

    raise HTTPException(status_code=500, detail=f"Unsupported REOS_AUTH_MODE: {mode}")


def require_role(*allowed_roles: str) -> Callable[..., AuthContext]:
    """Build a FastAPI dependency that enforces ``allowed_roles`` membership.

    When auth is not enforced (development + open mode), the dependency returns
    the development context and never raises. When auth is enforced, the request
    must carry an accepted token and the resolved context must contain at least
    one of ``allowed_roles``; otherwise a 403 is returned.
    """
    allowed: tuple[str, ...] = tuple(role.strip() for role in allowed_roles if role and role.strip())

    def _guard(request: Request) -> AuthContext:
        context = resolve_auth_context(request)
        if not auth_enforced():
            return context
        if not allowed:
            return context
        if _intersects(context.roles, allowed):
            return context
        raise HTTPException(
            status_code=403,
            detail={
                "error": "forbidden",
                "message": "Missing required role.",
                "requiredRoles": list(allowed),
            },
        )

    return _guard


def _intersects(present: Iterable[str], required: Iterable[str]) -> bool:
    present_set = {str(role).strip().lower() for role in present if role}
    required_set = {str(role).strip().lower() for role in required if role}
    return bool(present_set & required_set)

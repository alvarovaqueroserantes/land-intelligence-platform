"""Phase 1C — typed settings + fail-fast boot validation (D-057)."""
from __future__ import annotations

import pytest

from src.config.typed_settings import Settings


def _settings(monkeypatch: pytest.MonkeyPatch, **env: str) -> Settings:
    # Clear the relevant vars first so the test is hermetic.
    for var in (
        "REOS_ENV", "REOS_AUTH_MODE", "REOS_VERIFY_SSL", "REOS_CORP_CA_PEM",
        "REOS_KG_STORE", "REOS_VECTOR_STORE", "REOS_POSTGRES_DSN", "DATABASE_URL",
        "REOS_PGVECTOR_DSN", "REOS_LANDINTEL_FAIL_OPEN", "REOS_CONSTITUTIONAL_STRICT",
        "REOS_OIDC_JWKS_URL", "REOS_OIDC_AUDIENCE", "REOS_OIDC_ISSUER",
    ):
        monkeypatch.delenv(var, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return Settings()


# ── defaults ──────────────────────────────────────────────────────────────


def test_secure_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _settings(monkeypatch)
    assert s.environment == "production"
    assert s.verify_ssl is True
    assert s.auth_mode == "oidc"          # prod default is fail-closed
    assert s.auth_enforced is True
    assert s.landintel_fail_open is False  # strict default folded from freeze
    assert s.constitutional_strict is True
    assert s.kg_store == "json"


def test_auth_mode_defaults_off_in_development(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _settings(monkeypatch, REOS_ENV="development")
    assert s.is_development is True
    assert s.auth_mode == "off"
    assert s.auth_enforced is False


def test_bool_coercion_from_strings(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _settings(monkeypatch, REOS_VERIFY_SSL="false", REOS_LANDINTEL_FAIL_OPEN="true",
                  REOS_ENV="development")
    assert s.verify_ssl is False
    assert s.landintel_fail_open is True


def test_postgres_dsn_alias_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _settings(monkeypatch, DATABASE_URL="<REDACTED>h:5432/arx")
    assert s.postgres_dsn == "<REDACTED>h:5432/arx"


def test_cors_origin_list(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _settings(monkeypatch, REOS_CORS_ORIGINS="https://a.example, https://b.example")
    assert s.cors_origin_list == ["https://a.example", "https://b.example"]


# ── validate_startup ────────────────────────────────────────────────────────


def test_validate_startup_raises_open_auth_in_prod(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _settings(monkeypatch, REOS_ENV="production", REOS_AUTH_MODE="off")
    with pytest.raises(RuntimeError):
        s.validate_startup()


def test_validate_startup_raises_tls_off_in_prod(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _settings(monkeypatch, REOS_ENV="production", REOS_AUTH_MODE="api_key",
                  REOS_VERIFY_SSL="false")
    with pytest.raises(RuntimeError):
        s.validate_startup()


def test_validate_startup_ok_in_development(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _settings(monkeypatch, REOS_ENV="development", REOS_VERIFY_SSL="false")
    assert s.validate_startup() == []  # no fatal issues, no warnings


def test_validate_startup_warns_pg_without_dsn(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _settings(monkeypatch, REOS_ENV="development", REOS_KG_STORE="postgres")
    warnings = s.validate_startup()
    assert any("Postgres DSN" in w for w in warnings)

"""Typed, validated application settings (Phase 1C — D-057).

A single ``pydantic-settings`` object for the security- and infra-critical
configuration, with **fail-fast boot validation**. This is additive: the legacy
``src.config.settings.Config`` keeps working; new code (and the FastAPI startup
guard) reads through :func:`get_settings`, and the production defaults that used
to live only in the retired freeze manifest are now real, typed defaults here.

Resolves D-057 (config was ~290 scattered ``os.getenv`` with no validation) and
folds the strict freeze defaults in (D-059).
"""
from __future__ import annotations

import logging
from functools import lru_cache

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

_DEV_ENVS = {"development", "dev", "local"}
_OPEN_AUTH = {"", "off", "none", "dev"}


class Settings(BaseSettings):
    # Env vars are read from the process environment (python-dotenv loads `.env`
    # into os.environ at import elsewhere); we do not re-parse the file here.
    model_config = SettingsConfigDict(case_sensitive=False, extra="ignore")

    # ── environment & auth ────────────────────────────────────────────────
    environment: str = Field("production", validation_alias="REOS_ENV")
    auth_mode_raw: str = Field("", validation_alias="REOS_AUTH_MODE")
    api_key: str = Field("", validation_alias="REOS_API_KEY")
    oidc_jwks_url: str = Field("", validation_alias="REOS_OIDC_JWKS_URL")
    oidc_audience: str = Field("", validation_alias="REOS_OIDC_AUDIENCE")
    oidc_issuer: str = Field("", validation_alias="REOS_OIDC_ISSUER")
    cors_origins: str = Field(
        "http://localhost:3077,http://localhost:3000",
        validation_alias="REOS_CORS_ORIGINS",
    )

    # ── TLS ───────────────────────────────────────────────────────────────
    verify_ssl: bool = Field(True, validation_alias="REOS_VERIFY_SSL")
    corp_ca_pem: str = Field("", validation_alias="REOS_CORP_CA_PEM")

    # ── persistence backends ──────────────────────────────────────────────
    kg_store: str = Field("json", validation_alias="REOS_KG_STORE")
    vector_store: str = Field("faiss", validation_alias="REOS_VECTOR_STORE")
    postgres_dsn: str = Field(
        "",
        validation_alias=AliasChoices("REOS_POSTGRES_DSN", "DATABASE_URL", "REOS_PGVECTOR_DSN"),
    )
    # Neo4j native-graph KG backbone (REOS_KG_STORE=neo4j; AuraDB managed cloud).
    neo4j_uri: str = Field("", validation_alias="NEO4J_URI")
    neo4j_username: str = Field(
        "", validation_alias=AliasChoices("NEO4J_USERNAME", "NEO4J_USER")
    )
    neo4j_password: str = Field("", validation_alias="NEO4J_PASSWORD")

    # ── LLM ───────────────────────────────────────────────────────────────
    claude_model: str = Field("claude-sonnet-4-6", validation_alias="REOS_CLAUDE_MODEL")
    llm_fallback_enabled: bool = Field(False, validation_alias="REOS_LLM_FALLBACK_ENABLED")
    llm_max_tokens: int = Field(4096, validation_alias="REOS_LLM_MAX_TOKENS")
    # DeepSeek + Model Router (M1; OpenAI-compatible, opt-in for swarm sub-agents).
    deepseek_api_key: str = Field("", validation_alias="DEEPSEEK_API_KEY")
    deepseek_model: str = Field("deepseek-v4-flash", validation_alias="REOS_DEEPSEEK_MODEL")
    deepseek_base_url: str = Field(
        "https://api.deepseek.com/v1", validation_alias="REOS_DEEPSEEK_BASE_URL"
    )
    model_router_enabled: bool = Field(False, validation_alias="REOS_MODEL_ROUTER")
    model_router_cascade: bool = Field(False, validation_alias="REOS_MODEL_ROUTER_CASCADE")

    # ── strict production defaults (formerly the freeze manifest, D-059) ───
    landintel_fail_open: bool = Field(False, validation_alias="REOS_LANDINTEL_FAIL_OPEN")
    constitutional_strict: bool = Field(True, validation_alias="REOS_CONSTITUTIONAL_STRICT")
    require_approved_registry: bool = Field(True, validation_alias="REOS_REQUIRE_APPROVED_REGISTRY")
    circuit_breaker_provider_check: bool = Field(
        True, validation_alias="REOS_CIRCUIT_BREAKER_PROVIDER_CHECK"
    )

    @field_validator("environment", "auth_mode_raw", "kg_store", "vector_store", mode="before")
    @classmethod
    def _lower_strip(cls, v):  # noqa: ANN001
        return str(v).strip().lower() if v is not None else v

    # ── derived ───────────────────────────────────────────────────────────
    @property
    def is_development(self) -> bool:
        return self.environment in _DEV_ENVS

    @property
    def auth_mode(self) -> str:
        """Resolved auth mode: explicit value, else off in dev / oidc in prod."""
        if self.auth_mode_raw:
            return self.auth_mode_raw
        return "off" if self.is_development else "oidc"

    @property
    def auth_enforced(self) -> bool:
        return self.auth_mode not in _OPEN_AUTH

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def validate_startup(self) -> list[str]:
        """Fail fast on insecure/inconsistent config; return non-fatal warnings.

        Raises RuntimeError on security-critical misconfiguration (mirrors and
        complements auth.assert_secure_auth + net.tls_verify). Soft issues
        (backend selected but DSN missing) are returned as warnings.
        """
        if not self.is_development and not self.auth_enforced:
            raise RuntimeError(
                "Open auth posture in a non-development environment "
                f"(REOS_ENV={self.environment!r}, auth_mode={self.auth_mode!r}). "
                "Set REOS_AUTH_MODE=oidc|api_key or REOS_ENV=development."
            )
        if not self.is_development and not self.verify_ssl and not self.corp_ca_pem:
            raise RuntimeError(
                "TLS verification disabled in a non-development environment. "
                "Set REOS_CORP_CA_PEM or enable REOS_VERIFY_SSL."
            )
        if self.auth_mode == "oidc" and not (
            self.oidc_jwks_url and self.oidc_audience and self.oidc_issuer
        ):
            # Not fatal at boot (only fatal when a request is actually verified),
            # but surface it loudly.
            logger.warning(
                "OIDC auth selected but REOS_OIDC_JWKS_URL/AUDIENCE/ISSUER are "
                "incomplete — token verification will 500 until configured."
            )

        warnings: list[str] = []
        if self.kg_store == "postgres" and not self.postgres_dsn:
            warnings.append("REOS_KG_STORE=postgres but no Postgres DSN — will fall back to JSON.")
        if self.kg_store == "neo4j" and not (
            self.neo4j_uri and self.neo4j_username and self.neo4j_password
        ):
            warnings.append(
                "REOS_KG_STORE=neo4j but NEO4J_URI/USERNAME/PASSWORD incomplete — "
                "will fall back to JSON."
            )
        if self.vector_store == "pgvector" and not self.postgres_dsn:
            warnings.append("REOS_VECTOR_STORE=pgvector but no DSN — will fall back to FAISS.")
        for w in warnings:
            logger.warning(w)
        return warnings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide cached settings. Tests construct ``Settings()`` directly to
    pick up monkeypatched env vars."""
    return Settings()

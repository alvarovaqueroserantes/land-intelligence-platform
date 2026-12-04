"""Model Router (M1) — provider-agnostic, tiered route + cascade.

Maps each agent *role* to a *tier*; each tier lists ordered model *candidates*
cheap→premium (`config/model_router.yaml`). This is the FrugalGPT-style routing
layer for the autonomous Flow-1 swarm: high-frequency extraction runs on cheap
models (DeepSeek), premium models (Claude Opus) are reserved for the Tribunal,
and — with cascade enabled — a low-confidence / invalid response from a cheap
candidate escalates to the next one up.

Design:
- **Opt-in.** The existing 7 Claude role builders + the LandIntel per-role
  clients are unchanged and remain the platform default. The router is new
  scaffolding the swarm sub-agents (M4) call explicitly.
- **Config-driven.** Model ids, prices, RPM, and the role→tier map all live in
  YAML. Code never hardcodes a model id. Adding a provider (e.g. Gemini) means
  adding a YAML candidate + one branch in `_build_candidate`.
- **Graceful degradation.** `build_for_role` tries the tier's primary candidate
  and falls through to the next when a provider key is missing — so a missing
  `DEEPSEEK_API_KEY` silently routes to Claude rather than breaking a run.
- **Token isolation.** Per-(provider,model) RPM rate limiters give backpressure
  without one role starving another.

Reference: docs/technical/model-router.md, docs/technical/swarm-multiagent-architecture.md.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "model_router.yaml"


def _flag_enabled(name: str) -> bool:
    return str(os.getenv(name, "")).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ModelSpec:
    """One model candidate within a tier."""

    provider: str
    id: str
    in_per_mtok: float = 0.0
    out_per_mtok: float = 0.0
    rpm: int = 0  # 0 → unlimited

    @property
    def key(self) -> str:
        return f"{self.provider}:{self.id}"


class RoleRateLimiter:
    """Thread-safe sliding-window RPM limiter (per provider+model).

    `rpm <= 0` means unlimited. Injectable `clock`/`sleep` make it
    deterministically testable without real time."""

    def __init__(
        self,
        rpm: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        window_s: float = 60.0,
    ) -> None:
        self.rpm = max(0, int(rpm))
        self._clock = clock
        self._sleep = sleep
        self._window = window_s
        self._times: deque[float] = deque()
        self._lock = threading.Lock()

    def _evict(self, now: float) -> None:
        while self._times and now - self._times[0] >= self._window:
            self._times.popleft()

    def try_acquire(self) -> bool:
        """Non-blocking: True if a slot was taken, False if the window is full."""
        if self.rpm <= 0:
            return True
        with self._lock:
            now = self._clock()
            self._evict(now)
            if len(self._times) >= self.rpm:
                return False
            self._times.append(now)
            return True

    def acquire(self) -> None:
        """Blocking: sleep until a slot frees up (no-op when unlimited)."""
        if self.rpm <= 0:
            return
        with self._lock:
            now = self._clock()
            self._evict(now)
            if len(self._times) >= self.rpm:
                sleep_for = self._window - (now - self._times[0])
                if sleep_for > 0:
                    self._sleep(sleep_for)
                now = self._clock()
                self._evict(now)
            self._times.append(now)


def default_accept(result: Any) -> bool:
    """Default cascade-acceptance predicate: accept any non-empty text response.

    Callers that need confidence/validity-based escalation pass their own
    predicate to `build_for_role(..., accept=...)`."""
    content = getattr(result, "content", result)
    if content is None:
        return False
    text = content if isinstance(content, str) else str(content)
    return bool(text.strip())


class CascadingChatModel:
    """Invoke an ordered list of (spec, model) candidates cheap→premium,
    returning the first response that passes `accept`. Escalates on rejection;
    returns the last (premium) response if none pass. Rate-limited per
    candidate. Telemetry is captured inside each underlying model's `invoke`."""

    def __init__(
        self,
        *,
        candidates: list[tuple[ModelSpec, Any]],
        role: str,
        accept: Callable[[Any], bool],
        router: ModelRouter | None = None,
    ) -> None:
        if not candidates:
            raise ValueError("CascadingChatModel requires at least one candidate.")
        self._candidates = candidates
        self.role = role
        self._accept = accept
        self._router = router

    def invoke(self, messages: Any) -> Any:
        last: Any = None
        last_exc: Exception | None = None
        for spec, model in self._candidates:
            if self._router is not None:
                self._router.rate_limiter_for(spec).acquire()
            try:
                result = model.invoke(messages)
            except Exception as exc:  # noqa: BLE001 — try the next tier up
                last_exc = exc
                logger.warning(
                    "ModelRouter cascade: candidate %s failed for role=%s (%s); escalating.",
                    spec.key,
                    self.role,
                    exc,
                )
                continue
            last = result
            if self._accept(result):
                return result
            logger.info(
                "ModelRouter cascade: candidate %s response rejected for role=%s; escalating.",
                spec.key,
                self.role,
            )
        if last is not None:
            return last
        raise RuntimeError(
            f"ModelRouter cascade exhausted for role={self.role!r}"
            + (f": {last_exc}" if last_exc else ".")
        )

    def with_structured_output(self, schema: Any) -> Any:
        # Structured output uses the primary candidate (cascade on structured
        # output is a later refinement).
        return self._candidates[0][1].with_structured_output(schema)


class ModelRouter:
    """Loads `config/model_router.yaml` and resolves roles → models."""

    def __init__(
        self,
        *,
        config_path: str | Path | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        if config is not None:
            cfg = config
        else:
            path = Path(config_path) if config_path else _DEFAULT_CONFIG_PATH
            if path.exists():
                cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            else:
                logger.warning("ModelRouter: config not found at %s; using empty config.", path)
                cfg = {}
        self._tiers: dict[str, Any] = cfg.get("tiers", {}) or {}
        self._roles: dict[str, str] = cfg.get("roles", {}) or {}
        self._default_tier: str = cfg.get("default_tier", "t1_extract")
        self._cascade_default: bool = bool(cfg.get("cascade_enabled", False))
        self._provider_layer: dict[str, Any] = cfg.get("provider_layer", {}) or {}
        self._limiters: dict[str, RoleRateLimiter] = {}
        self._limiter_lock = threading.Lock()

    # ── Read-only introspection (cockpit routing matrix) ──────────────

    @property
    def roles(self) -> dict[str, str]:
        """Role → tier map (read-only copy)."""
        return dict(self._roles)

    @property
    def default_tier(self) -> str:
        return self._default_tier

    @property
    def cascade_default(self) -> bool:
        return self._cascade_default

    @property
    def provider_layer(self) -> dict[str, Any]:
        """The additive v2 `provider_layer:` block (read-only copy)."""
        return dict(self._provider_layer)

    def resolve_cascade(self, cascade: bool | None = None) -> bool:
        """Public wrapper over `_resolve_cascade` for observability callers."""
        return self._resolve_cascade(cascade)

    # ── Resolution ────────────────────────────────────────────────────

    def tier_for_role(self, role: str) -> str:
        return self._roles.get(role, self._default_tier)

    def chain_for_role(self, role: str) -> list[ModelSpec]:
        tier = self.tier_for_role(role)
        tier_cfg = self._tiers.get(tier)
        if not tier_cfg:
            raise KeyError(
                f"ModelRouter: tier {tier!r} (role {role!r}) not in config tiers "
                f"{sorted(self._tiers)}."
            )
        specs: list[ModelSpec] = []
        for cand in tier_cfg.get("candidates", []) or []:
            specs.append(
                ModelSpec(
                    provider=str(cand["provider"]),
                    id=str(cand["id"]),
                    in_per_mtok=float(cand.get("in_per_mtok", 0.0)),
                    out_per_mtok=float(cand.get("out_per_mtok", 0.0)),
                    rpm=int(cand.get("rpm", 0)),
                )
            )
        if not specs:
            raise KeyError(f"ModelRouter: tier {tier!r} has no candidates.")
        return specs

    def for_role(self, role: str) -> ModelSpec:
        """The tier's primary (cheapest) candidate for a role."""
        return self.chain_for_role(role)[0]

    def _resolve_cascade(self, cascade: bool | None) -> bool:
        if cascade is not None:
            return cascade
        if "REOS_MODEL_ROUTER_CASCADE" in os.environ:
            return _flag_enabled("REOS_MODEL_ROUTER_CASCADE")
        return self._cascade_default

    # ── Rate limiters ─────────────────────────────────────────────────

    def rate_limiter_for(self, spec: ModelSpec) -> RoleRateLimiter:
        with self._limiter_lock:
            limiter = self._limiters.get(spec.key)
            if limiter is None:
                limiter = RoleRateLimiter(spec.rpm)
                self._limiters[spec.key] = limiter
            return limiter

    # ── Model construction ────────────────────────────────────────────

    @staticmethod
    def _build_candidate(spec: ModelSpec, *, temperature: float, role: str) -> Any:
        """Construct the chat model for one candidate. Extension point for new
        providers (add a branch here + a YAML candidate)."""
        from src.agentic_layer import claude_provider as cp

        if spec.provider == "claude":
            return cp.build_claude_chat_model(model=spec.id, temperature=temperature)
        if spec.provider == "deepseek":
            return cp.build_deepseek_model(model=spec.id, temperature=temperature, role=role)
        if spec.provider == "openai":
            adapter = cp._OpenAIChatAdapter(
                model=spec.id, temperature=temperature, role=role, provider="openai"
            )
            return cp.OpenAICompatChatModel(adapter=adapter, role=role, provider="openai")
        raise NotImplementedError(f"ModelRouter: unsupported provider {spec.provider!r}.")

    def build_for_role(
        self,
        role: str,
        *,
        temperature: float = 0.0,
        cascade: bool | None = None,
        accept: Callable[[Any], bool] | None = None,
    ) -> Any:
        """Build a chat model for a role.

        Non-cascade (default): the first buildable candidate (primary, degrading
        to the next when a provider key is missing). Cascade: every buildable
        candidate wrapped in a `CascadingChatModel` that escalates on rejection."""
        chain = self.chain_for_role(role)
        use_cascade = self._resolve_cascade(cascade)
        built: list[tuple[ModelSpec, Any]] = []
        errors: list[str] = []
        for spec in chain:
            try:
                model = self._build_candidate(spec, temperature=temperature, role=role)
            except Exception as exc:  # noqa: BLE001 — degrade to the next candidate
                errors.append(f"{spec.key}: {exc}")
                logger.info(
                    "ModelRouter: candidate %s unavailable for role=%s (%s).", spec.key, role, exc
                )
                continue
            built.append((spec, model))
            if not use_cascade:
                break
        if not built:
            raise RuntimeError(
                f"ModelRouter: no buildable candidate for role={role!r}. Tried: {errors}"
            )
        if not use_cascade or len(built) == 1:
            return built[0][1]
        return CascadingChatModel(
            candidates=built, role=role, accept=accept or default_accept, router=self
        )


# ── Process-wide singleton ────────────────────────────────────────────

_ROUTER: ModelRouter | None = None
_ROUTER_LOCK = threading.Lock()


def get_model_router() -> ModelRouter:
    global _ROUTER
    if _ROUTER is None:
        with _ROUTER_LOCK:
            if _ROUTER is None:
                _ROUTER = ModelRouter()
    return _ROUTER


def reset_model_router() -> None:
    """Drop the singleton (tests / config reload)."""
    global _ROUTER
    with _ROUTER_LOCK:
        _ROUTER = None

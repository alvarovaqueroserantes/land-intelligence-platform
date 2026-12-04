"""Claude-first provider utilities for the agentic layer."""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Iterator
from typing import Any

import httpx
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel
import torch

from src.runtime.net import tls_verify
from src.runtime.llm_telemetry import extract_usage, record_llm_call
from src.runtime.llm_circuit_breaker import get_llm_breaker
from src.runtime.llm_retry import retry_with_jitter

load_dotenv()

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:  # pragma: no cover - compatibility until dependencies are refreshed
    from langchain_community.embeddings import HuggingFaceEmbeddings


DEFAULT_CLAUDE_MODEL = os.getenv("REOS_CLAUDE_MODEL", "claude-sonnet-4-6")
DEFAULT_REASONING_MODEL = os.getenv("REOS_CLAUDE_REASONING_MODEL", DEFAULT_CLAUDE_MODEL)
DEFAULT_SUPERVISOR_MODEL = os.getenv("REOS_CLAUDE_SUPERVISOR_MODEL", DEFAULT_CLAUDE_MODEL)
DEFAULT_DEBATE_MODEL = os.getenv("REOS_CLAUDE_DEBATE_MODEL", DEFAULT_CLAUDE_MODEL)
DEFAULT_VLM_MODEL = os.getenv("REOS_CLAUDE_VLM_MODEL", DEFAULT_CLAUDE_MODEL)
DEFAULT_NARRATIVE_MODEL = os.getenv("REOS_CLAUDE_NARRATIVE_MODEL", DEFAULT_CLAUDE_MODEL)
# "claude-haiku-3-5" is not a valid model id (Haiku 3.5 was `claude-3-5-haiku-20241022`, retired
# 2026-02-19), so the API would reject any utility-role request. Haiku 4.5 is the current small model.
DEFAULT_UTILITY_MODEL = os.getenv("REOS_CLAUDE_UTILITY_MODEL", "claude-haiku-4-5")
DEFAULT_OPENAI_MODEL = os.getenv("REOS_OPENAI_MODEL", "gpt-4o-mini")
# DeepSeek speaks the OpenAI chat-completions protocol, so it reuses the
# `_OpenAIChatAdapter` with a DeepSeek base_url + key. Used by the M1 ModelRouter
# for the cheap high-frequency extraction tiers.
DEFAULT_DEEPSEEK_MODEL = os.getenv("REOS_DEEPSEEK_MODEL", "deepseek-v4-flash")
DEEPSEEK_BASE_URL = os.getenv("REOS_DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
DEFAULT_EMBEDDING_MODEL = os.getenv("REOS_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
DEFAULT_LLM_TIMEOUT_SECONDS = float(os.getenv("REOS_LLM_TIMEOUT_SECONDS", "35"))
DEFAULT_OPENAI_TIMEOUT_SECONDS = float(os.getenv("REOS_OPENAI_TIMEOUT_SECONDS", "45"))
DEFAULT_LLM_MAX_RETRIES = int(os.getenv("REOS_LLM_MAX_RETRIES", "1"))
DEFAULT_OLLAMA_MODEL = os.getenv("REOS_OLLAMA_MODEL", os.getenv("REOS_TESTING_MODEL", "llama3.1"))
DEFAULT_OLLAMA_BASE_URL = os.getenv("REOS_OLLAMA_BASE_URL", "http://localhost:11434/v1")
DEFAULT_OLLAMA_START_TIMEOUT_SECONDS = float(os.getenv("REOS_OLLAMA_START_TIMEOUT_SECONDS", "8"))

logger = logging.getLogger(__name__)

_NO_TEMPERATURE_MODELS: frozenset[str] = frozenset({
    "claude-fable-5",  # depth via output_config.effort; rejects explicit thinking config
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-opus-4-5",
})
_STATUS_PATH = Path(__file__).resolve().parents[2] / "data" / ".llm_provider_status.json"
_OLLAMA_PROCESS: subprocess.Popen[Any] | None = None

# Session-scoped circuit breaker for the Claude primary inside FallbackChatModel.
# When the live Anthropic API rejects the request body the same way on every
# call (e.g. an account that can't use the requested model, a stale beta
# header), the original code retried Claude on every single invocation and
# burned ~1s per call before falling back to OpenAI. After
# `REOS_CLAUDE_BREAKER_THRESHOLD` consecutive primary failures within one
# process, FallbackChatModel skips the primary for the rest of the run.
# Keyed by `role` so a 400 on the polyglot stage does not disable Claude
# for the reasoning stage.
_CLAUDE_FAILURE_THRESHOLD = max(
    1, int(os.getenv("REOS_CLAUDE_BREAKER_THRESHOLD", "3") or "3")
)
# Breaker state now lives in src/runtime/llm_circuit_breaker.py (D-024):
# a thread-safe, half-open-recovering breaker keyed by role.

def is_testing_mode() -> bool:
    return str(os.getenv("REOS_TESTING_MODE", "")).strip().lower() in {"1", "true", "yes", "on"}


def _ollama_autostart_enabled() -> bool:
    return str(os.getenv("REOS_OLLAMA_AUTOSTART", "1")).strip().lower() not in {"0", "false", "no", "off"}


def _ollama_api_root() -> str:
    base = os.getenv("REOS_OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).rstrip("/")
    return base[:-3] if base.endswith("/v1") else base


def _ollama_chat_base_url() -> str:
    return f"{_ollama_api_root().rstrip('/')}/v1"


def _ollama_tags(timeout: float = 1.5) -> list[str]:
    try:
        with httpx.Client(timeout=timeout, verify=tls_verify()) as client:
            response = client.get(f"{_ollama_api_root().rstrip('/')}/api/tags")
        if response.status_code >= 400:
            return []
        payload = response.json()
    except Exception:
        return []
    models = payload.get("models", []) if isinstance(payload, dict) else []
    names: list[str] = []
    for item in models:
        if isinstance(item, dict):
            name = str(item.get("name") or item.get("model") or "").strip()
            if name:
                names.append(name)
    return names


def _select_installed_ollama_model(models: list[str]) -> str | None:
    if not models:
        return None
    requested = _clean_env_value(os.getenv("REOS_OLLAMA_MODEL")) or _clean_env_value(os.getenv("REOS_TESTING_MODEL"))
    if requested:
        requested_base = requested.split(":", 1)[0]
        for model in models:
            if model == requested or model.split(":", 1)[0] == requested_base:
                return model
    return models[0]


def ensure_ollama_available(*, autostart: bool | None = None) -> dict[str, Any]:
    """Ensure local Ollama is reachable and select an already installed model."""
    global _OLLAMA_PROCESS

    enabled = _ollama_autostart_enabled() if autostart is None else bool(autostart)
    models = _ollama_tags()
    selected = _select_installed_ollama_model(models)
    if selected:
        os.environ["REOS_OLLAMA_MODEL"] = selected
        return {
            "status": "ok",
            "provider": "ollama",
            "model": selected,
            "models": models,
            "started": False,
            "message": f"Ollama is reachable with installed model '{selected}'.",
        }

    if not enabled:
        return {
            "status": "warning",
            "provider": "deterministic",
            "model": None,
            "models": [],
            "started": False,
            "message": "Ollama autostart is disabled and no reachable installed model was found.",
        }

    executable = shutil.which("ollama")
    if not executable:
        return {
            "status": "warning",
            "provider": "deterministic",
            "model": None,
            "models": [],
            "started": False,
            "message": "Ollama executable was not found. Deterministic fallback is required.",
        }

    if _OLLAMA_PROCESS is None or _OLLAMA_PROCESS.poll() is not None:
        log_path = Path(os.getenv("REOS_OLLAMA_LOG_PATH", str(Path(__file__).resolve().parents[2] / "data" / ".ollama_server.log")))
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = log_path.open("a", encoding="utf-8")
            _OLLAMA_PROCESS = subprocess.Popen(  # noqa: S603
                [executable, "serve"],
                stdout=log_file,
                stderr=log_file,
                stdin=subprocess.DEVNULL,
                start_new_session=os.name != "nt",
            )
        except Exception as exc:
            return {
                "status": "warning",
                "provider": "deterministic",
                "model": None,
                "models": [],
                "started": False,
                "message": f"Ollama could not be started: {_extract_error_message(exc)}. Deterministic fallback is required.",
            }

    deadline = time.monotonic() + DEFAULT_OLLAMA_START_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        models = _ollama_tags()
        selected = _select_installed_ollama_model(models)
        if selected:
            os.environ["REOS_OLLAMA_MODEL"] = selected
            return {
                "status": "ok",
                "provider": "ollama",
                "model": selected,
                "models": models,
                "started": True,
                "message": f"Ollama server started and installed model '{selected}' was selected.",
            }
        time.sleep(0.25)

    return {
        "status": "warning",
        "provider": "deterministic",
        "model": None,
        "models": [],
        "started": True,
        "message": "Ollama server was started but no installed model was available through /api/tags. Deterministic fallback is required.",
    }


def _clean_env_value(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip().strip('"').strip("'")
    return cleaned or None


def _env_flag_enabled(name: str, *, default: bool = False) -> bool:
    value = _clean_env_value(os.getenv(name))
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on", "enabled"}


def is_openai_fallback_enabled() -> bool:
    """Return whether OpenAI may be used when Claude is unavailable."""
    return _env_flag_enabled("REOS_LLM_FALLBACK_ENABLED", default=False)


def openai_fallback_unavailable_message() -> str:
    if resolve_openai_api_key() and not is_openai_fallback_enabled():
        return "OpenAI fallback is disabled because REOS_LLM_FALLBACK_ENABLED is not enabled."
    return "OpenAI fallback is unavailable because OPENAI_API_KEY / OPEN_AI_API_KEY is missing."


def _write_provider_status(
    *,
    status: str,
    provider: str,
    stage: str,
    message: str,
    fallback_provider: str | None = None,
) -> None:
    payload = {
        "status": status,
        "provider": provider,
        "fallback_provider": fallback_provider,
        "stage": stage,
        "message": message,
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
    }
    try:
        _STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
        _STATUS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        pass


def read_provider_status() -> dict[str, Any] | None:
    try:
        return json.loads(_STATUS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def resolve_claude_api_key() -> str | None:
    """Resolve the Claude/Anthropic API key and expose it under ANTHROPIC_API_KEY."""
    api_key = _clean_env_value(os.getenv("CLAUDE_API_KEY")) or _clean_env_value(os.getenv("ANTHROPIC_API_KEY"))
    if api_key:
        os.environ["ANTHROPIC_API_KEY"] = api_key
        os.environ.setdefault("CLAUDE_API_KEY", api_key)
    return api_key


def resolve_openai_api_key() -> str | None:
    """Resolve OpenAI API key from either OPENAI_API_KEY or OPEN_AI_API_KEY."""
    api_key = _clean_env_value(os.getenv("OPENAI_API_KEY")) or _clean_env_value(os.getenv("OPEN_AI_API_KEY"))
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
        os.environ.setdefault("OPEN_AI_API_KEY", api_key)
    return api_key


def resolve_deepseek_api_key() -> str | None:
    """Resolve the DeepSeek API key (OpenAI-compatible endpoint)."""
    return _clean_env_value(os.getenv("DEEPSEEK_API_KEY"))


def build_provider_status_payload() -> dict[str, Any]:
    if is_testing_mode():
        ollama_status = ensure_ollama_available()
        if ollama_status.get("provider") == "ollama":
            _write_provider_status(
                status="ok",
                provider="ollama",
                fallback_provider="deterministic",
                stage="provider_resolution",
                message=str(ollama_status.get("message", "Ollama is ready.")),
            )
            return {
                "activeProvider": "ollama",
                "claudeConfigured": False,
                "openaiConfigured": False,
                "ollamaConfigured": True,
                "ollamaModel": ollama_status.get("model"),
                "providerLabel": f"Ollama: {ollama_status.get('model')}",
                "status": "ok",
                "statusLabel": "Local",
                "message": str(ollama_status.get("message", "")),
                "lastEvent": read_provider_status(),
            }
        last_event = read_provider_status()
        status = str(ollama_status.get("status", "warning"))
        status_label = "Deterministic"
        message = str(ollama_status.get("message", "Ollama is unavailable. Deterministic fallback is active."))
        _write_provider_status(
            status=status,
            provider="deterministic",
            fallback_provider="none",
            stage="provider_resolution",
            message=message,
        )
        return {
            "activeProvider": "deterministic",
            "claudeConfigured": False,
            "openaiConfigured": False,
            "ollamaConfigured": False,
            "ollamaModel": None,
            "providerLabel": "Local deterministic",
            "status": status,
            "statusLabel": status_label,
            "message": message,
            "lastEvent": last_event or read_provider_status(),
        }

    claude_configured = bool(resolve_claude_api_key())
    openai_configured = bool(resolve_openai_api_key())
    openai_fallback_available = openai_configured and is_openai_fallback_enabled()
    last_event = read_provider_status()
    last_event_message = str(last_event.get("message", "")) if isinstance(last_event, dict) else ""
    stale_missing_key_event = (
        isinstance(last_event, dict)
        and "No LLM API key is configured." in last_event_message
        and (claude_configured or openai_configured)
    )

    if not claude_configured and not openai_fallback_available:
        openai_clause = (
            "OpenAI fallback is disabled because REOS_LLM_FALLBACK_ENABLED is not enabled."
            if openai_configured
            else "OpenAI fallback is unavailable because OPENAI_API_KEY / OPEN_AI_API_KEY is missing."
        )
        return {
            "activeProvider": "none",
            "claudeConfigured": False,
            "openaiConfigured": openai_configured,
            "openaiFallbackEnabled": is_openai_fallback_enabled(),
            "providerLabel": "No LLM key",
            "status": "error",
            "statusLabel": "Unavailable",
            "message": f"Claude is unavailable because CLAUDE_API_KEY / ANTHROPIC_API_KEY is missing, and {openai_clause}",
            "lastEvent": last_event,
        }

    if (
        isinstance(last_event, dict)
        and not stale_missing_key_event
        and str(last_event.get("status", "")).lower() in {"error", "warning"}
    ):
        provider = str(last_event.get("provider", "platform"))
        event_status = str(last_event.get("status", "warning"))
        event_message = str(last_event.get("message", ""))
        fallback_message = (
            event_message.replace(" Using OpenAI fallback.", f" {openai_fallback_unavailable_message()}")
            if not is_openai_fallback_enabled() and "Using OpenAI fallback." in event_message
            else event_message
        )
        fallback_status = "error" if not is_openai_fallback_enabled() and "Using OpenAI fallback." in event_message else event_status
        return {
            "activeProvider": "openai" if provider == "openai" and openai_fallback_available else "claude" if claude_configured else "none",
            "claudeConfigured": claude_configured,
            "openaiConfigured": openai_configured,
            "openaiFallbackEnabled": is_openai_fallback_enabled(),
            "providerLabel": "OpenAI fallback" if provider == "openai" else "Claude degraded" if provider == "claude" else "LLM issue",
            "status": fallback_status,
            "statusLabel": "Error" if fallback_status.lower() == "error" or not openai_fallback_available else "Fallback",
            "message": fallback_message,
            "lastEvent": last_event,
        }

    if claude_configured:
        return {
            "activeProvider": "claude",
            "claudeConfigured": True,
            "openaiConfigured": openai_configured,
            "openaiFallbackEnabled": is_openai_fallback_enabled(),
            "providerLabel": "Claude -> OpenAI" if openai_fallback_available else "Claude only",
            "status": "ok",
            "statusLabel": "Ready",
            "message": (
                "Claude is configured as primary provider and OpenAI fallback is available."
                if openai_fallback_available
                else "Claude is configured as the active provider. OpenAI fallback is disabled."
            ),
            "lastEvent": last_event,
        }

    return {
        "activeProvider": "openai",
        "claudeConfigured": False,
        "openaiConfigured": True,
        "openaiFallbackEnabled": True,
        "providerLabel": "OpenAI only",
        "status": "warning",
        "statusLabel": "Fallback",
        "message": "Claude is not configured. The platform is running on OpenAI fallback only.",
        "lastEvent": last_event,
    }


def get_all_provider_status() -> dict[str, Any]:
    """Full provider status for the cockpit Settings panel.

    Returns per-provider status with actionable error messages and signup URLs
    so the user knows exactly what's missing and how to fix it."""
    import os as _os

    def _has(key: str) -> bool:
        return bool((_os.getenv(key, "") or "").strip())

    return {
        "llm": {
            "claude_configured": _has("CLAUDE_API_KEY") or _has("ANTHROPIC_API_KEY"),
            "deepseek_configured": _has("DEEPSEEK_API_KEY"),
            "openai_configured": _has("OPENAI_API_KEY"),
            "active": _os.getenv("REOS_LANDINTEL_LLM_PROVIDER") or _os.getenv("REOS_AI_PROVIDER") or "deepseek",
            "status": "ready" if (_has("CLAUDE_API_KEY") or _has("DEEPSEEK_API_KEY")) else "missing_key",
            "message": (
                "DeepSeek V4 Flash configured — $0.14/M input tokens"
                if _has("DEEPSEEK_API_KEY")
                else "Claude API key configured"
                if _has("CLAUDE_API_KEY")
                else "No LLM API key. Set DEEPSEEK_API_KEY or CLAUDE_API_KEY."
            ),
        },
        "geo": {
            "google_places": _has("GOOGLE_PLACES_API_KEY") or _has("GOOGLE_MAPS_API_KEY"),
            "google_routes": _has("GOOGLE_ROUTES_API_KEY"),
            "google_elevation": _has("GOOGLE_ELEVATION_API_KEY"),
            "provider": _os.getenv("REOS_LANDINTEL_GEO_PROVIDER", "google"),
            "status": (
                "ready" if _has("GOOGLE_PLACES_API_KEY")
                else "free_mode" if _os.getenv("REOS_LANDINTEL_GEO_PROVIDER") == "free"
                else "missing_key"
            ),
            "message": (
                "Google Places API key configured"
                if _has("GOOGLE_PLACES_API_KEY")
                else "Free/OSM mode active — Overpass + OSRM + Open Topo Data"
                if _os.getenv("REOS_LANDINTEL_GEO_PROVIDER") == "free"
                else "GOOGLE_PLACES_API_KEY not set. Get one at https://console.cloud.google.com/apis/credentials"
            ),
        },
        "web_search": {
            "brave": _has("BRAVE_SEARCH_API_KEY"),
            "tavily": _has("TAVILY_API_KEY"),
            "serper": _has("SERPER_API_KEY"),
            "deepseek_ddg": True,  # always available
            "provider": _os.getenv("REOS_LANDINTEL_WEB_SEARCH", "auto"),
            "status": "ready",  # always has DeepSeek+DDG
            "message": (
                "Brave Search configured — $5/1K queries"
                if _has("BRAVE_SEARCH_API_KEY")
                else "DeepSeek+DDG active — free, zero API keys. Add BRAVE_SEARCH_API_KEY for premium search."
            ),
        },
        "missing_keys": [
            {"key": "DEEPSEEK_API_KEY", "label": "DeepSeek API Key", "url": "https://platform.deepseek.com/api_keys",
             "configured": _has("DEEPSEEK_API_KEY"), "required": False, "cost": "$0.14/M input"},
            {"key": "CLAUDE_API_KEY", "label": "Claude API Key", "url": "https://console.anthropic.com/keys",
             "configured": _has("CLAUDE_API_KEY"), "required": False, "cost": "$3/M input"},
            {"key": "GOOGLE_PLACES_API_KEY", "label": "Google Places API Key", "url": "https://console.cloud.google.com/apis/credentials",
             "configured": _has("GOOGLE_PLACES_API_KEY") or _has("GOOGLE_MAPS_API_KEY"), "required": False, "cost": "$17/1K details"},
            {"key": "BRAVE_SEARCH_API_KEY", "label": "Brave Search API Key", "url": "https://brave.com/search/api/",
             "configured": _has("BRAVE_SEARCH_API_KEY"), "required": False, "cost": "$5/1K queries"},
            {"key": "TAVILY_API_KEY", "label": "Tavily API Key", "url": "https://tavily.com/",
             "configured": _has("TAVILY_API_KEY"), "required": False, "cost": "$8/1K queries"},
            {"key": "SERPER_API_KEY", "label": "Serper API Key", "url": "https://serper.dev/",
             "configured": _has("SERPER_API_KEY"), "required": False, "cost": "$0.30/1K queries"},
        ],
    }


def has_llm_provider_keys() -> bool:
    if is_testing_mode():
        return True
    return bool(resolve_claude_api_key() or (is_openai_fallback_enabled() and resolve_openai_api_key()))


def require_llm_api_key() -> str:
    if is_testing_mode():
        return "testing_bypass"
    api_key = resolve_claude_api_key() or (resolve_openai_api_key() if is_openai_fallback_enabled() else None)
    if not api_key:
        message = (
            "No LLM API key is configured. Claude failed because CLAUDE_API_KEY / ANTHROPIC_API_KEY is missing, "
            f"and {openai_fallback_unavailable_message()}"
        )
        _write_provider_status(
            status="error",
            provider="platform",
            fallback_provider="none",
            stage="provider_resolution",
            message=message,
        )
        raise ValueError(message)
    return api_key


def require_claude_api_key() -> str:
    """Backward-compatible alias retained for legacy imports."""
    return require_llm_api_key()


def _extract_error_message(error: Exception) -> str:
    text = str(error).strip()
    return text or error.__class__.__name__


def _normalize_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                text = block.get("text")
                if text:
                    parts.append(str(text))
            else:
                text = getattr(block, "text", None)
                if text:
                    parts.append(str(text))
        return "\n".join(parts)
    return str(content)


def _convert_message_content_for_openai(content: Any) -> Any:
    if isinstance(content, str):
        return content or " "
    if isinstance(content, list):
        openai_parts: list[dict[str, Any]] = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    text = block.get("text")
                    if text:
                        openai_parts.append({"type": "text", "text": str(text)})
                    continue
                source = block.get("source")
                if block.get("type") == "image" and isinstance(source, dict):
                    media_type = str(source.get("media_type", "image/jpeg"))
                    data = str(source.get("data", ""))
                    if data:
                        openai_parts.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{media_type};base64,{data}"},
                            }
                        )
                    continue
            text = getattr(block, "text", None)
            if text:
                openai_parts.append({"type": "text", "text": str(text)})
        return openai_parts if openai_parts else " "
    return str(content) or " "


def _convert_messages_for_openai(messages: Any) -> list[dict[str, Any]]:
    if isinstance(messages, str):
        return [{"role": "user", "content": messages or " "}]

    items = messages if isinstance(messages, (list, tuple)) else [messages]
    normalized: list[dict[str, Any]] = []
    for message in items:
        if isinstance(message, dict):
            role = str(message.get("role", "user")).lower()
            content = message.get("content", "")
        elif isinstance(message, BaseMessage):
            if isinstance(message, SystemMessage):
                role = "system"
            elif isinstance(message, HumanMessage):
                role = "user"
            else:
                role = "assistant"
            content = message.content
        else:
            role = "user"
            content = str(message)
        
        if role not in {"system", "user", "assistant"}:
             role = "user"

        normalized.append(
            {
                "role": role,
                "content": _convert_message_content_for_openai(content),
            }
        )
    return normalized


def _extract_openai_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(part for part in parts if part)
    return str(content)


def _extract_json_object(text: str) -> str:
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        return match.group(0)
    return text


def _parse_structured_response(text: str, schema: type[BaseModel]) -> BaseModel:
    """Validate an OpenAI-compatible model's reply against ``schema``, tolerating
    the JSON-Schema *envelope* some providers (notably DeepSeek) emit.

    DeepSeek occasionally echoes the schema shape — the real values land nested
    under a top-level ``"properties"`` key (and sometimes the whole thing is
    wrapped again) — instead of returning a flat instance. A direct
    ``model_validate_json`` then fails with "field required / missing". This
    helper first tries the flat parse, then unwraps a ``properties`` envelope and
    retries, so the qualify path stays reliable on DeepSeek without falling all
    the way back to the deterministic floor."""
    cleaned = _extract_json_object(text)
    try:
        return schema.model_validate_json(cleaned)
    except Exception:
        try:
            data = json.loads(cleaned)
        except Exception:
            raise  # not JSON at all — surface the original failure
        # Unwrap up to two levels of a {"properties": {...}} schema envelope.
        for _ in range(2):
            if (
                isinstance(data, dict)
                and isinstance(data.get("properties"), dict)
                and not _looks_like_instance(data, schema)
            ):
                data = data["properties"]
            else:
                break
        return schema.model_validate(data)


def _looks_like_instance(data: dict[str, Any], schema: type[BaseModel]) -> bool:
    """True if ``data`` already carries the schema's own field names at the top
    level (so a ``properties`` key is a real field, not the schema envelope)."""
    try:
        fields = set(getattr(schema, "model_fields", {}).keys())
    except Exception:  # noqa: BLE001
        return False
    return bool(fields) and len(fields & set(data.keys())) >= max(1, len(fields) // 2)


def _to_openai_strict_schema(schema: Any) -> Any:
    """P6 — Coerce a Pydantic-generated JSON Schema into a shape OpenAI's
    ``response_format={"strict": true}`` mode accepts.

    OpenAI strict mode mandates, **at every object level**:
      • ``additionalProperties: false``
      • every key listed in ``properties`` also listed in ``required``
      • the unsupported draft-2020 keywords stripped (``default``,
        ``examples``, ``minLength``/``maxLength``, ``pattern``, ``format``,
        ``minimum``/``maximum``, ``exclusiveMinimum``/``exclusiveMaximum``,
        ``multipleOf``, ``contentEncoding``, ``contentMediaType``,
        ``title``, ``description``, ``discriminator``, ``deprecated``,
        ``readOnly``, ``writeOnly``).

    Without this transform, ``self.schema.model_json_schema()`` returns
    a payload that OpenAI rejects with a 400:

        Invalid schema for response_format '<Name>': In context=(),
        'additionalProperties' is required to be supplied and to be false.

    The fix walks every nested object (``properties``, ``items``,
    ``$defs``, ``anyOf``/``oneOf``/``allOf`` branches) and rewrites
    each ``object`` node.

    Pure function — never mutates the input schema.
    """
    # Keywords OpenAI strict mode silently drops or rejects. Stripping
    # at the parent level prevents 400s that look like "Invalid schema
    # for response_format '<Name>': unknown keyword X".
    _STRICT_UNSUPPORTED_KEYWORDS = {
        "default", "examples", "minLength", "maxLength", "pattern",
        "format", "minimum", "maximum",
        "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
        "contentEncoding", "contentMediaType",
        "discriminator", "deprecated", "readOnly", "writeOnly",
    }

    def _walk(node: Any) -> Any:
        if isinstance(node, list):
            return [_walk(item) for item in node]
        if not isinstance(node, dict):
            return node
        out: dict[str, Any] = {}
        for k, v in node.items():
            if k in _STRICT_UNSUPPORTED_KEYWORDS:
                continue
            out[k] = _walk(v)
        # If this node looks like a JSON-Schema object, enforce the
        # strict-mode invariants. Detection: explicit ``type:object``
        # OR a bare ``properties`` block.
        is_object = (out.get("type") == "object") or ("properties" in out)
        if is_object:
            out.setdefault("type", "object")
            out["additionalProperties"] = False
            props = out.get("properties") or {}
            if isinstance(props, dict) and props:
                # OpenAI strict mode requires EVERY property to be listed
                # in `required`. Optional fields are modelled via
                # `anyOf: [{...}, {"type":"null"}]` instead.
                out["required"] = list(props.keys())
        return out

    return _walk(schema)


class _OpenAIStructuredAdapter:
    def __init__(self, parent: "_OpenAIChatAdapter", schema: type[BaseModel]):
        self.parent = parent
        self.schema = schema
        # Cache the strict-mode schema so we don't re-walk it on every
        # ``invoke`` (qualify fires ~hundreds of times per run).
        self._strict_schema: dict[str, Any] | None = None

    def _build_strict_schema(self) -> dict[str, Any]:
        if self._strict_schema is None:
            self._strict_schema = _to_openai_strict_schema(self.schema.model_json_schema())
        return self._strict_schema

    def invoke(self, messages: Any) -> BaseModel:
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": self.schema.__name__,
                "strict": True,
                "schema": self._build_strict_schema(),
            },
        }
        try:
            payload = self.parent._request(messages, response_format=response_format)
            text = _extract_openai_text(payload["choices"][0]["message"].get("content", ""))
            return _parse_structured_response(text, self.schema)
        except Exception:
            augmented_messages = _convert_messages_for_openai(messages)
            augmented_messages.append(
                {
                    "role": "system",
                    "content": (
                        "Return only a JSON object whose keys are EXACTLY the property "
                        "names below (a flat instance — do NOT wrap them in a "
                        '"properties" object, do NOT echo the schema):\n'
                        f"{json.dumps(self._build_strict_schema(), ensure_ascii=True)}"
                    ),
                }
            )
            payload = self.parent._request(augmented_messages)
            text = _extract_openai_text(payload["choices"][0]["message"].get("content", ""))
            return _parse_structured_response(text, self.schema)


class _OpenAIChatAdapter:
    def __init__(
        self,
        *,
        model: str,
        temperature: float,
        role: str,
        base_url: str | None = None,
        api_key: str | None = None,
        provider: str = "openai",
    ):
        self.model = model
        self.temperature = temperature
        self.role = role
        # M1 — `base_url` + `api_key` + `provider` unlock any OpenAI-compatible
        # endpoint (DeepSeek, etc.). Default (all None / "openai") preserves the
        # original OpenAI-fallback behaviour exactly.
        self.base_url = base_url
        self._api_key = api_key
        self.provider = provider

    def _request(self, messages: Any, *, response_format: dict[str, Any] | None = None) -> dict[str, Any]:
        testing_mode = is_testing_mode()
        api_key = "ollama" if testing_mode else (self._api_key or resolve_openai_api_key())
        if not api_key and not testing_mode:
            if self.provider == "openai":
                raise RuntimeError(
                    "OpenAI fallback is unavailable because OPENAI_API_KEY / OPEN_AI_API_KEY is missing."
                )
            raise RuntimeError(
                f"{self.provider} is unavailable because its API key is missing."
            )

        if testing_mode:
            ollama_status = ensure_ollama_available()
            if ollama_status.get("provider") != "ollama" or not ollama_status.get("model"):
                raise RuntimeError(str(ollama_status.get("message", "Ollama is unavailable. Deterministic fallback is required.")))
            model_name = str(ollama_status["model"])
            base_url = _ollama_chat_base_url()
        else:
            model_name = self.model
            base_url = self.base_url or "https://api.openai.com/v1"

        payload: dict[str, Any] = {
            "model": model_name,
            "messages": _convert_messages_for_openai(messages),
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if response_format is not None:
            payload["response_format"] = response_format

        _t0 = time.perf_counter()
        with httpx.Client(timeout=DEFAULT_OPENAI_TIMEOUT_SECONDS, verify=tls_verify()) as client:
            response = client.post(
                f"{base_url.rstrip('/')}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )

        if response.status_code >= 400:
            try:
                error_payload = response.json()
                error_message = str(error_payload.get("error", {}).get("message", response.text))
            except Exception:
                error_message = response.text
            provider_label = (
                "Ollama API" if testing_mode else f"{self.provider.capitalize()} API"
            )
            raise RuntimeError(f"{provider_label} request failed ({response.status_code}): {error_message}")

        data = response.json()
        # D-021 — record real token/cost telemetry at the single OpenAI-compatible
        # choke point. This is the ONLY place structured-output calls (used
        # pervasively by discovery on DeepSeek) are captured: they return a parsed
        # Pydantic model with no usage metadata, so the higher `_observe_invoke`
        # wrapper's extract_usage yields (0,0) and recorded zero cost — which is
        # why the swarm budget's provider="llm" ledger stayed empty. Fail-soft.
        try:
            usage = data.get("usage") or {}
            record_llm_call(
                provider=self.provider,
                model=self.model,
                role=self.role,
                input_tokens=int(usage.get("prompt_tokens") or 0),
                output_tokens=int(usage.get("completion_tokens") or 0),
                latency_ms=(time.perf_counter() - _t0) * 1000.0,
                ok=True,
            )
        except Exception:  # noqa: BLE001 — telemetry must never break the call
            pass
        return data

    def invoke(self, messages: Any) -> AIMessage:
        payload = self._request(messages)
        text = _extract_openai_text(payload["choices"][0]["message"].get("content", ""))
        return AIMessage(content=text)

    def with_structured_output(self, schema: type[BaseModel]) -> _OpenAIStructuredAdapter:
        return _OpenAIStructuredAdapter(self, schema)


def _observe_invoke(
    provider: str,
    model_id: str,
    role: str,
    model_obj: Any,
    messages: Any,
) -> Any:
    """Invoke a provider while capturing token/cost/latency telemetry (D-021).

    Shared by FallbackChatModel and _FallbackStructuredAdapter. Records to the
    in-process aggregator + OTel (if configured); never lets telemetry break the
    call, and re-raises the provider's own exceptions so the surrounding
    breaker/fallback logic is unchanged.
    """
    t0 = time.perf_counter()
    ok = False
    in_tok = out_tok = 0
    try:
        result = model_obj.invoke(messages)
        ok = True
        in_tok, out_tok = extract_usage(result)
        return result
    finally:
        record_llm_call(
            provider=provider,
            model=model_id,
            role=role,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            ok=ok,
        )


class _FallbackStructuredAdapter:
    def __init__(
        self,
        *,
        primary: Any | None,
        fallback: _OpenAIStructuredAdapter | None,
        role: str,
    ):
        self.primary = primary
        self.fallback = fallback
        self.role = role

    def invoke(self, messages: Any) -> Any:
        breaker = get_llm_breaker(self.role)
        if self.primary is not None and breaker.allow():
            try:
                result = retry_with_jitter(
                    lambda: _observe_invoke("anthropic", self.role, self.role, self.primary, messages)
                )
                breaker.record_success()
                _write_provider_status(
                    status="ok",
                    provider="claude",
                    fallback_provider="openai" if is_openai_fallback_enabled() and resolve_openai_api_key() else "none",
                    stage=f"{self.role}_structured",
                    message=f"Claude structured provider is active for {self.role}.",
                )
                return result
            except Exception as exc:
                claude_error = _extract_error_message(exc)
                if breaker.record_failure():
                    logger.warning(
                        "Claude breaker OPEN for role=%s (structured) after %d "
                        "consecutive failures (last: %s).",
                        self.role, _CLAUDE_FAILURE_THRESHOLD, claude_error,
                    )
                if self.fallback is None:
                    message = (
                        f"Claude failed for {self.role} structured output: {claude_error}. "
                        f"{openai_fallback_unavailable_message()}"
                    )
                    _write_provider_status(
                        status="error",
                        provider="claude",
                        fallback_provider="none",
                        stage=f"{self.role}_structured",
                        message=message,
                    )
                    raise RuntimeError(message) from exc
                _write_provider_status(
                    status="warning",
                    provider="claude",
                    fallback_provider="openai",
                    stage=f"{self.role}_structured",
                    message=f"Claude failed for {self.role} structured output: {claude_error}. Using OpenAI fallback.",
                )
                return _observe_invoke(
                    "ollama" if is_testing_mode() else "openai",
                    getattr(self.fallback, "model", "openai"),
                    self.role,
                    self.fallback,
                    messages,
                )

        if self.fallback is not None:
            provider = "ollama" if is_testing_mode() else "openai"
            message = (
                f"Zero-cost mode is active for {self.role}. Using local Ollama structured provider."
                if provider == "ollama"
                else f"Claude is unavailable for {self.role}. Using OpenAI structured fallback."
            )
            _write_provider_status(
                status="ok" if provider == "ollama" else "warning",
                provider=provider,
                fallback_provider="none",
                stage=f"{self.role}_structured",
                message=message,
            )
            try:
                return _observe_invoke(
                    "ollama" if is_testing_mode() else "openai",
                    getattr(self.fallback, "model", "openai"),
                    self.role,
                    self.fallback,
                    messages,
                )
            except Exception as exc:
                if provider == "ollama":
                    _write_provider_status(
                        status="warning",
                        provider="ollama",
                        fallback_provider="deterministic",
                        stage=f"{self.role}_structured",
                        message=f"Ollama structured provider is unavailable for {self.role}: {_extract_error_message(exc)}. Deterministic fallback is required.",
                    )
                raise

        message = (
            f"No LLM provider is available for {self.role} structured output. "
            "Claude is unavailable and OpenAI fallback has no configured API key."
        )
        _write_provider_status(
            status="error",
            provider="platform",
            fallback_provider="none",
            stage=f"{self.role}_structured",
            message=message,
        )
        raise RuntimeError(message)


class FallbackChatModel:
    def __init__(
        self,
        *,
        primary: ChatAnthropic | None,
        fallback: _OpenAIChatAdapter | None,
        role: str,
    ):
        self.primary = primary
        self.fallback = fallback
        self.role = role

    def invoke(self, messages: Any) -> AIMessage:
        breaker = get_llm_breaker(self.role)
        if self.primary is not None and breaker.allow():
            try:
                result = retry_with_jitter(
                    lambda: _observe_invoke("anthropic", self.role, self.role, self.primary, messages)
                )
                breaker.record_success()
                _write_provider_status(
                    status="ok",
                    provider="claude",
                    fallback_provider="openai" if is_openai_fallback_enabled() and resolve_openai_api_key() else "none",
                    stage=self.role,
                    message=f"Claude provider is active for {self.role}.",
                )
                return result
            except Exception as exc:
                claude_error = _extract_error_message(exc)
                if breaker.record_failure():
                    logger.warning(
                        "Claude breaker OPEN for role=%s after %d consecutive "
                        "failures (last: %s). Skipping primary for the rest of "
                        "this process.",
                        self.role, _CLAUDE_FAILURE_THRESHOLD, claude_error,
                    )
                if self.fallback is None:
                    message = (
                        f"Claude failed for {self.role}: {claude_error}. "
                        f"{openai_fallback_unavailable_message()}"
                    )
                    _write_provider_status(
                        status="error",
                        provider="claude",
                        fallback_provider="none",
                        stage=self.role,
                        message=message,
                    )
                    raise RuntimeError(message) from exc
                _write_provider_status(
                    status="warning",
                    provider="claude",
                    fallback_provider="openai",
                    stage=self.role,
                    message=f"Claude failed for {self.role}: {claude_error}. Using OpenAI fallback.",
                )
                return _observe_invoke(
                    "ollama" if is_testing_mode() else "openai",
                    getattr(self.fallback, "model", "openai"),
                    self.role,
                    self.fallback,
                    messages,
                )

        if self.fallback is not None:
            provider = "ollama" if is_testing_mode() else "openai"
            message = (
                f"Zero-cost mode is active for {self.role}. Using local Ollama provider."
                if provider == "ollama"
                else f"Claude is unavailable for {self.role}. Using OpenAI fallback."
            )
            _write_provider_status(
                status="ok" if provider == "ollama" else "warning",
                provider=provider,
                fallback_provider="none",
                stage=self.role,
                message=message,
            )
            try:
                return _observe_invoke(
                    "ollama" if is_testing_mode() else "openai",
                    getattr(self.fallback, "model", "openai"),
                    self.role,
                    self.fallback,
                    messages,
                )
            except Exception as exc:
                if provider == "ollama":
                    _write_provider_status(
                        status="warning",
                        provider="ollama",
                        fallback_provider="deterministic",
                        stage=self.role,
                        message=f"Ollama provider is unavailable for {self.role}: {_extract_error_message(exc)}. Deterministic fallback is required.",
                    )
                raise

        message = (
            f"No LLM provider is available for {self.role}. "
            "Claude is unavailable and OpenAI fallback has no configured API key."
        )
        _write_provider_status(
            status="error",
            provider="platform",
            fallback_provider="none",
            stage=self.role,
            message=message,
        )
        raise RuntimeError(message)

    def stream(self, messages: Any) -> Iterator[str]:
        """Yield text deltas for real token streaming (synthesis/answer only).

        Real incremental streaming via the Claude primary (`ChatAnthropic.stream`);
        the OpenAI/DeepSeek fallback streams as a single chunk (no SSE yet). Mirrors
        `invoke`'s breaker/fallback selection. If the primary fails *after* emitting
        any text, the error is re-raised rather than re-run on the fallback (so the
        caller never sees duplicated output)."""
        breaker = get_llm_breaker(self.role)
        if self.primary is not None and breaker.allow():
            produced = False
            try:
                for chunk in self.primary.stream(messages):
                    content = getattr(chunk, "content", "")
                    if isinstance(content, str):
                        if content:
                            produced = True
                            yield content
                    elif isinstance(content, list):  # Anthropic content blocks
                        for block in content:
                            text = block.get("text", "") if isinstance(block, dict) else ""
                            if text:
                                produced = True
                                yield text
                breaker.record_success()
                record_llm_call(
                    provider="anthropic", model=self.role, role=self.role,
                    input_tokens=0, output_tokens=0, latency_ms=0.0, ok=True,
                )
                return
            except Exception as exc:
                breaker.record_failure()
                if produced or self.fallback is None:
                    raise RuntimeError(
                        f"Claude streaming failed for {self.role}: {_extract_error_message(exc)}."
                    ) from exc
                # nothing emitted yet → safe to fall back below
        if self.fallback is not None:
            result = self.fallback.invoke(messages)
            content = getattr(result, "content", "")
            if isinstance(content, str) and content:
                yield content
            return
        raise RuntimeError(f"No LLM provider is available for {self.role} (stream).")

    def with_structured_output(self, schema: type[BaseModel]) -> _FallbackStructuredAdapter:
        primary = self.primary.with_structured_output(schema) if self.primary is not None else None
        fallback = self.fallback.with_structured_output(schema) if self.fallback is not None else None
        return _FallbackStructuredAdapter(primary=primary, fallback=fallback, role=self.role)


class OpenAICompatChatModel:
    """A single-provider chat model over an OpenAI-compatible endpoint
    (DeepSeek, or any compatible `base_url`).

    M1 — the ModelRouter uses this for the cheap high-frequency extraction
    tiers; the Claude path keeps using `FallbackChatModel`. It adds the shared
    telemetry (`_observe_invoke`) + the per-role circuit breaker around the raw
    `_OpenAIChatAdapter`, but no secondary fallback — provider degradation is
    the router's job (it tries the next candidate in the tier's cascade)."""

    def __init__(self, *, adapter: _OpenAIChatAdapter, role: str, provider: str):
        self._adapter = adapter
        self.role = role
        self.provider = provider

    def invoke(self, messages: Any) -> AIMessage:
        breaker = get_llm_breaker(self.role)
        if not breaker.allow():
            raise RuntimeError(f"{self.provider} breaker is OPEN for role={self.role}.")
        try:
            result = retry_with_jitter(
                lambda: _observe_invoke(
                    self.provider, self._adapter.model, self.role, self._adapter, messages
                )
            )
            breaker.record_success()
            return result
        except Exception:
            breaker.record_failure()
            raise

    def stream(self, messages: Any) -> Iterator[str]:
        """Yield text deltas. The OpenAI-compatible adapter does not yet do SSE,
        so this streams as a single chunk (invoke → one delta). True token SSE is
        a follow-up; the interface matches `FallbackChatModel.stream`."""
        result = self.invoke(messages)
        content = getattr(result, "content", "")
        if isinstance(content, str) and content:
            yield content

    def with_structured_output(self, schema: type[BaseModel]) -> _OpenAIStructuredAdapter:
        return _OpenAIStructuredAdapter(self._adapter, schema)


def build_claude_chat_model(
    *,
    temperature: float = 0.0,
    model: str | None = None,
    fallback_model: str | None = None,
    timeout_seconds: float | None = None,
) -> FallbackChatModel:
    """Build a Claude→OpenAI ladder chat model.

    Phase 17.11-F4 — `timeout_seconds` overrides the default
    `DEFAULT_LLM_TIMEOUT_SECONDS` (45) for callers that need longer
    windows (e.g. batch qualification with 10 candidates × ~1500 chars
    of evidence can take >45s on a loaded Anthropic edge).
    """
    require_llm_api_key()
    testing_mode = is_testing_mode()
    resolved_model = model or DEFAULT_CLAUDE_MODEL
    resolved_timeout = (
        float(timeout_seconds)
        if timeout_seconds is not None
        else DEFAULT_LLM_TIMEOUT_SECONDS
    )

    primary: ChatAnthropic | None = None
    if resolve_claude_api_key() and not testing_mode:
        kwargs: dict[str, Any] = {
            "model": resolved_model,
            "timeout": resolved_timeout,
            # LangChain's opaque internal retry is disabled; retry_with_jitter
            # (D-025) owns classified, full-jitter retries around the invoke.
            "max_retries": 0,
            # Cap output to bound runaway-generation cost (D-029). Override via
            # REOS_LLM_MAX_TOKENS; default 4096 is ample for qualify/triage/memo.
            "max_tokens": int(os.getenv("REOS_LLM_MAX_TOKENS", "4096")),
        }
        # Prompt caching went GA — the legacy beta header now causes 400s
        # on some accounts/models (e.g. Haiku 4.5 in 2026 runs). Gate it
        # behind an env flag so callers can opt back in if they need the
        # legacy preview behavior, but default it off.
        prompt_cache_beta = (
            os.getenv("REOS_ANTHROPIC_PROMPT_CACHE_BETA", "1").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        if prompt_cache_beta:
            kwargs["default_headers"] = {
                "anthropic-beta": "prompt-caching-2024-07-31"
            }
        if resolved_model not in _NO_TEMPERATURE_MODELS:
            kwargs["temperature"] = temperature
        primary = ChatAnthropic(**kwargs)

    fallback = None
    if testing_mode or (is_openai_fallback_enabled() and resolve_openai_api_key()):
        fallback = _OpenAIChatAdapter(
            model=fallback_model or os.getenv("REOS_OPENAI_MODEL", DEFAULT_OPENAI_MODEL),
            temperature=temperature,
            role=resolved_model,
        )

    model = FallbackChatModel(primary=primary, fallback=fallback, role=resolved_model)
    # Cassette record/replay seam (no-op unless REOS_LLM_CASSETTE_MODE is set) so
    # the full agent path can run deterministically offline for decomposition tests.
    from src.runtime.llm_cassette import maybe_wrap

    return maybe_wrap(model, resolved_model)


def build_reasoning_model(*, temperature: float = 0.0) -> FallbackChatModel:
    return build_claude_chat_model(model=DEFAULT_REASONING_MODEL, temperature=temperature)


def build_supervisor_model(*, temperature: float = 0.0) -> FallbackChatModel:
    return build_claude_chat_model(model=DEFAULT_SUPERVISOR_MODEL, temperature=temperature)


def build_debate_model(*, temperature: float = 0.0) -> FallbackChatModel:
    return build_claude_chat_model(model=DEFAULT_DEBATE_MODEL, temperature=temperature)


def build_narrative_model(*, temperature: float = 0.2) -> FallbackChatModel:
    return build_claude_chat_model(model=DEFAULT_NARRATIVE_MODEL, temperature=temperature)


def build_vlm_model(*, temperature: float = 0.0) -> FallbackChatModel:
    return build_claude_chat_model(model=DEFAULT_VLM_MODEL, temperature=temperature)


def build_utility_model(*, temperature: float = 0.0) -> FallbackChatModel:
    return build_claude_chat_model(model=DEFAULT_UTILITY_MODEL, temperature=temperature)


def build_deepseek_model(
    *,
    model: str | None = None,
    temperature: float = 0.0,
    role: str | None = None,
) -> OpenAICompatChatModel:
    """Build a DeepSeek chat model via the OpenAI-compatible endpoint.

    Raises `RuntimeError` when `DEEPSEEK_API_KEY` is missing; the ModelRouter
    catches this and degrades to the next candidate in the tier (typically a
    Claude model), so a missing DeepSeek key never breaks a run."""
    api_key = resolve_deepseek_api_key()
    if not api_key:
        raise RuntimeError("DeepSeek requested but DEEPSEEK_API_KEY is missing.")
    resolved = model or DEFAULT_DEEPSEEK_MODEL
    role_label = role or resolved
    adapter = _OpenAIChatAdapter(
        model=resolved,
        temperature=temperature,
        role=role_label,
        base_url=DEEPSEEK_BASE_URL,
        api_key=api_key,
        provider="deepseek",
    )
    from src.runtime.llm_cassette import maybe_wrap

    return maybe_wrap(
        OpenAICompatChatModel(adapter=adapter, role=role_label, provider="deepseek"),
        role_label,
    )


# ─── Prompt-caching helpers ─────────────────────────────────────────────
#
# Claude's prompt caching API requires the system prompt to be sent as a
# *content-block list* rather than a plain string, with a `cache_control`
# block marking the breakpoint. The provider already sends the
# `anthropic-beta: prompt-caching-2024-07-31` header, so the only thing
# the call-sites need to do is wrap their prompts in this shape.
#
# Centralising the shape here means:
#   • New agents inherit caching by construction (single import).
#   • Future schema changes (e.g. `cache_control_2025-XX-XX`) touch one
#     file, not every agent.
#   • The coverage test (`tests/test_prompt_caching_coverage.py`) can
#     grep for `cached_system_message` to assert each Claude consumer
#     opts in to caching.
#
# Reference: https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching


# Anthropic rejects `cache_control` on a content block whose token count
# is below the per-model cache floor:
#   • Claude Sonnet 4.x / Opus 4.x : 1024 tokens (~4096 chars in English)
#   • Claude Haiku   4.x           : 2048 tokens (~8192 chars in English)
# When the floor is not met the API returns HTTP 400 ("cache_control
# block is too small to cache"), which silently degrades every RAG /
# agentic call to its fallback path. The default below is the Sonnet/
# Opus floor (where most of the heavy agentic traffic lands). Operators
# who run Haiku-heavy workloads can raise the floor via
# `REOS_CACHE_CONTROL_MIN_CHARS=8192` (or any value they prefer).
_DEFAULT_CACHE_CONTROL_MIN_CHARS = 4096


def _cache_control_min_chars() -> int:
    raw = os.getenv("REOS_CACHE_CONTROL_MIN_CHARS", "").strip()
    if not raw:
        return _DEFAULT_CACHE_CONTROL_MIN_CHARS
    try:
        return max(0, int(raw))
    except ValueError:
        return _DEFAULT_CACHE_CONTROL_MIN_CHARS


def _is_cacheable(text: str) -> bool:
    """True when `text` is long enough to clear the cache_control floor."""
    return isinstance(text, str) and len(text) >= _cache_control_min_chars()


def cached_system_message(text: str) -> SystemMessage:
    """Wrap a system-prompt string in the Anthropic prompt-caching shape.

    Returns a ``SystemMessage`` whose ``content`` is a single text block
    marked with ``cache_control: {"type": "ephemeral"}`` *when* the
    prompt is long enough to clear the per-model cache floor. Otherwise
    returns a plain ``SystemMessage`` so Anthropic does not reject the
    request with HTTP 400 ("cache_control block is too small to cache").

    Drop-in replacement for ``SystemMessage(content=PROMPT)``:

        # Before
        SystemMessage(content=CFO_SYSTEM_PROMPT)

        # After
        cached_system_message(CFO_SYSTEM_PROMPT)
    """
    if not isinstance(text, str) or not text.strip():
        return SystemMessage(content=text or "")
    if not _is_cacheable(text):
        return SystemMessage(content=text)
    return SystemMessage(
        content=[
            {
                "type": "text",
                "text": text,
                "cache_control": {"type": "ephemeral"},
            }
        ]
    )


def cached_text_block(text: str) -> dict[str, Any]:
    """Return a single Anthropic content block, with ``cache_control``
    set only when the block clears the per-model cache floor.

    Useful for callers that build multi-block messages (e.g. Claude
    Vision: image + text instructions, or RAG: rubric + evidence dump).
    Reach for this when assembling content lists by hand; use
    ``cached_system_message`` for plain system prompts.
    """
    block: dict[str, Any] = {"type": "text", "text": text}
    if _is_cacheable(text):
        block["cache_control"] = {"type": "ephemeral"}
    return block


def build_local_embeddings() -> HuggingFaceEmbeddings:
    hf_token = _clean_env_value(os.getenv("HF_TOKEN")) or _clean_env_value(os.getenv("HUGGINGFACEHUB_API_TOKEN"))
    if hf_token and not os.getenv("HUGGINGFACEHUB_API_TOKEN"):
        os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token

    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        device = "mps"

    return HuggingFaceEmbeddings(
        model_name=DEFAULT_EMBEDDING_MODEL,
        model_kwargs={"device": device, "trust_remote_code": False},
        encode_kwargs={"normalize_embeddings": True},
    )

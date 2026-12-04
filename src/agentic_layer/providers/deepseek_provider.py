"""DeepSeek provider — the OpenAI chat-completions protocol against DeepSeek.

Phase 1A. DeepSeek speaks the OpenAI wire protocol, so this is a thin subclass of
:class:`OpenAIProvider` that only changes the identity (``name="deepseek"``), the
key source (``DEEPSEEK_API_KEY``), the ``base_url`` (``REOS_DEEPSEEK_BASE_URL``),
and the tool-choice policy: DeepSeek **loops** when sent ``tool_choice="required"``,
so that value is always downgraded to ``"auto"``.
"""

from __future__ import annotations

import os

from src.agentic_layer.providers.openai_provider import OpenAIProvider

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"


class DeepSeekProvider(OpenAIProvider):
    name = "deepseek"

    def __init__(
        self,
        *,
        model: str,
        role: str,
        max_tokens: int | None = None,
        temperature: float | None = 0.0,
        api_key: str | None = None,
        base_url: str | None = None,
        rpm: int = 0,
    ) -> None:
        resolved_base = base_url or os.getenv(
            "REOS_DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_BASE_URL
        )
        super().__init__(
            model=model,
            role=role,
            max_tokens=max_tokens,
            temperature=temperature,
            api_key=api_key,
            base_url=resolved_base,
            rpm=rpm,
        )

    def _resolve_key(self) -> str | None:
        return self._api_key or os.getenv("DEEPSEEK_API_KEY")

    def _tool_choice(self, tool_choice: str):
        # NEVER send "required" to DeepSeek — it loops. Downgrade to "auto".
        if tool_choice == "required":
            return "auto"
        return tool_choice or "auto"


__all__ = ["DeepSeekProvider", "DEFAULT_DEEPSEEK_BASE_URL"]

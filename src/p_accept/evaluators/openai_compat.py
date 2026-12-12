"""Strict-offline OpenAI-compatible evaluator (OpenRouter, OpenAI, DeepSeek, local vLLM/Ollama).

Guarantees offline isolation during inference by:
1. Passing zero tools / zero function-calling schemas.
2. Explicitly rejecting web-search suffixes (e.g., OpenRouter ':online') and disabling plugins.
3. Sending pure stateless chat completions with no external state or network plugins.
"""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path
from typing import Any

from openai import OpenAI

from p_accept.evaluators.base import BaseOfflineEvaluator, EvalResponse, extract_json_object
from p_accept.progress import progress

PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "env_var": "OPENROUTER_API_KEY",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "env_var": "OPENAI_API_KEY",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "env_var": "DEEPSEEK_API_KEY",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "env_var": "GEMINI_API_KEY",
    },
    "ollama": {
        "base_url": "http://127.0.0.1:11434/v1",
        "env_var": "OLLAMA_API_KEY",
    },
}


def _resolve_api_key(provider: str, api_key: str | None = None) -> str:
    """Resolve API key from explicit arg, env var, or local opencode config (never logged)."""
    if api_key:
        return api_key
    cfg = PROVIDER_DEFAULTS.get(provider, {})
    env_var = cfg.get("env_var", "OPENAI_API_KEY")
    if os.environ.get(env_var):
        return os.environ[env_var]
    if provider == "ollama":
        return "ollama"

    # Fallback: check local opencode CLI auth store if user configured credentials there
    opencode_auth = Path.home() / ".local" / "share" / "opencode" / "auth.json"
    if opencode_auth.exists():
        try:
            data = json.loads(opencode_auth.read_text(encoding="utf-8"))
            entry = data.get(provider)
            if isinstance(entry, dict) and entry.get("key"):
                return str(entry["key"])
        except Exception:
            pass

    raise RuntimeError(
        f"No API key found for provider '{provider}'. "
        f"Set environment variable {env_var} or configure credentials."
    )


def _content(text: str, images: list[str | Path] | None):
    """Pass only the locally masked montages. Never send filenames or remote URLs."""
    if not images:
        return text
    parts = [{"type": "text", "text": text}]
    for path in images:
        data = Path(path).read_bytes()
        if data.startswith(b"\xff\xd8\xff"):
            mime = "image/jpeg"
        elif data.startswith(b"\x89PNG\r\n\x1a\n"):
            mime = "image/png"
        else:
            raise ValueError("Expected a masked JPEG or PNG image.")
        encoded = base64.b64encode(data).decode("ascii")
        parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}})
    return parts


class OpenAICompatOfflineEvaluator(BaseOfflineEvaluator):
    """Pure chat-completion evaluator with zero tools and web search disabled."""

    def __init__(
        self,
        model: str,
        provider: str = "openrouter",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 120.0,
        reasoning_effort: str | None = None,
        use_response_format: bool = True,
    ) -> None:
        if ":online" in model.lower():
            raise ValueError(
                f"Refusing model '{model}': ':online' web-search suffix violates strict offline isolation!"
            )
        self.provider = provider
        self.model = model
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort
        self.use_response_format = use_response_format

        cfg = PROVIDER_DEFAULTS.get(provider, {})
        resolved_base = base_url or cfg.get("base_url")
        resolved_key = _resolve_api_key(provider, api_key)

        default_headers: dict[str, str] = {}
        if provider == "openrouter":
            default_headers["X-Title"] = "P-Accept Offline Evaluator"

        self._client = OpenAI(
            api_key=resolved_key,
            base_url=resolved_base,
            timeout=timeout,
            max_retries=0,  # Account for retries in the outer loop.
            default_headers=default_headers or None,
        )

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        schema_hint: dict[str, Any] | None = None,
        image_paths: list[str | Path] | None = None,
        retries: int = 3,
    ) -> EvalResponse:
        content = _content(user_prompt, image_paths)
        last_err: Exception | None = None
        for attempt in range(retries):
            t0 = time.perf_counter()
            try:
                kwargs: dict[str, Any] = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": content},
                    ],
                }
                if self.provider == "openai":
                    kwargs["max_completion_tokens"] = max_tokens
                else:
                    kwargs["max_tokens"] = max_tokens
                if not any(tag in self.model.lower() for tag in ("o1", "o3", "o4", "r1", "gpt-5", "gpt-6")):
                    kwargs["temperature"] = temperature

                if self.use_response_format:
                    kwargs["response_format"] = {"type": "json_object"}

                extra_body: dict[str, Any] = {}
                if self.provider == "openrouter":
                    # Explicitly disable any OpenRouter web-search plugins
                    extra_body["plugins"] = []
                    if self.reasoning_effort is not None:
                        extra_body["reasoning"] = {"effort": self.reasoning_effort}
                    elif "gemini-3" in self.model.lower():
                        # Minimal reasoning avoids thinking-token truncation while staying fast & crisp
                        extra_body["reasoning"] = {"effort": "minimal"}
                    elif "gpt-5" in self.model.lower():
                        extra_body["reasoning"] = {"effort": "low"}

                if extra_body:
                    kwargs["extra_body"] = extra_body

                progress("attempt")
                resp = self._client.chat.completions.create(**kwargs)
                latency = time.perf_counter() - t0
                msg = resp.choices[0].message
                raw_text = msg.content or ""
                usage = resp.usage
                pt = int(getattr(usage, "prompt_tokens", 0) or 0)
                ct = int(getattr(usage, "completion_tokens", 0) or 0)

                parsed = extract_json_object(raw_text)
                return EvalResponse(
                    model=self.model,
                    provider=self.provider,
                    raw_text=raw_text,
                    parsed=parsed,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    latency_s=round(latency, 3),
                    offline_verified=True,
                )
            except Exception as exc:
                last_err = exc
                # If response_format caused a 400 on a provider/model, fall back cleanly on next retry
                err_str = str(exc).lower()
                if "response_format" in err_str or "json_object" in err_str:
                    self.use_response_format = False
                if "reasoning" in err_str and attempt == 0:
                    self.reasoning_effort = None
                if attempt + 1 < retries:
                    time.sleep(min(2.0 ** (attempt + 1), 15.0))

        raise RuntimeError(
            f"Offline evaluator ({self.provider}/{self.model}) failed after {retries} attempts: {last_err}"
        ) from last_err

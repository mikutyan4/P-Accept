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
import sys
import time
from pathlib import Path
from typing import Any, Callable

from openai import APIConnectionError, APIStatusError, OpenAI

from p_accept import progress
from p_accept.evaluators.base import BaseOfflineEvaluator, EvalResponse, extract_json_object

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


class OpenAICompatOfflineEvaluator(BaseOfflineEvaluator):
    """Pure chat-completion evaluator with zero tools and web search disabled."""

    supports_vision: bool = True

    @staticmethod
    def _guess_image_mime(path: Path) -> str:
        ext = path.suffix.lower()
        return {
            ".png": "image/png",
            ".webp": "image/webp",
            ".gif": "image/gif",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
        }.get(ext, "image/jpeg")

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
        # The OpenAI client falls back to api.openai.com, so an unknown prefix needs an explicit endpoint.
        if not resolved_base and not os.environ.get("OPENAI_BASE_URL"):
            raise ValueError(
                f"Unknown evaluator provider '{provider}'. Use a supported prefix "
                f"(codex, claude, host, {', '.join(PROVIDER_DEFAULTS)}), or set OPENAI_BASE_URL "
                "(or pass base_url) to an OpenAI-compatible endpoint for a custom provider."
            )
        resolved_key = _resolve_api_key(provider, api_key)

        default_headers: dict[str, str] = {}
        if provider == "openrouter":
            default_headers["X-Title"] = "P-Accept Offline Evaluator"

        self._client = OpenAI(
            api_key=resolved_key,
            base_url=resolved_base,
            timeout=timeout,
            default_headers=default_headers or None,
            # The adapter owns the retry budget, including schema validation.
            max_retries=0,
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
        validate: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        stage: str | None = None,
    ) -> EvalResponse:
        if retries < 1:
            raise ValueError("retries must be positive")
        valid_imgs = [Path(p) for p in (image_paths or []) if Path(p).exists()]
        send_images = bool(valid_imgs and self.supports_vision)
        request_max_tokens = max_tokens
        needs_json_reminder = False
        use_format = self.use_response_format
        allow_reasoning = True
        for attempt in range(retries):
            t0 = time.perf_counter()
            try:
                request_user_prompt = user_prompt
                if needs_json_reminder:
                    request_user_prompt += (
                        "\n\nOUTPUT FORMAT REMINDER: Return ONLY one complete valid JSON object "
                        "using the exact schema requested in the system instructions. "
                        "Do not return Markdown headings, code fences, or prose outside JSON. "
                        "Keep field values concise so the full object fits the output budget."
                    )
                    if stage == "stage_c1":
                        request_user_prompt += " Include a charges array with unique charge_id values."
                    elif stage == "stage_c2":
                        request_user_prompt += " Include a resolutions array covering each supplied charge_id exactly once."
                if send_images and valid_imgs:
                    user_content: str | list[dict[str, Any]] = [
                        {"type": "text", "text": request_user_prompt},
                        *[
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": (
                                        f"data:{self._guess_image_mime(img_p)};base64,"
                                        f"{base64.b64encode(img_p.read_bytes()).decode('ascii')}"
                                    )
                                },
                            }
                            for img_p in valid_imgs
                        ],
                    ]
                else:
                    user_content = request_user_prompt

                kwargs: dict[str, Any] = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content},
                    ],
                }
                # Some reasoning models reject non-default temperature; only pass temperature if compatible
                if not any(tag in self.model.lower() for tag in ("o1", "o3", "o4", "r1", "gpt-5")):
                    kwargs["temperature"] = temperature

                if use_format:
                    kwargs["response_format"] = {"type": "json_object"}

                extra_body: dict[str, Any] = {}
                if self.provider == "openai":
                    # api.openai.com deprecates max_tokens and o-series models reject it. Sent via extra_body
                    # because older openai SDKs allowed by pyproject (>=1.30) have no max_completion_tokens keyword.
                    extra_body["max_completion_tokens"] = request_max_tokens
                else:
                    kwargs["max_tokens"] = request_max_tokens
                if self.provider == "openrouter":
                    # Explicitly disable any OpenRouter web-search plugins
                    extra_body["plugins"] = []
                    if allow_reasoning and self.reasoning_effort is not None:
                        extra_body["reasoning"] = {"effort": self.reasoning_effort}
                    elif allow_reasoning and "gemini-3" in self.model.lower():
                        # Minimal reasoning avoids thinking-token truncation while staying fast & crisp
                        extra_body["reasoning"] = {"effort": "minimal"}
                    elif allow_reasoning and "gpt-5" in self.model.lower():
                        extra_body["reasoning"] = {"effort": "low"}

                if extra_body:
                    kwargs["extra_body"] = extra_body

                resp = self._client.chat.completions.create(**kwargs)
                latency = time.perf_counter() - t0
                if not resp.choices:
                    raise ValueError("No completion choices")
                msg = resp.choices[0].message
                finish_reason = getattr(resp.choices[0], "finish_reason", None)
                if finish_reason == "content_filter" or getattr(msg, "refusal", None):
                    raise RuntimeError("Provider declined the evaluation request")
                raw_text = msg.content or ""
                if finish_reason == "length":
                    request_max_tokens = min(max_tokens * 4, request_max_tokens * 2)
                    raise ValueError("Model JSON output was truncated at the output token limit")
                usage = resp.usage
                pt = int(getattr(usage, "prompt_tokens", 0) or 0)
                ct = int(getattr(usage, "completion_tokens", 0) or 0)

                parsed = extract_json_object(raw_text)
                if validate is not None:
                    parsed = validate(parsed)
                return EvalResponse(
                    model=self.model,
                    provider=self.provider,
                    raw_text=raw_text,
                    parsed=parsed,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    latency_s=round(latency, 3),
                    offline_verified=True,
                    metadata={"vision_used": bool(send_images and valid_imgs)},
                )
            except (ValueError, APIStatusError, APIConnectionError) as exc:
                delay = min(2 ** (attempt + 1), 15)
                reason = "Connection error"
                if isinstance(exc, ValueError):
                    # Never log or replay the previous answer, which can quote the paper.
                    needs_json_reminder = True
                    reason = "Incomplete JSON or invalid response schema"
                elif isinstance(exc, APIStatusError):
                    status = exc.status_code
                    reason = f"HTTP {status}"
                    if getattr(exc, "request_id", None):
                        reason += f" (request ID {exc.request_id})"
                    body = exc.body
                    # Some gateways send plain text, which the SDK omits from str(exc).
                    message = body.get("message") if isinstance(body, dict) else body
                    code = body.get("code") if isinstance(body, dict) else None
                    detail = (message if isinstance(message, str) else str(exc)).lower()
                    if code in ("insufficient_quota", "billing_hard_limit_reached"):
                        reason += " (quota exhausted)"
                        break
                    if code in ("content_filter", "content_policy_violation", "context_length_exceeded"):
                        reason += f" ({code})"
                        break
                    if status == 400 and self.provider == "custom" and (
                        detail.strip().rstrip(".") == "upstream rejected the request"
                    ):
                        # This gateway error has recovered with the exact same payload.
                        # Leave the model, paper, images and generation settings unchanged.
                        reason += " (upstream rejected the request)"
                        delay = min(10 * 4**attempt, 60)
                    elif status in (400, 422) and use_format and (
                        "response_format" in detail or "json_object" in detail
                    ):
                        use_format = False
                        needs_json_reminder = True
                    elif status in (400, 422) and send_images and any(
                        token in detail for token in ("image", "vision", "multimodal", "content type")
                    ):
                        send_images = False
                        self.supports_vision = False
                    elif status in (400, 422) and "reasoning" in extra_body and "reasoning" in detail:
                        allow_reasoning = False
                    elif status not in (408, 409, 429) and status < 500:
                        break
                    elif status == 429:
                        retry_after = exc.response.headers.get("retry-after", "")
                        if retry_after.isdecimal():
                            if int(retry_after) > 120:
                                break
                            delay = max(delay, int(retry_after))
                if attempt + 1 >= retries:
                    break
                note = f"{reason}. Retrying {attempt + 2}/{retries} in {delay}s."
                print(f"[{stage or 'model'}] {note}", file=sys.stderr, flush=True)
                if stage:
                    progress.emit_stage(stage, "running", note)
                time.sleep(delay)

        raise RuntimeError(
            f"{stage or 'Evaluation'} ({self.provider}/{self.model}) failed after {attempt + 1} attempts: {reason}"
        ) from None  # SDK exception bodies can include the original request.

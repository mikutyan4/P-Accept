"""Metered caching evaluator, sanitized Codex provider adapter, and wave broker."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from p_accept.evaluators import create_evaluator
from p_accept.evaluators.base import BaseOfflineEvaluator, CheckpointStore, EvalResponse, extract_json_object
from p_accept.evaluators.cli_adapters import CODEX_REASONING_EFFORTS
from p_accept.evaluators.subagent import (
    _validate_subagent_payload,
    export_subagent_tasks,
    submit_subagent_results,
)
from p_accept.proposal_gate import canonical_json_sha256

from cbe.contracts import ContractError
from cbe.runtime.journal import OperationJournal
from cbe.state.store import atomic_write_json

_PROVIDER_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]+$")
_ENV_KEY_RE = re.compile(r"^[A-Z_][A-Z0-9_]*$")
_ALLOWED_WIRE_APIS = frozenset({"responses", "chat"})
_CODEX_DISABLED_FEATURES = ("apps", "plugins", "shell_tool", "unified_exec", "multi_agent")
_AUTH_FAILURE_RE = re.compile(
    r"(?:\bhttp\s+401\b|\bstatus(?:\s*code)?[:=\s]+401\b|\bunauthorized\b|"
    r"\binvalid_api_key\b|\bauthentication failed\b|\btoken expired\b|"
    r"\bexpired token\b|\blogin required\b|\bnot authenticated\b)",
    re.IGNORECASE,
)
_TOKENS_PER_IMAGE_ESTIMATE = 256
_ALLOWED_CODEX_MAPPING_KEYS = frozenset(
    {
        "model",
        "base_url",
        "wire_api",
        "reasoning_effort",
        "source_auth_path",
        "timeout_s",
        "provider_name",
        "codex_binary",
        "env_key",
    }
)


class AuthExpiredError(ContractError):
    """Raised when an evaluator backend reports expired or rejected authentication."""


@dataclass(frozen=True)
class MeteredConfig:
    """Accounting and cache scoping options for MeteredEvaluator."""

    domain: int
    stage: str = "generic"
    require_metered_execution: bool = True


@dataclass(frozen=True)
class SanitizedCodexConfig:
    """Allowlisted custom-provider settings materialized into an ephemeral CODEX_HOME."""

    model: str
    base_url: str
    wire_api: str = "responses"
    reasoning_effort: str = "medium"
    source_auth_path: Path | None = None
    timeout_s: float = 240.0
    provider_name: str = "cbe_custom"
    codex_binary: str = "codex"
    env_key: str | None = None


@dataclass(frozen=True)
class _CompletionRequest:
    system_prompt: str
    user_prompt: str
    temperature: float
    max_tokens: int
    schema_hint: dict[str, Any] | None
    image_paths: list[str | Path] | None
    retries: int


def _hash_image_inputs(image_paths: Sequence[str | Path] | None) -> list[str]:
    hashes: list[str] = []
    for raw_path in image_paths or ():
        candidate = Path(raw_path)
        if candidate.is_file():
            hashes.append(hashlib.sha256(candidate.read_bytes()).hexdigest())
        else:
            hashes.append(f"missing:{hashlib.sha256(str(raw_path).encode('utf-8')).hexdigest()}")
    return hashes


def _estimate_text_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _serialize_eval_response(response: EvalResponse) -> dict[str, Any]:
    return {
        "model": response.model,
        "provider": response.provider,
        "raw_text": response.raw_text,
        "parsed": response.parsed,
        "prompt_tokens": int(response.prompt_tokens),
        "completion_tokens": int(response.completion_tokens),
        "latency_s": float(response.latency_s),
        "offline_verified": bool(response.offline_verified),
        "metadata": dict(response.metadata),
    }


def _reconstruct_cached_response(cached: Mapping[str, Any], task_digest: str) -> EvalResponse:
    cached_meta = dict(cached.get("metadata") or {})
    cached_meta.update({"cache_hit": True, "task_digest": task_digest})
    return EvalResponse(
        model=str(cached.get("model") or "unknown"),
        provider=str(cached.get("provider") or "unknown"),
        raw_text=str(cached.get("raw_text") or ""),
        parsed=cached.get("parsed"),
        prompt_tokens=0,
        completion_tokens=0,
        latency_s=0.0,
        offline_verified=bool(cached.get("offline_verified", True)),
        metadata=cached_meta,
    )


def _is_auth_failure(output_text: str) -> bool:
    return bool(_AUTH_FAILURE_RE.search(output_text))


def _require_safe_toml_value(raw_value: str, field_name: str) -> str:
    if not raw_value or any(ch in raw_value for ch in ("\r", "\n", "\x00")):
        raise ContractError(f"Unsafe or empty value for Codex config field {field_name!r}.")
    return raw_value


def _validate_sanitized_codex_config(cfg: SanitizedCodexConfig) -> None:
    _require_safe_toml_value(cfg.model, "model")
    _require_safe_toml_value(cfg.base_url, "base_url")
    if not cfg.base_url.startswith(("https://", "http://")):
        raise ContractError(f"Codex base_url must use http(s):// scheme, got {cfg.base_url!r}.")
    if cfg.wire_api not in _ALLOWED_WIRE_APIS:
        raise ContractError(f"Unsupported Codex wire_api {cfg.wire_api!r}; allowed={sorted(_ALLOWED_WIRE_APIS)}.")
    if cfg.reasoning_effort not in CODEX_REASONING_EFFORTS:
        raise ContractError(f"Unsupported Codex reasoning_effort: {cfg.reasoning_effort!r}.")
    if not _PROVIDER_NAME_RE.match(cfg.provider_name):
        raise ContractError(f"Invalid Codex provider_name: {cfg.provider_name!r}.")
    if cfg.env_key is not None and not _ENV_KEY_RE.match(cfg.env_key):
        raise ContractError(f"Invalid Codex env_key: {cfg.env_key!r}.")
    if not math.isfinite(cfg.timeout_s) or cfg.timeout_s <= 0:
        raise ContractError(f"Codex timeout_s must be finite and > 0, got {cfg.timeout_s!r}.")


def _render_sanitized_codex_toml(cfg: SanitizedCodexConfig) -> str:
    _validate_sanitized_codex_config(cfg)
    lines = [
        f"model = {json.dumps(cfg.model)}",
        f"model_provider = {json.dumps(cfg.provider_name)}",
        f"model_reasoning_effort = {json.dumps(cfg.reasoning_effort)}",
        "",
        f"[model_providers.{cfg.provider_name}]",
        f"name = {json.dumps(cfg.provider_name)}",
        f"base_url = {json.dumps(cfg.base_url)}",
        f"wire_api = {json.dumps(cfg.wire_api)}",
    ]
    if cfg.env_key is not None:
        lines.append(f"env_key = {json.dumps(cfg.env_key)}")
    return "\n".join(lines) + "\n"


def _resolve_auth_source(cfg: SanitizedCodexConfig) -> Path | None:
    if cfg.source_auth_path is not None:
        if not cfg.source_auth_path.is_file():
            raise ContractError(f"Explicit source_auth_path does not exist: {cfg.source_auth_path}")
        return cfg.source_auth_path
    default_auth = Path.home() / ".codex" / "auth.json"
    return default_auth if default_auth.is_file() else None


def _populate_ephemeral_codex_home(codex_home: Path, cfg: SanitizedCodexConfig) -> None:
    config_file = codex_home / "config.toml"
    config_file.write_text(_render_sanitized_codex_toml(cfg), encoding="utf-8")
    os.chmod(config_file, 0o600)
    auth_src = _resolve_auth_source(cfg)
    if auth_src is not None:
        auth_dst = codex_home / "auth.json"
        shutil.copy2(auth_src, auth_dst)
        os.chmod(auth_dst, 0o600)


def _build_sanitized_codex_command(
    cfg: SanitizedCodexConfig,
    output_file: Path,
    image_paths: Sequence[str | Path] | None,
) -> list[str]:
    cmd = [
        cfg.codex_binary,
        "exec",
        "--ephemeral",
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "-c",
        'web_search="disabled"',
    ]
    for feature in _CODEX_DISABLED_FEATURES:
        cmd.extend(["--disable", feature])
    cmd.extend(["-m", cfg.model, "-o", str(output_file)])
    for raw_img in image_paths or ():
        img_path = Path(raw_img)
        if img_path.is_file():
            cmd.extend(["-i", str(img_path.resolve())])
    cmd.append("-")
    return cmd


def _build_sanitized_codex_env(cfg: SanitizedCodexConfig, codex_home: Path, work_dir: Path) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(work_dir),
        "TMPDIR": str(work_dir),
        "CODEX_HOME": str(codex_home),
    }
    if cfg.env_key is not None and cfg.env_key in os.environ:
        env[cfg.env_key] = os.environ[cfg.env_key]
    return env


def parse_allowlisted_codex_config(
    toml_path: Path, *, provider_name: str | None = None,
    model_override: str | None = None, source_auth_path: Path | None = None,
) -> SanitizedCodexConfig:
    """Extract only allowlisted provider fields from a Codex config.toml without mounting it."""
    import tomllib

    parsed = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    selected = provider_name or str(parsed.get("model_provider") or "").strip()
    block = (parsed.get("model_providers") or {}).get(selected)
    if not isinstance(block, Mapping):
        raise ContractError(f"Codex provider {selected!r} not found in {toml_path}.")
    cfg = SanitizedCodexConfig(
        model=str(model_override or parsed.get("model") or "").strip(),
        base_url=str(block.get("base_url") or "").strip(),
        wire_api=str(block.get("wire_api") or "responses").strip(),
        reasoning_effort=str(parsed.get("model_reasoning_effort") or "medium").strip(),
        source_auth_path=source_auth_path,
        provider_name=selected,
        env_key=str(block["env_key"]).strip() if block.get("env_key") else None,
    )
    _validate_sanitized_codex_config(cfg)
    return cfg


def _config_from_mapping(raw_cfg: Mapping[str, Any], model_override: str) -> SanitizedCodexConfig:
    unknown = sorted(set(raw_cfg.keys()) - _ALLOWED_CODEX_MAPPING_KEYS)
    if unknown:
        raise ContractError(f"Unsupported key(s) in custom_codex_config: {unknown}")
    auth_raw = raw_cfg.get("source_auth_path")
    cfg = SanitizedCodexConfig(
        model=str(model_override or raw_cfg.get("model") or "").strip(),
        base_url=str(raw_cfg.get("base_url") or "").strip(),
        wire_api=str(raw_cfg.get("wire_api") or "responses").strip(),
        reasoning_effort=str(raw_cfg.get("reasoning_effort") or "medium").strip(),
        source_auth_path=Path(auth_raw) if auth_raw is not None else None,
        timeout_s=float(raw_cfg.get("timeout_s", 240.0)),
        provider_name=str(raw_cfg.get("provider_name") or "cbe_custom").strip(),
        codex_binary=str(raw_cfg.get("codex_binary") or "codex").strip(),
        env_key=str(raw_cfg["env_key"]).strip() if raw_cfg.get("env_key") else None,
    )
    _validate_sanitized_codex_config(cfg)
    return cfg


def _coerce_sanitized_config(
    custom_codex_config: SanitizedCodexConfig | Mapping[str, Any] | Path | None,
    model_name: str,
    reasoning_effort: str | None,
) -> SanitizedCodexConfig:
    if custom_codex_config is None:
        raise ContractError("codex-sanitized: evaluator requires custom_codex_config.")
    if isinstance(custom_codex_config, SanitizedCodexConfig):
        cfg = replace(custom_codex_config, model=model_name) if model_name else custom_codex_config
    elif isinstance(custom_codex_config, Path):
        cfg = parse_allowlisted_codex_config(custom_codex_config, model_override=model_name or None)
    elif isinstance(custom_codex_config, Mapping):
        cfg = _config_from_mapping(custom_codex_config, model_name)
    else:
        raise ContractError(f"Unsupported custom_codex_config type: {type(custom_codex_config).__name__}")
    if reasoning_effort is not None:
        cfg = replace(cfg, reasoning_effort=reasoning_effort)
    _validate_sanitized_codex_config(cfg)
    return cfg


class MeteredEvaluator(BaseOfflineEvaluator):
    """Wraps an offline evaluator with synchronous WAL wave-cache memoization and token metering."""

    def __init__(
        self,
        inner: BaseOfflineEvaluator,
        journal: OperationJournal,
        config: MeteredConfig | None = None,
    ) -> None:
        self._inner = inner
        self._journal = journal
        self._config = config if config is not None else MeteredConfig(domain=0)
        self.provider = inner.provider
        self.model = inner.model
        self.supports_vision = getattr(inner, "supports_vision", False)
        self.input_tokens = 0
        self.output_tokens = 0
        self.calls = 0
        self.cache_hits = 0
        self.unmetered_calls = 0

    def _compute_digest(self, req: _CompletionRequest) -> str:
        return canonical_json_sha256(
            {
                "domain": self._config.domain,
                "stage": self._config.stage,
                "provider": self.provider,
                "model": self.model,
                "system_prompt": req.system_prompt,
                "user_prompt": req.user_prompt,
                "temperature": req.temperature,
                "max_tokens": req.max_tokens,
                "schema_hint": req.schema_hint,
                "image_hashes": _hash_image_inputs(req.image_paths),
                "cache_options": list(getattr(self._inner, "cache_options", ())),
            }
        )

    def _meter_response(self, response: EvalResponse, req: _CompletionRequest, task_digest: str) -> EvalResponse:
        prompt_tok = int(response.prompt_tokens)
        comp_tok = int(response.completion_tokens)
        updated_meta = {**response.metadata, "cache_hit": False, "task_digest": task_digest}
        if prompt_tok == 0 and comp_tok == 0:
            self.unmetered_calls += 1
            if self._config.require_metered_execution:
                image_tok = _TOKENS_PER_IMAGE_ESTIMATE * len(req.image_paths or ())
                prompt_tok = _estimate_text_tokens(req.system_prompt + req.user_prompt) + image_tok
                comp_tok = _estimate_text_tokens(response.raw_text)
                updated_meta.update(
                    {
                        "unmetered_estimated": True,
                        "raw_prompt_tokens": 0,
                        "raw_completion_tokens": 0,
                    }
                )
        self.input_tokens += prompt_tok
        self.output_tokens += comp_tok
        return replace(response, prompt_tokens=prompt_tok, completion_tokens=comp_tok, metadata=updated_meta)

    def _dispatch_and_cache(self, req: _CompletionRequest, task_digest: str) -> EvalResponse:
        self.calls += 1
        raw_response = self._inner.complete_json(
            req.system_prompt,
            req.user_prompt,
            temperature=req.temperature,
            max_tokens=req.max_tokens,
            schema_hint=req.schema_hint,
            image_paths=req.image_paths,
            retries=req.retries,
        )
        metered = self._meter_response(raw_response, req, task_digest)
        self._journal.put_wave_cache(
            task_digest,
            self._config.domain,
            self._config.stage,
            _serialize_eval_response(metered),
        )
        return metered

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
        req = _CompletionRequest(system_prompt, user_prompt, temperature, max_tokens, schema_hint, image_paths, retries)
        task_digest = self._compute_digest(req)
        cached = self._journal.get_wave_cache(task_digest)
        if cached is not None:
            self.cache_hits += 1
            return _reconstruct_cached_response(cached, task_digest)
        return self._dispatch_and_cache(req, task_digest)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class SanitizedCodexEvaluator(BaseOfflineEvaluator):
    """Runs Codex CLI with a fresh ephemeral CODEX_HOME containing only allowlisted provider config."""

    provider = "codex-sanitized"
    supports_vision: bool = True

    def __init__(self, config: SanitizedCodexConfig) -> None:
        _validate_sanitized_codex_config(config)
        self._config = config
        self.model = config.model

    @property
    def cache_options(self) -> tuple[str, ...]:
        return (self._config.base_url, self._config.wire_api, self._config.reasoning_effort)

    def _parse_codex_outcome(
        self,
        proc: subprocess.CompletedProcess[str],
        out_file: Path,
        started: float,
    ) -> EvalResponse:
        raw_text = out_file.read_text(encoding="utf-8") if out_file.is_file() else proc.stdout
        if proc.returncode != 0:
            diagnostic = f"{proc.stderr}\n{proc.stdout}".strip()[-800:]
            if _is_auth_failure(diagnostic):
                raise AuthExpiredError(f"Codex authentication failed (rc={proc.returncode}): {diagnostic}")
            raise RuntimeError(f"codex exec failed (rc={proc.returncode}): {diagnostic}")
        return EvalResponse(
            model=self.model,
            provider=self.provider,
            raw_text=raw_text,
            parsed=extract_json_object(raw_text),
            latency_s=round(time.perf_counter() - started, 3),
            offline_verified=True,
        )

    def _run_once(self, full_prompt: str, image_paths: Sequence[str | Path] | None) -> EvalResponse:
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="cbe_codex_home_") as codex_tmp, tempfile.TemporaryDirectory(
            prefix="cbe_codex_cwd_"
        ) as work_tmp:
            codex_home, work_dir = Path(codex_tmp), Path(work_tmp)
            _populate_ephemeral_codex_home(codex_home, self._config)
            out_file = work_dir / "last_msg.txt"
            cmd = _build_sanitized_codex_command(self._config, out_file, image_paths)
            env = _build_sanitized_codex_env(self._config, codex_home, work_dir)
            proc = subprocess.run(
                cmd,
                cwd=str(work_dir),
                env=env,
                input=full_prompt,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=self._config.timeout_s,
                check=False,
                shell=False,
                close_fds=True,
            )
            return self._parse_codex_outcome(proc, out_file, started)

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
        full_prompt = (
            f"SYSTEM INSTRUCTIONS:\n{system_prompt}\n\n"
            f"USER TASK:\n{user_prompt}\n\n"
            "Return ONLY a single valid JSON object with no surrounding markdown."
        ).replace("\x00", "")
        last_error: Exception | None = None
        for _ in range(max(1, retries)):
            try:
                return self._run_once(full_prompt, image_paths)
            except ContractError:
                raise
            except (RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
                last_error = exc
        raise RuntimeError(f"SanitizedCodexEvaluator failed: {last_error}") from last_error


@dataclass(frozen=True)
class _WaveRunContext:
    domain: int
    journal: OperationJournal
    model_spec: str


def _compute_wave_task_digest(
    domain: int, stage: str, task: Mapping[str, Any], model_spec: str = "host-subagent:wave"
) -> str:
    return canonical_json_sha256(
        {
            "domain": domain,
            "stage": str(task.get("stage") or stage),
            "model_spec": model_spec,
            "cache_key": str(task["cache_key"]),
            "system_prompt": str(task.get("system_prompt") or ""),
            "user_prompt": str(task.get("user_prompt") or ""),
            "image_hashes": _hash_image_inputs(task.get("image_paths") or ()),
            "max_tokens": int(task.get("max_tokens", 2048)),
        }
    )


def _validate_wave_response(task: Mapping[str, Any], raw_response: Any) -> dict[str, Any]:
    cache_key = str(task["cache_key"])
    if not isinstance(raw_response, dict) or not raw_response:
        raise ContractError(f"Wave worker returned invalid/empty JSON dict for cache_key={cache_key!r}.")
    try:
        _validate_subagent_payload(dict(task), raw_response)
    except ValueError as exc:
        raise ContractError(
            f"Wave worker response failed schema validation for cache_key={cache_key!r}: {exc}"
        ) from exc
    return raw_response


def _fsync_file(path: Path) -> None:
    if path.is_file():
        with path.open("rb") as handle:
            os.fsync(handle.fileno())


class WaveBroker:
    """Executes Domain 1/2 subagent waves with per-task WAL caching and atomic submission."""

    def _run_cached_tasks(
        self,
        pending_tasks: Sequence[Mapping[str, Any]],
        worker_fn: Callable[[Mapping[str, Any]], dict[str, Any]],
        ctx: _WaveRunContext,
    ) -> tuple[dict[str, dict[str, Any]], int]:
        default_stage = str(pending_tasks[0].get("stage") or "wave")
        responses_by_key: dict[str, dict[str, Any]] = {}
        newly_executed = 0
        for task in pending_tasks:
            cache_key = str(task["cache_key"])
            task_stage = str(task.get("stage") or default_stage)
            digest = _compute_wave_task_digest(ctx.domain, task_stage, task, ctx.model_spec)
            cached = ctx.journal.get_wave_cache(digest)
            if cached is not None:
                responses_by_key[cache_key] = _validate_wave_response(task, cached)
                continue
            worker_output = _validate_wave_response(task, worker_fn(task))
            ctx.journal.put_wave_cache(digest, ctx.domain, task_stage, worker_output)
            responses_by_key[cache_key] = worker_output
            newly_executed += 1
        return responses_by_key, newly_executed

    def _persist_and_submit(
        self,
        pending_tasks: Sequence[Mapping[str, Any]],
        responses_by_key: Mapping[str, Mapping[str, Any]],
        checkpoint: CheckpointStore,
        export_target: tuple[Path, str],
    ) -> None:
        wave_dir, model_spec = export_target
        stage = str(pending_tasks[0].get("stage") or "wave")
        tasks_path = export_subagent_tasks(
            [dict(task) for task in pending_tasks],
            subagent_dir=wave_dir,
            stage=stage,
            checkpoint_path=checkpoint.path,
            model_spec=model_spec,
        )
        responses_path = wave_dir / "responses.json"
        atomic_write_json(responses_path, dict(responses_by_key))
        submit_subagent_results(tasks_path, responses_path, checkpoint_path=checkpoint.path)
        _fsync_file(checkpoint.path)

    # clean-code-guard exception: caller contract requires these explicit keyword parameters;
    # revisit trigger: bundle into a WaveExecutionRequest frozen dataclass when callers converge.
    def execute_wave(
        self,
        pending_tasks: Sequence[Mapping[str, Any]],
        *,
        domain: int,
        checkpoint: CheckpointStore,
        worker_fn: Callable[[Mapping[str, Any]], dict[str, Any]],
        journal: OperationJournal,
        wave_dir: Path,
        model_spec: str = "host-subagent:wave",
    ) -> int:
        if not pending_tasks:
            raise ContractError("WaveBroker requires at least one pending task.")
        if not wave_dir.is_absolute():
            raise ContractError(f"wave_dir must be an absolute domain-isolated path, got {wave_dir}.")
        ctx = _WaveRunContext(domain=domain, journal=journal, model_spec=model_spec)
        responses_by_key, newly_executed = self._run_cached_tasks(pending_tasks, worker_fn, ctx)
        self._persist_and_submit(pending_tasks, responses_by_key, checkpoint, (wave_dir, model_spec))
        return newly_executed


# clean-code-guard exception: caller contract specifies this explicit factory signature;
# revisit trigger: pack provider credentials/config into a RuntimeEvaluatorSpec DTO.
def build_runtime_evaluator(
    spec: str,
    *,
    journal: OperationJournal,
    domain: int,
    base_url: str | None = None,
    api_key: str | None = None,
    reasoning_effort: str | None = None,
    custom_codex_config: SanitizedCodexConfig | Mapping[str, Any] | Path | None = None,
    stage: str = "generic",
    require_metered_execution: bool = True,
) -> MeteredEvaluator:
    """Create a runtime evaluator wrapped in MeteredEvaluator for caching and metering."""
    normalized_spec = spec.strip()
    if normalized_spec.lower() in {"subagent", "host-subagent", "host"}:
        normalized_spec = f"{normalized_spec.lower()}:default"
    if normalized_spec.startswith("codex-sanitized:"):
        model_name = normalized_spec.split(":", 1)[1].strip()
        codex_cfg = _coerce_sanitized_config(custom_codex_config, model_name, reasoning_effort)
        inner: BaseOfflineEvaluator = SanitizedCodexEvaluator(codex_cfg)
    else:
        inner = create_evaluator(
            normalized_spec, api_key=api_key, base_url=base_url, reasoning_effort=reasoning_effort
        )
    return MeteredEvaluator(
        inner,
        journal,
        MeteredConfig(domain=domain, stage=stage, require_metered_execution=require_metered_execution),
    )

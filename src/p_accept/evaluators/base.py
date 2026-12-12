"""Base classes and resumable JSONL checkpointing for strict-offline LLM evaluators."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from p_accept.progress import progress


@dataclass
class EvalResponse:
    """Structured response returned by an offline LLM evaluator."""

    model: str
    provider: str
    raw_text: str
    parsed: dict[str, Any] | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    offline_verified: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly extract a JSON object from LLM text output."""
    text = text.strip()
    # Direct parse first
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # Strip ```json ... ``` fences
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    for block in fenced:
        try:
            obj = json.loads(block)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    # Outermost braces fallback
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            # Remove trailing commas before } or ]
            cleaned = re.sub(r",\s*([}\]])", r"\1", candidate)
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                return obj

    raise ValueError(f"Could not extract valid JSON object from model output: {text[:300]!r}")


class CheckpointStore:
    """Thread-safe, append-only JSONL cache for resumable experiment runs."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        key = rec.get("cache_key")
                        if key is not None:
                            self._cache[key] = rec
                    except json.JSONDecodeError:
                        continue

    @staticmethod
    def make_key(*parts: Any) -> str:
        payload = json.dumps(parts, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            record = self._cache.get(key)
            if record is not None:
                progress("cached")
            return record

    def put(self, key: str, record: dict[str, Any]) -> None:
        entry = {"cache_key": key, "saved_at": time.time(), **record}
        line = json.dumps(entry, ensure_ascii=False)
        with self._lock:
            self._cache[key] = entry
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
            progress("computed")

    def __len__(self) -> int:
        return len(self._cache)


class BaseOfflineEvaluator(ABC):
    """Abstract base class for strict-offline LLM evaluators.

    Subclasses MUST guarantee that the underlying model has zero web search,
    zero browsing, and zero external tool invocation during evaluation.
    """

    provider: str = "unknown"
    model: str = "unknown"

    @abstractmethod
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
        """Run a strictly offline completion and return parsed JSON."""

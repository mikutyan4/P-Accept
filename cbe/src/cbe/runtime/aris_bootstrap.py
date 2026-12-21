"""Compliant discovery, verification, and atomic bootstrap for external MIT ARIS checkouts."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import secrets
import shutil
import stat
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from cbe.adapters.aris_wrapper import (
    _FIXED_DEFAULT_ALLOWLIST,
    _REQUIRED_ARIS_HELPERS,
    VerifiedArisCheckout,
    verify_aris_lock,
)
from cbe.contracts import (
    ContractError,
    IsolationViolationError,
    UnverifiedExternalError,
)
from cbe.runtime.config import resolve_default_aris_lock_path
from cbe.state.store import atomic_write_json

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_SAFE_GIT_CONFIG = (
    "-c", "core.hooksPath=/dev/null",
    "-c", "submodule.recurse=false",
    "-c", "filter.lfs.smudge=",
    "-c", "filter.lfs.process=",
    "-c", "credential.helper=",
)
_DEFAULT_ARIS_URL = "https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep.git"
_DEFAULT_AA_URL = "https://github.com/wanshuiyin/Anti-Autoresearch.git"


@dataclass(frozen=True)
class ArisBootstrapOptions:
    """Caller options controlling read-only discovery and opt-in atomic installation."""

    aris_root: Path | None = None
    anti_autoresearch_root: Path | None = None
    lock_path: Path | None = None
    cache_root: Path | None = None
    workspace_dir: Path | None = None
    auto_install: bool = False
    offline: bool = False
    benchmark_sealed: bool = False
    interactive_confirm: Callable[[str], bool] | None = None


@dataclass(frozen=True)
class ArisCheckReport:
    """Read-only diagnostic summary produced without mutating any local checkout."""

    ready: bool
    source: str
    aris_root: Path | None
    anti_autoresearch_root: Path | None
    lock_path: Path
    aris_commit: str | None
    anti_autoresearch_commit: str | None
    custom_local_pin: bool
    issues: tuple[str, ...] = ()


@dataclass(frozen=True)
class _PinnedRepoSpec:
    name: str
    url: str
    commit: str
    target_dir: Path


def default_cache_root() -> Path:
    """Resolve XDG external cache root outside project trees and workspaces."""
    xdg_home = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg_home) if xdg_home else Path.home() / ".cache"
    return base / "cbe" / "external"


def _reject_unsafe_cache_root(cache_root: Path, workspace_dir: Path | None) -> Path:
    resolved = cache_root.resolve()
    if workspace_dir is not None:
        ws_resolved = workspace_dir.resolve()
        if resolved == ws_resolved or ws_resolved in resolved.parents:
            raise IsolationViolationError(
                f"ARIS cache root must stay outside workspace directory: {resolved}"
            )
    for ancestor in (resolved, *resolved.parents):
        if (ancestor / ".git").exists():
            raise IsolationViolationError(
                f"ARIS cache root must not reside inside a tracked Git repository: {resolved}"
            )
    return resolved


def _require_https_url(url: str, label: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise IsolationViolationError(f"Refusing non-HTTPS remote URL for {label}: {url!r}")
    return url


def _load_lock_doc(lock_path: Path) -> dict[str, Any]:
    if not lock_path.is_file():
        raise ContractError(f"ARIS lock file not found: {lock_path}")
    try:
        doc = json.loads(lock_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ContractError(f"Malformed ARIS lock JSON at {lock_path}: {exc}") from exc
    if not isinstance(doc, Mapping):
        raise ContractError(f"ARIS lock file must be a JSON object: {lock_path}")
    return dict(doc)


def _extract_pinned_commits(lock_doc: Mapping[str, Any]) -> tuple[str, str]:
    aris_commit = str(lock_doc.get("commit") or "")
    if not _HEX40_RE.match(aris_commit):
        raise ContractError(f"ARIS lock commit must be 40-hex SHA, got {aris_commit!r}.")
    aa_doc = lock_doc.get("anti_autoresearch")
    if not isinstance(aa_doc, Mapping):
        raise ContractError("ARIS lock requires an anti_autoresearch entry.")
    aa_commit = str(aa_doc.get("commit") or "")
    if not _HEX40_RE.match(aa_commit):
        raise ContractError(f"anti_autoresearch commit must be 40-hex SHA, got {aa_commit!r}.")
    return aris_commit, aa_commit


def _extract_repo_urls(lock_doc: Mapping[str, Any]) -> tuple[str, str]:
    raw_aris_url = str(lock_doc.get("upstream") or lock_doc.get("url") or _DEFAULT_ARIS_URL)
    aa_doc = lock_doc.get("anti_autoresearch") or {}
    raw_aa_url = str(aa_doc.get("upstream") or aa_doc.get("url") or _DEFAULT_AA_URL)
    return _require_https_url(raw_aris_url, "aris"), _require_https_url(raw_aa_url, "anti_autoresearch")


def _candidate_list(options: ArisBootstrapOptions, cache_root: Path, commits: tuple[str, str]) -> list[tuple[str, Path, Path | None, bool]]:
    aris_sha, aa_sha = commits
    cached_aa = cache_root / "anti-autoresearch" / aa_sha
    env_aa_raw = os.environ.get("CBE_ANTI_AUTORESEARCH_ROOT")
    explicit_aa = options.anti_autoresearch_root or (Path(env_aa_raw) if env_aa_raw else None)
    if options.aris_root is not None:
        return [("explicit_arg", options.aris_root, explicit_aa or cached_aa, True)]
    env_aris = os.environ.get("CBE_ARIS_ROOT")
    if env_aris:
        return [("env", Path(env_aris), explicit_aa or cached_aa, True)]
    candidates: list[tuple[str, Path, Path | None, bool]] = []
    if options.workspace_dir is not None:
        for rel in (Path(".cbe-external"), Path("external")):
            ws_aris = options.workspace_dir / rel / "aris"
            ws_aa = options.workspace_dir / rel / "anti-autoresearch"
            candidates.append((f"workspace:{rel}", ws_aris, ws_aa if ws_aa.exists() else cached_aa, False))
    candidates.append(("xdg_cache", cache_root / "aris" / aris_sha, cached_aa, False))
    return candidates


def _git_output(repo_dir: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "--no-optional-locks", "-C", str(repo_dir), *args],
        capture_output=True, text=True, check=False, shell=False, timeout=20,
    )


def _check_clean_git_repo(repo_dir: Path, label: str) -> list[str]:
    if not (repo_dir / ".git").exists():
        return [f"{label} at {repo_dir} is missing .git (flattened copy rejected)."]
    proc = _git_output(repo_dir, ["status", "--porcelain"])
    if proc.returncode != 0:
        return [f"{label} git status failed at {repo_dir}: {proc.stderr.strip()}"]
    if proc.stdout.strip():
        return [f"{label} at {repo_dir} has dirty working tree (left untouched)."]
    return []


def _verify_candidate(lock_path: Path, aris_dir: Path, aa_dir: Path | None) -> tuple[VerifiedArisCheckout | None, tuple[str, ...]]:
    issues = _check_clean_git_repo(aris_dir, "aris")
    if aa_dir is None or not aa_dir.exists():
        issues.append(f"anti_autoresearch checkout not found at {aa_dir}.")
    else:
        issues.extend(_check_clean_git_repo(aa_dir, "anti_autoresearch"))
    if issues:
        return None, tuple(issues)
    try:
        verified = verify_aris_lock(
            lock_path,
            aris_dir,
            anti_autoresearch_root=aa_dir,
            require_clean_git=True,
        )
    except (ContractError, IsolationViolationError) as exc:
        return None, (str(exc),)
    return verified, ()


def _resolve_lock_and_cache(options: ArisBootstrapOptions) -> tuple[Path, Path, dict[str, Any]]:
    lock_path = options.lock_path if options.lock_path is not None else resolve_default_aris_lock_path()
    cache_root = _reject_unsafe_cache_root(options.cache_root or default_cache_root(), options.workspace_dir)
    return lock_path, cache_root, _load_lock_doc(lock_path)


def _is_custom_pin(lock_doc: Mapping[str, Any]) -> bool:
    return bool(lock_doc.get("custom_local_pin") or lock_doc.get("non_standard_aris_pin"))


def check_aris_installation(options: ArisBootstrapOptions) -> ArisCheckReport:
    """Pure read-only, zero-network verification across the 5 discovery tiers."""
    lock_path, cache_root, lock_doc = _resolve_lock_and_cache(options)
    commits = _extract_pinned_commits(lock_doc)
    custom_pin = _is_custom_pin(lock_doc)
    last_issues: list[str] = []
    for source, aris_dir, aa_dir, is_explicit in _candidate_list(options, cache_root, commits):
        if not aris_dir.exists():
            if is_explicit:
                return ArisCheckReport(False, source, aris_dir, aa_dir, lock_path, commits[0], commits[1], custom_pin, (f"Explicit ARIS root not found: {aris_dir}",))
            continue
        verified, issues = _verify_candidate(lock_path, aris_dir, aa_dir)
        if verified is not None:
            return ArisCheckReport(True, source, aris_dir.resolve(), aa_dir.resolve() if aa_dir else None, lock_path, commits[0], commits[1], custom_pin, ())
        if is_explicit:
            return ArisCheckReport(False, source, aris_dir, aa_dir, lock_path, commits[0], commits[1], custom_pin, issues)
        last_issues.extend(f"[{source}] {item}" for item in issues)
    if not last_issues:
        last_issues.append("No verified ARIS checkout found in explicit path, env, workspace, or XDG cache.")
    return ArisCheckReport(False, "missing", None, None, lock_path, commits[0], commits[1], custom_pin, tuple(last_issues))


def _format_mit_notice(aris_spec: _PinnedRepoSpec, aa_spec: _PinnedRepoSpec) -> str:
    return (
        "CBE needs to download unmodified upstream MIT repositories into external cache:\n"
        f"  - ARIS: {aris_spec.url} @ {aris_spec.commit}\n"
        f"    -> {aris_spec.target_dir}\n"
        f"  - Anti-Autoresearch: {aa_spec.url} @ {aa_spec.commit}\n"
        f"    -> {aa_spec.target_dir}\n"
        "License: MIT License — Copyright (c) 2026 wanshuiyin (no upstream endorsement implied).\n"
        "Proceed with download? [y/N] "
    )


def _check_bootstrap_gates(options: ArisBootstrapOptions, notice: str) -> None:
    if options.benchmark_sealed or os.environ.get("CBE_BENCHMARK_MODE") == "1":
        raise IsolationViolationError("ARIS network bootstrap is forbidden in benchmark_sealed mode.")
    if options.offline or os.environ.get("CBE_OFFLINE") == "1" or os.environ.get("CBE_AUTO_INSTALL_ARIS") == "0":
        raise UnverifiedExternalError("ARIS checkout missing and offline/no-auto-install policy prevents download.")
    if options.auto_install:
        return
    if options.interactive_confirm is None or not options.interactive_confirm(notice):
        raise UnverifiedExternalError("ARIS installation declined or no explicit authorization provided.")


def _rmtree_readonly(target_dir: Path) -> None:
    if not target_dir.exists():
        return
    for root, dirs, files in os.walk(target_dir, topdown=True):
        root_path = Path(root)
        os.chmod(root_path, os.stat(root_path).st_mode | stat.S_IWUSR | stat.S_IXUSR)
        for name in dirs:
            entry = root_path / name
            if not entry.is_symlink():
                os.chmod(entry, os.stat(entry).st_mode | stat.S_IWUSR | stat.S_IXUSR)
        for name in files:
            entry = root_path / name
            if not entry.is_symlink():
                os.chmod(entry, os.stat(entry).st_mode | stat.S_IWUSR)
    shutil.rmtree(target_dir)


def _set_tree_readonly(target_dir: Path) -> None:
    # Keep target_dir writable until os.replace completes so parent rename cannot fail.
    for root, dirs, files in os.walk(target_dir, topdown=False):
        root_path = Path(root)
        for name in files:
            entry = root_path / name
            if not entry.is_symlink():
                mode = entry.stat(follow_symlinks=False).st_mode
                os.chmod(entry, 0o555 if (mode & stat.S_IXUSR) else 0o444)
        for name in dirs:
            entry = root_path / name
            if not entry.is_symlink():
                os.chmod(entry, 0o555)


def _run_git_safe(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *_SAFE_GIT_CONFIG, *args],
        capture_output=True, text=True, check=False, shell=False, timeout=180,
    )


def _fetch_repo_to_staging(url: str, commit: str, staging_dir: Path) -> None:
    _require_https_url(url, staging_dir.name)
    staging_dir.mkdir(parents=True, exist_ok=False)
    init_proc = _run_git_safe(["init", str(staging_dir)])
    fetch_proc = _run_git_safe(["-C", str(staging_dir), "fetch", "--depth", "1", url, commit]) if init_proc.returncode == 0 else init_proc
    if fetch_proc.returncode == 0:
        checkout_proc = _run_git_safe(["-C", str(staging_dir), "checkout", "--detach", "FETCH_HEAD"])
        if checkout_proc.returncode == 0:
            return
    _rmtree_readonly(staging_dir)
    clone_proc = _run_git_safe(["clone", "--filter=blob:none", "--no-checkout", url, str(staging_dir)])
    if clone_proc.returncode != 0:
        raise ContractError(f"Failed cloning {url}: {clone_proc.stderr.strip()}")
    fallback_checkout = _run_git_safe(["-C", str(staging_dir), "checkout", "--detach", commit])
    if fallback_checkout.returncode != 0:
        raise ContractError(f"Failed checking out {commit} in {url}: {fallback_checkout.stderr.strip()}")


def _publish_staging(staging_dir: Path, target_dir: Path) -> None:
    if target_dir.exists():
        _rmtree_readonly(staging_dir)
        return
    os.replace(staging_dir, target_dir)
    os.chmod(target_dir, 0o555)


def _stage_and_verify_pair(
    lock_path: Path,
    aris_spec: _PinnedRepoSpec,
    aa_spec: _PinnedRepoSpec,
    staging_pair: tuple[Path, Path],
) -> tuple[Path, Path]:
    staging_aris, staging_aa = staging_pair
    eff_aris = aris_spec.target_dir if aris_spec.target_dir.exists() else staging_aris
    eff_aa = aa_spec.target_dir if aa_spec.target_dir.exists() else staging_aa
    if not aris_spec.target_dir.exists():
        _fetch_repo_to_staging(aris_spec.url, aris_spec.commit, staging_aris)
        _set_tree_readonly(staging_aris)
    if not aa_spec.target_dir.exists():
        _fetch_repo_to_staging(aa_spec.url, aa_spec.commit, staging_aa)
        _set_tree_readonly(staging_aa)
    verify_aris_lock(lock_path, eff_aris, anti_autoresearch_root=eff_aa, require_clean_git=True)
    return staging_aris, staging_aa


def _install_pair_under_lock(
    lock_path: Path,
    aris_spec: _PinnedRepoSpec,
    aa_spec: _PinnedRepoSpec,
) -> VerifiedArisCheckout:
    aris_spec.target_dir.parent.mkdir(parents=True, exist_ok=True)
    aa_spec.target_dir.parent.mkdir(parents=True, exist_ok=True)
    suffix = f".staging.{os.getpid()}.{secrets.token_hex(6)}"
    staging_pair = (aris_spec.target_dir.parent / suffix, aa_spec.target_dir.parent / suffix)
    published = False
    try:
        staging_aris, staging_aa = _stage_and_verify_pair(lock_path, aris_spec, aa_spec, staging_pair)
        if staging_aris.exists():
            _publish_staging(staging_aris, aris_spec.target_dir)
        if staging_aa.exists():
            _publish_staging(staging_aa, aa_spec.target_dir)
        published = True
        return verify_aris_lock(lock_path, aris_spec.target_dir, anti_autoresearch_root=aa_spec.target_dir, require_clean_git=True)
    finally:
        if not published:
            _rmtree_readonly(staging_pair[0])
            _rmtree_readonly(staging_pair[1])


def _resolve_under_lock(
    lock_path: Path,
    cache_root: Path,
    aris_spec: _PinnedRepoSpec,
    aa_spec: _PinnedRepoSpec,
) -> VerifiedArisCheckout:
    locks_dir = cache_root / "locks"
    locks_dir.mkdir(parents=True, exist_ok=True)
    with open(locks_dir / "bootstrap.lock", "a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        if aris_spec.target_dir.exists() and aa_spec.target_dir.exists():
            return verify_aris_lock(lock_path, aris_spec.target_dir, anti_autoresearch_root=aa_spec.target_dir, require_clean_git=True)
        return _install_pair_under_lock(lock_path, aris_spec, aa_spec)


def resolve_or_bootstrap_aris(options: ArisBootstrapOptions) -> tuple[VerifiedArisCheckout, ArisCheckReport]:
    """Reuse a verified local/cached ARIS checkout or atomically install after explicit consent."""
    lock_path, cache_root, lock_doc = _resolve_lock_and_cache(options)
    custom_pin = _is_custom_pin(lock_doc)
    if (options.benchmark_sealed or os.environ.get("CBE_BENCHMARK_MODE") == "1") and custom_pin:
        raise IsolationViolationError("Custom/non-standard ARIS pin is forbidden in benchmark_sealed mode.")
    report = check_aris_installation(options)
    if report.ready and report.aris_root is not None and report.anti_autoresearch_root is not None:
        verified = verify_aris_lock(lock_path, report.aris_root, anti_autoresearch_root=report.anti_autoresearch_root, require_clean_git=True)
        return verified, report
    if report.source in {"explicit_arg", "env"}:
        raise ContractError(f"Explicit ARIS path failed verification (never overridden): {'; '.join(report.issues)}")
    aris_sha, aa_sha = _extract_pinned_commits(lock_doc)
    aris_url, aa_url = _extract_repo_urls(lock_doc)
    aris_spec = _PinnedRepoSpec("aris", aris_url, aris_sha, cache_root / "aris" / aris_sha)
    aa_spec = _PinnedRepoSpec("anti-autoresearch", aa_url, aa_sha, cache_root / "anti-autoresearch" / aa_sha)
    _check_bootstrap_gates(options, _format_mit_notice(aris_spec, aa_spec))
    verified = _resolve_under_lock(lock_path, cache_root, aris_spec, aa_spec)
    final_report = ArisCheckReport(
        True, "xdg_cache", aris_spec.target_dir.resolve(), aa_spec.target_dir.resolve(),
        lock_path, aris_sha, aa_sha, custom_pin, (),
    )
    return verified, final_report


def _sha256_regular_file(root: Path, rel_path: str) -> str:
    target = root / rel_path
    if target.is_symlink() or not target.is_file():
        raise ContractError(f"Missing or symlinked file required for local pin: {target}")
    resolved = target.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise IsolationViolationError(f"File escapes repo root during local pin: {target}") from exc
    return hashlib.sha256(resolved.read_bytes()).hexdigest()


def _resolve_skill_rel(aris_root: Path, skill_name: str) -> str:
    for prefix in ("skills", "sub-skills"):
        rel = f"{prefix}/{skill_name}/SKILL.md"
        if (aris_root / rel).exists():
            return rel
    raise ContractError(f"Required allowlisted skill missing in {aris_root}: {skill_name}")


def _read_clean_head(repo_dir: Path, label: str) -> str:
    issues = _check_clean_git_repo(repo_dir, label)
    if issues:
        raise ContractError("; ".join(issues))
    proc = _git_output(repo_dir, ["rev-parse", "HEAD"])
    commit = proc.stdout.strip()
    if proc.returncode != 0 or not _HEX40_RE.match(commit):
        raise ContractError(f"Failed reading 40-hex HEAD for {label} at {repo_dir}.")
    return commit


def _build_aa_lock_entry(aa_root: Path, aa_commit: str) -> dict[str, Any]:
    tools_dir = aa_root / "tools"
    if not tools_dir.is_dir():
        raise ContractError(f"anti_autoresearch missing tools/ directory: {aa_root}")
    py_files = sorted(path for path in tools_dir.rglob("*.py") if path.is_file() and not path.is_symlink())
    if not py_files:
        raise ContractError(f"anti_autoresearch tools/ contains no Python scripts: {tools_dir}")
    tools_map: dict[str, str] = {}
    for path in py_files:
        rel = path.relative_to(aa_root).as_posix()
        tools_map[rel] = _sha256_regular_file(aa_root, rel)
    primary_rel = next(iter(tools_map))
    return {
        "commit": aa_commit,
        "license_sha256": _sha256_regular_file(aa_root, "LICENSE"),
        "script": primary_rel,
        "sha256": tools_map[primary_rel],
        "tools_sha256": tools_map,
    }


def pin_local_aris_checkout(
    aris_root: Path,
    anti_autoresearch_root: Path,
    out_lock: Path,
    *,
    benchmark_sealed: bool = False,
) -> Path:
    """Write a tainted custom_local_pin lock from clean local Git checkouts."""
    if benchmark_sealed or os.environ.get("CBE_BENCHMARK_MODE") == "1":
        raise IsolationViolationError("pin_local_aris_checkout is forbidden in benchmark_sealed mode.")
    aris_commit, aa_commit = _read_clean_head(aris_root, "aris"), _read_clean_head(anti_autoresearch_root, "anti_autoresearch")
    lock_doc: dict[str, Any] = {
        "schema_version": "cbe.aris_lock.v1",
        "license": "MIT",
        "upstream": _DEFAULT_ARIS_URL,
        "custom_local_pin": True,
        "non_standard_aris_pin": True,
        "commit": aris_commit,
        "license_sha256": _sha256_regular_file(aris_root, "LICENSE"),
        "helpers": {rel: _sha256_regular_file(aris_root, rel) for rel in _REQUIRED_ARIS_HELPERS},
        "skills": {name: _sha256_regular_file(aris_root, _resolve_skill_rel(aris_root, name)) for name in sorted(_FIXED_DEFAULT_ALLOWLIST)},
        "anti_autoresearch": {"upstream": _DEFAULT_AA_URL, **_build_aa_lock_entry(anti_autoresearch_root, aa_commit)},
    }
    atomic_write_json(out_lock, lock_doc)
    return out_lock

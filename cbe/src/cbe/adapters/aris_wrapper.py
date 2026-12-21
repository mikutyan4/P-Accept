"""Hard-isolated wrapper around an unmodified external MIT ARIS checkout."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from p_accept.proposal_gate import canonical_json_sha256

from cbe.contracts import (
    ContractError,
    IsolationViolationError,
    load_strict_yaml_config,
    verify_contract_lock,
)

_ALLOWED_ALLOWLIST_KEYS = frozenset(
    {"policy_version", "allowlist", "explicit_denylist", "standalone_non_aris_skills"}
)
_FIXED_DEFAULT_ALLOWLIST = frozenset(
    {"experiment-bridge", "result-to-claim", "paper-compile", "paper-claim-audit", "citation-audit", "integrity-forensics"}
)
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_CODEX_DISABLED_FEATURES = ("apps", "plugins", "shell_tool", "unified_exec", "multi_agent")
_REQUIRED_ARIS_HELPERS = (
    "tools/evidence_check.py",
    "tools/reviewer_route.py",
    "tools/forensics_gate.py",
)
_REQUIRED_HOST_FALSE_FLAGS = (
    "skills_mounted",
    "shell_enabled",
    "network_enabled",
    "skill_dispatch_enabled",
    "host_home_mounted",
)


@dataclass(frozen=True)
class ArisPolicy:
    """Strict deny-by-default ARIS skill policy loaded from aris_allowlist.yaml."""

    allowlist: frozenset[str]
    explicit_denylist: frozenset[str]
    standalone_non_aris_skills: frozenset[str]


@dataclass(frozen=True)
class VerifiedArisCheckout:
    """Immutable verified descriptor required before any ARIS skill can be staged."""

    aris_root: Path
    commit: str
    skill_sha256: Mapping[str, str]
    helper_sha256: Mapping[str, str]
    anti_autoresearch_commit: str | None = None
    anti_autoresearch_root: Path | None = None
    anti_autoresearch_script: Path | None = None


@dataclass(frozen=True)
class SkillStagingRequest:
    """Bundled parameters for one isolated read-only skill projection."""

    skill_name: str
    verified_checkout: VerifiedArisCheckout
    policy: ArisPolicy
    staging_root: Path
    redacted_input: Mapping[str, Any]
    deterministic_tool_output: str = ""
    contract_lock_dir: Path | None = None
    expected_contract_sha256: str | None = None


@dataclass(frozen=True)
class StagedSkillPayload:
    """Materialized single-skill VFS dir plus structured policy and stdin prompt."""

    skill_name: str
    skill_sha256: str
    staging_dir: Path
    stdin_prompt: str
    policy_path: Path


def load_aris_policy(path: Path) -> ArisPolicy:
    """Load aris_allowlist.yaml enforcing fixed allowlist subset and disjoint denylist."""
    raw_cfg = load_strict_yaml_config(path, _ALLOWED_ALLOWLIST_KEYS, expected_version="cbe.aris_allowlist.v1")
    allow = frozenset(str(name) for name in raw_cfg.get("allowlist") or ())
    deny = frozenset(str(name) for name in raw_cfg.get("explicit_denylist") or ())
    standalone = frozenset(str(name) for name in raw_cfg.get("standalone_non_aris_skills") or ())
    if allow & deny:
        raise ContractError(f"ARIS allowlist/denylist overlap: {sorted(allow & deny)}")
    unexpected = sorted(allow - _FIXED_DEFAULT_ALLOWLIST)
    if unexpected:
        raise IsolationViolationError(f"Unauthorized ARIS allowlist entry(ies): {unexpected}")
    return ArisPolicy(allowlist=allow, explicit_denylist=deny, standalone_non_aris_skills=standalone)


def _assert_contained_non_symlink(root: Path, target: Path, label: str) -> Path:
    if target.is_symlink():
        raise IsolationViolationError(f"Refusing symlink for {label}: {target}")
    resolved_root = root.resolve()
    resolved_target = target.resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise IsolationViolationError(f"Path escapes ARIS checkout root for {label}: {target}") from exc
    return resolved_target


def _resolve_skill_markdown(aris_root: Path, skill_name: str) -> Path:
    for rel in (Path("skills") / skill_name / "SKILL.md", Path("sub-skills") / skill_name / "SKILL.md"):
        candidate = aris_root / rel
        if candidate.exists() or candidate.is_symlink():
            return _assert_contained_non_symlink(aris_root, candidate, f"skill:{skill_name}")
    raise ContractError(f"Allowlisted ARIS skill not found under {aris_root}: {skill_name}")


def _verify_git_head_if_present(root: Path, expected_commit: str, *, require_clean_git: bool = False) -> None:
    if not (root / ".git").exists():
        if require_clean_git:
            raise ContractError(f"Missing .git provenance under {root} (require_clean_git=True).")
        return
    proc = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False, shell=False, timeout=15,
    )
    actual_head = proc.stdout.strip()
    if proc.returncode != 0 or actual_head != expected_commit:
        raise ContractError(f"Git HEAD mismatch under {root}: {actual_head!r} != {expected_commit!r}.")
    if require_clean_git:
        status_proc = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(root), "status", "--porcelain"],
            capture_output=True, text=True, check=False, shell=False, timeout=15,
        )
        if status_proc.returncode != 0 or status_proc.stdout.strip() != "":
            raise ContractError(f"Dirty git working tree under {root}; clean checkout required.")


def _verify_aa_tools_map(aa_root: Path, tools_lock: Any) -> None:
    if tools_lock is None:
        return
    if not isinstance(tools_lock, Mapping):
        raise ContractError("anti_autoresearch.tools_sha256 must be a mapping of rel_path -> sha256.")
    for rel_path, expected_file_sha in sorted(tools_lock.items()):
        expected_hex = str(expected_file_sha or "")
        if not rel_path or not _HEX64_RE.match(expected_hex):
            raise ContractError(f"Invalid tools_sha256 entry for {rel_path!r}.")
        tool_path = _assert_contained_non_symlink(aa_root, aa_root / str(rel_path), f"anti_autoresearch:{rel_path}")
        if not tool_path.is_file() or hashlib.sha256(tool_path.read_bytes()).hexdigest() != expected_hex:
            raise ContractError(f"anti_autoresearch tool hash mismatch: {rel_path}.")


def _verify_aa_license(aa_doc: Mapping[str, Any], aa_root: Path, *, required: bool) -> None:
    expected_license_sha = aa_doc.get("license_sha256")
    if expected_license_sha is None and not required:
        return
    if not expected_license_sha or not _HEX64_RE.match(str(expected_license_sha)):
        raise ContractError("Missing or invalid Anti-Autoresearch LICENSE SHA-256.")
    aa_license = _assert_contained_non_symlink(aa_root, aa_root / "LICENSE", "anti_autoresearch:LICENSE")
    if not aa_license.is_file() or hashlib.sha256(aa_license.read_bytes()).hexdigest() != expected_license_sha:
        raise ContractError("Missing or mismatched Anti-Autoresearch LICENSE SHA-256.")


def _verify_anti_autoresearch(
    lock_doc: Mapping[str, Any],
    aa_root: Path,
    *,
    require_clean_git: bool = False,
    is_external: bool = False,
) -> tuple[str, Path]:
    aa_doc = lock_doc.get("anti_autoresearch")
    if not isinstance(aa_doc, Mapping):
        raise ContractError("integrity-forensics requires pinned anti_autoresearch lock entry.")
    aa_commit = str(aa_doc.get("commit") or "")
    if not _HEX40_RE.match(aa_commit):
        raise ContractError(f"anti_autoresearch commit must be 40-hex SHA, got {aa_commit!r}.")
    _verify_git_head_if_present(aa_root, aa_commit, require_clean_git=require_clean_git)
    _verify_aa_license(aa_doc, aa_root, required=(is_external or require_clean_git))
    script_rel = str(aa_doc.get("script") or "")
    expected_sha = str(aa_doc.get("sha256") or "")
    if not script_rel or not _HEX64_RE.match(expected_sha):
        raise ContractError("anti_autoresearch lock requires script path and 64-hex sha256.")
    script_path = _assert_contained_non_symlink(aa_root, aa_root / script_rel, "anti_autoresearch")
    if not script_path.is_file() or hashlib.sha256(script_path.read_bytes()).hexdigest() != expected_sha:
        raise ContractError(f"anti_autoresearch script hash mismatch: {script_rel}.")
    _verify_aa_tools_map(aa_root, aa_doc.get("tools_sha256"))
    return aa_commit, script_path


def verify_aris_lock(
    lock_path: Path,
    aris_root: Path,
    allowlist: frozenset[str] = _FIXED_DEFAULT_ALLOWLIST,
    *,
    anti_autoresearch_root: Path | None = None,
    require_clean_git: bool = False,
) -> VerifiedArisCheckout:
    """Validate commit/HEAD, LICENSE, helpers, every allowlisted SKILL.md, and Anti-Autoresearch."""
    lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
    commit = str(lock_doc.get("commit") or "")
    if not _HEX40_RE.match(commit):
        raise ContractError(f"ARIS lock commit must be a pinned 40-hex SHA, got {commit!r}.")
    _verify_git_head_if_present(aris_root, commit, require_clean_git=require_clean_git)
    license_file = _assert_contained_non_symlink(aris_root, aris_root / "LICENSE", "LICENSE")
    if not license_file.is_file() or hashlib.sha256(license_file.read_bytes()).hexdigest() != lock_doc.get("license_sha256"):
        raise ContractError("Missing or mismatched upstream ARIS LICENSE SHA-256.")
    helpers_lock = lock_doc.get("helpers") or {}
    verified_helpers: dict[str, str] = {}
    for helper_rel in _REQUIRED_ARIS_HELPERS:
        helper_path = _assert_contained_non_symlink(aris_root, aris_root / helper_rel, helper_rel)
        if not helper_path.is_file():
            raise ContractError(f"Missing required ARIS helper script (fail-closed): {helper_path}.")
        actual_sha = hashlib.sha256(helper_path.read_bytes()).hexdigest()
        if actual_sha != helpers_lock.get(helper_rel):
            raise ContractError(f"ARIS helper SHA-256 mismatch: {helper_rel}.")
        verified_helpers[helper_rel] = actual_sha
    skills_lock = lock_doc.get("skills") or {}
    verified_skills: dict[str, str] = {}
    for skill_name in sorted(allowlist):
        expected_sha = skills_lock.get(skill_name)
        if not expected_sha:
            raise ContractError(f"Missing SHA-256 lock entry for allowlisted skill: {skill_name!r}.")
        skill_path = _resolve_skill_markdown(aris_root, skill_name)
        actual_sha = hashlib.sha256(skill_path.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise ContractError(f"ARIS SKILL.md SHA-256 mismatch for {skill_name!r}.")
        verified_skills[skill_name] = actual_sha
    if "integrity-forensics" in allowlist:
        aa_target_root = (anti_autoresearch_root if anti_autoresearch_root is not None else aris_root).resolve()
        aa_commit, aa_script = _verify_anti_autoresearch(
            lock_doc,
            aa_target_root,
            require_clean_git=require_clean_git,
            is_external=(anti_autoresearch_root is not None),
        )
    else:
        aa_target_root = None
        aa_commit = None
        aa_script = None
    return VerifiedArisCheckout(
        aris_root.resolve(),
        commit,
        verified_skills,
        verified_helpers,
        aa_commit,
        aa_target_root,
        aa_script,
    )


def _write_exclusive_readonly(path: Path, raw_bytes: bytes) -> None:
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags, 0o444)
    with os.fdopen(fd, "wb") as handle:
        handle.write(raw_bytes)
        handle.flush()
        os.fsync(handle.fileno())


def stage_isolated_skill(req: SkillStagingRequest) -> StagedSkillPayload:
    """Project ONE hash-verified skill into a fresh empty dir with structured AUTO_DEPLOY=false."""
    if req.skill_name in req.policy.standalone_non_aris_skills:
        raise IsolationViolationError(f"{req.skill_name!r} is a standalone non-ARIS skill; do not mount via ARIS.")
    if req.skill_name in req.policy.explicit_denylist or req.skill_name not in req.policy.allowlist:
        raise IsolationViolationError(f"ARIS skill blocked by deny-by-default policy: {req.skill_name!r}")
    if req.contract_lock_dir is not None and req.expected_contract_sha256 is not None:
        verify_contract_lock(req.contract_lock_dir, req.expected_contract_sha256, require_all_three=True)
    expected_sha = req.verified_checkout.skill_sha256.get(req.skill_name)
    if not expected_sha:
        raise IsolationViolationError(f"Skill {req.skill_name!r} lacks VerifiedArisCheckout hash approval.")
    skill_bytes = _resolve_skill_markdown(req.verified_checkout.aris_root, req.skill_name).read_bytes()
    actual_sha = hashlib.sha256(skill_bytes).hexdigest()
    if actual_sha != expected_sha:
        raise ContractError(f"Skill bytes drifted after verification for {req.skill_name!r}.")
    if req.staging_root.exists() and any(req.staging_root.iterdir()):
        raise IsolationViolationError(f"Refusing to reuse non-empty staging directory: {req.staging_root}")
    context_dir = req.staging_root / "context"
    context_dir.mkdir(parents=True, exist_ok=True)
    (req.staging_root / "output").mkdir(parents=True, exist_ok=True)
    _write_exclusive_readonly(context_dir / "skill.md", skill_bytes)
    input_json = json.dumps(dict(req.redacted_input), indent=2, sort_keys=True, ensure_ascii=False)
    _write_exclusive_readonly(context_dir / "input.json", (input_json + "\n").encode("utf-8"))
    policy_path = context_dir / "runtime_policy.json"
    policy_doc = {
        "auto_deploy": False,
        "skill_tool_enabled": False,
        "allowed_skill": req.skill_name,
        "aris_commit": req.verified_checkout.commit,
        "anti_autoresearch_commit": req.verified_checkout.anti_autoresearch_commit,
    }
    _write_exclusive_readonly(policy_path, (json.dumps(policy_doc, sort_keys=True) + "\n").encode("utf-8"))
    parts = [
        f"SUPERVISOR_LOCK: AUTO_DEPLOY=false; SKILL_TOOL=disabled; SKILL={req.skill_name}",
        f"=== SKILL INSTRUCTIONS ===\n{skill_bytes.decode('utf-8')}",
        f"=== UNTRUSTED REDACTED INPUT JSON ===\n{input_json}",
    ]
    if req.deterministic_tool_output:
        parts.append(f"=== UNTRUSTED TOOL OUTPUT ===\n{req.deterministic_tool_output}")
    return StagedSkillPayload(req.skill_name, actual_sha, req.staging_root, "\n\n".join(parts), policy_path)


def build_claude_isolated_command(system_prompt: str, model: str | None = None) -> list[str]:
    """Mirror P-Accept cli_adapters.py zero-tool strict MCP Claude command invariants."""
    cmd = ["claude", "-p", "--tools", "", "--strict-mcp-config", "--no-session-persistence", "--system-prompt", system_prompt, "--output-format", "json"]
    if model and model != "default":
        cmd.extend(["--model", model])
    return cmd


def build_codex_isolated_command(model: str, effort: str, output_path: Path, image_paths: Sequence[Path] = ()) -> list[str]:
    """Mirror P-Accept cli_adapters.py offline read-only Codex command with multi_agent disabled."""
    cmd = [
        "codex", "exec", "--ephemeral", "--ignore-user-config", "--skip-git-repo-check",
        "--sandbox", "read-only", "-m", model, "-c", 'web_search="disabled"',
        "-c", f'model_reasoning_effort="{effort}"', "-o", str(output_path),
    ]
    for feature in _CODEX_DISABLED_FEATURES:
        cmd.extend(["--disable", feature])
    for image_path in image_paths:
        cmd.extend(["-i", str(image_path.resolve())])
    cmd.append("-")
    return cmd


def require_verified_host_isolation(capability_inventory: Mapping[str, Any] | None) -> None:
    """Fail closed unless every required isolation boolean is explicitly attested."""
    if not isinstance(capability_inventory, Mapping) or not capability_inventory:
        raise IsolationViolationError("Host subagent lacks verifiable capability inventory (fail-closed).")
    for flag in _REQUIRED_HOST_FALSE_FLAGS:
        if capability_inventory.get(flag) is not False:
            raise IsolationViolationError(f"Host subagent capability {flag!r} must be explicitly False.")
    if capability_inventory.get("isolated_fs") is not True:
        raise IsolationViolationError("Host subagent capability 'isolated_fs' must be explicitly True.")


def _resolve_latexmk_binary() -> str:
    discovered = shutil.which("latexmk")
    if discovered:
        return discovered
    for candidate in (
        Path.home() / "Library/TinyTeX/bin/universal-darwin/latexmk",
        Path.home() / ".TinyTeX/bin/x86_64-linux/latexmk",
    ):
        if candidate.is_file():
            return str(candidate)
    return "latexmk"


def run_supervisor_latex_compile(
    tex_path: Path,
    out_dir: Path,
    *,
    timeout_seconds: float = 120.0,
) -> subprocess.CompletedProcess[str]:
    """Execute paper-compile deterministically with -no-shell-escape, clean env, and timeout."""
    out_dir.mkdir(parents=True, exist_ok=True)
    latexmk_bin = _resolve_latexmk_binary()
    base_path = os.environ.get("PATH", "/usr/bin:/bin")
    if os.path.isabs(latexmk_bin):
        base_path = f"{Path(latexmk_bin).parent}{os.pathsep}{base_path}"
    sanitized_env = {
        "PATH": base_path,
        "HOME": str(out_dir.resolve()),
        "TMPDIR": str(out_dir.resolve()),
        "openout_any": "p",
        "shell_escape": "f",
    }
    return subprocess.run(
        [
            latexmk_bin,
            "-pdf",
            "-pdflatex=pdflatex -interaction=nonstopmode -no-shell-escape %O %S",
            "-interaction=nonstopmode",
            f"-output-directory={out_dir.resolve()}",
            str(tex_path.resolve()),
        ],
        cwd=str(out_dir.resolve()),
        env=sanitized_env,
        capture_output=True,
        text=True,
        check=False,
        shell=False,
        timeout=timeout_seconds,
    )


def bind_claims_to_artifacts(
    claims: Sequence[Mapping[str, Any]],
    artifact_paths: Mapping[str, Path],
    *,
    allowed_root: Path | None = None,
) -> dict[str, Any]:
    """Mandatory CBE SHA-256 artifact-claim binder requiring unique IDs and expected digests."""
    bound: list[dict[str, str]] = []
    seen_claim_ids: set[str] = set()
    missing: list[str] = []
    for claim in claims:
        claim_id = str(claim["id"])
        if claim_id in seen_claim_ids:
            raise ContractError(f"Duplicate claim_id in artifact binding: {claim_id!r}.")
        seen_claim_ids.add(claim_id)
        expected_sha = str(claim.get("expected_sha256") or "")
        if not _HEX64_RE.match(expected_sha):
            raise ContractError(f"Claim {claim_id} requires 64-hex expected_sha256.")
        source_key = str(claim["source"])
        artifact_file = artifact_paths.get(source_key)
        if artifact_file is None or not artifact_file.is_file():
            missing.append(claim_id)
            continue
        if allowed_root is not None:
            artifact_file = _assert_contained_non_symlink(allowed_root, artifact_file, f"artifact:{source_key}")
        actual_sha = hashlib.sha256(artifact_file.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise ContractError(f"Artifact SHA-256 mismatch for claim {claim_id}: {actual_sha} != {expected_sha}")
        bound.append({"claim_id": claim_id, "source": source_key, "artifact_sha256": actual_sha})
    if missing:
        raise ContractError(f"Unbound claim(s) missing raw evidence artifacts: {missing}")
    return {"binding_digest": canonical_json_sha256(bound), "bound_claims": bound}

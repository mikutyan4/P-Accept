"""Offline unit tests for cbe.runtime.config and cbe.runtime.aris_bootstrap."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from cbe.adapters.aris_wrapper import (
    _FIXED_DEFAULT_ALLOWLIST,
    _REQUIRED_ARIS_HELPERS,
)
from cbe.contracts import (
    ContractError,
    IsolationViolationError,
    UnverifiedExternalError,
)
from cbe.runtime import aris_bootstrap as ab
from cbe.runtime.config import (
    ResearchTaskSpec,
    load_default_runtime_config,
    load_runtime_config,
    load_workspace_budget,
    resolve_default_aris_lock_path,
    write_exit_status,
)


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=True,
        shell=False,
    )
    return proc.stdout.strip()


def _init_committed_repo(repo_dir: Path, files: dict[str, str]) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    _git(repo_dir, "init")
    _git(repo_dir, "config", "user.email", "test@example.com")
    _git(repo_dir, "config", "user.name", "Test User")
    for rel, content in files.items():
        target = repo_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "initial fixture")
    return _git(repo_dir, "rev-parse", "HEAD")


def _aris_files() -> dict[str, str]:
    files = {"LICENSE": "MIT License\nCopyright (c) 2026 wanshuiyin\n"}
    for helper in _REQUIRED_ARIS_HELPERS:
        files[helper] = f"# helper {helper}\n"
    for skill in sorted(_FIXED_DEFAULT_ALLOWLIST):
        files[f"skills/{skill}/SKILL.md"] = f"# {skill}\n"
    return files


def _aa_files() -> dict[str, str]:
    return {
        "LICENSE": "MIT License\nCopyright (c) 2026 wanshuiyin\n",
        "tools/build_manifest.py": "# anti-autoresearch fixture\n",
    }


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_lock_file(
    lock_path: Path,
    aris_sha: str,
    aa_sha: str,
    *,
    aris_url: str = "https://example.invalid/aris.git",
    aa_url: str = "https://example.invalid/anti-autoresearch.git",
    custom_local_pin: bool = False,
) -> Path:
    aris_files = _aris_files()
    aa_files = _aa_files()
    lock_doc = {
        "schema_version": "cbe.aris_lock.v1",
        "license": "MIT",
        "upstream": aris_url,
        "commit": aris_sha,
        "custom_local_pin": custom_local_pin,
        "license_sha256": _sha256_text(aris_files["LICENSE"]),
        "helpers": {rel: _sha256_text(aris_files[rel]) for rel in _REQUIRED_ARIS_HELPERS},
        "skills": {name: _sha256_text(aris_files[f"skills/{name}/SKILL.md"]) for name in sorted(_FIXED_DEFAULT_ALLOWLIST)},
        "anti_autoresearch": {
            "upstream": aa_url,
            "commit": aa_sha,
            "license_sha256": _sha256_text(aa_files["LICENSE"]),
            "script": "tools/build_manifest.py",
            "sha256": _sha256_text(aa_files["tools/build_manifest.py"]),
        },
    }
    lock_path.write_text(json.dumps(lock_doc, indent=2) + "\n", encoding="utf-8")
    return lock_path


def test_default_runtime_config_and_lock_resource_resolve() -> None:
    cfg = load_default_runtime_config()
    assert cfg.policy_version == "cbe.runtime.v1"
    assert cfg.unattended.h4.on_timeout == "hold_park"
    assert cfg.unattended.h4.require_explicit_sealed_authorization is True
    assert cfg.campaign.max_sealed_lineages == 1
    lock_path = resolve_default_aris_lock_path()
    assert lock_path.is_file()
    lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
    assert lock_doc["schema_version"] == "cbe.aris_lock.v1"
    assert lock_doc["upstream"].startswith("https://")
    assert lock_doc["anti_autoresearch"]["upstream"].startswith("https://")


def test_runtime_config_strict_validation_and_rejections(tmp_path: Path) -> None:
    valid_path = tmp_path / "runtime.yaml"
    valid_path.write_text(
        "\n".join(
            [
                'policy_version: "cbe.runtime.v1"',
                "accounting:",
                "  max_tokens_total: 1000000",
                "  reopen_probe_usd_subcap: 12.5",
                "unattended:",
                "  enabled: true",
                '  authorization_id: "pi-2026-01"',
                "  checkpoint_timeout_seconds: 120",
                "  checkpoints:",
                "    H1:",
                '      on_timeout: "proceed"',
                "      dwell_seconds: 60",
                "    H4:",
                '      on_timeout: "hold_park"',
                "campaign:",
                "  max_sealed_lineages: 1",
                "  max_lineages_started: 3",
                "  target_p_accept: 0.75",
            ]
        ),
        encoding="utf-8",
    )
    cfg = load_runtime_config(valid_path)
    assert cfg.accounting.max_tokens_total == 1_000_000
    assert cfg.unattended.h1.on_timeout == "proceed"
    assert cfg.unattended.h4.on_timeout == "hold_park"
    assert cfg.campaign.max_sealed_lineages == 1
    assert cfg.campaign.target_p_accept == 0.75

    bad_cases = [
        ('policy_version: "cbe.runtime.v1"\nextra_key: 1\n', "Unsupported key"),
        ('policy_version: "cbe.runtime.v1"\naccounting:\n  max_tokens_total: true\n', "integer"),
        ('policy_version: "cbe.runtime.v1"\naccounting:\n  max_tokens_total: 10.5\n', "integer"),
        ('policy_version: "cbe.runtime.v1"\naccounting:\n  reopen_probe_usd_subcap: .inf\n', "finite"),
        ('policy_version: "cbe.runtime.v1"\ncampaign:\n  max_sealed_lineages: 4\n', "hard cap"),
        ('policy_version: "cbe.runtime.v1"\nunattended:\n  checkpoints:\n    H4:\n      on_timeout: "switch_cluster"\n', "Illegal action"),
        ('policy_version: "cbe.runtime.v1"\nunattended:\n  checkpoints:\n    H4:\n      on_timeout: "approve_sealed_evaluate"\n      require_explicit_sealed_authorization: false\n', "requires require_explicit_sealed_authorization"),
        ('policy_version: "cbe.runtime.v1"\nunattended:\n  enabled: true\n  authorization_id: ""\n', "authorization_id"),
        ('policy_version: "cbe.runtime.v1"\ncampaign:\n  max_sealed_lineages: 3\n  max_lineages_started: 2\n', ">= 3"),
    ]
    for idx, (yaml_text, pattern) in enumerate(bad_cases):
        bad_path = tmp_path / f"bad_{idx}.yaml"
        bad_path.write_text(yaml_text, encoding="utf-8")
        with pytest.raises(ContractError, match=pattern):
            load_runtime_config(bad_path)


def test_workspace_budget_exit_status_and_task_spec(tmp_path: Path) -> None:
    assert load_workspace_budget(tmp_path) is None
    (tmp_path / "budget.json").write_text(
        json.dumps({"llm_tokens": 25000, "cgroup_compute_cap": 120.0, "wall_sec_cap": 600, "usd_cap": 4.5}),
        encoding="utf-8",
    )
    budget = load_workspace_budget(tmp_path)
    assert budget is not None and budget.llm_tokens == 25000 and budget.usd_cap == 4.5

    (tmp_path / "budget.json").write_text(json.dumps({"llm_tokens": 100, "unknown": 1}), encoding="utf-8")
    with pytest.raises(ContractError, match="Unsupported key"):
        load_workspace_budget(tmp_path)

    status_path = write_exit_status(tmp_path / "run", 10, "AWAITING_HUMAN", {"pending_checkpoint": "H4"})
    payload = json.loads(status_path.read_text(encoding="utf-8"))
    assert payload["exit_code"] == 10
    assert payload["reason"] == "AWAITING_HUMAN"
    assert payload["details"]["pending_checkpoint"] == "H4"

    spec = ResearchTaskSpec(
        task_id="t1",
        repo_commit="a" * 40,
        data_manifest="manifest.json",
        baseline_entry="run.py",
        primary_metric="acc",
        metric_direction="higher",
    )
    assert spec.task_id == "t1"


def test_check_aris_installation_clean_dirty_and_flattened_real_verifier(tmp_path: Path) -> None:
    aris_dir = tmp_path / "aris_src"
    aa_dir = tmp_path / "aa_src"
    cache_root = tmp_path / "cache"
    aris_sha = _init_committed_repo(aris_dir, _aris_files())
    aa_sha = _init_committed_repo(aa_dir, _aa_files())
    lock_path = _make_lock_file(tmp_path / "aris.lock.json", aris_sha, aa_sha)

    opts = ab.ArisBootstrapOptions(
        aris_root=aris_dir,
        anti_autoresearch_root=aa_dir,
        lock_path=lock_path,
        cache_root=cache_root,
    )
    clean_report = ab.check_aris_installation(opts)
    assert clean_report.ready and clean_report.source == "explicit_arg"
    verified, resolved_report = ab.resolve_or_bootstrap_aris(opts)
    assert resolved_report.ready
    assert verified.anti_autoresearch_root == aa_dir.resolve()
    assert verified.anti_autoresearch_script == (aa_dir / "tools" / "build_manifest.py").resolve()

    # Dirty local repo must be rejected and left completely untouched.
    dirty_file = aris_dir / "LOCAL_NOTES.txt"
    dirty_file.write_text("keep my edits\n", encoding="utf-8")
    dirty_report = ab.check_aris_installation(opts)
    assert not dirty_report.ready
    assert any("dirty" in issue.lower() for issue in dirty_report.issues)
    assert dirty_file.read_text(encoding="utf-8") == "keep my edits\n"

    # Explicit failing path must NEVER silently fall back to cache/bootstrap.
    with pytest.raises(ContractError, match="Explicit ARIS path failed verification"):
        ab.resolve_or_bootstrap_aris(ab.ArisBootstrapOptions(**{**opts.__dict__, "auto_install": True}))

    # Flattened copy without .git must be rejected.
    flat_dir = tmp_path / "flat_aris"
    for rel, content in _aris_files().items():
        target = flat_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    flat_report = ab.check_aris_installation(
        ab.ArisBootstrapOptions(aris_root=flat_dir, anti_autoresearch_root=aa_dir, lock_path=lock_path, cache_root=cache_root)
    )
    assert not flat_report.ready
    assert any("missing .git" in issue for issue in flat_report.issues)


def test_bootstrap_rejects_unsafe_cache_root_and_non_https_url(tmp_path: Path) -> None:
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    aris_dir = tmp_path / "aris_src"
    aa_dir = tmp_path / "aa_src"
    aris_sha = _init_committed_repo(aris_dir, _aris_files())
    aa_sha = _init_committed_repo(aa_dir, _aa_files())
    lock_path = _make_lock_file(tmp_path / "aris.lock.json", aris_sha, aa_sha)

    with pytest.raises(IsolationViolationError, match="outside workspace"):
        ab.check_aris_installation(ab.ArisBootstrapOptions(lock_path=lock_path, cache_root=ws_dir / "ext", workspace_dir=ws_dir))

    with pytest.raises(IsolationViolationError, match="tracked Git repository"):
        ab.check_aris_installation(ab.ArisBootstrapOptions(lock_path=lock_path, cache_root=aris_dir / "cache"))

    bad_url_lock = _make_lock_file(tmp_path / "bad.lock.json", aris_sha, aa_sha, aris_url="http://example.invalid/aris.git")
    with pytest.raises(IsolationViolationError, match="non-HTTPS"):
        ab.resolve_or_bootstrap_aris(ab.ArisBootstrapOptions(lock_path=bad_url_lock, cache_root=tmp_path / "cache", auto_install=True))


def test_bootstrap_gates_atomic_install_and_parallel_lock_real_verifier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    origin_aris = tmp_path / "origin_aris"
    origin_aa = tmp_path / "origin_aa"
    aris_sha = _init_committed_repo(origin_aris, _aris_files())
    aa_sha = _init_committed_repo(origin_aa, _aa_files())
    lock_path = _make_lock_file(tmp_path / "aris.lock.json", aris_sha, aa_sha)
    cache_root = tmp_path / "xdg_cache"

    with pytest.raises(IsolationViolationError, match="benchmark_sealed"):
        ab.resolve_or_bootstrap_aris(ab.ArisBootstrapOptions(lock_path=lock_path, cache_root=cache_root, benchmark_sealed=True, auto_install=True))
    with pytest.raises(UnverifiedExternalError, match="offline"):
        ab.resolve_or_bootstrap_aris(ab.ArisBootstrapOptions(lock_path=lock_path, cache_root=cache_root, offline=True, auto_install=True))
    prompts: list[str] = []
    with pytest.raises(UnverifiedExternalError, match="declined"):
        ab.resolve_or_bootstrap_aris(
            ab.ArisBootstrapOptions(
                lock_path=lock_path,
                cache_root=cache_root,
                interactive_confirm=lambda msg: (prompts.append(msg), False)[1],
            )
        )
    assert prompts and "MIT License" in prompts[0] and aris_sha in prompts[0]

    fetch_calls = 0

    def _clone_from_origin(url: str, commit: str, staging_dir: Path) -> None:
        nonlocal fetch_calls
        fetch_calls += 1
        src = origin_aris if "aris.git" in url else origin_aa
        _git(tmp_path, "clone", "--no-checkout", str(src), str(staging_dir))
        _git(staging_dir, "checkout", "--detach", commit)

    monkeypatch.setattr(ab, "_fetch_repo_to_staging", _clone_from_origin)
    opts = ab.ArisBootstrapOptions(lock_path=lock_path, cache_root=cache_root, auto_install=True)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: ab.resolve_or_bootstrap_aris(opts), range(2)))
        assert all(report.ready and report.source == "xdg_cache" for _, report in results)
        assert fetch_calls == 2
        published_aris = cache_root / "aris" / aris_sha
        assert not (published_aris.stat().st_mode & stat.S_IWUSR)
    finally:
        ab._rmtree_readonly(cache_root)


def test_bootstrap_corrupt_sha_cleans_readonly_staging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    origin_aris = tmp_path / "origin_aris"
    origin_aa = tmp_path / "origin_aa"
    aris_files = _aris_files()
    aris_sha = _init_committed_repo(origin_aris, aris_files)
    aa_sha = _init_committed_repo(origin_aa, _aa_files())
    tampered_files = dict(aris_files)
    tampered_files["tools/evidence_check.py"] = "# corrupted\n"
    bad_aris = tmp_path / "bad_origin_aris"
    bad_sha = _init_committed_repo(bad_aris, tampered_files)
    lock_path = _make_lock_file(tmp_path / "aris.lock.json", aris_sha, aa_sha)
    cache_root = tmp_path / "xdg_cache"

    def _clone_corrupt_with_readonly(url: str, commit: str, staging_dir: Path) -> None:
        is_aris = "aris.git" in url
        src = bad_aris if is_aris else origin_aa
        target_sha = bad_sha if is_aris else commit
        _git(tmp_path, "clone", "--no-checkout", str(src), str(staging_dir))
        _git(staging_dir, "checkout", "--detach", target_sha)
        if is_aris:
            os.chmod(staging_dir / "tools" / "evidence_check.py", 0o444)
            os.chmod(staging_dir / "tools", 0o555)

    monkeypatch.setattr(ab, "_fetch_repo_to_staging", _clone_corrupt_with_readonly)
    with pytest.raises(ContractError, match="Git HEAD mismatch"):
        ab.resolve_or_bootstrap_aris(ab.ArisBootstrapOptions(lock_path=lock_path, cache_root=cache_root, auto_install=True))

    assert not list((cache_root / "aris").glob(".staging.*"))
    assert not list((cache_root / "anti-autoresearch").glob(".staging.*"))
    assert not (cache_root / "aris" / aris_sha).exists()


def test_pin_local_aris_checkout_marks_custom_pin_and_blocks_benchmark(tmp_path: Path) -> None:
    aris_dir = tmp_path / "aris_src"
    aa_dir = tmp_path / "aa_src"
    aris_sha = _init_committed_repo(aris_dir, _aris_files())
    aa_sha = _init_committed_repo(aa_dir, _aa_files())
    out_lock = tmp_path / "local.lock.json"

    with pytest.raises(IsolationViolationError, match="benchmark_sealed"):
        ab.pin_local_aris_checkout(aris_dir, aa_dir, out_lock, benchmark_sealed=True)

    written = ab.pin_local_aris_checkout(aris_dir, aa_dir, out_lock)
    doc = json.loads(written.read_text(encoding="utf-8"))
    assert doc["custom_local_pin"] is True
    assert doc["non_standard_aris_pin"] is True
    assert doc["commit"] == aris_sha
    assert doc["anti_autoresearch"]["commit"] == aa_sha
    assert doc["upstream"].startswith("https://")
    assert set(doc["skills"].keys()) == _FIXED_DEFAULT_ALLOWLIST
    assert set(doc["helpers"].keys()) == set(_REQUIRED_ARIS_HELPERS)


def test_benchmark_sealed_rejects_ready_custom_pin_and_nested_tools_tamper(tmp_path: Path) -> None:
    from cbe.adapters.aris_wrapper import verify_aris_lock

    aris_dir = tmp_path / "aris_src"
    aa_dir = tmp_path / "aa_src"
    aa_files = {
        **_aa_files(),
        "tools/sub/nested_tool.py": "# nested helper\n",
    }
    aris_sha = _init_committed_repo(aris_dir, _aris_files())
    aa_sha = _init_committed_repo(aa_dir, aa_files)
    custom_lock = tmp_path / "custom.lock.json"
    ab.pin_local_aris_checkout(aris_dir, aa_dir, custom_lock)
    doc = json.loads(custom_lock.read_text(encoding="utf-8"))
    assert "tools/sub/nested_tool.py" in doc["anti_autoresearch"]["tools_sha256"]

    # Already-ready custom_local_pin checkout must be rejected in benchmark_sealed mode.
    opts = ab.ArisBootstrapOptions(
        aris_root=aris_dir, anti_autoresearch_root=aa_dir,
        lock_path=custom_lock, cache_root=tmp_path / "cache", benchmark_sealed=True,
    )
    assert ab.check_aris_installation(opts).ready is True
    with pytest.raises(IsolationViolationError, match="benchmark_sealed"):
        ab.resolve_or_bootstrap_aris(opts)

    # Also reject when only non_standard_aris_pin is True.
    ns_doc = dict(doc)
    ns_doc["custom_local_pin"] = False
    ns_doc["non_standard_aris_pin"] = True
    ns_lock = tmp_path / "ns.lock.json"
    ns_lock.write_text(json.dumps(ns_doc), encoding="utf-8")
    ns_opts = ab.ArisBootstrapOptions(
        aris_root=aris_dir, anti_autoresearch_root=aa_dir,
        lock_path=ns_lock, cache_root=tmp_path / "cache", benchmark_sealed=True,
    )
    assert ab.check_aris_installation(ns_opts).custom_local_pin is True
    with pytest.raises(IsolationViolationError, match="benchmark_sealed"):
        ab.resolve_or_bootstrap_aris(ns_opts)

    # verify_aris_lock(..., require_clean_git=True) rejects non-git directories.
    flat_aris = tmp_path / "flat_aris"
    for rel, content in _aris_files().items():
        target = flat_aris / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    with pytest.raises(ContractError, match="Missing .git provenance"):
        verify_aris_lock(custom_lock, flat_aris, anti_autoresearch_root=aa_dir, require_clean_git=True)

    # Tampered sibling file listed in tools_sha256 fails closed.
    tampered_file = aa_dir / "tools" / "sub" / "nested_tool.py"
    tampered_file.write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(ContractError, match="tool hash mismatch"):
        verify_aris_lock(custom_lock, aris_dir, anti_autoresearch_root=aa_dir, require_clean_git=False)

    # Missing/null anti_autoresearch.license_sha256 fails closed when anti_autoresearch_root is external.
    no_lic_doc = dict(doc)
    no_lic_aa = dict(doc["anti_autoresearch"])
    no_lic_aa.pop("license_sha256", None)
    no_lic_doc["anti_autoresearch"] = no_lic_aa
    no_lic_lock = tmp_path / "nolic.lock.json"
    no_lic_lock.write_text(json.dumps(no_lic_doc), encoding="utf-8")
    with pytest.raises(ContractError, match="Anti-Autoresearch LICENSE"):
        verify_aris_lock(no_lic_lock, aris_dir, anti_autoresearch_root=aa_dir)

    assert aris_sha and aa_sha


def _init_repo_with_executables(repo_dir: Path, files: dict[str, str], executables: tuple[str, ...]) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    _git(repo_dir, "init")
    _git(repo_dir, "config", "user.email", "test@example.com")
    _git(repo_dir, "config", "user.name", "Test User")
    for rel, content in files.items():
        target = repo_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    for rel in executables:
        os.chmod(repo_dir / rel, 0o755)
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "initial fixture with executables")
    return _git(repo_dir, "rev-parse", "HEAD")


def test_bootstrap_preserves_exec_bit_and_clean_git_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    origin_aris = tmp_path / "origin_aris"
    origin_aa = tmp_path / "origin_aa"
    aris_files = {**_aris_files(), "tools/verify_paper_audits.sh": "#!/bin/sh\nexit 0\n"}
    aris_sha = _init_repo_with_executables(origin_aris, aris_files, ("tools/verify_paper_audits.sh",))
    aa_sha = _init_repo_with_executables(origin_aa, _aa_files(), ("tools/build_manifest.py",))
    lock_path = _make_lock_file(tmp_path / "aris.lock.json", aris_sha, aa_sha)
    cache_root = tmp_path / "xdg_cache"

    def _clone_from_origin(url: str, commit: str, staging_dir: Path) -> None:
        src = origin_aris if "aris.git" in url else origin_aa
        _git(tmp_path, "clone", "--no-checkout", str(src), str(staging_dir))
        _git(staging_dir, "checkout", "--detach", commit)

    monkeypatch.setattr(ab, "_fetch_repo_to_staging", _clone_from_origin)
    try:
        verified, report = ab.resolve_or_bootstrap_aris(
            ab.ArisBootstrapOptions(lock_path=lock_path, cache_root=cache_root, auto_install=True)
        )
        assert report.ready and report.aris_root is not None and report.anti_autoresearch_root is not None
        aris_exec = report.aris_root / "tools" / "verify_paper_audits.sh"
        aa_exec = report.anti_autoresearch_root / "tools" / "build_manifest.py"
        assert stat.S_IMODE(aris_exec.stat().st_mode) == 0o555
        assert stat.S_IMODE(aa_exec.stat().st_mode) == 0o555
        assert stat.S_IMODE((report.aris_root / "LICENSE").stat().st_mode) == 0o444
        assert _git(report.aris_root, "--no-optional-locks", "status", "--porcelain") == ""
        assert _git(report.anti_autoresearch_root, "--no-optional-locks", "status", "--porcelain") == ""
        assert verified.commit == aris_sha
        recheck = ab.check_aris_installation(
            ab.ArisBootstrapOptions(lock_path=lock_path, cache_root=cache_root, offline=True)
        )
        assert recheck.ready is True and recheck.issues == ()
    finally:
        ab._rmtree_readonly(cache_root)

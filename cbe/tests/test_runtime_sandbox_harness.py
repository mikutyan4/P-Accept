"""Tests for hardened sandbox harness and deterministic S6/S7/S8/S9/forensics runners."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from cbe.adapters.aris_wrapper import VerifiedArisCheckout
from cbe.contracts import ContractError, IsolationViolationError
from cbe.runtime.sandbox_harness import (
    run_isolated_python_harness,
    run_pinned_anti_autoresearch_forensics,
    run_s0_flight_harness,
    run_s7_observe_harness,
    run_s8_mdl_harness,
    run_s9_y_new_harness,
    scrub_sensitive_env,
    validate_untrusted_python_source,
)


def test_scrub_sensitive_env_removes_secrets_and_preserves_runtime_vars() -> None:
    raw = {
        "PATH": "/usr/bin:/bin",
        "LANG": "en_US.UTF-8",
        "LC_ALL": "C",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TMPDIR": "/tmp/ext",
        "PYTHONPYCACHEPREFIX": "/tmp/ext/pyc",
        "XDG_CACHE_HOME": "/tmp/ext/xdg",
        "OPENAI_API_KEY": "sk-secret",
        "CODEX_TOKEN": "tok-123",
        "AUTH_SECRET": "auth-xyz",
        "MY_PASSWORD": "pw",
        "AWS_CREDENTIAL_FILE": "/x",
        "SESSION_ID": "sess",
        "COOKIE_JAR": "cookie",
        "SAFE_CUSTOM_FLAG": "keep",
    }
    cleaned = scrub_sensitive_env(raw)
    for kept in ("PATH", "LANG", "LC_ALL", "PYTHONDONTWRITEBYTECODE", "TMPDIR", "PYTHONPYCACHEPREFIX", "XDG_CACHE_HOME", "SAFE_CUSTOM_FLAG"):
        assert cleaned[kept] == raw[kept]
    for stripped in ("OPENAI_API_KEY", "CODEX_TOKEN", "AUTH_SECRET", "MY_PASSWORD", "AWS_CREDENTIAL_FILE", "SESSION_ID", "COOKIE_JAR"):
        assert stripped not in cleaned


@pytest.mark.parametrize(
    "bad_source",
    [
        "import socket\n",
        "from urllib import request\n",
        "import subprocess\n",
        "import ctypes\n",
        "eval('1+1')\n",
        "exec('x=1')\n",
        "compile('1', 'a', 'eval')\n",
        "__import__('os')\n",
        "getattr(object, '__subclasses__')()\n",
        "x = ().__class__.__subclasses__\n",
        "import os\nos.system('id')\n",
        "import os as o\no.popen('ls')\n",
        "from os import spawnvp\n",
        "from os import *\n",
        "from builtins import eval\n",
        "import builtins as b\nb.eval('1')\n",
    ],
)
def test_validate_untrusted_python_source_blocks_dangerous_ast(bad_source: str) -> None:
    with pytest.raises(IsolationViolationError):
        validate_untrusted_python_source(bad_source)


def test_validate_untrusted_python_source_rejects_syntax_error_and_operator_leaks() -> None:
    with pytest.raises(ContractError):
        validate_untrusted_python_source("def broken(:\n")
    with pytest.raises(IsolationViolationError):
        validate_untrusted_python_source("def run(): return 'proposed operator T_foo'\n", forbid_operator_leaks=True)
    validate_untrusted_python_source("import math\ndef predict(s): return math.sin(s['x'])\n", forbid_operator_leaks=True)


def test_audit_hook_blocks_socket_subprocess_and_parent_secret_read(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    work_dir = run_dir / "work"
    run_dir.mkdir()
    secret_file = run_dir / "secret.txt"
    secret_file.write_text("top-secret", encoding="utf-8")

    with pytest.raises(IsolationViolationError, match="network"):
        run_isolated_python_harness(
            work_dir,
            "op-net",
            "import socket\ns = socket.socket()\ns.connect(('127.0.0.1', 80))\n",
        )

    with pytest.raises(IsolationViolationError, match="subprocess"):
        run_isolated_python_harness(
            work_dir,
            "op-sub",
            "import subprocess\nsubprocess.Popen(['echo', 'hi'])\n",
        )

    with pytest.raises(IsolationViolationError, match="sensitive path"):
        run_isolated_python_harness(
            work_dir,
            "op-read",
            f"with open({str(secret_file)!r}, 'r') as f:\n    f.read()\n",
        )


def test_audit_hook_blocks_importlib_ctypes_sqlite3_and_enclosing_run_state(tmp_path: Path) -> None:
    run_dir = tmp_path / "enclosing_run"
    work_dir = run_dir / "clusters" / "CL-001" / "probe" / "s6_work"
    run_dir.mkdir(parents=True)
    run_state_file = run_dir / "run_state.json"
    run_state_file.write_text('{"run_id": "secret"}', encoding="utf-8")

    with pytest.raises(IsolationViolationError, match="ctypes"):
        run_isolated_python_harness(
            work_dir,
            "op-ctypes",
            "import importlib\nimportlib.import_module('ctypes')\n",
        )

    with pytest.raises(IsolationViolationError, match="sqlite3"):
        run_isolated_python_harness(
            work_dir,
            "op-sqlite",
            "import sqlite3\nsqlite3.connect(':memory:')\n",
        )

    with pytest.raises(IsolationViolationError, match="sensitive path"):
        run_isolated_python_harness(
            work_dir,
            "op-runstate",
            f"with open({str(run_state_file)!r}, 'r') as f:\n    f.read()\n",
        )


def test_audit_hook_allows_work_dir_rw_and_stdlib_imports(tmp_path: Path) -> None:
    work_dir = tmp_path / "run" / "work"
    out = run_isolated_python_harness(
        work_dir,
        "op-ok",
        (
            "import json, math, statistics\n"
            "with open('local.txt', 'w', encoding='utf-8') as f:\n"
            "    f.write('hello')\n"
            "with open(_CBE_RESULT_PATH, 'w', encoding='utf-8') as f:\n"
            "    json.dump({'val': round(math.pi, 3), 'mean': statistics.fmean([1.0, 3.0])}, f)\n"
        ),
    )
    assert out["val"] == 3.142
    assert out["mean"] == 2.0
    assert len(out["artifact_sha256"]) == 64


def test_s0_flight_harness_passes_valid_and_rejects_mismatch_or_leak(tmp_path: Path) -> None:
    spec = {"baseline_target": 0.75, "repro_tolerance": 0.02, "wall_clock_cap_minutes": 5.0, "seed": 7}
    good_src = "def run_baseline(seed):\n    return {'observed_baseline': 0.76, 'changed_paths': [], 'changed_config_keys': []}\n"
    passed = run_s0_flight_harness(tmp_path / "s0_ok", good_src, spec, operation_id="s0-ok")
    assert passed["passed"] is True
    assert passed["reason"] == "flight_ok"
    assert passed["observed_baseline"] == 0.76
    assert passed["artifact_sha256"] == hashlib.sha256(Path(passed["artifact_path"]).read_bytes()).hexdigest()

    bad_src = "def run_baseline(seed):\n    return {'observed_baseline': 0.50}\n"
    failed = run_s0_flight_harness(tmp_path / "s0_bad", bad_src, spec, operation_id="s0-bad")
    assert failed["passed"] is False
    assert failed["reason"] == "baseline_repro_mismatch"

    leak_src = "# proposed operator m2m_lock\ndef run_baseline(seed):\n    return {'observed_baseline': 0.75}\n"
    with pytest.raises(IsolationViolationError):
        run_s0_flight_harness(tmp_path / "s0_leak", leak_src, spec, operation_id="s0-leak")


def test_s7_observe_harness_classifies_persistent_resolved_and_overlap(tmp_path: Path) -> None:
    persistent_src = """
def run_probe(seed, split):
    ids = [f"{split}-1", f"{split}-2", f"{split}-3"]
    return {
        "measured_effect": 0.12 if split == "primary" else 0.11,
        "sample_ids": ids,
        "hard_checks": {"seed_ok": True},
        "precision_checks": {"ci_ok": True},
        "compatible_hypotheses": ["H2"],
        "confounder_resolved": False,
        "clean_disconfirmation": False,
        "confounders_excluded": True,
        "h0_class": "none",
    }
"""
    persistent = run_s7_observe_harness(tmp_path / "s7_p", persistent_src, {"contract_delta": 0.10}, operation_id="s7-p")
    assert persistent["gate_b_state"] == "PERSISTENT"
    assert persistent["sub_delta_positive"] is False
    assert persistent["replication_passed"] is True
    assert persistent["replication_independent"] is True
    assert persistent["observe_sample_ids"] == ["primary-1", "primary-2", "primary-3", "replication-1", "replication-2", "replication-3"]
    assert persistent["artifact_sha256"] == hashlib.sha256(Path(persistent["artifact_path"]).read_bytes()).hexdigest()

    resolved_src = persistent_src.replace('"confounder_resolved": False', '"confounder_resolved": True')
    resolved = run_s7_observe_harness(tmp_path / "s7_r", resolved_src, {"contract_delta": 0.10}, operation_id="s7-r")
    assert resolved["gate_b_state"] == "RESOLVED"

    overlap_src = persistent_src.replace('ids = [f"{split}-1", f"{split}-2", f"{split}-3"]', 'ids = ["shared-1", "shared-2"]')
    overlap = run_s7_observe_harness(tmp_path / "s7_o", overlap_src, {"contract_delta": 0.10}, operation_id="s7-o")
    assert overlap["replication_independent"] is False
    assert overlap["gate_b_state"] == "AMBIGUOUS"


def test_s8_mdl_harness_compares_m0_m1_m2_on_holdout(tmp_path: Path) -> None:
    data_src = """
def load_split():
    holdout = [{"x": float(i), "y": 2.0 * i + 1.0, "sigma": 0.1} for i in range(40)]
    train = [{"x": float(i), "y": 2.0 * i + 1.0} for i in range(20)]
    return {"train": train, "holdout": holdout, "sample_ids": [f"h-{i}" for i in range(40)]}
"""
    predictors = {
        "M0": "K_PARAMS = 0\ndef predict(s):\n    return 0.0\n",
        "M1": "K_PARAMS = 1\ndef predict(s):\n    return s['x']\n",
        "M2": "K_PARAMS = 2\ndef predict(s):\n    return 2.0 * s['x'] + 1.0\n",
    }
    outcome = run_s8_mdl_harness(
        tmp_path / "s8",
        data_src,
        predictors,
        min_required_gain_bps=1.0,
        operation_id="s8-mdl",
    )
    assert outcome["passed"] is True
    assert outcome["selected_model_id"] == "M2"
    assert outcome["mdl_gain_bps"] > 1.0
    assert len(outcome["mdl_sample_ids"]) == 40
    assert outcome["artifact_sha256"] == hashlib.sha256(Path(outcome["artifact_path"]).read_bytes()).hexdigest()


def test_s9_y_new_harness_commits_before_exec_and_enforces_disjointness(tmp_path: Path) -> None:
    work_ok = tmp_path / "s9_ok"
    spec = {"m_star_region": [0.8, 1.2], "h1_region": [0.0, 0.2], "delta_new": 0.5, "gate15_h2_region": [0.0, 0.1]}
    good_src = """
def run_y_new(seed):
    return {
        "observations": [0.98, 1.00, 1.02, 0.99, 1.01, 1.00],
        "sample_ids": ["ynew-1", "ynew-2", "ynew-3", "ynew-4", "ynew-5", "ynew-6"],
    }
"""
    # Even though spec passes a bogus gate15_h2_region, the frozen argument must win.
    outcome = run_s9_y_new_harness(
        work_ok,
        good_src,
        spec,
        gate15_h2_region=(0.7, 1.3),
        prior_sample_ids=frozenset({"obs-1", "obs-2"}),
        operation_id="s9-ok",
    )
    commit_doc = json.loads((work_ok / "y_new_commit.json").read_text(encoding="utf-8"))
    assert commit_doc["gate15_h2_region"] == [0.7, 1.3]
    assert commit_doc["commit_sha256"] == outcome["commit_sha256"]
    assert outcome["passed"] is True
    assert outcome["track_a_subset_ok"] is True
    mean = 1.0
    std = math.sqrt((2 * 0.02**2 + 2 * 0.01**2) / 5.0)
    expected_hw = 1.96 * std / math.sqrt(6)
    assert outcome["ci95_low"] == pytest.approx(mean - expected_hw)
    assert outcome["ci95_high"] == pytest.approx(mean + expected_hw)

    # Confirm commit file is written BEFORE subprocess reads/fails.
    work_overlap = tmp_path / "s9_overlap"
    with pytest.raises(IsolationViolationError, match="overlap"):
        run_s9_y_new_harness(
            work_overlap,
            good_src,
            spec,
            gate15_h2_region=(0.7, 1.3),
            prior_sample_ids=frozenset({"ynew-3"}),
            operation_id="s9-overlap",
        )
    assert (work_overlap / "y_new_commit.json").is_file()


def test_run_pinned_anti_autoresearch_forensics_parses_json_and_nonzero_exit(tmp_path: Path) -> None:
    aa_root = tmp_path / "aa"
    aa_root.mkdir()
    manuscript_dir = tmp_path / "paper"
    manuscript_dir.mkdir()
    pdf_path = manuscript_dir / "main.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n")

    json_script = aa_root / "forensics_json.py"
    json_script.write_text(
        "import json, sys\nprint(json.dumps({'verdict': 'PASS', 'findings': [], 'checked': sys.argv[1]}))\n",
        encoding="utf-8",
    )
    verified_json = VerifiedArisCheckout(
        aris_root=tmp_path,
        commit="a" * 40,
        skill_sha256={},
        helper_sha256={},
        anti_autoresearch_commit="b" * 40,
        anti_autoresearch_root=aa_root,
        anti_autoresearch_script=json_script,
    )
    ok_res = run_pinned_anti_autoresearch_forensics(verified_json, manuscript_dir, pdf_path)
    assert ok_res["verdict"] == "PASS"
    assert ok_res["findings"] == []
    assert ok_res["anti_autoresearch_commit"] == "b" * 40
    assert ok_res["script"] == str(json_script.resolve())

    fail_script = aa_root / "forensics_fail.py"
    fail_script.write_text("import sys\nsys.stderr.write('numeric mismatch\\n')\nsys.exit(2)\n", encoding="utf-8")
    verified_fail = VerifiedArisCheckout(
        aris_root=tmp_path,
        commit="a" * 40,
        skill_sha256={},
        helper_sha256={},
        anti_autoresearch_commit="b" * 40,
        anti_autoresearch_root=aa_root,
        anti_autoresearch_script=fail_script,
    )
    fail_res = run_pinned_anti_autoresearch_forensics(verified_fail, manuscript_dir, pdf_path)
    assert fail_res["verdict"] == "FAIL"
    assert fail_res["findings"] == ["numeric mismatch"]
    assert fail_res["returncode"] == 2

"""Tests for offline backend auto-discovery and zero-leak host-subagent task bridging."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from p_accept.cli import main
from p_accept.evaluators import EXIT_SUBAGENT_PENDING, create_evaluator, resolve_evaluator_spec
from p_accept.evaluators.subagent import HostSubagentOfflineEvaluator


def _make_pdf(path: Path, text: str, n_pages: int = 6) -> Path:
    doc = pymupdf.open()
    for i in range(n_pages):
        pg = doc.new_page()
        pg.insert_text((72, 72), f"Page {i + 1} section {i + 1}\n{text} detail_{i}")
    doc.save(str(path))
    doc.close()
    return path


def test_resolve_evaluator_spec_priority_and_host_fallback(tmp_path: Path) -> None:
    # Explicit specs
    assert resolve_evaluator_spec("codex:gpt-6.3-astra")[0] == "codex:gpt-6.3-astra"
    assert resolve_evaluator_spec("host", env={})[0] == "host:subagent"
    assert resolve_evaluator_spec("host:auto", env={})[0] == "host:subagent"
    assert resolve_evaluator_spec("host:gemini-4-hydrogen")[0] == "host:gemini-4-hydrogen"

    # 1. Authenticated codex CLI wins over API keys / claude / ollama
    spec, reason = resolve_evaluator_spec(
        "auto",
        env={"GEMINI_API_KEY": "gkey", "OPENAI_API_KEY": "okey"},
        which_fn=lambda cmd: f"/usr/bin/{cmd}" if cmd in ("codex", "claude") else None,
        run_fn=lambda cmd, **kw: SimpleNamespace(returncode=0),
        ollama_probe_fn=lambda: "llama3.3:70b",
        home=tmp_path,
    )
    assert spec == "codex:gpt-6.2-sol"
    assert "Codex CLI" in reason

    # 2. Unauthenticated codex CLI skips cleanly to API keys (GEMINI -> OPENAI -> OPENROUTER -> DEEPSEEK)
    spec, reason = resolve_evaluator_spec(
        "auto",
        env={"GEMINI_API_KEY": "gkey", "OPENAI_API_KEY": "okey"},
        which_fn=lambda cmd: "/usr/bin/codex" if cmd == "codex" else None,
        run_fn=lambda cmd, **kw: SimpleNamespace(returncode=1),
        ollama_probe_fn=lambda: None,
        home=tmp_path,
    )
    assert spec == "gemini:gemini-2.5-pro"
    assert "GEMINI_API_KEY" in reason

    spec, _ = resolve_evaluator_spec(
        "auto",
        env={"OPENAI_API_KEY": "okey", "DEEPSEEK_API_KEY": "dkey"},
        which_fn=lambda cmd: None,
        ollama_probe_fn=lambda: None,
        home=tmp_path,
    )
    assert spec == "openai:gpt-4.1"

    # 3. Claude CLI when no codex/API keys
    spec, reason = resolve_evaluator_spec(
        "auto",
        env={},
        which_fn=lambda cmd: "/usr/bin/claude" if cmd == "claude" else None,
        run_fn=lambda cmd, **kw: SimpleNamespace(returncode=0),
        ollama_probe_fn=lambda: "llama3.3:70b",
        home=tmp_path,
    )
    assert spec == "claude:default"
    assert "Claude" in reason

    # 4. Ollama when running locally
    spec, reason = resolve_evaluator_spec(
        "auto",
        env={},
        which_fn=lambda cmd: None,
        ollama_probe_fn=lambda: "qwen2.5:32b",
        home=tmp_path,
    )
    assert spec == "ollama:qwen2.5:32b"
    assert "Ollama" in reason

    # 5. Seamless fallback to host:subagent when nothing is configured
    spec, reason = resolve_evaluator_spec(
        "auto",
        env={},
        which_fn=lambda cmd: None,
        ollama_probe_fn=lambda: None,
        home=tmp_path,
    )
    assert spec == "host:subagent"
    assert "host subagent" in reason.lower()

    assert isinstance(create_evaluator("host:gemini-4-hydrogen"), HostSubagentOfflineEvaluator)


def _unexpected_probe(*args, **kwargs):
    pytest.fail("Host sessions must not probe a different backend")


@pytest.mark.parametrize(("marker", "value"), [
    ("CLAUDECODE", "1"),
    ("CLAUDE_CODE", "1"),
    ("CLAUDE_CODE_SESSION_ID", "session-id"),
    ("CLAUDE_CODE_ENTRYPOINT", "cli"),
    ("GEMINI_CLI", "1"),
    ("ANTIGRAVITY_AGENT", "1"),
    ("ANTIGRAVITY_CONVERSATION_ID", "conversation-id"),
    ("ANTIGRAVITY_CLI_ALIAS", "agy"),
    ("CURSOR_AGENT", "1"),
    ("CURSOR_TRACE_ID", "trace-id"),
    ("CURSOR_EXTENSION_HOST_ROLE", "agent-exec"),
])
def test_auto_prefers_host_before_any_backend_probe(marker, value, tmp_path):
    env = {marker: value, "GEMINI_API_KEY": "configured", "P_ACCEPT_CODEX_MODEL": "gpt-6.3-astra"}
    spec, reason = resolve_evaluator_spec(
        "auto", env=env, which_fn=_unexpected_probe, run_fn=_unexpected_probe,
        ollama_probe_fn=_unexpected_probe, home=tmp_path,
    )
    assert spec == "host:subagent"
    assert marker in reason
    assert resolve_evaluator_spec("codex:gpt-6.2-sol", env=env)[0] == "codex:gpt-6.2-sol"


def test_false_markers_and_ordinary_terminals_preserve_codex_discovery():
    env = {
        "CLAUDECODE": "0", "GEMINI_CLI": "False", "CURSOR_AGENT": "off",
        "CURSOR_EXTENSION_HOST_ROLE": "extension-host", "TERM_PROGRAM": "vscode",
        "P_ACCEPT_HOST_MODEL": "  ", "P_ACCEPT_CODEX_MODEL": "gpt-6.3-astra",
    }
    spec, _ = resolve_evaluator_spec(
        "auto", env=env, which_fn=lambda cmd: "/usr/bin/codex",
        run_fn=lambda cmd, **kw: SimpleNamespace(returncode=0),
    )
    assert spec == "codex:gpt-6.3-astra"


def test_configured_host_model_wins_only_for_auto_and_host_aliases():
    env = {"P_ACCEPT_HOST_MODEL": " gemini-4-neon ", "OPENAI_API_KEY": "configured"}
    for requested in (None, "auto", "host", "subagent:auto"):
        assert resolve_evaluator_spec(requested, env=env, which_fn=_unexpected_probe)[0] == "host:gemini-4-neon"
    for explicit in ("host:opus", "gemini:gemini-2.5-pro", "codex:gpt-6.2-sol"):
        assert resolve_evaluator_spec(explicit, env=env)[0] == explicit


def _solve_subagent_task(task: dict) -> dict:
    stage = task["stage"]
    usr = task["user_prompt"]
    if stage in ("stage_a", "stage_a_v41"):
        is_cand = "SECRET_CAND_BODY_TOKEN" in usr
        if stage == "stage_a_v41":
            m_peer = re.search(r"(?:PeerStudy|OralStudy)(\d+)", usr)
            peer_idx = int(m_peer.group(1)) if m_peer else 9
            tag = "Breakthrough architecture" if is_cand else f"Incremental tweak {peer_idx:02d}"
            return {
                "research_area": "ML Systems",
                "paper_core_claim": f"{tag} kernel scheduler.",
                "routing_hypotheses": {
                    "is_benchmark_paper": False,
                    "contribution_type": "strict_novelty_ruler",
                    "evidence_paradigm": "empirical",
                    "compute_regime": "light_or_medium_compute",
                    "rationale": f"Core advance for {tag}.",
                    "overridable_with_evidence": True,
                },
                "prior_baseline_context": {
                    "prior_intuition": "Standard scheduler.",
                    "claimed_breakthrough_delta": tag,
                },
                "claims": [{"id": "C1", "statement": f"{tag} result.", "scope": "Benchmarks", "assumptions": ["Static batch"], "dependencies": [], "source_spans": ["Sec. 4"]}],
                "internal_counterfactual_comparisons": [{
                    "claim_id": "C1", "baseline_type": "strong_prior", "baseline_description": tag,
                    "matched_constraints": "Equal VRAM", "metric": "latency", "baseline_value": "10ms", "proposed_value": "4ms",
                    "net_delta_summary": tag,
                    "pareto_axes": {"quality_delta": "+0.2 pp", "latency_log_ratio": "2.5x faster", "compute_delta": "0%", "memory_delta": "0%", "robustness_delta": "0%", "voi_exclusion_note": "N/A"},
                    "source_spans": ["Table 1"],
                }],
                "assumption_perturbation_audit": {"applicable": True, "strictest_assumptions": ["Static batch"], "origin": "exogenous_reality", "relaxation_delta_vs_baseline": "Holds cleanly.", "boundary_scientific_value": "Real limit."},
                "causal_replacement_ablations": [{"claim_id": "C1", "target": "gate", "replacement_baseline": "none", "equivalent_budget_preserved": "yes", "observed_delta": "-5%", "status": "supported", "source_spans": ["Table 2"]}],
                "hype_and_scope_alignment": [{"claim_in_abstract": tag, "supported_scope": "Benchmarks", "gap_evidence": "None observed", "status": "supported"}],
                "technical_validity_audit": {"proof_and_logic_status": "Sound.", "baseline_fairness_status": "Fair.", "leakage_or_circularity_check": "None observed.", "compute_and_artifact_status": "Disclosed.", "evidence_gaps": []},
                "visibility": {"body_truncated": False, "appendix_available": False, "appendix_included": False},
            }
        return {
            "research_area": "ML Systems",
            "novelty_and_delta_audit": "Breakthrough architecture" if is_cand else "Incremental tweak",
            "methodology_and_soundness_audit": "Rigorous analysis",
            "full_evaluation_and_visual_audit": "Comprehensive benchmarks",
            "writing_and_presentation_audit": "Clear exposition",
            "fatal_flaw_severity": "none",
            "fatal_flaw_reason": "No major flaws",
            "champion_strength": "best_paper_caliber" if is_cand else "solid",
            "champion_reason": "Strong case",
            "key_strengths": ["Fast"],
            "key_weaknesses_and_gaps": ["Minor"],
        }
    if stage == "stage_b":
        blocks = re.findall(r"### \[(Paper_\d+)\](.*?)(?=### \[Paper_|\Z)", usr, flags=re.S)
        peers: list[tuple[int, str]] = []
        cand_id = None
        for aid, body in blocks:
            if "Breakthrough architecture" in body:
                cand_id = aid
            else:
                m_idx = re.search(r"Incremental tweak (\d+)", body)
                peers.append((int(m_idx.group(1)) if m_idx else 99, aid))
        others = [aid for _, aid in sorted(peers)]
        ranked = [*others[:3], cand_id, *others[3:]] if (cand_id and others) else ([cand_id] if cand_id else others)
        return {
            "ranking": ranked,
            "brief_rationales": {cand_id: "Strongest paper"} if cand_id else {},
        }
    if stage == "stage_c_prosecutor":
        return {"charges": []}
    if stage == "stage_c_defender":
        return {"resolutions": [], "routing_override": {"override": False, "new_contribution_type": None, "new_evidence_paradigm": None, "evidence_reason": "None"}}
    # stage_c
    cand_in_a = "SECRET_CAND_BODY_TOKEN" in usr.split("\n[Paper_B]\n", 1)[0]
    return {
        "value_comparison": "Candidate wins on value",
        "credibility_comparison": "Candidate wins on rigor",
        "routing_override_note": "None",
        "winner": "A" if cand_in_a else "B",
        "verdict_reason": "Candidate outperforms peer",
    }


def test_host_subagent_end_to_end_zero_leak_and_stage2(tmp_path: Path, monkeypatch) -> None:
    import p_accept.cli as cli_mod
    import p_accept.oral as oral_mod

    def resolve_in_host(spec):
        return resolve_evaluator_spec(
            spec, env={"P_ACCEPT_HOST_MODEL": "gemini-4-hydrogen"}, home=tmp_path,
            which_fn=_unexpected_probe, ollama_probe_fn=_unexpected_probe,
        )

    monkeypatch.setattr(cli_mod, "resolve_evaluator_spec", resolve_in_host)
    monkeypatch.setattr(oral_mod, "MIN_PEER_PAGES", 4, raising=False)

    cand_pdf = _make_pdf(
        tmp_path / "secret_cand_draft_filename.pdf",
        "Abstract\nSECRET_CAND_BODY_TOKEN sparse transformer attention quantization hardware SRAM compiler "
        "kernel latency throughput benchmark scaling.\n\n"
        "1 Introduction\nSECRET_CAND_BODY_TOKEN detailed experimental methodology and ablation study.",
        n_pages=6,
    )
    distinct_topics = [
        "kv-cache eviction token compression autoregressive generation",
        "fp8 matrix multiplication systolic array tensor core layout",
        "speculative decoding draft verification tree sampling",
        "mixture of experts token routing load balancing communication",
        "flashattention tiled softmax register pressure warp scheduling",
        "weight-only int4 activation-aware calibration group quantization",
        "structured 2:4 sparsity pruning fine-tuning recovery",
        "speculative prefetching dram bank conflict memory controller",
        "low-rank lora adapter serving multi-tenant batching",
        "continuous batching paged attention memory fragmentation",
    ]
    refs_dir = tmp_path / "secret_refs_folder"
    refs_dir.mkdir()
    oral_dir = tmp_path / "secret_oral_folder"
    oral_dir.mkdir()
    for i in range(10):
        extra = distinct_topics[i]
        _make_pdf(
            refs_dir / f"secret_ref_author_{i}.pdf",
            f"Abstract\nPeerStudy{i} transformer attention quantization {extra} evaluation results.\n\n"
            f"1 Introduction\nPeerStudy{i} experiments on {extra}.",
            n_pages=6,
        )
        _make_pdf(
            oral_dir / f"secret_oral_award_{i}.pdf",
            f"Abstract\nOralStudy{i} transformer attention quantization {extra} breakthrough analysis.\n\n"
            f"1 Introduction\nOralStudy{i} experiments on {extra}.",
            n_pages=6,
        )

    oral_prov = {
        f"secret_oral_award_{i}.pdf": {
            "paper_id": f"oral_{i}",
            "title": f"Oral Paper {i}",
            "tier": "award" if i < 3 else "oral",
            "venue": "ICLR",
            "year": 2025,
        }
        for i in range(10)
    }
    (oral_dir / "peer_provenance.json").write_text(json.dumps(oral_prov), encoding="utf-8")

    out_pdf = tmp_path / "out" / "report.pdf"
    subagent_dir = tmp_path / "subagent_stage"
    eval_argv = [
        "evaluate",
        "--candidate",
        str(cand_pdf),
        "--refs-dir",
        str(refs_dir),
        "--oral-refs-dir",
        str(oral_dir),
        "--venue",
        "ICLR",
        "--year",
        "2026",
        "--k",
        "10",
        "--permutations",
        "3",
        "--token-mode",
        "standard",
        "--subagent-dir",
        str(subagent_dir),
        "--no-cache",  # Also verifies CheckpointStore auto-bridge works even with --no-cache
        "--no-pdf",
        "--workers",
        "2",
        "--out",
        str(out_pdf),
    ]

    expected_waves = [
        ("stage_a_v41", 11),         # Stage 1 A (v4_1 default)
        ("stage_b", 18),             # Stage 1 B (all 3*6 merged into 1 wave since supports_kv_cache=False)
        ("stage_c_isolated_pd", 4),  # Stage 1 C1 Prosecutor
        ("stage_c_isolated_pd", 4),  # Stage 1 C2 Defender
        ("stage_c", 6),              # Stage 1 C3 Judge (3 anchors * 2)
        ("stage_c", 2),              # Stage 1 C3 Diagnostic triangle (2)
        ("stage_a_v41", 10),         # Stage 2 A (candidate dossier already cached from Stage 1!)
        ("stage_b", 18),             # Stage 2 B
        ("stage_c_isolated_pd", 3),  # Stage 2 C1 Prosecutor (candidate already cached from Stage 1)
        ("stage_c_isolated_pd", 3),  # Stage 2 C2 Defender (candidate already cached from Stage 1)
        ("stage_c", 6),              # Stage 2 C3 Judge
        ("stage_c", 2),              # Stage 2 C3 Diagnostic triangle
    ]

    tasks_path = subagent_dir / "tasks.json"
    responses_path = subagent_dir / "responses.json"
    for expected_stage, expected_count in expected_waves:
        rc = main(eval_argv)
        assert rc == EXIT_SUBAGENT_PENDING
        bundle_raw = tasks_path.read_text(encoding="utf-8")
        # Strict anti-leakage checks: original filenames/paths must NEVER leak into tasks.json
        assert "secret_cand_draft_filename" not in bundle_raw
        assert "secret_ref_author_" not in bundle_raw
        assert "secret_oral_award_" not in bundle_raw
        assert "secret_refs_folder" not in bundle_raw
        assert "secret_oral_folder" not in bundle_raw

        bundle = json.loads(bundle_raw)
        assert bundle["stage"] == expected_stage
        assert len(bundle["tasks"]) == expected_count
        rules_text = json.dumps(bundle.get("offline_rules", ""))
        assert "run_workflow" in rules_text
        assert "Semaphore" in rules_text
        if expected_stage == "stage_a_v41":
            for t in bundle["tasks"]:
                assert len(t["image_paths"]) >= 1
                assert Path(t["image_paths"][0]).exists()
                assert "item_" in t["image_paths"][0]

        responses = {t["cache_key"]: _solve_subagent_task(t) for t in bundle["tasks"]}
        responses_path.write_text(json.dumps(responses), encoding="utf-8")
        rc_sub = main(
            [
                "submit-subagent-results",
                "--tasks",
                str(tasks_path),
                "--responses",
                str(responses_path),
            ]
        )
        assert rc_sub == 0

    # Final run after all 6 waves completes with exit code 0!
    rc_final = main(eval_argv)
    assert rc_final == 0

    payload = json.loads(out_pdf.with_suffix(".json").read_text(encoding="utf-8"))
    assert payload["protocol_audit"]["offline_isolation_mode"] == "host_subagent"
    assert payload["protocol_audit"]["vision"] is True
    assert payload["ranking"]["model"] == "host-subagent:gemini-4-hydrogen"
    assert payload["oral_comparison"]["status"] == "scored"
    assert payload["oral_comparison"]["accepted_score"] > 0.50
    # Stage 2 applies the forward-year offset times STAGE2_RECENCY_MULTIPLIER (-0.45 * 1.75)
    assert payload["oral_comparison"]["recency_logit_offset"] == pytest.approx(-0.7875)
    assert payload["calibration"]["positioning"]["tier_key"] == "accept"

    md_text = out_pdf.with_suffix(".md").read_text(encoding="utf-8")
    assert "Host subagent isolated mode" in md_text


def _load_workflow_helpers():
    """Compile and load `.agents/skills/p-accept/scripts/host_subagent_workflow.py` helpers."""
    import ast

    wf_path = (
        Path(__file__).resolve().parents[1]
        / ".agents"
        / "skills"
        / "p-accept"
        / "scripts"
        / "host_subagent_workflow.py"
    )
    src = wf_path.read_text(encoding="utf-8")
    ast.parse(src)
    compile(src, str(wf_path), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    marker = "await _agi_workflow_main()"
    assert src.rstrip().endswith(marker)
    module_src = src[: src.rfind(marker)]
    ns: dict = {"__name__": "host_subagent_workflow_test", "__file__": str(wf_path)}
    exec(compile(module_src, str(wf_path), "exec"), ns)
    return wf_path, ns


def test_host_subagent_workflow_syntax_and_concurrency_clamp():
    wf_path, ns = _load_workflow_helpers()
    assert wf_path.is_file()
    clamp = ns["_clamp_concurrency"]
    assert clamp(None) == 3
    assert clamp(0) == 1
    assert clamp(-5) == 1
    assert clamp(3) == 3
    assert clamp(4) == 4
    assert clamp(99) == 4
    assert clamp("bad") == 3
    resolve_path = ns["_resolve_path"]
    base = wf_path.parent
    assert resolve_path("rel/tasks.json", base) == base / "rel/tasks.json"


def test_host_subagent_workflow_waves_semaphore_and_stage_a_retry(tmp_path):
    import asyncio
    import re
    import sys
    from p_accept.dossier import _V3_REQUIRED_STR_FIELDS
    from p_accept.evaluators.subagent import _validate_subagent_payload

    wf_path, ns = _load_workflow_helpers()
    run_pipeline = ns["run_host_subagent_pipeline"]
    extract_obj = ns["_extract_balanced_json_object"]
    validate_disk_fn = ns["_validate_disk_task_json"]

    sub_dir = tmp_path / ".p_accept_subagent"
    sub_dir.mkdir(parents=True)
    tasks_path = sub_dir / "tasks.json"

    def _valid_stage_a_payload(pid: str) -> dict:
        base = {k: f"stub_{k}_{pid}" for k in _V3_REQUIRED_STR_FIELDS}
        base.update(
            {
                "paper_id": pid,
                "title": f"Title {pid}",
                "venue": "ICLR 2027",
                "fatal_flaw_severity": "minor",
                "champion_strength": "strong_champion",
                "key_strengths": ["Strong ablations", "Clear math"],
                "key_weaknesses_and_gaps": ["Limited OOD stress test"],
            }
        )
        return base

    # Exercise real subprocess-backed disk validator directly on valid vs truncated JSON.
    repo_root = Path(__file__).resolve().parents[1]
    direct_task = {
        "task_id": "t_direct",
        "cache_key": "direct_ck",
        "stage": "stage_a",
        "record_template": {"paper_id": "item_0", "prompt_version": "v3_full_veto"},
    }
    direct_file = tmp_path / "direct_stage_a.json"
    direct_file.write_text('{"paper_id": "item_0", "title": "cut_off', encoding="utf-8")
    with pytest.raises(ValueError):
        asyncio.run(
            validate_disk_fn(
                direct_file,
                direct_task,
                python_exe=Path(sys.executable),
                repo_root=repo_root,
            )
        )
    # Syntactically valid JSON with missing Stage A fields must also fail subprocess validation cleanly.
    direct_file.write_text('{"paper_id": "item_0"}', encoding="utf-8")
    with pytest.raises(ValueError, match="ValueError: Stage A dossier"):
        asyncio.run(
            validate_disk_fn(
                direct_file,
                direct_task,
                python_exe=Path(sys.executable),
                repo_root=repo_root,
            )
        )
    direct_file.write_text(json.dumps(_valid_stage_a_payload("item_0")), encoding="utf-8")
    direct_ok = asyncio.run(
        validate_disk_fn(
            direct_file,
            direct_task,
            python_exe=Path(sys.executable),
            repo_root=repo_root,
        )
    )
    assert direct_ok["paper_id"] == "item_0"

    wave_specs = [
        ("stage_a", 4),
        ("stage_b", 4),
        ("stage_c_prosecutor", 2),
        ("stage_c_defender", 2),
        ("stage_c", 2),
    ]
    wave_cursor = {"idx": 0, "committed": []}
    in_flight = {"cur": 0, "peak": 0}
    attempts: dict[str, int] = {}

    async def fake_cli_runner(cmd, cwd, repo_root):
        if "submit-subagent-results" in cmd:
            resp_path = Path(cmd[cmd.index("--responses") + 1])
            committed = json.loads(resp_path.read_text(encoding="utf-8"))
            wave_cursor["committed"].append((wave_specs[wave_cursor["idx"]][0], committed))
            wave_cursor["idx"] += 1
            return 0, "Committed.", ""

        if wave_cursor["idx"] >= len(wave_specs):
            return 0, "Finalized report.", ""

        stage, count = wave_specs[wave_cursor["idx"]]
        tasks = []
        for idx in range(count):
            ck = f"{stage}_ck_{idx}"
            if stage == "stage_a":
                tpl = {"paper_id": f"item_{idx}", "prompt_version": "v3_full_veto"}
            else:
                tpl = {"stage": stage, "idx": idx}
            tasks.append(
                {
                    "task_id": f"t_{idx}",
                    "cache_key": ck,
                    "stage": stage,
                    "system_prompt": f"Sys {stage}",
                    "user_prompt": f"User {stage} {idx}",
                    "record_template": tpl,
                }
            )
        tasks_path.write_text(json.dumps({"stage": stage, "tasks": tasks}), encoding="utf-8")
        stdout = f"Exported {count} isolated blind task(s) to:\n  {tasks_path}\n"
        return 3, stdout, ""

    async def fake_agent_fn(prompt, *, schema, role, type_name, model):
        assert type_name == "self"
        in_flight["cur"] += 1
        in_flight["peak"] = max(in_flight["peak"], in_flight["cur"])
        try:
            await asyncio.sleep(0.01)
            m_out = re.search(r"directly to `([^`]+)` using `write_file`", prompt)
            assert m_out is not None
            out_path = Path(m_out.group(1))
            key = out_path.stem
            attempts[key] = attempts.get(key, 0) + 1
            if key == "stage_a_ck_0" and attempts[key] == 1:
                # Truncated Stage A JSON must fail validation and trigger cleanup + retry.
                out_path.write_text('{"paper_id": "item_0", "title": "truncated', encoding="utf-8")
            elif key.startswith("stage_a_"):
                assert not out_path.exists()
                idx_str = key.rsplit("_", 1)[-1]
                out_path.write_text(
                    json.dumps(_valid_stage_a_payload(f"item_{idx_str}"), indent=2),
                    encoding="utf-8",
                )
            elif key.startswith("stage_b_"):
                out_path.write_text(
                    json.dumps({"ranking": [{"paper_id": "item_0", "rank": 1}]}),
                    encoding="utf-8",
                )
            elif key.startswith("stage_c_prosecutor_"):
                out_path.write_text(json.dumps({"charges": []}), encoding="utf-8")
            elif key.startswith("stage_c_defender_"):
                out_path.write_text(json.dumps({"resolutions": []}), encoding="utf-8")
            else:
                out_path.write_text(
                    json.dumps(
                        {
                            "winner": "A",
                            "margin_A_minus_B": 2,
                            "verdict_reason": f"Decisive {role}",
                        }
                    ),
                    encoding="utf-8",
                )
            return {"status": "ok", "output_path": str(out_path)}
        finally:
            in_flight["cur"] -= 1

    async def fake_disk_validator(out_path: Path, task: dict):
        parsed = extract_obj(out_path.read_text(encoding="utf-8"))
        _validate_subagent_payload(task, parsed)
        return parsed

    res = asyncio.run(
        run_pipeline(
            {
                "evaluate_args": [
                    "evaluate",
                    "--candidate",
                    "cand.pdf",
                    "--out",
                    str(tmp_path / "out.pdf"),
                    "--subagent-dir",
                    str(sub_dir),
                ],
                "concurrency": 99,  # Must be clamped to <= 4
            },
            agent_fn=fake_agent_fn,
            phase_fn=lambda _label: None,
            log_fn=lambda _msg: None,
            workspaces=(str(tmp_path),),
            cli_runner=fake_cli_runner,
            disk_validator=fake_disk_validator,
        )
    )
    assert res["status"] == "completed"
    assert len(res["waves"]) == 5
    assert [w["stage"] for w in res["waves"]] == [s for s, _ in wave_specs]
    assert in_flight["peak"] <= 4
    assert attempts["stage_a_ck_0"] == 2
    assert len(wave_cursor["committed"]) == 5


def test_host_subagent_workflow_halts_on_rc2_and_quota_429(tmp_path):
    import asyncio

    _, ns = _load_workflow_helpers()
    run_pipeline = ns["run_host_subagent_pipeline"]

    async def rc2_cli(_cmd, _cwd, _repo_root):
        return 2, "", "Sanity gate failed"

    dispatched = {"count": 0}

    async def never_agent(*_args, **_kwargs):
        dispatched["count"] += 1
        return {}

    with pytest.raises(RuntimeError, match="exit 2"):
        asyncio.run(
            run_pipeline(
                {"evaluate_args": ["--candidate", "a.pdf", "--out", str(tmp_path / "o.pdf")]},
                agent_fn=never_agent,
                phase_fn=lambda _: None,
                log_fn=lambda _: None,
                workspaces=(str(tmp_path),),
                cli_runner=rc2_cli,
            )
        )
    assert dispatched["count"] == 0

    sub_dir = tmp_path / ".p_accept_subagent"
    sub_dir.mkdir(parents=True)
    tasks_path = sub_dir / "tasks.json"
    tasks = [
        {
            "task_id": f"t_{i}",
            "cache_key": f"ck_{i}",
            "stage": "stage_b",
            "system_prompt": "sys",
            "user_prompt": "usr",
            "record_template": {},
        }
        for i in range(6)
    ]
    tasks_path.write_text(json.dumps({"stage": "stage_b", "tasks": tasks}), encoding="utf-8")

    async def rc3_cli(_cmd, _cwd, _repo_root):
        return 3, f"Exported 6 isolated blind task(s) to:\n  {tasks_path}\n", ""

    quota_calls = {"count": 0}

    async def quota_agent(*_args, **_kwargs):
        quota_calls["count"] += 1
        await asyncio.sleep(0.01)
        raise RuntimeError("429 RESOURCE_EXHAUSTED: rate limit exceeded")

    with pytest.raises(RuntimeError, match="Quota/rate limit"):
        asyncio.run(
            run_pipeline(
                {
                    "evaluate_args": ["--candidate", "a.pdf", "--out", str(tmp_path / "o.pdf"), "--subagent-dir", str(sub_dir)],
                    "concurrency": 2,
                },
                agent_fn=quota_agent,
                phase_fn=lambda _: None,
                log_fn=lambda _: None,
                workspaces=(str(tmp_path),),
                cli_runner=rc3_cli,
            )
        )
    assert quota_calls["count"] <= 3


def test_validate_stage_a_payload_and_routing_guidance():
    from p_accept.evaluators.subagent import _validate_subagent_payload

    with pytest.raises(ValueError):
        _validate_subagent_payload(
            {"stage": "stage_a", "record_template": {"prompt_version": "v3_full_veto"}},
            {},
        )
    with pytest.raises(ValueError):
        _validate_subagent_payload(
            {"stage": "stage_a", "record_template": {"prompt_version": "v3_full_veto"}},
            {"paper_id": "item_0", "title": "Only partial"},
        )
    # Without prompt_version in record_template, legacy stage_a unit mocks remain compatible.
    _validate_subagent_payload({"stage": "stage_a", "record_template": {}}, {"ok": True})

    repo_root = Path(__file__).resolve().parents[1]
    skill_md = (repo_root / ".agents" / "skills" / "p-accept" / "SKILL.md").read_text(encoding="utf-8")
    assert "run_workflow" in skill_md
    assert "host_subagent_workflow.py" in skill_md
    assert "Semaphore(3~4)" in skill_md
    assert "/compact" in skill_md


def test_host_subagent_workflow_resolves_windows_venv_python(tmp_path):
    _, ns = _load_workflow_helpers()
    resolve_runner = ns["_resolve_runner"]
    win_py = tmp_path / ".venv" / "Scripts" / "python.exe"
    win_py.parent.mkdir(parents=True)
    win_py.write_text("", encoding="utf-8")
    prefix, py_exe = resolve_runner(tmp_path)
    assert prefix == [str(win_py), "-m", "p_accept.cli"]
    assert py_exe == win_py


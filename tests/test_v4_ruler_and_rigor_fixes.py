"""Regression and end-to-end tests for scoreless v4_ruler pipeline and formal proof fixes."""

from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pymupdf
import pytest
from scipy import stats

from p_accept import cli as cli_mod
from p_accept.calibration import (
    FEATURE_COLUMNS_V2,
    MinMarginalScreener,
    MonotoneBordaCalibrator,
    PW_WINRATE_COLUMNS,
    PriorAdjustedCalibrator,
    ProvenanceUnlearningDAG,
    RANK5_FEATURE_COLUMNS,
    oracle_merit_probability,
)
from p_accept.dossier import TechnicalDossier, extract_dossier, validate_dossier_payload
from p_accept.evaluators.base import BaseOfflineEvaluator, CheckpointStore, EvalResponse
from p_accept.evaluators.subagent import EXIT_SUBAGENT_PENDING, submit_subagent_results
from p_accept.pdf_report import _render_hex_profile_svg, build_report_html
from p_accept.ranking import (
    DIMENSIONS_V2,
    _sanitize_ranking_list,
    exact_hypergeometric_ci,
    run_comparative_ranking,
    run_direct_pairwise_verification,
)
from p_accept.report import format_report_markdown
from p_accept.resources import bundled_path
from p_accept.rubric import RULER_PROMPT_FILENAMES, RULER_PROMPT_VERSION, load_ruler_prompt_text
from p_accept.sanity import _tier_permutation_pvalues


def _sample_ruler_stage_a_payload(
    *,
    paper_tag: str = "CAND",
    contribution_type: str = "strict_novelty_ruler",
    is_benchmark: bool = False,
    paradigm: str = "empirical",
    compute: str = "light_or_medium_compute",
    flaw_sev: str = "minor",
    champ_str: str = "strong_champion",
) -> dict:
    return {
        "research_area": f"neural systems ({paper_tag})",
        "paper_core_claim": f"{paper_tag} resolves an external bandwidth bottleneck via causal gating.",
        "routing": {
            "is_benchmark_paper": is_benchmark,
            "contribution_type": contribution_type,
            "evidence_paradigm": paradigm,
            "compute_regime": compute,
            "routing_rationale": "Locked pre-comparison route from primary contributions.",
        },
        "epistemic_audit": {
            "q1_exogenous_vs_artificial": "Exogenously imposed hardware latency limit.",
            "q2_causal_vs_accounting": "Alters forward inference execution rather than static tabulation.",
            "q3_coupling_vs_stacking": "Couples routing and cache eviction tightly.",
            "q4_stress_vs_sandbox": "Tested under adversarial long-context shifts; candid ceiling disclosed.",
        },
        "novelty_audit": f"{paper_tag} challenges prior assumptions with coupled gating.",
        "methodology_audit": "Formal complexity bounds and hard invariant checks hold.",
        "experiments_audit": "Matched-budget SOTA baselines with controlled w/o ablations.",
        "clarity_and_reproducibility": {
            "exposition_and_specs": "Clean pseudocode and exact hyperparameters provided.",
            "artifact_availability": "public_repo",
        },
        "key_strengths": [f"{paper_tag} wins matched latency-accuracy Pareto frontier."],
        "key_weaknesses_and_gaps": ["Limited to single GPU interconnect topology."],
        "veto_audit": {
            "active_traps": ["none"],
            "fatal_flaw_severity": flaw_sev,
            "fatal_flaw_reason": "Fatal leakage flaw." if flaw_sev == "fatal" else "Only minor topology limit.",
            "champion_strength": champ_str,
            "champion_reason": "Clear champion case." if champ_str != "none" else "Weak case.",
        },
    }


def _make_pdf(path: Path, body: str, n_pages: int = 6) -> Path:
    doc = pymupdf.open()
    for i in range(n_pages):
        page = doc.new_page()
        page_text = (
            body
            if i == 0
            else f"{i + 1} Section {i + 1}\nAnalysis block {i + 1} extending: {body.splitlines()[1] if len(body.splitlines()) > 1 else body}"
        )
        wrapped = "\n".join(
            f"{line}"
            for para in page_text.splitlines()
            for line in (textwrap.wrap(para, width=65) if para.strip() else [""])
        )
        # Keep per-page line endings distinct so running-header dedup never strips content
        if i > 0:
            wrapped = "\n".join(f"{ln} [p{i + 1}]" if ln else "" for ln in wrapped.splitlines())
        page.insert_text((72, 72), f"Page {i + 1}\n{wrapped}")
    doc.save(str(path))
    doc.close()
    return path


def _setup_10_peer_dir(root: Path, topics: list[str], markers: list[str]) -> tuple[Path, Path]:
    refs_dir = root / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    prov: dict[str, dict] = {}
    cand_pdf = _make_pdf(
        root / "cand.pdf",
        "Abstract\nCAND_SPARSITY_TOK coupled attention pruning kernel latency throughput transformer inference "
        "quantization scheduling memory routing flashattention calibration perplexity sparsity hbm serving.\n\n"
        "1 Introduction\nCAND_SPARSITY_TOK coupled gating benchmarks and theoretical proof for transformer inference.",
    )
    vocab_bank = [
        "kv cache eviction compression transformer inference scheduling",
        "fp8 systolic array quantization matrix multiplication hardware",
        "speculative decoding draft verification language model acceptance",
        "mixture of experts routing load balancing alltoall dispatch",
        "flashattention tiled softmax kernel sram coalescing",
        "int4 weight calibration perplexity recovery outlier channel",
        "structured block sparsity pruning gradient checkpointing",
        "memory controller prefetching hbm bandwidth saturation",
        "lora adapter serving batched heterogeneous request queues",
        "paged attention dynamic slab allocation fragmentation overhead",
    ]
    for idx, (top, tok) in enumerate(zip(topics, markers)):
        fname = f"peer_{idx:02d}.pdf"
        _make_pdf(
            refs_dir / fname,
            f"Abstract\n{tok} neural sparse attention quantization {vocab_bank[idx % len(vocab_bank)]} {top}.\n\n"
            f"1 Introduction\n{tok} evaluation on {vocab_bank[idx % len(vocab_bank)]}.",
        )
        prov[fname] = {
            "paper_id": f"peer_{idx:02d}",
            "title": f"Peer Paper {idx:02d}: {vocab_bank[idx % len(vocab_bank)]}",
            "tier": "oral" if idx < 2 else "poster",
            "provenance": "official_proceedings",
        }
    (refs_dir / "peer_provenance.json").write_text(json.dumps(prov), encoding="utf-8")
    return cand_pdf, refs_dir


def test_v4_ruler_prompts_and_calibrators_are_bundled_and_scoreless() -> None:
    for key, fname in RULER_PROMPT_FILENAMES.items():
        assert bundled_path("prompts", fname).is_file(), f"Missing {fname}"
        txt = load_ruler_prompt_text(key)
        assert txt.strip()
        assert "margin_A_minus_B" not in txt
        assert "relative_scores" not in txt
        assert "0-10" not in txt and "1-10" not in txt and "-3..+3" not in txt
    assert '"total_score"' not in load_ruler_prompt_text("ruler_stage_a_user")
    assert '"positioning_verdict"' not in load_ruler_prompt_text("ruler_stage_a_user")

    lw = PriorAdjustedCalibrator.load(bundled_path("configs", "calibration_weights_v4_ruler_lw.json"))
    pw = PriorAdjustedCalibrator.load(bundled_path("configs", "calibration_weights_v4_ruler_pw.json"))
    assert tuple(lw.feature_names) == FEATURE_COLUMNS_V2
    for fname, weight in zip(lw.feature_names, lw.weights):
        if fname in RANK5_FEATURE_COLUMNS:
            assert weight > 0.0
        else:
            assert weight == 0.0
    assert tuple(pw.feature_names) == PW_WINRATE_COLUMNS
    assert pw.weights[0] > 0.0


def test_v4_ruler_stage_a_schema_isolation_and_cache_validation(tmp_path: Path) -> None:
    # 1. Valid routes + rejection of numeric leakage / broken benchmark lock
    theory = _sample_ruler_stage_a_payload(
        paper_tag="THEORY",
        contribution_type="analytical_diagnostic_route",
        paradigm="pure_theory",
        compute="not_applicable",
        flaw_sev="fatal",
        champ_str="best_paper_caliber",
    )
    validated = validate_dossier_payload(theory, prompt_version=RULER_PROMPT_VERSION)
    assert validated["routing"]["compute_regime"] == "not_applicable"

    bad_num = {**theory, "total_score": 9}
    with pytest.raises(ValueError, match="scoreless"):
        validate_dossier_payload(bad_num, prompt_version=RULER_PROMPT_VERSION)

    bad_bench = _sample_ruler_stage_a_payload(contribution_type="fallback_default", is_benchmark=False)
    with pytest.raises(ValueError, match="fallback_default"):
        validate_dossier_payload(bad_bench, prompt_version=RULER_PROMPT_VERSION)

    # 2. Strict allowlist in TechnicalDossier.render_for_comparison: ZERO flaw severity / champion / scores
    ckpt = CheckpointStore(tmp_path / "cache.jsonl")
    calls = 0

    class _MockStageA(BaseOfflineEvaluator):
        provider, model = "mock", "gpt-6.3-astra"

        def complete_json(self, system_prompt, user_prompt, **kwargs):
            nonlocal calls
            calls += 1
            return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed=dict(theory))

    ev = _MockStageA()
    td = extract_dossier("cand_t", "# [Paper_01]\n\nTheorem body.", ev, checkpoint=ckpt, prompt_version=RULER_PROMPT_VERSION)
    assert calls == 1
    rendered = td.render_for_comparison("Paper_01")
    assert "Locked Tags:" in rendered
    assert "analytical_diagnostic_route" in rendered
    assert "pure_theory" in rendered
    assert "best_paper_caliber" not in rendered
    assert "fatal" not in rendered.lower()
    assert "Fatal leakage flaw." not in rendered

    # 3. Corrupted cached v4_ruler dossier & Stage A raw payload are invalidated and re-extracted
    for record in ckpt._cache.values():
        if "dossier" in record:
            record["dossier"] = {"prompt_version": RULER_PROMPT_VERSION, "research_area": "corrupted"}
        if "ruler" in record:
            record["ruler"] = {"research_area": "corrupted"}
    td_re = extract_dossier("cand_t", "# [Paper_01]\n\nTheorem body.", ev, checkpoint=ckpt, prompt_version=RULER_PROMPT_VERSION)
    assert calls == 2
    assert td_re.dossier["paper_core_claim"] == theory["paper_core_claim"]


def test_stage_b_sanitize_strictness_and_binary_stage_c_tie_and_ci(tmp_path: Path) -> None:
    # _sanitize_ranking_list must reject duplicate/garbage extras even when all expected IDs appear
    with pytest.raises(ValueError):
        _sanitize_ranking_list(["Paper_01", "Paper_02", "Paper_02", "garbage"], ["Paper_01", "Paper_02"], strict=True)

    # exact_hypergeometric_ci must reject invalid non-{0, 0.5, 1} values instead of rounding
    with pytest.raises(ValueError, match="Expected outcome"):
        exact_hypergeometric_ci([0.25, 1.0], k_refs=10)

    # Scoreless Stage B + binary Stage C with locked routing tags + zeroed TIE cand_margin
    ckpt = CheckpointStore(tmp_path / "pw_cache.jsonl")
    seen_stage_b_prompts: list[str] = []
    seen_stage_c_prompts: list[str] = []

    class _ScorelessStageBCEval(BaseOfflineEvaluator):
        provider, model = "mock", "gpt-6.2-sol"

        def complete_json(self, system_prompt, user_prompt, **kwargs):
            if "head-to-head comparative adjudication" in user_prompt or "[Paper_A]" in user_prompt:
                seen_stage_c_prompts.append(user_prompt)
                # Anchor bias: always pick A on BIAS peer -> must become exact TIE (0.0 cand_margin)
                if "ANCHOR_BIAS" in user_prompt:
                    return EvalResponse(
                        model=self.model, provider=self.provider, raw_text="{}",
                        parsed={
                            "advocate_A": "Adv A", "advocate_B": "Adv B",
                            "skeptic_A": "Skep A", "skeptic_B": "Skep B",
                            "winner": "A", "verdict_reason": "Position-biased slot A win.",
                        },
                    )
                cand_is_a = user_prompt.index("CAND_BODY") < user_prompt.index("ANCHOR_WEAK")
                return EvalResponse(
                    model=self.model, provider=self.provider, raw_text="{}",
                    parsed={
                        "advocate_A": "Adv A", "advocate_B": "Adv B",
                        "skeptic_A": "Skep A", "skeptic_B": "Skep B",
                        "winner": "A" if cand_is_a else "B",
                        "verdict_reason": "Cand overcomes bottleneck head-to-head.",
                    },
                )
            seen_stage_b_prompts.append(user_prompt)
            ids = ["Paper_01", "Paper_02"]
            # Candidate dossier carries CAND marker
            cand_first = "CAND" in user_prompt.split("[Paper_01]")[1].split("[Paper_02]")[0]
            order = ids if cand_first else list(reversed(ids))
            if "OVERALL MERIT" in user_prompt:
                return EvalResponse(
                    model=self.model, provider=self.provider, raw_text="{}",
                    parsed={"ranking": order, "brief_rationales": {order[0]: "Clearly stronger."}},
                )
            return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed={"ranking": order})

    from p_accept.rubric import ruler_to_dossier, validate_ruler_stage_a_payload

    ev = _ScorelessStageBCEval()
    dos_c = TechnicalDossier("cand", "m1", ruler_to_dossier(validate_ruler_stage_a_payload(_sample_ruler_stage_a_payload(paper_tag="CAND"))))
    dos_r = TechnicalDossier("ref1", "m1", ruler_to_dossier(validate_ruler_stage_a_payload(_sample_ruler_stage_a_payload(paper_tag="REF1"))))

    rk = run_comparative_ranking(dos_c, [dos_r], ev, n_permutations=2, seed=42, checkpoint=ckpt, prompt_version=RULER_PROMPT_VERSION)
    assert rk.has_rel_scores is False
    assert rk.rel_score_z == 0.0
    assert rk.champion_delta == 0.0 and rk.veto_delta == 0.0
    assert len(rk.per_perm_borda_means) == 2 and all(v == 1.0 for v in rk.per_perm_borda_means)
    assert seen_stage_b_prompts and all("relative_scores" not in p for p in seen_stage_b_prompts)

    pw = run_direct_pairwise_verification(
        "cand",
        "# [Paper_01]\n\nCAND_BODY evidence",
        [("ref_weak", "# [Paper_02]\n\nANCHOR_WEAK text"), ("ref_bias", "# [Paper_03]\n\nANCHOR_BIAS text")],
        ev,
        checkpoint=ckpt,
        prompt_version="v6_pw_ruler",
        binary_only=True,
        locked_meta_map={"cand": dos_c.locked_routing_header(), "ref_weak": dos_r.locked_routing_header()},
    )
    assert pw.has_margin_scale is False
    assert pw.pw_margin_mean == 0.0
    assert pw.pw_win_rate == pytest.approx(0.75)  # (1.0 + 0.5) / 2
    assert pw.anchor_details[1]["outcome"] == "TIE"
    assert pw.anchor_details[1]["cand_margin"] == 0.0
    assert any("Locked Tags: Route=strict_novelty_ruler" in p for p in seen_stage_c_prompts)


def test_end_to_end_cli_v4_ruler_stage_b_c_decoupling_and_host_subagent(tmp_path: Path, monkeypatch) -> None:
    topics = [f"topic_{i}" for i in range(10)]
    markers = [f"PEER_TOK_{i:02d}" for i in range(10)]
    cand_pdf, refs_dir = _setup_10_peer_dir(tmp_path, topics, markers)

    def _v41_stage_a(tag: str) -> dict:
        return {
            "research_area": f"neural systems ({tag})",
            "paper_core_claim": f"{tag} solves bandwidth bottlenecks cleanly.",
            "routing_hypotheses": {
                "is_benchmark_paper": False,
                "contribution_type": "strict_novelty_ruler",
                "evidence_paradigm": "empirical",
                "compute_regime": "light_or_medium_compute",
                "rationale": f"Verified route for {tag}.",
                "overridable_with_evidence": True,
            },
            "prior_baseline_context": {
                "prior_intuition": "Static eviction prior.",
                "claimed_breakthrough_delta": f"{tag} cuts tail latency by 2.1x.",
            },
            "claims": [{"id": "C1", "statement": f"{tag} reduces stalls.", "scope": "Long context", "assumptions": ["Bounded batch"], "dependencies": [], "source_spans": ["Sec. 4"]}],
            "internal_counterfactual_comparisons": [{
                "claim_id": "C1", "baseline_type": "strong_prior", "baseline_description": f"Prior ({tag})",
                "matched_constraints": "Equal VRAM", "metric": "latency", "baseline_value": "10ms", "proposed_value": "4.8ms",
                "net_delta_summary": f"2.1x faster ({tag})",
                "pareto_axes": {"quality_delta": "+0.1 pp", "latency_log_ratio": "2.1x faster", "compute_delta": "0%", "memory_delta": "0%", "robustness_delta": "0%", "voi_exclusion_note": "N/A"},
                "source_spans": ["Table 1"],
            }],
            "assumption_perturbation_audit": {"applicable": True, "strictest_assumptions": ["Bounded batch"], "origin": "exogenous_reality", "relaxation_delta_vs_baseline": "Holds cleanly.", "boundary_scientific_value": "Real boundary."},
            "causal_replacement_ablations": [{"claim_id": "C1", "target": "gate", "replacement_baseline": "none", "equivalent_budget_preserved": "yes", "observed_delta": "-10%", "status": "supported", "source_spans": ["Table 2"]}],
            "hype_and_scope_alignment": [{"claim_in_abstract": f"{tag} speedup", "supported_scope": "Long context", "gap_evidence": "None observed", "status": "supported"}],
            "technical_validity_audit": {"proof_and_logic_status": "Sound.", "baseline_fairness_status": "Fair.", "leakage_or_circularity_check": "None observed.", "compute_and_artifact_status": "Disclosed.", "evidence_gaps": []},
            "visibility": {"body_truncated": False, "appendix_available": False, "appendix_included": False},
        }

    # 0) CLI evaluate rejects legacy --prompt-version v4_ruler
    parser = cli_mod.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["evaluate", "--candidate", str(cand_pdf), "--venue", "ICLR", "--prompt-version", "v4_ruler"])
    assert cli_mod.cmd_evaluate(SimpleNamespace(pipeline="v2", prompt_version="v4_ruler")) == 2

    # 1) Host-subagent 3-wave test under default active v4_1 CLI
    sub_dir = tmp_path / "sub_waves"
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    out_sub = tmp_path / "sub_out.md"
    sub_argv = [
        "evaluate",
        "--candidate", str(cand_pdf),
        "--refs-dir", str(refs_dir),
        "--no-oral",
        "--venue", "ICLR",
        "--year", "2026",
        "--ref-year", "2025",
        "--k", "10",
        "--permutations", "3",
        "--token-mode", "standard",
        "--model", "host:subagent",
        "--subagent-dir", str(sub_dir),
        "--no-pdf",
        "--out", str(out_sub),
    ]
    assert cli_mod.cmd_evaluate(parser.parse_args(sub_argv)) == EXIT_SUBAGENT_PENDING
    bundle1 = json.loads((sub_dir / "tasks.json").read_text(encoding="utf-8"))
    assert Path(bundle1["checkpoint_path"]) == sub_dir / "eval_cache.jsonl"
    assert not (Path.home() / ".cache" / "p-accept" / "eval_cache.jsonl").exists()
    assert bundle1["stage"] == "stage_a_v41"
    assert len(bundle1["tasks"]) == 11
    resp1 = {}
    for t in bundle1["tasks"]:
        up = t["user_prompt"]
        if "CAND_SPARSITY_TOK" in up:
            resp1[t["cache_key"]] = _v41_stage_a("CAND")
        else:
            idx_m = next((int(m.group(1)) for m in [re.search(r"PEER_TOK_(\d+)", up)] if m), 9)
            resp1[t["cache_key"]] = _v41_stage_a(f"PEER_{idx_m:02d}")
    resp1_path = tmp_path / "resp1.json"
    resp1_path.write_text(json.dumps(resp1), encoding="utf-8")
    assert submit_subagent_results(sub_dir / "tasks.json", resp1_path) == 11

    assert cli_mod.cmd_evaluate(parser.parse_args(sub_argv)) == EXIT_SUBAGENT_PENDING
    bundle2 = json.loads((sub_dir / "tasks.json").read_text(encoding="utf-8"))
    assert bundle2["stage"] == "stage_b"
    assert len(bundle2["tasks"]) == 18
    resp2 = {}
    for t in bundle2["tasks"]:
        assert "relative_scores" not in t["user_prompt"]
        blocks = []
        for chunk in t["user_prompt"].split("[Paper_")[1:]:
            aid = "Paper_" + chunk[:2]
            if "CAND" in chunk:
                sc = 77.5
            elif (m_p := re.search(r"PEER_(\d+)", chunk)):
                sc = 80 - int(m_p.group(1))
            else:
                sc = 10
            blocks.append((aid, sc))
        order = [a for a, _ in sorted(blocks, key=lambda x: (-x[1], x[0]))]
        parsed = {"ranking": order}
        if t["record_template"].get("dim") == "overall":
            parsed["brief_rationales"] = {order[0]: "Strongest in cohort."}
        resp2[t["cache_key"]] = parsed
    resp2_path = tmp_path / "resp2.json"
    resp2_path.write_text(json.dumps(resp2), encoding="utf-8")
    assert submit_subagent_results(sub_dir / "tasks.json", resp2_path) == 18

    for expected_stage, expected_count in [("stage_c_isolated_pd", 4), ("stage_c_isolated_pd", 4), ("stage_c", 6), ("stage_c", 2)]:
        assert cli_mod.cmd_evaluate(parser.parse_args(sub_argv)) == EXIT_SUBAGENT_PENDING
        bundle3 = json.loads((sub_dir / "tasks.json").read_text(encoding="utf-8"))
        assert bundle3["stage"] == expected_stage
        assert len(bundle3["tasks"]) == expected_count
        resp3 = {}
        for t in bundle3["tasks"]:
            st = t["stage"]
            if st == "stage_c_prosecutor":
                resp3[t["cache_key"]] = {"charges": []}
            elif st == "stage_c_defender":
                resp3[t["cache_key"]] = {
                    "resolutions": [],
                    "routing_override": {"override": False, "new_contribution_type": None, "new_evidence_paradigm": None, "evidence_reason": "None"},
                }
            else:
                up = t["user_prompt"]
                assert "Expected Scientific Contribution" in up
                assert "margin_A_minus_B" not in up
                cand_in_a = ("CAND_SPARSITY_TOK" in up) and (
                    "PEER_TOK_" not in up or up.index("CAND_SPARSITY_TOK") < up.index("PEER_TOK_")
                )
                resp3[t["cache_key"]] = {
                    "value_comparison": "Candidate wins on value.",
                    "credibility_comparison": "Candidate verified cleanly.",
                    "routing_override_note": "None",
                    "winner": "A" if cand_in_a else "B",
                    "verdict_reason": "Candidate solves exogenous bottleneck cleanly.",
                }
        resp3_path = tmp_path / f"resp3_{expected_stage}_{expected_count}.json"
        resp3_path.write_text(json.dumps(resp3), encoding="utf-8")
        assert submit_subagent_results(sub_dir / "tasks.json", resp3_path) == expected_count

    assert cli_mod.cmd_evaluate(parser.parse_args(sub_argv)) == 0
    payload = json.loads(out_sub.with_suffix(".json").read_text(encoding="utf-8"))
    assert payload["prompt_version"] == "v4_1"
    assert payload["ranking"]["has_rel_scores"] is False
    assert payload["pairwise"]["has_margin_scale"] is False
    assert payload["calibration"]["p_oracle"] > 0.5
    md = out_sub.read_text(encoding="utf-8")
    assert "Stage A Factual Skeleton Audit (`v4_1`)" in md
    assert "Cohort-Anchored Relative Score Z-Score" not in md
    assert "scoreless binary adjudication" in md
    html_out = build_report_html(payload)
    duel_heads = re.findall(r'<div class="duel-head">.*?</div>', html_out, flags=re.S)
    assert duel_heads and all("(-" not in dh and "(+" not in dh for dh in duel_heads)

    # 2) Internal v4_ruler pipeline keeps Stage C anchor selection invariant to Stage B rank flips
    from p_accept.fetchers import load_local_pdf_dir

    cand_raw = cli_mod._load_candidate(cand_pdf)
    refs_raw = load_local_pdf_dir(refs_dir)

    def _run_api_with_flip(flip_ref_order: bool, out_path: Path) -> list[str]:
        class _FlipEval(BaseOfflineEvaluator):
            provider, model = "mock", "gpt-6.2-sol"

            def complete_json(self, system_prompt, user_prompt, **kwargs):
                if "[Paper_A]" in user_prompt:
                    cand_a = user_prompt.index("CAND_SPARSITY_TOK") < user_prompt.index("PEER_TOK_")
                    return EvalResponse(
                        model=self.model, provider=self.provider, raw_text="{}",
                        parsed={
                            "advocate_A": "A", "advocate_B": "B", "skeptic_A": "None", "skeptic_B": "Gap",
                            "winner": "A" if cand_a else "B", "verdict_reason": "Cand stronger.",
                        },
                    )
                if "epistemic_audit" in user_prompt:
                    if "CAND_SPARSITY_TOK" in user_prompt:
                        return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed=_sample_ruler_stage_a_payload(paper_tag="CAND"))
                    idx_m = next((int(m.group(1)) for m in [re.search(r"PEER_TOK_(\d+)", user_prompt)] if m), 9)
                    return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed=_sample_ruler_stage_a_payload(paper_tag=f"PEER_{idx_m:02d}"))
                blocks = []
                for chunk in user_prompt.split("[Paper_")[1:]:
                    aid = "Paper_" + chunk[:2]
                    if "CAND" in chunk:
                        sc = 100
                    elif (m_p := re.search(r"PEER_(\d+)", chunk)):
                        idx_v = int(m_p.group(1))
                        sc = (80 - idx_v) if (not flip_ref_order or idx_v < 2) else (40 + idx_v)
                    else:
                        sc = 0
                    blocks.append((aid, sc))
                order = [a for a, _ in sorted(blocks, key=lambda x: (-x[1], x[0]))]
                res = {"ranking": order}
                if "OVERALL MERIT" in user_prompt:
                    res["brief_rationales"] = {order[0]: "Strong"}
                return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed=res)

        monkeypatch.setattr(cli_mod, "create_evaluator", lambda spec, **kw: _FlipEval())
        _, _, _, pw_res = cli_mod._run_blind_cohort_pipeline(
            cand=cand_raw,
            cand_path=cand_pdf,
            refs=refs_raw,
            venue="ICLR",
            models_to_run=["mock:gpt-6.2-sol"],
            primary_model="mock:gpt-6.2-sol",
            use_v2=True,
            prompt_ver=RULER_PROMPT_VERSION,
            max_chars=70000,
            use_vision=False,
            use_indep=True,
            use_pairwise=True,
            use_bidir=True,
            permutations=3,
            seed=42,
            workers=1,
            ckpt=None,
        )
        assert pw_res is not None
        return pw_res.anchor_keys

    anchors_a = _run_api_with_flip(False, tmp_path / "flip_false.md")
    anchors_b = _run_api_with_flip(True, tmp_path / "flip_true.md")
    assert anchors_a == anchors_b


def test_borda_unlearning_dag_screener_radar_zero_and_theorem7_oracle() -> None:
    # 1. MonotoneBordaCalibrator.unlearn_candidates must reject impossible forget counts
    cal = MonotoneBordaCalibrator.fit([0.2, 0.4, 0.8, 0.9], [0, 0, 1, 1], denom=10, mode="firth")
    with pytest.raises(ValueError, match="exceed stored calibrator counts"):
        cal.unlearn_candidates([0.2, 0.2], [0, 0])

    # 2. ProvenanceUnlearningDAG.register_candidate must purge stale ref_to_cands edges
    dag = ProvenanceUnlearningDAG(denom=10, mode="firth")
    dag.register_candidate("c1", y_accept=1, ref_ids=["r1", "r2"], borda_mean=0.7)
    dag.register_candidate("c1", y_accept=1, ref_ids=["r2", "r3"], borda_mean=0.7)
    assert "c1" not in dag.ref_to_cands.get("r1", set())
    assert "r1" not in dag.ref_to_cands

    # 3. MinMarginalScreener protocol_offset shifts bounds identically to predict_proba
    scr_no = MinMarginalScreener(b=-1.0, s=3.0, prior_shift=0.1, protocol_offset=0.0)
    scr_off = MinMarginalScreener(b=-1.0, s=3.0, prior_shift=0.1, protocol_offset=-0.4)
    c0 = scr_no.evaluate_prefix([0.5, 0.5], 2)
    c1 = scr_off.evaluate_prefix([0.5, 0.5], 2)
    assert c1.p_lo < c0.p_lo and abs(c1.p_lo - c1.p_hi) < 1e-12

    # 4. Exact unrounded permutation p-value matches combinatorial rational denominator
    p_up, p_lo, is_ex, n_orb = _tier_permutation_pvalues([2, 1, 0, 0, 0], [5.0, 4.0, 3.0, 2.0, 1.0], 1.0)
    assert is_ex and n_orb == 20
    assert abs(p_up - (1.0 / 20.0)) < 1e-15 and abs(p_lo - 1.0) < 1e-15

    # 5. Radar hex profile SVG maps 0% to true center (172.0, 136.0) instead of artificial 8% floor
    dim_pcts = {d: (0.0 if d == "clarity" else 0.7) for d in DIMENSIONS_V2}
    dim_ranks = {d: 5.0 for d in DIMENSIONS_V2}
    svg = _render_hex_profile_svg({"dim_pcts": dim_pcts, "dim_ranks": dim_ranks, "k_refs": 10}, "#111111")
    assert 'cx="172.0" cy="136.0" r="4.6"' in svg

    # 6. Theorem 7(3): Gaussian probit deconvolution preserves E[P_oracle] == pi_v
    rng = np.random.default_rng(123)
    pi_v = 0.27
    sig_ai2 = 0.80
    comm_var = 3.15 / 3.7
    post_var = sig_ai2 / (1.0 + sig_ai2)
    s_star = rng.normal(0.0, 1.0, size=50000)
    s_hat = s_star + rng.normal(0.0, np.sqrt(sig_ai2), size=50000)
    tau_star = stats.norm.ppf(1.0 - pi_v)
    tau_conf = tau_star * np.sqrt(1.0 + comm_var)
    mu_post = s_hat / (1.0 + sig_ai2)
    p_conf = stats.norm.cdf((mu_post - tau_conf) / np.sqrt(post_var + comm_var))
    p_orac = np.array([
        oracle_merit_probability(float(pc), pi_v, venue_noise_ratio=3.15, venue_n_reviewers=3.7, ai_noise_var=sig_ai2)
        for pc in p_conf
    ])
    assert abs(float(np.mean(p_orac)) - pi_v) < 0.005

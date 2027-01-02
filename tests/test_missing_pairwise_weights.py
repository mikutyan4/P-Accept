"""Listwise scoring is independent of the obsolete pairwise weights."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pymupdf

from p_accept import cli
from p_accept.evaluators.base import BaseOfflineEvaluator, EvalResponse


def _make_pdf(path: Path, text: str) -> None:
    doc = pymupdf.open()
    for i in range(6):
        doc.new_page().insert_text((72, 72), f"Page {i + 1}\n{text} detail_{i}")
    doc.save(str(path))
    doc.close()


def _make_pool(root: Path) -> tuple[Path, Path]:
    cand = root / "cand.pdf"
    _make_pdf(cand, "Abstract\nCAND_TOK sparse attention kernel latency.\n\n1 Introduction\nCAND_TOK benchmarks.")
    refs = root / "refs"
    refs.mkdir()
    topics = ["kv cache eviction", "fp8 systolic array", "speculative decoding", "mixture of experts routing",
              "flashattention tiling", "int4 quantization", "structured sparsity", "dram prefetching",
              "lora adapter serving", "paged attention"]
    prov = {}
    for i, topic in enumerate(topics):
        tier = "oral" if i < 2 else "poster"
        marker = "ORAL_TOK" if tier == "oral" else "POSTER_TOK"
        _make_pdf(refs / f"peer_{i:02d}.pdf", f"Abstract\n{marker} sparse attention {topic}.\n\n1 Introduction\n{marker} evaluation.")
        prov[f"peer_{i:02d}.pdf"] = {"paper_id": f"peer_{i:02d}", "title": f"Peer {i:02d}: {topic}",
                                     "tier": tier, "provenance": "official_proceedings"}
    (refs / "peer_provenance.json").write_text(json.dumps(prov), encoding="utf-8")
    return cand, refs


class _Scripted(BaseOfflineEvaluator):
    provider, model, supports_vision = "test", "offline", False

    def complete_json(self, system_prompt: str, user_prompt: str, **kwargs) -> EvalResponse:
        if "MANUSCRIPT TEXT:" in user_prompt or "routing_hypotheses" in user_prompt:
            tag = "CAND_TAG" if "CAND_TOK" in user_prompt else "ORAL_TAG" if "ORAL_TOK" in user_prompt else "POSTER_TAG"
            parsed = {
                "research_area": f"ML Systems ({tag})",
                "paper_core_claim": f"{tag} improves sparse attention efficiency.",
                "routing_hypotheses": {
                    "is_benchmark_paper": False,
                    "contribution_type": "strict_novelty_ruler",
                    "evidence_paradigm": "empirical",
                    "compute_regime": "light_or_medium_compute",
                    "rationale": f"Verified core delta for {tag}.",
                    "overridable_with_evidence": True,
                },
                "prior_baseline_context": {
                    "prior_intuition": f"Prior baseline before {tag}.",
                    "claimed_breakthrough_delta": f"{tag} reduces kernel latency.",
                },
                "claims": [{"id": "C1", "statement": f"{tag} is faster.", "scope": "Benchmarks", "assumptions": ["Static batch"], "dependencies": [], "source_spans": ["Sec. 4"]}],
                "internal_counterfactual_comparisons": [{
                    "claim_id": "C1", "baseline_type": "strong_prior", "baseline_description": f"Prior baseline ({tag})",
                    "matched_constraints": "Equal VRAM", "metric": "latency", "baseline_value": "10ms", "proposed_value": "5ms",
                    "net_delta_summary": f"2.0x speedup ({tag})",
                    "pareto_axes": {"quality_delta": "+0.2 pp", "latency_log_ratio": "2.0x faster", "compute_delta": "0%", "memory_delta": "0%", "robustness_delta": "0%", "voi_exclusion_note": "N/A"},
                    "source_spans": ["Table 1"],
                }],
                "assumption_perturbation_audit": {"applicable": True, "strictest_assumptions": ["Bounded seq len"], "origin": "exogenous_reality", "relaxation_delta_vs_baseline": "Holds cleanly.", "boundary_scientific_value": "Genuine regime."},
                "causal_replacement_ablations": [{"claim_id": "C1", "target": "gate", "replacement_baseline": "none", "equivalent_budget_preserved": "yes", "observed_delta": "-2.0 pp", "status": "supported", "source_spans": ["Table 2"]}],
                "hype_and_scope_alignment": [{"claim_in_abstract": f"{tag} speedup", "supported_scope": "Benchmarks", "gap_evidence": "None observed", "status": "supported"}],
                "technical_validity_audit": {"proof_and_logic_status": "Sound.", "baseline_fairness_status": "Fair.", "leakage_or_circularity_check": "None observed.", "compute_and_artifact_status": "Disclosed.", "evidence_gaps": []},
                "visibility": {"body_truncated": False, "appendix_available": False, "appendix_included": False},
            }
        elif "Blind Evidence Prosecutor" in system_prompt:
            parsed = {"charges": []}
        elif "Evidence-Bound Manuscript Defender" in system_prompt:
            parsed = {
                "resolutions": [],
                "routing_override": {"override": False, "new_contribution_type": None, "new_evidence_paradigm": None, "evidence_reason": "None"},
            }
        elif "[Paper_A]" in user_prompt:
            cand_in_a = "CAND_TOK" in user_prompt.split("[Paper_B]", 1)[0]
            parsed = {
                "value_comparison": "Cand stronger value",
                "credibility_comparison": "Cand sound",
                "routing_override_note": "None",
                "winner": "A" if cand_in_a else "B",
                "verdict_reason": "Candidate stronger.",
            }
        else:
            orals, cands, posters = [], [], []
            for aid, body in re.findall(r"### \[(Paper_\d+)\](.*?)(?=### \[Paper_|\Z)", user_prompt, flags=re.S):
                (orals if "ORAL_TAG" in body else cands if "CAND_TAG" in body else posters).append(aid)
            ranked = orals + cands + posters
            parsed = {"ranking": ranked}
            if "OVERALL MERIT" in user_prompt:
                parsed["brief_rationales"] = {aid: "r" for aid in ranked}
        return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed=parsed)


def _evaluate(tmp_path: Path, monkeypatch, extra: list[str]) -> tuple[int, list[str], Path]:
    cand, refs = _make_pool(tmp_path)
    created: list[str] = []
    monkeypatch.setattr(cli, "suggest_same_field_papers", lambda *args, **kwargs: [])
    monkeypatch.setattr(cli, "create_evaluator", lambda spec: created.append(spec) or _Scripted())
    out = tmp_path / "report.json"
    rc = cli.main(["evaluate", "--candidate", str(cand), "--refs-dir", str(refs), "--venue", "ICLR", "--year", "2026",
                   "--model", "codex:gpt-6.2-sol", "--no-cache", "--no-pdf", "--no-oral", "--workers", "1",
                   "--out", str(out)] + extra)
    return rc, created, out


def test_obsolete_weights_flag_is_ignored(tmp_path, monkeypatch, capsys):
    missing = tmp_path / "calibration_weights_v25_pairwise_sol.jsn"

    rc, created, out = _evaluate(tmp_path, monkeypatch, ["--pairwise-weights", str(missing)])

    assert rc == 0 and created
    assert "Ignoring obsolete pairwise weights" in capsys.readouterr().err
    assert "pairwise" not in json.loads(out.read_text())


def test_missing_default_pairwise_weights_keeps_stage_b_fallback(tmp_path, monkeypatch):
    missing = tmp_path / "absent_default_pairwise.json"
    monkeypatch.setattr(cli, "DEFAULT_WEIGHTS_V41_PW_JSON", missing)
    monkeypatch.setattr(cli, "DEFAULT_WEIGHTS_PW_JSON", missing)

    rc, created, out = _evaluate(tmp_path, monkeypatch, [])

    assert rc == 0
    assert created
    assert "p_pairwise" not in json.loads(out.read_text(encoding="utf-8"))["calibration"]

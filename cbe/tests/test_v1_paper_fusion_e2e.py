"""End-to-end tests for unified v1 paper-mode fusion (S1..S17)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest

from p_accept.evaluators.base import BaseOfflineEvaluator, EvalResponse

from cbe.contracts import IsolationViolationError
from cbe.enums import ExitCode, FsmState, OperatingMode
from cbe.manuscript.pipeline import AuditHooks
from cbe.primitives.extract import CROSS_SUBFIELD_VAULT_REL, ExtractQuery, unseal_cross_subfield_operator_vault
from cbe.runtime.claim_expansion import (
    Ot2OutcomeInput,
    RegimeACache,
    VerifiedClaimReceipt,
    build_verified_envelope,
    load_verified_envelope,
    route_ot2_negative_outcome,
)
from cbe.runtime.config import CheckpointRule, FalsificationConfig, RuntimeConfig, UnattendedPolicy
from cbe.runtime.controller import ControllerRunSpec, ResearchController
from cbe.runtime.journal import OperationJournal
from cbe.runtime.autonomous_stages import _apply_gate45_ratchet_outcome
from cbe.runtime.paper_wave_bridge import (
    DEFERRED_VAULT_REL,
    PRE_AUDIT_SCHEMA,
    Gate45CacheRequest,
    PaperBundleSpec,
    PaperConfirmSpec,
    S14PreAuditRequest,
    evaluate_gate45_with_cache,
    quarantine_pre_method_leak,
    run_paper_confirm_y_new,
    run_paper_explore_and_falsify,
    run_paper_s1_extract,
    run_s14_deterministic_pre_audit,
)
from cbe.runtime.stages import StageOutcome, materialize_memory_intents
from cbe.state.budgets import OuterPolicy
from cbe.state.fsm import DomainEvent, transition
from cbe.state.memory import EpistemicMemory
from cbe.state.store import RunState, RunStore, atomic_write_json

_CLAIM_TEXT = "Stability shifts under high variance."
_CLEAN_BUNDLE_SOURCE = """
import math

def generate_split(split_tag, seed, regime_spec):
    n = int(regime_spec.get("n", 30))
    shift = float(regime_spec.get("shift", 0.0))
    offset = 1e-6 * float(seed % 100000)
    x = [[round(shift + offset + (i + 0.5) / n, 6)] for i in range(n)]
    sign = -1.0 if regime_spec.get("reverse", False) else 1.0
    y = [round(1.0 + 0.5 * row[0] + sign * 2.5 * math.sin(2.0 * math.pi * row[0]), 6) for row in x]
    return {"X": x, "y": y, "sample_ids": [f"{split_tag}-{seed}-{i}" for i in range(n)]}

def fit_models(train_data):
    xs = [row[0] for row in train_data["X"]]
    ys = list(train_data["y"])
    mean_y = sum(ys) / len(ys)
    mean_x = sum(xs) / len(xs)
    denom = sum((v - mean_x) ** 2 for v in xs) or 1.0
    slope = sum((xv - mean_x) * (yv - mean_y) for xv, yv in zip(xs, ys)) / denom
    intercept = mean_y - slope * mean_x
    import math as _m
    s_vals = [_m.sin(2.0 * _m.pi * xv) for xv in xs]
    s_denom = sum(sv * sv for sv in s_vals) or 1.0
    amp = sum(sv * (yv - 1.0 - 0.5 * xv) for sv, xv, yv in zip(s_vals, xs, ys)) / s_denom
    return {
        "M0": {"mean_y": mean_y},
        "M1": {"intercept": intercept, "slope": slope},
        "M2": {"b0": 1.0, "b1": 0.5, "amp": amp},
    }

def predict_models(fitted_state, x_only):
    import math as _m
    xs = [row[0] for row in x_only["X"]]
    m0 = fitted_state["M0"]
    m1 = fitted_state["M1"]
    m2 = fitted_state["M2"]
    return {
        "M0": [m0["mean_y"] for _ in xs],
        "M1": [m1["intercept"] + m1["slope"] * xv for xv in xs],
        "M2": [m2["b0"] + m2["b1"] * xv + m2["amp"] * _m.sin(2.0 * _m.pi * xv) for xv in xs],
    }
"""
_LEAKY_BUNDLE_SOURCE = _CLEAN_BUNDLE_SOURCE + "\ndef proposed_helper():\n    return 'proposed operator T_VarianceScaleNorm'\n"
_METHOD_BUNDLE_SOURCE = _CLEAN_BUNDLE_SOURCE + "\ndef operator_step(x):\n    return x\n# T_VarianceScaleNorm post-S9.5 method\n"


def _init_run(run_dir: Path, run_id: str = "fusion-e2e") -> RunStore:
    store = RunStore(run_dir)
    store.ensure_layout()
    state = RunState(run_id=run_id, lineage_id=f"lin-{run_id}", mode=OperatingMode.BOUNDED_AUTONOMOUS, last_seq=1, venue="ICLR", year=2026, topic="variance stability")
    store.append_event("RUN_INITIALIZED", state.to_dict(), seq=1)
    store.save_state(state)
    return store


def _make_disjoint_refs(base: Path, name: str, count: int = 10) -> Path:
    import pymupdf

    refs_dir = base / name
    refs_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(count):
        doc = pymupdf.open()
        doc.new_page().insert_text((72, 72), f"Reference paper {name} {idx:02d}")
        doc.save(str(refs_dir / f"{name}_{idx:02d}.pdf"))
        doc.close()
    return refs_dir


def _unattended_runtime(registry_dir: Path) -> RuntimeConfig:
    return RuntimeConfig(
        unattended=UnattendedPolicy(
            enabled=True, authorization_id="pi-fusion", checkpoint_timeout_seconds=10,
            h1=CheckpointRule("proceed", 0), h2=CheckpointRule("scale_up", 0),
            h3=CheckpointRule("hold_park", 0), h4=CheckpointRule("approve_sealed_evaluate", 0, True),
        ),
        sealed_registry_dir=str(registry_dir),
    )


def _sample_dossier(claim_txt: str) -> dict[str, Any]:
    return {
        "prompt_version": "v4_1", "research_area": "robustness", "paper_core_claim": claim_txt,
        "routing_hypotheses": {"contribution_type": "strict_novelty_ruler", "evidence_paradigm": "empirical", "compute_regime": "light_or_medium_compute", "is_benchmark_paper": False, "rationale": "Shift study.", "overridable_with_evidence": True},
        "prior_baseline_context": {"prior_intuition": "Standard scaling.", "claimed_breakthrough_delta": "accuracy_pp: +2.5 vs strong_prior"},
        "novelty_lenses": {"problem_necessity_and_consequence": "Robustness.", "paradigm_and_structural_coupling": "Coupling.", "pre_paper_insight_and_cross_synthesis": "New regime.", "stress_frontier_vs_sandbox": "Real models."},
        "claims": [{"id": "C1", "statement": claim_txt, "scope": "natural shift", "assumptions": [], "dependencies": [], "source_spans": ["S1"]}],
        "internal_counterfactual_comparisons": [{"claim_id": "C1", "baseline_type": "strong_prior", "baseline_description": "prior", "matched_constraints": "matched", "metric": "accuracy_pp", "baseline_value": "70.0", "proposed_value": "72.5", "net_delta_summary": "+2.5", "pareto_axes": {"voi_exclusion_note": "ok"}, "source_spans": ["E1"]}],
        "assumption_perturbation_audit": {"applicable": True, "origin": "exogenous_reality", "strictest_assumptions": ["fixed"], "relaxation_delta_vs_baseline": "holds", "boundary_scientific_value": "clear"},
        "causal_replacement_ablations": [],
        "hype_and_scope_alignment": [{"claim_in_abstract": claim_txt, "supported_scope": "natural shift", "status": "supported", "gap_evidence": "none"}],
        "technical_validity_audit": {"proof_and_logic_status": "clean", "baseline_fairness_status": "matched", "leakage_or_circularity_check": "none", "compute_and_artifact_status": "logged", "clarity_and_spec_status": "clear", "evidence_gaps": []},
        "visibility": {"body_truncated": False, "appendix_available": True, "appendix_included": True},
    }


_EMPTY_ROUTE_REPLIES = (
    ("PROSECUTOR OBJECTIONS", {"verdicts": []}),
    ("COMPARATOR SET", {"objections": []}),
    ("PROSECUTOR CHARGES", {"resolutions": []}),
    ("CHARGES:", {"resolutions": []}),
    ("MEASURED SUB-LEDGER:", {"charges": []}),
    ("FACTUAL SKELETON DIGEST:", {"charges": []}),
)


def _rank_reply(user_prompt: str) -> dict[str, Any]:
    ids = list(dict.fromkeys(re.findall(r"### \[(Paper_\d+)\]", user_prompt)))
    cand = "Paper_01" if "Paper_01" in ids else ids[0]
    return {"ranking": [cand, *[pid for pid in ids if pid != cand]], "rationale": "ok"}


def _risk_reply(claim_txt: str) -> dict[str, Any]:
    doc = {**_sample_dossier(claim_txt), "riskiest_assumptions": [{"assumption": "variance", "depends_claims": ["C1"], "probe_kind": "counterexample", "cheapest_test": "ablate", "predictions": {"H0": "vanish", "H1": "flat", "H2": "drop"}, "reconsider_if": "H0", "cost_tier": "low"}]}
    doc["claims"][0]["evidence_status"] = "planned"
    doc["internal_counterfactual_comparisons"][0]["evidence_status"] = "planned"
    return doc


def _d1_d2_reply(user_prompt: str, system_prompt: str) -> dict[str, Any]:
    claim_txt = f"{_CLAIM_TEXT} Operator VarianceScaleNorm vs placebo MatchedScalarNorm." if "VarianceScaleNorm" in user_prompt else _CLAIM_TEXT
    if "riskiest_assumptions" in user_prompt or "riskiest_assumptions" in system_prompt:
        return _risk_reply(claim_txt)
    if "### [Paper_" in user_prompt:
        return _rank_reply(user_prompt)
    for marker, reply in _EMPTY_ROUTE_REPLIES:
        if marker in user_prompt:
            return dict(reply)
    if "Scoreless" in system_prompt or "routing_hypotheses" in system_prompt:
        return _sample_dossier(claim_txt)
    return {"winner": "A" if "Stability shifts" in user_prompt.split("CARD B")[0] else "B", "reason": "wins"}


class _MockDomainEvaluator(BaseOfflineEvaluator):
    provider = "mock"
    supports_vision = True

    def __init__(self) -> None:
        self.model = "mock:d1-d2"
        self.calls = 0

    def complete_json(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> EvalResponse:
        del kwargs
        self.calls += 1
        parsed = _d1_d2_reply(user_prompt, system_prompt)
        return EvalResponse(self.model, self.provider, json.dumps(parsed), parsed, 100, 50)


def _s3_ledger(cluster_id: str) -> dict[str, Any]:
    return {
        "cluster_id": cluster_id, "venue": "ICLR", "year": 2026, "mode": "cbe_gate",
        "method": {"state": "locked_pre_method"},
        "problem_and_hypothesis": {"research_question": "Does variance shift?", "baseline_B_star": "strong_prior", "intended_scope": "natural shift", "H0_confounder": "prep bug", "H1_consensus": "scaling holds", "H2_alternative": "nonlinear wave"},
        "success_contract": {"primary_metric": "mse", "min_effect_delta": 0.1, "delta_justification": {"source": "pilot_measurement", "rationale": "min gain"}, "decision_consequence_if_H2": "Scale up.", "decision_consequence_if_null": "Diag note.", "if_pass": "unlock", "if_fail": "note"},
        "claims": [{"id": "C1", "statement": _CLAIM_TEXT, "scope": "natural shift"}],
        "scale_up_plan": {"unresolved_claim_ids_at_probe_scale": ["C1"]},
        "experiments": [{"exp_id": "E1", "probe_kind": "counterexample", "target_claim_ids": ["C1"], "intervention": "vary x", "predictions": {"H0": "flat", "H1": "linear", "H2": "sinusoid"}, "reconsider_if": "H0", "evidence_status": "planned", "is_primary": True}],
    }


def _s5_bundle_reply(source: str) -> dict[str, Any]:
    return {
        "probe_spec": {"regime_spec": {"n": 30, "shift": 0.0}, "shifted_regime": {"n": 20, "shift": 0.35}, "contract_delta": 0.1, "loss_kind": "mse", "claim_id": "C1", "seed": 101},
        "bundle_source": source,
    }


def _s9_5_reply() -> dict[str, Any]:
    return {
        "operator_token": "VarianceScaleNorm", "placebo_token": "MatchedScalarNorm",
        "operator_description": "Variance rescaling.", "placebo_description": "Matched control.",
        "severed_causal_path": "high_variance", "structural_operators_added": 1,
        "bounded_scalar_params_added": 1, "complexity_tier": "minimal", "placebo_matched_compute_and_params": True,
    }


def _s13_method_reply() -> dict[str, Any]:
    return {"method_bundle_source": _METHOD_BUNDLE_SOURCE, "regime_spec": {"n": 30, "shift": 0.1}, "shifted_regime": {"n": 20, "shift": 0.5}, "claim_id": "C1"}


class _RecordingResearchEvaluator(BaseOfflineEvaluator):
    provider = "mock"
    supports_vision = False

    def __init__(self, bundle_source: str = _CLEAN_BUNDLE_SOURCE) -> None:
        self.model = "mock:research"
        self.bundle_source = bundle_source
        self.stage_calls: list[str] = []
        self.prompts: list[tuple[str, str]] = []

    def complete_json(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> EvalResponse:
        del kwargs
        stage, parsed = self._dispatch(system_prompt, user_prompt)
        self.stage_calls.append(stage)
        self.prompts.append((stage, user_prompt))
        return EvalResponse(self.model, self.provider, json.dumps(parsed), parsed, 100, 60, metadata={"cost_usd": 0.005})

    def _dispatch(self, system_prompt: str, user_prompt: str) -> tuple[str, dict[str, Any]]:
        if "ProposalLedger" in system_prompt:
            return "S3", _s3_ledger(json.loads(user_prompt)["cluster_id"])
        if "probe specification" in system_prompt:
            return "S5", _s5_bundle_reply(self.bundle_source)
        if "MDL compression" in system_prompt:
            return "S8", {}
        if "blind Y_new" in system_prompt:
            return "S9", {}
        if "minimal bijective M2M" in system_prompt:
            return "S9_5", _s9_5_reply()
        if "full-scale verification module" in system_prompt:
            return "S13", _s13_method_reply()
        if "publication-ready academic manuscript sections" in system_prompt:
            payload = json.loads(user_prompt)
            keys = [str(k) for k in payload.get("verified_bib_keys") or () if str(k) != "kassis2026scientific"]
            cite = f" \\cite{{{keys[0]}}}" if keys else ""
            return "S14", {
                "title": "Minimal Operator Stabilizes Shifted Empirical Regimes",
                "abstract": "We show that a minimal rescaling operator stabilizes empirical predictions under shifted regimes using verified evidence.",
                "introduction": f"Prior normalization baselines{cite} drift under shift. Our operator resolves this gap directly.",
                "related_work": f"Prior work examines normalization stability{cite}.",
                "method": "We apply a single bounded variance-adaptive scalar paired with a matched placebo control.",
                "experiments": "Sealed full-scale experiments verify claim C1 under blind confirmation and MDL checks.",
                "limitations": "Results hold within the tested shifted regimes.",
                "conclusion": "A minimal variance-adaptive operator recovers stability with sealed evidence.",
            }
        raise AssertionError(f"Unexpected prompt: {system_prompt[:120]!r}")


def _make_audit_hooks() -> AuditHooks:
    def _compile(tex_path: Path, manuscript_dir: Path) -> subprocess.CompletedProcess[str]:
        assert tex_path.is_file()
        (manuscript_dir / "manuscript.pdf").write_bytes(b"%PDF-1.4\n%ok\n%%EOF\n")
        return subprocess.CompletedProcess(["latexmk"], 0, stdout="ok", stderr="")

    return AuditHooks(compile_fn=_compile, forensics_fn=lambda _m, _p: {"verdict": "PASS", "findings": []})


def _make_sealed_runner(p_accept: float = 0.88) -> Any:
    def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        pdf_path = Path(cmd[cmd.index("--candidate") + 1])
        out_path = Path(cmd[cmd.index("--out") + 1])
        refs = [{"id": f"REF-{i:02d}"} for i in range(10)]
        report = {
            "candidate": str(pdf_path), "prompt_version": "v4_1", "reference_pool": refs,
            "protocol_audit": {"status_label": "STANDARD PROTOCOL VERIFIED", "compliant": True, "vision": True, "independent_dims": True, "pairwise": True, "bidirectional_pairwise": True, "noise_scaling": True, "blinding_audit_passed": True, "offline_isolated": True, "token_mode": "standard", "k_refs": 10, "permutations": 3, "deviations": [], "override_reason": None, "references": refs},
            "calibration": {"p_accept": p_accept},
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("# Sealed\n", encoding="utf-8")
        out_path.with_suffix(".json").write_text(json.dumps(report), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    return _run


def _paper_controller_spec(run_dir: Path, tmp_path: Path, research_eval: _RecordingResearchEvaluator) -> ControllerRunSpec:
    return ControllerRunSpec(
        run_dir=run_dir, runtime_config=_unattended_runtime(tmp_path / "ext_registry"),
        outer_policy=OuterPolicy(), auto_seal=True, unattended_enabled=True, no_dwell=True,
        target_p_accept=0.75, evaluator_model="gpt-4.1", research_model="mock:research",
        sealed_model="codex:gpt-6.3-astra", refs_dir=_make_disjoint_refs(tmp_path, "refs_d1"),
        sealed_refs_dir=_make_disjoint_refs(tmp_path, "refs_d3"),
        research_evaluator=research_eval, domain1_evaluator=_MockDomainEvaluator(),
        domain2_evaluator=_MockDomainEvaluator(), manuscript_hooks=_make_audit_hooks(),
        sealed_eval_cmd_runner=_make_sealed_runner(), falsification_config=FalsificationConfig(falsifier_mode="off"),
    )


def _assert_zero_s8_s9_and_vault_order(research_eval: _RecordingResearchEvaluator, run_dir: Path) -> None:
    assert "S8" not in research_eval.stage_calls
    assert "S9" not in research_eval.stage_calls
    assert research_eval.stage_calls == ["S3", "S5", "S9_5", "S13", "S14"]
    for stage, prompt in research_eval.prompts:
        if stage in {"S3", "S5"}:
            assert "cross_subfield_operators" not in prompt
    s95_prompt = next(prompt for stage, prompt in research_eval.prompts if stage == "S9_5")
    assert "cross_subfield_operators" in s95_prompt
    assert (run_dir / CROSS_SUBFIELD_VAULT_REL).is_file()
    with pytest.raises(IsolationViolationError):
        unseal_cross_subfield_operator_vault(run_dir, FsmState.S7_OBSERVE)
    assert isinstance(unseal_cross_subfield_operator_vault(run_dir, FsmState.S9_5_M2M_PREP), list)


def test_full_unified_paper_mode_e2e_zero_token_s8_s9(tmp_path: Path) -> None:
    run_dir = tmp_path / "paper_run"
    _init_run(run_dir)
    research_eval = _RecordingResearchEvaluator()
    res = ResearchController(_paper_controller_spec(run_dir, tmp_path, research_eval)).run()
    assert res.exit_code == int(ExitCode.OK)
    assert res.final_state is FsmState.T_COMPLETED_SEALED
    assert res.target_met is True
    _assert_zero_s8_s9_and_vault_order(research_eval, run_dir)
    cluster_dir = run_dir / "clusters" / "CL-001"
    env = load_verified_envelope(cluster_dir / "verified_envelope.json")
    assert env.round_r == 0 and env.gate45_score == 1.0
    assert (cluster_dir / "scale" / "evidence_digest.json").stat().st_size <= 4200
    manifest = json.loads((run_dir / "manuscript" / "build_manifest.json").read_text(encoding="utf-8"))
    assert manifest["pre_audit"]["passed"] is True
    assert manifest["pre_audit"]["schema_version"] == PRE_AUDIT_SCHEMA
    assert RegimeACache.for_run_dir(run_dir).cache_path.is_file()


def test_s5_quarantines_premature_method_leak_without_plaintext_events(tmp_path: Path) -> None:
    run_dir = tmp_path / "leak_run"
    _init_run(run_dir, run_id="leak-e2e")
    research_eval = _RecordingResearchEvaluator(bundle_source=_LEAKY_BUNDLE_SOURCE)
    with pytest.raises(IsolationViolationError):
        ResearchController(_paper_controller_spec(run_dir, tmp_path, research_eval)).run()
    vault_path = run_dir / DEFERRED_VAULT_REL
    assert vault_path.is_file()
    vault_lines = [json.loads(line) for line in vault_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert vault_lines and vault_lines[-1]["kind"] == "quarantined_pre_method_bundle"
    assert "T_VarianceScaleNorm" not in (run_dir / "events.jsonl").read_text(encoding="utf-8")
    assert "proposed operator" not in (run_dir / "events.jsonl").read_text(encoding="utf-8")
    assert not (run_dir / "clusters" / "CL-001" / "probe" / "experiment_bundle.py").exists()


def test_benchmark_sealed_s1_leaves_vault_empty(tmp_path: Path) -> None:
    run_dir = tmp_path / "sealed_s1"
    _init_run(run_dir, run_id="sealed-s1")
    out = run_paper_s1_extract(ExtractQuery("variance stability", "ICLR", 2025), run_dir, benchmark_sealed=True)
    assert out["candidates"] and out["vault_operator_count"] == 0
    assert not (run_dir / CROSS_SUBFIELD_VAULT_REL).exists()
    sha = quarantine_pre_method_leak(run_dir, {"bundle_sha256": "abc"}, benchmark_sealed=True)
    assert len(sha) == 64 and not (run_dir / DEFERRED_VAULT_REL).exists()


def test_round1_cache_reinvokes_without_regime_b_and_blocks_drift_to_s12(tmp_path: Path) -> None:
    run_dir = tmp_path / "expand_guard"
    cluster_dir = _seed_cluster_with_c1(run_dir, "expand-guard")
    calls = {"count": 0}

    def _invoke() -> tuple[dict[str, Any], StageOutcome]:
        calls["count"] += 1
        return {"routing_decision": "pass_to_full_scale", "failed_conditions": [], "gate45_score": 1.0}, StageOutcome("GATE_4_5_RESULT", {"routing_decision": "pass_to_full_scale"})

    evaluate_gate45_with_cache(Gate45CacheRequest(run_dir, cluster_dir, "CL-001", "anc", forks_remaining=2), _invoke)
    drift_out, decision = evaluate_gate45_with_cache(Gate45CacheRequest(run_dir, cluster_dir, "CL-001", "anc", primary_metric_sha256="f" * 64, round_r=1, forks_remaining=1, new_claims=()), _invoke)
    assert calls["count"] == 2 and decision is not None and not decision.accepted and decision.fallback_route == "RETRY_EXPANSION"
    guarded = _apply_gate45_ratchet_outcome(drift_out, decision)
    assert guarded.payload["routing_decision"] == "stop_as_diagnostic_note"
    assert guarded.payload["failed_conditions"] == ("realized_did_not_clear_mid",)


def test_explore_ot2_confounder_z_pvalue_gate(tmp_path: Path) -> None:
    for idx, (z_val, want_ecl) in enumerate(((None, 0), (0.25, 0), (0.01, 1))):
        run_dir = tmp_path / f"ot2_{idx}"
        _init_run(run_dir, run_id=f"ot2-{idx}")
        regime = {"n": 30, "shift": 0.0, "confounder_resolved": True, "h0_class": "prep"}
        if z_val is not None:
            regime["confounder_z_pvalue"] = z_val
        out = run_paper_explore_and_falsify(PaperBundleSpec(run_dir / "clusters" / "CL-001", run_dir, _CLEAN_BUNDLE_SOURCE, regime, contract_delta=100.0))
        with OperationJournal(run_dir) as journal:
            for intent in out.memory_intents:
                journal.enqueue_memory_intent(intent)
            materialize_memory_intents(run_dir, journal)
        mem = EpistemicMemory(run_dir)
        ecl_lines = mem.ecl_path.read_text(encoding="utf-8").splitlines() if mem.ecl_path.is_file() else []
        want_state = "RESOLVED" if want_ecl else "DISCONFIRMED"
        assert len(ecl_lines) == want_ecl and mem.erl_path.is_file() and out.gate_b_state == want_state


def _seed_cluster_with_c1(run_dir: Path, run_id: str) -> Path:
    cluster_dir = run_dir / "clusters" / "CL-001"
    (cluster_dir / "probe").mkdir(parents=True, exist_ok=True)
    (cluster_dir / "probe" / "experiment_bundle.py").write_text(_CLEAN_BUNDLE_SOURCE, encoding="utf-8")
    _init_run(run_dir, run_id=run_id)
    assert run_paper_explore_and_falsify(PaperBundleSpec(cluster_dir, run_dir, _CLEAN_BUNDLE_SOURCE, {"n": 30, "shift": 0.0})).passed
    assert run_paper_confirm_y_new(PaperConfirmSpec(cluster_dir, run_dir, "C1", 0, {"n": 20, "shift": 0.37}, controller_secret=b"test-secret-c1")).passed
    return cluster_dir


def test_gate45_claim_expansion_cache_hit_and_ratchet_promotion(tmp_path: Path) -> None:
    run_dir = tmp_path / "expand_ok"
    cluster_dir = _seed_cluster_with_c1(run_dir, "expand-ok")
    calls = {"count": 0}

    def _invoke() -> tuple[dict[str, Any], StageOutcome]:
        calls["count"] += 1
        return {"routing_decision": "pass_to_full_scale", "failed_conditions": [], "gate45_score": 1.0}, StageOutcome("GATE_4_5_RESULT", {"routing_decision": "pass_to_full_scale"})

    evaluate_gate45_with_cache(Gate45CacheRequest(run_dir, cluster_dir, "CL-001", "anchor-1", forks_remaining=2), _invoke)
    c2_out = run_paper_confirm_y_new(PaperConfirmSpec(cluster_dir, run_dir, "C2", 1, {"n": 20, "shift": 0.63}, controller_secret=b"test-secret-c2"))
    assert c2_out.passed
    c2_receipt = VerifiedClaimReceipt("C2", 1.2, 0.001, c2_out.artifact_sha256, 1)
    exp_out, decision = evaluate_gate45_with_cache(Gate45CacheRequest(run_dir, cluster_dir, "CL-001", "anchor-1", round_r=1, forks_remaining=1, new_claims=(c2_receipt,), regime_b_score=1.4), _invoke)
    assert calls["count"] == 1 and exp_out.payload["regime_a_cache_hit"] is True
    assert decision is not None and decision.accepted
    assert [c.claim_id for c in load_verified_envelope(cluster_dir / "verified_envelope.json").claims] == ["C1", "C2"]


def test_gate45_expansion_failure_preserves_c1_and_routes_diag_note_zero_ecl(tmp_path: Path) -> None:
    run_dir = tmp_path / "expand_fail"
    cluster_dir = _seed_cluster_with_c1(run_dir, "expand-fail")
    parent_env = load_verified_envelope(cluster_dir / "verified_envelope.json")
    c2_fail = run_paper_confirm_y_new(PaperConfirmSpec(cluster_dir, run_dir, "C2", 1, {"n": 20, "shift": 0.63, "reverse": True}, controller_secret=b"test-secret-c2f"))
    assert not c2_fail.passed
    with OperationJournal(run_dir) as journal:
        for intent in c2_fail.memory_intents:
            journal.enqueue_memory_intent(intent)
        materialize_memory_intents(run_dir, journal)
    assert not EpistemicMemory(run_dir).ecl_path.exists() and EpistemicMemory(run_dir).erl_path.is_file()
    fail_req = Gate45CacheRequest(run_dir, cluster_dir, "CL-001", "anchor-2", round_r=1, forks_remaining=0, new_claims=(), regime_b_score=0.2)
    _, decision = evaluate_gate45_with_cache(fail_req, lambda: ({"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ["realized_did_not_clear_mid"], "gate45_score": 0.5}, StageOutcome("GATE_4_5_RESULT", {"routing_decision": "stop_as_diagnostic_note"})))
    assert decision is not None and not decision.accepted and decision.fallback_route == "S11A_DIAG_NOTE"
    assert load_verified_envelope(cluster_dir / "verified_envelope.json").envelope_sha256 == parent_env.envelope_sha256
    assert build_verified_envelope("CL-001", parent_env.primary_metric_sha256, parent_env.claims, 0.5).claims[0].claim_id == "C1"


def test_fsm_opt_in_claim_expansion_and_exhaustion_fallback() -> None:
    policy = OuterPolicy(max_test_expansion_forks=1)
    base = RunState(run_id="fsm-exp", lineage_id="lin-exp", mode=OperatingMode.BOUNDED_AUTONOMOUS, fsm_state=FsmState.S10_GATE_4_5_EVAL, active_cluster_id="CL-001", clusters={"CL-001": {"claim_expansion_enabled": True, "test_expansion_forks_used": 0, "contract_revision": 1, "objection_closure_retries_used": 0, "reopen_gate_4_5_active": False, "method_unlocked": True}})
    ev = DomainEvent("GATE_4_5_RESULT", {"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ["realized_did_not_clear_mid"]})
    first = transition(base, ev, policy)
    assert first.next_state.fsm_state is FsmState.S5_SYNTHESIZE
    assert first.directives == ("expand_claim_for_gate_4_5",)
    assert first.next_state.clusters["CL-001"]["test_expansion_forks_used"] == 1
    exhausted_state = first.next_state
    exhausted_state.fsm_state = FsmState.S10_GATE_4_5_EVAL
    second = transition(exhausted_state, ev, policy)
    assert second.next_state.fsm_state is FsmState.S11A_DIAG_NOTE


def test_s14_deterministic_pre_audit_catches_ghost_cite_and_float_mismatch(tmp_path: Path) -> None:
    bad = run_s14_deterministic_pre_audit(S14PreAuditRequest("See \\cite{real_ref,ghost} and Claim C1 effect=0.8123.", frozenset({"real_ref"}), {"C1": 0.8500}))
    assert not bad.passed and bad.missing_citations == ("ghost",) and bad.float_mismatches == ("C1",)
    assert "UNVERIFIED_CITATION:ghost" in bad.reason_codes and "TABLE_FLOAT_MISMATCH:C1" in bad.reason_codes
    good = run_s14_deterministic_pre_audit(S14PreAuditRequest("See \\cite{real_ref} and Claim C1 effect=0.8504.", frozenset({"real_ref"}), {"C1": 0.8500}))
    assert good.passed
    intent = route_ot2_negative_outcome(Ot2OutcomeInput("CL-001", "DISCONFIRMED_ON_Y_NEW", "h0", "a1", "r1", "sha" * 20))
    assert "confounder" not in intent.payload
    atomic_write_json(tmp_path / "ok.json", {"passed": True})

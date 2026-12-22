"""End-to-end and adversarial integration tests for CBE Gate 4.5 multi-round claim expansion."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from p_accept.evaluators.base import BaseOfflineEvaluator, EvalResponse
from p_accept.proposal_gate import canonical_json_sha256

from cbe.cli import main as cli_main
from cbe.contracts import ContractError, IsolationViolationError
from cbe.enums import ExitCode, FsmState, OperatingMode
from cbe.manuscript.pipeline import AuditHooks
from cbe.runtime.autonomous_stages import _apply_gate45_ratchet_outcome
from cbe.runtime.bundle_harness import CumulativeConfirmRegistry
from cbe.runtime.claim_expansion import (
    VerifiedClaimReceipt,
    build_verified_envelope,
    load_verified_envelope,
    save_verified_envelope,
)
from cbe.runtime.config import FalsificationConfig, RuntimeConfig, UnattendedPolicy, CheckpointRule
from cbe.runtime.controller import ControllerRunSpec, ResearchController
from cbe.runtime.paper_wave_bridge import (
    Gate45CacheRequest,
    MethodWaveSpec,
    S14PreAuditRequest,
    _extract_gate45_score,
    evaluate_gate45_with_cache,
    run_paper_method_wave,
    run_s14_deterministic_pre_audit,
)
from cbe.runtime.stages import StageOutcome, load_operator_lock_file
from cbe.state.budgets import OuterPolicy
from cbe.state.fsm import DomainEvent, transition
from cbe.state.memory import EpistemicMemory
from cbe.state.store import RunState, RunStore, atomic_write_json

_CLAIM_TEXT = "Stability shifts under high variance."
_OP_TOKEN = "VarianceScaleNorm"
_PL_TOKEN = "MatchedScalarNorm"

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

_FAIL_CONFIRM_BUNDLE_SOURCE = _CLEAN_BUNDLE_SOURCE.replace(
    'sign = -1.0 if regime_spec.get("reverse", False) else 1.0',
    'sign = -1.0 if (split_tag == "confirm" or regime_spec.get("reverse", False)) else 1.0',
)
_METHOD_BUNDLE_SOURCE = _CLEAN_BUNDLE_SOURCE + f"\ndef operator_step(x):\n    return x\n# {_OP_TOKEN}\n"
_METHOD_FAIL_BUNDLE_SOURCE = _FAIL_CONFIRM_BUNDLE_SOURCE + f"\ndef operator_step(x):\n    return x\n# {_OP_TOKEN}\n"


def _init_run(run_dir: Path, run_id: str = "ce-int") -> RunStore:
    store = RunStore(run_dir)
    store.ensure_layout()
    state = RunState(
        run_id=run_id, lineage_id=f"lin-{run_id}", mode=OperatingMode.BOUNDED_AUTONOMOUS,
        last_seq=1, venue="ICLR", year=2026, topic="variance stability",
    )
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
            enabled=True, authorization_id="pi-ce", checkpoint_timeout_seconds=10,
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


class _RoundAwareDomain1Evaluator(BaseOfflineEvaluator):
    """Domain 1 mock supporting explicit per-claim anchor_duels outcomes."""

    provider = "mock"
    supports_vision = True

    def __init__(
        self,
        mid_clear_on_claims: frozenset[str] = frozenset({"C3"}),
        *,
        duels_by_claim: dict[str, dict[str, str]] | None = None,
        gate15_record_path: Path | None = None,
    ) -> None:
        self.model = "mock:d1-multi"
        self.mid_clear_on_claims = mid_clear_on_claims
        self.duels_by_claim = duels_by_claim
        self.gate15_record_path = gate15_record_path

    def complete_json(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> EvalResponse:
        del kwargs
        parsed = self._reply(user_prompt, system_prompt)
        return EvalResponse(self.model, self.provider, json.dumps(parsed), parsed, 100, 50)

    def _is_gate45_candidate(self, user_prompt: str) -> bool:
        return "PROSECUTOR" in user_prompt or _OP_TOKEN in user_prompt

    def _highest_claim_key(self, user_prompt: str) -> str:
        for cid in ("C3", "C2"):
            if f"Verified claims:" in user_prompt and cid in user_prompt.split("Verified claims:", 1)[1][:20]:
                return cid
        return "C1"

    def _match_anchor_tier(self, opponent_card: str) -> str | None:
        if self.gate15_record_path is None or not self.gate15_record_path.is_file():
            return None
        g15 = json.loads(self.gate15_record_path.read_text(encoding="utf-8"))
        anchors = (g15.get("peer_set") or {}).get("residual_anchors") or {}
        for tier, paper_id in anchors.items():
            pid = str(paper_id)
            if pid in opponent_card or pid.replace("_", " ") in opponent_card:
                return str(tier)
        return None

    def _rank_reply(self, user_prompt: str) -> dict[str, Any]:
        sections = re.split(r"(?=### \[Paper_\d+\])", user_prompt)
        ids: list[str] = []
        cand: str | None = None
        for sec in sections:
            match = re.match(r"### \[(Paper_\d+)\]", sec)
            if not match:
                continue
            pid = match.group(1)
            ids.append(pid)
            if _CLAIM_TEXT in sec:
                cand = pid
        cand = cand or ids[0]
        others = [pid for pid in ids if pid != cand]
        if any(cid in user_prompt for cid in self.mid_clear_on_claims) and _OP_TOKEN in user_prompt:
            ordered = [cand, *others]
        elif "Verified claims: C2" in user_prompt and _OP_TOKEN in user_prompt:
            ordered = [*others[:4], cand, *others[4:]]
        elif _OP_TOKEN in user_prompt:
            ordered = [*others[:7], cand, *others[7:]]
        else:
            ordered = [cand, *others]
        return {"ranking": ordered, "rationale": "ok"}

    def _duel_reply(self, user_prompt: str) -> dict[str, Any]:
        card_a, _, card_b = user_prompt.partition("=== CARD B ===")
        cand_is_a = "Stability shifts" in card_a
        if _OP_TOKEN not in user_prompt:
            return {"winner": "A" if cand_is_a else "B", "reason": "gate15"}
        if self.duels_by_claim is not None:
            claim_key = self._highest_claim_key(user_prompt)
            tier = self._match_anchor_tier(card_b if cand_is_a else card_a)
            desired = (self.duels_by_claim.get(claim_key) or {}).get(tier or "", "win")
            if desired == "win":
                return {"winner": "A" if cand_is_a else "B", "reason": f"{claim_key}_{tier}_win"}
            return {"winner": "B" if cand_is_a else "A", "reason": f"{claim_key}_{tier}_loss"}
        clears_mid = any(cid in user_prompt for cid in self.mid_clear_on_claims)
        if clears_mid:
            return {"winner": "A" if cand_is_a else "B", "reason": "clears_mid"}
        return {"winner": "B" if cand_is_a else "A", "reason": "misses_mid"}

    def _reply(self, user_prompt: str, system_prompt: str) -> dict[str, Any]:
        extra = [cid for cid in ("C2", "C3") if f"id: {cid}" in user_prompt or f"- {cid}" in user_prompt or f"({cid})" in user_prompt or f"Expanded claim {cid}" in user_prompt]
        claim_txt = _CLAIM_TEXT
        if extra:
            claim_txt = f"{claim_txt} Verified claims: {','.join(extra)}."
        if _OP_TOKEN in user_prompt:
            claim_txt = f"{claim_txt} Operator {_OP_TOKEN} vs placebo {_PL_TOKEN}."
        if "riskiest_assumptions" in user_prompt or "riskiest_assumptions" in system_prompt:
            doc = {**_sample_dossier(claim_txt), "riskiest_assumptions": [{"assumption": "variance", "depends_claims": ["C1"], "probe_kind": "counterexample", "cheapest_test": "ablate", "predictions": {"H0": "vanish", "H1": "flat", "H2": "drop"}, "reconsider_if": "H0", "cost_tier": "low"}]}
            doc["claims"][0]["evidence_status"] = "planned"
            doc["internal_counterfactual_comparisons"][0]["evidence_status"] = "planned"
            return doc
        if "### [Paper_" in user_prompt:
            return self._rank_reply(user_prompt)
        for marker, reply in _EMPTY_ROUTE_REPLIES:
            if marker in user_prompt:
                return dict(reply)
        if "Scoreless" in system_prompt or "routing_hypotheses" in system_prompt:
            return _sample_dossier(claim_txt)
        return self._duel_reply(user_prompt)


class _SimpleDomain2Evaluator(BaseOfflineEvaluator):
    provider = "mock"
    supports_vision = True

    def __init__(self) -> None:
        self.model = "mock:d2"

    def complete_json(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> EvalResponse:
        del kwargs
        for marker, reply in _EMPTY_ROUTE_REPLIES:
            if marker in user_prompt:
                return EvalResponse(self.model, self.provider, json.dumps(reply), dict(reply), 50, 20)
        doc = _sample_dossier(_CLAIM_TEXT)
        found_ids = list(dict.fromkeys(re.findall(r"\\paragraph\{(C\d+)\}", user_prompt)))
        if found_ids:
            doc["claims"] = [
                {"id": cid, "statement": f"Verified {cid}.", "scope": "natural shift", "assumptions": [], "dependencies": ["C1"] if cid != "C1" else [], "source_spans": ["S1"]}
                for cid in found_ids
            ]
            doc["internal_counterfactual_comparisons"] = [
                {"claim_id": cid, "baseline_type": "strong_prior", "baseline_description": "prior", "matched_constraints": "matched", "metric": "mse", "baseline_value": "1.0", "proposed_value": "0.1", "net_delta_summary": "+0.9", "pareto_axes": {"voi_exclusion_note": "ok"}, "source_spans": ["E1"]}
                for cid in found_ids
            ]
        return EvalResponse(self.model, self.provider, json.dumps(doc), doc, 50, 20)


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


class _ExpansionResearchEvaluator(BaseOfflineEvaluator):
    provider = "mock"
    supports_vision = False

    def __init__(self, s5_sources_by_round: dict[int, str] | None = None, *, leak_registration: bool = False, legacy_on_expand: bool = False) -> None:
        self.model = "mock:research-exp"
        self.s5_sources_by_round = s5_sources_by_round or {}
        self.leak_registration = leak_registration
        self.legacy_on_expand = legacy_on_expand
        self.s5_payloads: list[dict[str, Any]] = []

    def complete_json(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> EvalResponse:
        del kwargs
        parsed = self._dispatch(system_prompt, user_prompt)
        return EvalResponse(self.model, self.provider, json.dumps(parsed), parsed, 100, 50, metadata={"cost_usd": 0.004})

    def _s5_reply(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.s5_payloads.append(payload)
        round_r = int(payload.get("round_r", 0))
        is_exp = payload.get("mode") == "expand_verified_claim"
        if is_exp and self.legacy_on_expand:
            return {"probe_spec": {"baseline_target": 1.0, "repro_tolerance": 0.1, "wall_clock_cap_minutes": 5, "contract_delta": 0.1}, "probe_module_source": "def run_baseline(seed):\n    return 1.0\ndef run_probe(seed, split):\n    return 0.5\n"}
        source = self.s5_sources_by_round.get(round_r, _CLEAN_BUNDLE_SOURCE)
        reply: dict[str, Any] = {
            "probe_spec": {
                "regime_spec": {"n": 30, "shift": 0.0},
                "shifted_regime": {"n": 20, "shift": 0.35},
                "contract_delta": 0.1, "loss_kind": "mse",
                "claim_id": "C1",  # intentionally colliding; supervisor must override during expansion
                "seed": 101 + round_r,
            },
            "bundle_source": source,
        }
        if is_exp:
            cid = str(payload["target_claim_id"])
            stmt = f"Expanded {cid} with {_OP_TOKEN}" if self.leak_registration else f"Expanded claim {cid} holds under shifted variance."
            reply["claim_registration"] = {
                "statement": stmt, "scope": "natural shift",
                "depends_on": ["C1"] if cid != "C1" else [],
                "intervention": f"shift probe for {cid}",
                "predictions": {"H0": "flat", "H1": "linear", "H2": "sinusoid"},
                "reconsider_if": "H0",
            }
        return reply

    def _dispatch(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        if "ProposalLedger" in system_prompt:
            return _s3_ledger(json.loads(user_prompt)["cluster_id"])
        if "probe specification" in system_prompt:
            payload, _ = json.JSONDecoder().raw_decode(user_prompt)
            return self._s5_reply(payload)
        if "minimal bijective M2M" in system_prompt:
            return {
                "operator_token": _OP_TOKEN, "placebo_token": _PL_TOKEN,
                "operator_description": "Variance rescaling.", "placebo_description": "Matched control.",
                "severed_causal_path": "high_variance", "structural_operators_added": 1,
                "bounded_scalar_params_added": 1, "complexity_tier": "minimal", "placebo_matched_compute_and_params": True,
            }
        if "full-scale verification module" in system_prompt:
            return {"method_bundle_source": _METHOD_BUNDLE_SOURCE, "regime_spec": {"n": 30, "shift": 0.1}, "shifted_regime": {"n": 20, "shift": 0.5}, "claim_id": "C1"}
        if "publication-ready academic manuscript sections" in system_prompt:
            payload = json.loads(user_prompt)
            keys = [str(k) for k in payload.get("verified_bib_keys") or () if str(k) != "kassis2026scientific"]
            cite = f" \\cite{{{keys[0]}}}" if keys else ""
            return {
                "title": "Expanded Claim Envelope Under Shifted Variance",
                "abstract": "We verify expanded empirical claims under shifted variance with Holm-controlled confirmation.",
                "introduction": f"Prior work establishes baselines{cite}. Our adaptive ratchet expands verified claims monotonically.",
                "related_work": f"Prior work studies statistical shift control{cite}.",
                "method": "We apply a minimal variance-adaptive rescaling operator with matched placebo controls.",
                "experiments": "Sealed full-scale experiments verify all accepted claims under Holm correction.",
                "limitations": "Findings are scoped to the tested shifted regimes.",
                "conclusion": "Monotonic claim expansion yields verified evidence without relaxing statistical thresholds.",
            }
        raise AssertionError(f"Unexpected prompt: {system_prompt[:100]!r}")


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


def _make_spec(
    run_dir: Path,
    tmp_path: Path,
    research_eval: _ExpansionResearchEvaluator,
    d1_eval: BaseOfflineEvaluator,
    *,
    claim_expansion: bool = True,
    max_clusters_tried: int = 1,
) -> ControllerRunSpec:
    return ControllerRunSpec(
        run_dir=run_dir, runtime_config=_unattended_runtime(tmp_path / "ext_registry"),
        outer_policy=OuterPolicy(max_test_expansion_forks=2, max_clusters_tried=max_clusters_tried), auto_seal=True, unattended_enabled=True, no_dwell=True,
        target_p_accept=0.75, evaluator_model="gpt-4.1", research_model="mock:research",
        sealed_model="codex:gpt-6.3-astra", refs_dir=_make_disjoint_refs(tmp_path, "refs_d1"),
        sealed_refs_dir=_make_disjoint_refs(tmp_path, "refs_d3"),
        research_evaluator=research_eval, domain1_evaluator=d1_eval, domain2_evaluator=_SimpleDomain2Evaluator(),
        manuscript_hooks=_make_audit_hooks(), sealed_eval_cmd_runner=_make_sealed_runner(),
        falsification_config=FalsificationConfig(falsifier_mode="off"),
        claim_expansion=claim_expansion,
    )


def test_full_multi_round_claim_expansion_r0_r1_r2_to_s14(tmp_path: Path) -> None:
    run_dir = tmp_path / "multi_round"
    _init_run(run_dir, "ce-r012")
    cluster_dir = run_dir / "clusters" / "CL-001"
    research_eval = _ExpansionResearchEvaluator()
    d1_eval = _RoundAwareDomain1Evaluator(
        mid_clear_on_claims=frozenset({"C3"}),
        duels_by_claim={
            "C1": {"low": "win", "mid": "loss", "high": "loss"},
            "C2": {"low": "win", "mid": "win", "high": "loss"},
            "C3": {"low": "win", "mid": "win", "high": "win"},
        },
        gate15_record_path=cluster_dir / "Gate_1_5_Pre_Probe_record.json",
    )
    res = ResearchController(_make_spec(run_dir, tmp_path, research_eval, d1_eval)).run()
    assert res.exit_code == int(ExitCode.OK)
    assert res.final_state is FsmState.T_COMPLETED_SEALED
    assert len(research_eval.s5_payloads) == 3

    # Verify method-blind S5 re-entry and 3-zone expansion_goal progression (rescue_mid -> compound_to_high).
    for round_r, target_cid, goal in ((1, "C2", "rescue_mid"), (2, "C3", "compound_to_high")):
        pld = research_eval.s5_payloads[round_r]
        assert pld["mode"] == "expand_verified_claim"
        assert pld["expansion_goal"] == goal
        assert pld["round_r"] == round_r and pld["target_claim_id"] == target_cid
        assert isinstance(pld["gate45_feedback"]["anchor_duels"], dict)
        serialized = json.dumps(pld)
        assert _OP_TOKEN not in serialized and _PL_TOKEN not in serialized
    assert research_eval.s5_payloads[1]["accepted_expansion_claims"] == []
    assert [c["claim_id"] for c in research_eval.s5_payloads[2]["accepted_expansion_claims"]] == ["C2"]
    assert research_eval.s5_payloads[1]["gate45_feedback"]["anchor_duels"]["low"] == "win"
    assert research_eval.s5_payloads[2]["gate45_feedback"]["anchor_duels"]["high"] == "loss"

    env = load_verified_envelope(cluster_dir / "verified_envelope.json")
    assert [c.claim_id for c in env.claims] == ["C1", "C2", "C3"]
    assert env.round_r == 2 and env.gate45_score == 1.0
    assert (cluster_dir / "gate45_accepted_record.json").is_file()

    # E1 stays immutable is_primary=True; C2/C3 and E_YNEW_R1/R2 are published.
    ledger = yaml.safe_load((cluster_dir / "proposal_ledger.yaml").read_text(encoding="utf-8"))
    assert [c["id"] for c in ledger["claims"]] == ["C1", "C2", "C3"]
    primaries = [e for e in ledger["experiments"] if e.get("is_primary")]
    assert len(primaries) == 1 and primaries[0]["exp_id"] == "E1"
    assert {"E_YNEW_R1", "E_YNEW_R2"}.issubset({e["exp_id"] for e in ledger["experiments"]})

    # S12 contract binds envelope & sealed Gate 1.5 digest; S13/S14 cover all 3 claims.
    contract = json.loads((cluster_dir / "research_contract.json").read_text(encoding="utf-8"))
    g15 = json.loads((cluster_dir / "Gate_1_5_Pre_Probe_record.json").read_text(encoding="utf-8"))
    assert contract["epochs"]["epoch_1_5"]["registered_contract_digest"] == g15["registered_contract_digest"]
    assert contract["epochs"]["epoch_4_5"]["verified_envelope_sha256"] == env.envelope_sha256
    assert contract["epochs"]["epoch_4_8"]["allowed_claim_envelope"] == ["C1", "C2", "C3"]
    scale_art = json.loads((cluster_dir / "scale" / "scale_artifacts.json").read_text(encoding="utf-8"))
    assert set(scale_art["receipt_numbers"].keys()) == {"C1", "C2", "C3"}
    assert scale_art["passed"] is True
    assert set(scale_art["holm_accepted"]) == {"C1", "C2", "C3"}
    manifest = json.loads((run_dir / "manuscript" / "build_manifest.json").read_text(encoding="utf-8"))
    assert manifest["pre_audit"]["passed"] is True

    # Verify per-round D1 checkpoints stay strictly distinct (r0 vs r1 vs r2).
    d1_dir = run_dir / "caches" / "domain1_proposal_check"
    assert (d1_dir / "d1_CL-001_r0.jsonl").is_file()
    assert (d1_dir / "d1_CL-001_r1.jsonl").is_file()
    assert (d1_dir / "d1_CL-001_r2.jsonl").is_file()


def test_weak_fast_kill_low_loss_stops_at_zero_rounds(tmp_path: Path) -> None:
    run_dir = tmp_path / "weak_fast_kill"
    _init_run(run_dir, "ce-weak")
    cluster_dir = run_dir / "clusters" / "CL-001"
    research_eval = _ExpansionResearchEvaluator()
    d1_eval = _RoundAwareDomain1Evaluator(
        mid_clear_on_claims=frozenset({"C9"}),
        duels_by_claim={"C1": {"low": "loss", "mid": "loss", "high": "loss"}},
        gate15_record_path=cluster_dir / "Gate_1_5_Pre_Probe_record.json",
    )
    res = ResearchController(_make_spec(run_dir, tmp_path, research_eval, d1_eval)).run()
    assert res.final_state is FsmState.T_DIAGNOSTIC_NOTE
    assert len(research_eval.s5_payloads) == 1
    env = load_verified_envelope(cluster_dir / "verified_envelope.json")
    assert [c.claim_id for c in env.claims] == ["C1"]


def test_rescue_cap_one_round_s9_fail_routes_s11a_preserving_c1_zero_ecl(tmp_path: Path) -> None:
    run_dir = tmp_path / "rescue_s9_fail"
    _init_run(run_dir, "ce-s9rescue")
    cluster_dir = run_dir / "clusters" / "CL-001"
    research_eval = _ExpansionResearchEvaluator(s5_sources_by_round={1: _FAIL_CONFIRM_BUNDLE_SOURCE})
    d1_eval = _RoundAwareDomain1Evaluator(
        mid_clear_on_claims=frozenset({"C9"}),
        duels_by_claim={"C1": {"low": "win", "mid": "loss", "high": "loss"}},
        gate15_record_path=cluster_dir / "Gate_1_5_Pre_Probe_record.json",
    )
    res = ResearchController(_make_spec(run_dir, tmp_path, research_eval, d1_eval)).run()
    assert res.final_state is FsmState.T_DIAGNOSTIC_NOTE
    assert len(research_eval.s5_payloads) == 2
    env = load_verified_envelope(cluster_dir / "verified_envelope.json")
    assert [c.claim_id for c in env.claims] == ["C1"]
    assert (cluster_dir / "probe" / "commitments" / "round_0" / "wave_commitment.json").is_file()
    mem = EpistemicMemory(run_dir)
    assert not mem.ecl_path.exists()
    assert mem.erl_path.is_file() and mem.erl_path.read_text(encoding="utf-8").strip()


def test_compounding_s9_failure_promotes_e_best_losslessly_to_s17(tmp_path: Path) -> None:
    run_dir = tmp_path / "compound_s9_fail"
    _init_run(run_dir, "ce-compfail")
    cluster_dir = run_dir / "clusters" / "CL-001"
    research_eval = _ExpansionResearchEvaluator(s5_sources_by_round={1: _FAIL_CONFIRM_BUNDLE_SOURCE})
    d1_eval = _RoundAwareDomain1Evaluator(
        mid_clear_on_claims=frozenset({"C1"}),
        duels_by_claim={"C1": {"low": "win", "mid": "win", "high": "loss"}},
        gate15_record_path=cluster_dir / "Gate_1_5_Pre_Probe_record.json",
    )
    res = ResearchController(_make_spec(run_dir, tmp_path, research_eval, d1_eval)).run()
    assert res.exit_code == int(ExitCode.OK)
    assert res.final_state is FsmState.T_COMPLETED_SEALED
    assert len(research_eval.s5_payloads) == 2
    assert research_eval.s5_payloads[1]["expansion_goal"] == "compound_to_high"
    env = load_verified_envelope(cluster_dir / "verified_envelope.json")
    assert [c.claim_id for c in env.claims] == ["C1"]
    assert (cluster_dir / "gate45_accepted_record.json").is_file()
    assert (cluster_dir / "probe" / "accepted" / "y_new_result.json").is_file()
    scale_art = json.loads((cluster_dir / "scale" / "scale_artifacts.json").read_text(encoding="utf-8"))
    assert list(scale_art["receipt_numbers"].keys()) == ["C1"]
    mem = EpistemicMemory(run_dir)
    assert not mem.ecl_path.exists() and mem.erl_path.is_file()


def test_strong_winner_high_win_takes_profit_in_zero_extra_rounds(tmp_path: Path) -> None:
    run_dir = tmp_path / "take_profit"
    _init_run(run_dir, "ce-tp")
    cluster_dir = run_dir / "clusters" / "CL-001"
    research_eval = _ExpansionResearchEvaluator()
    d1_eval = _RoundAwareDomain1Evaluator(
        mid_clear_on_claims=frozenset({"C1"}),
        duels_by_claim={"C1": {"low": "win", "mid": "win", "high": "win"}},
        gate15_record_path=cluster_dir / "Gate_1_5_Pre_Probe_record.json",
    )
    res = ResearchController(_make_spec(run_dir, tmp_path, research_eval, d1_eval)).run()
    assert res.final_state is FsmState.T_COMPLETED_SEALED
    assert len(research_eval.s5_payloads) == 1
    env = load_verified_envelope(cluster_dir / "verified_envelope.json")
    assert [c.claim_id for c in env.claims] == ["C1"] and env.gate45_score == 1.0


def test_three_zone_fsm_stop_out_budget_gate_and_h2_pause(tmp_path: Path) -> None:
    policy = OuterPolicy(max_test_expansion_forks=2, llm_cost_usd_probe=10.0, probe_gpu_hours_cap=4.0)
    winner_cluster = {
        "claim_expansion_enabled": True, "claim_expansion_active": True, "claim_attempt_r": 1,
        "test_expansion_forks_used": 1, "contract_revision": 3, "method_unlocked": False,
        "operator_lock_sha256": "abc123", "mid_cleared_best": True,
        "reopen_gate_4_5_active": False, "objection_closure_retries_used": 0,
    }
    # Carbon P0-2: any stop/fatal/regression/hold during compounding promotes E_best -> S12 and restores method_unlocked.
    for ev in (
        DomainEvent("GATE_4_5_RESULT", {"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ["realized_did_not_clear_mid"]}),
        DomainEvent("GATE_4_5_RESULT", {"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ["envelope_ratchet_fallback_s11a"]}),
        DomainEvent("GATE_4_5_RESULT", {"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ["cbe_blocked_fatal"]}),
        DomainEvent("GATE_4_5_RESULT", {"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ["h_filter_thesis_fatal"]}),
        DomainEvent("GATE_4_5_RESULT", {"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ["open_addressable_objections"]}),
        DomainEvent("GATE_4_5_RESULT", {"routing_decision": "hold"}),
        DomainEvent("GATE_4_5_RESULT", {"routing_decision": "null_diagnostic_reuse"}),
    ):
        st = RunState("r", "l", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S10_GATE_4_5_EVAL, active_cluster_id="CL-1", clusters={"CL-1": dict(winner_cluster)})
        out = transition(st, ev, policy)
        assert out.next_state.fsm_state is FsmState.S12_CONTRACT_LOCK
        assert out.next_state.clusters["CL-1"]["method_unlocked"] is True
        assert out.next_state.clusters["CL-1"]["claim_expansion_active"] is False

    # INTERACTIVE_SCIENTIST mode pauses at H2 with return_state=S12_CONTRACT_LOCK and resumes cleanly.
    st_int = RunState("r", "l", OperatingMode.INTERACTIVE_SCIENTIST, FsmState.S10_GATE_4_5_EVAL, active_cluster_id="CL-1", clusters={"CL-1": dict(winner_cluster)})
    paused = transition(st_int, DomainEvent("GATE_4_5_RESULT", {"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ["envelope_ratchet_fallback_s11a"]}), policy)
    assert paused.next_state.fsm_state is FsmState.WAIT_HUMAN
    assert paused.next_state.pending_checkpoint == "H2"
    assert paused.next_state.return_state is FsmState.S12_CONTRACT_LOCK
    resumed = transition(paused.next_state, DomainEvent("HUMAN_OVERRIDE", {"checkpoint": "H2", "action": "scale_up"}), policy)
    assert resumed.next_state.fsm_state is FsmState.S12_CONTRACT_LOCK

    # Budget-tight stop-out skips compounding when USD >= 70%, GPU >= 70%, or budget_headroom_ok=False.
    r0_cluster = {**winner_cluster, "claim_expansion_active": False, "claim_attempt_r": 0, "test_expansion_forks_used": 0, "mid_cleared_best": False}
    high_loss_ev = DomainEvent("GATE_4_5_RESULT", {"routing_decision": "pass_to_full_scale", "anchor_duels": {"low": "win", "mid": "win", "high": "loss"}})
    for usd, gpu, flag in ((7.0, 0.0, True), (0.0, 2.8, True), (0.0, 0.0, False)):
        st_b = RunState("r", "l", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S10_GATE_4_5_EVAL, active_cluster_id="CL-1", budget_usd_spent=usd, budget_gpu_hours_spent=gpu, clusters={"CL-1": dict(r0_cluster)})
        ev_b = DomainEvent(high_loss_ev.kind, {**high_loss_ev.payload, "budget_headroom_ok": flag})
        out_b = transition(st_b, ev_b, policy)
        assert out_b.next_state.fsm_state is FsmState.S12_CONTRACT_LOCK
        assert out_b.next_state.clusters["CL-1"]["mid_cleared_best"] is True

    # Carbon P1-4: rejected r>=1 Gate 4.5 restores live Gate 4.5 record from gate45_accepted_record.json.
    from cbe.runtime.autonomous_stages import _sync_gate45_accepted_artifacts

    cl_dir = tmp_path / "restore_g45" / "CL-1"
    cl_dir.mkdir(parents=True, exist_ok=True)
    accepted_rec = {"routing_decision": "pass_to_full_scale", "round": 0}
    live_g45 = cl_dir / "Gate_4_5_Post_Probe_ScaleUp_record.json"
    accepted_g45 = cl_dir / "gate45_accepted_record.json"
    atomic_write_json(accepted_g45, accepted_rec)
    atomic_write_json(live_g45, {"routing_decision": "stop_as_diagnostic_note", "round": 1})
    st_r1 = RunState("r", "l", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S10_GATE_4_5_EVAL, active_cluster_id="CL-1", clusters={"CL-1": dict(winner_cluster)})
    _sync_gate45_accepted_artifacts(st_r1, cl_dir, 1, {"routing_decision": "stop_as_diagnostic_note"}, None)
    assert json.loads(live_g45.read_text(encoding="utf-8")) == accepted_rec


def test_s9_5_idempotent_replay_and_tamper_rejection(tmp_path: Path) -> None:
    policy = OuterPolicy(max_test_expansion_forks=2)
    lock_path = tmp_path / "m2m_operator_lock.json"
    op_sha = canonical_json_sha256({"operator_token": _OP_TOKEN, "placebo_token": _PL_TOKEN})
    atomic_write_json(lock_path, {"operator_token": _OP_TOKEN, "placebo_token": _PL_TOKEN, "lock_sha256": op_sha})
    assert load_operator_lock_file(lock_path).lock_sha256 == op_sha

    atomic_write_json(lock_path, {"operator_token": "TamperedOp", "placebo_token": _PL_TOKEN, "lock_sha256": op_sha})
    with pytest.raises(ContractError, match="digest mismatch"):
        load_operator_lock_file(lock_path)

    s95 = RunState(
        "r", "l", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S9_5_M2M_PREP, active_cluster_id="CL-1",
        clusters={"CL-1": {"claim_expansion_enabled": True, "test_expansion_forks_used": 0, "contract_revision": 1, "method_unlocked": False, "operator_lock_sha256": None}},
    )
    first = transition(s95, DomainEvent("M2M_OPERATOR_LOCKED", {"m2m_lock_sha256": op_sha}), policy)
    assert first.next_state.clusters["CL-1"]["test_expansion_forks_used"] == 0
    assert first.next_state.clusters["CL-1"]["contract_revision"] == 2

    reentry = first.next_state
    reentry.fsm_state = FsmState.S9_5_M2M_PREP
    replay = transition(reentry, DomainEvent("M2M_OPERATOR_LOCKED", {"m2m_lock_sha256": op_sha}), policy)
    assert replay.next_state.clusters["CL-1"]["test_expansion_forks_used"] == 0
    assert replay.next_state.clusters["CL-1"]["contract_revision"] == 2
    with pytest.raises(ContractError, match="mismatch"):
        transition(reentry, DomainEvent("M2M_OPERATOR_LOCKED", {"m2m_lock_sha256": "deadbeef" * 8}), policy)


def test_s5_expansion_rejects_operator_leak_in_registration_and_legacy_probe(tmp_path: Path) -> None:
    run_dir = tmp_path / "reg_leak"
    _init_run(run_dir, "ce-regleak")
    d1_leak = _RoundAwareDomain1Evaluator(
        mid_clear_on_claims=frozenset({"C9"}),
        duels_by_claim={"C1": {"low": "win", "mid": "loss", "high": "loss"}},
        gate15_record_path=run_dir / "clusters" / "CL-001" / "Gate_1_5_Pre_Probe_record.json",
    )
    with pytest.raises(IsolationViolationError, match="leak"):
        ResearchController(_make_spec(run_dir, tmp_path / "a", _ExpansionResearchEvaluator(leak_registration=True), d1_leak)).run()

    run_dir2 = tmp_path / "legacy_exp"
    _init_run(run_dir2, "ce-legacy")
    d1_legacy = _RoundAwareDomain1Evaluator(
        mid_clear_on_claims=frozenset({"C9"}),
        duels_by_claim={"C1": {"low": "win", "mid": "loss", "high": "loss"}},
        gate15_record_path=run_dir2 / "clusters" / "CL-001" / "Gate_1_5_Pre_Probe_record.json",
    )
    with pytest.raises(ContractError, match="bundle_source"):
        ResearchController(_make_spec(run_dir2, tmp_path / "b", _ExpansionResearchEvaluator(legacy_on_expand=True), d1_legacy)).run()


def test_fatal_domain1_condition_cannot_be_overridden_by_high_ratchet_score(tmp_path: Path) -> None:
    run_dir = tmp_path / "fatal_veto"
    cluster_dir = run_dir / "clusters" / "CL-001"
    cluster_dir.mkdir(parents=True, exist_ok=True)
    parent = build_verified_envelope("CL-001", "a" * 64, (VerifiedClaimReceipt("C1", 0.5, 0.001, "1" * 64, 0),), 0.2)
    save_verified_envelope(cluster_dir / "verified_envelope.json", parent)
    c2 = VerifiedClaimReceipt("C2", 0.9, 0.001, "2" * 64, 1)
    req = Gate45CacheRequest(run_dir, cluster_dir, "CL-001", "anc-fatal", "a" * 64, round_r=1, forks_remaining=1, new_claims=(c2,), parent_c1_effect=0.5, regime_b_score=1.9)

    def _fatal_invoke() -> tuple[dict[str, Any], StageOutcome]:
        rec = {"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ["h_filter_thesis_fatal"], "cbe_blocked_reasons": ["non_addressable_objection"]}
        return rec, StageOutcome("GATE_4_5_RESULT", dict(rec))

    out, decision = evaluate_gate45_with_cache(req, _fatal_invoke)
    assert decision is not None and not decision.accepted and "DOMAIN1_FATAL_VETO" in decision.reason_codes
    guarded = _apply_gate45_ratchet_outcome(out, decision)
    assert guarded.payload["routing_decision"] == "stop_as_diagnostic_note"
    assert "h_filter_thesis_fatal" in guarded.payload["failed_conditions"]
    assert load_verified_envelope(cluster_dir / "verified_envelope.json").envelope_sha256 == parent.envelope_sha256


def test_ordinal_score_tiebreaker_and_standalone_cli_gate_guard(tmp_path: Path) -> None:
    low_rec = {"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ["realized_did_not_clear_mid"], "value_bracket": {"realized": {"listwise_pos": "5/11", "anchor_duels": {"low": "loss", "mid": "loss", "high": "loss"}}}}
    mid_rec = {"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ["realized_did_not_clear_mid"], "value_bracket": {"realized": {"listwise_pos": "5/11", "anchor_duels": {"low": "win", "mid": "undetermined", "high": "loss"}}}}
    top_mid_fail = {"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ["realized_did_not_clear_mid"], "value_bracket": {"realized": {"listwise_pos": "1/11", "anchor_duels": {"low": "win", "mid": "win", "high": "win"}}}}
    mid_pass_high_loss = {"routing_decision": "pass_to_full_scale", "failed_conditions": [], "value_bracket": {"realized": {"listwise_pos": "5/11", "anchor_duels": {"low": "win", "mid": "win", "high": "loss"}}}}
    high_win = {"routing_decision": "pass_to_full_scale", "failed_conditions": [], "value_bracket": {"realized": {"listwise_pos": "1/11", "anchor_duels": {"low": "win", "mid": "win", "high": "win"}}}}
    assert 0.0 < _extract_gate45_score(low_rec) < _extract_gate45_score(mid_rec) < _extract_gate45_score(top_mid_fail) < 0.5 <= _extract_gate45_score(mid_pass_high_loss) < 1.0 == _extract_gate45_score(high_win)
    duel_only_low = {"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ["realized_did_not_clear_mid"], "value_bracket": {"realized": {"anchor_duels": {"low": "loss", "mid": "loss", "high": "loss"}}}}
    duel_only_win = {"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ["realized_did_not_clear_mid"], "value_bracket": {"realized": {"anchor_duels": {"low": "win", "mid": "tie", "high": "lose"}}}}
    assert 0.0 == _extract_gate45_score(duel_only_low) < _extract_gate45_score(duel_only_win) < 0.5
    legacy_none_high = {"routing_decision": "pass_to_full_scale", "failed_conditions": [], "value_bracket": {"realized": {"anchor_duels": {"low": None, "mid": None, "high": None}}}}
    assert _extract_gate45_score(legacy_none_high) == 1.0

    # Standalone `cbe gate` must reject Gate 4.5 when claim_expansion_enabled=True.
    run_dir = tmp_path / "cli_guard"
    store = _init_run(run_dir, "cli-guard")
    state = store.load_state()
    state.fsm_state = FsmState.S10_GATE_4_5_EVAL
    state.active_cluster_id = "CL-001"
    state.clusters["CL-001"] = {"claim_expansion_enabled": True}
    store.save_state(state)
    ledger_path = run_dir / "ledger.yaml"
    ledger_path.write_text("dummy: true\n", encoding="utf-8")
    peers_path = run_dir / "peers.json"
    peers_path.write_text("[]", encoding="utf-8")
    rc = cli_main(["gate", "--run-dir", str(run_dir), "--ledger-file", str(ledger_path), "--peers-file", str(peers_path), "--model", "mock"])
    assert rc != int(ExitCode.OK)


def test_registry_reverse_overlap_guard_and_s13_s14_fail_closed(tmp_path: Path) -> None:
    reg = CumulativeConfirmRegistry(tmp_path / "confirm_registry.json")
    reg.verify_and_register_confirm(0, ("row-a", "row-b"))
    with pytest.raises(IsolationViolationError, match="overlaps"):
        reg.register_explore(("row-b", "row-c"))

    # S14 must NOT false-pass when C2 is absent and its float appears on an unrelated line.
    bad_s14 = run_s14_deterministic_pre_audit(
        S14PreAuditRequest("Claim C1 effect=0.5000.\nUnrelated appendix constant 0.7777.", frozenset(), {"C1": 0.5, "C2": 0.7777})
    )
    assert not bad_s14.passed and bad_s14.float_mismatches == ("C2",)

    # S13 multi-claim method wave reports passed=False when verification fails.
    run_dir = tmp_path / "s13_fail"
    _init_run(run_dir, "s13-fail")
    wave = run_paper_method_wave(
        MethodWaveSpec(
            cluster_dir=run_dir / "clusters" / "CL-001", run_dir=run_dir,
            method_source=_METHOD_FAIL_BUNDLE_SOURCE, regime_spec={"n": 30, "shift": 0.1},
            shifted_regime={"n": 20, "shift": 0.5}, claim_ids=("C1", "C2"), controller_secret=b"sec-s13-fail",
        )
    )
    assert wave["passed"] is False and set(wave["receipt_numbers"].keys()) == {"C1", "C2"}


def test_transactional_rollback_parent_c1_degradation_and_ledger_cache_invalidation(tmp_path: Path) -> None:
    run_dir = tmp_path / "ratchet_guards"
    cluster_dir = run_dir / "clusters" / "CL-001"
    (cluster_dir / "probe" / "confirm_work_r0").mkdir(parents=True, exist_ok=True)
    parent = build_verified_envelope("CL-001", "a" * 64, (VerifiedClaimReceipt("C1", 10.0, 0.001, "1" * 64, 0),), 0.4)
    save_verified_envelope(cluster_dir / "verified_envelope.json", parent)
    # Simulate tampered round-0 confirm_artifact.json (digest mismatch) -> ContractError.
    atomic_write_json(cluster_dir / "probe" / "confirm_work_r0" / "confirm_artifact.json", {"claim_id": "C1", "directional_effect": 8.0})
    from cbe.runtime.autonomous_stages import _resolve_parent_c1_effect

    with pytest.raises(ContractError, match="digest mismatch"):
        _resolve_parent_c1_effect(cluster_dir, round_r=1)
    # Valid round-0 artifact digest with explicit degraded parent_c1_reverified_effect -> PARENT_CLAIM_DEGRADED.
    r0_art = cluster_dir / "probe" / "confirm_work_r0" / "confirm_artifact.json"
    import hashlib as _hl

    r0_sha = _hl.sha256(r0_art.read_bytes()).hexdigest()
    parent_real = build_verified_envelope("CL-001", "a" * 64, (VerifiedClaimReceipt("C1", 10.0, 0.001, r0_sha, 0),), 0.4)
    save_verified_envelope(cluster_dir / "verified_envelope.json", parent_real)
    atomic_write_json(cluster_dir / "probe" / "y_new_result.json", {"round_r": 1, "parent_c1_reverified_effect": 8.0})
    c1_eff = _resolve_parent_c1_effect(cluster_dir, round_r=1)
    assert c1_eff == 8.0
    c2 = VerifiedClaimReceipt("C2", 5.0, 0.001, "2" * 64, 1)
    req = Gate45CacheRequest(run_dir, cluster_dir, "CL-001", "anc-deg", "a" * 64, round_r=1, forks_remaining=1, new_claims=(c2,), parent_c1_effect=c1_eff, regime_b_score=0.9)
    _, decision = evaluate_gate45_with_cache(req, lambda: ({"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ["realized_did_not_clear_mid"]}, StageOutcome("GATE_4_5_RESULT", {"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ("realized_did_not_clear_mid",)})))
    assert decision is not None and not decision.accepted and "PARENT_CLAIM_DEGRADED" in decision.reason_codes
    assert load_verified_envelope(cluster_dir / "verified_envelope.json").envelope_sha256 == parent_real.envelope_sha256

    # Stale round-0 cache invalidation when accepted ledger changes.
    ledger_path = cluster_dir / "proposal_ledger.yaml"
    ledger_path.write_text(yaml.safe_dump(_s3_ledger("CL-001")), encoding="utf-8")
    peers_path = cluster_dir / "peers.json"
    peers_path.write_text("[]", encoding="utf-8")
    from cbe.runtime.autonomous_stages import _build_gate45_cache_request

    state = RunState("r", "l", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S10_GATE_4_5_EVAL, active_cluster_id="CL-001", clusters={"CL-001": {"claim_expansion_enabled": False, "test_expansion_forks_used": 0}})

    class _Ctx:
        outer_policy = OuterPolicy()
        def __init__(self, rd: Path) -> None:
            self.run_dir = rd

    req1 = _build_gate45_cache_request(state, _Ctx(run_dir), cluster_dir, {"gate": "1.5"})
    ledger_modified = _s3_ledger("CL-001")
    ledger_modified["claims"][0]["statement"] = "Changed claim statement."
    ledger_path.write_text(yaml.safe_dump(ledger_modified), encoding="utf-8")
    req2 = _build_gate45_cache_request(state, _Ctx(run_dir), cluster_dir, {"gate": "1.5"})
    assert req1.anchor_sha256 != req2.anchor_sha256

    # Duplicate explore artifact_sha256 matching primary E1 must NOT be appended as E2.
    from cbe.runtime.autonomous_stages import _stage_candidate_expansion_ledger

    exp_dir = run_dir / "exp_dedup"
    cl_dedup = exp_dir / "clusters" / "CL-001"
    (cl_dedup / "probe").mkdir(parents=True, exist_ok=True)
    e1_sha = "e" * 64
    base_ledger = _s3_ledger("CL-001")
    base_ledger["experiments"][0].update({
        "evidence_status": "measured", "gate_b_state": "PERSISTENT",
        "measured_effect": 2.5, "artifact_sha256": e1_sha, "replication_passed": True,
    })
    (cl_dedup / "proposal_ledger.yaml").write_text(yaml.safe_dump(base_ledger), encoding="utf-8")
    atomic_write_json(cl_dedup / "probe" / "observation_result.json", {"artifact_sha256": e1_sha, "gate_b_state": "PERSISTENT", "measured_effect": 2.5, "replication_passed": True})
    exp_state = RunState("r", "l", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S9_VERIFY_Y_NEW, active_cluster_id="CL-001", clusters={"CL-001": {"claim_expansion_enabled": True, "claim_expansion_active": True, "claim_attempt_r": 1, "contract_revision": 3}})
    cand_path = _stage_candidate_expansion_ledger(cl_dedup, exp_state, 1, {"claim_id": "C2", "artifact_sha256": "f" * 64, "directional_effect": 3.0}, {"mdl_gain_bps": 1.0})
    cand_doc = yaml.safe_load(cand_path.read_text(encoding="utf-8"))
    assert [e["artifact_sha256"] for e in cand_doc["experiments"]].count(e1_sha) == 1


def test_p0_expansion_failure_preserves_parent_method_unlock_and_r0_cbe_blocked_fatal() -> None:
    policy = OuterPolicy(max_test_expansion_forks=2, max_setup_env_swaps=0, max_sci_debug_retries=0, max_power_topups=0)
    base_cluster = {
        "claim_expansion_enabled": True, "claim_expansion_active": True, "claim_attempt_r": 1,
        "test_expansion_forks_used": 1, "contract_revision": 3, "method_unlocked": True,
        "operator_lock_sha256": "abc123", "setup_env_swaps_used": 0, "sci_debug_used": 0,
        "power_topup_used": 0, "split_probes_used": 0, "objection_closure_retries_used": 0,
        "reopen_gate_4_5_active": False, "debug_by_probe_id": {}, "power_by_probe_id": {},
        "gate15_null_diagnostic_passed": False,
    }
    # Rescue mode caps at 1 round: claim_attempt_r=0 retries once; claim_attempt_r=1 routes straight to S11A.
    for state_enum, ev in (
        (FsmState.S6_S0_FLIGHT_CHECK, DomainEvent("ENV_ABORT", {})),
        (FsmState.S7_OBSERVE, DomainEvent("OBSERVATION_RECORDED", {"gate_b_state": "INVALID"})),
        (FsmState.S7_OBSERVE, DomainEvent("OBSERVATION_RECORDED", {"gate_b_state": "UNDERPOWERED"})),
        (FsmState.S10_GATE_4_5_EVAL, DomainEvent("GATE_4_5_RESULT", {"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ["h_filter_thesis_fatal"]})),
    ):
        st_r0 = RunState("r", "l", OperatingMode.BOUNDED_AUTONOMOUS, state_enum, active_cluster_id="CL-1", clusters={"CL-1": {**base_cluster, "claim_attempt_r": 0, "test_expansion_forks_used": 0}})
        retry_out = transition(st_r0, ev, policy)
        assert retry_out.next_state.fsm_state is FsmState.S5_SYNTHESIZE
        assert retry_out.next_state.clusters["CL-1"]["method_unlocked"] is False
        assert retry_out.next_state.clusters["CL-1"]["claim_attempt_r"] == 1

        st_r1 = RunState("r", "l", OperatingMode.BOUNDED_AUTONOMOUS, state_enum, active_cluster_id="CL-1", clusters={"CL-1": dict(base_cluster)})
        stop_out = transition(st_r1, ev, policy)
        assert stop_out.next_state.fsm_state is FsmState.S11A_DIAG_NOTE
        assert stop_out.next_state.clusters["CL-1"]["method_unlocked"] is False

        st_best = RunState("r", "l", OperatingMode.BOUNDED_AUTONOMOUS, state_enum, active_cluster_id="CL-1", clusters={"CL-1": {**base_cluster, "mid_cleared_best": True}})
        best_out = transition(st_best, ev, policy)
        assert best_out.next_state.fsm_state is FsmState.S12_CONTRACT_LOCK
        assert best_out.next_state.clusters["CL-1"]["method_unlocked"] is True

    # P0-5: S9.5 re-entry restores method_unlocked=True after verifying lock digest.
    s95 = RunState("r", "l", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S9_5_M2M_PREP, active_cluster_id="CL-1", clusters={"CL-1": {**base_cluster, "method_unlocked": False}})
    re = transition(s95, DomainEvent("M2M_OPERATOR_LOCKED", {"m2m_lock_sha256": "abc123"}), policy)
    assert re.next_state.fsm_state is FsmState.S10_GATE_4_5_EVAL
    assert re.next_state.clusters["CL-1"]["method_unlocked"] is True

    # P0-1: r==0 cbe_blocked_reasons appends cbe_blocked_fatal so FSM archives fatally instead of S11A.
    blocked_out = _apply_gate45_ratchet_outcome(
        StageOutcome("GATE_4_5_RESULT", {"routing_decision": "stop_as_diagnostic_note", "failed_conditions": (), "cbe_blocked_reasons": ("non_addressable",)}),
        None,
    )
    assert blocked_out.payload["routing_decision"] == "stop_as_diagnostic_note"
    env_r0 = build_verified_envelope("CL-1", "a" * 64, (VerifiedClaimReceipt("C1", 1.0, 0.001, "1" * 64, 0),), 0.2)
    from cbe.runtime.claim_expansion import RatchetDecision

    blocked_r0 = _apply_gate45_ratchet_outcome(
        StageOutcome("GATE_4_5_RESULT", {"routing_decision": "stop_as_diagnostic_note", "failed_conditions": (), "cbe_blocked_reasons": ("non_addressable",)}),
        RatchetDecision(False, env_r0, "S11A_DIAG_NOTE", ("DOMAIN1_FATAL_VETO",)),
    )
    assert "cbe_blocked_fatal" in blocked_r0.payload["failed_conditions"]
    s10_r0 = RunState("r", "l", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S10_GATE_4_5_EVAL, active_cluster_id="CL-1", clusters={"CL-1": {**base_cluster, "claim_expansion_active": False, "claim_attempt_r": 0}})
    fatal_arch = transition(s10_r0, DomainEvent("GATE_4_5_RESULT", blocked_r0.payload), policy)
    assert fatal_arch.next_state.fsm_state is FsmState.S2_PORTFOLIO_SELECT
    assert fatal_arch.next_state.clusters["CL-1"]["status"] == "C_ARCHIVED_GATE45_FATAL"


def test_p0_ratchet_crash_resume_idempotency_and_p1_s14_comment_strip_and_s13_seed(tmp_path: Path) -> None:
    # P0-2: crash-after-envelope-write resume at round_r=1 returns accepted parent without re-ratcheting.
    run_dir = tmp_path / "resume_idem"
    cluster_dir = run_dir / "clusters" / "CL-001"
    cluster_dir.mkdir(parents=True, exist_ok=True)
    c1 = VerifiedClaimReceipt("C1", 1.0, 0.001, "1" * 64, 0)
    c2 = VerifiedClaimReceipt("C2", 2.0, 0.001, "2" * 64, 1)
    env_r1 = build_verified_envelope("CL-001", "a" * 64, (c1, c2), 0.75)
    save_verified_envelope(cluster_dir / "verified_envelope.json", env_r1)
    req = Gate45CacheRequest(run_dir, cluster_dir, "CL-001", "anc-idem", "a" * 64, round_r=1, forks_remaining=1, new_claims=(c2,), parent_c1_effect=1.0, regime_b_score=0.75)
    _, decision = evaluate_gate45_with_cache(req, lambda: ({"routing_decision": "pass_to_full_scale", "failed_conditions": []}, StageOutcome("GATE_4_5_RESULT", {"routing_decision": "pass_to_full_scale"})))
    assert decision is not None and decision.accepted and decision.active_envelope.envelope_sha256 == env_r1.envelope_sha256

    # P0-3: accepted probe shadow isolates S11A/S12 reads from failed r>=1 overwrites.
    from cbe.runtime.autonomous_stages import _load_accepted_probe_json, _snapshot_accepted_probe_artifacts

    probe_dir = cluster_dir / "probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(probe_dir / "y_new_result.json", {"passed": True, "artifact_sha256": "aaa"})
    _snapshot_accepted_probe_artifacts(cluster_dir)
    atomic_write_json(probe_dir / "y_new_result.json", {"passed": False, "artifact_sha256": "bbb"})
    assert _load_accepted_probe_json(cluster_dir, "y_new_result.json")["artifact_sha256"] == "aaa"

    # P1-5: LaTeX % comments cannot spoof S14 claim-float verification.
    comment_spoof = run_s14_deterministic_pre_audit(
        S14PreAuditRequest("Main text.\n% C1 effect=0.5000\nAlso C2 effect=0.9000 \\% note.", frozenset(), {"C1": 0.5, "C2": 0.9})
    )
    assert not comment_spoof.passed and comment_spoof.float_mismatches == ("C1",)

    # P1-1: S13 seeds scale/confirm_registry.json from probe/confirm_registry.json and offsets commitment rounds.
    s13_run = tmp_path / "s13_seed"
    _init_run(s13_run, "s13-seed")
    s13_cl = s13_run / "clusters" / "CL-001"
    probe_reg = CumulativeConfirmRegistry(s13_cl / "probe" / "confirm_registry.json")
    probe_reg.verify_and_register_confirm(0, ("probe-reserved-row-0",))
    wave = run_paper_method_wave(
        MethodWaveSpec(
            cluster_dir=s13_cl, run_dir=s13_run, method_source=_METHOD_BUNDLE_SOURCE,
            regime_spec={"n": 30, "shift": 0.1}, shifted_regime={"n": 20, "shift": 0.5},
            claim_ids=("C1", "C2"), controller_secret=b"sec-s13-seed",
        )
    )
    assert wave["passed"] is True
    scale_reg = json.loads((s13_cl / "scale" / "confirm_registry.json").read_text(encoding="utf-8"))
    assert "0" in scale_reg["confirm_by_round"] and "probe-reserved-row-0" in scale_reg["confirm_by_round"]["0"]
    assert (s13_cl / "scale" / "commitments" / "round_1" / "wave_commitment.json").is_file()
    assert (s13_cl / "scale" / "commitments" / "round_2" / "wave_commitment.json").is_file()


def test_s15_reopen_ignores_sticky_mid_cleared_best_and_skips_ratchet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    policy = OuterPolicy(max_test_expansion_forks=2)
    reopen_cluster = {
        "claim_expansion_enabled": True, "claim_expansion_active": False, "claim_attempt_r": 1,
        "test_expansion_forks_used": 1, "contract_revision": 2, "method_unlocked": True,
        "operator_lock_sha256": "abc123", "mid_cleared_best": True,
        "reopen_gate_4_5_active": True, "objection_closure_retries_used": 0,
    }
    st_fatal = RunState("r", "l", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S10_GATE_4_5_EVAL, active_cluster_id="CL-1", clusters={"CL-1": dict(reopen_cluster)})
    out_fatal = transition(st_fatal, DomainEvent("GATE_4_5_RESULT", {"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ["h_filter_thesis_fatal"]}), policy)
    assert out_fatal.next_state.fsm_state is FsmState.S2_PORTFOLIO_SELECT
    assert out_fatal.next_state.clusters["CL-1"]["status"] == "C_ARCHIVED_GATE45_FATAL"

    st_diag = RunState("r", "l", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S10_GATE_4_5_EVAL, active_cluster_id="CL-1", clusters={"CL-1": dict(reopen_cluster)})
    out_diag = transition(st_diag, DomainEvent("GATE_4_5_RESULT", {"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ["scale_up_necessity_empty"]}), policy)
    assert out_diag.next_state.fsm_state is FsmState.S11A_DIAG_NOTE

    # Runtime _run_gate_eval skips envelope ratcheting during S15 reopen and never overwrites live_g45 on reopen fail.
    from cbe.runtime import autonomous_stages as auto_mod
    from cbe.runtime.autonomous_stages import AutonomousStageConfig, _run_gate_eval

    run_dir = tmp_path / "reopen_rt"
    cl_dir = run_dir / "clusters" / "CL-1"
    cl_dir.mkdir(parents=True, exist_ok=True)
    (cl_dir / "proposal_ledger.yaml").write_text(yaml.safe_dump(_s3_ledger("CL-1")), encoding="utf-8")
    (cl_dir / "peers.json").write_text("[]", encoding="utf-8")
    atomic_write_json(cl_dir / "Gate_1_5_Pre_Probe_record.json", {"routing_decision": "pass_to_probe"})
    live_g45 = cl_dir / "Gate_4_5_Post_Probe_ScaleUp_record.json"
    accepted_g45 = cl_dir / "gate45_accepted_record.json"
    old_pass = {"routing_decision": "pass_to_full_scale", "tag": "pre_reopen"}
    reopen_fail = {"routing_decision": "stop_as_diagnostic_note", "tag": "reopen_fail"}
    reopen_pass = {"routing_decision": "pass_to_full_scale", "tag": "reopen_pass"}
    atomic_write_json(accepted_g45, old_pass)

    class _Ctx:
        outer_policy = policy
        def __init__(self, rd: Path) -> None:
            self.run_dir = rd

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("evaluate_gate45_with_cache must not run during S15 reopen")

    monkeypatch.setattr(auto_mod, "evaluate_gate45_with_cache", _boom)

    def _fake_fail(*_args: Any, **_kwargs: Any) -> tuple[dict[str, Any], StageOutcome]:
        atomic_write_json(live_g45, reopen_fail)
        return reopen_fail, StageOutcome("GATE_4_5_RESULT", {"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ("scale_up_necessity_empty",)})

    monkeypatch.setattr(auto_mod, "_invoke_domain1_gate", _fake_fail)
    res_fail = _run_gate_eval(st_diag, _Ctx(run_dir), AutonomousStageConfig())
    assert res_fail.payload["routing_decision"] == "stop_as_diagnostic_note"
    assert json.loads(live_g45.read_text(encoding="utf-8")) == reopen_fail
    assert json.loads(accepted_g45.read_text(encoding="utf-8")) == old_pass

    def _fake_pass(*_args: Any, **_kwargs: Any) -> tuple[dict[str, Any], StageOutcome]:
        atomic_write_json(live_g45, reopen_pass)
        return reopen_pass, StageOutcome("GATE_4_5_RESULT", {"routing_decision": "pass_to_full_scale", "failed_conditions": ()})

    monkeypatch.setattr(auto_mod, "_invoke_domain1_gate", _fake_pass)
    res_pass = _run_gate_eval(st_diag, _Ctx(run_dir), AutonomousStageConfig())
    assert res_pass.payload["routing_decision"] == "pass_to_full_scale"
    assert json.loads(accepted_g45.read_text(encoding="utf-8")) == reopen_pass


def test_compounding_clean_pass_guard_and_current_call_budget_headroom(tmp_path: Path) -> None:
    from cbe.runtime.autonomous_stages import _probe_budget_headroom_ok, _sync_gate45_accepted_artifacts
    from cbe.runtime.claim_expansion import RatchetDecision
    from cbe.runtime.journal import ActualUsage

    run_dir = tmp_path / "comp_guard"
    cl_dir = run_dir / "clusters" / "CL-001"
    exp_dir = cl_dir / "expansion" / "round_1"
    exp_dir.mkdir(parents=True, exist_ok=True)
    parent = build_verified_envelope("CL-001", "a" * 64, (VerifiedClaimReceipt("C1", 1.0, 0.001, "1" * 64, 0),), 0.72)
    save_verified_envelope(cl_dir / "verified_envelope.json", parent)
    c2 = VerifiedClaimReceipt("C2", 1.5, 0.001, "2" * 64, 1)
    req = Gate45CacheRequest(
        run_dir, cl_dir, "CL-001", "anc-comp", "a" * 64, round_r=1, forks_remaining=1,
        new_claims=(c2,), parent_c1_effect=1.0, regime_b_score=0.95, mid_cleared_best=True,
    )
    _, decision = evaluate_gate45_with_cache(
        req,
        lambda: (
            {"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ["realized_did_not_clear_mid"]},
            StageOutcome("GATE_4_5_RESULT", {"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ("realized_did_not_clear_mid",)}),
        ),
    )
    assert decision is not None and not decision.accepted
    assert "COMPOUNDING_REQUIRED_CLEAN_PASS" in decision.reason_codes
    assert load_verified_envelope(cl_dir / "verified_envelope.json").envelope_sha256 == parent.envelope_sha256

    # _sync_gate45_accepted_artifacts refuses to publish candidate ledger on non-clean pass when mid_cleared_best=True.
    acc_ledger = cl_dir / "proposal_ledger.yaml"
    cand_ledger = exp_dir / "candidate_ledger.yaml"
    acc_ledger.write_text("claims: [C1]\n", encoding="utf-8")
    cand_ledger.write_text("claims: [C1, C2]\n", encoding="utf-8")
    acc_g45 = cl_dir / "gate45_accepted_record.json"
    live_g45 = cl_dir / "Gate_4_5_Post_Probe_ScaleUp_record.json"
    atomic_write_json(acc_g45, {"routing_decision": "pass_to_full_scale", "round": 0})
    atomic_write_json(live_g45, {"routing_decision": "stop_as_diagnostic_note", "round": 1})
    st = RunState(
        "r", "l", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S10_GATE_4_5_EVAL,
        active_cluster_id="CL-001",
        clusters={"CL-001": {"claim_expansion_enabled": True, "claim_expansion_active": True, "claim_attempt_r": 1, "mid_cleared_best": True}},
    )
    _sync_gate45_accepted_artifacts(
        st, cl_dir, 1, {"routing_decision": "stop_as_diagnostic_note", "failed_conditions": ("realized_did_not_clear_mid",)},
        RatchetDecision(True, parent, None, ()),
    )
    assert acc_ledger.read_text(encoding="utf-8") == "claims: [C1]\n"
    assert json.loads(live_g45.read_text(encoding="utf-8")) == {"routing_decision": "pass_to_full_scale", "round": 0}

    # _probe_budget_headroom_ok includes current call's ActualUsage.usd and gpu_hours.
    policy = OuterPolicy(llm_cost_usd_probe=10.0, probe_gpu_hours_cap=4.0)
    st_head = RunState("r", "l", OperatingMode.BOUNDED_AUTONOMOUS, budget_usd_spent=6.0, budget_gpu_hours_spent=2.0)
    assert _probe_budget_headroom_ok(st_head, policy, usage=ActualUsage(usd=0.5, gpu_hours=0.5)) is True
    assert _probe_budget_headroom_ok(st_head, policy, usage=ActualUsage(usd=1.0, gpu_hours=0.0)) is False
    assert _probe_budget_headroom_ok(st_head, policy, usage=ActualUsage(usd=0.0, gpu_hours=0.8)) is False

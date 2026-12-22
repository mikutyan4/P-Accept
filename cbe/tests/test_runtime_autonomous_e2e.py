"""Full unattended pure-CLI autonomous E2E tests (zero manual stage_handlers)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from p_accept.evaluators.base import BaseOfflineEvaluator, EvalResponse

from cbe.adapters.paccept_gate import GATE_4_5_STAGE
from cbe.cli import build_parser
from cbe.contracts import ContractError, IsolationViolationError
from cbe.enums import ExitCode, FsmState, OperatingMode
from cbe.manuscript.pipeline import AuditHooks
from cbe.runtime.config import CheckpointRule, RuntimeConfig, UnattendedPolicy
from cbe.runtime.controller import ControllerRunSpec, ResearchController
from cbe.state.budgets import OuterPolicy
from cbe.state.store import RunState, RunStore, atomic_write_json

_CLAIM_TEXT = "Stability shifts under high variance."


def _init_run(
    run_dir: Path,
    *,
    mode: OperatingMode = OperatingMode.BOUNDED_AUTONOMOUS,
    run_id: str = "auto-e2e",
    lineage_id: str = "lin-auto-e2e",
    benchmark_sealed: bool = False,
) -> RunStore:
    store = RunStore(run_dir)
    store.ensure_layout()
    state = RunState(
        run_id=run_id,
        lineage_id=lineage_id,
        mode=mode,
        last_seq=1,
        venue="ICLR",
        year=2026,
        topic="variance stability",
    )
    payload = state.to_dict()
    if benchmark_sealed:
        payload["benchmark_sealed"] = True
        atomic_write_json(run_dir / "runtime" / "benchmark_sealed.flag", {"benchmark_sealed": True})
    store.append_event("RUN_INITIALIZED", payload, seq=1)
    store.save_state(state)
    return store


def _make_disjoint_refs(base: Path, name: str, count: int = 10) -> Path:
    import pymupdf

    refs_dir = base / name
    refs_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(count):
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 72), f"Reference paper {name} {idx:02d}")
        doc.save(str(refs_dir / f"{name}_{idx:02d}.pdf"))
        doc.close()
    return refs_dir


def _unattended_runtime_config(registry_dir: Path, *, auto_seal_rule: bool = True) -> RuntimeConfig:
    h4 = CheckpointRule("approve_sealed_evaluate", 0, True) if auto_seal_rule else CheckpointRule("hold_park", 0, True)
    return RuntimeConfig(
        unattended=UnattendedPolicy(
            enabled=True,
            authorization_id="pi-auto-e2e",
            checkpoint_timeout_seconds=10,
            h1=CheckpointRule("proceed", 0),
            h2=CheckpointRule("scale_up", 0),
            h3=CheckpointRule("hold_park", 0),
            h4=h4,
        ),
        sealed_registry_dir=str(registry_dir),
    )


def _sample_v41_dossier(claim_text: str, evidence_gaps: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "prompt_version": "v4_1",
        "research_area": "language model robustness",
        "paper_core_claim": claim_text,
        "routing_hypotheses": {
            "contribution_type": "strict_novelty_ruler",
            "evidence_paradigm": "empirical",
            "compute_regime": "light_or_medium_compute",
            "is_benchmark_paper": False,
            "rationale": "Empirical shift study.",
            "overridable_with_evidence": True,
        },
        "prior_baseline_context": {
            "prior_intuition": "Standard scaling holds.",
            "claimed_breakthrough_delta": "accuracy_pp: +2.5 vs strong_prior",
        },
        "novelty_lenses": {
            "problem_necessity_and_consequence": "Deployed robustness.",
            "paradigm_and_structural_coupling": "Epsilon variance coupling.",
            "pre_paper_insight_and_cross_synthesis": "Unexpected regime.",
            "stress_frontier_vs_sandbox": "Real models.",
        },
        "claims": [
            {
                "id": "C1",
                "statement": claim_text,
                "scope": "natural shift",
                "assumptions": [],
                "dependencies": [],
                "source_spans": ["S1"],
            }
        ],
        "internal_counterfactual_comparisons": [
            {
                "claim_id": "C1",
                "baseline_type": "strong_prior",
                "baseline_description": "prior baseline",
                "matched_constraints": "matched budget",
                "metric": "accuracy_pp",
                "baseline_value": "70.0",
                "proposed_value": "72.5",
                "net_delta_summary": "+2.5 pp",
                "pareto_axes": {"voi_exclusion_note": "rules out epsilon bug"},
                "source_spans": ["E1"],
            }
        ],
        "assumption_perturbation_audit": {
            "applicable": True,
            "origin": "exogenous_reality",
            "strictest_assumptions": ["fixed prep"],
            "relaxation_delta_vs_baseline": "holds",
            "boundary_scientific_value": "clear regime boundary",
        },
        "causal_replacement_ablations": [],
        "hype_and_scope_alignment": [
            {
                "claim_in_abstract": claim_text,
                "supported_scope": "natural shift",
                "status": "supported",
                "gap_evidence": "none",
            }
        ],
        "technical_validity_audit": {
            "proof_and_logic_status": "clean",
            "baseline_fairness_status": "matched",
            "leakage_or_circularity_check": "none",
            "compute_and_artifact_status": "logged",
            "clarity_and_spec_status": "needs_clarification" if evidence_gaps else "clear",
            "evidence_gaps": list(evidence_gaps or ()),
        },
        "visibility": {"body_truncated": False, "appendix_available": True, "appendix_included": True},
    }


def _gate_prompt_response(user_prompt: str, system_prompt: str, dossier: dict[str, Any] | None = None) -> dict[str, Any]:
    claim_txt = _CLAIM_TEXT
    if "VarianceScaleNorm" in user_prompt and "MatchedScalarNorm" in user_prompt:
        claim_txt = f"{_CLAIM_TEXT} Operator VarianceScaleNorm vs placebo MatchedScalarNorm."
    if "riskiest_assumptions" in user_prompt or "riskiest_assumptions" in system_prompt:
        parsed = {
            **_sample_v41_dossier(claim_txt),
            "riskiest_assumptions": [
                {
                    "assumption": "variance coupling",
                    "depends_claims": ["C1"],
                    "probe_kind": "counterexample",
                    "cheapest_test": "ablate epsilon",
                    "predictions": {"H0": "vanishes", "H1": "unchanged", "H2": "drops >=2.5pp"},
                    "reconsider_if": "H0 or H1",
                    "cost_tier": "low",
                }
            ],
        }
        parsed["claims"][0]["evidence_status"] = "planned"
        parsed["internal_counterfactual_comparisons"][0]["evidence_status"] = "planned"
        return parsed
    if "### [Paper_" in user_prompt:
        ids = list(dict.fromkeys(re.findall(r"### \[(Paper_\d+)\]", user_prompt)))
        cand_id = next((pid for pid in ids if pid == "Paper_01"), ids[0])
        return {"ranking": [cand_id] + [pid for pid in ids if pid != cand_id], "rationale": "deterministic"}
    if "PROSECUTOR OBJECTIONS" in user_prompt:
        return {"verdicts": []}
    if "COMPARATOR SET" in user_prompt:
        return {"objections": []}
    if "PROSECUTOR CHARGES" in user_prompt or "CHARGES:" in user_prompt:
        return {"resolutions": []}
    if "MEASURED SUB-LEDGER:" in user_prompt or "FACTUAL SKELETON DIGEST:" in user_prompt:
        return {"charges": []}
    if "winner" in system_prompt.lower() or "winner" in user_prompt.lower():
        return {"winner": "A" if "Stability shifts" in user_prompt.split("CARD B")[0] else "B", "reason": "wins"}
    if dossier is not None:
        return dossier
    raise AssertionError(f"Unhandled D1/D2 prompt: {user_prompt[:160]!r}")


class _MockDomainEvaluator(BaseOfflineEvaluator):
    provider = "mock"
    supports_vision = True

    def __init__(self, model: str = "mock:d1-d2", dossiers: list[dict[str, Any]] | None = None) -> None:
        self.model = model
        self._dossiers = list(dossiers or ())
        self._idx = 0

    def complete_json(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> EvalResponse:
        del kwargs
        dossier = None
        if self._dossiers:
            dossier = self._dossiers[min(self._idx, len(self._dossiers) - 1)]
        parsed = _gate_prompt_response(user_prompt, system_prompt, dossier=dossier)
        if parsed is dossier and self._idx < len(self._dossiers) - 1:
            self._idx += 1
        return EvalResponse(
            model=self.model,
            provider=self.provider,
            raw_text=json.dumps(parsed),
            parsed=parsed,
            prompt_tokens=120,
            completion_tokens=60,
        )


def _s3_ledger_payload(cluster_id: str) -> dict[str, Any]:
    return {
        "cluster_id": cluster_id,
        "venue": "ICLR",
        "year": 2026,
        "mode": "cbe_gate",
        "method": {"state": "locked_pre_method"},
        "problem_and_hypothesis": {
            "research_question": "Does variance coupling break LayerNorm stability?",
            "baseline_B_star": "strong_prior",
            "intended_scope": "natural shift",
            "H0_confounder": "prep bug",
            "H1_consensus": "scaling holds",
            "H2_alternative": "drops >=2.5pp",
        },
        "success_contract": {
            "primary_metric": "accuracy_pp",
            "min_effect_delta": 2.5,
            "delta_justification": {"source": "pilot_measurement", "rationale": "threshold"},
            "decision_consequence_if_H2": "Proceed to full-scale verification.",
            "decision_consequence_if_null": "Stop as diagnostic note.",
            "if_pass": "unlock",
            "if_fail": "diagnostic note",
        },
        "claims": [{"id": "C1", "statement": _CLAIM_TEXT, "scope": "natural shift"}],
        "scale_up_plan": {"unresolved_claim_ids_at_probe_scale": ["C1"]},
        "experiments": [
            {
                "exp_id": "E1",
                "probe_kind": "counterexample",
                "target_claim_ids": ["C1"],
                "intervention": "ablate epsilon",
                "predictions": {"H0": "vanishes", "H1": "within 1pp", "H2": "drops >=2.5pp"},
                "reconsider_if": "H0 or H1",
                "evidence_status": "planned",
                "is_primary": True,
            }
        ],
    }


def _real_probe_payload(*, fail_first_baseline: bool = False) -> dict[str, Any]:
    baseline_val = "0.25" if fail_first_baseline else "0.75"
    src = f"""
def run_baseline(seed):
    return {{"observed_baseline": {baseline_val}, "changed_paths": [], "changed_config_keys": []}}

def run_probe(seed, split):
    ids = [f"{{split}}-s1", f"{{split}}-s2", f"{{split}}-s3"]
    return {{
        "measured_effect": 3.2 if split == "primary" else 3.0,
        "sample_ids": ids,
        "hard_checks": {{"seed_ok": True}},
        "precision_checks": {{"ci_ok": True}},
        "compatible_hypotheses": ["H2"],
        "confounder_resolved": False,
        "clean_disconfirmation": False,
        "confounders_excluded": True,
        "h0_class": "none",
    }}
"""
    return {
        "probe_spec": {
            "baseline_target": 0.75,
            "repro_tolerance": 0.02,
            "wall_clock_cap_minutes": 5.0,
            "contract_delta": 2.5,
            "gate15_h2_region": [2.5, 4.0],
        },
        "probe_module_source": src,
    }


def _real_mdl_payload() -> dict[str, Any]:
    return {
        "data_source": """
def load_split():
    holdout = [{"x": float(i), "y": 2.0 * i + 1.0, "sigma": 0.1} for i in range(40)]
    train = [{"x": float(i), "y": 2.0 * i + 1.0} for i in range(20)]
    return {"train": train, "holdout": holdout, "sample_ids": [f"mdl-{i}" for i in range(40)]}
""",
        "predictors": {
            "M0": "K_PARAMS = 0\ndef predict(s):\n    return 0.0\n",
            "M1": "K_PARAMS = 1\ndef predict(s):\n    return s['x']\n",
            "M2": "K_PARAMS = 2\ndef predict(s):\n    return 2.0 * s['x'] + 1.0\n",
        },
    }


def _real_y_new_payload() -> dict[str, Any]:
    return {
        "y_new_spec": {"m_star_region": [2.6, 3.8], "h1_region": [0.0, 0.5], "delta_new": 1.0},
        "y_new_module_source": """
def run_y_new(seed):
    return {
        "observations": [3.15, 3.20, 3.25, 3.18, 3.22, 3.20],
        "sample_ids": ["ynew-a1", "ynew-a2", "ynew-a3", "ynew-a4", "ynew-a5", "ynew-a6"],
    }
""",
    }


def _real_m2m_payload() -> dict[str, Any]:
    return {
        "operator_token": "VarianceScaleNorm",
        "placebo_token": "MatchedScalarNorm",
        "operator_description": "Single variance-adaptive rescaling layer.",
        "placebo_description": "Compute- and parameter-matched fixed rescaling control.",
        "severed_causal_path": "high_variance_amplification",
        "structural_operators_added": 1,
        "bounded_scalar_params_added": 1,
        "complexity_tier": "minimal",
        "placebo_matched_compute_and_params": True,
    }


def _real_scale_payload() -> dict[str, Any]:
    return {
        "scale_module_source": """
def run_scale(seed):
    return {
        "claims": [{"id": "C1", "statement": "Stability shifts under high variance.", "value": 3.2}],
        "metrics": {"accuracy_pp": 3.2, "seed": seed},
    }
"""
    }


def _real_s14_writer_payload(user_prompt: str) -> dict[str, Any]:
    payload = json.loads(user_prompt)
    bib_keys = [str(k) for k in payload.get("verified_bib_keys") or () if str(k) != "kassis2026scientific"]
    cite_clause = f" Prior work establishes baselines \\cite{{{bib_keys[0]}}}." if bib_keys else ""
    return {
        "title": "Variance Coupling Breaks LayerNorm Stability Under Natural Shift",
        "abstract": (
            "We isolate variance coupling as the driver of LayerNorm instability under natural distribution shift. "
            "Targeted rescaling recovers stability across verified empirical trials with minimal parameter overhead."
        ),
        "introduction": (
            "LayerNorm stabilizes deep networks across stationary training distributions, yet variance coupling "
            "amplifies activation drift under shift."
            + cite_clause
            + " Our minimal operator severs this coupling directly and confirms the predicted gain on sealed metrics."
        ),
        "related_work": "Normalization layers address internal covariate shifts across sequential and vision architectures." + cite_clause,
        "method": "We introduce VarianceScaleNorm, adding a single bounded variance-adaptive scalar paired with a matched placebo control.",
        "experiments": "Verified full-scale evaluations confirm the directional effect on claim C1 while passing MDL compression and blind confirmation.",
        "limitations": "Results hold within the tested natural-shift regimes and require separate verification for unmeasured architectures.",
        "conclusion": "Variance-adaptive rescaling resolves shift instability through one minimal structural change backed by sealed evidence.",
        "reproducibility_note": "All artifacts, citations, and figures are bound by cryptographic digests.",
    }


class _MockResearchEvaluator(BaseOfflineEvaluator):
    provider = "mock"
    supports_vision = False

    def __init__(self, *, fail_s5_once: bool = False) -> None:
        self.model = "mock:research"
        self.fail_s5_once = fail_s5_once
        self.s5_calls = 0

    def complete_json(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> EvalResponse:
        del kwargs
        if "ProposalLedger" in system_prompt:
            parsed = _s3_ledger_payload(json.loads(user_prompt)["cluster_id"])
        elif "probe specification" in system_prompt:
            self.s5_calls += 1
            parsed = _real_probe_payload(fail_first_baseline=(self.fail_s5_once and self.s5_calls == 1))
        elif "MDL compression" in system_prompt:
            parsed = _real_mdl_payload()
        elif "blind Y_new" in system_prompt:
            parsed = _real_y_new_payload()
        elif "minimal bijective M2M" in system_prompt:
            parsed = _real_m2m_payload()
        elif "full-scale verification module" in system_prompt:
            parsed = _real_scale_payload()
        elif "publication-ready academic manuscript sections" in system_prompt:
            parsed = _real_s14_writer_payload(user_prompt)
        else:
            raise AssertionError(f"Unhandled research prompt: {system_prompt[:140]!r}")
        return EvalResponse(
            model=self.model,
            provider=self.provider,
            raw_text=json.dumps(parsed),
            parsed=parsed,
            prompt_tokens=150,
            completion_tokens=100,
            metadata={"cost_usd": 0.01},
        )


def _make_audit_hooks() -> AuditHooks:
    def _compile(tex_path: Path, manuscript_dir: Path) -> subprocess.CompletedProcess[str]:
        assert tex_path.is_file()
        (manuscript_dir / "manuscript.pdf").write_bytes(b"%PDF-1.4\n%compiled\n%%EOF\n")
        return subprocess.CompletedProcess(["latexmk"], 0, stdout="compiled", stderr="")

    def _forensics(_manuscript_dir: Path, _pdf_path: Path) -> Mapping[str, Any]:
        return {"verdict": "PASS", "findings": []}

    return AuditHooks(compile_fn=_compile, forensics_fn=_forensics)


def _make_sealed_cmd_runner(p_accept: float = 0.86) -> Any:
    def _runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        pdf_path = Path(cmd[cmd.index("--candidate") + 1])
        out_path = Path(cmd[cmd.index("--out") + 1])
        refs = [{"id": f"REF-{i:02d}"} for i in range(10)]
        report = {
            "candidate": str(pdf_path),
            "prompt_version": "v4_1",
            "reference_pool": refs,
            "protocol_audit": {
                "status_label": "STANDARD PROTOCOL VERIFIED",
                "compliant": True,
                "vision": True,
                "independent_dims": True,
                "pairwise": True,
                "bidirectional_pairwise": True,
                "noise_scaling": True,
                "blinding_audit_passed": True,
                "offline_isolated": True,
                "token_mode": "standard",
                "k_refs": 10,
                "permutations": 3,
                "deviations": [],
                "override_reason": None,
                "references": refs,
            },
            "calibration": {"p_accept": p_accept},
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("# Sealed Evaluation Report\n", encoding="utf-8")
        out_path.with_suffix(".json").write_text(json.dumps(report), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    return _runner


def _make_workspace_with_run_dev(ws_dir: Path) -> Path:
    lit_dir = ws_dir / "literature"
    lit_dir.mkdir(parents=True, exist_ok=True)
    (lit_dir / "note_a.md").write_text("# Contrastive Drift\nObserved drop under shift.\n", encoding="utf-8")
    script = ws_dir / "run_dev.sh"
    script.write_text(
        "#!/bin/sh\n"
        "set -eu\n"
        "if [ \"${1:-}\" = \"--promote\" ]; then\n"
        "  echo '{\"promoted\": true, \"reason\": \"promoted\"}'\n"
        "else\n"
        "  echo '{\"promoted\": false, \"reason\": \"checked\"}'\n"
        "fi\n",
        encoding="utf-8",
    )
    os.chmod(script, 0o755)
    return ws_dir


def _read_events(run_dir: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def test_full_unattended_autonomous_paper_loop_s0_to_s17(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_full"
    ws_dir = _make_workspace_with_run_dev(tmp_path / "ws_full")
    refs_d1 = _make_disjoint_refs(tmp_path, "refs_d1")
    refs_d3 = _make_disjoint_refs(tmp_path, "refs_d3")
    registry_dir = tmp_path / "ext_registry"
    _init_run(run_dir, mode=OperatingMode.BOUNDED_AUTONOMOUS)

    res = ResearchController(
        ControllerRunSpec(
            run_dir=run_dir,
            runtime_config=_unattended_runtime_config(registry_dir, auto_seal_rule=True),
            outer_policy=OuterPolicy(),
            stage_handlers={},
            workspace_dir=ws_dir,
            auto_seal=True,
            unattended_enabled=True,
            no_dwell=True,
            target_p_accept=0.75,
            evaluator_model="gpt-4.1",
            research_model="mock:research",
            sealed_model="codex:gpt-6.3-astra",
            refs_dir=refs_d1,
            sealed_refs_dir=refs_d3,
            research_evaluator=_MockResearchEvaluator(),
            domain1_evaluator=_MockDomainEvaluator("mock:d1"),
            domain2_evaluator=_MockDomainEvaluator("mock:d2", dossiers=[_sample_v41_dossier(_CLAIM_TEXT)]),
            manuscript_hooks=_make_audit_hooks(),
            sealed_eval_cmd_runner=_make_sealed_cmd_runner(0.86),
        )
    ).run()

    assert res.exit_code == int(ExitCode.OK)
    assert res.reason == "COMPLETED_SEALED"
    assert res.final_state is FsmState.T_COMPLETED_SEALED
    assert res.p_accept == pytest.approx(0.86)
    assert res.target_met is True

    events = _read_events(run_dir)
    fsm_kinds = {ev["payload"]["kind"] for ev in events if ev["event_type"] == "FSM_EVENT"}
    override_cps = {ev["payload"]["checkpoint"] for ev in events if ev["event_type"] == "HUMAN_OVERRIDE"}
    expected_kinds = {
        "COMPAT_VERIFIED",
        "EXTRACT_DONE",
        "CLUSTER_SELECTED",
        "LEDGER_READY",
        "GATE_1_5_RESULT",
        "PROBE_SPEC_LOCKED",
        "FLIGHT_OK",
        "OBSERVATION_RECORDED",
        "COMPRESS_VERIFIED",
        "Y_NEW_VERIFIED",
        "M2M_OPERATOR_LOCKED",
        "GATE_4_5_RESULT",
        "CONTRACT_LOCKED",
        "SCALE_BOUND",
        "AUDITS_EMITTED",
        "ROUTER_TICKETS",
        "FREEZE_APPROVED",
        "SEALED_EVAL_CLAIMED",
        "SEALED_EVAL_STARTED",
        "SEALED_EVAL_COMPLETED",
    }
    assert expected_kinds.issubset(fsm_kinds)
    assert RunStore(run_dir).load_state().budget_tokens_spent > 0
    assert override_cps == set()  # BOUNDED_AUTONOMOUS auto-advances without WAIT_HUMAN pauses


def test_autonomous_retry_router_writer_ticket_and_s13_rebind_only(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_retry"
    ws_dir = _make_workspace_with_run_dev(tmp_path / "ws_retry")
    refs_d1 = _make_disjoint_refs(tmp_path, "refs_d1")
    refs_d3 = _make_disjoint_refs(tmp_path, "refs_d3")
    registry_dir = tmp_path / "ext_registry_retry"
    _init_run(run_dir, mode=OperatingMode.BOUNDED_AUTONOMOUS)

    writer_gap_dossier = _sample_v41_dossier(
        _CLAIM_TEXT,
        evidence_gaps=[
            {
                "claim_id": "C1",
                "status": "scope_limited",
                "impact": "localized_caveat",
                "causal_path": "abstract overstates scope",
                "detail": "narrow claim scope to natural shift",
            }
        ],
    )
    clean_dossier = _sample_v41_dossier(_CLAIM_TEXT)
    research_ev = _MockResearchEvaluator(fail_s5_once=True)

    res = ResearchController(
        ControllerRunSpec(
            run_dir=run_dir,
            runtime_config=_unattended_runtime_config(registry_dir, auto_seal_rule=True),
            outer_policy=OuterPolicy(),
            stage_handlers={},
            workspace_dir=ws_dir,
            auto_seal=True,
            unattended_enabled=True,
            no_dwell=True,
            evaluator_model="gpt-4.1",
            research_model="mock:research",
            sealed_model="codex:gpt-6.3-astra",
            refs_dir=refs_d1,
            sealed_refs_dir=refs_d3,
            research_evaluator=research_ev,
            domain1_evaluator=_MockDomainEvaluator("mock:d1"),
            domain2_evaluator=_MockDomainEvaluator("mock:d2", dossiers=[writer_gap_dossier, clean_dossier]),
            manuscript_hooks=_make_audit_hooks(),
            sealed_eval_cmd_runner=_make_sealed_cmd_runner(0.81),
        )
    ).run()

    assert res.exit_code == int(ExitCode.OK)
    assert res.final_state is FsmState.T_COMPLETED_SEALED
    events = _read_events(run_dir)
    fsm_events = [ev["payload"] for ev in events if ev["event_type"] == "FSM_EVENT"]
    kinds = [ev["kind"] for ev in fsm_events]
    assert "ENV_ABORT" in kinds
    assert kinds.count("FLIGHT_OK") == 1
    assert research_ev.s5_calls == 2
    router_routes = [ev["payload"]["route"] for ev in fsm_events if ev["kind"] == "ROUTER_TICKETS"]
    assert router_routes == ["writer_ticket", "gap_free"]
    assert kinds.count("AUDITS_EMITTED") == 2

    # Exercise S13 rebind_only zero-GPU fast path with zero stage_handlers.
    rebind_dir = tmp_path / "run_rebind"
    store = _init_run(rebind_dir, mode=OperatingMode.BOUNDED_AUTONOMOUS)
    cluster_dir = run_dir / "clusters" / "CL-001"
    target_cluster = rebind_dir / "clusters" / "CL-001"
    (target_cluster / "scale").mkdir(parents=True, exist_ok=True)
    for fname in ("research_contract.json", "research_contract.sha256"):
        (target_cluster / fname).write_bytes((cluster_dir / fname).read_bytes())
    metrics_path = target_cluster / "scale" / "metrics.json"
    metrics_path.write_bytes((cluster_dir / "scale" / "metrics.json").read_bytes())
    metrics_sha = hashlib.sha256(metrics_path.read_bytes()).hexdigest()
    atomic_write_json(
        target_cluster / "scale" / "scale_artifacts.json",
        {
            "claims": [{"id": "C1", "statement": _CLAIM_TEXT, "source": "metrics", "expected_sha256": metrics_sha}],
            "artifacts": {"metrics": str(metrics_path)},
            "metrics_sha256": metrics_sha,
        },
    )
    store.save_state(
        RunState(
            "auto-rebind",
            "lin-rebind",
            OperatingMode.BOUNDED_AUTONOMOUS,
            FsmState.S13_ARIS_SCALE,
            active_cluster_id="CL-001",
            clusters={"CL-001": {"scale_execution_mode": "rebind_only"}},
            last_seq=1,
        )
    )
    rebind_res = ResearchController(
        ControllerRunSpec(
            run_dir=rebind_dir,
            runtime_config=_unattended_runtime_config(registry_dir),
            outer_policy=OuterPolicy(),
            stage_handlers={},
            max_ticks=1,
        )
    ).run()
    assert rebind_res.exit_code == int(ExitCode.OK)
    assert rebind_res.final_state is FsmState.S14_DRAFT_AND_AUDIT


def test_autonomous_s11a_diag_note_export(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_s11a"
    store = _init_run(run_dir, mode=OperatingMode.BOUNDED_AUTONOMOUS)
    cluster_dir = run_dir / "clusters" / "CL-001"
    (cluster_dir / "probe").mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        cluster_dir / "probe" / "observation_result.json",
        {"gate_b_state": "RESOLVED", "measured_effect": 0.01},
    )
    atomic_write_json(
        cluster_dir / f"{GATE_4_5_STAGE}_record.json",
        {"routing_decision": "stop_as_diagnostic_note"},
    )
    store.save_state(
        RunState(
            "run-s11a",
            "lin-s11a",
            OperatingMode.BOUNDED_AUTONOMOUS,
            FsmState.S11A_DIAG_NOTE,
            active_cluster_id="CL-001",
            clusters={"CL-001": {"last_gate_b_state": "RESOLVED"}},
            clusters_tried=5,
            last_seq=1,
        )
    )
    res = ResearchController(
        ControllerRunSpec(
            run_dir=run_dir,
            runtime_config=_unattended_runtime_config(tmp_path / "reg_s11a"),
            outer_policy=OuterPolicy(max_clusters_tried=5),
            stage_handlers={},
        )
    ).run()

    assert res.exit_code == int(ExitCode.OK)
    assert res.final_state is FsmState.T_DIAGNOSTIC_NOTE
    note_text = (cluster_dir / "diagnostic_note.md").read_text(encoding="utf-8")
    assert "RESOLVED" in note_text
    assert "proposed operator" not in note_text.lower()


def test_autonomous_legacy_workspace_profile_rejected(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_ws_legacy"
    ws_dir = _make_workspace_with_run_dev(tmp_path / "ws_legacy")
    _init_run(run_dir, mode=OperatingMode.BOUNDED_AUTONOMOUS, benchmark_sealed=True)

    with pytest.raises(ContractError, match="Unsupported workspace_profile"):
        ResearchController(
            ControllerRunSpec(
                run_dir=run_dir,
                runtime_config=_unattended_runtime_config(tmp_path / "reg_ws", auto_seal_rule=False),
                outer_policy=OuterPolicy(),
                stage_handlers={},
                workspace_dir=ws_dir,
                deliverable="workspace",
                workspace_profile="workspace-full",
                unattended_enabled=True,
                no_dwell=True,
                benchmark_sealed=True,
                evaluator_model="gpt-4.1",
                research_model="mock:research",
                research_evaluator=_MockResearchEvaluator(),
                domain1_evaluator=_MockDomainEvaluator("mock:d1"),
            )
        ).run()


def test_preflight_ot5_overlap_claude_sealed_and_cli_help(tmp_path: Path) -> None:
    refs_dir = _make_disjoint_refs(tmp_path, "shared_refs")
    run_ot5 = tmp_path / "run_ot5"
    _init_run(run_ot5, mode=OperatingMode.BOUNDED_AUTONOMOUS)
    with pytest.raises(IsolationViolationError, match="OT5"):
        ResearchController(
            ControllerRunSpec(
                run_dir=run_ot5,
                runtime_config=_unattended_runtime_config(tmp_path / "reg_ot5"),
                outer_policy=OuterPolicy(),
                stage_handlers={},
                refs_dir=refs_dir,
                sealed_refs_dir=refs_dir,
            )
        ).run()

    run_claude = tmp_path / "run_claude"
    _init_run(run_claude, mode=OperatingMode.BOUNDED_AUTONOMOUS)
    with pytest.raises(IsolationViolationError, match="non-claude"):
        ResearchController(
            ControllerRunSpec(
                run_dir=run_claude,
                runtime_config=_unattended_runtime_config(tmp_path / "reg_claude"),
                outer_policy=OuterPolicy(),
                stage_handlers={},
                auto_seal=True,
                sealed_model="claude:sonnet",
            )
        ).run()

    proc = subprocess.run(
        [sys.executable, "-m", "cbe.cli", "run", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for flag in (
        "--research-model",
        "--sealed-model",
        "--refs-dir",
        "--sealed-refs-dir",
        "--executor",
        "--codex-config",
    ):
        assert flag in proc.stdout

    # Also verify CLI parser accepts autonomous flags without error.
    parsed = build_parser().parse_args(
        [
            "run",
            "--run-dir",
            str(run_ot5),
            "--research-model",
            "openai:gpt-4.1",
            "--sealed-model",
            "openai:gpt-4.1",
            "--refs-dir",
            str(refs_dir),
            "--sealed-refs-dir",
            str(refs_dir),
            "--executor",
            "local",
        ]
    )
    assert parsed.executor == "local"
    assert parsed.research_model == "openai:gpt-4.1"


def test_interactive_scientist_unattended_auto_seal_completes_with_h1_h2_h4_overrides(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_interactive_auto"
    ws_dir = _make_workspace_with_run_dev(tmp_path / "ws_interactive")
    refs_d1 = _make_disjoint_refs(tmp_path, "refs_d1_int")
    refs_d3 = _make_disjoint_refs(tmp_path, "refs_d3_int")
    registry_dir = tmp_path / "ext_registry_int"
    _init_run(run_dir, mode=OperatingMode.INTERACTIVE_SCIENTIST, run_id="int-auto", lineage_id="lin-int-auto")

    res = ResearchController(
        ControllerRunSpec(
            run_dir=run_dir,
            runtime_config=_unattended_runtime_config(registry_dir, auto_seal_rule=True),
            outer_policy=OuterPolicy(),
            stage_handlers={},
            workspace_dir=ws_dir,
            auto_seal=True,
            unattended_enabled=True,
            no_dwell=True,
            evaluator_model="openai:gpt-4.1",
            research_model="mock:research",
            sealed_model="openai:gpt-4.1",
            refs_dir=refs_d1,
            sealed_refs_dir=refs_d3,
            research_evaluator=_MockResearchEvaluator(),
            domain1_evaluator=_MockDomainEvaluator("mock:d1"),
            domain2_evaluator=_MockDomainEvaluator("mock:d2", dossiers=[_sample_v41_dossier(_CLAIM_TEXT)]),
            manuscript_hooks=_make_audit_hooks(),
            sealed_eval_cmd_runner=_make_sealed_cmd_runner(0.84),
        )
    ).run()

    assert res.exit_code == int(ExitCode.OK)
    assert res.final_state is FsmState.T_COMPLETED_SEALED
    override_cps = {
        ev["payload"]["checkpoint"]
        for ev in _read_events(run_dir)
        if ev["event_type"] == "HUMAN_OVERRIDE"
    }
    assert {"H1", "H2", "H4"}.issubset(override_cps)


def test_sealed_vision_model_normalization_and_preflight_rejections(tmp_path: Path) -> None:
    from cbe.runtime.autonomous_stages import normalize_sealed_vision_model

    assert normalize_sealed_vision_model("openai:gpt-4.1") == "gpt-4.1"
    assert normalize_sealed_vision_model("codex:gpt-6.3-astra") == "codex:gpt-6.3-astra"
    assert normalize_sealed_vision_model("google:gemini-2.5-pro") == "gemini-2.5-pro"

    for bad_model in ("anthropic:claude-3-7-sonnet", "codex-sanitized:gpt-4.1", "claude:sonnet"):
        run_bad = tmp_path / f"run_bad_{bad_model.replace(':', '_').replace('-', '_')}"
        _init_run(run_bad, mode=OperatingMode.BOUNDED_AUTONOMOUS, run_id="bad-mod", lineage_id="lin-bad-mod")
        with pytest.raises(IsolationViolationError):
            ResearchController(
                ControllerRunSpec(
                    run_dir=run_bad,
                    runtime_config=_unattended_runtime_config(tmp_path / f"reg_{run_bad.name}"),
                    outer_policy=OuterPolicy(),
                    stage_handlers={},
                    auto_seal=True,
                    sealed_model=bad_model,
                )
            ).run()


def test_s12_rebuilds_rev2_contract_and_s9_rejects_reused_y_new_ids(tmp_path: Path) -> None:
    from cbe.contracts import ContractBuildRequest, Epoch15Payload, Epoch45Payload, Epoch48Payload, build_research_contract, write_contract_lock
    from cbe.runtime.autonomous_stages import AutonomousStageConfig, _run_s12_contract_lock, _run_s9_verify_y_new

    run_dir = tmp_path / "run_reopen"
    cluster_dir = run_dir / "clusters" / "CL-001"
    probe_dir = cluster_dir / "probe"
    probe_dir.mkdir(parents=True)
    ledger_path = cluster_dir / "proposal_ledger.yaml"
    import yaml

    ledger_path.write_text(yaml.safe_dump(_s3_ledger_payload("CL-001"), sort_keys=False), encoding="utf-8")
    old_mdl = {"artifact_sha256": "1" * 64, "mdl_gain_bps": 2.0, "mdl_sample_ids": ["mdl-1"]}
    new_mdl = {"artifact_sha256": "2" * 64, "mdl_gain_bps": 3.0, "mdl_sample_ids": ["mdl-1"]}
    old_ynew = {"artifact_sha256": "3" * 64, "y_new_sample_ids": ["ynew-a1", "ynew-a2", "ynew-a3", "ynew-a4", "ynew-a5", "ynew-a6"]}
    g45 = {"routing_decision": "scale_up"}
    atomic_write_json(probe_dir / "mdl_result.json", new_mdl)
    atomic_write_json(probe_dir / "y_new_result.json", old_ynew)
    atomic_write_json(cluster_dir / f"{GATE_4_5_STAGE}_record.json", g45)

    # Seed stale rev-1 contract pointing to old_mdl.
    rev1_contract = build_research_contract(
        ContractBuildRequest(
            cluster_id="CL-001",
            contract_revision=1,
            epoch_15=Epoch15Payload("a" * 64, "accuracy_pp", 2.5, {"venue": "ICLR", "year": 2026}),
            epoch_45=Epoch45Payload(old_mdl["artifact_sha256"], old_ynew["artifact_sha256"], hashlib.sha256(b"{}").hexdigest()),
            epoch_48=Epoch48Payload("b" * 64, "none", ("probe/", "scale/"), ("C1",)),
        )
    )
    rev1_sha = write_contract_lock(rev1_contract, cluster_dir)

    state = RunState(
        "r-reopen", "lin-reopen", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S12_CONTRACT_LOCK,
        active_cluster_id="CL-001", clusters={"CL-001": {"contract_revision": 2}}, last_seq=1,
    )

    from cbe.runtime.journal import OperationJournal

    class _DummyCtx:
        def __init__(self, rd: Path, journal: OperationJournal) -> None:
            self.run_dir = rd
            self.journal = journal
            self.outer_policy = OuterPolicy()
            self.interrupts = type("_I", (), {"should_force_cancel": staticmethod(lambda _d: False)})()

    with OperationJournal(run_dir) as journal:
        ctx = _DummyCtx(run_dir, journal)
        outcome = _run_s12_contract_lock(state, ctx, AutonomousStageConfig())
        assert outcome.payload["research_contract_sha256"] != rev1_sha
        rebuilt = json.loads((cluster_dir / "research_contract.json").read_text(encoding="utf-8"))
        assert rebuilt["contract_revision"] == 2
        assert rebuilt["epochs"]["epoch_4_5"]["compressed_explanation_sha256"] == new_mdl["artifact_sha256"]

        # S9 must reject reusing prior y_new_sample_ids from previous y_new_result.json.
        s9_state = RunState(
            "r-reopen", "lin-reopen", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S9_VERIFY_Y_NEW,
            active_cluster_id="CL-001", clusters={"CL-001": {"contract_revision": 2}}, last_seq=1,
        )
        with pytest.raises(IsolationViolationError, match="overlap"):
            _run_s9_verify_y_new(
                s9_state,
                ctx,
                AutonomousStageConfig(research_evaluator=_MockResearchEvaluator()),
            )


def test_s17_reconcile_transitions_state_and_releases_orphaned_reservations(tmp_path: Path) -> None:
    from cbe.contracts import ReconcileRequiredError
    from cbe.runtime.journal import OperationJournal

    run_dir = tmp_path / "run_s17_rec"
    store = _init_run(run_dir, mode=OperatingMode.BOUNDED_AUTONOMOUS, run_id="r-s17-rec", lineage_id="lin-s17-rec")
    store.save_state(RunState("r-s17-rec", "lin-s17-rec", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S17_SEALED_EVAL, last_seq=1))

    # Plant an orphaned RESERVED row as if a previous runner died via SIGKILL.
    with OperationJournal(run_dir) as journal:
        journal.connection.execute(
            "INSERT INTO budget_reservations "
            "(reservation_id, operation_id, scope, usd_reserved, gpu_hours_reserved, tokens_reserved, "
            "usd_settled, gpu_hours_settled, tokens_settled, status, updated_utc, wall_sec_reserved, wall_sec_settled, is_reopen_retreat) "
            "VALUES ('res-orphan', 'op-dead', 'S17_SEALED_EVAL', 5.0, 0.0, 100, 0.0, 0.0, 0, 'RESERVED', '2026-01-01T00:00:00+00:00', 0.0, 0.0, 0)"
        )

    def _boom_s17(_state: RunState, _ctx: Any) -> Any:
        raise ReconcileRequiredError("sealed claim ambiguous")

    res = ResearchController(
        ControllerRunSpec(
            run_dir=run_dir,
            runtime_config=_unattended_runtime_config(tmp_path / "reg_s17_rec"),
            outer_policy=OuterPolicy(),
            stage_handlers={FsmState.S17_SEALED_EVAL: _boom_s17},
        )
    ).run()

    assert res.exit_code == int(ExitCode.RECONCILE_REQUIRED)
    assert res.reason == "RECONCILE_REQUIRED"
    assert res.final_state is FsmState.RECONCILE
    assert store.load_state().fsm_state is FsmState.RECONCILE
    exit_doc = json.loads((run_dir / "runtime" / "exit_status.json").read_text(encoding="utf-8"))
    assert exit_doc["exit_code"] == int(ExitCode.RECONCILE_REQUIRED)
    assert exit_doc["reason"] == "RECONCILE_REQUIRED"
    with OperationJournal(run_dir) as journal:
        statuses = {
            str(row["reservation_id"]): str(row["status"])
            for row in journal.connection.execute("SELECT reservation_id, status FROM budget_reservations").fetchall()
        }
    assert statuses["res-orphan"] == "RELEASED"

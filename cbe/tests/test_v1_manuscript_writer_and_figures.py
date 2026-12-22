"""Tests for S14 figure_gen, writer, skill_loader, attribution, and legacy route removal."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from types import SimpleNamespace

import pytest
import yaml

from cbe.adapters.aris_wrapper import load_aris_policy, run_supervisor_latex_compile
from cbe.contracts import (
    ContractBuildRequest,
    ContractError,
    Epoch15Payload,
    Epoch45Payload,
    Epoch48Payload,
    IsolationViolationError,
    WriterTicket,
    build_research_contract,
    write_contract_lock,
)
from cbe.enums import FsmState, OperatingMode, TicketKind
from cbe.manuscript.catalog import build_figure_manifest, verify_four_freeze_receipts
from cbe.manuscript.figure_gen import SCIENTIFIC_VIS_BIB_ENTRY, generate_manuscript_figures
from cbe.manuscript.pipeline import (
    AuditHooks,
    ManuscriptBuildSpec,
    build_manuscript_and_audits,
    verify_pdf_and_tex_freshness,
)
from cbe.manuscript.skill_loader import load_optional_skill_excerpt
from cbe.manuscript.writer import (
    DraftedManuscriptSections,
    WriterRequest,
    build_writer_prompts,
    draft_manuscript_sections,
    sanitize_section_latex,
    validate_draft_sections,
)
from cbe.runtime.autonomous_stages import (
    AutonomousStageConfig,
    _build_s14_sealed_evidence,
    _run_s14_draft_and_audit,
)
from cbe.runtime.config import FalsificationConfig, validate_falsification_config
from cbe.runtime.paper_wave_bridge import S14PreAuditRequest, run_s14_deterministic_pre_audit
from cbe.runtime.workspace_env import resolve_workspace_route
from cbe.state.store import RunState


def _write_sealed_cluster(run_dir: Path, cluster_id: str = "CL-001") -> tuple[Path, dict[str, Any]]:
    cluster_dir = run_dir / "clusters" / cluster_id
    (cluster_dir / "probe" / "accepted").mkdir(parents=True, exist_ok=True)
    (cluster_dir / "scale").mkdir(parents=True, exist_ok=True)
    (cluster_dir / "verified_envelope.json").write_text(
        json.dumps(
            {
                "schema_version": "cbe.v1.verified_claim_envelope",
                "cluster_id": cluster_id,
                "primary_metric_sha256": "a" * 64,
                "round_r": 0,
                "gate45_score": 0.72,
                "envelope_sha256": "b" * 64,
                "claims": [
                    {"claim_id": "C1", "effect": 3.1, "p_value": 0.008, "artifact_sha256": "c" * 64, "round_r": 0},
                    {"claim_id": "C2", "effect": 1.8, "p_value": 0.021, "artifact_sha256": "d" * 64, "round_r": 0},
                ],
            }
        ),
        encoding="utf-8",
    )
    (cluster_dir / "probe" / "accepted" / "mdl_result.json").write_text(
        json.dumps(
            {
                "passed": True,
                "mdl_m1_vs_m0": {"passed": True, "delta_nll": 18.4, "bic_floor": 4.2, "mdl_delta_bits": 20.5, "delta_eff_params": 1.0, "n_eval": 40},
                "mdl_m2_vs_m1": {"passed": True, "delta_nll": 12.1, "bic_floor": 3.8, "mdl_delta_bits": 11.9, "delta_eff_params": 1.0, "n_eval": 40},
            }
        ),
        encoding="utf-8",
    )
    metrics_path = cluster_dir / "scale" / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "metrics": {"directional_effect": 3.25, "p_value": 0.004, "mdl_passed": True},
                "claims": [
                    {"id": "C1", "statement": "Method verification C1 effect=3.2500.", "value": 3.25, "p_value": 0.004, "holm_accepted": True},
                    {"id": "C2", "statement": "Method verification C2 effect=1.9500.", "value": 1.95, "p_value": 0.019, "holm_accepted": True},
                ],
            }
        ),
        encoding="utf-8",
    )
    metrics_sha = hashlib.sha256(metrics_path.read_bytes()).hexdigest()
    scale_art = {
        "claims": [
            {"id": "C1", "statement": "Method verification C1 effect=3.2500.", "source": "metrics", "expected_sha256": metrics_sha},
            {"id": "C2", "statement": "Method verification C2 effect=1.9500.", "source": "metrics", "expected_sha256": metrics_sha},
        ],
        "artifacts": {"metrics": str(metrics_path)},
        "metrics_sha256": metrics_sha,
        "receipt_numbers": {"C1": 3.25, "C2": 1.95},
        "passed": True,
        "holm_accepted": ["C1", "C2"],
    }
    (cluster_dir / "scale" / "scale_artifacts.json").write_text(json.dumps(scale_art), encoding="utf-8")
    return cluster_dir, scale_art


def _sample_draft_dict(*, cite_key: str = "vaswani2017") -> dict[str, str]:
    return {
        "title": "Variance Adaptive Rescaling Stabilizes Shift Behavior",
        "abstract": "We show that targeted variance rescaling preserves stability under natural shift with 99% fidelity and effect ≥ 3.25.",
        "introduction": f"Prior normalization improves training stability \\cite{{{cite_key}}}, yet shift triggers drift. We introduce a single-parameter rescaling operator that achieves effect = 3.2500 on C1.",
        "related_work": f"Normalization baselines \\cite{{{cite_key}}} scale activations uniformly across shifts.",
        "method": "VarianceScaleNorm applies a bounded rescaling factor α = 0.05 ± 0.01 with a matched control.",
        "experiments": "Sealed full-scale runs verify C1 (3.2500) and C2 (1.9500) under Holm correction with zero fabricated entries.",
        "limitations": "Claims are scoped to the tested natural shift regimes and bounded model depth.",
        "conclusion": "A minimal variance-adaptive operator eliminates the measured shift instability with verified empirical support.",
        "reproducibility_note": "Figures and claims link directly to SHA-256 verified artifacts.",
    }


def _fake_compile_fn(tex_path: Path, out_dir: Path) -> subprocess.CompletedProcess[str]:
    pdf_path = out_dir / f"{tex_path.stem}.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%fake\n")
    return subprocess.CompletedProcess(args=["fake"], returncode=0, stdout="ok", stderr="")


def _fake_forensics_fn(_m_dir: Path, _p_path: Path) -> dict[str, Any]:
    return {"verdict": "PASS", "findings": []}


def test_aris_allowlist_registers_standalone_non_aris_skills() -> None:
    policy = load_aris_policy(Path("cbe/configs/aris_allowlist.yaml"))
    assert {"scientific-visualization", "bestpaper-writing", "anti-defensive-writing"}.issubset(
        policy.standalone_non_aris_skills
    )
    assert not (policy.allowlist & policy.standalone_non_aris_skills)


def test_skill_loader_verifies_containment_and_handles_missing_or_sealed(tmp_path: Path) -> None:
    root = tmp_path / "skills"
    skill_md = root / "scientific-visualization" / "SKILL.md"
    skill_md.parent.mkdir(parents=True)
    skill_md.write_text("# Scientific Visualization\nUse Okabe-Ito.\n", encoding="utf-8")

    loaded = load_optional_skill_excerpt("scientific-visualization", skill_roots=(root,))
    assert loaded is not None
    assert loaded.skill_name == "scientific-visualization"
    assert loaded.sha256 == hashlib.sha256(skill_md.read_bytes()).hexdigest()
    assert "Okabe-Ito" in loaded.excerpt

    assert load_optional_skill_excerpt("scientific-visualization", skill_roots=(root,), sealed_run=True) is None
    assert load_optional_skill_excerpt("missing-skill", skill_roots=(root,)) is None

    outside = tmp_path / "outside.md"
    outside.write_text("secret", encoding="utf-8")
    sym_dir = root / "symlink-skill"
    sym_dir.mkdir()
    (sym_dir / "SKILL.md").symlink_to(outside)
    assert load_optional_skill_excerpt("symlink-skill", skill_roots=(root,)) is None


def test_figure_gen_byte_deterministic_provenance_and_symlink_rejection(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    cluster_dir, _ = _write_sealed_cluster(run_dir)
    first = generate_manuscript_figures(run_dir, cluster_dir, sealed_run=True)
    assert len(first.figure_specs) == 2
    assert first.software_bib_entries == (SCIENTIFIC_VIS_BIB_ENTRY,)

    pdf_hashes_first = {
        spec["id"]: hashlib.sha256((run_dir / spec["path"]).read_bytes()).hexdigest()
        for spec in first.figure_specs
    }
    prov = json.loads((run_dir / first.figure_specs[0]["provenance_path"]).read_text(encoding="utf-8"))
    assert prov["schema_version"] == "cbe.v1.figure_provenance"
    assert prov["palette"] == "okabe_ito_on_white"
    assert prov["pdf_sha256"] == pdf_hashes_first[first.figure_specs[0]["id"]]
    assert prov["skill_attribution"]["citation"] == "arXiv:2609.00065"
    assert prov["skill_attribution"]["license"] == "MIT"
    assert prov["skill_attribution"]["author"] == "K-Dense Inc."
    assert prov["skill_attribution"]["skill_loaded_from_disk"] is False
    assert prov["skill_attribution"]["skill_md_sha256"] is None
    assert len(prov["raw_sources"]) == 2

    second = generate_manuscript_figures(run_dir, cluster_dir, sealed_run=True)
    pdf_hashes_second = {
        spec["id"]: hashlib.sha256((run_dir / spec["path"]).read_bytes()).hexdigest()
        for spec in second.figure_specs
    }
    assert pdf_hashes_first == pdf_hashes_second

    # Empty cluster emits zero figures and zero software bib entries.
    empty_cluster = tmp_path / "empty_cluster"
    empty_cluster.mkdir()
    empty_res = generate_manuscript_figures(tmp_path / "empty_run", empty_cluster, sealed_run=True)
    assert empty_res.figure_specs == ()
    assert empty_res.software_bib_entries == ()

    # Symlinked evidence artifact fails closed.
    sym_cluster = tmp_path / "sym_cluster"
    sym_cluster.mkdir()
    (sym_cluster / "verified_envelope.json").symlink_to(cluster_dir / "verified_envelope.json")
    with pytest.raises(ContractError, match="symlink"):
        generate_manuscript_figures(tmp_path / "sym_run", sym_cluster, sealed_run=True)


def test_writer_validation_sanitization_and_ticket_context(tmp_path: Path) -> None:
    allowed_keys = frozenset({"vaswani2017", "kassis2026scientific"})
    valid = validate_draft_sections(_sample_draft_dict(), allowed_keys)
    assert isinstance(valid, DraftedManuscriptSections)

    sanitized = sanitize_section_latex(
        "Gain is 95% (already 100\\%) with α ≥ 0.05 ± 0.01, $\\beta ≤ 1$, "
        "$$E = mc_0^2$$, $\\mathbb{E}[x_i]$, cost $5, a__b, linebreak \\\\% comment, #1 & metric_x \\cite{vaswani2017}."
    )
    assert r"95\%" in sanitized
    assert r"100\%" in sanitized and r"100\\%" not in sanitized
    assert r"$\alpha$" in sanitized
    assert r"$\geq$" in sanitized
    assert r"$\pm$" in sanitized
    assert r"\leq" in sanitized
    assert r"$$E = mc_0^2$$" in sanitized
    assert r"$\mathbb{E}[x_i]$" in sanitized
    assert r"cost \$5" in sanitized
    assert r"a\_\_b" in sanitized
    assert r"linebreak \\\% comment" in sanitized
    assert r"\#1" in sanitized
    assert r"\&" in sanitized
    assert r"metric\_x" in sanitized
    assert r"\cite{vaswani2017}" in sanitized

    # Reject unknown citation key.
    bad_cite = _sample_draft_dict()
    bad_cite["introduction"] = "See \\cite{hallucinated2099}."
    with pytest.raises(ContractError, match="Unverified citation key"):
        validate_draft_sections(bad_cite, allowed_keys)

    # Reject banned writer token.
    bad_token = _sample_draft_dict()
    bad_token["conclusion"] = "We beat the p_accept threshold easily."
    with pytest.raises(IsolationViolationError, match="banned token"):
        validate_draft_sections(bad_token, allowed_keys)

    # Reject em-dash in title/abstract/introduction.
    bad_emdash = _sample_draft_dict()
    bad_emdash["abstract"] = "Stability holds — under all shifts."
    with pytest.raises(ContractError, match="Em-dash"):
        validate_draft_sections(bad_emdash, allowed_keys)

    # Reject dangerous LaTeX macros including digit-adjacent TeX primitives and \end{document}.
    for dangerous_snippet in (
        "Run \\input{/etc/passwd} now.",
        "Exec \\write18{id} now.",
        "Open \\openout1=evil.txt now.",
        "Close early \\end{document} here.",
    ):
        bad_macro = _sample_draft_dict()
        bad_macro["method"] = dangerous_snippet
        with pytest.raises(ContractError, match="Forbidden LaTeX macro"):
            validate_draft_sections(bad_macro, allowed_keys)

    # Enforce word caps.
    too_long = _sample_draft_dict()
    too_long["abstract"] = " ".join(["word"] * 251)
    with pytest.raises(ContractError, match="exceeds 250 words"):
        validate_draft_sections(too_long, allowed_keys)

    # Prompt includes revision tickets and falls back cleanly when skill files absent.
    ticket = WriterTicket(TicketKind.SCOPE_NARROWING_ALLOWED, "C1", "abstract", "Scope claim C1 to tested shift.")
    req = WriterRequest(
        cluster_id="CL-001",
        sealed_evidence={"scale_metrics": {"directional_effect": 3.25}},
        verified_bib_keys=allowed_keys,
        writer_tickets=(ticket,),
        skill_roots=(tmp_path / "nonexistent",),
    )
    sys_p, usr_p = build_writer_prompts(req)
    assert "Press-Release Principle" in sys_p
    assert "Scope claim C1 to tested shift." in usr_p

    drafted, usage = draft_manuscript_sections(
        req,
        lambda _s, _u, validator: (
            validator(_sample_draft_dict()) or _sample_draft_dict(),
            {"tokens": 42},
        ),
    )
    assert drafted.title.startswith("Variance Adaptive")
    assert usage == {"tokens": 42}


def test_pipeline_drafted_manuscript_fallback_and_freshness(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    cluster_dir, scale_art = _write_sealed_cluster(run_dir)
    fig_res = generate_manuscript_figures(run_dir, cluster_dir, sealed_run=True)
    bib_entries = [
        {"cite_key": "vaswani2017", "title": "Attention Is All You Need", "venue": "NeurIPS", "year": 2017},
        *fig_res.software_bib_entries,
    ]
    draft = validate_draft_sections(_sample_draft_dict(), frozenset(e["cite_key"] for e in bib_entries))
    spec = ManuscriptBuildSpec(
        run_dir=run_dir,
        cluster_id="CL-001",
        research_contract_sha256="f" * 64,
        claims=scale_art["claims"],
        artifacts={k: Path(v) for k, v in scale_art["artifacts"].items()},
        bib_entries=bib_entries,
        figure_specs=fig_res.figure_specs,
        draft_sections=draft,
    )
    built = build_manuscript_and_audits(spec, AuditHooks(compile_fn=_fake_compile_fn, forensics_fn=_fake_forensics_fn))
    tex_text = built.tex_path.read_text(encoding="utf-8")
    bib_text = (run_dir / "manuscript" / "references.bib").read_text(encoding="utf-8")
    assert r"\usepackage{amsmath,amssymb}" in tex_text
    assert r"\section{Introduction}" in tex_text
    assert r"\section{Limitations and Scope}" in tex_text
    assert r"\cite{kassis2026scientific}" in tex_text
    assert "Kassis, T." in bib_text
    assert "10.48550/arXiv.2609.00065" in bib_text
    assert "fig_claim_effects.pdf" in tex_text
    assert "fig_mdl_comparison.pdf" in tex_text

    pre_audit = run_s14_deterministic_pre_audit(
        S14PreAuditRequest(
            tex_text=tex_text,
            verified_bib_keys=frozenset(e["cite_key"] for e in bib_entries),
            receipt_numbers=scale_art["receipt_numbers"],
        )
    )
    assert pre_audit.passed
    verify_four_freeze_receipts(run_dir / "audits", built.manuscript_pdf_sha256, research_contract_sha256="f" * 64)
    verify_pdf_and_tex_freshness(
        run_dir / "manuscript",
        built.pdf_path,
        built.tex_tree_sha256,
        built.manuscript_pdf_sha256,
        run_dir / "audits",
        "f" * 64,
    )
    fig_manifest = build_figure_manifest([run_dir / s["path"] for s in fig_res.figure_specs], base_dir=run_dir)
    assert json.loads(built.figure_manifest_path.read_text(encoding="utf-8")) == fig_manifest

    # Fallback retry purges stale aux/pdf outputs and compiles deterministic skeleton with figures.
    stale_aux = run_dir / "manuscript" / "manuscript.aux"
    stale_pdf = run_dir / "manuscript" / "manuscript.pdf"
    stale_aux.write_text("stale-aux", encoding="utf-8")
    stale_pdf.write_bytes(b"%PDF-stale")
    attempts = {"count": 0, "aux_existed_on_retry": None, "pdf_existed_on_retry": None}

    def _fail_draft_then_ok(tex_path: Path, out_dir: Path) -> subprocess.CompletedProcess[str]:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return subprocess.CompletedProcess(args=["fake"], returncode=1, stdout="", stderr="syntax error")
        attempts["aux_existed_on_retry"] = stale_aux.exists()
        attempts["pdf_existed_on_retry"] = stale_pdf.exists()
        return _fake_compile_fn(tex_path, out_dir)

    fallback_built = build_manuscript_and_audits(
        spec, AuditHooks(compile_fn=_fail_draft_then_ok, forensics_fn=_fake_forensics_fn)
    )
    assert attempts["count"] == 2
    assert attempts["aux_existed_on_retry"] is False
    assert attempts["pdf_existed_on_retry"] is False
    fallback_tex = fallback_built.tex_path.read_text(encoding="utf-8")
    assert r"\section{Introduction}" not in fallback_tex
    assert "fig_claim_effects.pdf" in fallback_tex
    verify_pdf_and_tex_freshness(
        run_dir / "manuscript",
        fallback_built.pdf_path,
        fallback_built.tex_tree_sha256,
        fallback_built.manuscript_pdf_sha256,
        run_dir / "audits",
        "f" * 64,
    )


def test_s14_sealed_evidence_allowlist_and_writer_contract_fallback(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_s14"
    cluster_dir, scale_art = _write_sealed_cluster(run_dir)
    ledger = {
        "topic": "LayerNorm shift",
        "contract_revision": 99,
        "problem_and_hypothesis": {
            "H0_confounder": "prep bug",
            "H1_consensus": "flat",
            "H2_alternative": "drop",
            "intended_scope": "natural shift",
            "placebo_token": "SECRET_PLACEBO",
            "digest_sha256": "deadbeef",
        },
        "success_contract": {"primary_metric": "accuracy_pp", "min_effect_delta": 2.5, "gate15_score": 0.99},
        "claims": [{"id": "C1", "statement": "Shift gain", "scope": "natural", "extra_secret": "hide"}],
        "experiments": [
            {
                "exp_id": "E1",
                "probe_kind": "counterexample",
                "target_claim_ids": ["C1"],
                "gate_b_state": "PERSISTENT",
                "measured_effect": 3.2,
                "replication_passed": True,
                "placebo_token": "SECRET_PLACEBO",
                "raw_digest": "abc123",
            }
        ],
    }
    (cluster_dir / "proposal_ledger.yaml").write_text(yaml.safe_dump(ledger), encoding="utf-8")
    evidence = _build_s14_sealed_evidence(cluster_dir, scale_art, ())
    rendered = json.dumps(evidence)
    assert "gate45_score" not in rendered
    assert "SECRET_PLACEBO" not in rendered
    assert "contract_revision" not in rendered
    assert "digest_sha256" not in rendered
    assert "extra_secret" not in rendered
    assert evidence["proposal_ledger"]["success_contract"] == {"primary_metric": "accuracy_pp", "min_effect_delta": 2.5}
    assert evidence["verified_envelope"]["claims"][0]["claim_id"] == "C1"

    m2m_path = cluster_dir / "m2m_operator_lock.json"
    m2m_path.write_text(json.dumps({"operator_token": "OpA"}), encoding="utf-8")
    (cluster_dir / "operator_ledger.yaml").write_text("claims: []\n", encoding="utf-8")
    contract = build_research_contract(
        ContractBuildRequest(
            cluster_id="CL-001",
            contract_revision=1,
            epoch_15=Epoch15Payload("a" * 64, "accuracy_pp", 2.5, {"venue": "ICLR", "year": 2026}),
            epoch_45=Epoch45Payload("b" * 64, "c" * 64, hashlib.sha256(m2m_path.read_bytes()).hexdigest()),
            epoch_48=Epoch48Payload("d" * 64, "none", ("probe/", "scale/"), ("C1", "C2")),
        )
    )
    write_contract_lock(contract, cluster_dir)

    from p_accept.evaluators.base import BaseOfflineEvaluator, EvalResponse

    class _AlwaysInvalidWriter(BaseOfflineEvaluator):
        provider = "mock"
        supports_vision = False

        def __init__(self) -> None:
            self.model = "mock:bad-writer"

        def complete_json(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> EvalResponse:
            del system_prompt, user_prompt, kwargs
            return EvalResponse(self.model, self.provider, "{}", {"title": "only-title"}, 10, 5)

    from cbe.runtime.journal import OperationJournal

    state = RunState("r1", "l1", OperatingMode.BOUNDED_AUTONOMOUS, FsmState.S14_DRAFT_AND_AUDIT, active_cluster_id="CL-001", clusters={"CL-001": {}})
    cfg = AutonomousStageConfig(
        research_model="mock:bad-writer",
        research_evaluator=_AlwaysInvalidWriter(),
        manuscript_hooks=AuditHooks(compile_fn=_fake_compile_fn, forensics_fn=_fake_forensics_fn),
    )
    with OperationJournal(run_dir) as journal:
        ctx = SimpleNamespace(run_dir=run_dir, verified_aris=None, journal=journal, lease=None, interrupts=None, outer_policy=None)
        outcome = _run_s14_draft_and_audit(state, ctx, cfg)
    assert outcome.event_kind == "AUDITS_EMITTED"
    manifest = json.loads((run_dir / "manuscript" / "build_manifest.json").read_text(encoding="utf-8"))
    assert "writer_fallback_reason" in manifest
    tex_text = Path(manifest["tex_path"]).read_text(encoding="utf-8")
    assert "fig_claim_effects.pdf" in tex_text
    assert r"\section{Introduction}" not in tex_text


def test_real_tinytex_compile_smoke_with_generated_figures(tmp_path: Path) -> None:
    tinytex_bin = Path.home() / "Library/TinyTeX/bin/universal-darwin/latexmk"
    if not shutil.which("latexmk") and not tinytex_bin.is_file():
        pytest.skip("latexmk not available on host")
    run_dir = tmp_path / "run_tex"
    cluster_dir, scale_art = _write_sealed_cluster(run_dir)
    fig_res = generate_manuscript_figures(run_dir, cluster_dir, sealed_run=True)
    bib_entries = [
        {"cite_key": "vaswani2017", "title": "Attention Is All You Need", "venue": "NeurIPS", "year": 2017},
        *fig_res.software_bib_entries,
    ]
    draft_dict = _sample_draft_dict()
    draft_dict["method"] += " Model obeys $$E = mc_0^2$$ with expectation $\\mathbb{E}[x_i]$, cost $5, and linebreak \\\\% ok."
    draft = validate_draft_sections(draft_dict, frozenset(e["cite_key"] for e in bib_entries))
    spec = ManuscriptBuildSpec(
        run_dir=run_dir,
        cluster_id="CL-001",
        research_contract_sha256="e" * 64,
        claims=scale_art["claims"],
        artifacts={k: Path(v) for k, v in scale_art["artifacts"].items()},
        bib_entries=bib_entries,
        figure_specs=fig_res.figure_specs,
        draft_sections=draft,
    )
    built = build_manuscript_and_audits(
        spec,
        AuditHooks(compile_fn=run_supervisor_latex_compile, forensics_fn=_fake_forensics_fn),
    )
    assert built.pdf_path.is_file()
    assert built.pdf_path.stat().st_size > 1000
    assert r"\section{Introduction}" in built.tex_path.read_text(encoding="utf-8")


def test_part_a_rejects_fsm_engine_and_removes_legacy_prose(tmp_path: Path) -> None:
    with pytest.raises(ContractError, match="Unsupported workspace engine"):
        validate_falsification_config(FalsificationConfig(engine="fsm"))
    with pytest.raises(ContractError, match="Unsupported workspace engine"):
        resolve_workspace_route(tmp_path, deliverable="workspace", workspace_profile="workspace-falsify", engine="fsm")
    with pytest.raises(ContractError, match="Missing task.json"):
        resolve_workspace_route(tmp_path, deliverable="workspace", workspace_profile="workspace-falsify")

    for py_path in sorted(Path("cbe/src/cbe/manuscript").glob("*.py")):
        text = py_path.read_text(encoding="utf-8").lower()
        assert "frontiersci" not in text
        assert "bench" not in text

    for runtime_file in (
        "cbe/src/cbe/runtime/workspace_env.py",
        "cbe/src/cbe/runtime/workspace_loop.py",
        "cbe/src/cbe/runtime/falsification_gate.py",
        "cbe/src/cbe/runtime/coverage_and_calibration.py",
    ):
        text = Path(runtime_file).read_text(encoding="utf-8").lower()
        assert "frontiersci" not in text
        scrubbed = text.replace("benchmark_sealed", "")
        assert "bench" not in scrubbed

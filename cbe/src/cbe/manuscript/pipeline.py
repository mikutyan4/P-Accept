"""Deterministic 5-step S14 manuscript build, four-audit emission, and S16 freshness guard."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from cbe.adapters.aris_wrapper import bind_claims_to_artifacts, run_supervisor_latex_compile
from cbe.contracts import (
    _BANNED_WRITER_TOKENS_RE,
    ContractError,
    IsolationViolationError,
    RenderTicket,
    WriterTicket,
    validate_ticket_kinds,
)
from cbe.manuscript.catalog import (
    REQUIRED_AUDIT_RECEIPTS,
    ProofAuditReceiptSpec,
    build_figure_manifest,
    build_verified_bib_catalog,
    emit_proof_audit_receipt,
    verify_four_freeze_receipts,
    verify_offline_citations,
)
from cbe.manuscript.writer import DraftedManuscriptSections, sanitize_section_latex
from cbe.state.store import atomic_write_json

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_LATEX_ESCAPES = (
    ("\\", r"\textbackslash{}"),
    ("&", r"\&"),
    ("%", r"\%"),
    ("$", r"\$"),
    ("#", r"\#"),
    ("_", r"\_"),
    ("{", r"\{"),
    ("}", r"\}"),
    ("~", r"\textasciitilde{}"),
    ("^", r"\textasciicircum{}"),
)
_BIB_KEY_SAFE_RE = re.compile(r"^[A-Za-z0-9_.:-]+$")
_LABEL_UNSAFE_RE = re.compile(r"[^A-Za-z0-9_:-]")
_UNSAFE_TEX_PATH_CHARS = frozenset({"{", "}", "%", "#"})

CompileFn = Callable[[Path, Path], subprocess.CompletedProcess[str]]
ForensicsFn = Callable[[Path, Path], Mapping[str, Any]]
ProofVerifierFn = Callable[[Path, Path], Mapping[str, Any]]


@dataclass(frozen=True)
class ManuscriptBuildSpec:
    """Inputs defining one sealed-claim S14 manuscript build and four-audit run."""

    run_dir: Path
    cluster_id: str
    research_contract_sha256: str
    claims: Sequence[Mapping[str, Any]]
    artifacts: Mapping[str, Path]
    bib_entries: Sequence[Mapping[str, Any]]
    figure_specs: Sequence[Mapping[str, Any]]
    writer_tickets: Sequence[WriterTicket] = ()
    render_tickets: Sequence[RenderTicket] = ()
    is_theory_cluster: bool = False
    non_theory_reason: str = "Empirical systems/ML study; no formal theorem proofs."
    draft_sections: DraftedManuscriptSections | None = None


@dataclass(frozen=True)
class ManuscriptBuildResult:
    """Hashed outputs produced by a passing S14 manuscript and four-audit build."""

    tex_path: Path
    pdf_path: Path
    tex_tree_sha256: str
    manuscript_pdf_sha256: str
    bib_catalog_path: Path
    figure_manifest_path: Path
    audit_receipt_digests: dict[str, str]


@dataclass(frozen=True)
class _RenderContext:
    spec: ManuscriptBuildSpec
    binding: Mapping[str, Any]
    catalog: Mapping[str, Mapping[str, Any]]
    figure_manifest: Mapping[str, str]


@dataclass(frozen=True)
class _CompileAuditContext:
    spec: ManuscriptBuildSpec
    manuscript_dir: Path
    tex_path: Path
    latex_text: str
    binding: Mapping[str, Any]
    catalog: Mapping[str, Mapping[str, Any]]


@dataclass(frozen=True)
class AuditHooks:
    """Optional injected runners for offline compilation, forensics, and proof checks."""

    compile_fn: CompileFn | None = None
    forensics_fn: ForensicsFn | None = None
    proof_verifier_fn: ProofVerifierFn | None = None


@dataclass(frozen=True)
class _CompiledPdf:
    path: Path
    sha256: str


def _escape_latex(raw_text: str) -> str:
    escaped = raw_text
    for needle, replacement in _LATEX_ESCAPES:
        escaped = escaped.replace(needle, replacement)
    return escaped


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_contained_regular_file(root: Path, target: Path, label: str) -> Path:
    if target.is_symlink():
        raise ContractError(f"Refusing symlink for {label}: {target}")
    if not target.is_file():
        raise ContractError(f"Missing regular file for {label}: {target}")
    resolved_root = root.resolve()
    resolved_target = target.resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise ContractError(f"Path escapes run_dir for {label}: {target}") from exc
    return resolved_target


def _collect_figure_paths(run_dir: Path, figure_specs: Sequence[Mapping[str, Any]]) -> list[Path]:
    collected: list[Path] = []
    for idx, fig in enumerate(figure_specs):
        for field_name in ("path", "script_path"):
            raw_ref = fig.get(field_name)
            if raw_ref is None:
                continue
            candidate = Path(raw_ref)
            resolved = candidate if candidate.is_absolute() else (run_dir / candidate)
            collected.append(_assert_contained_regular_file(run_dir, resolved, f"figure[{idx}].{field_name}"))
    return collected


def _render_bibtex(catalog: Mapping[str, Mapping[str, Any]]) -> str:
    entries: list[str] = []
    for cite_key, entry in sorted(catalog.items()):
        if not _BIB_KEY_SAFE_RE.match(cite_key):
            raise ContractError(f"Unsafe BibTeX cite_key: {cite_key!r}")
        title = _escape_latex(str(entry.get("title") or ""))
        venue = _escape_latex(str(entry.get("venue") or "Unknown Venue"))
        year = entry.get("year")
        author = str(entry.get("author") or "").strip()
        doi = str(entry.get("doi") or "").strip()
        author_line = f"  author = {{{_escape_latex(author)}}},\n" if author else ""
        doi_line = f"  doi = {{{_escape_latex(doi)}}},\n" if doi else ""
        year_line = f"  year = {{{_escape_latex(str(year))}}},\n" if year is not None else ""
        entries.append(
            f"@article{{{cite_key},\n"
            f"{author_line}"
            f"  title = {{{title}}},\n"
            f"  journal = {{{venue}}},\n"
            f"{year_line}"
            f"{doi_line}"
            "}"
        )
    return "\n\n".join(entries) + ("\n" if entries else "")


def _render_claims_section(ctx: _RenderContext) -> list[str]:
    text_by_id = {str(claim["id"]): str(claim.get("statement") or claim["id"]) for claim in ctx.spec.claims}
    lines = [r"\section{Sealed Empirical Claims}"]
    for bound_claim in ctx.binding["bound_claims"]:
        claim_id = str(bound_claim["claim_id"])
        source = _escape_latex(str(bound_claim["source"]))
        digest = str(bound_claim["artifact_sha256"])[:12]
        statement = _escape_latex(text_by_id.get(claim_id, claim_id))
        lines.append(
            f"\\paragraph{{{_escape_latex(claim_id)}}} {statement} "
            f"(artifact: \\texttt{{{source}}}, sha256: \\texttt{{{digest}}})."
        )
    return lines


def _safe_figure_relpath(raw_ref: str, run_dir: Path, manuscript_dir: Path) -> str:
    if any(ch in raw_ref for ch in _UNSAFE_TEX_PATH_CHARS):
        raise ContractError(f"Unsafe character in figure path: {raw_ref!r}")
    raw_path = Path(raw_ref)
    abs_path = raw_path if raw_path.is_absolute() else (run_dir / raw_path)
    rel_posix = Path(os.path.relpath(abs_path.resolve(), manuscript_dir)).as_posix()
    if any(ch in rel_posix for ch in _UNSAFE_TEX_PATH_CHARS):
        raise ContractError(f"Unsafe character in relative figure path: {rel_posix!r}")
    return rel_posix


def _render_figures_section(ctx: _RenderContext) -> list[str]:
    if not ctx.spec.figure_specs:
        return []
    manuscript_dir = (ctx.spec.run_dir / "manuscript").resolve()
    lines = [r"\section{Figures}"]
    for idx, fig in enumerate(ctx.spec.figure_specs, start=1):
        rel_posix = _safe_figure_relpath(str(fig["path"]), ctx.spec.run_dir, manuscript_dir)
        caption = _escape_latex(str(fig.get("caption") or f"Figure {idx}"))
        label = _LABEL_UNSAFE_RE.sub("_", str(fig.get("label") or fig.get("id") or f"fig:{idx}"))
        lines.extend(
            [
                r"\begin{figure}[ht]",
                r"\centering",
                f"\\includegraphics[width=0.9\\linewidth]{{{rel_posix}}}",
                f"\\caption{{{caption}}}",
                f"\\label{{{label}}}",
                r"\end{figure}",
            ]
        )
    return lines


def _render_tickets_section(spec: ManuscriptBuildSpec) -> list[str]:
    if not spec.writer_tickets and not spec.render_tickets:
        return []
    lines = [r"\section{Revision Closure Summary}"]
    for ticket in spec.writer_tickets:
        lines.append(
            f"\\noindent\\textbf{{{_escape_latex(ticket.claim_id)}}} "
            f"[{_escape_latex(ticket.ticket_type.value)}]: "
            f"{_escape_latex(ticket.closure_criterion)}\\\\"
        )
    for ticket in spec.render_tickets:
        lines.append(
            f"\\noindent\\textbf{{{_escape_latex(ticket.claim_id)}}} "
            f"[render:{_escape_latex(ticket.figure_or_section_ref)}]: "
            f"{_escape_latex(ticket.closure_criterion)}\\\\"
        )
    return lines


def _render_citations_section(catalog: Mapping[str, Mapping[str, Any]]) -> list[str]:
    if not catalog:
        return []
    cite_keys = sorted(catalog.keys())
    return [
        r"\section{Related Work}",
        "Relevant verified references: " + ", ".join(f"\\cite{{{key}}}" for key in cite_keys) + ".",
    ]


def compute_tex_tree_sha256(manuscript_dir: Path) -> str:
    """Hash every .tex and .bib file under manuscript_dir sorted by relative POSIX path."""
    if not manuscript_dir.is_dir():
        raise ContractError(f"Manuscript directory not found: {manuscript_dir}")
    tracked: list[Path] = []
    for suffix in ("*.tex", "*.bib"):
        for candidate in manuscript_dir.rglob(suffix):
            if candidate.is_symlink():
                raise ContractError(f"Refusing symlink in manuscript tree: {candidate}")
            if candidate.is_file():
                tracked.append(candidate)
    if not tracked:
        raise ContractError(f"No .tex or .bib files found in {manuscript_dir}.")
    root = manuscript_dir.resolve()
    hasher = hashlib.sha256()
    for path in sorted(tracked, key=lambda p: p.resolve().relative_to(root).as_posix()):
        rel = path.resolve().relative_to(root).as_posix()
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()


def _validate_render_tickets_firewall(render_tickets: Sequence[RenderTicket]) -> None:
    for ticket in render_tickets:
        for field_val in (
            ticket.claim_id,
            ticket.figure_or_section_ref,
            ticket.visibility_issue,
            ticket.closure_criterion,
        ):
            if _BANNED_WRITER_TOKENS_RE.search(field_val):
                raise IsolationViolationError(
                    f"RenderTicket firewall blocked banned token in claim {ticket.claim_id!r}."
                )


def _render_claims_table(ctx: _RenderContext) -> list[str]:
    text_by_id = {str(claim["id"]): str(claim.get("statement") or claim["id"]) for claim in ctx.spec.claims}
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\begin{tabular}{lllp{0.48\linewidth}}",
        r"\hline",
        r"\textbf{Claim} & \textbf{Source} & \textbf{SHA-256} & \textbf{Statement} \\",
        r"\hline",
    ]
    for bound_claim in ctx.binding["bound_claims"]:
        claim_id = _escape_latex(str(bound_claim["claim_id"]))
        source = _escape_latex(str(bound_claim["source"]))
        digest = str(bound_claim["artifact_sha256"])[:12]
        statement = _escape_latex(text_by_id.get(str(bound_claim["claim_id"]), str(bound_claim["claim_id"])))
        lines.append(f"{claim_id} & \\texttt{{{source}}} & \\texttt{{{digest}}} & {statement} \\\\")
    lines.extend([r"\hline", r"\end{tabular}", r"\caption{Sealed empirical claims bound to SHA-256 verified artifacts.}", r"\end{table}"])
    return lines


def _render_software_attribution(catalog: Mapping[str, Mapping[str, Any]]) -> list[str]:
    if "kassis2026scientific" not in catalog:
        return []
    return [
        r"\paragraph{Visualization Attribution} Publication figures follow accessible colorblind-safe "
        r"visualization standards from Scientific Agent Skills~\cite{kassis2026scientific} "
        r"(MIT License, K-Dense Inc.)."
    ]


def _render_drafted_related_work(
    catalog: Mapping[str, Mapping[str, Any]],
    related_text: str,
) -> list[str]:
    lines = [r"\section{Related Work}", sanitize_section_latex(related_text)]
    non_software_keys = sorted(key for key in catalog if key != "kassis2026scientific")
    if non_software_keys:
        lines.append("Verified references: " + ", ".join(f"\\cite{{{key}}}" for key in non_software_keys) + ".")
    return lines


def _render_drafted_article(
    ctx: _RenderContext,
    draft: DraftedManuscriptSections,
) -> list[str]:
    lines = [
        r"\documentclass[11pt]{article}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage{graphicx}",
        r"\usepackage[margin=1in]{geometry}",
        f"\\title{{{sanitize_section_latex(draft.title)}}}",
        r"\author{}",
        r"\date{}",
        r"\begin{document}",
        r"\maketitle",
        r"\begin{abstract}",
        sanitize_section_latex(draft.abstract),
        r"\end{abstract}",
        r"\section{Introduction}",
        sanitize_section_latex(draft.introduction),
        *_render_drafted_related_work(ctx.catalog, draft.related_work),
        r"\section{Method}",
        sanitize_section_latex(draft.method),
        r"\section{Experiments}",
        sanitize_section_latex(draft.experiments),
        *_render_claims_table(ctx),
        *_render_claims_section(ctx),
        *_render_figures_section(ctx),
        r"\section{Limitations and Scope}",
        sanitize_section_latex(draft.limitations),
        r"\section{Conclusion}",
        sanitize_section_latex(draft.conclusion),
        *_render_software_attribution(ctx.catalog),
    ]
    if draft.reproducibility_note:
        lines.extend([r"\paragraph{Reproducibility}", sanitize_section_latex(draft.reproducibility_note)])
    lines.extend([*_render_tickets_section(ctx.spec), r"\bibliographystyle{plain}", r"\bibliography{references}", r"\end{document}"])
    return lines


def render_constrained_latex(
    spec: ManuscriptBuildSpec,
    binding: Mapping[str, Any],
    catalog: Mapping[str, Mapping[str, Any]],
    figure_manifest: Mapping[str, str],
) -> tuple[str, str]:
    """Validate firewalled tickets and render deterministic LaTeX + BibTeX from sealed inputs."""
    validate_ticket_kinds((*spec.writer_tickets, *spec.render_tickets))
    _validate_render_tickets_firewall(spec.render_tickets)
    ctx = _RenderContext(spec, binding, catalog, figure_manifest)
    if spec.draft_sections is not None:
        return "\n".join(_render_drafted_article(ctx, spec.draft_sections)) + "\n", _render_bibtex(catalog)
    lines = [
        r"\documentclass{article}",
        r"\usepackage{graphicx}",
        f"\\title{{{_escape_latex(spec.cluster_id)}}}",
        r"\begin{document}",
        r"\maketitle",
        *_render_claims_section(ctx),
        *_render_figures_section(ctx),
        *_render_citations_section(catalog),
        *_render_tickets_section(spec),
        r"\bibliographystyle{plain}",
        r"\bibliography{references}",
        r"\end{document}",
    ]
    return "\n".join(lines) + "\n", _render_bibtex(catalog)


def _emit_claim_audit(audits_dir: Path, ctx: _CompileAuditContext, pdf_sha: str) -> None:
    missing = [
        str(entry["claim_id"])
        for entry in ctx.binding["bound_claims"]
        if not re.search(rf"\b{re.escape(_escape_latex(str(entry['claim_id'])))}\b", ctx.latex_text)
    ]
    receipt = {
        "audit_skill": "paper-claim-audit",
        "verdict": "PASS" if not missing else "FAIL",
        "bound_claim_count": len(ctx.binding["bound_claims"]),
        "missing_claims": missing,
        "binding_digest": ctx.binding["binding_digest"],
        "manuscript_pdf_sha256": pdf_sha,
        "research_contract_sha256": ctx.spec.research_contract_sha256,
    }
    atomic_write_json(audits_dir / "PAPER_CLAIM_AUDIT.json", receipt)


def _emit_citation_audit(audits_dir: Path, ctx: _CompileAuditContext, pdf_sha: str) -> None:
    receipt = verify_offline_citations(ctx.latex_text, ctx.catalog)
    receipt["manuscript_pdf_sha256"] = pdf_sha
    receipt["research_contract_sha256"] = ctx.spec.research_contract_sha256
    atomic_write_json(audits_dir / "CITATION_AUDIT.json", receipt)


def _emit_forensics_audit(
    audits_dir: Path,
    ctx: _CompileAuditContext,
    compiled: _CompiledPdf,
    forensics_fn: ForensicsFn | None,
) -> None:
    if forensics_fn is None:
        raise ContractError(
            "INTEGRITY_FORENSICS requires an explicit forensics_fn backed by verified Anti-Autoresearch."
        )
    raw = dict(forensics_fn(ctx.manuscript_dir, compiled.path))
    if "verdict" not in raw:
        raise ContractError("INTEGRITY_FORENSICS scanner omitted required 'verdict' field.")
    raw["audit_skill"] = "integrity-forensics"
    raw["manuscript_pdf_sha256"] = compiled.sha256
    raw["research_contract_sha256"] = ctx.spec.research_contract_sha256
    atomic_write_json(audits_dir / "INTEGRITY_FORENSICS.json", raw)
    if str(raw["verdict"]) != "PASS":
        raise ContractError(f"INTEGRITY_FORENSICS audit failed (verdict={raw['verdict']!r}): {raw.get('findings')}")


def _emit_proof_audit(
    audits_dir: Path,
    ctx: _CompileAuditContext,
    compiled: _CompiledPdf,
    proof_verifier_fn: ProofVerifierFn | None,
) -> None:
    if not ctx.spec.is_theory_cluster:
        reason = ctx.spec.non_theory_reason.strip()
        if not reason:
            raise ContractError("Non-theory PROOF_AUDIT NOT_APPLICABLE requires an explicit non_theory_reason.")
        verdict, notes = "NOT_APPLICABLE", reason
    else:
        if proof_verifier_fn is None:
            raise ContractError("Theory cluster requires explicit proof_verifier_fn; cannot auto-pass PROOF_AUDIT.")
        outcome = proof_verifier_fn(ctx.manuscript_dir, compiled.path)
        verdict, notes = str(outcome.get("verdict") or ""), str(outcome.get("notes") or "")
        if verdict == "NOT_APPLICABLE":
            raise ContractError("Theory cluster PROOF_AUDIT cannot return NOT_APPLICABLE.")
    emit_proof_audit_receipt(
        ProofAuditReceiptSpec(audits_dir, verdict, compiled.sha256, ctx.spec.research_contract_sha256, notes)
    )


def _compile_pdf(tex_path: Path, manuscript_dir: Path, compile_fn: CompileFn | None) -> _CompiledPdf:
    runner = compile_fn if compile_fn is not None else run_supervisor_latex_compile
    proc = runner(tex_path, manuscript_dir)
    if proc.returncode != 0:
        raise ContractError(f"LaTeX compile failed (rc={proc.returncode}): {proc.stderr[-500:]}")
    pdf_path = manuscript_dir / f"{tex_path.stem}.pdf"
    if pdf_path.is_symlink() or not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        raise ContractError(f"Compiled PDF missing, symlinked, or empty: {pdf_path}")
    return _CompiledPdf(pdf_path, _sha256_file(pdf_path))


def _emit_four_audits(
    ctx: _CompileAuditContext,
    audits_dir: Path,
    compiled: _CompiledPdf,
    active_hooks: AuditHooks,
) -> tuple[Path, str, dict[str, str]]:
    audits_dir.mkdir(parents=True, exist_ok=True)
    _emit_claim_audit(audits_dir, ctx, compiled.sha256)
    _emit_citation_audit(audits_dir, ctx, compiled.sha256)
    _emit_forensics_audit(audits_dir, ctx, compiled, active_hooks.forensics_fn)
    _emit_proof_audit(audits_dir, ctx, compiled, active_hooks.proof_verifier_fn)
    verify_four_freeze_receipts(audits_dir, compiled.sha256, research_contract_sha256=ctx.spec.research_contract_sha256)
    digests = {name: _sha256_file(audits_dir / name) for name in REQUIRED_AUDIT_RECEIPTS}
    return compiled.path, compiled.sha256, digests


def compile_and_emit_four_audits(
    ctx: _CompileAuditContext,
    audits_dir: Path,
    hooks: AuditHooks | None = None,
) -> tuple[Path, str, dict[str, str]]:
    """Compile manuscript PDF, write all four PDF+contract-bound audit receipts, and verify."""
    active_hooks = hooks if hooks is not None else AuditHooks()
    compiled = _compile_pdf(ctx.tex_path, ctx.manuscript_dir, active_hooks.compile_fn)
    return _emit_four_audits(ctx, audits_dir, compiled, active_hooks)


def _prepare_and_write_sources(
    spec: ManuscriptBuildSpec,
    manuscript_dir: Path,
) -> tuple[_CompileAuditContext, str, Path, Path]:
    binding = bind_claims_to_artifacts(spec.claims, spec.artifacts, allowed_root=spec.run_dir)
    catalog = build_verified_bib_catalog(spec.bib_entries)
    manuscript_dir.mkdir(parents=True, exist_ok=True)
    bib_catalog_path = manuscript_dir / "verified_bib_catalog.json"
    atomic_write_json(bib_catalog_path, catalog)
    figure_manifest = build_figure_manifest(_collect_figure_paths(spec.run_dir, spec.figure_specs), base_dir=spec.run_dir)
    figure_manifest_path = manuscript_dir / "figure_manifest.json"
    atomic_write_json(figure_manifest_path, figure_manifest)
    latex_text, bibtex_text = render_constrained_latex(spec, binding, catalog, figure_manifest)
    tex_path = manuscript_dir / "manuscript.tex"
    tex_path.write_text(latex_text, encoding="utf-8")
    (manuscript_dir / "references.bib").write_text(bibtex_text, encoding="utf-8")
    ctx = _CompileAuditContext(spec, manuscript_dir, tex_path, latex_text, binding, catalog)
    return ctx, compute_tex_tree_sha256(manuscript_dir), bib_catalog_path, figure_manifest_path


def _purge_stale_latex_outputs(manuscript_dir: Path) -> None:
    for ext in ("aux", "bbl", "blg", "out", "toc", "log", "fls", "fdb_latexmk", "pdf"):
        (manuscript_dir / f"manuscript.{ext}").unlink(missing_ok=True)


def build_manuscript_and_audits(
    spec: ManuscriptBuildSpec,
    hooks: AuditHooks | None = None,
) -> ManuscriptBuildResult:
    """Execute the deterministic 5-step S14 build and four-audit verification pipeline."""
    if not _HEX64_RE.match(spec.research_contract_sha256):
        raise ContractError("ManuscriptBuildSpec requires a 64-hex research_contract_sha256.")
    active_hooks = hooks if hooks is not None else AuditHooks()
    manuscript_dir = spec.run_dir / "manuscript"
    ctx, tex_tree_sha, bib_catalog_path, figure_manifest_path = _prepare_and_write_sources(spec, manuscript_dir)
    try:
        compiled = _compile_pdf(ctx.tex_path, ctx.manuscript_dir, active_hooks.compile_fn)
    except ContractError:
        if spec.draft_sections is None:
            raise
        _purge_stale_latex_outputs(manuscript_dir)
        fallback_spec = replace(spec, draft_sections=None)
        ctx, tex_tree_sha, bib_catalog_path, figure_manifest_path = _prepare_and_write_sources(
            fallback_spec, manuscript_dir
        )
        compiled = _compile_pdf(ctx.tex_path, ctx.manuscript_dir, active_hooks.compile_fn)
    pdf_path, pdf_sha, digests = _emit_four_audits(ctx, spec.run_dir / "audits", compiled, active_hooks)
    return ManuscriptBuildResult(
        tex_path=ctx.tex_path,
        pdf_path=pdf_path,
        tex_tree_sha256=tex_tree_sha,
        manuscript_pdf_sha256=pdf_sha,
        bib_catalog_path=bib_catalog_path,
        figure_manifest_path=figure_manifest_path,
        audit_receipt_digests=digests,
    )


def _verify_figure_manifest_digests(manuscript_dir: Path) -> None:
    manifest_path = manuscript_dir / "figure_manifest.json"
    if not manifest_path.is_file():
        return
    if manifest_path.is_symlink():
        raise ContractError(f"Refusing symlinked figure manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, Mapping):
        raise ContractError(f"figure_manifest.json must be a JSON object: {manifest_path}")
    run_dir = manuscript_dir.parent
    for rel_key, expected_sha in manifest.items():
        if not isinstance(rel_key, str) or not isinstance(expected_sha, str) or not _HEX64_RE.match(expected_sha):
            raise ContractError(f"Malformed entry in figure_manifest.json: {rel_key!r}")
        fig_path = _assert_contained_regular_file(run_dir, run_dir / rel_key, f"figure_manifest:{rel_key}")
        actual_sha = _sha256_file(fig_path)
        if actual_sha != expected_sha:
            raise ContractError(f"Stale figure artifact {rel_key}: {actual_sha} != {expected_sha}")


# clean-code-guard exception: caller contract for S16 freeze guard specifies these 6 parameters;
# revisit trigger: pack into a FreshnessExpectation frozen dataclass once S16 caller is refactored.
def verify_pdf_and_tex_freshness(
    manuscript_dir: Path,
    pdf_path: Path,
    expected_tex_tree_sha: str,
    expected_pdf_sha: str,
    audits_dir: Path,
    research_contract_sha256: str,
) -> None:
    """Four-way S16 freshness guard preventing stale-PDF or post-compile .tex/.bib freeze races."""
    if not _HEX64_RE.match(expected_tex_tree_sha) or not _HEX64_RE.match(expected_pdf_sha):
        raise ContractError("Freshness check requires 64-hex tex_tree and PDF digests.")
    actual_tex_sha = compute_tex_tree_sha256(manuscript_dir)
    if actual_tex_sha != expected_tex_tree_sha:
        raise ContractError(f"Stale manuscript source tree: {actual_tex_sha} != {expected_tex_tree_sha}")
    _verify_figure_manifest_digests(manuscript_dir)
    if pdf_path.is_symlink() or not pdf_path.is_file():
        raise ContractError(f"Manuscript PDF missing or symlinked: {pdf_path}")
    actual_pdf_sha = _sha256_file(pdf_path)
    if actual_pdf_sha != expected_pdf_sha:
        raise ContractError(f"Manuscript PDF hash mismatch: {actual_pdf_sha} != {expected_pdf_sha}")
    verify_four_freeze_receipts(audits_dir, expected_pdf_sha, research_contract_sha256=research_contract_sha256)

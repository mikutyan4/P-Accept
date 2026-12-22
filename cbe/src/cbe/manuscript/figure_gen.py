"""Deterministic scientific figure generator from sealed on-disk evidence artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cbe.contracts import ContractError
from cbe.manuscript.skill_loader import load_optional_skill_excerpt

_OKABE_ITO_BLUE = "#0072B2"
_OKABE_ITO_VERMILION = "#D55E00"
_OKABE_ITO_GREEN = "#009E73"
_OKABE_ITO_PURPLE = "#CC79A7"
_OKABE_ITO_ORANGE = "#E69F00"
_OKABE_ITO_SKY = "#56B4E9"
_OKABE_ITO_PALETTE = (
    _OKABE_ITO_BLUE,
    _OKABE_ITO_VERMILION,
    _OKABE_ITO_GREEN,
    _OKABE_ITO_PURPLE,
    _OKABE_ITO_ORANGE,
    _OKABE_ITO_SKY,
)
_FIG_WIDTH_IN = 135.0 / 25.4
_FIG_HEIGHT_IN = 78.0 / 25.4
_PNG_DPI = 300
_STYLE_OVERRIDES: dict[str, Any] = {
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.color": "#999999",
    "grid.linewidth": 0.5,
    "font.size": 8.0,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.0,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#CCCCCC",
}
_PDF_DETERMINISTIC_METADATA: dict[str, Any] = {
    "CreationDate": None,
    "ModDate": None,
    "Creator": "cbe-scientific-visualization",
    "Producer": "matplotlib",
}
_PNG_METADATA: dict[str, str] = {"Software": "cbe-scientific-visualization"}

SCIENTIFIC_VIS_BIB_ENTRY: dict[str, Any] = {
    "cite_key": "kassis2026scientific",
    "author": "Kassis, T. and Agarwal, V. and He, Y. and Patel, D. and Brueckner, A. M.",
    "title": "Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents",
    "venue": "arXiv:2609.00065",
    "year": 2026,
    "doi": "10.48550/arXiv.2609.00065",
    "source_origin": "scientific_visualization_skill",
}


@dataclass(frozen=True)
class FigureGenResult:
    """Generated figure specs and software citation entries for S14 assembly."""

    figure_specs: tuple[dict[str, Any], ...]
    software_bib_entries: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class _ClaimEffectRow:
    claim_id: str
    probe_effect: float | None
    scale_effect: float | None
    p_value: float | None
    holm_accepted: bool | None


@dataclass(frozen=True)
class _MdlContrastRow:
    label: str
    delta_nll: float
    bic_floor: float
    mdl_delta_bits: float
    passed: bool


@dataclass(frozen=True)
class _SavedFigureFiles:
    pdf_path: Path
    png_path: Path
    pdf_sha256: str
    png_sha256: str


@dataclass(frozen=True)
class _ProvenanceRequest:
    out_dir: Path
    run_dir: Path
    stem: str
    saved: _SavedFigureFiles
    raw_sources: tuple[Path, ...]
    transformations: tuple[str, ...]
    accessible_encoding: str
    skill_md_sha256: str | None


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite_float(raw: Any) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    numeric = float(raw)
    return numeric if math.isfinite(numeric) else None


def _assert_no_symlink_file(path: Path, label: str) -> None:
    if path.is_symlink():
        raise ContractError(f"Refusing symlink for {label}: {path}")


def _read_regular_json(path: Path) -> tuple[dict[str, Any], Path] | None:
    if path.is_symlink():
        raise ContractError(f"Refusing symlinked evidence artifact: {path}")
    if not path.is_file():
        return None
    parsed = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ContractError(f"Evidence artifact must be a JSON object: {path}")
    return parsed, path


def _ensure_figures_dir(run_dir: Path) -> Path:
    manuscript_dir = run_dir / "manuscript"
    figures_dir = manuscript_dir / "figures"
    for dir_path in (manuscript_dir, figures_dir):
        if dir_path.is_symlink():
            raise ContractError(f"Refusing symlinked manuscript directory: {dir_path}")
    figures_dir.mkdir(parents=True, exist_ok=True)
    return figures_dir


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    _assert_no_symlink_file(target, str(target.name))
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(payload)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _save_figure_atomic(fig: matplotlib.figure.Figure, figures_dir: Path, stem: str) -> _SavedFigureFiles:
    pdf_path = figures_dir / f"{stem}.pdf"
    png_path = figures_dir / f"{stem}.png"
    _assert_no_symlink_file(pdf_path, f"{stem}.pdf")
    _assert_no_symlink_file(png_path, f"{stem}.png")
    with tempfile.NamedTemporaryFile(dir=figures_dir, suffix=".pdf.tmp", delete=False) as pdf_tmp:
        pdf_tmp_path = Path(pdf_tmp.name)
    with tempfile.NamedTemporaryFile(dir=figures_dir, suffix=".png.tmp", delete=False) as png_tmp:
        png_tmp_path = Path(png_tmp.name)
    try:
        fig.savefig(pdf_tmp_path, format="pdf", bbox_inches=None, facecolor="#FFFFFF", metadata=_PDF_DETERMINISTIC_METADATA)
        fig.savefig(png_tmp_path, format="png", dpi=_PNG_DPI, bbox_inches=None, facecolor="#FFFFFF", metadata=_PNG_METADATA)
        pdf_sha = _sha256_file(pdf_tmp_path)
        png_sha = _sha256_file(png_tmp_path)
        os.replace(pdf_tmp_path, pdf_path)
        os.replace(png_tmp_path, png_path)
    except Exception:
        pdf_tmp_path.unlink(missing_ok=True)
        png_tmp_path.unlink(missing_ok=True)
        raise
    return _SavedFigureFiles(pdf_path=pdf_path, png_path=png_path, pdf_sha256=pdf_sha, png_sha256=png_sha)


def _build_skill_attribution(skill_md_sha256: str | None) -> dict[str, Any]:
    return {
        "skill_name": "scientific-visualization",
        "version": "1.2",
        "license": "MIT",
        "author": "K-Dense Inc.",
        "citation": "arXiv:2609.00065",
        "skill_loaded_from_disk": skill_md_sha256 is not None,
        "skill_md_sha256": skill_md_sha256,
    }


def _write_provenance(req: _ProvenanceRequest) -> Path:
    run_root = req.run_dir.resolve()
    raw_entries = [
        {"path": src.resolve().relative_to(run_root).as_posix(), "sha256": _sha256_file(src)}
        for src in req.raw_sources
    ]
    payload = {
        "schema_version": "cbe.v1.figure_provenance",
        "figure_id": req.stem,
        "raw_sources": raw_entries,
        "transformations": list(req.transformations),
        "palette": "okabe_ito_on_white",
        "palette_hex": list(_OKABE_ITO_PALETTE),
        "accessible_encoding": req.accessible_encoding,
        "pdf_sha256": req.saved.pdf_sha256,
        "png_sha256": req.saved.png_sha256,
        "skill_attribution": _build_skill_attribution(req.skill_md_sha256),
    }
    prov_path = req.out_dir / f"{req.stem}.provenance.json"
    _atomic_write_bytes(prov_path, (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return prov_path


def _extract_probe_effects(doc: Mapping[str, Any]) -> dict[str, tuple[float, float | None]]:
    out: dict[str, tuple[float, float | None]] = {}
    for entry in doc.get("claims") or ():
        if not isinstance(entry, Mapping) or not entry.get("claim_id"):
            continue
        effect = _finite_float(entry.get("effect"))
        if effect is None:
            continue
        out[str(entry["claim_id"])] = (effect, _finite_float(entry.get("p_value")))
    return out


def _extract_scale_effects(doc: Mapping[str, Any]) -> dict[str, tuple[float, float | None, bool | None]]:
    out: dict[str, tuple[float, float | None, bool | None]] = {}
    for entry in doc.get("claims") or ():
        if not isinstance(entry, Mapping) or not entry.get("id"):
            continue
        effect = _finite_float(entry.get("value"))
        if effect is None:
            continue
        holm_raw = entry.get("holm_accepted")
        holm_flag = holm_raw if isinstance(holm_raw, bool) else None
        out[str(entry["id"])] = (effect, _finite_float(entry.get("p_value")), holm_flag)
    return out


def _collect_claim_effect_rows(cluster_dir: Path) -> tuple[list[_ClaimEffectRow], list[Path]]:
    env_loaded = _read_regular_json(cluster_dir / "verified_envelope.json")
    metrics_loaded = _read_regular_json(cluster_dir / "scale" / "metrics.json")
    probe_map = _extract_probe_effects(env_loaded[0]) if env_loaded else {}
    scale_map = _extract_scale_effects(metrics_loaded[0]) if metrics_loaded else {}
    sources: list[Path] = []
    if env_loaded and probe_map:
        sources.append(env_loaded[1])
    if metrics_loaded and scale_map:
        sources.append(metrics_loaded[1])
    ordered_ids = list(dict.fromkeys([*probe_map.keys(), *scale_map.keys()]))
    rows: list[_ClaimEffectRow] = []
    for cid in ordered_ids:
        probe_eff, probe_p = probe_map.get(cid, (None, None))
        scale_eff, scale_p, holm_flag = scale_map.get(cid, (None, None, None))
        rows.append(_ClaimEffectRow(cid, probe_eff, scale_eff, scale_p if scale_p is not None else probe_p, holm_flag))
    return rows, sources


def _collect_mdl_rows(cluster_dir: Path) -> tuple[list[_MdlContrastRow], list[Path]]:
    accepted = _read_regular_json(cluster_dir / "probe" / "accepted" / "mdl_result.json")
    loaded = accepted if accepted is not None else _read_regular_json(cluster_dir / "probe" / "mdl_result.json")
    if loaded is None:
        return [], []
    doc, path = loaded
    rows: list[_MdlContrastRow] = []
    for key, label in (("mdl_m1_vs_m0", "M1 vs M0"), ("mdl_m2_vs_m1", "M2 vs M1")):
        entry = doc.get(key)
        if not isinstance(entry, Mapping):
            continue
        delta_nll = _finite_float(entry.get("delta_nll"))
        bic_floor = _finite_float(entry.get("bic_floor"))
        mdl_bits = _finite_float(entry.get("mdl_delta_bits"))
        if delta_nll is None or bic_floor is None or mdl_bits is None:
            continue
        rows.append(_MdlContrastRow(label, delta_nll, bic_floor, mdl_bits, bool(entry.get("passed", False))))
    return rows, ([path] if rows else [])


def _annotate_bar_value(ax: matplotlib.axes.Axes, x_pos: float, height: float, suffix: str = "") -> None:
    span = max(abs(height), 0.05)
    offset = 0.03 * span if height >= 0 else -0.03 * span
    va = "bottom" if height >= 0 else "top"
    ax.text(x_pos, height + offset, f"{height:.3f}{suffix}", ha="center", va=va, fontsize=6.5, color="#222222")


def _format_effect_label(row: _ClaimEffectRow) -> str:
    parts: list[str] = []
    if row.p_value is not None:
        parts.append(f"p={row.p_value:.3g}")
    if row.holm_accepted is True:
        parts.append("Holm+")
    elif row.holm_accepted is False:
        parts.append("Holm-")
    return f"{row.claim_id}\n({', '.join(parts)})" if parts else row.claim_id


def _render_claim_effects_figure(
    rows: Sequence[_ClaimEffectRow],
    figures_dir: Path,
) -> _SavedFigureFiles:
    has_probe = any(row.probe_effect is not None for row in rows)
    has_scale = any(row.scale_effect is not None for row in rows)
    positions = np.arange(len(rows), dtype=np.float64)
    bar_width = 0.36 if (has_probe and has_scale) else 0.52
    with plt.rc_context(_STYLE_OVERRIDES):
        fig, ax = plt.subplots(figsize=(_FIG_WIDTH_IN, _FIG_HEIGHT_IN), layout="constrained")
        if has_probe:
            vals = [row.probe_effect if row.probe_effect is not None else np.nan for row in rows]
            xs = positions - bar_width / 2.0 if has_scale else positions
            ax.bar(xs, vals, width=bar_width, color=_OKABE_ITO_SKY, edgecolor="#222222", linewidth=0.7, hatch="//", label="Probe envelope")
            for x_pos, val in zip(xs, vals, strict=True):
                if math.isfinite(val):
                    _annotate_bar_value(ax, float(x_pos), float(val))
        if has_scale:
            vals = [row.scale_effect if row.scale_effect is not None else np.nan for row in rows]
            xs = positions + bar_width / 2.0 if has_probe else positions
            ax.bar(xs, vals, width=bar_width, color=_OKABE_ITO_BLUE, edgecolor="#222222", linewidth=0.7, label="Full-scale verified")
            for x_pos, row, val in zip(xs, rows, vals, strict=True):
                if math.isfinite(val):
                    marker = "*" if row.holm_accepted is True else ""
                    _annotate_bar_value(ax, float(x_pos), float(val), suffix=marker)
        ax.axhline(0.0, color="#333333", linewidth=0.9)
        ax.set_xticks(positions)
        ax.set_xticklabels([_format_effect_label(row) for row in rows])
        ax.set_ylabel("Directional effect size (metric units)")
        ax.set_title(f"Verified Claim Directional Effects (n={len(rows)} claims; zero baseline)")
        ax.margins(y=0.22)
        ax.legend(loc="best")
        saved = _save_figure_atomic(fig, figures_dir, "fig_claim_effects")
        plt.close(fig)
    return saved


def _render_mdl_comparison_figure(
    rows: Sequence[_MdlContrastRow],
    figures_dir: Path,
) -> _SavedFigureFiles:
    positions = np.arange(len(rows), dtype=np.float64)
    bar_width = 0.34
    with plt.rc_context(_STYLE_OVERRIDES):
        fig, (ax_nll, ax_bits) = plt.subplots(1, 2, figsize=(_FIG_WIDTH_IN, _FIG_HEIGHT_IN), layout="constrained")
        nll_vals = [row.delta_nll for row in rows]
        bic_vals = [row.bic_floor for row in rows]
        ax_nll.bar(positions - bar_width / 2.0, nll_vals, width=bar_width, color=_OKABE_ITO_BLUE, edgecolor="#222222", linewidth=0.7, label="Delta NLL (nats)")
        ax_nll.bar(positions + bar_width / 2.0, bic_vals, width=bar_width, color=_OKABE_ITO_VERMILION, edgecolor="#222222", linewidth=0.7, hatch="\\\\", label="BIC floor (nats)")
        for x_pos, val in zip(positions - bar_width / 2.0, nll_vals, strict=True):
            _annotate_bar_value(ax_nll, float(x_pos), float(val))
        for x_pos, val in zip(positions + bar_width / 2.0, bic_vals, strict=True):
            _annotate_bar_value(ax_nll, float(x_pos), float(val))
        ax_nll.axhline(0.0, color="#333333", linewidth=0.9)
        ax_nll.set_xticks(positions)
        ax_nll.set_xticklabels([row.label for row in rows])
        ax_nll.set_ylabel("NLL / BIC threshold (nats)")
        ax_nll.set_title("Compression Gain vs BIC Floor")
        ax_nll.margins(y=0.22)
        ax_nll.legend(loc="best")

        bit_vals = [row.mdl_delta_bits for row in rows]
        bit_colors = [_OKABE_ITO_GREEN if row.passed else _OKABE_ITO_ORANGE for row in rows]
        bit_hatches = ["" if row.passed else "xx" for row in rows]
        for x_pos, row, color, hatch in zip(positions, rows, bit_colors, bit_hatches, strict=True):
            ax_bits.bar(x_pos, row.mdl_delta_bits, width=0.5, color=color, edgecolor="#222222", linewidth=0.7, hatch=hatch, label="PASS" if row.passed else "FAIL")
            _annotate_bar_value(ax_bits, float(x_pos), row.mdl_delta_bits, suffix=(" (P)" if row.passed else " (F)"))
        ax_bits.axhline(0.0, color="#333333", linewidth=0.9)
        ax_bits.set_xticks(positions)
        ax_bits.set_xticklabels([row.label for row in rows])
        ax_bits.set_ylabel("MDL delta (bits)")
        ax_bits.set_title("MDL Description-Length Delta")
        ax_bits.margins(y=0.22)
        handles, labels = ax_bits.get_legend_handles_labels()
        unique_legend = dict(zip(labels, handles, strict=True))
        ax_bits.legend(unique_legend.values(), unique_legend.keys(), loc="best")
        fig.suptitle(f"Model Compression Comparison (n={len(rows)} nested contrasts)", fontsize=9.5)
        saved = _save_figure_atomic(fig, figures_dir, "fig_mdl_comparison")
        plt.close(fig)
    return saved


def _spec_entry(run_dir: Path, saved: _SavedFigureFiles, prov_path: Path, caption: str) -> dict[str, Any]:
    run_root = run_dir.resolve()
    return {
        "id": saved.pdf_path.stem,
        "label": f"fig:{saved.pdf_path.stem.replace('_', '-')}",
        "path": saved.pdf_path.resolve().relative_to(run_root).as_posix(),
        "png_path": saved.png_path.resolve().relative_to(run_root).as_posix(),
        "provenance_path": prov_path.resolve().relative_to(run_root).as_posix(),
        "caption": caption,
    }


@dataclass(frozen=True)
class _FigureEmitContext:
    run_dir: Path
    figures_dir: Path
    skill_sha: str | None


def _emit_claim_effects_spec(
    ctx: _FigureEmitContext,
    rows: Sequence[_ClaimEffectRow],
    raw_sources: Sequence[Path],
) -> dict[str, Any]:
    saved = _render_claim_effects_figure(rows, ctx.figures_dir)
    prov = _write_provenance(
        _ProvenanceRequest(
            ctx.figures_dir,
            ctx.run_dir,
            "fig_claim_effects",
            saved,
            tuple(raw_sources),
            ("identity_plot_from_sealed_artifacts", "zero_baseline_bars", "direct_value_labels"),
            "Okabe-Ito palette with hatching distinguishing probe vs full-scale bars, direct labels, and Holm markers.",
            ctx.skill_sha,
        )
    )
    return _spec_entry(
        ctx.run_dir,
        saved,
        prov,
        f"Verified directional effect sizes across {len(rows)} claim(s) from sealed probe and/or full-scale artifacts (zero baseline; * denotes Holm acceptance).",
    )


def _emit_mdl_comparison_spec(
    ctx: _FigureEmitContext,
    rows: Sequence[_MdlContrastRow],
    raw_sources: Sequence[Path],
) -> dict[str, Any]:
    saved = _render_mdl_comparison_figure(rows, ctx.figures_dir)
    prov = _write_provenance(
        _ProvenanceRequest(
            ctx.figures_dir,
            ctx.run_dir,
            "fig_mdl_comparison",
            saved,
            tuple(raw_sources),
            ("identity_plot_from_mdl_result", "zero_baseline_bars", "direct_value_labels"),
            "Okabe-Ito palette with hatching distinguishing delta NLL vs BIC floor and PASS (P) vs FAIL (F) MDL deltas.",
            ctx.skill_sha,
        )
    )
    return _spec_entry(
        ctx.run_dir,
        saved,
        prov,
        f"Nested model compression comparison across {len(rows)} contrast(s): delta NLL against BIC floor (left) and MDL delta bits (right).",
    )


def generate_manuscript_figures(
    run_dir: Path,
    cluster_dir: Path,
    *,
    sealed_run: bool = False,
    skill_roots: Sequence[Path] | None = None,
) -> FigureGenResult:
    """Render deterministic Okabe-Ito PDF/PNG figures strictly from sealed evidence artifacts."""
    skill_excerpt = load_optional_skill_excerpt(
        "scientific-visualization",
        skill_roots=skill_roots,
        sealed_run=sealed_run,
    )
    skill_sha = skill_excerpt.sha256 if skill_excerpt is not None else None
    claim_rows, claim_sources = _collect_claim_effect_rows(cluster_dir)
    mdl_rows, mdl_sources = _collect_mdl_rows(cluster_dir)
    if not claim_rows and not mdl_rows:
        return FigureGenResult(figure_specs=(), software_bib_entries=())
    emit_ctx = _FigureEmitContext(run_dir=run_dir, figures_dir=_ensure_figures_dir(run_dir), skill_sha=skill_sha)
    specs: list[dict[str, Any]] = []
    if claim_rows:
        specs.append(_emit_claim_effects_spec(emit_ctx, claim_rows, claim_sources))
    if mdl_rows:
        specs.append(_emit_mdl_comparison_spec(emit_ctx, mdl_rows, mdl_sources))
    return FigureGenResult(
        figure_specs=tuple(specs),
        software_bib_entries=(dict(SCIENTIFIC_VIS_BIB_ENTRY),),
    )

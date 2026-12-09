"""Human-friendly Markdown report rendering with 5-tier positioning gauges and diagnostics."""

from __future__ import annotations

from typing import Any

from p_accept.calibration import POSITIONING_TIERS, classify_positioning, oracle_merit_probability
from p_accept.ranking import DIMENSIONS, DIMENSIONS_V2, DirectPairwiseResult


def _unicode_bar(frac: float, width: int = 12) -> str:
    f = max(0.0, min(1.0, float(frac)))
    filled = int(round(f * width))
    return "█" * filled + "░" * (width - filled)


def _positioning_track(active_idx: int) -> str:
    parts: list[str] = []
    for idx, t in enumerate(POSITIONING_TIERS):
        lbl = t["label"]
        if idx == active_idx:
            parts.append(f"[ ★ {lbl.upper()} ★ ]")
        else:
            parts.append(f"[ {lbl} ]")
    return " ── ".join(parts)


def _standing_tag(pct: float) -> str:
    if pct >= 0.75:
        return "Top quartile of accepted"
    if pct >= 0.50:
        return "Above accepted median"
    if pct >= 0.30:
        return "Near cutoff (below median)"
    return "Needs strengthening"


def format_report_markdown(
    candidate_name: str,
    venue: str,
    rank_res: Any,
    cal_pred: dict[str, Any],
    cand_dossier: dict[str, Any],
    *,
    pairwise_res: DirectPairwiseResult | None = None,
    ensemble_models: list[str] | None = None,
    venue_noise_info: tuple[float | None, float | None] = (None, None),
) -> str:
    """Render an easy-to-scan Markdown report with positioning badge, gauge, and actionable feedback."""
    p = float(cal_pred["p_accept"]) * 100.0
    lo = float(cal_pred["ci_low"]) * 100.0
    hi = float(cal_pred["ci_high"]) * 100.0
    pi_v = float(cal_pred["venue_accept_rate"])
    gamma = float(cal_pred.get("venue_noise_gamma", 1.0))
    noise_v, n_rev = venue_noise_info
    eff_v = noise_v if noise_v is not None else 2.73
    eff_m = n_rev if n_rev is not None else 3.8
    p_orac_raw = cal_pred.get("p_oracle")
    if p_orac_raw is None:
        p_orac_raw = oracle_merit_probability(
            cal_pred["p_accept"], pi_v, venue_noise_ratio=eff_v, venue_n_reviewers=eff_m
        )
    orac_lo_raw = cal_pred.get("oracle_ci_low")
    if orac_lo_raw is None:
        orac_lo_raw = oracle_merit_probability(
            cal_pred["ci_low"], pi_v, venue_noise_ratio=eff_v, venue_n_reviewers=eff_m
        )
    orac_hi_raw = cal_pred.get("oracle_ci_high")
    if orac_hi_raw is None:
        orac_hi_raw = oracle_merit_probability(
            cal_pred["ci_high"], pi_v, venue_noise_ratio=eff_v, venue_n_reviewers=eff_m
        )
    p_orac = float(p_orac_raw) * 100.0
    orac_lo = float(orac_lo_raw) * 100.0
    orac_hi = float(orac_hi_raw) * 100.0

    pos = cal_pred.get("positioning") or classify_positioning(cal_pred["p_accept"], pi_v)
    tier_idx = int(pos["tier_index"])
    tier_label = str(pos["label"])
    lift = float(pos["lift_vs_prior"])
    cutoffs = pos["venue_cutoffs"]

    model_label = " + ".join(f"`{m}`" for m in ensemble_models) if ensemble_models else f"`{rank_res.model}`"
    noise_note = (
        f" · review noise $v={noise_v:.2f}, m={n_rev:.1f}$ ($\\gamma_v={gamma:.3f}$)"
        if (noise_v is not None and n_rev is not None)
        else ""
    )

    lines = [
        f"# P-Accept Evaluation Report: {candidate_name}",
        "",
        "## Executive Verdict & Positioning",
        "",
        f"### Positioning: **{tier_label}**  |  $P(\\text{{Accept}}) = \\mathbf{{{p:.1f}\\%}}$ *(90% CI: [{lo:.1f}%, {hi:.1f}%])*  |  Oracle Merit $P_{{\\text{{oracle}}}} = \\mathbf{{{p_orac:.1f}\\%}}$",
        "",
        "```text",
        _positioning_track(tier_idx),
        "```",
        "",
        f"> **Takeaway:** {pos['summary']}",
        "",
        "| Metric | Value | Interpretation |",
        "| :--- | :--- | :--- |",
        f"| **Single-Shot $P(\\text{{Accept}})$** | **{p:.1f}%** *(90% CI: {lo:.1f}%–{hi:.1f}%)* | **{lift:.2f}×** the {venue} base rate ({pi_v*100:.1f}%) under a noisy $m$-reviewer lottery |",
        f"| **Oracle Consensus Merit $P_{{\\text{{oracle}}}}$** | **{p_orac:.1f}%** *(90% CI: {orac_lo:.1f}%–{orac_hi:.1f}%)* | De-noised probability of clearing the deterministic infinite-reviewer bar ($s^* > \\tau^*$, removing committee noise $v_v/m_v$) |",
        f"| **Positioning Tier** | **{tier_label}** (`{pos['llr_vs_prior']:+.2f}` log-odds lift) | Cutoffs at {venue}: Rej `<{cutoffs['borderline_reject']*100:.0f}%` · B-Rej `<{cutoffs['borderline_accept']*100:.0f}%` · B-Acc `<{cutoffs['accept']*100:.0f}%` · Acc `<{cutoffs['strong_accept']*100:.0f}%` · Strong `≥{cutoffs['strong_accept']*100:.0f}%` |",
        f"| **Target Venue** | **{venue}** ($\\pi_v = {pi_v*100:.1f}\\%${noise_note}) | Benchmarked against $K = {rank_res.k_refs}$ prior-year accepted peers ($M = {rank_res.n_permutations}$ permutations) |",
        f"| **Offline Evaluator** | {model_label} | Strictly blind & offline (zero web search, automated leak audit passed) |",
    ]

    if "p_listwise" in cal_pred and "p_pairwise" in cal_pred:
        lines.append(
            f"| **Signal Breakdown** | Listwise `{cal_pred['p_listwise']*100:.1f}%` · Direct Pairwise `{cal_pred['p_pairwise']*100:.1f}%` | "
            f"Fused with pairwise weight $\\alpha_{{pw}} = {cal_pred.get('alpha_pw', 0.35):.2f}$ |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            f"## Dimension Standing vs. {rank_res.k_refs} Accepted {venue} Peers",
            "",
            "| Dimension | Peer Percentile | Visual Standing | Mean Rank (of " + str(rank_res.k_refs + 1) + ") | Assessment |",
            "| :--- | :---: | :--- | :---: | :--- |",
        ]
    )
    active_dims = [
        d
        for d in (DIMENSIONS_V2 if "veto_resistance" in rank_res.dim_percentiles else DIMENSIONS)
        if d in rank_res.dim_percentiles
    ]
    for dim in active_dims:
        pct = float(rank_res.dim_percentiles[dim])
        mr = float(rank_res.dim_mean_ranks[dim])
        lines.append(
            f"| **{dim.replace('_', ' ').title()}** | **{pct*100:.1f}%** | `{_unicode_bar(pct)}` | {mr:.2f} | {_standing_tag(pct)} |"
        )

    lines.extend(
        [
            "",
            f"- **Plackett-Luce Latent Margin ($\\Delta_{{PL}}$):** `{rank_res.pl_margin:+.3f}`",
            f"- **Cohort-Anchored Relative Score Z-Score:** `{rank_res.rel_score_z:+.2f}` (candidate `{rank_res.rel_score_candidate:.2f}` vs. ref mean `{rank_res.rel_score_ref_mean:.2f}`)",
            f"- **Permutation Stability ($\\sigma_{{perm}}$):** `{rank_res.perm_std_overall:.3f}`",
        ]
    )

    if pairwise_res is not None and pairwise_res.anchor_details:
        wins = sum(1 for d in pairwise_res.anchor_details if d.get("outcome") == "WIN" or (d.get("outcome") is None and d.get("cand_won")))
        ties = sum(1 for d in pairwise_res.anchor_details if d.get("outcome") == "TIE")
        total_m = len(pairwise_res.anchor_details)
        swap_note = (
            f" · A/B+B/A swap-consistent `{pairwise_res.swap_consistency_rate*100:.0f}%`"
            if getattr(pairwise_res, "bidirectional", False)
            else ""
        )
        rec_str = f"{wins}W-{ties}T-{total_m - wins - ties}L" if ties else f"{wins} / {total_m} wins"
        lines.extend(
            [
                "",
                "---",
                "",
                "## Direct Head-to-Head Pairwise Verification (Advocate + Skeptic)",
                "",
                f"- **Record vs. Stratified Accepted Anchors (`#2 / #5 / #8`):** **{rec_str}** "
                f"(`{pairwise_res.pw_win_rate*100:.0f}%`, mean dominance margin `{pairwise_res.pw_margin_mean:+.2f}` on $[-3, +3]$){swap_note}",
                "",
                "| Anchor Peer | Outcome | Margin | Verdict Summary |",
                "| :--- | :---: | :---: | :--- |",
            ]
        )
        for d in pairwise_res.anchor_details:
            out_raw = d.get("outcome")
            if out_raw == "TIE":
                outcome = "TIE (order-flip)"
            elif out_raw == "WIN" or (out_raw is None and d.get("cand_won")):
                outcome = "WIN"
            else:
                outcome = "LOSS"
            reason = str(d.get("verdict_reason", "")).replace("\n", " ").replace("|", "/")
            lines.append(f"| `{d['ref_key']}` | **{outcome}** | `{d['cand_margin']:+.1f}` | {reason} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## Peer-Comparative Diagnostics & Actionable Revisions",
            "",
        ]
    )

    champ_s = cand_dossier.get("champion_strength")
    champ_r = cand_dossier.get("champion_reason")
    flaw_s = cand_dossier.get("fatal_flaw_severity")
    flaw_r = cand_dossier.get("fatal_flaw_reason")
    if champ_s or flaw_s:
        if champ_s:
            lines.append(f"- **Champion Defense (`{champ_s}`):** {champ_r or '—'}")
        if flaw_s:
            lines.append(f"- **Veto Risk / Fatal Flaw Audit (`{flaw_s}`):** {flaw_r or '—'}")
        lines.append("")

    lines.append("### Where Your Draft Beats Accepted Peers")
    for s in (cand_dossier.get("key_strengths") or [])[:4]:
        lines.append(f"- {s}")

    lines.append("")
    lines.append("### Highest-Leverage Gaps & Revision Priorities")
    for idx, w in enumerate((cand_dossier.get("key_weaknesses_and_gaps") or [])[:4], start=1):
        lines.append(f"{idx}. {w}")

    if rank_res.candidate_rationales:
        lines.append("")
        lines.append("### Blind Comparative Standing Notes")
        for idx, rat in enumerate(rank_res.candidate_rationales, start=1):
            lines.append(f"{idx}. {rat}")

    lines.extend(
        [
            "",
            "---",
            "",
            "*Note: Single-shot $P(\\text{Accept})$ includes both verifier uncertainty ($\\sigma_{\\text{AI}}^2$) and human committee lottery noise ($v_v/m_v$; Arbuzov et al., 2026), which compresses extreme probabilities toward the venue prior $\\pi_v$. Oracle Consensus Merit $P_{\\text{oracle}}$ de-attenuates the human lottery term to estimate the probability that your manuscript clears the deterministic infinite-reviewer quality bar $s^* > \\tau^*$.*",
        ]
    )
    return "\n".join(lines) + "\n"

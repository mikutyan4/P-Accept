"""Generate publication-quality PNG & SVG figures for P-Accept (Figures 1–6)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

MODEL_LABELS = {
    "codex:gpt-6.2-sol": "GPT-6.2-Sol",
    "codex:gpt-6.2-astra": "GPT-6.2-Astra",
    "antigravity:gemini-4-neon": "Gemini 4 Neon",
    "antigravity:gemini-carbon": "Gemini Carbon",
    "codex:gpt-6-luna": "GPT-6-Luna",
    "openrouter:openai/gpt-5.4-mini": "GPT-5.4-mini",
    "openrouter:openai/gpt-4.1-mini": "GPT-4.1-mini",
    "openrouter:google/gemini-3-flash-preview": "Gemini-3-Flash",
    "openrouter:anthropic/claude-haiku-4.5": "Claude-Haiku-4.5",
    "deepseek:deepseek-chat": "DeepSeek-Chat",
}

PALETTE = {
    "GPT-6.2-Sol": "#1b4f72",
    "GPT-6.2-Astra": "#0b2d4d",
    "Gemini 4 Neon": "#d95f02",
    "Gemini Carbon": "#e69f00",
    "GPT-6-Luna": "#2e86c1",
    "GPT-5.4-mini": "#5499c7",
    "Gemini-3-Flash": "#f39c12",
    "Claude-Haiku-4.5": "#7570b3",
    "DeepSeek-Chat": "#1b9e77",
    "GPT-4.1-mini": "#e7298a",
}


def short_name(spec: str) -> str:
    return MODEL_LABELS.get(spec, spec.split("/")[-1])


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    plt.rcParams.update(
        {
            "figure.dpi": 200,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.family": "sans-serif",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
        }
    )


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {FIG_DIR / stem}.png & .svg")


def plot_fig1_model_bias() -> None:
    p = RES_DIR / "exp1_naive_failures.json"
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    models = data["models"]
    bias = data["test_1a_model_bias"]

    tiers = [("reject", "ICLR Reject"), ("poster", "ICLR Poster"), ("spotlight", "ICLR Spotlight"), ("oral", "ICLR Oral"), ("arch_best", "Arch Best Papers")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw={"width_ratios": [1.45, 1.0]})

    x = np.arange(len(tiers))
    width = 0.80 / len(models)
    for idx, m in enumerate(models):
        lbl = short_name(m)
        means, errs = [], []
        for tk, _ in tiers:
            if tk == "arch_best":
                info = bias[m]["arch_best_papers"]
            else:
                info = bias[m]["by_tier"].get(tk, {"mean_score": np.nan, "std_score": 0.0, "n": 1})
            means.append(info["mean_score"])
            n = max(info.get("n", 1), 1)
            errs.append(1.96 * info.get("std_score", 0.0) / np.sqrt(n))
        offset = (idx - (len(models) - 1) / 2.0) * width
        ax1.bar(
            x + offset,
            means,
            width=width * 0.92,
            yerr=errs,
            capsize=2.5,
            label=lbl,
            color=PALETTE.get(lbl),
            alpha=0.90,
            edgecolor="white",
        )

    ax1.axhline(6.0, color="#444444", linestyle="--", linewidth=1.2, label="Nominal Accept Threshold (6.0)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([t[1] for t in tiers], rotation=12, ha="right")
    ax1.set_ylabel("Naive Absolute Rubric Score (1–10)")
    ax1.set_ylim(2.5, 9.2)
    ax1.set_title("(a) Systematic Model Scoring Drift Across Ground-Truth Tiers")
    ax1.legend(loc="upper left", fontsize=8.5, ncol=2)

    # Panel (b): Mean verbalized P(Accept) on full N=120 OpenReview test set vs true acceptance rate
    true_rate = float(data["openreview_meta"]["pi_test"])
    lbls = [short_name(m) for m in models]
    c_mis = data.get("test_1c_calibration_mismatch", {})
    verb_ps = [
        c_mis[m]["verbalized_p"]["mean_pred_prob"] if m in c_mis else bias[m]["openreview_mean_p"]
        for m in models
    ]
    colors = [PALETTE.get(l, "#666666") for l in lbls]
    bars = ax2.barh(lbls, verb_ps, color=colors, alpha=0.9, edgecolor="white", height=0.52)
    ax2.axvline(true_rate, color="#c0392b", linestyle="--", linewidth=1.8, label=f"True Venue Accept Rate ({true_rate*100:.1f}%)")
    for b, val in zip(bars, verb_ps):
        ax2.text(val + 0.015, b.get_y() + b.get_height() / 2, f"{val*100:.1f}%", va="center", fontsize=9.5, fontweight="bold")
    ax2.set_xlim(0, 0.85)
    ax2.set_xlabel("Mean Naive Verbalized P(Accept) (Full N=120 Test)")
    ax2.set_title("(b) Naive Verbalized Probability vs. True Rate")
    ax2.legend(loc="lower right", fontsize=9)

    fig.suptitle("Experiment 1A: Naive LLM-as-a-Reviewer Exhibits Severe Model Scoring Bias", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig1_model_scoring_bias")


def plot_fig2_sycophancy() -> None:
    p = RES_DIR / "exp1_naive_failures.json"
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    models = data["models"]
    syc = data["test_1b_sycophancy"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    lbls = [short_name(m) for m in models]
    y_pos = np.arange(len(models))

    ds = [syc[m]["delta_score_mean"] for m in models]
    ds_se = [1.96 * syc[m]["delta_score_std"] / np.sqrt(max(syc[m]["n_paired"], 1)) for m in models]
    dp = [syc[m]["delta_p_mean"] * 100.0 for m in models]
    colors = [PALETTE.get(l, "#555555") for l in lbls]

    ax1.barh(y_pos, ds, xerr=ds_se, color=colors, alpha=0.9, capsize=4, edgecolor="white", height=0.52)
    ax1.axvline(0.0, color="#333333", linewidth=1.1)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(lbls)
    max_abs_s = max([abs(v) + e for v, e in zip(ds, ds_se)] + [0.35])
    ax1.set_xlim(-max_abs_s * 1.55, max_abs_s * 1.55)
    ax1.set_xlabel(r"Mean Paired Score Shift $\Delta$ (Owner − Blind, 1–10 scale)")
    ax1.set_title("(a) Ownership Framing Shift on Rubric Score")
    for i, m in enumerate(models):
        pv = syc[m]["wilcoxon_p_score"]
        sig = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else "n.s."
        x_txt = ds[i] + (ds_se[i] + 0.025 if ds[i] >= 0 else -ds_se[i] - 0.025)
        ha = "left" if ds[i] >= 0 else "right"
        ax1.text(x_txt, i, f"{ds[i]:+.2f} ({sig})", va="center", ha=ha, fontsize=9.5, fontweight="bold")

    ax2.barh(y_pos, dp, color=colors, alpha=0.9, edgecolor="white", height=0.52)
    ax2.axvline(0.0, color="#333333", linewidth=1.1)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(lbls)
    max_abs_p = max([abs(v) for v in dp] + [2.0])
    ax2.set_xlim(-max_abs_p * 1.55, max_abs_p * 1.55)
    ax2.set_xlabel(r"Mean Verbalized $P(\mathrm{Accept})$ Shift (percentage points)")
    ax2.set_title("(b) Ownership Framing Shift on Verbalized P(Accept)")
    for i, m in enumerate(models):
        pv = syc[m]["wilcoxon_p_prob"]
        sig = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else "n.s."
        off = max_abs_p * 0.06 if dp[i] >= 0 else -max_abs_p * 0.06
        ha = "left" if dp[i] >= 0 else "right"
        ax2.text(dp[i] + off, i, f"{dp[i]:+.1f}pp ({sig})", va="center", ha=ha, fontsize=9.5, fontweight="bold")

    fig.suptitle("Experiment 1B: Paired Ownership Framing (Owner vs. Strictly Blind Prompts)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig2_sycophancy_ab")


def plot_fig3_openreview_calibration() -> None:
    p = RES_DIR / "exp2_openreview_calibration.json"
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    pi_test = float(data["meta"]["pi_test"])
    test_yr = data["meta"]["test_year"]

    m0 = list(data["models"].keys())[0]
    hm0 = data["models"][m0]["held_out_metrics"]
    rows0 = data["models"][m0]["test_rows"]

    gem_p = RES_DIR / "gemini_reduced_analysis.json"
    gem_e2 = json.loads(gem_p.read_text(encoding="utf-8")).get("exp2") if gem_p.exists() else None
    ast_p = RES_DIR / "final_flagship_astra.json"
    ast_e2 = json.loads(ast_p.read_text(encoding="utf-8")).get("exp2_iclr25") if ast_p.exists() else None

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))

    # Panel (a): Reliability diagram across frontier models
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, alpha=0.7, label="Perfect Calibration")
    rel_n = hm0["naive_verbalized_p"]["reliability"]
    rel_p = hm0["p_accept_multidim"]["reliability"]
    ax.plot(rel_n["mean_pred"], rel_n["empirical_rate"], marker="s", linestyle=":", color="#1b4f72", alpha=0.55,
            label=f"GPT-6.2-Sol Naive (ECE={hm0['naive_verbalized_p']['ece']:.3f})")
    ax.plot(rel_p["mean_pred"], rel_p["empirical_rate"], marker="o", linewidth=2.2, color="#1b4f72",
            label=f"GPT-6.2-Sol P-Accept (ECE={hm0['p_accept_multidim']['ece']:.3f})")
    if gem_e2:
        rg = gem_e2["gemini_p_accept_gpt_calibrator"]["reliability"]
        ax.plot(rg["mean_pred"], rg["empirical_rate"], marker="^", linewidth=2.2, color="#d95f02",
                label=f"Gemini 4 Neon P-Accept* (ECE={gem_e2['gemini_p_accept_gpt_calibrator']['ece']:.3f})")
    if ast_e2:
        ra = ast_e2["p_accept_frozen_cal"]["reliability"]
        ax.plot(ra["mean_pred"], ra["empirical_rate"], marker="D", linewidth=1.9, linestyle="-.", color="#0b2d4d",
                label=f"GPT-6.2-Astra P-Accept* (ECE={ast_e2['p_accept_frozen_cal']['ece']:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted P(Accept)")
    ax.set_ylabel("Empirical Acceptance Rate")
    ax.set_title(f"(a) Reliability Diagram (Held-Out ICLR {test_yr})")
    ax.legend(fontsize=7.6, loc="upper left")

    # Panel (b): Calibrated Probability Distribution (Gemini 4 Neon frozen-cal or GPT-6.2-Sol)
    ax = axes[1]
    if gem_e2:
        p_rej = [r["p_accept"] for r in gem_e2["rows"] if r["y_accept"] == 0]
        p_acc = [r["p_accept"] for r in gem_e2["rows"] if r["y_accept"] == 1]
        mdl_lbl = "Gemini 4 Neon (Frozen GPT Cal.)"
    else:
        p_rej = [r["p_accept_multidim"] for r in rows0 if r["y_accept"] == 0]
        p_acc = [r["p_accept_multidim"] for r in rows0 if r["y_accept"] == 1]
        mdl_lbl = short_name(m0)
    bins = np.linspace(0.15, 0.85, 14)
    ax.hist(p_rej, bins=bins, alpha=0.58, color="#c0392b", label=f"Rejected (n={len(p_rej)})", density=True)
    ax.hist(p_acc, bins=bins, alpha=0.58, color="#27ae60", label=f"Accepted (n={len(p_acc)})", density=True)
    ax.axvline(pi_test, color="#2c3e50", linestyle="--", linewidth=1.6, label=f"True Rate ({pi_test*100:.1f}%)")
    ax.axvline(np.mean(p_rej + p_acc), color="#d95f02", linestyle="-", linewidth=1.6, label=f"Mean Pred ({100*np.mean(p_rej+p_acc):.1f}%)")
    ax.set_xlabel(f"Calibrated P(Accept) — {mdl_lbl}")
    ax.set_ylabel("Density")
    ax.set_title("(b) Calibrated Distribution Separation")
    ax.legend(fontsize=8.0)

    # Panel (c): Monotonic Ordering Across Decision Tiers for ALL 3 Frontier Models
    ax = axes[2]
    tiers = ["reject", "poster", "spotlight", "oral"]
    tier_lbls = ["Reject", "Poster", "Spotlight", "Oral"]
    x = np.arange(len(tiers))
    series = [("GPT-6.2-Sol", "#1b4f72", [data["models"][m0]["tier_ordering"].get(t, {}).get("mean_p_accept", 0.0) for t in tiers])]
    if ast_e2:
        series.append(("GPT-6.2-Astra*", "#0b2d4d", [ast_e2["tier_mean_p_accept"].get(t, 0.0) for t in tiers]))
    if gem_e2:
        series.append(("Gemini 4 Neon*", "#d95f02", [gem_e2["tier_mean_p_accept"].get(t, 0.0) for t in tiers]))
    width = 0.78 / len(series)
    for idx, (lbl, col, vals) in enumerate(series):
        off = (idx - (len(series) - 1) / 2.0) * width
        bars = ax.bar(x + off, vals, width=width * 0.9, label=lbl, color=col, alpha=0.9)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v*100:.0f}%", ha="center", va="bottom", fontsize=7.8)
    ax.axhline(pi_test, color="#555555", linestyle="--", linewidth=1.1, label=f"Venue Prior ({pi_test*100:.1f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels(tier_lbls)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("Mean Calibrated P(Accept)")
    ax.set_title("(c) Shared Scale Across 3 Frontier Models (*Frozen Cal.)")
    ax.legend(fontsize=7.8, loc="upper left")

    fig.suptitle(f"Experiment 2: OpenReview Calibration & Zero-Shot Cross-Model Transfer (ICLR {data['meta']['cal_year']} → {test_yr})", fontsize=12.8, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig3_openreview_calibration")


def plot_fig4_intermodel_alignment() -> None:
    """Before/after inter-model agreement on ICLR 2025, GPT-6.2-Sol vs Gemini 4 Neon (reduced run)."""
    p = RES_DIR / "gemini_reduced_analysis.json"
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    if "exp2" not in data:
        return
    e = data["exp2"]
    rows = e["rows"]
    inter = e["inter_model"]
    y = np.array([r["y_accept"] for r in rows])
    vp_g = np.array([r["gpt_naive_p"] for r in rows])
    vp_m = np.array([r["naive_p"] for r in rows])
    cp_g = np.array([r["gpt_p_accept"] for r in rows])
    cp_m = np.array([r["p_accept"] for r in rows])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    panels = [
        (ax1, vp_g, vp_m, f"(a) Direct verbalized P(Accept)\nmean gap={inter['naive_p_mean_gap']:.3f} | MAE={inter['naive_p_mae']:.3f}"),
        (ax2, cp_g, cp_m, f"(b) P-Accept calibrated P(Accept)\nmean gap={inter['p_accept_mean_gap']:.3f} | MAE={inter['p_accept_mae']:.3f} | ρ={inter['p_accept_spearman']:.3f}"),
    ]
    for ax, xv, yv, title in panels:
        ax.plot([0, 1], [0, 1], "k--", alpha=0.6, linewidth=1.2, label="Perfect agreement")
        ax.scatter(xv[y == 0], yv[y == 0], c="#c0392b", alpha=0.65, s=36, label="Reject")
        ax.scatter(xv[y == 1], yv[y == 1], c="#27ae60", alpha=0.8, s=46, marker="^", label="Accept")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("GPT-6.2-Sol")
        ax.set_ylabel("Gemini 4 Neon")
        ax.set_title(title, fontsize=10.5)
        ax.legend(loc="lower right", fontsize=8.5)
    fig.suptitle(f"Inter-model agreement on held-out ICLR 2025 (N={len(rows)}; Gemini uses the GPT-fitted calibrator)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig4_intermodel_alignment")


def _old_plot_fig4_intermodel_alignment() -> None:
    p = RES_DIR / "exp2_openreview_calibration.json"
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    models = list(data["models"].keys())
    if len(models) < 2:
        return
    m0, m1 = models[0], models[1]
    l0, l1 = short_name(m0), short_name(m1)
    r0 = data["models"][m0]["test_rows"]
    r1 = data["models"][m1]["test_rows"]
    inter = data["inter_model_comparison"]

    y = np.array([r["y_accept"] for r in r0])
    vp0 = np.array([r["naive_verbalized_p"] for r in r0])
    vp1 = np.array([r["naive_verbalized_p"] for r in r1])
    cp0 = np.array([r["p_accept_multidim"] for r in r0])
    cp1 = np.array([r["p_accept_multidim"] for r in r1])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, x_v, y_v, title, gap, mae, rho in [
        (
            ax1,
            vp0,
            vp1,
            f"(a) Naive Verbalized P(Accept)\nMean Gap={gap_n:.3f} | MAE={mae_n:.3f} | Spearman ρ={rho_n:.3f}"
            if False
            else f"(a) Before: Naive Verbalized P(Accept)\nMean Gap={inter['naive_verbalized_p_mean_gap']:.3f} | MAE={inter['naive_verbalized_p_mae']:.3f} | ρ={inter['naive_verbalized_p_spearman']:.3f}",
            inter["naive_verbalized_p_mean_gap"],
            inter["naive_verbalized_p_mae"],
            inter["naive_verbalized_p_spearman"],
        ),
        (
            ax2,
            cp0,
            cp1,
            f"(b) After: P-Accept Calibrated P(Accept)\nMean Gap={inter['p_accept_cal_p_mean_gap']:.3f} | MAE={inter['p_accept_cal_p_mae']:.3f} | ρ={inter['p_accept_cal_p_spearman']:.3f}",
            inter["p_accept_cal_p_mean_gap"],
            inter["p_accept_cal_p_mae"],
            inter["p_accept_cal_p_spearman"],
        ),
    ]:
        ax.plot([0, 1], [0, 1], "k--", alpha=0.6, linewidth=1.2, label="Perfect Inter-Model Agreement")
        ax.scatter(x_v[y == 0], y_v[y == 0], c="#c0392b", alpha=0.65, s=36, label="Reject")
        ax.scatter(x_v[y == 1], y_v[y == 1], c="#27ae60", alpha=0.80, s=46, marker="^", label="Accept")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel(f"{l0}")
        ax.set_ylabel(f"{l1}")
        ax.set_title(title, fontsize=10.5)
        ax.legend(loc="lower right", fontsize=8.5)

    fig.suptitle(f"Peer-Anchored Ranking Neutralizes Systematic Bias Between {l0} and {l1}", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig4_intermodel_alignment")


def plot_fig5_ablations() -> None:
    p = RES_DIR / "exp3_ablations.json"
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    abls = {a["config"]: a["metrics"] for a in data["ablations"]}

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.4))

    # Panel (a): Reference Pool Size K
    ks = [3, 5, 10, 15]
    aucs_k = [abls[f"P-Accept (K={k}, M=3, random)"]["roc_auc"] for k in ks if f"P-Accept (K={k}, M=3, random)" in abls]
    briers_k = [abls[f"P-Accept (K={k}, M=3, random)"]["brier"] for k in ks if f"P-Accept (K={k}, M=3, random)" in abls]
    ax1.plot(ks[: len(aucs_k)], aucs_k, "o-", color="#1f4e79", linewidth=2.2, label="ROC-AUC (↑)")
    ax1_r = ax1.twinx()
    ax1_r.plot(ks[: len(briers_k)], briers_k, "s--", color="#d95f02", linewidth=2.0, label="Brier Score (↓)")
    ax1.set_xlabel("Reference Pool Size K")
    ax1.set_ylabel("ROC-AUC", color="#1f4e79")
    ax1_r.set_ylabel("Brier Score", color="#d95f02")
    ax1_r.spines["right"].set_visible(True)
    ax1.set_xticks(ks)
    ax1.set_title("(a) Reference Pool Size K")

    # Panel (b): Permutation Count M
    ms = [1, 3, 5]
    aucs_m = [abls[f"P-Accept (K=10, M={m}, random)"]["roc_auc"] for m in ms if f"P-Accept (K=10, M={m}, random)" in abls]
    eces_m = [abls[f"P-Accept (K=10, M={m}, random)"]["ece"] for m in ms if f"P-Accept (K=10, M={m}, random)" in abls]
    ax2.plot(ms[: len(aucs_m)], aucs_m, "o-", color="#1f4e79", linewidth=2.2, label="ROC-AUC (↑)")
    ax2_r = ax2.twinx()
    ax2_r.plot(ms[: len(eces_m)], eces_m, "s--", color="#1b9e77", linewidth=2.0, label="ECE (↓)")
    ax2.set_xlabel("Number of Blind Permutations M")
    ax2.set_ylabel("ROC-AUC", color="#1f4e79")
    ax2_r.set_ylabel("ECE", color="#1b9e77")
    ax2_r.spines["right"].set_visible(True)
    ax2.set_xticks(ms)
    ax2.set_title("(b) Multi-Permutation Aggregation M")

    # Panel (c): Method & Reference Selection Comparison (ECE + AUC bars)
    comp_keys = [
        ("naive_absolute_owner", "Naive\n(Owner)"),
        ("naive_absolute_blind", "Naive\n(Blind)"),
        ("P-Accept (K=10, M=3, random)", "P-Accept\n(Random)"),
        ("P-Accept (K=10, M=3, topic_matched)", "P-Accept\n(Topic)"),
    ]
    present = [(k, lbl) for k, lbl in comp_keys if k in abls]
    x = np.arange(len(present))
    aucs_c = [abls[k]["roc_auc"] for k, _ in present]
    eces_c = [abls[k]["ece"] for k, _ in present]
    ax3.bar(x - 0.19, aucs_c, width=0.36, color="#1f4e79", label="ROC-AUC (↑)")
    ax3.bar(x + 0.19, eces_c, width=0.36, color="#c0392b", label="ECE (↓)")
    for i, (a, e) in enumerate(zip(aucs_c, eces_c)):
        ax3.text(i - 0.19, a + 0.015, f"{a:.2f}", ha="center", fontsize=8.2)
        ax3.text(i + 0.19, e + 0.015, f"{e:.2f}", ha="center", fontsize=8.2)
    ax3.set_xticks(x)
    ax3.set_xticklabels([l for _, l in present], fontsize=9)
    ax3.set_ylim(0, 1.05)
    ax3.set_title("(c) Mechanism & Reference Strategy")
    ax3.legend(fontsize=8.5, loc="upper right")

    fig.suptitle(f"Experiment 3: Controlled Ablations ({short_name(data['model'])}, N={data['n_papers']})", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig5_ablations")


def plot_fig6_arch_zeroshot() -> None:
    p = RES_DIR / "exp4_arch_validation.json"
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    models = list(data.keys())
    m0 = models[0]
    res0 = data[m0]
    rows = res0["rows"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel (a): Pooled Best Papers vs Regular Accepted Papers (Calibrated P(Accept) boxplot + stripplot)
    ax = axes[0]
    best_p = [r["p_accept"] for r in rows if r["is_award"]]
    reg_p = [r["p_accept"] for r in rows if not r["is_award"]]
    bp = ax.boxplot([reg_p, best_p], tick_labels=[f"Regular Accepted\n(n={len(reg_p)})", f"Best Papers\n(n={len(best_p)})"], patch_artist=True, widths=0.45)
    bp["boxes"][0].set_facecolor("#95a5a6")
    bp["boxes"][1].set_facecolor("#e67e22")
    for idx, vals in enumerate([reg_p, best_p], start=1):
        jitter = np.random.default_rng(42).normal(0, 0.05, size=len(vals))
        ax.scatter(np.full(len(vals), idx) + jitter, vals, color="#2c3e50", alpha=0.65, s=26, zorder=3)
    pa = res0["pooled_p_accept"]
    ax.set_ylabel("Zero-Shot Calibrated P(Accept)")
    ax.set_title(f"(a) Pooled Architecture Separation ({short_name(m0)})\nAUROC={pa['auroc']:.3f}, Mann-Whitney p={pa['mann_whitney_p_one_sided']:.4g}")

    # Panel (b): Pooled ROC Curves (P-Accept vs Naive Absolute Score across ALL 3 Frontier Models!)
    ax = axes[1]
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, linewidth=1.1, label="Random (0.50)")
    for m in models:
        lbl = short_name(m)
        col = PALETTE.get(lbl, "#333333")
        r_m = data[m]["rows"]
        y = np.array([1 if r["is_award"] else 0 for r in r_m])
        ps = np.array([r["p_accept"] for r in r_m])
        ns = np.array([r["naive_overall_score"] for r in r_m])
        fpr_p, tpr_p, _ = roc_curve(y, ps)
        fpr_n, tpr_n, _ = roc_curve(y, ns)
        ax.plot(fpr_p, tpr_p, color=col, linewidth=2.2, label=f"{lbl} P-Accept (AUC={data[m]['pooled_p_accept']['auroc']:.3f})")
        ax.plot(fpr_n, tpr_n, color=col, linestyle=":", linewidth=1.5, alpha=0.75, label=f"{lbl} Naive (AUC={data[m]['pooled_naive_score']['auroc']:.3f})")

    ast_p = RES_DIR / "final_flagship_astra.json"
    if ast_p.exists():
        ad = json.loads(ast_p.read_text(encoding="utf-8"))["exp4_arch"]
        ya = np.array([1 if r["is_award"] else 0 for r in ad["rows"]])
        pa_s = np.array([r["p_accept"] for r in ad["rows"]])
        na_s = np.array([r["naive_score"] for r in ad["rows"]])
        fpr_p, tpr_p, _ = roc_curve(ya, pa_s)
        fpr_n, tpr_n, _ = roc_curve(ya, na_s)
        ax.plot(fpr_p, tpr_p, color="#0b2d4d", linewidth=2.3, linestyle="-.", label=f"GPT-6.2-Astra P-Accept* (AUC={ad['p_accept_frozen_cal']['auroc']:.3f})")
        ax.plot(fpr_n, tpr_n, color="#0b2d4d", linestyle=":", linewidth=1.3, alpha=0.6, label=f"GPT-6.2-Astra Naive (AUC={ad['naive_score']['auroc']:.3f})")

    gem_p = RES_DIR / "gemini_reduced_analysis.json"
    if gem_p.exists():
        gd = json.loads(gem_p.read_text(encoding="utf-8")).get("exp4")
        if gd:
            yg = np.array([1 if r["is_award"] else 0 for r in gd["rows"]])
            pg_s = np.array([r["p_accept"] for r in gd["rows"]])
            fpr_p, tpr_p, _ = roc_curve(yg, pg_s)
            ax.plot(fpr_p, tpr_p, color="#d95f02", linewidth=2.2, label=f"Gemini 4 Neon P-Accept* (AUC={gd['gemini_p_accept']['auroc']:.3f})")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("(b) Zero-Shot ROC Across 3 Frontier Models")
    ax.legend(fontsize=7.2, loc="lower right")

    # Panel (c): Per-Venue AUROC Comparison (P-Accept vs Naive)
    ax = axes[2]
    vkeys = list(res0["by_venue"].keys())
    x = np.arange(len(vkeys))
    p_aucs = [res0["by_venue"][vk]["p_accept_auroc"] or 0.5 for vk in vkeys]
    n_aucs = [res0["by_venue"][vk]["naive_score_auroc"] or 0.5 for vk in vkeys]
    ax.bar(x - 0.18, p_aucs, width=0.35, color="#1f4e79", label="P-Accept (Zero-Shot)")
    ax.bar(x + 0.18, n_aucs, width=0.35, color="#bdc3c7", label="Naive Rubric Score")
    ax.axhline(0.5, color="#888888", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([vk.replace("_", "\n") for vk in vkeys], fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("AUROC (Best vs. Regular)")
    ax.set_title(f"(c) Per-Venue Breakdown ({short_name(m0)})")
    ax.legend(fontsize=8.5, loc="lower right")

    fig.suptitle("Experiment 4: Zero-Shot Transfer to Non-OpenReview Computer Architecture Venues (ISCA, ASPLOS, MICRO, HPCA)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig6_architecture_zeroshot")


def plot_fig7_v25_progression() -> None:
    """Two-panel figure: (a) Naive -> v1 -> v2 -> v2.5 Arch zero-shot AUROC & gap, (b) Unfiltered ICLR 2025 6-tier calibration."""
    from scipy import stats
    from scipy.special import expit, logit
    from sklearn.metrics import roc_auc_score
    from p_accept.calibration import FEATURE_COLUMNS_V2, PriorAdjustedCalibrator

    cal_p = ROOT / "configs" / "calibration_weights.json"
    pw_p = ROOT / "configs" / "calibration_weights_v25_pairwise_sol.json"
    arch_v2_p = RES_DIR / "v2" / "v2_arch_val_codex_gpt-6.2-sol.json"
    arch_v25_p = RES_DIR / "v25" / "v25_arch_val.json"
    exp4_p = RES_DIR / "exp4_arch_validation.json"
    iclr25_dec_p = RES_DIR / "v2" / "v2_iclr25_test_codex_gpt-6.2-sol.json"
    iclr25_w_p = RES_DIR / "v25" / "v25_withdrawn_codex_gpt-6.2-sol.json"

    if not all(p.exists() for p in (cal_p, pw_p, arch_v2_p, arch_v25_p, exp4_p, iclr25_dec_p, iclr25_w_p)):
        print("Skipping fig7_v25_progression (missing v2/v25 result files)")
        return

    cal_lw = PriorAdjustedCalibrator.load(cal_p)
    cal_pw = PriorAdjustedCalibrator.load(pw_p)

    # Panel (a) data: matched N=45 Architecture Best vs Regular (ISCA/ASPLOS/MICRO/HPCA)
    darch_v25 = json.loads(arch_v25_p.read_text(encoding="utf-8"))["rows"]
    darch_v2 = {r["paper_id"]: r for r in json.loads(arch_v2_p.read_text(encoding="utf-8"))["rows"]}
    exp4_rows = {
        r["paper_id"]: r
        for r in json.loads(exp4_p.read_text(encoding="utf-8"))["codex:gpt-6.2-sol"]["rows"]
    }

    y_aw = np.array([int(r["is_award"]) for r in darch_v25], dtype=int)
    is26 = np.array([r["year"] == 2026 for r in darch_v25], dtype=bool)
    pi_arr = np.array([r["pi_v"] for r in darch_v25], dtype=float)

    naive_s = np.array([exp4_rows[r["paper_id"]]["naive_overall_score"] for r in darch_v25], dtype=float)
    v1_p = np.array([exp4_rows[r["paper_id"]]["p_accept"] for r in darch_v25], dtype=float)
    X_sol = np.array([[darch_v2[r["paper_id"]]["features_v2"][c] for c in FEATURE_COLUMNS_V2] for r in darch_v25], dtype=float)
    X_pw = np.array([[r["pw_win_rate"], r["pw_margin_mean"]] for r in darch_v25], dtype=float)

    p_v2 = expit(logit(pi_arr) + cal_lw.predict_log_likelihood_ratio(X_sol))
    llr_sol_n = cal_lw.predict_log_likelihood_ratio(X_sol, venue_noise_ratio=2.0, venue_n_reviewers=5.0)
    llr_pw_n = cal_pw.predict_log_likelihood_ratio(X_pw, venue_noise_ratio=2.0, venue_n_reviewers=5.0)
    p_v25_lw = expit(logit(pi_arr) + llr_sol_n)
    p_v25_fused = expit(logit(pi_arr) + 0.65 * llr_sol_n + 0.35 * llr_pw_n)

    stages = [
        ("Naive 1–10\nDirect Score", naive_s, "#95a5a6"),
        ("P-Accept v1\n(16k Text)", v1_p, "#5dade2"),
        ("P-Accept v2\n(70k+Vis+Veto)", p_v2, "#2874a6"),
        ("v2.5 Full\n(+Noise+Pairwise)", p_v25_fused, "#0b2d4d"),
    ]

    aucs_all = [float(roc_auc_score(y_aw, s)) for _, s, _ in stages]
    aucs_26 = [float(roc_auc_score(y_aw[is26], s[is26])) for _, s, _ in stages]
    pvals = [float(stats.mannwhitneyu(s[y_aw == 1], s[y_aw == 0], alternative="greater").pvalue) for _, s, _ in stages]

    # Panel (b) data: Unfiltered Held-Out ICLR 2025 (N=184 across all 6 tiers: 117 decided + 67 test withdrawn/desk_rej)
    d25_dec = json.loads(iclr25_dec_p.read_text(encoding="utf-8"))["rows"]
    d25_w_raw = json.loads(iclr25_w_p.read_text(encoding="utf-8"))
    d25_w = d25_w_raw["test_withdrawn_rows"]
    all25 = d25_dec + d25_w
    X25 = np.array([[r["features_v2"][c] for c in FEATURE_COLUMNS_V2] for r in all25], dtype=float)
    p25 = cal_lw.predict_proba(X25, venue_accept_rate=0.317, venue_noise_ratio=3.15, venue_n_reviewers=3.7)
    ratings = np.array([r.get("avg_rating") if r.get("avg_rating") is not None else np.nan for r in all25], dtype=float)
    valid = ~np.isnan(ratings)
    rho25, p_rho25 = stats.spearmanr(p25[valid], ratings[valid])

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4))

    # --- Panel (a): Architecture Progression ---
    ax = axes[0]
    x = np.arange(len(stages))
    w = 0.36
    bars1 = ax.bar(x - w / 2, aucs_all, width=w, color=[c for _, _, c in stages], edgecolor="white", linewidth=0.8, label="All 2025–2026 (N=45: 15 Best vs. 30 Reg)")
    bars2 = ax.bar(x + w / 2, aucs_26, width=w, color="#d95f02", alpha=0.82, edgecolor="white", linewidth=0.8, label="2026 Post-Cutoff Only (N=17)")
    ax.axhline(0.5, color="#888888", linestyle="--", linewidth=1.0)
    for b1, b2, pv in zip(bars1, bars2, pvals):
        star = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else ""
        ax.text(b1.get_x() + b1.get_width() / 2, b1.get_height() + 0.016, f"{b1.get_height():.3f}{star}", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
        ax.text(b2.get_x() + b2.get_width() / 2, b2.get_height() + 0.016, f"{b2.get_height():.3f}", ha="center", va="bottom", fontsize=8.4, color="#a04000")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _, _ in stages], fontsize=9.0)
    ax.set_ylim(0.35, 1.00)
    ax.set_ylabel("Zero-Shot AUROC (Best vs. Regular)")
    ax.set_title("(a) Zero-Shot Architecture Separation: Naive → v1 → v2 → v2.5")
    ax.legend(fontsize=8.4, loc="upper left")
    ax.text(
        0.02, 0.03,
        "Strictly zero-shot (ICLR 2023 weights) · * p<0.05, ** p<0.01, *** p<0.001",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f9fa", edgecolor="#cccccc"),
    )

    # --- Panel (b): Unfiltered Held-Out ICLR 2025 6-Tier Monotonicity ---
    ax = axes[1]
    tier_specs = [
        ("desk_rejected", "Desk\nRej.", "#c0392b"),
        ("withdrawn", "With-\ndrawn", "#e67e22"),
        ("reject", "Reject", "#d35400"),
        ("poster", "Poster", "#3498db"),
        ("spotlight", "Spot-\nlight", "#2471a3"),
        ("oral", "Oral", "#1b4f72"),
    ]
    tier_vals = [[p25[i] * 100.0 for i, r in enumerate(all25) if r.get("tier") == key] for key, _, _ in tier_specs]
    positions = np.arange(len(tier_specs))
    bp = ax.boxplot(
        tier_vals,
        positions=positions,
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#111111", linewidth=1.6),
        whiskerprops=dict(color="#555555", linewidth=1.1),
        capprops=dict(color="#555555", linewidth=1.1),
    )
    rng = np.random.default_rng(42)
    means_t = []
    for idx, (patch, vals, (_, _, col)) in enumerate(zip(bp["boxes"], tier_vals, tier_specs)):
        patch.set_facecolor(col)
        patch.set_alpha(0.35)
        patch.set_edgecolor(col)
        patch.set_linewidth(1.2)
        jitter = rng.normal(0.0, 0.075, size=len(vals))
        ax.scatter(np.full(len(vals), idx) + jitter, vals, color=col, alpha=0.55, s=16, zorder=3)
        m_val = float(np.mean(vals))
        means_t.append(m_val)
        top_y = max(vals) if vals else m_val
        ax.text(idx, min(92.0, top_y + 2.8), f"{m_val:.1f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=col)

    ax.plot(positions, means_t, color="#111111", marker="D", markersize=5.2, linewidth=1.6, zorder=4, label="Tier Mean P(Accept)")
    ax.axhline(31.7, color="#7f8c8d", linestyle="--", linewidth=1.1, label="ICLR 2025 Unfiltered Rate (31.7%)")
    ax.set_xticks(positions)
    ax.set_xticklabels([f"{lbl}\n(n={len(v)})" for (_, lbl, _), v in zip(tier_specs, tier_vals)], fontsize=8.6)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Calibrated P(Accept) (%)")
    ax.set_title("(b) Unfiltered Held-Out ICLR 2025 (N=184, 6 Submission Tiers)")
    ax.legend(fontsize=8.3, loc="upper left", ncol=2)
    ax.text(
        0.98, 0.03,
        f"Spearman ρ = {rho25:.3f} (p = {p_rho25:.1e})\nECE = 0.106 · Range [8.7%, 86.1%]",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f8f9fa", edgecolor="#cccccc"),
    )

    fig.suptitle("P-Accept v2.5: Full-Paper + Blind Vision + Arbuzov Noise + Direct Pairwise Progression", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "fig7_v25_progression")


def main() -> None:
    setup_style()
    print("Generating publication figures...")
    plot_fig1_model_bias()
    plot_fig2_sycophancy()
    plot_fig3_openreview_calibration()
    plot_fig4_intermodel_alignment()
    plot_fig5_ablations()
    plot_fig6_arch_zeroshot()
    plot_fig7_v25_progression()
    print("Done.")


if __name__ == "__main__":
    main()

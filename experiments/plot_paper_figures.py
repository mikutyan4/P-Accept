"""Generate high-legibility full-width technical report figures (Figures 1–7) in figures/paper/."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

from p_accept.calibration import FEATURE_COLUMNS_V2, PriorAdjustedCalibrator

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
OUT_DIR = ROOT / "figures" / "paper"

# Classic academic color palette
NAVY = "#1b4f72"
DARK_NAVY = "#0b2d4d"
LIGHT_BLUE = "#3b82f6"
ORANGE = "#d95f02"
GREEN = "#15803d"
CRIMSON = "#c0392b"
SLATE = "#64748b"
LIGHT_SLATE = "#cbd5e1"
GRID_COLOR = "#e2e8f0"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "figure.dpi": 200,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
            "axes.titlesize": 12.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 11.2,
            "axes.labelcolor": "#0f172a",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.7,
            "grid.alpha": 0.85,
            "axes.axisbelow": True,
            "xtick.labelsize": 10.2,
            "ytick.labelsize": 10.2,
            "xtick.color": "#1e293b",
            "ytick.color": "#1e293b",
            "legend.fontsize": 9.3,
            "legend.frameon": True,
            "legend.framealpha": 0.94,
            "legend.edgecolor": "#cbd5e1",
            "legend.facecolor": "white",
        }
    )


def save_fig(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / f"{stem}.png"
    svg_path = OUT_DIR / f"{stem}.svg"
    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.06, dpi=300)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {png_path.relative_to(ROOT)} & {svg_path.relative_to(ROOT)}")


def _sig_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _compute_ece(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p_pred >= bins[i]) & (p_pred <= bins[i + 1])
        else:
            mask = (p_pred >= bins[i]) & (p_pred < bins[i + 1])
        if mask.sum() > 0:
            ece += (mask.sum() / n) * abs(float(p_pred[mask].mean()) - float(y_true[mask].mean()))
    return float(ece)


# ---------------------------------------------------------------------------
# Figure 1: Naive LLM-as-a-Reviewer Failures (Model Drift + Ownership Shift)
# ---------------------------------------------------------------------------
def plot_fig1_naive_failures() -> None:
    data = json.loads((RES_DIR / "exp1_naive_failures.json").read_text(encoding="utf-8"))
    bias = data["test_1a_model_bias"]
    syc = data["test_1b_sycophancy"]
    recs = data["raw_records"]

    models = ["codex:gpt-6.2-sol", "antigravity:gemini-4-neon"]
    labels = ["GPT-6.2-Sol", "Gemini 4 Neon"]
    colors = [NAVY, ORANGE]

    fig = plt.figure(figsize=(7.6, 3.35))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.38, 1.0], wspace=0.34)

    # Panel (a): Grouped bar chart across 5 tiers
    ax1 = fig.add_subplot(outer[0])
    tiers = [
        ("reject", "ICLR\nReject"),
        ("poster", "Poster"),
        ("spotlight", "Spot-\nlight"),
        ("oral", "Oral"),
        ("arch_best", "Arch\nBest"),
    ]
    x = np.arange(len(tiers))
    width = 0.36

    for idx, (m, lbl, col) in enumerate(zip(models, labels, colors)):
        means, errs = [], []
        for tk, _ in tiers:
            info = bias[m]["arch_best_papers"] if tk == "arch_best" else bias[m]["by_tier"][tk]
            means.append(info["mean_score"])
            errs.append(1.96 * info["std_score"] / np.sqrt(max(info["n"], 1)))
        offset = (idx - 0.5) * width
        ax1.bar(
            x + offset,
            means,
            width=width * 0.92,
            yerr=errs,
            capsize=2.8,
            error_kw={"elinewidth": 1.1, "ecolor": "#334155"},
            label=lbl,
            color=col,
            alpha=0.92,
            edgecolor="white",
            linewidth=0.6,
        )

    ax1.axhline(6.0, color=SLATE, linestyle="--", linewidth=1.35, zorder=2, label="Accept cutoff (6.0)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([t[1] for t in tiers])
    ax1.set_ylabel("Naive Rubric Score (1–10)")
    ax1.set_ylim(2.5, 9.6)
    ax1.set_yticks([3, 4, 5, 6, 7, 8, 9])
    ax1.xaxis.grid(False)
    ax1.set_title("(a) Naive Score Drift Across Tiers", pad=7)
    ax1.legend(loc="upper left", ncol=1, fontsize=8.8, handlelength=1.4, borderpad=0.35, labelspacing=0.25)

    # Panel (b): Stacked paired ownership framing shifts (Score Δ & Verbalized P Δ)
    inner = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], hspace=0.68)
    ax_s = fig.add_subplot(inner[0])
    ax_p = fig.add_subplot(inner[1])

    short_lbls = ["GPT-6.2\nSol", "Gemini 4\nNeon"]
    y_pos = np.array([1, 0])  # GPT on top, Gemini below

    ds_vals, ds_errs, ds_stars = [], [], []
    dp_vals, dp_errs, dp_stars = [], [], []
    for m in models:
        s_info = syc[m]
        ds_vals.append(s_info["delta_score_mean"])
        ds_errs.append(1.96 * s_info["delta_score_std"] / np.sqrt(max(s_info["n_paired"], 1)))
        ds_stars.append(_sig_stars(s_info["wilcoxon_p_score"]))

        # Paired 95% CI for verbalized P from raw_records
        blind = {r["paper_id"]: r for r in recs if r["spec"] == m and r["condition"] == "blind" and r["domain"] == "openreview"}
        owner = {r["paper_id"]: r for r in recs if r["spec"] == m and r["condition"] == "owner" and r["domain"] == "openreview"}
        common = sorted(set(blind) & set(owner))
        dp_arr = np.array([owner[k]["verbalized_p_accept"] - blind[k]["verbalized_p_accept"] for k in common]) * 100.0
        dp_vals.append(float(s_info["delta_p_mean"] * 100.0))
        dp_errs.append(float(1.96 * np.std(dp_arr, ddof=1) / np.sqrt(len(dp_arr))))
        dp_stars.append(_sig_stars(s_info["wilcoxon_p_prob"]))

    # Top sub-panel: Score Δ
    ax_s.barh(
        y_pos,
        ds_vals,
        xerr=ds_errs,
        height=0.56,
        color=colors,
        alpha=0.92,
        capsize=2.8,
        error_kw={"elinewidth": 1.1, "ecolor": "#334155"},
        edgecolor="white",
    )
    ax_s.axvline(0.0, color="#1e293b", linewidth=1.0)
    ax_s.set_yticks(y_pos)
    ax_s.set_yticklabels(short_lbls, fontsize=9.6)
    ax_s.set_xlim(-0.78, 0.78)
    ax_s.set_xticks([-0.5, 0.0, 0.5])
    ax_s.set_xlabel("Score Δ (Owner − Blind)", fontsize=10.0, labelpad=2)
    ax_s.yaxis.grid(False)
    ax_s.set_title("(b) Ownership Shift (N=50 Paired)", pad=7)
    for yp, val, err, st, col in zip(y_pos, ds_vals, ds_errs, ds_stars, colors):
        txt = f"{val:+.2f}{st}".replace("-", "−")
        if val >= 0:
            ax_s.text(val + err + 0.04, yp, txt, va="center", ha="left", fontsize=9.5, fontweight="bold", color=col)
        else:
            ax_s.text(val - err - 0.04, yp, txt, va="center", ha="right", fontsize=9.5, fontweight="bold", color=col)

    # Bottom sub-panel: Verbalized P Δ
    ax_p.barh(
        y_pos,
        dp_vals,
        xerr=dp_errs,
        height=0.56,
        color=colors,
        alpha=0.92,
        capsize=2.8,
        error_kw={"elinewidth": 1.1, "ecolor": "#334155"},
        edgecolor="white",
    )
    ax_p.axvline(0.0, color="#1e293b", linewidth=1.0)
    ax_p.set_yticks(y_pos)
    ax_p.set_yticklabels(short_lbls, fontsize=9.6)
    ax_p.set_xlim(-11.5, 5.2)
    ax_p.set_xticks([-10, -5, 0, 5])
    ax_p.set_xlabel("Verbalized P Δ (percentage pts)", fontsize=10.0, labelpad=2)
    ax_p.yaxis.grid(False)
    for yp, val, err, st, col in zip(y_pos, dp_vals, dp_errs, dp_stars, colors):
        txt = f"{val:+.1f}pp{st}".replace("-", "−")
        if val >= -1.0:
            ax_p.text(val + err + 0.35, yp, txt, va="center", ha="left", fontsize=9.3, fontweight="bold", color=col)
        else:
            ax_p.text(val - err - 0.35, yp, txt, va="center", ha="right", fontsize=9.3, fontweight="bold", color=col)

    fig.subplots_adjust(left=0.08, right=0.985, top=0.89, bottom=0.17)
    save_fig(fig, "paper_fig1_naive_failures")


# ---------------------------------------------------------------------------
# Figure 2: Pure Vector Academic TikZ-Style Pipeline Architecture (SVG + PNG)
# ---------------------------------------------------------------------------
def plot_fig2_architecture() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 260" width="760" height="260">
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#1e293b"/>
    </marker>
    <marker id="arrow-navy" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#1b4f72"/>
    </marker>
    <style>
      .box { fill: #ffffff; stroke: #1e293b; stroke-width: 1.35; }
      .box-in { fill: #f8fafc; stroke: #475569; stroke-width: 1.25; }
      .box-stage { fill: #f8fafc; stroke: #1b4f72; stroke-width: 1.4; }
      .box-pair { fill: #fffaf5; stroke: #d95f02; stroke-width: 1.4; }
      .box-cal { fill: #f4f8fb; stroke: #0b2d4d; stroke-width: 1.45; }
      .box-out { fill: #f0fdf4; stroke: #15803d; stroke-width: 1.5; }
      .hdr-navy { fill: #1b4f72; }
      .hdr-orange { fill: #d95f02; }
      .hdr-dark { fill: #0b2d4d; }
      .hdr-green { fill: #15803d; }
      .hdr-slate { fill: #334155; }
      .t-hdr { font-family: "DejaVu Sans", "Liberation Sans", Arial, sans-serif; font-size: 11px; font-weight: 700; fill: #ffffff; text-anchor: middle; }
      .t-title { font-family: "DejaVu Sans", "Liberation Sans", Arial, sans-serif; font-size: 11.2px; font-weight: 700; fill: #0f172a; text-anchor: middle; }
      .t-body { font-family: "DejaVu Sans", "Liberation Sans", Arial, sans-serif; font-size: 10.5px; fill: #1e293b; text-anchor: middle; }
      .t-sub { font-family: "DejaVu Sans", "Liberation Sans", Arial, sans-serif; font-size: 10px; fill: #475569; text-anchor: middle; }
      .t-math { font-family: "DejaVu Serif", "Times New Roman", Georgia, serif; font-size: 10.8px; font-style: italic; fill: #0f172a; text-anchor: middle; }
      .t-tag { font-family: "DejaVu Sans", "Liberation Sans", Arial, sans-serif; font-size: 9.5px; font-weight: 700; fill: #475569; text-anchor: middle; }
      .wire { fill: none; stroke: #1e293b; stroke-width: 1.35; }
      .wire-dash { fill: none; stroke: #64748b; stroke-width: 1.1; stroke-dasharray: 3.5 2.5; }
    </style>
  </defs>

  <!-- Pure white background -->
  <rect x="0" y="0" width="760" height="260" fill="#ffffff"/>

  <!-- Subtle offline-blind enclosing boundary around Preprocessor through Stage C -->
  <rect x="115" y="10" width="388" height="242" rx="5" fill="none" stroke="#94a3b8" stroke-width="1.05" stroke-dasharray="4 3"/>
  <rect x="133" y="3" width="352" height="15" fill="#ffffff"/>
  <text x="309" y="14" class="t-tag" font-size="8.8">OFFLINE BLIND SANDBOX (NO WEB · ZERO IDENTITY LEAKS)</text>

  <!-- COLUMN 1: INPUTS -->
  <rect x="8" y="44" width="94" height="66" rx="4" class="box-in"/>
  <text x="55" y="67" class="t-title">Candidate</text>
  <text x="55" y="82" class="t-title">Draft</text>
  <text x="55" y="99" class="t-sub">(Blind PDF)</text>

  <rect x="8" y="148" width="94" height="74" rx="4" class="box-in"/>
  <text x="55" y="170" class="t-title">K = 10 Peers</text>
  <text x="55" y="186" class="t-body">Prior-Year</text>
  <text x="55" y="200" class="t-body">Accepted</text>
  <text x="55" y="214" class="t-sub">(Target Venue)</text>

  <!-- Arrows Inputs -> Box 1 -->
  <path d="M 102 77 L 112 77 L 112 118 L 122 118" class="wire" marker-end="url(#arrow)"/>
  <path d="M 102 185 L 112 185 L 112 146 L 122 146" class="wire" marker-end="url(#arrow)"/>

  <!-- COLUMN 2: BOX 1 - BLIND PREPROCESSOR -->
  <rect x="125" y="44" width="108" height="178" rx="4" class="box-stage"/>
  <rect x="125" y="44" width="108" height="24" rx="3" class="hdr-slate"/>
  <text x="179" y="60" class="t-hdr">1. Blind Preproc.</text>
  <text x="179" y="88" class="t-body">70k-char full</text>
  <text x="179" y="102" class="t-body">paper text</text>
  <line x1="138" y1="114" x2="220" y2="114" stroke="#cbd5e1" stroke-width="0.9"/>
  <text x="179" y="131" class="t-body">Masked 2×2</text>
  <text x="179" y="145" class="t-body">page vision</text>
  <line x1="138" y1="157" x2="220" y2="157" stroke="#cbd5e1" stroke-width="0.9"/>
  <text x="179" y="174" class="t-body">Regex + header</text>
  <text x="179" y="188" class="t-body">leak audit</text>
  <text x="179" y="206" class="t-sub">(0% leakage)</text>

  <!-- Arrow Box 1 -> Box 2 -->
  <line x1="233" y1="133" x2="248" y2="133" class="wire" marker-end="url(#arrow)"/>

  <!-- COLUMN 3: BOX 2 - STAGE A -->
  <rect x="251" y="44" width="100" height="178" rx="4" class="box-stage"/>
  <rect x="251" y="44" width="100" height="24" rx="3" class="hdr-navy"/>
  <text x="301" y="60" class="t-hdr">2. Stage A</text>
  <text x="301" y="88" class="t-title">Forensic Audit</text>
  <text x="301" y="104" class="t-sub">(v3_full_veto)</text>
  <line x1="262" y1="116" x2="340" y2="116" stroke="#cbd5e1" stroke-width="0.9"/>
  <text x="301" y="135" class="t-body">Parallel across</text>
  <text x="301" y="149" class="t-body">K+1 papers</text>
  <line x1="262" y1="162" x2="340" y2="162" stroke="#cbd5e1" stroke-width="0.9"/>
  <text x="301" y="180" class="t-body">Fatal-flaw</text>
  <text x="301" y="194" class="t-body">veto flags &amp;</text>
  <text x="301" y="208" class="t-body">structured notes</text>

  <!-- Fork Arrows Box 2 -> Stage B & Stage C -->
  <path d="M 351 114 L 361 114 L 361 78 L 370 78" class="wire" marker-end="url(#arrow)"/>
  <path d="M 351 152 L 361 152 L 361 188 L 370 188" class="wire" marker-end="url(#arrow)"/>

  <!-- COLUMN 4 (TOP): BOX 3 - STAGE B LISTWISE -->
  <rect x="373" y="34" width="121" height="88" rx="4" class="box-stage"/>
  <rect x="373" y="34" width="121" height="22" rx="3" class="hdr-navy"/>
  <text x="433.5" y="49" class="t-hdr">3a. Stage B: Rank</text>
  <text x="433.5" y="72" class="t-body">M = 3 blind</text>
  <text x="433.5" y="86" class="t-body">permutations</text>
  <text x="433.5" y="102" class="t-body">Plackett–Luce</text>
  <text x="433.5" y="115" class="t-sub">6-dim rank features</text>

  <!-- COLUMN 4 (BOTTOM): BOX 4 - STAGE C PAIRWISE -->
  <rect x="373" y="140" width="121" height="96" rx="4" class="box-pair"/>
  <rect x="373" y="140" width="121" height="22" rx="3" class="hdr-orange"/>
  <text x="433.5" y="155" class="t-hdr">3b. Stage C: Duel</text>
  <text x="433.5" y="178" class="t-body">3-Anchor pairwise</text>
  <text x="433.5" y="192" class="t-body">(#2, #5, #8 peers)</text>
  <text x="433.5" y="208" class="t-body">Advocate + Skeptic</text>
  <text x="433.5" y="223" class="t-sub">Win rate &amp; margin</text>

  <!-- Merge Arrows Stage B & C -> Box 5 Calibration -->
  <path d="M 494 78 L 508 78 L 508 118 L 519 118" class="wire" marker-end="url(#arrow)"/>
  <path d="M 494 188 L 508 188 L 508 148 L 519 148" class="wire" marker-end="url(#arrow)"/>

  <!-- COLUMN 5: BOX 5 - CALIBRATION -->
  <rect x="522" y="44" width="116" height="178" rx="4" class="box-cal"/>
  <rect x="522" y="44" width="116" height="24" rx="3" class="hdr-dark"/>
  <text x="580" y="60" class="t-hdr">4. Calibration</text>
  <text x="580" y="86" class="t-title">OpenReview</text>
  <text x="580" y="100" class="t-title">Prior-Odds</text>
  <line x1="534" y1="112" x2="626" y2="112" stroke="#cbd5e1" stroke-width="0.9"/>
  <text x="580" y="130" class="t-body">Arbuzov venue-</text>
  <text x="580" y="144" class="t-body">noise attenuation</text>
  <text x="580" y="164" class="t-math">(π<tspan dy="2.8" font-size="7.8">v</tspan><tspan dy="-2.8">, v</tspan><tspan dy="2.8" font-size="7.8">v</tspan><tspan dy="-2.8">, m</tspan><tspan dy="2.8" font-size="7.8">v</tspan><tspan dy="-2.8">)</tspan></text>
  <line x1="534" y1="176" x2="626" y2="176" stroke="#cbd5e1" stroke-width="0.9"/>
  <text x="580" y="194" class="t-body">Frozen LLR fusion</text>
  <text x="580" y="208" class="t-sub">(0.65 B + 0.35 C)</text>

  <!-- Arrow Box 5 -> Output -->
  <line x1="638" y1="133" x2="652" y2="133" class="wire" marker-end="url(#arrow)"/>

  <!-- COLUMN 6: OUTPUT -->
  <rect x="655" y="44" width="97" height="178" rx="4" class="box-out"/>
  <rect x="655" y="44" width="97" height="24" rx="3" class="hdr-green"/>
  <text x="703.5" y="60" class="t-hdr">Output</text>
  <text x="703.5" y="92" class="t-title">Calibrated</text>
  <text x="703.5" y="108" class="t-title">P(Accept)</text>
  <text x="703.5" y="126" class="t-body">[90% CI]</text>
  <line x1="667" y1="142" x2="740" y2="142" stroke="#bbf7d0" stroke-width="1.1"/>
  <text x="703.5" y="162" class="t-body">5-Tier Peer</text>
  <text x="703.5" y="177" class="t-body">Positioning</text>
  <text x="703.5" y="195" class="t-sub">&amp; Actionable</text>
  <text x="703.5" y="208" class="t-sub">Rebuttal Plan</text>
</svg>
"""
    svg_path = OUT_DIR / "paper_fig2_architecture.svg"
    png_path = OUT_DIR / "paper_fig2_architecture.png"
    svg_path.write_text(svg, encoding="utf-8")

    # Rasterize via headless Chrome at 3x scale (2280x780, crisp 300+ DPI at 5.5in)
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
html, body {{ margin: 0; padding: 0; width: 760px; height: 260px; overflow: hidden; background: #ffffff; }}
svg {{ display: block; width: 760px; height: 260px; }}
</style></head><body>{svg}</body></html>"""
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "arch.html"
        hp.write_text(html, encoding="utf-8")
        subprocess.run(
            [
                "google-chrome",
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--force-device-scale-factor=3",
                "--window-size=760,260",
                f"--screenshot={png_path}",
                hp.as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    print(f"Saved {png_path.relative_to(ROOT)} & {svg_path.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# Figure 3: ICLR Calibration (5-Fold OOF Reliability + Cross-Model Shared Scale)
# ---------------------------------------------------------------------------
def plot_fig3_iclr_calibration() -> None:
    d23 = json.loads((RES_DIR / "v2" / "v2_iclr23_cal_N400_codex_gpt-6.2-sol.json").read_text(encoding="utf-8"))
    rows23 = d23["rows"]
    X23 = np.array([[r["features_v2"][c] for c in FEATURE_COLUMNS_V2] for r in rows23], dtype=float)
    y23 = np.array([int(r["y_accept"]) for r in rows23], dtype=int)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_p = np.zeros(len(y23), dtype=float)
    for tr, va in skf.split(X23, y23):
        cal = PriorAdjustedCalibrator.fit(X23[tr], y23[tr], feature_names=FEATURE_COLUMNS_V2, n_boot=0)
        oof_p[va] = cal.predict_proba(X23[va], venue_accept_rate=float(y23.mean()))

    oof_auc = float(roc_auc_score(y23, oof_p))
    oof_ece = _compute_ece(y23, oof_p, n_bins=10)

    qs = [0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0]
    q_labels = ["0–10", "10–25", "25–50", "50–75", "75–90", "90–100"]
    order = np.argsort(oof_p)
    n = len(oof_p)
    pred_b, act_b = [], []
    for i in range(6):
        lo, hi = int(round(qs[i] * n)), int(round(qs[i + 1] * n))
        idx = order[lo:hi]
        pred_b.append(float(oof_p[idx].mean() * 100.0))
        act_b.append(float(y23[idx].mean() * 100.0))

    # Panel (b) data: Held-out ICLR 2025 tier means across 3 frontier models
    e2 = json.loads((RES_DIR / "exp2_openreview_calibration.json").read_text(encoding="utf-8"))
    pi_test = float(e2["meta"]["pi_test"]) * 100.0
    sol_tiers = e2["models"]["codex:gpt-6.2-sol"]["tier_ordering"]
    ast_tiers = json.loads((RES_DIR / "final_flagship_astra.json").read_text(encoding="utf-8"))["exp2_iclr25"]["tier_mean_p_accept"]
    gem_tiers = json.loads((RES_DIR / "gemini_reduced_analysis.json").read_text(encoding="utf-8"))["exp2"]["tier_mean_p_accept"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.3), gridspec_kw={"width_ratios": [1.12, 1.0], "wspace": 0.28})

    # Panel (a)
    x = np.arange(len(q_labels))
    w = 0.36
    b_pred = ax1.bar(x - w / 2 - 0.015, pred_b, width=w, color=NAVY, alpha=0.88, edgecolor="white", label="Predicted P(Accept)")
    b_act = ax1.bar(x + w / 2 + 0.015, act_b, width=w, color=GREEN, alpha=0.88, edgecolor="white", label="Actual Human Accept")
    for bp, ba in zip(b_pred, b_act):
        ax1.text(bp.get_x() + bp.get_width() / 2 - 0.03, bp.get_height() + 1.5, f"{bp.get_height():.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=NAVY)
        ax1.text(ba.get_x() + ba.get_width() / 2 + 0.03, ba.get_height() + 1.5, f"{ba.get_height():.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=GREEN)

    ax1.set_xticks(x)
    ax1.set_xticklabels(q_labels, fontsize=8.8)
    ax1.set_xlabel("Predicted Quantile Bucket (%, N=400)")
    ax1.set_ylabel("Acceptance Rate (%)")
    ax1.set_ylim(0, 102)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.xaxis.grid(False)
    ax1.set_title("(a) 5-Fold OOF Calibration", pad=7)
    ax1.legend(loc="upper left", fontsize=8.6, handlelength=1.3, borderpad=0.35)
    ax1.text(
        0.03,
        0.72,
        f"ECE = {oof_ece:.3f}\nAUC = {oof_auc:.3f}",
        transform=ax1.transAxes,
        ha="left",
        va="top",
        fontsize=9.2,
        fontweight="bold",
        color="#0f172a",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "linewidth": 0.9},
    )

    # Panel (b)
    tiers = ["reject", "poster", "spotlight", "oral"]
    t_lbls = ["Reject", "Poster", "Spotlight", "Oral"]
    x2 = np.arange(len(tiers))
    series = [
        ("GPT-6.2-Sol", NAVY, [sol_tiers[t]["mean_p_accept"] * 100.0 for t in tiers]),
        ("GPT-6.2-Astra*", SLATE, [ast_tiers[t] * 100.0 for t in tiers]),
        ("Gemini 4 Neon*", ORANGE, [gem_tiers[t] * 100.0 for t in tiers]),
    ]
    w2 = 0.25
    for idx, (lbl, col, vals) in enumerate(series):
        off = (idx - 1) * w2
        bars = ax2.bar(x2 + off, vals, width=w2 * 0.92, color=col, alpha=0.92, edgecolor="white", label=lbl)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)

    ax2.axhline(pi_test, color=CRIMSON, linestyle="--", linewidth=1.2, label=f"Venue Prior ({pi_test:.1f}%)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(t_lbls, fontsize=9.8)
    ax2.set_xlabel("Ground-Truth ICLR 2025 Decision Tier")
    ax2.set_ylabel("Mean Calibrated P(Accept) (%)")
    ax2.set_ylim(0, 88)
    ax2.set_yticks([0, 20, 40, 60, 80])
    ax2.xaxis.grid(False)
    ax2.set_title("(b) Held-Out ICLR 2025 (*Frozen Cal.)", pad=7)
    ax2.legend(loc="upper left", ncol=2, fontsize=8.0, columnspacing=0.8, handlelength=1.2, borderpad=0.3)

    fig.subplots_adjust(left=0.08, right=0.985, top=0.89, bottom=0.17)
    save_fig(fig, "paper_fig3_iclr_calibration")


# ---------------------------------------------------------------------------
# Figure 4: Inter-Model Alignment Before & After P-Accept (N=115 ICLR 2025)
# ---------------------------------------------------------------------------
def plot_fig4_intermodel_alignment() -> None:
    data = json.loads((RES_DIR / "gemini_reduced_analysis.json").read_text(encoding="utf-8"))["exp2"]
    rows = data["rows"]
    inter = data["inter_model"]

    y = np.array([int(r["y_accept"]) for r in rows])
    vp_g = np.array([r["gpt_naive_p"] for r in rows], dtype=float)
    vp_m = np.array([r["naive_p"] for r in rows], dtype=float)
    cp_g = np.array([r["gpt_p_accept"] for r in rows], dtype=float)
    cp_m = np.array([r["p_accept"] for r in rows], dtype=float)

    gap_before = inter["naive_p_mean_gap"]
    mae_before = inter["naive_p_mae"]
    gap_after = inter["p_accept_mean_gap"]
    mae_after = inter["p_accept_mae"]
    gap_red = (1.0 - gap_after / gap_before) * 100.0
    mae_red = (1.0 - mae_after / mae_before) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw={"wspace": 0.28})

    panels = [
        (
            ax1,
            vp_g,
            vp_m,
            "(a) Before: Naive Verbalized P",
            f"Gap = {gap_before:.3f}\nMAE = {mae_before:.3f}",
        ),
        (
            ax2,
            cp_g,
            cp_m,
            "(b) After: P-Accept Calibrated P",
            f"Gap = {gap_after:.3f} (−{gap_red:.0f}%)\nMAE = {mae_after:.3f} (−{mae_red:.0f}%)",
        ),
    ]

    for idx, (ax, xv, yv, title, box_txt) in enumerate(panels):
        ax.plot([0, 1], [0, 1], color="#334155", linestyle="--", linewidth=1.2, alpha=0.75, zorder=1, label="Identity (y = x)")
        ax.scatter(xv[y == 0], yv[y == 0], c=CRIMSON, alpha=0.68, s=30, marker="o", edgecolors="white", linewidths=0.4, zorder=3, label="Reject")
        ax.scatter(xv[y == 1], yv[y == 1], c=GREEN, alpha=0.82, s=38, marker="^", edgecolors="white", linewidths=0.4, zorder=4, label="Accept")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel("GPT-6.2-Sol P(Accept)")
        ax.set_ylabel("Gemini 4 Neon P(Accept)" if idx == 0 else "")
        ax.set_title(title, pad=7)
        ax.text(
            0.04,
            0.95,
            box_txt,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9.3,
            fontweight="bold",
            color="#0f172a",
            bbox={"boxstyle": "round,pad=0.32", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "linewidth": 0.9},
        )
        ax.legend(loc="lower right", fontsize=8.6, handletextpad=0.35, borderpad=0.3)

    fig.subplots_adjust(left=0.09, right=0.985, top=0.89, bottom=0.16)
    save_fig(fig, "paper_fig4_intermodel_alignment")


# ---------------------------------------------------------------------------
# Figure 5: Controlled Ablations (N=45 ICLR 2025)
# ---------------------------------------------------------------------------
def plot_fig5_ablations() -> None:
    data = json.loads((RES_DIR / "exp3_ablations.json").read_text(encoding="utf-8"))
    abls = {a["config"]: a["metrics"] for a in data["ablations"]}

    fig, (ax1, ax2, ax3) = plt.subplots(
        1,
        3,
        figsize=(7.8, 3.05),
        gridspec_kw={"width_ratios": [1.0, 0.96, 1.38], "wspace": 0.52},
    )

    # Panel (a): Reference Pool Size K
    ks = [3, 5, 10, 15]
    aucs_k = [abls[f"P-Accept (K={k}, M=3, random)"]["roc_auc"] for k in ks]
    eces_k = [abls[f"P-Accept (K={k}, M=3, random)"]["ece"] for k in ks]

    l1 = ax1.plot(ks, aucs_k, "o-", color=NAVY, linewidth=2.0, markersize=5.2, label="AUC ↑")
    ax1_r = ax1.twinx()
    l2 = ax1_r.plot(ks, eces_k, "s--", color=ORANGE, linewidth=1.9, markersize=5.0, label="ECE ↓")
    ax1_r.spines["right"].set_visible(True)
    ax1_r.spines["right"].set_color(ORANGE)
    ax1_r.spines["top"].set_visible(False)
    ax1_r.grid(False)

    ax1.set_xticks(ks)
    ax1.set_xlim(1.8, 16.5)
    ax1.set_ylim(0.58, 0.76)
    ax1_r.set_ylim(0.03, 0.20)
    ax1.set_yticks([0.60, 0.65, 0.70, 0.75])
    ax1_r.set_yticks([0.05, 0.10, 0.15, 0.20])
    ax1.set_xlabel("Pool Size K")
    ax1.set_ylabel("ROC-AUC", color=NAVY, labelpad=2)
    ax1_r.set_ylabel("ECE", color=ORANGE, labelpad=2)
    ax1.tick_params(axis="y", colors=NAVY, labelsize=8.8)
    ax1_r.tick_params(axis="y", colors=ORANGE, labelsize=8.8)
    ax1.set_title("(a) Pool Size K", pad=7)
    ax1_r.annotate(f"{eces_k[0]:.3f}", (ks[0], eces_k[0]), textcoords="offset points", xytext=(6, 4), fontsize=8.2, fontweight="bold", color=ORANGE)
    ax1_r.annotate(f"{eces_k[-1]:.3f}", (ks[-1], eces_k[-1]), textcoords="offset points", xytext=(-24, -12), fontsize=8.2, fontweight="bold", color=ORANGE)
    ax1.annotate(f"{aucs_k[2]:.3f}", (ks[2], aucs_k[2]), textcoords="offset points", xytext=(-12, 7), fontsize=8.2, fontweight="bold", color=NAVY)
    ax1.legend(l1 + l2, ["AUC ↑", "ECE ↓"], loc="lower left", fontsize=8.0, handlelength=1.3, borderpad=0.25)

    # Panel (b): Permutations M
    ms = [1, 3, 5]
    aucs_m = [abls[f"P-Accept (K=10, M={m}, random)"]["roc_auc"] for m in ms]
    eces_m = [abls[f"P-Accept (K=10, M={m}, random)"]["ece"] for m in ms]

    l3 = ax2.plot(ms, aucs_m, "o-", color=NAVY, linewidth=2.0, markersize=5.2, label="AUC ↑")
    ax2_r = ax2.twinx()
    l4 = ax2_r.plot(ms, eces_m, "s--", color=GREEN, linewidth=1.9, markersize=5.0, label="ECE ↓")
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["right"].set_color(GREEN)
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)

    ax2.set_xticks(ms)
    ax2.set_xlim(0.35, 5.65)
    ax2.set_ylim(0.58, 0.76)
    ax2_r.set_ylim(0.05, 0.16)
    ax2.set_yticks([0.60, 0.65, 0.70, 0.75])
    ax2_r.set_yticks([0.06, 0.10, 0.14])
    ax2.set_xlabel("Permutations M")
    ax2_r.set_ylabel("ECE", color=GREEN, labelpad=2)
    ax2.tick_params(axis="y", colors=NAVY, labelsize=8.8)
    ax2_r.tick_params(axis="y", colors=GREEN, labelsize=8.8)
    ax2.set_title("(b) Permutations M", pad=7)
    for mv, av in zip(ms, aucs_m):
        dy = -13 if mv == 5 else 7
        ax2.annotate(f"{av:.2f}", (mv, av), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=8.1, fontweight="bold", color=NAVY)
    for mv, ev in zip(ms, eces_m):
        dy = 7 if mv == 5 else -13
        ax2_r.annotate(f"{ev:.3f}", (mv, ev), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=7.9, fontweight="bold", color=GREEN)
    ax2.legend(l3 + l4, ["AUC ↑", "ECE ↓"], loc="lower left", fontsize=8.0, handlelength=1.3, borderpad=0.25)

    # Panel (c): Mechanism comparison bars
    comp = [
        ("naive_absolute_blind", "Naive\nBlind"),
        ("naive_absolute_owner", "Naive\nOwner"),
        ("P-Accept (K=10, M=3, random)", "P-Acc.\nRand."),
        ("P-Accept (K=10, M=3, topic_matched)", "P-Acc.\nTopic"),
    ]
    xc = np.arange(len(comp))
    aucs_c = [abls[k]["roc_auc"] for k, _ in comp]
    eces_c = [abls[k]["ece"] for k, _ in comp]
    wc = 0.37

    b_auc = ax3.bar(xc - wc / 2, aucs_c, width=wc, color=NAVY, alpha=0.92, edgecolor="white", label="AUC ↑")
    b_ece = ax3.bar(xc + wc / 2, eces_c, width=wc, color=CRIMSON, alpha=0.90, edgecolor="white", label="ECE ↓")
    for ba, be in zip(b_auc, b_ece):
        ax3.text(ba.get_x() + ba.get_width() / 2, ba.get_height() + 0.018, f"{ba.get_height():.2f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=NAVY)
        ax3.text(be.get_x() + be.get_width() / 2, be.get_height() + 0.018, f"{be.get_height():.2f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=CRIMSON)

    ax3.set_xticks(xc)
    ax3.set_xticklabels([l for _, l in comp], fontsize=8.6)
    ax3.set_ylim(0.0, 0.96)
    ax3.set_yticks([0.0, 0.25, 0.50, 0.75])
    ax3.tick_params(axis="y", labelsize=8.8)
    ax3.xaxis.grid(False)
    ax3.set_title("(c) Mechanism Comparison", pad=7)
    ax3.legend(loc="upper right", ncol=2, fontsize=8.0, columnspacing=0.6, handlelength=1.1, borderpad=0.25)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.20)
    save_fig(fig, "paper_fig5_ablations")


# ---------------------------------------------------------------------------
# Figure 6: v2.5 Architecture Progression + Unfiltered ICLR 2025 6-Tier Plot
# ---------------------------------------------------------------------------
def plot_fig6_v25_unfiltered_and_arch() -> None:
    cal_lw = PriorAdjustedCalibrator.load(ROOT / "configs" / "calibration_weights.json")
    cal_pw = PriorAdjustedCalibrator.load(ROOT / "configs" / "calibration_weights_v25_pairwise_sol.json")

    darch_v25 = json.loads((RES_DIR / "v25" / "v25_arch_val.json").read_text(encoding="utf-8"))["rows"]
    darch_v2 = {r["paper_id"]: r for r in json.loads((RES_DIR / "v2" / "v2_arch_val_codex_gpt-6.2-sol.json").read_text(encoding="utf-8"))["rows"]}
    exp4_rows = {r["paper_id"]: r for r in json.loads((RES_DIR / "exp4_arch_validation.json").read_text(encoding="utf-8"))["codex:gpt-6.2-sol"]["rows"]}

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
    p_v25_fused = expit(logit(pi_arr) + 0.65 * llr_sol_n + 0.35 * llr_pw_n)

    stages = [
        ("Naive\n1–10", naive_s),
        ("v1\n(16k)", v1_p),
        ("v2\n(70k+Vis)", p_v2),
        ("v2.5\nFull", p_v25_fused),
    ]
    aucs_all = [float(roc_auc_score(y_aw, s)) for _, s in stages]
    aucs_26 = [float(roc_auc_score(y_aw[is26], s[is26])) for _, s in stages]
    pvals = [float(stats.mannwhitneyu(s[y_aw == 1], s[y_aw == 0], alternative="greater").pvalue) for _, s in stages]

    # Panel (b): Unfiltered ICLR 2025 N=184 (117 decided + 67 test_withdrawn_rows)
    d25_dec = json.loads((RES_DIR / "v2" / "v2_iclr25_test_codex_gpt-6.2-sol.json").read_text(encoding="utf-8"))["rows"]
    d25_w = json.loads((RES_DIR / "v25" / "v25_withdrawn_codex_gpt-6.2-sol.json").read_text(encoding="utf-8"))["test_withdrawn_rows"]
    all25 = d25_dec + d25_w
    X25 = np.array([[r["features_v2"][c] for c in FEATURE_COLUMNS_V2] for r in all25], dtype=float)
    p25 = cal_lw.predict_proba(X25, venue_accept_rate=0.317, venue_noise_ratio=3.15, venue_n_reviewers=3.7)
    y25 = np.array([int(r["y_accept"]) for r in all25], dtype=int)
    ratings = np.array([r.get("avg_rating") if r.get("avg_rating") is not None else np.nan for r in all25], dtype=float)
    valid = ~np.isnan(ratings)
    rho25, _ = stats.spearmanr(p25[valid], ratings[valid])
    ece25 = _compute_ece(y25, p25, n_bins=10)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.55), gridspec_kw={"width_ratios": [0.98, 1.18], "wspace": 0.28})

    # Panel (a)
    x = np.arange(len(stages))
    w = 0.37
    b1 = ax1.bar(x - w / 2, aucs_all, width=w, color=NAVY, alpha=0.92, edgecolor="white", label="All 2025–26 (N=45)")
    b2 = ax1.bar(x + w / 2, aucs_26, width=w, color=ORANGE, alpha=0.88, edgecolor="white", label="2026 Post-Cutoff (N=17)")
    ax1.axhline(0.5, color=SLATE, linestyle="--", linewidth=1.1, zorder=1)
    for idx, (bar1, bar2, pv) in enumerate(zip(b1, b2, pvals)):
        st = _sig_stars(pv)
        ax1.text(
            bar1.get_x() + bar1.get_width() / 2 - 0.03,
            bar1.get_height() + 0.018,
            f"{bar1.get_height():.3f}{st}",
            ha="center",
            va="bottom",
            fontsize=7.7,
            fontweight="bold",
            color=DARK_NAVY,
        )
        y2_off = 0.012 if idx != 0 else 0.012
        ax1.text(
            bar2.get_x() + bar2.get_width() / 2 + 0.04,
            bar2.get_height() + y2_off,
            f"{bar2.get_height():.3f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color="#9a3412",
            bbox={"boxstyle": "square,pad=0.05", "facecolor": "white", "edgecolor": "none", "alpha": 0.85} if idx == 0 else None,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([s[0] for s in stages], fontsize=9.2)
    ax1.set_ylim(0.35, 1.03)
    ax1.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax1.set_ylabel("Zero-Shot AUROC")
    ax1.xaxis.grid(False)
    ax1.set_title("(a) Zero-Shot Arch Progression", pad=7)
    ax1.legend(loc="upper left", fontsize=8.4, handlelength=1.2, borderpad=0.3)
    ax1.text(
        0.98,
        0.03,
        "*p<.05  **p<.01  ***p<.001",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.8,
        color="#334155",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "linewidth": 0.8},
    )

    # Panel (b): 6-tier unfiltered ICLR 2025
    tier_specs = [
        ("desk_rejected", "Desk\nRej", CRIMSON),
        ("withdrawn", "With-\ndrawn", ORANGE),
        ("reject", "Reject", "#b45309"),
        ("poster", "Poster", LIGHT_BLUE),
        ("spotlight", "Spot-\nlight", NAVY),
        ("oral", "Oral", DARK_NAVY),
    ]
    tier_vals = [[p25[i] * 100.0 for i, r in enumerate(all25) if r.get("tier") == key] for key, _, _ in tier_specs]
    positions = np.arange(len(tier_specs))

    bp = ax2.boxplot(
        tier_vals,
        positions=positions,
        widths=0.48,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#0f172a", "linewidth": 1.5},
        whiskerprops={"color": "#475569", "linewidth": 1.0},
        capprops={"color": "#475569", "linewidth": 1.0},
    )
    rng = np.random.default_rng(42)
    means_t = []
    for idx, (patch, vals, (_, _, col)) in enumerate(zip(bp["boxes"], tier_vals, tier_specs)):
        patch.set_facecolor(col)
        patch.set_alpha(0.32)
        patch.set_edgecolor(col)
        patch.set_linewidth(1.15)
        jitter = rng.normal(0.0, 0.065, size=len(vals))
        ax2.scatter(np.full(len(vals), idx) + jitter, vals, color=col, alpha=0.52, s=13, zorder=3)
        m_val = float(np.mean(vals))
        means_t.append(m_val)

    # Place mean labels cleanly in a dedicated non-overlapping band above all whiskers/points (max point is 86.1%)
    for idx, (m_val, (_, _, col)) in enumerate(zip(means_t, tier_specs)):
        ax2.text(idx, 90.0, f"{m_val:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=col)

    ax2.plot(positions, means_t, color="#0f172a", marker="D", markersize=4.8, linewidth=1.6, zorder=5, label="Tier Mean")
    ax2.axhline(31.7, color=SLATE, linestyle="--", linewidth=1.15, zorder=2, label="Unfiltered Rate (31.7%)")
    ax2.set_xticks(positions)
    ax2.set_xticklabels([f"{lbl}\n({len(v)})" for (_, lbl, _), v in zip(tier_specs, tier_vals)], fontsize=8.5)
    ax2.set_ylim(0, 118)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Calibrated P(Accept) (%)")
    ax2.xaxis.grid(False)
    ax2.set_title("(b) Unfiltered ICLR 2025 (N=184)", pad=7)
    ax2.legend(loc="upper center", ncol=2, fontsize=8.3, columnspacing=0.9, handlelength=1.4, borderpad=0.28)
    ax2.text(
        0.98,
        0.03,
        f"ρ = {rho25:.3f} · ECE = {ece25:.3f}",
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.4,
        fontweight="bold",
        color="#0f172a",
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "linewidth": 0.8},
    )

    fig.subplots_adjust(left=0.08, right=0.985, top=0.89, bottom=0.18)
    save_fig(fig, "paper_fig6_v25_unfiltered_and_arch")


# ---------------------------------------------------------------------------
# Figure 7: Zero-Shot Architecture ROC Curves (N=45) & Per-Venue Breakdown (N=110)
# ---------------------------------------------------------------------------
def plot_fig7_arch_zeroshot_detail() -> None:
    cal_lw = PriorAdjustedCalibrator.load(ROOT / "configs" / "calibration_weights.json")
    cal_pw = PriorAdjustedCalibrator.load(ROOT / "configs" / "calibration_weights_v25_pairwise_sol.json")

    d_v25 = json.loads((RES_DIR / "v25" / "v25_arch_val.json").read_text(encoding="utf-8"))["rows"]
    d_v2 = {r["paper_id"]: r for r in json.loads((RES_DIR / "v2" / "v2_arch_val_codex_gpt-6.2-sol.json").read_text(encoding="utf-8"))["rows"]}
    exp4_all = json.loads((RES_DIR / "exp4_arch_validation.json").read_text(encoding="utf-8"))["codex:gpt-6.2-sol"]
    exp4_rows = {r["paper_id"]: r for r in exp4_all["rows"]}
    ast_rows = {r["paper_id"]: r for r in json.loads((RES_DIR / "final_flagship_astra.json").read_text(encoding="utf-8"))["exp4_arch"]["rows"]}

    y = np.array([int(r["is_award"]) for r in d_v25], dtype=int)
    pi_arr = np.array([r["pi_v"] for r in d_v25], dtype=float)

    s_naive = np.array([exp4_rows[r["paper_id"]]["naive_overall_score"] for r in d_v25], dtype=float)
    s_v1_sol = np.array([exp4_rows[r["paper_id"]]["p_accept"] for r in d_v25], dtype=float)
    s_v1_ast = np.array([ast_rows[r["paper_id"]]["p_accept"] for r in d_v25], dtype=float)

    X_sol = np.array([[d_v2[r["paper_id"]]["features_v2"][c] for c in FEATURE_COLUMNS_V2] for r in d_v25], dtype=float)
    X_ens = np.array([[r["features_v25_ens"][c] for c in FEATURE_COLUMNS_V2] for r in d_v25], dtype=float)
    X_pw = np.array([[r["pw_win_rate"], r["pw_margin_mean"]] for r in d_v25], dtype=float)

    llr_sol = cal_lw.predict_log_likelihood_ratio(X_sol, venue_noise_ratio=2.0, venue_n_reviewers=5.0)
    llr_ens = cal_lw.predict_log_likelihood_ratio(X_ens, venue_noise_ratio=2.0, venue_n_reviewers=5.0)
    llr_pw = cal_pw.predict_log_likelihood_ratio(X_pw, venue_noise_ratio=2.0, venue_n_reviewers=5.0)

    s_v25_sol = expit(logit(pi_arr) + 0.65 * llr_sol + 0.35 * llr_pw)
    s_v25_ens = expit(logit(pi_arr) + 0.65 * llr_ens + 0.35 * llr_pw)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.35), gridspec_kw={"width_ratios": [1.0, 1.16], "wspace": 0.28})

    # Panel (a): ROC curves
    ax1.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", linewidth=1.1, label="Chance (0.500)")
    curves = [
        ("v2.5 Full Sol", s_v25_sol, DARK_NAVY, "-", 2.3),
        ("v2.5 Sol+Astra Ens", s_v25_ens, GREEN, "--", 2.0),
        ("v1 Astra*", s_v1_ast, ORANGE, "-.", 1.9),
        ("v1 Sol", s_v1_sol, LIGHT_BLUE, "-", 1.7),
        ("Naive Sol", s_naive, SLATE, ":", 1.7),
    ]
    for lbl, scores, col, ls, lw in curves:
        fpr, tpr, _ = roc_curve(y, scores)
        auc_v = roc_auc_score(y, scores)
        ax1.plot(fpr, tpr, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} ({auc_v:.3f})")

    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.02)
    ax1.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax1.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("(a) Zero-Shot Arch ROC (N=45)", pad=7)
    ax1.legend(loc="lower right", fontsize=8.0, handlelength=1.6, borderpad=0.3, labelspacing=0.22)

    # Panel (b): Per-venue breakdown (N=110)
    by_v = exp4_all["by_venue"]
    vkeys = ["ISCA_2025", "ISCA_2026", "ASPLOS_2025", "ASPLOS_2026", "MICRO_2025", "HPCA_2026"]
    vlbls = ["ISCA\n'25", "ISCA\n'26", "ASPLOS\n'25", "ASPLOS\n'26", "MICRO\n'25", "HPCA\n'26"]
    p_aucs = [by_v[vk]["p_accept_auroc"] for vk in vkeys]
    n_aucs = [by_v[vk]["naive_score_auroc"] for vk in vkeys]

    x2 = np.arange(len(vkeys))
    w2 = 0.37
    bp = ax2.bar(x2 - w2 / 2, p_aucs, width=w2, color=NAVY, alpha=0.92, edgecolor="white", label="P-Accept (Zero-Shot)")
    bn = ax2.bar(x2 + w2 / 2, n_aucs, width=w2, color=LIGHT_SLATE, edgecolor=SLATE, linewidth=0.8, label="Naive Rubric Score")
    ax2.axhline(0.5, color=CRIMSON, linestyle="--", linewidth=1.1, zorder=1)
    for b_p, b_n in zip(bp, bn):
        ax2.text(b_p.get_x() + b_p.get_width() / 2 - 0.02, b_p.get_height() + 0.018, f"{b_p.get_height():.2f}", ha="center", va="bottom", fontsize=7.7, fontweight="bold", color=DARK_NAVY)
        ax2.text(b_n.get_x() + b_n.get_width() / 2 + 0.02, b_n.get_height() + 0.018, f"{b_n.get_height():.2f}", ha="center", va="bottom", fontsize=7.5, color="#475569")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(vlbls, fontsize=9.0)
    ax2.set_ylim(0.0, 1.08)
    ax2.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax2.set_ylabel("AUROC (Best vs. Regular)")
    ax2.xaxis.grid(False)
    ax2.set_title("(b) Per-Venue Breakdown (N=110)", pad=7)
    ax2.legend(loc="upper left", fontsize=8.3, handlelength=1.3, borderpad=0.3)

    fig.subplots_adjust(left=0.085, right=0.985, top=0.89, bottom=0.18)
    save_fig(fig, "paper_fig7_arch_zeroshot_detail")


def main() -> None:
    setup_style()
    print("Generating high-legibility technical report figures in figures/paper/ ...")
    plot_fig1_naive_failures()
    plot_fig2_architecture()
    plot_fig3_iclr_calibration()
    plot_fig4_intermodel_alignment()
    plot_fig5_ablations()
    plot_fig6_v25_unfiltered_and_arch()
    plot_fig7_arch_zeroshot_detail()
    print("All 7 paper figures generated successfully.")


if __name__ == "__main__":
    main()

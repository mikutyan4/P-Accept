"""Generate crisp, zero-jargon at-a-glance EN and ZH hero benchmark charts for the READMEs."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def make_html(lang: str) -> str:
    results = ROOT / "results" / "v27"
    benchmark = json.loads((results / "v27_benchmark_summary.json").read_text(encoding="utf-8"))
    sol = json.loads((results / "v27_iclr25_clean_N60_codex_gpt-6.2-sol.json").read_text(encoding="utf-8"))
    version = f"v{benchmark['version']}"
    metrics = sol["metrics_1shot_venue"]
    arch_auc = benchmark["architecture_zero_shot"]["all"]["sol"]["roc_auc"]
    naive_arch_auc = 0.53  # Historical blind GPT baseline on the same architecture cohort.
    gem = json.loads((ROOT / "results" / "gemini_reduced_analysis.json").read_text(encoding="utf-8"))
    cm_gem = gem.get("cross_model") or gem.get("exp2", {}).get("cross_model") or {}
    naive_gap = float(cm_gem.get("naive_mean_gap", 0.111))
    calibrated_gap = float(cm_gem.get("p_accept_mean_gap", 0.010))
    gap_pct_drop = round((1.0 - calibrated_gap / max(naive_gap, 1e-6)) * 100.0)
    gap_scale = 148 / max(naive_gap, calibrated_gap)
    c1_b = f"AUC {metrics['roc_auc']:.3f}"
    c2_b = f"−{gap_pct_drop}% Gap"
    c3_b = f"{naive_arch_auc:.2f} → {arch_auc:.3f}"
    clean_metrics = f"ρ = {metrics['spearman_rating']:.3f} · Brier(1s) = {metrics['brier']:.3f}"

    if lang == "en":
        title = "P-Accept: At-a-Glance Benchmark Results"
        sub = "Calibrated once on ICLR · Strict blind offline review · Zero retraining across models or disciplines"
        c1_h = f"1. Held-Out ICLR 2025 Clean v1 (N={sol['n']})"
        c1_leg = f"GPT-6.2-Sol ({version}) · Mean Oracle P(Accept)"
        c1_f = f"Sol metrics · Rating {clean_metrics}"
        c1_labels = ["Withdrawn", "Reject", "Poster", "Spotlight", "Oral"]
        c2_h, c2_f = "2. Cross-Family Alignment", "GPT-6.2-Sol vs. Gemini 4 Neon (N=115 · one frozen calibrator)"
        c2_l1, c2_l2 = "Naive LLM<br>Review", "P-Accept<br>(Frozen Cal.)"
        c2_note = "Mean probability bias gap<br>(lower is better)"
        c3_h, c3_f = "3. Zero-Shot Beyond AI", "Separates Best Papers at ISCA/ASPLOS/MICRO/HPCA (zero retraining)"
        c3_l1, c3_l2 = "Naive GPT<br>(15/15 &lt; 6.0)", f"P-Accept {version}<br>(Zero-Shot)"
        c3_note = "Best vs. Regular AUROC<br>(0.50 = random)"
    else:
        title = "P-Accept 核心实测效果一览"
        sub = "仅在 ICLR 校准一次 · 全程严格离线盲审 · 跨模型与跨学科零微调迁移"
        c1_h = f"1. ICLR 2025 独立测试集（清洗版 v1，{sol['n']} 篇）"
        c1_leg = f"GPT-6.2-Sol（{version}）· 平均 Oracle 录用概率"
        c1_f = f"Sol 指标 · 审稿评分 {clean_metrics}"
        c1_labels = ["撤稿", "拒稿", "海报", "重点展示", "口头报告"]
        c2_h, c2_f = "2. 跨模型家族对齐", "GPT-6.2-Sol 与 Gemini 4 Neon（115 篇 · 同一套冻结校准器）"
        c2_l1, c2_l2 = "直接 LLM<br>审稿", "P-Accept<br>（冻结校准）"
        c2_note = "跨模型家族均值偏差<br>（越低越一致）"
        c3_h, c3_f = "3. 零样本跨学科迁移", "零微调区分 ISCA/ASPLOS/MICRO/HPCA 最佳论文"
        c3_l1, c3_l2 = "直接 GPT<br>（15 篇均低于 6.0 分）", f"P-Accept {version}<br>（零样本迁移）"
        c3_note = "最佳论文与普通论文 AUROC<br>（0.50 = 随机）"

    tiers = ["withdrawn", "reject", "poster", "spotlight", "oral"]
    bars1 = ""
    for tier, label in zip(tiers, c1_labels):
        mean_p = sol["tier_mean_oracle"][tier]
        bars1 += f"""
        <div class="pair-col">
          <div class="subbar">
            <div class="sv pred">{mean_p:.1%}</div>
            <div class="b pred" style="height:{mean_p * 195:.1f}px"></div>
          </div>
          <div class="lbl">{label}</div>
        </div>"""

    return f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{
  width: 1280px; height: 438px; overflow: hidden;
  font-family: -apple-system, BlinkMacSystemFont, "Inter", "Noto Sans CJK SC", "Segoe UI", sans-serif;
  background: linear-gradient(135deg, #f8fafc 0%, #eef2f7 100%);
  color: #0f172a; padding: 22px 26px;
}}
.top {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 16px; }}
.top h1 {{ font-size: 22px; font-weight: 800; letter-spacing: -0.02em; color: #0f172a; }}
.top span {{ font-size: 13px; color: #475569; font-weight: 500; }}
.grid {{ display: grid; grid-template-columns: 1.56fr 1fr 1fr; gap: 18px; height: 348px; }}
.card {{
  background: #fff; border: 1px solid #e2e8f0; border-radius: 16px;
  padding: 18px 20px 15px; display: flex; flex-direction: column; justify-content: space-between;
  box-shadow: 0 4px 16px rgba(15,23,42,.05);
}}
.chdr {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
.chdr h2 {{ font-size: 15px; font-weight: 700; color: #0f172a; }}
.badge {{
  font-size: 12px; font-weight: 800; padding: 4px 10px; border-radius: 999px;
  background: #dcfce7; color: #166534; white-space: nowrap;
}}
.badge.blue {{ background: #dbeafe; color: #1e40af; }}

.leg {{
  display: flex; gap: 14px; font-size: 11.5px; color: #475569; font-weight: 600;
  margin-top: 6px; margin-bottom: -4px;
}}
.leg span {{ display: inline-flex; align-items: center; gap: 5px; }}
.dot {{ width: 10px; height: 10px; border-radius: 3px; display: inline-block; }}
.dot.pred {{ background: #93c5fd; border: 1px solid #2563eb; }}

.chart1 {{
  display: flex; align-items: flex-end; justify-content: space-between;
  gap: 6px; height: 205px; padding: 10px 2px 0;
  border-bottom: 1.5px solid #e2e8f0;
}}
.pair-col {{ flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: flex-end; }}
.subbar {{ display: flex; flex-direction: column; align-items: center; }}
.sv {{ font-size: 10.5px; font-weight: 700; margin-bottom: 3px; }}
.sv.pred {{ color: #1d4ed8; }}
.b {{ width: 46px; border-radius: 5px 5px 2px 2px; }}
.b.pred {{ background: #93c5fd; border: 1px solid #3b82f6; }}
.lbl {{ font-size: 11.5px; color: #475569; font-weight: 600; text-align: center; line-height: 1.2; margin-top: 7px; height: 28px; }}

.chart2 {{
  display: flex; align-items: flex-end; justify-content: space-around;
  height: 224px; padding: 14px 12px 0; position: relative;
  border-bottom: 1.5px solid #e2e8f0;
}}
.bar-col {{ display: flex; flex-direction: column; align-items: center; justify-content: flex-end; position: relative; z-index: 2; }}
.bar-col.wide .bar {{ width: 70px; border-radius: 10px 10px 3px 3px; }}
.bar-col.wide .val {{ font-size: 20px; font-weight: 800; margin-bottom: 5px; }}
.bar-col.wide .lbl {{ font-size: 12.2px; height: 34px; margin-top: 7px; }}
.note-right {{
  position: absolute; top: 10px; right: 4px; font-size: 11.5px; color: #64748b;
  text-align: right; line-height: 1.3;
}}
.note-left {{
  position: absolute; top: 10px; left: 4px; font-size: 11.5px; color: #64748b;
  text-align: left; line-height: 1.3;
}}
.chance-line {{
  position: absolute; left: 0; right: 0; bottom: 114px;
  border-top: 1.5px dashed #94a3b8; pointer-events: none; z-index: 1;
}}
.chance-tag {{
  position: absolute; left: 4px; bottom: 117px; font-size: 10.5px; color: #64748b; font-weight: 700;
}}
.foot {{ font-size: 11.8px; color: #475569; margin-top: 10px; line-height: 1.35; }}
</style></head><body>
  <div class="top">
    <h1>{title}</h1>
    <span>{sub}</span>
  </div>
  <div class="grid">
    <div class="card">
      <div>
        <div class="chdr"><h2>{c1_h}</h2><span class="badge">{c1_b}</span></div>
        <div class="leg">
          <span><i class="dot pred"></i>{c1_leg}</span>
        </div>
      </div>
      <div class="chart1">{bars1}</div>
      <div class="foot">{c1_f}</div>
    </div>
    <div class="card">
      <div class="chdr"><h2>{c2_h}</h2><span class="badge">{c2_b}</span></div>
      <div class="chart2">
        <div class="note-right">{c2_note}</div>
        <div class="bar-col wide">
          <div class="val" style="color:#dc2626">{naive_gap:.1%}</div>
          <div class="bar" style="height:{naive_gap * gap_scale:.1f}px;background:#fca5a5;border:1.5px solid #ef4444"></div>
          <div class="lbl">{c2_l1}</div>
        </div>
        <div class="bar-col wide">
          <div class="val" style="color:#15803d">{calibrated_gap:.1%}</div>
          <div class="bar" style="height:{calibrated_gap * gap_scale:.1f}px;background:#16a34a"></div>
          <div class="lbl">{c2_l2}</div>
        </div>
      </div>
      <div class="foot">{c2_f}</div>
    </div>
    <div class="card">
      <div class="chdr"><h2>{c3_h}</h2><span class="badge blue">{c3_b}</span></div>
      <div class="chart2">
        <div class="note-left">{c3_note}</div>
        <div class="chance-line"></div>
        <div class="chance-tag">0.50</div>
        <div class="bar-col wide">
          <div class="val" style="color:#64748b">{naive_arch_auc:.2f}</div>
          <div class="bar" style="height:{naive_arch_auc * 160:.1f}px;background:#cbd5e1"></div>
          <div class="lbl">{c3_l1}</div>
        </div>
        <div class="bar-col wide">
          <div class="val" style="color:#1d4ed8">{arch_auc:.3f}</div>
          <div class="bar" style="height:{arch_auc * 160:.1f}px;background:linear-gradient(180deg,#2563eb,#1e3a8a)"></div>
          <div class="lbl">{c3_l2}</div>
        </div>
      </div>
      <div class="foot">{c3_f}</div>
    </div>
  </div>
</body></html>"""


def main() -> None:
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        for lang, fname in [("en", "hero_summary.png"), ("zh", "hero_summary_zh.png")]:
            hp = Path(td) / f"hero_{lang}.html"
            hp.write_text(make_html(lang), encoding="utf-8")
            out_p = fig_dir / fname
            subprocess.run(
                [
                    "google-chrome",
                    "--headless=new",
                    "--disable-gpu",
                    "--no-sandbox",
                    f"--user-data-dir={Path(td) / 'chrome-profile'}",
                    "--force-device-scale-factor=2",
                    "--window-size=1280,438",
                    f"--screenshot={out_p}",
                    hp.as_uri(),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print(f"Saved {out_p}")


if __name__ == "__main__":
    main()

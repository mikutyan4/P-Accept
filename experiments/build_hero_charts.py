"""Generate crisp, zero-jargon at-a-glance EN and ZH hero benchmark charts for the READMEs."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def make_html(lang: str) -> str:
    if lang == "en":
        title = "P-Accept: At-a-Glance Benchmark Results"
        sub = "Calibrated once on ICLR · Strict blind offline review · Zero retraining across models or disciplines"
        c1_h, c1_b = "1. Predicted vs. Actual ICLR Accept", "Top 10% → 80%"
        c1_f = "400 ICLR papers (5-fold OOF): predicted P(Accept) closely matches actual human accept rate (ECE 0.063)"
        c1_leg_p, c1_leg_a = "Predicted P(Accept)", "Actual ICLR Accept"
        c1_labels = ["Bot<br>10%", "10–<br>25%", "25–<br>50%", "50–<br>75%", "75–<br>90%", "Top<br>10%"]
        c2_h, c2_b, c2_f = "2. Removes Model Bias", "−91% Gap", "GPT-6.2 vs. Gemini 4 gap collapses · 0% 'my paper' bias"
        c2_l1, c2_l2 = "Naive LLM<br>Review", "P-Accept"
        c2_note = "Mean probability gap<br>(lower is better)"
        c3_h, c3_b, c3_f = "3. Zero-Shot Beyond AI", "0.53 → 0.80", "Separates Best Papers at ISCA/ASPLOS/MICRO/HPCA (zero retraining)"
        c3_l1, c3_l2 = "Naive GPT<br>(15/15 < 6.0)", "P-Accept<br>(Zero-Shot)"
        c3_note = "Best vs. Regular AUROC<br>(0.50 = random)"
    else:
        title = "P-Accept 核心实测效果一览"
        sub = "仅在 ICLR 校准一次 · 全程严格离线盲审 · 跨模型与跨学科零微调迁移"
        c1_h, c1_b = "1. 预测概率 vs 真实 ICLR 录用率", "前 10% → 80% 录用"
        c1_f = "400 篇 ICLR 论文 5 折交叉验证：预测概率与真实人类录用率高度吻合（ECE 0.063）"
        c1_leg_p, c1_leg_a = "P-Accept 预测", "真实 ICLR 录用率"
        c1_labels = ["后<br>10%", "10–<br>25%", "25–<br>50%", "50–<br>75%", "75–<br>90%", "前<br>10%"]
        c2_h, c2_b, c2_f = "2. 消除跨模型打分偏差", "偏差 −91%", "GPT-6.2 与 Gemini 4 尺度对齐 · 彻底消除“我的论文”偏置"
        c2_l1, c2_l2 = "直接 LLM<br>审稿", "P-Accept"
        c2_note = "跨模型平均概率差<br>（越低越一致）"
        c3_h, c3_b, c3_f = "3. 零样本跨学科迁移", "0.53 → 0.80", "零微调区分 ISCA/ASPLOS/MICRO/HPCA 最佳论文"
        c3_l1, c3_l2 = "直接 GPT<br>(15/15 拒稿)", "P-Accept<br>(零样本迁移)"
        c3_note = "最佳 vs 普通论文 AUROC<br>（0.50 = 随机）"

    # True 5-fold OOF ICLR 2023 (N=400) predicted vs. actual acceptance rates across 6 quantile buckets
    c1_pred = [15.0, 20.9, 30.1, 45.8, 62.2, 79.5]
    c1_act = [20.0, 21.7, 25.0, 50.0, 58.3, 80.0]

    bars1 = ""
    for lbl, vp, va in zip(c1_labels, c1_pred, c1_act):
        hp = int(vp / 90.0 * 142)
        ha = int(va / 90.0 * 142)
        bars1 += f"""
        <div class="pair-col">
          <div class="pair-bars">
            <div class="subbar">
              <div class="sv pred">{vp:.0f}%</div>
              <div class="b pred" style="height:{hp}px"></div>
            </div>
            <div class="subbar">
              <div class="sv act">{va:.0f}%</div>
              <div class="b act" style="height:{ha}px"></div>
            </div>
          </div>
          <div class="lbl">{lbl}</div>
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
.dot.act {{ background: #15803d; }}

.chart1 {{
  display: flex; align-items: flex-end; justify-content: space-between;
  gap: 6px; height: 205px; padding: 10px 2px 0;
  border-bottom: 1.5px solid #e2e8f0;
}}
.pair-col {{ flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: flex-end; }}
.pair-bars {{ display: flex; align-items: flex-end; gap: 3px; }}
.subbar {{ display: flex; flex-direction: column; align-items: center; }}
.sv {{ font-size: 10.5px; font-weight: 700; margin-bottom: 3px; }}
.sv.pred {{ color: #1d4ed8; }}
.sv.act {{ color: #15803d; }}
.b {{ width: 23px; border-radius: 5px 5px 2px 2px; }}
.b.pred {{ background: #93c5fd; border: 1px solid #3b82f6; }}
.b.act {{ background: #16a34a; }}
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
          <span><i class="dot pred"></i>{c1_leg_p}</span>
          <span><i class="dot act"></i>{c1_leg_a}</span>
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
          <div class="val" style="color:#dc2626">11.1%</div>
          <div class="bar" style="height:138px;background:#fca5a5;border:1.5px solid #ef4444"></div>
          <div class="lbl">{c2_l1}</div>
        </div>
        <div class="bar-col wide">
          <div class="val" style="color:#15803d">1.0%</div>
          <div class="bar" style="height:16px;background:#16a34a"></div>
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
          <div class="val" style="color:#64748b">0.53</div>
          <div class="bar" style="height:80px;background:#cbd5e1"></div>
          <div class="lbl">{c3_l1}</div>
        </div>
        <div class="bar-col wide">
          <div class="val" style="color:#1d4ed8">0.80</div>
          <div class="bar" style="height:142px;background:linear-gradient(180deg,#2563eb,#1e3a8a)"></div>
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

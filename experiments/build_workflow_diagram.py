"""Generate crisp, intuitive EN and ZH workflow architecture diagrams for the READMEs."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def make_html(lang: str) -> str:
    if lang == "en":
        title = "How P-Accept Works"
        sub = "Instead of asking an LLM to guess a 1–10 score, P-Accept benchmarks your draft blind against ~10 real accepted peers."
        zone_online = "ONLINE PREPARATION (AUTO)"
        zone_offline = "STRICTLY OFFLINE · ZERO WEB ACCESS · ZERO IDENTITY LEAKS"

        s1_num, s1_tag, s1_title = "STEP 1", "Auto-Fetch", "Gather Reference Peers"
        s1_draft = "Your Draft"
        s1_peers = "~10 Accepted Peers (Year − 1)"
        s1_src1 = "OpenAlex / arXiv"
        s1_src2 = "or Local Folder"
        s1_foot = "Auto-fetches open-access PDFs for ICLR, NeurIPS, CVPR, ISCA, CHI, or <b>any venue</b>."

        s2_num, s2_tag, s2_title = "STEP 2", "Blind & Seal", "Strip Identity & Shuffle"
        s2_strip = ["Authors", "Venue / Year", "Awards", "URLs / Margins"]
        s2_pool_lbl = "Anonymous Shuffled Pool"
        s2_q = "Reviewer cannot tell which paper is yours"
        s2_foot = "Automated leakage audit blocks any cue before the model ever sees the pool."

        s3_num, s3_tag, s3_title = "STEP 3", "Offline Judge", "Comparative Blind Review"
        s3_m1_t = "Full Text + Masked Figures"
        s3_m1_s = "3× random-order listwise ranking"
        s3_m2_t = "Advocate vs. Skeptic Duels"
        s3_m2_s = "Head-to-head vs. #2, #5, #8 peers"
        s3_foot = "Relative ranking cancels LLM harshness bias (−91% cross-model gap)."

        s4_num, s4_tag, s4_title = "STEP 4", "Calibrate", "Venue-Anchored Verdict"
        s4_prior = "Venue accept rate πᵥ + committee noise"
        s4_p_lbl = "P(Accept)"
        s4_tiers = ["Rej", "B-Rej", "B-Acc", "Acc", "Strong"]
        s4_foot = "Outputs <b>5-tier Positioning</b>, <b>P(Accept) [90% CI]</b> &amp; priority revisions."

        bottom_note = (
            "<b>Why it transfers to any venue:</b> Peer-relative percentile is domain-agnostic; "
            "only the target venue's historical acceptance rate (πᵥ) is needed—no rejected papers required."
        )
    else:
        title = "P-Accept 全自动盲审工作流"
        sub = "不靠大模型孤立“拍脑袋打分”，而是将你的手稿与目标会议前一年约 10 篇真实录用论文匿名同台对比。"
        zone_online = "联网准备阶段（全自动）"
        zone_offline = "严格离线盲审区 · 零联网 · 零身份泄漏"

        s1_num, s1_tag, s1_title = "STEP 1", "自动拉取", "构建往年同行参考池"
        s1_draft = "你的待投草稿"
        s1_peers = "前一年 ~10 篇真实录用论文"
        s1_src1 = "OpenAlex / arXiv"
        s1_src2 = "或本地文件夹"
        s1_foot = "自动拉取 ICLR、NeurIPS、CVPR、ISCA、CHI 等<b>几乎任意会议</b>开放 PDF。"

        s2_num, s2_tag, s2_title = "STEP 2", "严格脱敏", "剥离身份并随机洗牌"
        s2_strip = ["作者/单位", "会议/年份", "奖项标签", "链接/页眉页脚"]
        s2_pool_lbl = "完全匿名的混合评审池"
        s2_q = "评审模型无法分辨哪一篇是你的论文"
        s2_foot = "自动化泄漏审计拦截所有身份线索，彻底杜绝讨好或偏见。"

        s3_num, s3_tag, s3_title = "STEP 3", "离线盲审", "多轮排序 + 对抗裁决"
        s3_m1_t = "全文 + 脱敏图表审计"
        s3_m1_s = "3 轮随机顺序列表盲排"
        s3_m2_t = "正反辩护两两对抗"
        s3_m2_s = "与第 #2 / #5 / #8 锚点同行正面交锋"
        s3_foot = "相对比较自动抵消不同模型严苛尺度（跨模型偏差 −91%）。"

        s4_num, s4_tag, s4_title = "STEP 4", "概率校准", "输出会议锚定结论"
        s4_prior = "融合目标会议历史录用率 πᵥ 与评审噪声"
        s4_p_lbl = "录用概率"
        s4_tiers = ["拒稿", "边缘拒", "边缘录", "录用", "强录"]
        s4_foot = "输出 <b>5 档直观定位</b>、<b>P(Accept) [90% CI]</b> 与最优先修改建议。"

        bottom_note = (
            "<b>为什么能零微调迁移至任意会议或期刊？</b> 相对同行百分位天然跨学科通用；"
            "仅需目标会议的历史录用率 (πᵥ) 即可完成校准——无需收集闭源会议的拒稿论文。"
        )

    strip_pills = "".join(
        f'<span class="strip-pill"><i>✕</i>{item}</span>' for item in s2_strip
    )

    tier_colors = ["#dc2626", "#f59e0b", "#64748b", "#2563eb", "#16a34a"]
    tier_html = ""
    for idx, (tlbl, col) in enumerate(zip(s4_tiers, tier_colors)):
        active = " active" if idx == 4 else ""
        tier_html += f'<div class="tseg{active}" style="--c:{col}"><span>{tlbl}</span></div>'

    arrow_svg = """<svg class="flow-arrow" width="24" height="24" viewBox="0 0 24 24" fill="none">
      <path d="M5 12H19M19 12L13 6M19 12L13 18" stroke="#94a3b8" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>"""

    return f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{
  width: 1280px; height: 500px; overflow: hidden;
  font-family: -apple-system, BlinkMacSystemFont, "Inter", "Noto Sans CJK SC", "Segoe UI", sans-serif;
  background: linear-gradient(135deg, #f8fafc 0%, #eef2f7 100%);
  color: #0f172a; padding: 22px 26px 18px;
  display: flex; flex-direction: column; justify-content: space-between;
}}

.header {{ display: flex; justify-content: space-between; align-items: baseline; gap: 16px; }}
.header h1 {{ font-size: 22px; font-weight: 800; letter-spacing: -0.02em; color: #0f172a; }}
.header p {{ font-size: 13px; color: #475569; font-weight: 500; }}

/* Zone bars showing Online vs Strictly Offline boundary */
.zones {{
  display: grid;
  grid-template-columns: 1fr 24px 1fr 24px 1fr 24px 1fr;
  align-items: center;
  margin-top: 10px; margin-bottom: 8px;
}}
.zone-pill {{
  display: inline-flex; align-items: center; justify-content: center; gap: 6px;
  font-size: 10.5px; font-weight: 800; letter-spacing: 0.05em;
  padding: 5px 12px; border-radius: 999px;
}}
.zone-online {{
  grid-column: 1 / 2;
  background: #dbeafe; color: #1d4ed8; border: 1px solid #bfdbfe;
}}
.zone-offline {{
  grid-column: 3 / 8;
  background: #dcfce7; color: #166534; border: 1px solid #bbf7d0;
}}

/* Main 4-stage pipeline row */
.pipeline {{
  display: grid;
  grid-template-columns: 1fr 24px 1fr 24px 1fr 24px 1fr;
  align-items: stretch;
  height: 332px;
}}

.arrow-col {{
  display: flex; align-items: center; justify-content: center;
}}
.arrow-col.boundary {{
  position: relative;
}}
.arrow-col.boundary::before {{
  content: "";
  position: absolute; top: -6px; bottom: -6px; left: 50%;
  border-left: 2px dashed #94a3b8;
  opacity: 0.65;
}}
.arrow-col.boundary .flow-arrow {{
  background: #eef2f7; border-radius: 50%; padding: 2px; z-index: 2;
}}

.card {{
  background: #ffffff; border: 1px solid #e2e8f0; border-radius: 16px;
  padding: 15px 16px 13px;
  display: flex; flex-direction: column; justify-content: space-between;
  box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
  position: relative; overflow: hidden;
}}
.card::before {{
  content: ""; position: absolute; top: 0; left: 0; right: 0; height: 4px;
  background: var(--accent);
}}

.c-top {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; }}
.step-num {{
  font-size: 10.5px; font-weight: 800; letter-spacing: 0.06em; color: var(--accent);
}}
.step-tag {{
  font-size: 10.5px; font-weight: 700; padding: 2px 8px; border-radius: 999px;
  background: var(--tint); color: var(--accent);
}}
.c-title {{
  font-size: 15.5px; font-weight: 800; color: #0f172a; margin-bottom: 10px;
  letter-spacing: -0.01em;
}}

.viz {{
  flex: 1; display: flex; flex-direction: column; justify-content: center; gap: 8px;
  background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 11px;
  padding: 11px 11px;
}}

.c-foot {{
  font-size: 11.4px; color: #475569; line-height: 1.38; margin-top: 9px;
}}
.c-foot b {{ color: #0f172a; font-weight: 700; }}

/* Step 1 visual */
.doc-row {{ display: flex; align-items: center; gap: 8px; }}
.doc-box {{
  display: flex; align-items: center; gap: 7px;
  padding: 10px 11px; border-radius: 9px; font-size: 12px; font-weight: 700;
}}
.doc-box.draft {{
  background: #eff6ff; border: 1.5px solid #3b82f6; color: #1e40af;
}}
.doc-box.peers {{
  background: #ffffff; border: 1.5px solid #cbd5e1; color: #334155;
}}
.plus-sign {{
  text-align: center; font-size: 12px; font-weight: 800; color: #64748b; line-height: 1;
}}
.src-chips {{ display: flex; gap: 6px; justify-content: center; margin-top: 2px; }}
.chip {{
  font-size: 10.2px; font-weight: 700; padding: 3px 8px; border-radius: 6px;
  background: #e0f2fe; color: #0369a1;
}}
.chip.alt {{ background: #f1f5f9; color: #475569; }}

/* Step 2 visual */
.strip-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }}
.strip-pill {{
  font-size: 10.5px; font-weight: 700; padding: 4px 7px; border-radius: 6px;
  background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca;
  display: inline-flex; align-items: center; justify-content: center; gap: 4px;
  white-space: nowrap;
}}
.strip-pill i {{ font-style: normal; font-weight: 900; }}
.pool-box {{
  background: #ffffff; border: 1px dashed #94a3b8; border-radius: 8px;
  padding: 7px 8px; text-align: center;
}}
.pool-lbl {{ font-size: 10.2px; font-weight: 700; color: #64748b; margin-bottom: 5px; }}
.slots {{ display: flex; justify-content: center; gap: 4px; margin-bottom: 5px; }}
.slot {{
  font-size: 10px; font-weight: 800; padding: 3px 6px; border-radius: 5px;
  background: #f1f5f9; color: #334155; border: 1px solid #cbd5e1;
}}
.slot.mystery {{
  background: #ede9fe; color: #6d28d9; border-color: #c4b5fd;
}}
.pool-q {{ font-size: 10.2px; font-weight: 600; color: #6d28d9; }}

/* Step 3 visual */
.judge-block {{
  background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px;
  padding: 8px 10px; display: flex; align-items: center; gap: 9px;
}}
.j-icon {{
  width: 30px; height: 30px; border-radius: 8px; flex-shrink: 0;
  display: flex; align-items: center; justify-content: center;
  font-size: 13px; font-weight: 800;
}}
.j-icon.blue {{ background: #dbeafe; color: #1d4ed8; }}
.j-icon.teal {{ background: #ccfbf1; color: #0f766e; }}
.j-txt b {{ display: block; font-size: 11.8px; font-weight: 800; color: #0f172a; }}
.j-txt span {{ font-size: 10.6px; color: #475569; }}

/* Step 4 visual */
.prior-bar {{
  font-size: 10.4px; font-weight: 700; color: #0f766e;
  background: #f0fdfa; border: 1px solid #99f6e4; border-radius: 7px;
  padding: 5px 8px; text-align: center;
}}
.score-preview {{
  background: #ffffff; border: 1px solid #e2e8f0; border-radius: 9px;
  padding: 8px 10px; text-align: center;
}}
.sp-top {{ display: flex; justify-content: space-between; align-items: baseline; gap: 6px; margin-bottom: 8px; }}
.sp-lbl {{ font-size: 10.5px; font-weight: 700; color: #475569; white-space: nowrap; }}
.sp-num {{ white-space: nowrap; }}
.sp-val {{ font-size: 16.5px; font-weight: 900; color: #15803d; }}
.sp-ci {{ font-size: 10px; font-weight: 700; color: #64748b; }}
.tiers {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 3px; }}
.tseg {{
  font-size: 9.2px; font-weight: 800; padding: 4px 2px; border-radius: 5px;
  background: #f1f5f9; color: #64748b; text-align: center; border: 1px solid #e2e8f0;
}}
.tseg.active {{
  background: #16a34a; color: #ffffff; border-color: #15803d;
  box-shadow: 0 2px 6px rgba(22, 163, 74, 0.35);
}}

/* Footer rationale banner */
.footer-bar {{
  margin-top: 10px;
  background: #ffffff; border: 1px solid #cbd5e1; border-radius: 11px;
  padding: 9px 16px;
  font-size: 12.2px; color: #334155;
  display: flex; align-items: center; gap: 10px;
}}
.footer-bar b {{ color: #0f172a; }}
.bulb {{
  width: 22px; height: 22px; border-radius: 50%; flex-shrink: 0;
  background: #dbeafe; color: #1d4ed8;
  display: inline-flex; align-items: center; justify-content: center;
  font-size: 12px; font-weight: 900;
}}
</style></head><body>

  <div class="header">
    <h1>{title}</h1>
    <p>{sub}</p>
  </div>

  <div class="zones">
    <div class="zone-pill zone-online">
      <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="12" cy="12" r="10"/><path d="M2 12h20M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/></svg>
      {zone_online}
    </div>
    <div class="zone-pill zone-offline">
      <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg>
      {zone_offline}
    </div>
  </div>

  <div class="pipeline">
    <!-- STEP 1 -->
    <div class="card" style="--accent:#2563eb; --tint:#dbeafe;">
      <div>
        <div class="c-top"><span class="step-num">{s1_num}</span><span class="step-tag">{s1_tag}</span></div>
        <div class="c-title">{s1_title}</div>
      </div>
      <div class="viz">
        <div class="doc-box draft">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>
          {s1_draft}
        </div>
        <div class="plus-sign">+</div>
        <div class="doc-box peers">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/></svg>
          {s1_peers}
        </div>
        <div class="src-chips">
          <span class="chip">{s1_src1}</span>
          <span class="chip alt">{s1_src2}</span>
        </div>
      </div>
      <div class="c-foot">{s1_foot}</div>
    </div>

    <div class="arrow-col boundary">{arrow_svg}</div>

    <!-- STEP 2 -->
    <div class="card" style="--accent:#7c3aed; --tint:#ede9fe;">
      <div>
        <div class="c-top"><span class="step-num">{s2_num}</span><span class="step-tag">{s2_tag}</span></div>
        <div class="c-title">{s2_title}</div>
      </div>
      <div class="viz">
        <div class="strip-grid">{strip_pills}</div>
        <div class="pool-box">
          <div class="pool-lbl">{s2_pool_lbl}</div>
          <div class="slots">
            <span class="slot">#01</span>
            <span class="slot">#02</span>
            <span class="slot mystery">#07?</span>
            <span class="slot">···</span>
            <span class="slot">#11</span>
          </div>
          <div class="pool-q">{s2_q}</div>
        </div>
      </div>
      <div class="c-foot">{s2_foot}</div>
    </div>

    <div class="arrow-col">{arrow_svg}</div>

    <!-- STEP 3 -->
    <div class="card" style="--accent:#0d9488; --tint:#ccfbf1;">
      <div>
        <div class="c-top"><span class="step-num">{s3_num}</span><span class="step-tag">{s3_tag}</span></div>
        <div class="c-title">{s3_title}</div>
      </div>
      <div class="viz">
        <div class="judge-block">
          <div class="j-icon blue">3×</div>
          <div class="j-txt">
            <b>{s3_m1_t}</b>
            <span>{s3_m1_s}</span>
          </div>
        </div>
        <div class="judge-block">
          <div class="j-icon teal">VS</div>
          <div class="j-txt">
            <b>{s3_m2_t}</b>
            <span>{s3_m2_s}</span>
          </div>
        </div>
      </div>
      <div class="c-foot">{s3_foot}</div>
    </div>

    <div class="arrow-col">{arrow_svg}</div>

    <!-- STEP 4 -->
    <div class="card" style="--accent:#16a34a; --tint:#dcfce7;">
      <div>
        <div class="c-top"><span class="step-num">{s4_num}</span><span class="step-tag">{s4_tag}</span></div>
        <div class="c-title">{s4_title}</div>
      </div>
      <div class="viz">
        <div class="prior-bar">{s4_prior}</div>
        <div class="score-preview">
          <div class="sp-top">
            <span class="sp-lbl">{s4_p_lbl}</span>
            <span class="sp-num"><span class="sp-val">71.7%</span> <span class="sp-ci">[58–83%]</span></span>
          </div>
          <div class="tiers">{tier_html}</div>
        </div>
      </div>
      <div class="c-foot">{s4_foot}</div>
    </div>
  </div>

  <div class="footer-bar">
    <span class="bulb">i</span>
    <span>{bottom_note}</span>
  </div>

</body></html>"""


def main() -> None:
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        for lang, fname in [("en", "workflow_overview.png"), ("zh", "workflow_overview_zh.png")]:
            hp = Path(td) / f"workflow_{lang}.html"
            hp.write_text(make_html(lang), encoding="utf-8")
            out_p = fig_dir / fname
            subprocess.run(
                [
                    "google-chrome",
                    "--headless=new",
                    "--disable-gpu",
                    "--no-sandbox",
                    "--force-device-scale-factor=2",
                    "--window-size=1280,500",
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

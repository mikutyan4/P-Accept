"""Generate clean, publication-grade academic vector workflow diagrams (EN & ZH) for the READMEs."""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _mini_paper(
    x: float,
    y: float,
    w: float = 46,
    h: float = 58,
    *,
    stroke: str = "#334155",
    fill: str = "#ffffff",
    accent: str = "#cbd5e1",
    sw: float = 1.4,
    with_fig: bool = True,
) -> str:
    """Render a clean vector silhouette of an academic paper page."""
    lines = [
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="2.5" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>',
        # Title bar
        f'<rect x="{x+6:.1f}" y="{y+7:.1f}" width="{w-12:.1f}" height="3.2" rx="1" fill="{accent}"/>',
        f'<rect x="{x+10:.1f}" y="{y+12.5:.1f}" width="{w-20:.1f}" height="2.2" rx="1" fill="#cbd5e1"/>',
        # Body text lines
        f'<line x1="{x+6:.1f}" y1="{y+21:.1f}" x2="{x+w-6:.1f}" y2="{y+21:.1f}" stroke="#cbd5e1" stroke-width="1.6"/>',
        f'<line x1="{x+6:.1f}" y1="{y+26:.1f}" x2="{x+w-9:.1f}" y2="{y+26:.1f}" stroke="#cbd5e1" stroke-width="1.6"/>',
    ]
    if with_fig:
        # Tiny schematic figure box inside the page
        lines.append(
            f'<rect x="{x+6:.1f}" y="{y+31:.1f}" width="{w-12:.1f}" height="12" rx="1.5" '
            f'fill="#f1f5f9" stroke="#cbd5e1" stroke-width="0.9"/>'
        )
        lines.append(
            f'<polyline points="{x+9:.1f},{y+40:.1f} {x+16:.1f},{y+36:.1f} {x+23:.1f},{y+38:.1f} {x+w-9:.1f},{y+33:.1f}" '
            f'fill="none" stroke="{stroke}" stroke-width="1.1" opacity="0.55"/>'
        )
        lines.append(
            f'<line x1="{x+6:.1f}" y1="{y+48:.1f}" x2="{x+w-6:.1f}" y2="{y+48:.1f}" stroke="#cbd5e1" stroke-width="1.6"/>'
        )
        lines.append(
            f'<line x1="{x+6:.1f}" y1="{y+52.5:.1f}" x2="{x+w-14:.1f}" y2="{y+52.5:.1f}" stroke="#cbd5e1" stroke-width="1.6"/>'
        )
    else:
        for dy in (31, 36, 41, 46, 51):
            w_line = (w - 12) if dy != 51 else (w - 20)
            lines.append(
                f'<line x1="{x+6:.1f}" y1="{y+dy:.1f}" x2="{x+6+w_line:.1f}" y2="{y+dy:.1f}" stroke="#cbd5e1" stroke-width="1.5"/>'
            )
    return "\n".join(lines)


def _horizontal_brace(
    x0: float,
    x1: float,
    y_base: float,
    *,
    h: float = 7.5,
    rx: float = 10.0,
    direction: str = "up",
    stroke: str = "#334155",
    sw: float = 1.3,
) -> str:
    """Render a smooth academic horizontal curly brace (overbrace or underbrace)."""
    xm = (x0 + x1) / 2.0
    sgn = -1.0 if direction == "up" else 1.0
    y_spine = y_base + sgn * h
    y_tip = y_base + sgn * 2.0 * h
    k = 0.55
    d = (
        f"M {x0:.1f} {y_base:.1f} "
        f"C {x0:.1f} {y_base + sgn * k * h:.1f}, {x0 + (1 - k) * rx:.1f} {y_spine:.1f}, {x0 + rx:.1f} {y_spine:.1f} "
        f"L {xm - rx:.1f} {y_spine:.1f} "
        f"C {xm - (1 - k) * rx:.1f} {y_spine:.1f}, {xm:.1f} {y_tip - sgn * k * h:.1f}, {xm:.1f} {y_tip:.1f} "
        f"C {xm:.1f} {y_tip - sgn * k * h:.1f}, {xm + (1 - k) * rx:.1f} {y_spine:.1f}, {xm + rx:.1f} {y_spine:.1f} "
        f"L {x1 - rx:.1f} {y_spine:.1f} "
        f"C {x1 - (1 - k) * rx:.1f} {y_spine:.1f}, {x1:.1f} {y_base + sgn * k * h:.1f}, {x1:.1f} {y_base:.1f}"
    )
    return (
        f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{sw}" '
        f'stroke-linecap="round" stroke-linejoin="round"/>'
    )


def _logistic_path(
    x0: float,
    y0: float,
    w: float,
    h: float,
    *,
    shift: float = 0.0,
    slope: float = 1.15,
    n: int = 40,
) -> str:
    pts = []
    for i in range(n + 1):
        u = -3.4 + 6.8 * (i / n)
        p = 1.0 / (1.0 + math.exp(-(slope * u + shift)))
        px = x0 + (i / n) * w
        py = y0 + h - p * h
        pts.append(f"{px:.1f},{py:.1f}")
    return " ".join(pts)


def make_svg(lang: str) -> str:
    if lang == "en":
        z_online = "ONLINE (AUTO-FETCH)"
        z_offline = "STRICTLY OFFLINE  ·  NO WEB ACCESS  ·  NO IDENTITY LEAKS"
        airgap_lbl = "OFFLINE BOUNDARY"

        t1 = "1. Gather Reference Peers"
        s1_draft_a = "Your Draft"
        s1_draft_b = "PDF or Markdown"
        s1_pool_a = "~10 Accepted Peers"
        s1_pool_b = "Target venue, year − 1"
        s1_src_a = "Auto-fetched via OpenAlex / arXiv"
        s1_src_b = "(or any local PDF folder · any venue)"

        t2 = "2. Strict Blinding & Shuffle"
        s2_c1 = "Venue / year header"
        s2_c2 = "Authors & affiliations"
        s2_c3 = "Full text + figures kept"
        s2_c4 = "Awards, URLs & footers"
        s2_pool = "Shuffled Anonymous Pool (N = K + 1)"
        s2_hidden = "All papers identical — reviewer cannot spot your draft"

        t3 = "3. Offline Comparative Review"
        s3_a_title = "A. Multi-Shuffle Listwise Ranking (M = 3)"
        s3_a_sub = "Full text + masked figures → Plackett-Luce standing"
        s3_b_title = "B. Direct Anchor Duels (Advocate vs. Skeptic)"
        s3_cand = "Draft"
        s3_a2, s3_a5, s3_a8 = "#2 Top", "#5 Mid", "#8 Low"
        s3_b_sub = "Cancels LLM harshness bias (−91% cross-model gap)"

        t4 = "4. Venue-Anchored Calibration"
        s4_yaxis = "P(Accept)"
        s4_xaxis = "Peer-relative standing"
        s4_curve_base = "ICLR base"
        s4_curve_tgt = "Shifted by πᵥ"
        s4_dot_lbl = "71.7% [58–83%]"
        s4_tiers = ["Reject", "B-Rej", "B-Acc", "Accept", "Strong"]
        s4_out = "Output: 5-tier positioning, P(Accept) & top fixes"

        foot = (
            "Zero-shot transfer across venues: peer-relative standing is domain-agnostic; "
            "only the target venue's historical acceptance rate (πᵥ) is needed — no rejected papers required."
        )
    else:
        z_online = "联网自动准备"
        z_offline = "严格离线盲审区  ·  零联网  ·  零身份泄漏"
        airgap_lbl = "离线隔离边界"

        t1 = "1. 构建往年同行参考池"
        s1_draft_a = "你的待投草稿"
        s1_draft_b = "PDF 或 Markdown"
        s1_pool_a = "~10 篇真实录用论文"
        s1_pool_b = "目标会议前一年（Year − 1）"
        s1_src_a = "OpenAlex / arXiv 自动拉取"
        s1_src_b = "（亦支持本地 PDF 目录 · 通用任意会议）"

        t2 = "2. 严格脱敏与随机洗牌"
        s2_c1 = "剥离会议/年份页眉"
        s2_c2 = "剥离作者与单位信息"
        s2_c3 = "保留全文与脱敏图表"
        s2_c4 = "剥离奖项、链接与页脚"
        s2_pool = "匿名随机混排评审池 (N = K + 1)"
        s2_hidden = "外观完全一致——评审模型无法辨认哪篇是你的草稿"

        t3 = "3. 离线盲审对比评审"
        s3_a_title = "A. 多轮随机置换排序 (M = 3)"
        s3_a_sub = "全文 + 脱敏图表 → Plackett-Luce 相对排位"
        s3_b_title = "B. 正反辩护两两对抗 (Advocate vs. Skeptic)"
        s3_cand = "待评"
        s3_a2, s3_a5, s3_a8 = "#2 头部", "#5 中位", "#8 尾部"
        s3_b_sub = "抵消不同大模型严苛尺度（跨模型偏差 −91%）"

        t4 = "4. 会议先验校准与输出"
        s4_yaxis = "录用概率"
        s4_xaxis = "相对同行站位"
        s4_curve_base = "ICLR 基准"
        s4_curve_tgt = "按 πᵥ 迁移"
        s4_dot_lbl = "71.7% [58–83%]"
        s4_tiers = ["拒稿", "边缘拒", "边缘录", "录用", "强录"]
        s4_out = "输出：5 档定位、P(Accept) 与优先修改建议"

        foot = (
            "零样本跨会议迁移原理：相对同行百分位天然跨学科通用；"
            "仅需目标会议的历史录用率 (πᵥ) 即可完成概率校准——无需收集闭源会议的拒稿论文。"
        )

    # --- Stage 1: Draft + Fanned Stack of Accepted Peers ---
    s1_draft_icon = _mini_paper(42, 92, 46, 58, stroke="#1d4ed8", fill="#eff6ff", accent="#2563eb", sw=1.7)
    s1_stack = "\n".join(
        [
            _mini_paper(54, 198, 44, 54, stroke="#94a3b8", fill="#f8fafc", accent="#cbd5e1", sw=1.1, with_fig=False),
            _mini_paper(48, 204, 44, 54, stroke="#64748b", fill="#ffffff", accent="#94a3b8", sw=1.2, with_fig=False),
            _mini_paper(42, 210, 44, 54, stroke="#334155", fill="#ffffff", accent="#64748b", sw=1.4, with_fig=True),
        ]
    )

    # --- Stage 2: Redacted Paper + Identical Anonymous Shuffled Pool ---
    rx, ry, rw, rh = 314, 92, 74, 96
    redacted_paper = f"""
      <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="2.5" fill="#ffffff" stroke="#334155" stroke-width="1.5"/>
      <!-- Redacted top header -->
      <rect x="{rx+8}" y="{ry+6}" width="{rw-16}" height="5" rx="1" fill="#1e293b"/>
      <!-- Redacted author block -->
      <rect x="{rx+11}" y="{ry+18}" width="{rw-22}" height="8.5" rx="1" fill="#1e293b"/>
      <line x1="{rx+11}" y1="{ry+18}" x2="{rx+rw-11}" y2="{ry+26.5}" stroke="#ef4444" stroke-width="1.1"/>
      <!-- Preserved body text & figure -->
      <line x1="{rx+8}" y1="{ry+34}" x2="{rx+rw-8}" y2="{ry+34}" stroke="#94a3b8" stroke-width="1.7"/>
      <line x1="{rx+8}" y1="{ry+40}" x2="{rx+rw-12}" y2="{ry+40}" stroke="#94a3b8" stroke-width="1.7"/>
      <rect x="{rx+8}" y="{ry+46}" width="{rw-16}" height="21" rx="1.5" fill="#f8fafc" stroke="#64748b" stroke-width="1"/>
      <polyline points="{rx+12},{ry+62} {rx+24},{ry+54} {rx+37},{ry+57} {rx+50},{ry+50} {rx+62},{ry+49}" fill="none" stroke="#2563eb" stroke-width="1.4"/>
      <line x1="{rx+8}" y1="{ry+74}" x2="{rx+rw-10}" y2="{ry+74}" stroke="#94a3b8" stroke-width="1.7"/>
      <!-- Redacted footer / URLs -->
      <rect x="{rx+8}" y="{ry+83}" width="{rw-16}" height="7" rx="1" fill="#1e293b"/>
      <!-- Clean leader ticks -->
      <line x1="{rx+rw+2}" y1="{ry+8.5}" x2="{rx+rw+14}" y2="{ry+8.5}" stroke="#64748b" stroke-width="1"/>
      <text x="{rx+rw+18}" y="{ry+12}" class="ann-red">{s2_c1}</text>
      <line x1="{rx+rw+2}" y1="{ry+22.5}" x2="{rx+rw+14}" y2="{ry+22.5}" stroke="#64748b" stroke-width="1"/>
      <text x="{rx+rw+18}" y="{ry+26}" class="ann-red">{s2_c2}</text>
      <line x1="{rx+rw+2}" y1="{ry+56}" x2="{rx+rw+14}" y2="{ry+56}" stroke="#2563eb" stroke-width="1"/>
      <text x="{rx+rw+18}" y="{ry+59.5}" class="ann-blue">{s2_c3}</text>
      <line x1="{rx+rw+2}" y1="{ry+86.5}" x2="{rx+rw+14}" y2="{ry+86.5}" stroke="#64748b" stroke-width="1"/>
      <text x="{rx+rw+18}" y="{ry+90}" class="ann-red">{s2_c4}</text>
    """

    # Shuffled anonymous pool row (all identical outlines!)
    anon_slots = []
    slot_labels = ["P1", "P2", "P3", "P4", "···", "P11"]
    for i, sl in enumerate(slot_labels):
        sx = 312 + i * 38
        sy = 242
        if sl == "···":
            anon_slots.append(
                f'<text x="{sx+15}" y="{sy+23}" text-anchor="middle" class="dots">···</text>'
            )
        else:
            anon_slots.append(
                f'<rect x="{sx}" y="{sy}" width="31" height="38" rx="2" fill="#f8fafc" stroke="#334155" stroke-width="1.2"/>'
                f'<line x1="{sx+5}" y1="{sy+9}" x2="{sx+26}" y2="{sy+9}" stroke="#cbd5e1" stroke-width="1.5"/>'
                f'<line x1="{sx+5}" y1="{sy+14}" x2="{sx+22}" y2="{sy+14}" stroke="#cbd5e1" stroke-width="1.5"/>'
                f'<text x="{sx+15.5}" y="{sy+31}" text-anchor="middle" class="slot-txt">{sl}</text>'
            )
    anon_pool_svg = "\n".join(anon_slots)

    # --- Stage 3: Multi-Shuffle Listwise + Direct Anchor Duels ---
    perms = [
        ("π₁", ["P4", "P7", "P2", "P9", "P1"]),
        ("π₂", ["P7", "P4", "P9", "P2", "P1"]),
        ("π₃", ["P4", "P7", "P1", "P2", "P9"]),
    ]
    perm_rows = []
    for r_i, (plbl, items) in enumerate(perms):
        py = 116 + r_i * 25
        perm_rows.append(f'<text x="612" y="{py+13}" class="mono-lbl">{plbl}</text>')
        for c_i, it in enumerate(items):
            bx = 636 + c_i * 44
            is_cand = it == "P7"
            fill = "#eff6ff" if is_cand else "#f8fafc"
            stroke = "#2563eb" if is_cand else "#94a3b8"
            tcol = "#1d4ed8" if is_cand else "#334155"
            fw = "700" if is_cand else "600"
            perm_rows.append(
                f'<rect x="{bx}" y="{py}" width="31" height="18" rx="2" fill="{fill}" stroke="{stroke}" stroke-width="1.15"/>'
                f'<text x="{bx+15.5}" y="{py+12.5}" text-anchor="middle" font-size="10.2" font-weight="{fw}" fill="{tcol}">{it}</text>'
            )
            if c_i < len(items) - 1:
                perm_rows.append(
                    f'<text x="{bx+37.5}" y="{py+12.5}" text-anchor="middle" font-size="10" fill="#94a3b8">&gt;</text>'
                )
    perm_svg = "\n".join(perm_rows)

    # Direct anchor duels (Advocate vs. Skeptic)
    anchors = [(s3_a2, 240, 265), (s3_a5, 267, 276), (s3_a8, 294, 287)]
    duel_lines = []
    for albl, ay, sy0 in anchors:
        duel_lines.append(
            f'<line x1="686" y1="{sy0}" x2="770" y2="{ay+9.5}" stroke="#64748b" stroke-width="1.2" marker-end="url(#arr-sm)" marker-start="url(#arr-sm-rev)"/>'
            f'<rect x="774" y="{ay}" width="78" height="19" rx="2" fill="#f8fafc" stroke="#64748b" stroke-width="1.15"/>'
            f'<text x="813" y="{ay+13}" text-anchor="middle" font-size="10.4" font-weight="600" fill="#334155">{albl}</text>'
        )
    duels_svg = "\n".join(duel_lines)

    # --- Stage 4: True Mini Calibration Curve + 5-Tier Academic Scale ---
    cx0, cy0, cw, ch = 958, 102, 186, 114
    pts_base = _logistic_path(cx0, cy0, cw, ch, shift=-0.25, slope=1.15)
    pts_tgt = _logistic_path(cx0, cy0, cw, ch, shift=-0.85, slope=1.20)
    # Example point on shifted curve at u = +1.48 -> p ≈ 0.717
    u_ex = 1.48
    t_ex = (u_ex + 3.4) / 6.8
    px_ex = cx0 + t_ex * cw
    p_ex = 1.0 / (1.0 + math.exp(-(1.20 * u_ex - 0.85)))
    py_ex = cy0 + ch - p_ex * ch
    py_hi = cy0 + ch - 0.83 * ch
    py_lo = cy0 + ch - 0.58 * ch

    # 5-tier horizontal spectrum ruler
    rx0, ry0, rw_bar = 930, 278, 224
    seg_w = rw_bar / 5.0
    seg_fills = ["#fee2e2", "#fef3c7", "#f1f5f9", "#dbeafe", "#dcfce7"]
    seg_strokes = ["#dc2626", "#d97706", "#64748b", "#2563eb", "#15803d"]
    tier_svg = []
    for i, tlbl in enumerate(s4_tiers):
        tx = rx0 + i * seg_w
        is_sel = i == 4
        fcol = "#15803d" if is_sel else seg_fills[i]
        tcol = "#ffffff" if is_sel else seg_strokes[i]
        tier_svg.append(
            f'<rect x="{tx:.1f}" y="{ry0}" width="{seg_w - 2:.1f}" height="21" rx="2" '
            f'fill="{fcol}" stroke="{seg_strokes[i]}" stroke-width="{1.4 if is_sel else 0.9}"/>'
            f'<text x="{tx + (seg_w - 2)/2:.1f}" y="{ry0 + 14}" text-anchor="middle" '
            f'font-size="9.6" font-weight="700" fill="{tcol}">{tlbl}</text>'
        )
    # Pointer triangle above Strong Accept
    ptr_x = rx0 + 4.5 * seg_w - 1
    tier_svg.append(
        f'<polygon points="{ptr_x:.1f},{ry0-3} {ptr_x-5:.1f},{ry0-10} {ptr_x+5:.1f},{ry0-10}" fill="#15803d"/>'
    )
    tiers_bar_svg = "\n".join(tier_svg)

    # Top zone curly overbraces & Stage 2 underbrace
    top_brace_online = _horizontal_brace(
        24, 254, 46, h=7.5, rx=10.0, direction="up", stroke="#2563eb", sw=1.35
    )
    top_brace_offline = _horizontal_brace(
        294, 1176, 46, h=7.5, rx=11.0, direction="up", stroke="#334155", sw=1.35
    )
    pool_underbrace = _horizontal_brace(
        314, 542, 285, h=5.0, rx=8.0, direction="down", stroke="#94a3b8", sw=1.1
    )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="414" viewBox="0 0 1200 414">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#475569"/>
    </marker>
    <marker id="arr-sm" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
      <path d="M 1 2 L 8 5 L 1 8 z" fill="#64748b"/>
    </marker>
    <marker id="arr-sm-rev" viewBox="0 0 10 10" refX="2" refY="5" markerWidth="5" markerHeight="5" orient="auto">
      <path d="M 9 2 L 2 5 L 9 8 z" fill="#64748b"/>
    </marker>
    <style>
      text {{ font-family: -apple-system, BlinkMacSystemFont, "Inter", "Helvetica Neue", "Noto Sans CJK SC", sans-serif; }}
      .zone {{ font-size: 10.5px; font-weight: 700; letter-spacing: 0.08em; }}
      .stitle {{ font-size: 14.5px; font-weight: 700; fill: #0f172a; }}
      .lbl-b {{ font-size: 12.2px; font-weight: 700; fill: #0f172a; }}
      .lbl-sub {{ font-size: 10.8px; font-weight: 500; fill: #475569; }}
      .small-note {{ font-size: 10.4px; font-weight: 500; fill: #475569; }}
      .ann-red {{ font-size: 10.3px; font-weight: 600; fill: #b91c1c; }}
      .ann-blue {{ font-size: 10.3px; font-weight: 600; fill: #1d4ed8; }}
      .subhdr {{ font-size: 11px; font-weight: 700; fill: #1e293b; }}
      .mono-lbl {{ font-size: 10.5px; font-weight: 700; fill: #475569; font-family: "SFMono-Regular", Consolas, monospace; }}
      .slot-txt {{ font-size: 10.5px; font-weight: 700; fill: #334155; }}
      .dots {{ font-size: 14px; font-weight: 700; fill: #64748b; }}
      .ax-lbl {{ font-size: 10px; font-weight: 600; fill: #475569; }}
      .ax-tick {{ font-size: 9px; font-weight: 500; fill: #64748b; }}
      .foot {{ font-size: 11.2px; font-weight: 500; fill: #334155; }}
    </style>
  </defs>

  <!-- Pure academic white canvas -->
  <rect width="1200" height="414" fill="#ffffff"/>

  <!-- Top zone curly overbraces (technical paper style) -->
  <text x="139" y="23" text-anchor="middle" class="zone" fill="#1d4ed8">{z_online}</text>
  {top_brace_online}

  <text x="735" y="23" text-anchor="middle" class="zone" fill="#0f172a">{z_offline}</text>
  {top_brace_offline}

  <g transform="translate(0, 6)">
  <!-- Vertical Offline Air-Gap Divider (label placed cleanly above horizontal flow arrow) -->
  <line x1="274" y1="44" x2="274" y2="352" stroke="#64748b" stroke-width="1.3" stroke-dasharray="5,4"/>
  <rect x="266" y="64" width="16" height="114" fill="#ffffff"/>
  <text x="274" y="121" text-anchor="middle" font-size="9" font-weight="700" letter-spacing="0.09em" fill="#64748b" transform="rotate(-90 274 121)">{airgap_lbl}</text>

  <!-- Subtle thin stage frames (flat, zero shadow, zero SaaS gradients) -->
  <rect x="24" y="48" width="230" height="298" rx="4" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.1"/>
  <rect x="294" y="48" width="268" height="298" rx="4" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.1"/>
  <rect x="590" y="48" width="292" height="298" rx="4" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.1"/>
  <rect x="910" y="48" width="266" height="298" rx="4" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.1"/>

  <!-- Stage Headers with crisp thin underline -->
  <text x="38" y="72" class="stitle">{t1}</text>
  <line x1="38" y1="80" x2="240" y2="80" stroke="#e2e8f0" stroke-width="1"/>

  <text x="308" y="72" class="stitle">{t2}</text>
  <line x1="308" y1="80" x2="548" y2="80" stroke="#e2e8f0" stroke-width="1"/>

  <text x="604" y="72" class="stitle">{t3}</text>
  <line x1="604" y1="80" x2="868" y2="80" stroke="#e2e8f0" stroke-width="1"/>

  <text x="924" y="72" class="stitle">{t4}</text>
  <line x1="924" y1="80" x2="1162" y2="80" stroke="#e2e8f0" stroke-width="1"/>

  <!-- Inter-stage horizontal flow arrows -->
  <line x1="254" y1="196" x2="290" y2="196" stroke="#475569" stroke-width="1.5" marker-end="url(#arr)"/>
  <line x1="562" y1="196" x2="586" y2="196" stroke="#475569" stroke-width="1.5" marker-end="url(#arr)"/>
  <line x1="882" y1="196" x2="906" y2="196" stroke="#475569" stroke-width="1.5" marker-end="url(#arr)"/>

  <!-- ==================== STAGE 1 ==================== -->
  {s1_draft_icon}
  <text x="102" y="117" class="lbl-b" fill="#1d4ed8">{s1_draft_a}</text>
  <text x="102" y="134" class="lbl-sub">{s1_draft_b}</text>

  <!-- Subtle plus connector -->
  <circle cx="65" cy="174" r="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.1"/>
  <text x="65" y="178.5" text-anchor="middle" font-size="14" font-weight="700" fill="#475569">+</text>

  {s1_stack}
  <text x="102" y="232" class="lbl-b">{s1_pool_a}</text>
  <text x="102" y="249" class="lbl-sub">{s1_pool_b}</text>

  <line x1="38" y1="286" x2="240" y2="286" stroke="#f1f5f9" stroke-width="1.2"/>
  <text x="139" y="308" text-anchor="middle" class="small-note" fill="#1d4ed8" font-weight="600">{s1_src_a}</text>
  <text x="139" y="326" text-anchor="middle" class="small-note">{s1_src_b}</text>

  <!-- ==================== STAGE 2 ==================== -->
  {redacted_paper}

  <!-- Downward arrow from redaction to shuffled pool -->
  <line x1="428" y1="195" x2="428" y2="215" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>

  <text x="428" y="233" text-anchor="middle" class="subhdr">{s2_pool}</text>
  {anon_pool_svg}

  <!-- Brace under shuffled pool -->
  {pool_underbrace}
  <text x="428" y="313" text-anchor="middle" class="small-note">{s2_hidden}</text>

  <!-- ==================== STAGE 3 ==================== -->
  <text x="606" y="102" class="subhdr">{s3_a_title}</text>
  {perm_svg}
  <text x="606" y="204" class="small-note">{s3_a_sub}</text>

  <line x1="604" y1="216" x2="868" y2="216" stroke="#e2e8f0" stroke-width="1"/>

  <text x="606" y="234" class="subhdr">{s3_b_title}</text>
  <!-- Candidate block on left of duels -->
  <rect x="614" y="254" width="66" height="44" rx="2.5" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="647" y="274" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1d4ed8">{s3_cand}</text>
  <text x="647" y="289" text-anchor="middle" font-size="9.5" font-weight="600" fill="#3b82f6">(P7)</text>
  {duels_svg}
  <text x="606" y="332" class="small-note">{s3_b_sub}</text>

  <!-- ==================== STAGE 4 ==================== -->
  <!-- Mini coordinate axes for logistic calibration curve -->
  <line x1="{cx0}" y1="{cy0}" x2="{cx0}" y2="{cy0+ch}" stroke="#334155" stroke-width="1.2"/>
  <line x1="{cx0}" y1="{cy0+ch}" x2="{cx0+cw}" y2="{cy0+ch}" stroke="#334155" stroke-width="1.2"/>
  <!-- Subtle horizontal gridlines at 50% and 100% -->
  <line x1="{cx0}" y1="{cy0+ch/2:.1f}" x2="{cx0+cw}" y2="{cy0+ch/2:.1f}" stroke="#e2e8f0" stroke-width="0.9" stroke-dasharray="3,3"/>
  <text x="{cx0-6}" y="{cy0+5}" text-anchor="end" class="ax-tick">1.0</text>
  <text x="{cx0-6}" y="{cy0+ch/2+3:.1f}" text-anchor="end" class="ax-tick">0.5</text>
  <text x="{cx0-6}" y="{cy0+ch+3}" text-anchor="end" class="ax-tick">0.0</text>
  <text x="{cx0-28}" y="{cy0+ch/2:.1f}" text-anchor="middle" class="ax-lbl" transform="rotate(-90 {cx0-28} {cy0+ch/2:.1f})">{s4_yaxis}</text>
  <text x="{cx0+cw/2:.1f}" y="{cy0+ch+16}" text-anchor="middle" class="ax-lbl">{s4_xaxis}</text>

  <!-- Base & prior-shifted logistic curves -->
  <polyline points="{pts_base}" fill="none" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="4,3"/>
  <polyline points="{pts_tgt}" fill="none" stroke="#15803d" stroke-width="2.1"/>

  <!-- Legend micro-tags inside plot -->
  <line x1="{cx0+8}" y1="{cy0+12}" x2="{cx0+24}" y2="{cy0+12}" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="4,2"/>
  <text x="{cx0+28}" y="{cy0+15}" font-size="9.5" fill="#64748b">{s4_curve_base}</text>
  <line x1="{cx0+8}" y1="{cy0+26}" x2="{cx0+24}" y2="{cy0+26}" stroke="#15803d" stroke-width="2"/>
  <text x="{cx0+28}" y="{cy0+29}" font-size="9.5" font-weight="600" fill="#15803d">{s4_curve_tgt}</text>

  <!-- 90% CI vertical whisker & point estimate (callout cleanly in lower-right whitespace) -->
  <line x1="{px_ex:.1f}" y1="{py_hi:.1f}" x2="{px_ex:.1f}" y2="{py_lo:.1f}" stroke="#15803d" stroke-width="1.6"/>
  <line x1="{px_ex-4:.1f}" y1="{py_hi:.1f}" x2="{px_ex+4:.1f}" y2="{py_hi:.1f}" stroke="#15803d" stroke-width="1.4"/>
  <line x1="{px_ex-4:.1f}" y1="{py_lo:.1f}" x2="{px_ex+4:.1f}" y2="{py_lo:.1f}" stroke="#15803d" stroke-width="1.4"/>
  <circle cx="{px_ex:.1f}" cy="{py_ex:.1f}" r="4.2" fill="#15803d" stroke="#ffffff" stroke-width="1.4"/>
  <line x1="{px_ex:.1f}" y1="{py_lo+3:.1f}" x2="{px_ex:.1f}" y2="{cy0+ch-23:.1f}" stroke="#15803d" stroke-width="0.9" stroke-dasharray="2,2"/>
  <text x="{cx0+cw-2:.1f}" y="{cy0+ch-10:.1f}" text-anchor="end" font-size="10.2" font-weight="700" fill="#15803d">{s4_dot_lbl}</text>

  <!-- 5-tier scale bar -->
  {tiers_bar_svg}
  <text x="1043" y="324" text-anchor="middle" class="small-note">{s4_out}</text>

  <!-- Bottom academic caption rule -->
  <line x1="24" y1="364" x2="1176" y2="364" stroke="#cbd5e1" stroke-width="1"/>
  <text x="600" y="387" text-anchor="middle" class="foot">{foot}</text>
  </g>
</svg>"""


def main() -> None:
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        for lang, stem in [("en", "workflow_overview"), ("zh", "workflow_overview_zh")]:
            svg_code = make_svg(lang)
            svg_path = fig_dir / f"{stem}.svg"
            svg_path.write_text(svg_code, encoding="utf-8")

            html = (
                "<!doctype html><html><head><meta charset='utf-8'>"
                "<style>html,body{margin:0;padding:0;background:#fff;overflow:hidden;}</style>"
                f"</head><body>{svg_code}</body></html>"
            )
            hp = Path(td) / f"{stem}.html"
            hp.write_text(html, encoding="utf-8")
            png_path = fig_dir / f"{stem}.png"
            subprocess.run(
                [
                    "google-chrome",
                    "--headless=new",
                    "--disable-gpu",
                    "--no-sandbox",
                    "--force-device-scale-factor=2",
                    "--window-size=1200,414",
                    f"--screenshot={png_path}",
                    hp.as_uri(),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print(f"Saved {svg_path} and {png_path}")


if __name__ == "__main__":
    main()

"""Editorial print PDF renderer for P-Accept reports (Part I: Review Card, Part II: Review Feedback).

Designed with classical print typography (Bitstream Charter / Noto Serif paired
with Lato and tabular numerals), clean hairline rules, asymmetric editorial grids,
and a minimalist Tufte dot-plot — intentionally avoiding generic SaaS cards,
pill overload, and cluttered KPI strips.

Primary engine: self-contained HTML/CSS + inline SVG via headless Chrome/Chromium.
Automatic fallback: pure-Python Matplotlib (`PdfPages`) when Chromium is absent.
"""

from __future__ import annotations

from datetime import date
import html
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from p_accept.calibration import POSITIONING_TIERS, classify_positioning, oracle_merit_probability
from p_accept.protocol import format_peer_provenance
from p_accept.ranking import DIMENSIONS, DIMENSIONS_V2
from p_accept.report import oral_summary, order_margins

# Restrained archival print ink palette (pure paper, rich ink, hairline gray, 1 quiet accent)
INK = {
    "paper": "#FFFFFF",
    "tint": "#FAF9F6",
    "black": "#141413",
    "body": "#262523",
    "muted": "#5C5852",
    "light": "#847F77",
    "rule": "#D8D4CC",
    "rule_soft": "#EAE7E0",
    "green": "#1B5E3F",
    "navy": "#1C3F60",
    "ochre": "#925D16",
    "crimson": "#8E2424",
}


def _find_chrome_binary() -> str | None:
    for cand in (
        "google-chrome",
        "google-chrome-stable",
        "chromium",
        "chromium-browser",
        "microsoft-edge",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ):
        found = shutil.which(cand)
        if found:
            return found
        if cand.startswith("/") and Path(cand).exists():
            return cand
    if os.name == "nt":
        for root in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
            if not os.environ.get(root):
                continue
            for exe in ("Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe"):
                path = Path(os.environ[root]) / exe
                if path.is_file():
                    return str(path)
    return None


def _clean_peer_name(ref_key: str) -> str:
    s = str(ref_key or "").strip()
    s = re.sub(r"\.pdf$", "", s, flags=re.IGNORECASE)
    m = re.match(r"^([A-Z]+[-_]\d{4}[-_]\d+)[-_](.+)$", s)
    if m:
        code, rest = m.group(1), m.group(2)
        rest_clean = rest.replace("_", " ").strip()
        if len(rest_clean) > 52:
            rest_clean = rest_clean[:51].rstrip() + "…"
        return f"{rest_clean} ({code})"
    s_clean = s.replace("_", " ").strip()
    if len(s_clean) > 62:
        s_clean = s_clean[:61].rstrip() + "…"
    return s_clean


def _clean_model_name(model_str: str) -> str:
    return re.sub(
        r"^(codex-cli|codex|openai|anthropic|gemini|deepseek|ollama):", "", str(model_str or "")
    ).strip() or "offline-model"


def _extract_normalized_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    cal = payload.get("calibration") or {}
    rk = payload.get("ranking") or {}
    dos = payload.get("dossier") or {}
    pw = payload.get("pairwise")
    audit = payload.get("protocol_audit")

    venue = str(payload.get("venue") or "Venue")
    year = payload.get("year")
    venue_label = f"{venue} {year}" if year else venue
    pi_v = float(cal.get("venue_accept_rate", 0.25))

    vn = payload.get("venue_noise_info") or {}
    noise_v = vn.get("noise_ratio_v")
    n_rev = vn.get("n_reviewers")

    if "p_single_shot" in cal:
        p_main = float(cal["p_accept"])
        lo_main = float(cal["ci_low"])
        hi_main = float(cal["ci_high"])
        p_ss = float(cal["p_single_shot"])
        ss_lo = float(cal.get("single_shot_ci_low", lo_main))
        ss_hi = float(cal.get("single_shot_ci_high", hi_main))
    elif "p_oracle" in cal:
        p_main = float(cal["p_oracle"])
        lo_main = float(cal.get("oracle_ci_low", cal["ci_low"]))
        hi_main = float(cal.get("oracle_ci_high", cal["ci_high"]))
        p_ss = float(cal["p_accept"])
        ss_lo = float(cal["ci_low"])
        ss_hi = float(cal["ci_high"])
    else:
        p_ss = float(cal.get("p_accept", pi_v))
        ss_lo = float(cal.get("ci_low", p_ss))
        ss_hi = float(cal.get("ci_high", p_ss))
        p_main = oracle_merit_probability(p_ss, pi_v, venue_noise_ratio=noise_v, venue_n_reviewers=n_rev)
        lo_main = oracle_merit_probability(ss_lo, pi_v, venue_noise_ratio=noise_v, venue_n_reviewers=n_rev)
        hi_main = oracle_merit_probability(ss_hi, pi_v, venue_noise_ratio=noise_v, venue_n_reviewers=n_rev)

    pos = cal.get("positioning") or classify_positioning(
        p_main,
        pi_v,
        fatal_flaw_severity=dos.get("fatal_flaw_severity"),
        champion_strength=dos.get("champion_strength"),
        p_single_shot=p_ss,
        venue_noise_ratio=noise_v,
        venue_n_reviewers=n_rev,
    )

    cand_raw = str(payload.get("candidate_title") or "").strip()
    if not cand_raw:
        cand_raw = Path(str(payload.get("candidate") or "Manuscript")).name.removesuffix(".pdf")
    if len(cand_raw) > 135:
        cand_raw = cand_raw[:132].rstrip() + "…"

    k_refs = int(rk.get("k_refs") or (audit.get("k_refs") if audit else 10))
    n_perm = int(rk.get("n_permutations") or (audit.get("permutations") if audit else 3))
    model_name = _clean_model_name(str(rk.get("model") or "offline-evaluator"))
    ens = payload.get("ensemble_rankings") or []
    if len(ens) > 1:
        model_name = " + ".join(_clean_model_name(str(x.get("model", ""))) for x in ens if x.get("model"))

    dim_pcts = rk.get("dim_percentiles") or {}
    dim_ranks = rk.get("dim_mean_ranks") or {}
    active_dims = [
        d for d in (DIMENSIONS_V2 if "veto_resistance" in dim_pcts else DIMENSIONS) if d in dim_pcts
    ]
    overall_rank = float(dim_ranks.get("overall", (k_refs + 1) / 2.0))
    overall_pct = float(dim_pcts.get("overall", 0.5))

    return {
        "title": cand_raw,
        "venue": venue,
        "year": year,
        "venue_label": venue_label,
        "model": model_name,
        "pi_v": pi_v,
        "p_main": p_main,
        "lo_main": lo_main,
        "hi_main": hi_main,
        "p_ss": p_ss,
        "adjusted": cal.get("p_accept_adjusted"),
        "first_committee": cal.get("p_first_committee", p_ss),
        "adjustment": cal.get("adjustment") or {},
        "oral": payload.get("oral_comparison") or {},
        "ss_lo": ss_lo,
        "ss_hi": ss_hi,
        "pos": pos,
        "k_refs": k_refs,
        "n_perm": n_perm,
        "active_dims": active_dims,
        "dim_pcts": dim_pcts,
        "dim_ranks": dim_ranks,
        "overall_rank": overall_rank,
        "overall_pct": overall_pct,
        "pairwise": pw,
        "dossier": dos,
        "audit": audit,
    }


def _verdict_color(tier_idx: int) -> str:
    if tier_idx >= 4:
        return INK["green"]
    if tier_idx == 3:
        return INK["navy"]
    if tier_idx in (1, 2):
        return INK["ochre"]
    return INK["crimson"]


_ZH_TIER_LABELS = {
    "Reject": "拒稿风险高",
    "Borderline Reject": "边缘拒稿",
    "Borderline Accept": "边缘录用",
    "Accept": "建议录用",
    "Strong Accept": "强烈推荐",
}

_ZH_TIER_SUMMARIES = {
    0: "与往年录用论文存在明显差距，建议进行较大幅度的技术或实验重构后再投稿。",
    1: "略低于往年录用论文中位数，建议按下方修改优先级针对性补强后再投。",
    2: "处于目标会议录用分数线附近，审稿人匹配度与 Rebuttal 表现将起关键作用。",
    3: "稳健高于目标会议往年平均录用门槛，具备较强竞争力。",
    4: "显著领先往年录用论文，具备冲击 Oral / Spotlight / Best Paper 的潜力。",
}

_ZH_DIM_LABELS = {
    "novelty": "创新性",
    "methodology": "方法严谨度",
    "experiments": "实验充分度",
    "clarity": "表达清晰度",
    "veto_resistance": "抗拒稿韧性",
    "overall": "综合评价",
}

_ZH_CHAMP_LABELS = {
    "strong_champion": "强力支持",
    "solid": "稳健支持",
    "moderate": "中等支持",
    "weak": "支持偏弱",
}

_ZH_FLAW_LABELS = {
    "none": "无明显硬伤",
    "minor": "轻微问题",
    "major": "较大风险",
    "fatal": "致命缺陷",
}


def _render_scale_svg(tier_idx: int, accent: str, *, lang: str = "en") -> str:
    """Minimalist 5-point editorial axis with crisp vertical ticks and one rounded dot."""
    w, h = 660, 44
    pad_l, pad_r = 46, 46
    span = w - pad_l - pad_r
    y_line = 14
    font_fam = (
        "'Noto Sans CJK SC','Source Han Sans SC','PingFang SC','Lato',sans-serif"
        if lang == "zh"
        else "'Lato','Liberation Sans',sans-serif"
    )
    parts = [
        f'<svg width="100%" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" '
        f'style="display:block;font-family:{font_fam};">',
        f'<line x1="{pad_l}" y1="{y_line}" x2="{w - pad_r}" y2="{y_line}" stroke="{INK["rule"]}" stroke-width="1.4"/>',
    ]
    for idx, t in enumerate(POSITIONING_TIERS):
        x = pad_l + (idx / 4.0) * span
        active = idx == tier_idx
        raw_lbl = t["label"]
        lbl = html.escape(_ZH_TIER_LABELS.get(raw_lbl, raw_lbl) if lang == "zh" else raw_lbl)
        if active:
            parts.append(f'<circle cx="{x:.1f}" cy="{y_line}" r="7.5" fill="{accent}" opacity="0.16"/>')
            parts.append(f'<circle cx="{x:.1f}" cy="{y_line}" r="4.5" fill="{accent}"/>')
            parts.append(
                f'<text x="{x:.1f}" y="36" text-anchor="middle" font-size="10.2" font-weight="700" fill="{accent}">{lbl}</text>'
            )
        else:
            parts.append(f'<line x1="{x:.1f}" y1="{y_line - 3.5}" x2="{x:.1f}" y2="{y_line + 3.5}" stroke="#B8B3A9" stroke-width="1.2"/>')
            parts.append(
                f'<text x="{x:.1f}" y="36" text-anchor="middle" font-size="9.5" font-weight="400" fill="{INK["light"]}">{lbl}</text>'
            )
    parts.append("</svg>")
    return "\n".join(parts)


def _render_dotplot_svg(vm: dict[str, Any], accent: str, *, lang: str = "en") -> str:
    """Understated Tufte-style hairline dot plot across 6 dimensions vs. accepted peer median."""
    dims = vm["active_dims"]
    dim_pcts = vm["dim_pcts"]
    dim_ranks = vm["dim_ranks"]
    n_total = vm["k_refs"] + 1

    ordered = [d for d in dims if d != "overall"] + (["overall"] if "overall" in dims else [])
    row_h = 34
    top_pad = 26
    extra_gap = 12 if "overall" in ordered and len(ordered) > 1 else 0
    total_h = top_pad + len(ordered) * row_h + extra_gap + 6

    w = 660
    label_w = 136
    x0 = label_w + 14
    plot_w = 376
    x_end = x0 + plot_w
    x50 = x0 + 0.50 * plot_w
    x75 = x0 + 0.75 * plot_w
    val_x = x_end + 18
    y_bot = total_h - 4

    font_fam = (
        "'Noto Sans CJK SC','Source Han Sans SC','PingFang SC','Lato',sans-serif"
        if lang == "zh"
        else "'Lato','Liberation Sans',sans-serif"
    )
    med_lbl = "录用中位数" if lang == "zh" else "Accepted Median"
    top_lbl = "前 25%" if lang == "zh" else "Top 25%"

    parts = [
        f'<svg width="100%" viewBox="0 0 {w} {total_h}" xmlns="http://www.w3.org/2000/svg" '
        f'style="display:block;font-family:{font_fam};">',
        f'<text x="{x0}" y="13" font-size="9" fill="{INK["light"]}">0%</text>',
        f'<text x="{x50:.1f}" y="13" text-anchor="middle" font-size="9.2" font-weight="700" fill="{INK["muted"]}">{med_lbl}</text>',
        f'<text x="{x75:.1f}" y="13" text-anchor="middle" font-size="9" fill="{INK["light"]}">{top_lbl}</text>',
        f'<text x="{x_end}" y="13" text-anchor="end" font-size="9" fill="{INK["light"]}">100%</text>',
        f'<line x1="{x50:.1f}" y1="20" x2="{x50:.1f}" y2="{y_bot}" stroke="#C7C2B8" stroke-width="1" stroke-dasharray="2.5,3"/>',
        f'<line x1="{x75:.1f}" y1="20" x2="{x75:.1f}" y2="{y_bot}" stroke="#DFDCD4" stroke-width="1" stroke-dasharray="2.5,3"/>',
    ]

    cur_y = top_pad
    for dim in ordered:
        if dim == "overall" and extra_gap:
            parts.append(f'<line x1="0" y1="{cur_y + 2}" x2="{w}" y2="{cur_y + 2}" stroke="{INK["rule"]}" stroke-width="0.9"/>')
            cur_y += extra_gap

        pct = max(0.0, min(1.0, float(dim_pcts[dim])))
        mr = float(dim_ranks.get(dim, 0.0))
        lbl = _ZH_DIM_LABELS.get(dim, dim.replace("_", " ").title()) if lang == "zh" else dim.replace("_", " ").title()
        is_overall = dim == "overall"
        cy = cur_y + row_h / 2.0
        dot_x = x0 + pct * plot_w

        # Sharp fine baseline track + subtle stem from 0 to dot
        parts.append(f'<line x1="{x0}" y1="{cy:.1f}" x2="{x_end}" y2="{cy:.1f}" stroke="{INK["rule_soft"]}" stroke-width="2"/>')
        stem_color = accent if is_overall else ("#44403C" if pct >= 0.50 else "#A8A29E")
        parts.append(f'<line x1="{x0}" y1="{cy:.1f}" x2="{dot_x:.1f}" y2="{cy:.1f}" stroke="{stem_color}" stroke-width="{2.4 if is_overall else 1.8}"/>')

        # Rounded data dot
        if is_overall:
            parts.append(f'<circle cx="{dot_x:.1f}" cy="{cy:.1f}" r="6.2" fill="{accent}"/>')
        else:
            dot_c = accent if pct >= 0.75 else (INK["black"] if pct >= 0.50 else INK["crimson"] if pct < 0.30 else INK["ochre"])
            parts.append(f'<circle cx="{dot_x:.1f}" cy="{cy:.1f}" r="4.8" fill="{dot_c}"/>')

        # Dimension label
        parts.append(
            f'<text x="0" y="{cy + 4:.1f}" font-size="11.2" font-weight="{"700" if is_overall else "400"}" fill="{INK["black"]}">{html.escape(lbl)}</text>'
        )

        # Clean right-aligned tabular rank & percentile (no heavy box border)
        pct_int = int(round(pct * 100))
        parts.append(
            f'<text x="{val_x}" y="{cy + 4:.1f}" font-size="10.2" font-weight="{"700" if is_overall else "600"}" '
            f'fill="{INK["black"]}" font-family="\'Liberation Mono\',Consolas,monospace">#{mr:.1f}/{n_total}</text>'
        )
        parts.append(
            f'<text x="{w}" y="{cy + 4:.1f}" text-anchor="end" font-size="10" font-weight="{"700" if is_overall else "400"}" '
            f'fill="{INK["muted"]}" font-family="\'Liberation Mono\',Consolas,monospace">{pct_int}%</text>'
        )
        cur_y += row_h

    parts.append("</svg>")
    return "\n".join(parts)


def _render_mini_margin_svg(margin: float, outcome: str) -> str:
    """Delicate inline hairline margin indicator on [-3, +3]."""
    m = max(-3.0, min(3.0, float(margin)))
    w, h = 92, 16
    pad = 6
    inner = w - 2 * pad
    mid = w / 2.0
    cy = h / 2.0
    c = INK["green"] if outcome == "WIN" else (INK["crimson"] if outcome == "LOSS" else INK["ochre"])
    dot_x = mid + (m / 3.0) * (inner / 2.0)
    return (
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" style="vertical-align:middle;">'
        f'<line x1="{pad}" y1="{cy}" x2="{w - pad}" y2="{cy}" stroke="{INK["rule"]}" stroke-width="1.2"/>'
        f'<line x1="{mid}" y1="3" x2="{mid}" y2="{h - 3}" stroke="{INK["black"]}" stroke-width="1.1"/>'
        f'<line x1="{mid}" y1="{cy}" x2="{dot_x:.1f}" y2="{cy}" stroke="{c}" stroke-width="2.4"/>'
        f'<circle cx="{dot_x:.1f}" cy="{cy}" r="3.4" fill="{c}"/>'
        f'</svg>'
    )


def _oral_explanation(zh: bool) -> str:
    if zh:
        return ("对比得分取决于三篇参考论文及胜负幅度。超过录用门槛后，概率增幅受限，"
                "即使全胜，调整后的概率也可能低于第一阶段。")
    return ("Standing depends on the three peers and the margins. Above Accept, the forecast limits "
            "the gain in probability, so even three wins can leave it below the first estimate.")


def _oral_html(oral: dict[str, Any], *, zh: bool, section: int) -> tuple[str, str]:
    """First-page standing and a traceable panel in the feedback section."""
    if oral.get("status") != "scored":
        message = oral_summary(oral, lang="zh" if zh else "en")
        return (f'<p class="panel-missing">{html.escape(message)}</p>' if message else ""), ""
    details = oral["pairwise"]["anchor_details"]
    counts = [sum(d["outcome"] == outcome for d in details) for outcome in ("WIN", "TIE", "LOSS")]
    pct = oral.get("accepted_percentile")
    rank = f"{pct * 100:.0f}" if pct is not None else ("未校准" if zh else "Unfitted")
    labels = (
        ("录用论文中的百分位", "口头报告或获奖论文对比得分", "胜 / 平 / 负")
        if zh else ("Accepted-paper percentile", "Oral / award score", "Wins / ties / losses")
    )
    values = [rank, f"{oral['raw_score'] * 100:.1f} / 100", " / ".join(map(str, counts))]
    cells = "".join(
        f'<div><div class="panel-label">{label}</div><strong>{value}</strong></div>'
        for label, value in zip(labels, values)
    )
    rows = []
    columns = ("论文", "类别", "本稿在前 / 在后", "结果") if zh else ("Paper", "Tier", "Draft first / second", "Result")
    header = "".join(f"<th>{text}</th>" for text in columns)
    for peer, duel in zip(oral["references"], details):
        title = html.escape(str(peer.get("title") or peer["paper_id"]))
        tier = ("口头报告" if peer["tier"] == "oral" else "获奖") if zh else peer["tier"].title()
        result = {"WIN": "胜", "TIE": "平", "LOSS": "负"}[duel["outcome"]] if zh else duel["outcome"].title()
        rows.append(
            f'<tr><td>{title}</td><td>{tier}</td><td>{order_margins(duel)}</td><td>{result}</td></tr>'
        )
    heading = "口头及获奖论文" if zh else "Oral and award papers"
    caption = "正分代表本稿胜出。互换评审顺序后结果相反时计为平局。" if zh else (
        "Positive margins favor this draft. A split decision across the two orders counts as a tie."
    )
    explanation = _oral_explanation(zh)
    panel = f"""
    <section class="ed-row ed-row-keep">
      <div class="ed-left">
        <div class="ed-num">{section:02d}</div>
        <div class="ed-title">{heading}</div>
        <div class="ed-sub">{caption}</div>
      </div>
      <div class="ed-right">
        <table class="oral-table"><thead><tr>{header}</tr></thead><tbody>{''.join(rows)}</tbody></table>
        <p class="ed-sub">{explanation}</p>
      </div>
    </section>"""
    return f'<div class="standing-panel">{cells}</div>', panel


def build_report_html(payload: dict[str, Any], *, lang: str = "en") -> str:
    """Build print-ready 2-part editorial HTML/CSS/SVG (Part I: Review Card, Part II: Review Feedback)."""
    is_zh = str(lang or "en").lower().startswith("zh")
    lang_code = "zh" if is_zh else "en"
    vm = _extract_normalized_metrics(payload)
    pos = vm["pos"]
    tier_idx = int(pos["tier_index"])
    tier_label_en = str(pos["label"])
    tier_label = _ZH_TIER_LABELS.get(tier_label_en, tier_label_en) if is_zh else tier_label_en
    accent = _verdict_color(tier_idx)

    p_main = vm["p_main"] * 100.0
    lo_main = vm["lo_main"] * 100.0
    hi_main = vm["hi_main"] * 100.0
    p_ss = vm["p_ss"] * 100.0
    pi_pct = vm["pi_v"] * 100.0
    lift = float(pos["lift_vs_prior"])
    n_total = vm["k_refs"] + 1

    # Subtle protocol verification text (no loud SaaS pill!)
    audit = vm["audit"]
    override_note = ""
    if audit is None:
        proto_ok = vm["k_refs"] >= 10 and vm["n_perm"] >= 3
        status_dot = INK["green"] if proto_ok else INK["muted"]
        if is_zh:
            status_txt = f"标准流程核验 · {vm['k_refs']} 篇同行" if proto_ok else f"基准评测 · {vm['k_refs']} 篇同行"
        else:
            status_txt = f"Verified · {vm['k_refs']} peers" if proto_ok else f"Benchmark · {vm['k_refs']} peers"
    elif audit.get("compliant", True):
        status_dot = INK["green"]
        if is_zh:
            status_txt = f"标准流程核验 · {audit['k_refs']} 篇同行 · {audit['permutations']} 轮"
        else:
            status_txt = f"Verified · {audit['k_refs']} peers, {audit['permutations']} runs"
    else:
        status_dot = INK["crimson"]
        reason = html.escape(str(audit.get("override_reason") or ("自定义流程覆盖" if is_zh else "Custom override")))
        if is_zh:
            status_txt = f"非标准流程覆盖（{audit['k_refs']} 篇同行）"
            override_note = f'<div class="override-note"><strong>非标准流程覆盖：</strong>{reason}</div>'
        else:
            status_txt = f"Non-Standard Override ({audit['k_refs']} peers)"
            override_note = f'<div class="override-note"><strong>Non-Standard Protocol Override:</strong> {reason}</div>'

    # Brief, human-readable 2-sentence Review Card summary
    pw = vm["pairwise"]
    has_pw = bool(pw and pw.get("anchor_details"))
    pw_clause = ""
    if has_pw:
        details = pw["anchor_details"]
        peer_labels = {
            r["paper_id"]: f"{i:02d} · {_clean_peer_name(r['title'])}"
            for i, r in enumerate((audit or {}).get("references", []), start=1)
            if r.get("paper_id") and r.get("title")
        }
        wins = sum(1 for d in details if d.get("outcome") == "WIN" or (d.get("outcome") is None and d.get("cand_won")))
        ties = sum(1 for d in details if d.get("outcome") == "TIE")
        losses = len(details) - wins - ties
        if is_zh:
            pw_clause = f"在直接同行两两对抗中取得 {wins} 胜 {ties} 平 {losses} 负。" if ties else f"在直接同行两两对抗中赢下 {wins}/{len(details)} 场。"
        else:
            pw_clause = f" In direct head-to-head comparisons against accepted peers, it finished {wins}–{ties}–{losses}." if ties else f" In direct head-to-head comparisons, it won {wins} of {len(details)} matchups against accepted peers."

    if is_zh:
        base_sum = _ZH_TIER_SUMMARIES.get(tier_idx, str(pos.get("summary", "")))
        card_summary = (
            f"{base_sum}与 {vm['k_refs']} 篇 {vm['venue']} 往年录用论文匿名对比后，"
            f"本稿综合排名第 {vm['overall_rank']:.1f}/{n_total} 位"
            f"（约为该会议 {pi_pct:.1f}% 历史录用率的 {lift:.2f} 倍）。{pw_clause}"
        )
    else:
        card_summary = (
            f"{pos.get('summary', '')} "
            f"Evaluated blindly against {vm['k_refs']} accepted {vm['venue']} papers, this manuscript ranks "
            f"#{vm['overall_rank']:.1f} of {n_total} ({lift:.2f}× the venue's {pi_pct:.1f}% acceptance rate).{pw_clause}"
        )

    # Part II — Strengths & Revisions
    dos = vm["dossier"]
    strengths = list(dos.get("key_strengths") or [])[:4]
    weaknesses = list(dos.get("key_weaknesses_and_gaps") or [])[:4]
    strength_li = "".join(f'<li>{html.escape(str(s))}</li>' for s in strengths) or (
        f"<li>{'暂无记录的相对优势项。' if is_zh else 'No specific peer-advantage highlights recorded.'}</li>"
    )
    weakness_li = "".join(
        f'<li><span class="rev-num">{i}.</span><span>{html.escape(str(w))}</span></li>'
        for i, w in enumerate(weaknesses, start=1)
    ) or f'<li><span class="rev-num">1.</span><span>{"暂无记录的优先修改项。" if is_zh else "No priority revisions recorded."}</span></li>'

    # Committee Forecast (clean editorial prose, NO boxes or left stripes!)
    champ_raw = str(dos.get("champion_strength") or "")
    champ_s = _ZH_CHAMP_LABELS.get(champ_raw, champ_raw or "—") if is_zh else (champ_raw.replace("_", " ").title() or "—")
    champ_r = html.escape(str(dos.get("champion_reason") or ("暂无支持意见记录。" if is_zh else "No champion assessment recorded.")))
    flaw_raw = str(dos.get("fatal_flaw_severity") or "")
    flaw_s = _ZH_FLAW_LABELS.get(flaw_raw, flaw_raw or "—") if is_zh else (flaw_raw.replace("_", " ").title() or "—")
    flaw_r = html.escape(str(dos.get("fatal_flaw_reason") or ("未发现明显致命方法缺陷。" if is_zh else "No major methodological veto identified.")))

    # Head-to-Head Peer Comparisons (Part II Section 04, clean editorial layout)
    pw_section_html = ""
    if has_pw:
        details = pw["anchor_details"]
        wins = sum(1 for d in details if d.get("outcome") == "WIN" or (d.get("outcome") is None and d.get("cand_won")))
        ties = sum(1 for d in details if d.get("outcome") == "TIE")
        losses = len(details) - wins - ties
        if is_zh:
            rec_sub = f"{wins} 胜 · {ties} 平 · {losses} 负"
            order_sub = "双向 A/B 与 B/A 换位裁决"
        else:
            rec_sub = f"{wins} wins · {ties} tie · {losses} losses" if ties == 1 else f"{wins} wins · {ties} ties · {losses} losses"
            order_sub = "Both A/B &amp; B/A orders"
        duel_blocks = []
        for idx_d, d in enumerate(details):
            out_raw = d.get("outcome")
            if out_raw == "TIE":
                out_key, out_lbl, out_c = "TIE", ("平" if is_zh else "Tie"), INK["ochre"]
            elif out_raw == "WIN" or (out_raw is None and d.get("cand_won")):
                out_key, out_lbl, out_c = "WIN", ("胜" if is_zh else "Win"), INK["green"]
            else:
                out_key, out_lbl, out_c = "LOSS", ("负" if is_zh else "Loss"), INK["crimson"]
            margin = float(d.get("cand_margin", 0.0))
            ref_key = str(d.get("ref_key", f"Peer #{idx_d+1}"))
            peer_lbl = peer_labels.get(ref_key) or _clean_peer_name(ref_key)
            reason = html.escape(str(d.get("verdict_reason", "")).strip())
            mini_svg = _render_mini_margin_svg(margin, out_key)
            vs_prefix = "对比 " if is_zh else "vs. "
            duel_blocks.append(
                f'<div class="duel-item">'
                f'  <div class="duel-head">'
                f'    <span class="duel-peer">{vs_prefix}{html.escape(peer_lbl)}</span>'
                f'    <span class="duel-score">'
                f'      {mini_svg}'
                f'      <strong style="color:{out_c};">{out_lbl} ({margin:+.1f})</strong>'
                f'    </span>'
                f'  </div>'
                f'  <p class="duel-body">{reason}</p>'
                f'</div>'
            )
        pw_section_html = f"""
        <section class="ed-row">
          <div class="ed-left">
            <div class="ed-num">04</div>
            <div class="ed-title">{"同行两两对抗" if is_zh else "Peer Duels"}</div>
            <div class="ed-sub">{html.escape(rec_sub)}<br/>{order_sub}</div>
          </div>
          <div class="ed-right">
            {"".join(duel_blocks)}
          </div>
        </section>
        """

    next_section = 5 if has_pw else 4
    panel_card, panel_detail = _oral_html(vm["oral"], zh=is_zh, section=next_section)
    # Quiet Reference Pool section (when present in audit)
    ref_section_html = ""
    if audit and audit.get("references"):
        sec_num = f"{next_section + bool(panel_detail):02d}"
        sources = format_peer_provenance(audit.get("provenance_counts") or {}, lang=lang_code)
        ref_items = "".join(
            f'<li><span class="ref-n">{i:02d}</span><span>{html.escape(_clean_peer_name(str(r.get("title") or r.get("paper_id") or "")))}</span></li>'
            for i, r in enumerate(audit["references"], start=1)
        )
        ref_section_html = f"""
        <section class="ed-row">
          <div class="ed-left">
            <div class="ed-num">{sec_num}</div>
            <div class="ed-title">{"参考论文清单" if is_zh else "Reference Pool"}</div>
            <div class="ed-sub">{f"{len(audit['references'])} 篇同领域录用论文" if is_zh else f"{len(audit['references'])} same-field accepted papers"}</div>
          </div>
          <div class="ed-right">
            {f'<p class="ed-sub">{html.escape(sources)}</p>' if sources else ""}
            <ol class="ref-list">{ref_items}</ol>
          </div>
        </section>
        """

    today_str = date.today().strftime("%Y-%m-%d") if is_zh else date.today().strftime("%d %b %Y")
    scale_svg = _render_scale_svg(tier_idx, accent, lang=lang_code)
    dotplot_svg = _render_dotplot_svg(vm, accent, lang=lang_code)

    serif_font = (
        "'Noto Serif CJK SC', 'Source Han Serif SC', 'Songti SC', 'Bitstream Charter', Georgia, serif"
        if is_zh
        else "'Bitstream Charter', 'Noto Serif', Georgia, serif"
    )
    display_font = (
        "'Noto Serif CJK SC', 'Source Han Serif SC', 'Songti SC', 'Noto Serif Display', Georgia, serif"
        if is_zh
        else "'Noto Serif Display', 'Bitstream Charter', Georgia, serif"
    )
    sans_font = (
        "'Noto Sans CJK SC', 'Source Han Sans SC', 'PingFang SC', 'Lato', sans-serif"
        if is_zh
        else "'Lato', 'Liberation Sans', -apple-system, BlinkMacSystemFont, sans-serif"
    )

    txt = (
        {
            "html_lang": "zh-CN",
            "doc_title": f"P-Accept 评审报告 — {vm['title']}",
            "part1": "第一部分 &nbsp;·&nbsp; 评审概览卡",
            "part2": "第二部分 &nbsp;·&nbsp; 详细评审意见",
            "verdict_eye": "综合定位",
            "prob_eye": "录用概率",
            "range_lbl": "90% 置信区间：",
            "ss_lbl": "单次抽签：",
            "venue_avg_lbl": "历史录用率：",
            "profile_h2": "多维度同行站位",
            "profile_sub": f"与 {vm['k_refs']} 篇 {vm['venue']} 录用论文匿名对比",
            "card_foot": f"P-Accept 盲审评估 · 评审模型：{vm['model']} · {today_str}",
            "s1_t": "相对优势",
            "s1_s": "相对录用论文的亮点",
            "s2_t": "优先修改项",
            "s2_s": "投稿前最值得补强的关键点",
            "s3_t": "委员会讨论预测",
            "s3_s": "支持理由与核心拒稿风险",
            "champ_h": "支持理由",
            "flaw_h": "核心拒稿风险",
            "fb_note": (
                f"说明：“录用概率”估计论文通过 {vm['venue']} 共识质量门槛的概率（基于该会议 {pi_pct:.1f}% 历史录用率校准）；"
                f"“单次抽签概率”则包含人工审稿人随机分配带来的单次投稿波动。所有作者、单位与会议标识均在离线打分前自动脱敏清除。"
            ),
        }
        if is_zh
        else {
            "html_lang": "en",
            "doc_title": f"P-Accept Review — {vm['title']}",
            "part1": "Part I &nbsp;·&nbsp; Review Card",
            "part2": "Part II &nbsp;·&nbsp; Review Feedback",
            "verdict_eye": "Standing Verdict",
            "prob_eye": "Acceptance Probability",
            "range_lbl": "90% range: ",
            "ss_lbl": "Single-shot odds: ",
            "venue_avg_lbl": "Venue avg: ",
            "profile_h2": "Peer-Anchored Profile",
            "profile_sub": f"Blindly ranked against {vm['k_refs']} accepted {vm['venue']} papers",
            "card_foot": f"P-Accept Blind Review · Evaluator: {vm['model']} · {today_str}",
            "s1_t": "Strengths",
            "s1_s": "Where this draft outperforms accepted peers",
            "s2_t": "Priority Revisions",
            "s2_s": "Highest-leverage changes before submission",
            "s3_t": "Committee Forecast",
            "s3_s": "Likely advocate defense and rejection risk",
            "champ_h": "Champion Case",
            "flaw_h": "Primary Rejection Risk",
            "fb_note": (
                f"Acceptance Probability estimates whether the manuscript clears {vm['venue']}'s consensus quality bar "
                f"(calibrated to its {pi_pct:.1f}% historical acceptance rate), while Single-Shot Odds reflects the noisier "
                f"outcome of a single submission after human reviewer randomness. All author and venue identifiers were stripped before offline scoring."
            ),
        }
    )

    adjusted = vm["adjusted"]
    show_adjustment = adjusted is not None
    headline = adjusted * 100 if show_adjustment else p_main
    prob_meta = (
        f"{txt['range_lbl']}<strong>{lo_main:.1f}%–{hi_main:.1f}%</strong><br/>"
        f"{txt['ss_lbl']}<strong>{p_ss:.1f}%</strong> &nbsp;·&nbsp; {txt['venue_avg_lbl']}{pi_pct:.1f}%"
    )
    if show_adjustment:
        txt["prob_eye"] = "调整后录用概率" if is_zh else "Adjusted P(accept)"
        if vm["adjustment"].get("experimental"):
            txt["prob_eye"] += " · 实验性估计" if is_zh else " · Experimental"
        first = vm["first_committee"]
        prob_meta = (
            f"第一阶段估计 <strong>{first:.1%}</strong><br/>会议录用率 {pi_pct:.1f}%" if is_zh else
            f"First estimate <strong>{first:.1%}</strong><br/>Venue rate {pi_pct:.1f}%"
        )
        card_summary = (
            f"原始共识水平 {p_main:.1f}%（90% 区间 {lo_main:.1f}%–{hi_main:.1f}%） · 原始单次录用概率 {p_ss:.1f}%"
            if is_zh else
            f"Original merit {p_main:.1f}% (90% range {lo_main:.1f}%–{hi_main:.1f}%) · Original committee estimate {p_ss:.1f}%"
        )
        adj = vm["adjustment"]
        if adj.get("model"):
            note = (
                f"根据 ICLR 2025 的 {adj['n_decisions']} 篇论文的决定校准，其中 {adj['n_accepted']} 篇获录用。"
                "其他年份和会议沿用该校准。尚无充分证据表明调整后预测更准确。" if is_zh else
                f"The fit used {adj['n_decisions']} ICLR 2025 decisions ({adj['n_accepted']} accepted). "
                "Other years and venues use the same fit. A gain in predictive accuracy remains unproven."
            )
        elif adj.get("oral_used"):
            note = ("当前配置使用未经校准的原始对比分数，调整结果仅供探索。" if is_zh else
                    "This exploratory estimate uses the raw oral score without a model-specific fit.")
        else:
            note = "当前模型或配置未经单独校准。 " if is_zh else "No separate calibration for this model or configuration. "
        txt["fb_note"] = (
            "调整后录用概率估计单次投稿结果。原始共识水平和评级保留不变，90% 区间仅适用于原始共识水平。"
            if is_zh else "Adjusted P(accept) estimates the chance of acceptance by one review committee. "
            "The verdict and 90% range describe original merit. "
        ) + note

    method_note = f'<p class="fb-note">{html.escape(txt["fb_note"])}</p>'
    return f"""<!DOCTYPE html>
<html lang="{txt['html_lang']}">
<head>
<meta charset="utf-8" />
<title>{html.escape(txt['doc_title'])}</title>
<style>
  @page {{
    size: Letter;
    margin: 0.54in 0.66in 0.50in 0.66in;
    @bottom-right {{
      content: counter(page, decimal-leading-zero);
      font: 8.8pt {sans_font};
      color: {INK["light"]};
    }}
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: {INK['paper']};
    color: {INK['body']};
    font-family: {sans_font};
    font-size: 10.6pt;
    line-height: 1.52;
    font-variant-numeric: tabular-nums;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}

  .page-break {{
    page-break-before: always;
    break-before: page;
  }}

  /* =========================================================
     PART I — THE REVIEW CARD (Clean, Brief, Editorial)
     ========================================================= */
  .top-rule {{
    border-top: 1.8px solid {INK['black']};
    padding-top: 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 24px;
  }}
  .part-tag {{
    font-size: 8.6pt;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: {INK['muted']};
  }}
  .top-right {{
    font-size: 9pt;
    color: {INK['muted']};
    display: flex;
    align-items: center;
    gap: 14px;
  }}
  .venue-strong {{
    font-weight: 700;
    color: {INK['black']};
    letter-spacing: 0.04em;
  }}
  .status-dot {{
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    margin-right: 5px;
    vertical-align: middle;
  }}

  .override-note {{
    border-top: 1px solid {INK['crimson']};
    border-bottom: 1px solid {INK['crimson']};
    padding: 7px 0;
    margin-bottom: 18px;
    font-size: 9.5pt;
    color: {INK['crimson']};
  }}

  .paper-title {{
    font-family: {serif_font};
    font-size: 19pt;
    font-weight: 700;
    line-height: 1.28;
    letter-spacing: -0.01em;
    color: {INK['black']};
    margin-bottom: 22px;
  }}

  /* Single subtle editorial card frame with refined 6px radius */
  .review-card {{
    background: {INK['tint']};
    border: 1px solid {INK['rule']};
    border-radius: 6px;
    padding: 24px 26px 22px 26px;
    margin-bottom: 28px;
  }}
  .card-hero {{
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 24px;
    padding-bottom: 20px;
    border-bottom: 1px solid {INK['rule']};
    margin-bottom: 18px;
  }}
  .card-left {{
    flex: 1.25;
  }}
  .eyebrow {{
    font-size: 8.6pt;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: {INK['light']};
    margin-bottom: 6px;
  }}
  .verdict-display {{
    font-family: {display_font};
    font-size: 31pt;
    font-weight: 700;
    line-height: 1.08;
    letter-spacing: -0.02em;
  }}
  .card-divider {{
    width: 1px;
    height: 74px;
    background: {INK['rule']};
  }}
  .card-right {{
    flex: 0.95;
  }}
  .card-right .eyebrow {{
    letter-spacing: 0.04em;
  }}
  .prob-display {{
    font-family: 'Lato', 'Liberation Sans', sans-serif;
    font-size: 38pt;
    font-weight: 700;
    line-height: 0.96;
    letter-spacing: -0.03em;
    color: {INK['black']};
    margin-bottom: 7px;
  }}
  .prob-meta {{
    font-size: 9.4pt;
    color: {INK['muted']};
    line-height: 1.52;
  }}
  .prob-meta strong {{
    color: {INK['black']};
    font-weight: 600;
  }}

  .scale-wrap {{
    margin-bottom: 16px;
  }}

  .card-summary {{
    font-family: {serif_font};
    font-size: 11pt;
    line-height: 1.62;
    color: {INK['body']};
    padding-top: 14px;
    border-top: 1px solid {INK['rule_soft']};
  }}
  .part-one .top-rule {{ margin-bottom: 16px; }}
  .part-one .paper-title {{ font-size: 17pt; margin-bottom: 16px; overflow-wrap: anywhere; }}
  .part-one .review-card {{ margin-bottom: 22px; padding: 19px 22px 15px; }}
  .part-one .card-hero {{ padding-bottom: 14px; margin-bottom: 12px; align-items: center; }}
  .part-one .verdict-display {{ font-size: 26pt; }}
  .part-one .card-summary, .panel-missing {{
    font: 9pt/1.45 {sans_font}; color: {INK["muted"]}; padding-top: 9px;
  }}
  .panel-missing {{ padding: 6px 0 10px; }}
  .standing-panel {{
    display: grid; grid-template-columns: 1.26fr 1.1fr 1fr; gap: 12px;
    border-top: 1px solid {INK['rule']}; padding: 12px 0;
  }}
  .panel-label {{ color: {INK['muted']}; font-size: 9pt; }}
  .standing-panel strong {{ font-size: 15pt; color: {INK['navy']}; }}
  .oral-table {{ width: 100%; font-size: 9.2pt; border-collapse: collapse; margin-bottom: 7px; }}
  .oral-table th {{ color: {INK['muted']}; font-size: 8.3pt; font-weight: 600; text-align: left; }}
  .oral-table td, .oral-table th {{ border-bottom: 1px solid {INK['rule_soft']}; padding: 5px 0; }}
  .oral-table :is(td, th):not(:first-child) {{ white-space: nowrap; padding-left: 10px; text-align: center; }}
  .oral-table :is(td, th):last-child {{ text-align: right; font-weight: 600; }}

  /* Minimalist Tufte Profile Block */
  .profile-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    border-bottom: 1px solid {INK['black']};
    padding-bottom: 6px;
    margin-bottom: 14px;
  }}
  .profile-head h2 {{
    font-size: 9.4pt;
    font-weight: 700;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: {INK['black']};
  }}
  .profile-head span {{
    font-size: 9.2pt;
    color: {INK['muted']};
  }}

  .card-footer {{
    margin-top: 16px;
    padding-top: 10px;
    border-top: 1px solid {INK['rule']};
    display: flex;
    justify-content: space-between;
    font-size: 8.8pt;
    color: {INK['light']};
  }}

  /* =========================================================
     PART II — REVIEW FEEDBACK (Asymmetric Swiss Print Grid)
     ========================================================= */
  .part-two .top-rule {{
    margin-bottom: 14px;
  }}
  .fb-lead {{
    font-family: {serif_font};
    font-size: 13.5pt;
    font-weight: 700;
    color: {INK['black']};
    margin-bottom: 12px;
    line-height: 1.3;
  }}

  .ed-row {{
    display: flex;
    gap: 24px;
    padding: 9px 0;
    border-top: 1px solid {INK['rule']};
  }}
  .ed-row-keep {{
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .ed-row:first-of-type {{
    border-top: 1.4px solid {INK['black']};
  }}
  .ed-left {{
    width: 142px;
    flex-shrink: 0;
  }}
  .ed-num {{
    font-family: 'Liberation Mono', Consolas, monospace;
    font-size: 9pt;
    font-weight: 700;
    color: {INK['light']};
    margin-bottom: 2px;
  }}
  .ed-title {{
    font-family: {serif_font};
    font-size: 12pt;
    font-weight: 700;
    color: {INK['black']};
    line-height: 1.28;
    margin-bottom: 4px;
  }}
  .ed-sub {{
    font-size: 8.8pt;
    line-height: 1.4;
    color: {INK['light']};
  }}
  .ed-right {{
    flex: 1;
    min-width: 0;
  }}

  .ed-bullets {{
    list-style: none;
  }}
  .ed-bullets li {{
    position: relative;
    padding-left: 16px;
    margin-bottom: 5px;
    font-size: 9.9pt;
    line-height: 1.48;
  }}
  .ed-bullets li::before {{
    content: "—";
    position: absolute;
    left: 0;
    color: {INK['light']};
  }}
  .ed-bullets li:last-child {{ margin-bottom: 0; }}

  .rev-list {{
    list-style: none;
  }}
  .rev-list li {{
    display: flex;
    gap: 10px;
    margin-bottom: 5px;
    font-size: 9.9pt;
    line-height: 1.48;
  }}
  .rev-list li:last-child {{ margin-bottom: 0; }}
  .rev-num {{
    font-family: 'Liberation Mono', Consolas, monospace;
    font-weight: 700;
    color: {INK['black']};
    flex-shrink: 0;
  }}

  .committee-block {{
    margin-bottom: 9px;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .committee-block:last-child {{ margin-bottom: 0; }}
  .committee-head {{
    font-size: 10.1pt;
    font-weight: 700;
    color: {INK['black']};
    margin-bottom: 2px;
  }}
  .committee-tag {{
    font-weight: 400;
    color: {INK['muted']};
    font-style: {"normal" if is_zh else "italic"};
    margin-left: 4px;
  }}
  .committee-body {{
    font-size: 9.9pt;
    line-height: 1.48;
    color: {INK['body']};
  }}

  .duel-item {{
    padding-bottom: 11px;
    margin-bottom: 11px;
    border-bottom: 1px solid {INK['rule_soft']};
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .duel-item:last-child {{
    border-bottom: none;
    padding-bottom: 0;
    margin-bottom: 0;
  }}
  .duel-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin-bottom: 4px;
  }}
  .duel-peer {{
    font-size: 10pt;
    font-weight: 700;
    color: {INK['black']};
  }}
  .duel-score {{
    display: flex;
    align-items: center;
    gap: 7px;
    font-size: 9.2pt;
    white-space: nowrap;
  }}
  .duel-body {{
    font-size: 9.8pt;
    line-height: 1.48;
    color: {INK['body']};
  }}

  .ref-list {{
    list-style: none;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 5px 16px;
  }}
  .ref-list li {{
    display: flex;
    gap: 7px;
    font-size: 8.9pt;
    line-height: 1.38;
    color: {INK['muted']};
  }}
  .ref-n {{
    font-family: 'Liberation Mono', Consolas, monospace;
    color: {INK['light']};
    flex-shrink: 0;
  }}

  .fb-note {{
    break-inside: avoid;
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px solid {INK['rule']};
    font-size: 8.6pt;
    line-height: 1.48;
    color: {INK['light']};
  }}
</style>
</head>
<body>

<!-- ==================== PART I: REVIEW CARD ==================== -->
<div class="part-one">
  <header class="top-rule">
    <span class="part-tag">{txt['part1']}</span>
    <span class="top-right">
      <span class="venue-strong">{html.escape(vm['venue_label'])}</span>
      <span><span class="status-dot" style="background:{status_dot};"></span>{html.escape(status_txt)}</span>
    </span>
  </header>

  {override_note}

  <h1 class="paper-title">{html.escape(vm['title'])}</h1>

  <section class="review-card">
    <div class="card-hero">
      <div class="card-left">
        <div class="eyebrow">{txt['verdict_eye']}</div>
        <div class="verdict-display" style="color:{accent};">{html.escape(tier_label)}</div>
      </div>
      <div class="card-divider"></div>
      <div class="card-right">
        <div class="eyebrow">{txt['prob_eye']}</div>
        <div class="prob-display">{headline:.1f}%</div>
        <div class="prob-meta">{prob_meta}</div>
      </div>
    </div>

    <div class="scale-wrap">{scale_svg}</div>

    {panel_card}
    <p class="card-summary">{html.escape(card_summary)}</p>
  </section>

  <section>
    <div class="profile-head">
      <h2>{txt['profile_h2']}</h2>
      <span>{html.escape(txt['profile_sub'])}</span>
    </div>
    {dotplot_svg}
  </section>

  {method_note}
  <footer class="card-footer">
    <span>{html.escape(txt['card_foot'])}</span>
  </footer>
</div>

<!-- ==================== PART II: REVIEW FEEDBACK ==================== -->
<div class="part-two page-break">
  <header class="top-rule">
    <span class="part-tag">{txt['part2']}</span>
    <span class="top-right">
      <span class="venue-strong">{html.escape(vm['venue_label'])}</span>
      <span>{today_str}</span>
    </span>
  </header>

  <div class="fb-lead">{html.escape(vm['title'])}</div>

  <section class="ed-row">
    <div class="ed-left">
      <div class="ed-num">01</div>
      <div class="ed-title">{txt['s1_t']}</div>
      <div class="ed-sub">{txt['s1_s']}</div>
    </div>
    <div class="ed-right">
      <ul class="ed-bullets">{strength_li}</ul>
    </div>
  </section>

  <section class="ed-row">
    <div class="ed-left">
      <div class="ed-num">02</div>
      <div class="ed-title">{txt['s2_t']}</div>
      <div class="ed-sub">{txt['s2_s']}</div>
    </div>
    <div class="ed-right">
      <ol class="rev-list">{weakness_li}</ol>
    </div>
  </section>

  <section class="ed-row ed-row-keep">
    <div class="ed-left">
      <div class="ed-num">03</div>
      <div class="ed-title">{txt['s3_t']}</div>
      <div class="ed-sub">{txt['s3_s']}</div>
    </div>
    <div class="ed-right">
      <div class="committee-block">
        <div class="committee-head">{txt['champ_h']} <span class="committee-tag">({html.escape(champ_s)})</span></div>
        <p class="committee-body">{champ_r}</p>
      </div>
      <div class="committee-block">
        <div class="committee-head">{txt['flaw_h']} <span class="committee-tag">({html.escape(flaw_s)})</span></div>
        <p class="committee-body">{flaw_r}</p>
      </div>
    </div>
  </section>

  {pw_section_html}
  {panel_detail}
  {ref_section_html}
</div>

</body>
</html>
"""


def _render_via_chrome(html_str: str, out_pdf: Path, chrome_bin: str) -> None:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="p_accept_pdf_") as td:
        hp = Path(td) / "report.html"
        hp.write_text(html_str, encoding="utf-8")
        generated = Path(td) / "printed.pdf"
        subprocess.run(
            [
                chrome_bin,
                "--headless=new",
                "--disable-gpu",
                "--disable-extensions",
                "--disable-background-networking",
                f"--user-data-dir={Path(td) / 'profile'}",
                "--no-pdf-header-footer",
                f"--print-to-pdf={generated}",
                hp.as_uri(),
            ],
            check=True,
            timeout=60,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if not generated.is_file() or not generated.read_bytes().startswith(b"%PDF-"):
            raise OSError("Browser did not produce a PDF.")
        shutil.copyfile(generated, out_pdf)


def _render_via_matplotlib(payload: dict[str, Any], out_pdf: Path, *, lang: str = "en") -> None:
    """Pure-Python Matplotlib PdfPages fallback (2-part editorial layout, no Chromium required)."""
    import textwrap

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.font_manager import FontProperties, findfont
    from matplotlib.patches import Circle, FancyBboxPatch
    from matplotlib.textpath import TextToPath

    vm = _extract_normalized_metrics(payload)
    pos = vm["pos"]
    tier_idx = int(pos["tier_index"])
    accent = _verdict_color(tier_idx)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    zh = lang == "zh"
    family = "DejaVu Sans"
    if zh:
        for name in ("Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC", "SimHei", "WenQuanYi Zen Hei"):
            try:
                findfont(name, fallback_to_default=False)
            except ValueError:
                continue
            family = name
            break
        else:
            # Keep the fallback legible on machines with no Chinese glyphs.
            zh = False
    with matplotlib.rc_context({"font.family": family}), PdfPages(str(out_pdf)) as pdf:
        glyphs = TextToPath()

        def wrap_print(text, columns, inches, size, font, weight="normal"):
            """Wrap by rendered width as well as character count, including unspaced CJK."""
            prop = FontProperties(family=[font], size=size, weight=weight)
            max_points = inches * 72
            while True:
                lines = textwrap.wrap(text, width=columns)
                widest = max((glyphs.get_text_width_height_descent(s, prop, False)[0] for s in lines), default=0)
                if widest <= max_points or columns <= 1:
                    return lines
                columns = max(1, min(columns - 1, int(columns * max_points / widest)))

        # Part I: Review Card
        fig = plt.figure(figsize=(8.5, 11.0), facecolor=INK["paper"])
        ax = fig.add_axes([0, 0, 1, 1], facecolor=INK["paper"])
        ax.set_xlim(0, 8.5)
        ax.set_ylim(0, 11.0)
        ax.axis("off")

        ax.plot([0.68, 7.82], [10.35, 10.35], color=INK["black"], linewidth=1.6)
        ax.text(0.68, 10.12, "第一部分  ·  评审概览卡" if zh else "PART I  ·  REVIEW CARD", fontsize=8.5, fontweight="bold", color=INK["muted"])
        peer_label = f"{vm['k_refs']} 篇录用论文" if zh else f"{vm['k_refs']} accepted peers"
        ax.text(7.82, 10.12, f"{vm['venue_label']}  ·  {peer_label}", fontsize=9, fontweight="bold", color=INK["black"], ha="right")

        title_font = family if zh and re.search(r"[\u3400-\u9fff]", vm["title"]) else "serif"
        title_wrapped = "\n".join(wrap_print(vm["title"], 54, 7.14, 16, title_font, "bold")[:2])
        ax.text(0.68, 9.75, title_wrapped, fontsize=16, fontweight="bold", family=title_font,
                color=INK["black"], va="top", parse_math=False)

        # Subtle rounded Review Card frame
        ax.add_patch(FancyBboxPatch((0.68, 6.25), 7.14, 2.75, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor=INK["tint"], edgecolor=INK["rule"], linewidth=0.9))
        ax.text(0.95, 8.74, "综合定位" if zh else "STANDING VERDICT", fontsize=8, fontweight="bold", color=INK["light"])
        label = _ZH_TIER_LABELS.get(pos["label"], pos["label"]) if zh else pos["label"]
        ax.text(0.95, 8.12, label, fontsize=21 if len(label) > 14 else 25, fontweight="bold", family=family if zh else "serif", color=accent)
        ax.plot([4.55, 4.55], [7.88, 8.82], color=INK["rule"], linewidth=0.9)
        adjusted = vm["adjusted"]
        if adjusted is not None:
            headline = "调整后录用概率" if zh else "Adjusted P(accept)"
            if vm["adjustment"].get("experimental"):
                headline += " · 实验性估计" if zh else " · Experimental"
            meta = (f"第一阶段 {vm['first_committee']:.1%} · 会议录用率 {vm['pi_v']:.1%}" if zh else
                    f"First estimate {vm['first_committee']:.1%} · Venue rate {vm['pi_v']:.1%}")
        else:
            headline = "录用概率" if zh else "ACCEPTANCE PROBABILITY"
            meta = f"90% range: {vm['lo_main']:.1%}–{vm['hi_main']:.1%}  |  Single-shot: {vm['p_ss']:.1%}"
        ax.text(4.82, 8.74, headline, fontsize=8, fontweight="bold", color=INK["light"])
        ax.text(4.82, 8.15, f"{(adjusted if adjusted is not None else vm['p_main']):.1%}", fontsize=30, fontweight="bold", color=INK["black"])
        ax.text(4.82, 7.82, meta, fontsize=8.1, color=INK["muted"])
        ax.plot([0.95, 7.55], [7.55, 7.55], color=INK["rule_soft"], linewidth=0.8)

        summary = textwrap.fill(
            f"{pos['summary']} Ranked #{vm['overall_rank']:.1f} of {vm['k_refs']+1} against accepted {vm['venue']} papers ({pos['lift_vs_prior']:.2f}x the {vm['pi_v']*100:.1f}% venue rate).",
            width=84,
        )
        if adjusted is not None:
            comparison = oral_summary(vm["oral"], lang="zh" if zh else "en")
            fit = vm["adjustment"]
            if fit.get("model"):
                source = (f"ICLR 2025 校准 · {fit['n_decisions']} 篇论文，{fit['n_accepted']} 篇录用" if zh else
                          f"ICLR 2025 calibration · {fit['n_decisions']} decisions, {fit['n_accepted']} accepted")
            else:
                source = "当前配置未经单独校准" if zh else "No separate calibration for this configuration"
            merit = "原始共识水平" if zh else "Original merit"
            committee = "原始单次录用概率" if zh else "Original committee"
            original = (f"{merit} {vm['p_main']:.1%} (90% · {vm['lo_main']:.1%}–{vm['hi_main']:.1%})"
                        f"   ·   {committee} {vm['p_ss']:.1%}")
            ax.text(0.95, 7.23, comparison or source, fontsize=10, fontweight="bold", color=INK["navy"])
            ax.text(0.95, 6.88, original, fontsize=9, color=INK["body"])
            if comparison:
                ax.text(0.95, 6.56, source, fontsize=8.5, color=INK["muted"])
        else:
            ax.text(0.95, 7.34, summary, fontsize=10, family="serif", color=INK["body"], va="top", linespacing=1.45)

        # Minimalist dot-plot
        ax.text(0.68, 5.75, "多维度同行站位" if zh else "PEER-ANCHORED PROFILE", fontsize=9.2, fontweight="bold", color=INK["black"])
        ax.plot([0.68, 7.82], [5.62, 5.62], color=INK["black"], linewidth=1.0)
        dims = [d for d in vm["active_dims"] if d != "overall"] + (["overall"] if "overall" in vm["active_dims"] else [])
        x0, plen = 2.25, 4.15
        ax.plot([x0 + 0.5 * plen] * 2, [2.15, 5.30], color="#C7C2B8", linestyle="--", linewidth=0.9)
        ax.text(x0 + 0.5 * plen, 5.38, "录用中位数" if zh else "Accepted Median", fontsize=8.2, ha="center", color=INK["muted"])
        y_cur = 5.02
        for dim in dims:
            pct = max(0.0, min(1.0, float(vm["dim_pcts"][dim])))
            mr = float(vm["dim_ranks"].get(dim, 0.0))
            is_ov = dim == "overall"
            dx = x0 + pct * plen
            dim_label = _ZH_DIM_LABELS.get(dim, dim) if zh else dim.replace("_", " ").title()
            ax.text(0.68, y_cur, dim_label, fontsize=10, fontweight=("bold" if is_ov else "normal"), va="center", color=INK["black"])
            ax.plot([x0, x0 + plen], [y_cur, y_cur], color=INK["rule_soft"], linewidth=2.0)
            ax.plot([x0, dx], [y_cur, y_cur], color=(accent if is_ov else "#57534E"), linewidth=(2.2 if is_ov else 1.5))
            ax.add_patch(Circle((dx, y_cur), radius=(0.085 if is_ov else 0.065), facecolor=(accent if is_ov else INK["black"]), edgecolor="none", zorder=3))
            ax.text(6.62, y_cur, f"#{mr:.1f}/{vm['k_refs']+1}", fontsize=9, family="monospace", va="center", color=INK["black"])
            ax.text(7.82, y_cur, f"{int(round(pct*100))}%", fontsize=9, family="monospace", va="center", ha="right", color=INK["muted"])
            y_cur -= 0.48

        audit = payload.get("protocol_audit") or {}
        sources = format_peer_provenance(audit.get("provenance_counts") or {}, lang="zh" if zh else "en")
        if sources:
            label = "参考论文来源" if zh else "Reference Pool Sources"
            ax.text(0.68, 1.48, f"{label} · {sources}", fontsize=8.5, color=INK["muted"])

        ax.plot([0.68, 7.82], [1.15, 1.15], color=INK["rule"], linewidth=0.8)
        ax.text(0.68, 0.90, f"P-Accept Blind Review · Evaluator: {vm['model']}", fontsize=8.5, color=INK["light"])
        ax.text(7.82, 0.90, "01", fontsize=8.5, color=INK["light"], ha="right")
        pdf.savefig(fig, facecolor=INK["paper"])
        plt.close(fig)

        # Split long reviews at paragraph boundaries; fixed page coordinates
        # used to hide the committee forecast when the model gave more detail.
        dos = vm["dossier"]
        champ, flaw = ("支持理由", "拒稿风险") if zh else ("Champion case", "Rejection risk")
        sections = [
            ("相对优势" if zh else "Strengths",
             [f"—  {s}" for s in (dos.get("key_strengths") or [])[:4]]),
            ("优先修改项" if zh else "Priority\nrevisions",
             [f"{i}.  {s}" for i, s in enumerate((dos.get("key_weaknesses_and_gaps") or [])[:4], 1)]),
            ("评审预测" if zh else "Committee\nforecast", [
                f"{champ} ({dos.get('champion_strength', '—')}) · {dos.get('champion_reason', '—')}",
                f"{flaw} ({dos.get('fatal_flaw_severity', '—')}) · {dos.get('fatal_flaw_reason', '—')}",
            ]),
        ]
        oral = vm["oral"]
        if oral.get("status") == "scored":
            entries = [
                "本稿在前 / 在后。正分代表本稿胜出，交换顺序后结果相反时计为平局。" if zh else
                "Margins show this draft first / second. Positive values favor this draft. A split decision counts as a tie."
            ]
            for r, d in zip(oral["references"], oral["pairwise"]["anchor_details"]):
                tier = ("口头报告" if r["tier"] == "oral" else "获奖") if zh else r["tier"].title()
                outcome = {"WIN": "胜", "TIE": "平", "LOSS": "负"}[d["outcome"]] if zh else d["outcome"].title()
                entries.append(f"{tier} · {order_margins(d)} · {outcome}   {r.get('title') or r['paper_id']}")
            entries.append(_oral_explanation(zh))
            sections.append(("口头及获奖论文" if zh else "Oral and\naward papers", entries))

        def feedback_page(number):
            page = plt.figure(figsize=(8.5, 11.0), facecolor=INK["paper"])
            axes = page.add_axes([0, 0, 1, 1], xlim=(0, 8.5), ylim=(0, 11.0))
            axes.axis("off")
            axes.plot([0.68, 7.82], [10.35, 10.35], color=INK["black"], linewidth=1.6)
            heading = "第二部分  ·  详细评审意见" if zh else "PART II  ·  REVIEW FEEDBACK"
            axes.text(0.68, 10.12, heading, fontsize=8.5, fontweight="bold", color=INK["muted"])
            axes.text(7.82, 10.12, vm["venue_label"], fontsize=9, fontweight="bold", ha="right")
            axes.text(7.82, 0.60, f"{number:02d}", fontsize=8.5, color=INK["light"], ha="right")
            return page, axes

        number, y = 2, 9.85
        page, axes = feedback_page(number)
        for idx, (name, items) in enumerate(sections, 1):
            new_section = True
            for item in items:
                lines = wrap_print(item, 70, 5.4, 9.2, family)
                while lines:
                    count = min(44, len(lines))
                    height = 0.18 * count + 0.12
                    if y - height - (0.26 if new_section else 0) < 0.9:
                        pdf.savefig(page)
                        plt.close(page)
                        number += 1
                        page, axes = feedback_page(number)
                        new_section, y = True, 9.85
                    if new_section:
                        axes.plot([0.68, 7.82], [y, y], color=INK["rule"], linewidth=0.9)
                        y -= 0.23
                        axes.text(0.68, y, f"{idx:02d}  {name}", fontsize=10, fontweight="bold", va="top")
                        new_section = False
                    axes.text(2.35, y, "\n".join(lines[:count]), fontsize=9.2, color=INK["body"],
                              va="top", parse_math=False)
                    y -= height
                    lines = lines[count:]
            y -= 0.12
        pdf.savefig(page)
        plt.close(page)


def render_report_pdf(
    payload: dict[str, Any],
    out_pdf: str | Path,
    *,
    engine: str = "auto",
    lang: str = "en",
) -> str:
    """Render an evaluation report payload into a 2-part editorial print PDF ('en' or 'zh')."""
    out_path = Path(out_pdf)
    chrome_bin = _find_chrome_binary() if engine in ("auto", "chrome") else None
    if engine == "chrome" and not chrome_bin:
        raise RuntimeError("Requested engine='chrome' but no Chrome/Chromium binary was found on PATH.")
    if chrome_bin and engine in ("auto", "chrome"):
        html_str = build_report_html(payload, lang=lang)
        try:
            _render_via_chrome(html_str, out_path, chrome_bin)
        except (OSError, subprocess.SubprocessError):
            if engine == "chrome":
                raise
        else:
            return "chrome"
    _render_via_matplotlib(payload, out_path, lang=lang)
    return "matplotlib"

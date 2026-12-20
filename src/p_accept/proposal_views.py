"""Zero-LLM decision-oriented Markdown views for P-Accept v4_1p proposal records."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _collect_status_flags(bracket: Mapping[str, Any], min_block: Mapping[str, Any]) -> str:
    flags: list[str] = []
    if bracket.get("upside_required"):
        flags.append("[UPSIDE-REQUIRED]")
    if min_block.get("anchor_type") == "unanchored":
        flags.append("[UNANCHORED DELTA]")
    if bracket.get("exploratory_no_delta"):
        flags.append("[EXPLORATORY: NO DELTA]")
    return " · ".join(flags) if flags else "None"


def _render_q1_lines(record: Mapping[str, Any]) -> list[str]:
    bracket = record.get("value_bracket") or {}
    min_block = bracket.get("min_success_at_delta") or {}
    realized = bracket.get("realized") or {}
    lines = ["1. **What this adds beyond the closest matched papers (Q1)**"]
    if bracket.get("exploratory_no_delta"):
        lines.append("   - No `min_effect_delta` provided; showing nearest-peer differences and probe suggestions without an anchor pass verdict.")
    else:
        duels = min_block.get("anchor_duels") or {}
        lines.append(
            f"   - If experiments hit `delta={min_block.get('delta')}`: anchor duels "
            f"`low={duels.get('low')}`, `mid={duels.get('mid')}`, `high={duels.get('high')}`."
        )
        nearest_duels = min_block.get("nearest_peer_duels") or ()
        if nearest_duels:
            near_txt = ", ".join(f"{row.get('peer_id')}={row.get('outcome')}" for row in nearest_duels)
            lines.append(f"   - Nearest-peer duels: `{near_txt}`.")
        if bracket.get("upside_required"):
            low_outcome = duels.get("low")
            if low_outcome == "win":
                lines.append(
                    "   - **Warning:** hitting `delta` alone clears only the `low` floor, not the Gate 4.5 `mid` bar; "
                    "stop as a diagnostic note unless realized effects exceed the upside threshold."
                )
            else:
                lines.append(
                    f"   - **Warning:** at `delta`, this candidate did not clear the `low` anchor (`low={low_outcome}`) "
                    "and relies on the `consequential_diagnostic` path; treat as a diagnostic probe unless realized effects exceed the upside threshold."
                )
    if realized.get("applicable"):
        r_duels = realized.get("anchor_duels") or {}
        lines.append(
            f"   - Realized standing (`{realized.get('regime')}`): pos=`{realized.get('listwise_pos')}`, "
            f"duels `low={r_duels.get('low')}`, `mid={r_duels.get('mid')}`, `high={r_duels.get('high')}`."
        )
    for row in (record.get("ledger_snapshot") or {}).get("comparisons_status") or ():
        if row.get("evidence_status") == "measured":
            lines.append(
                f"   - Experiment `{row.get('exp_id')}` comparison: **`CLOSED: measured {row.get('measured_effect')} vs delta={min_block.get('delta')}`** "
                f"(gate_b=`{row.get('gate_b_state')}`)."
            )
        else:
            lines.append(f"   - Experiment `{row.get('exp_id')}` baseline comparison: **`OPEN (planned)`** (no measured artifact provided).")
    return lines


def _render_q2_lines(record: Mapping[str, Any]) -> list[str]:
    lines = ["", "2. **Strongest surviving objection even if planned experiments succeed (Q2)**"]
    objection = record.get("surviving_objection")
    if objection:
        lines.append(
            f"   - **`[{objection.get('verdict')} | {objection.get('charge_type')} | "
            f"addressable={objection.get('addressable_by_experiment')}]`**: {objection.get('statement', '')}"
        )
    else:
        lines.append("   - No surviving conditional value (`V | H=1`) objection verified.")
    return lines


def _render_q3_lines(record: Mapping[str, Any]) -> list[str]:
    lines = ["", "3. **Cheapest discriminating probe and reconsider criteria (Q3)**"]
    probes = record.get("probe_targets") or ()
    if not probes:
        lines.append("   - No admissible discriminating probe specified yet (`HOLD_FIX_PROBE`).")
        return lines
    retired_ids = set((record.get("delta_report") or {}).get("retired_probe_targets") or ())
    for idx, probe in enumerate(probes, start=1):
        preds = probe.get("predictions") or {}
        retired_tag = " **[RETIRED by measured artifact]**" if (probe.get("exp_id") and probe.get("exp_id") in retired_ids) else ""
        lines.append(
            f"   - **`PB-{idx}`**{retired_tag} (`{probe.get('probe_kind')}`, cost=`{probe.get('cost_tier')}`, "
            f"leverage=`{probe.get('decision_flip_leverage')}`, admissible=`{probe.get('admissible')}`): "
            f"assumption=`{probe.get('assumption')}` | H0={preds.get('H0')} | H1={preds.get('H1')} | H2={preds.get('H2')} — "
            f"reconsider if {probe.get('reconsider_if')}."
        )
    return lines


def _render_delta_lines(record: Mapping[str, Any]) -> list[str]:
    delta_rep = record.get("delta_report") or {}
    if not delta_rep.get("present"):
        return []
    lines = [
        "",
        "4. **Two-pass delta summary (`delta_report`)**",
        f"   - New measured entries: `{delta_rep.get('new_measured_entry_ids')}`; "
        f"resolved objections: `{delta_rep.get('objections_resolved')}`; "
        f"retired probes: `{delta_rep.get('retired_probe_targets')}`.",
        f"   - Bracket shift: `{delta_rep.get('bracket_shift_summary')}`.",
    ]
    if delta_rep.get("measured_vs_delta_summary"):
        lines.append(f"   - Measured vs delta: {delta_rep['measured_vs_delta_summary']}")
    return lines


def render_proposal_markdown_report(record: Mapping[str, Any]) -> str:
    """Render the concise Hentilix Q1/Q2/Q3 Markdown view directly from a ProposalRecord."""
    bracket = record.get("value_bracket") or {}
    null_block = bracket.get("null_diagnostic") or {}
    min_block = bracket.get("min_success_at_delta") or {}
    peer_set = record.get("peer_set") or {}
    header = [
        f"### Idea Check Summary ({record.get('routing_decision')} · Uncalibrated · engine={record.get('engine')})",
        f"> Status: NOT calibrated P(Accept). Ranked against {peer_set.get('k_total', 0)} frozen "
        f"{peer_set.get('venue', '')}-{peer_set.get('year', '')} peers (`{str(peer_set.get('peer_set_digest', ''))[:12]}`).",
        f"> Sensitivity Span: `[π_null_diagnostic: {null_block.get('listwise_pos', 'N/A')} "
        f"<--> π_min_success(delta={min_block.get('delta')}): {min_block.get('listwise_pos', 'N/A')}]`",
        f"> Flags: {_collect_status_flags(bracket, min_block)}",
        "",
    ]
    if record.get("rhetoric_retry_warning"):
        header.insert(4, f"> Warning: [RHETORIC-RETRY] {record['rhetoric_retry_warning']}")
    appendix = [
        "",
        "<details><summary>Audit Appendix (Raw Ordinal Positions & Dispersion)</summary>",
        "",
        f"- `attempt_key`: `{record.get('attempt_key')}`",
        f"- `null_diagnostic.listwise_pos`: `{null_block.get('listwise_pos')}`",
        f"- `min_success_at_delta.listwise_pos`: `{min_block.get('listwise_pos')}`",
        f"- `perm_dispersion`: `{bracket.get('perm_dispersion')}`",
        f"- `nearest_peers`: `{peer_set.get('nearest_peers')}`",
        f"- `residual_anchors`: `{peer_set.get('residual_anchors')}`",
        "</details>",
    ]
    sections = [
        *header,
        *_render_q1_lines(record),
        *_render_q2_lines(record),
        *_render_q3_lines(record),
        *_render_delta_lines(record),
        *appendix,
    ]
    return "\n".join(sections) + "\n"

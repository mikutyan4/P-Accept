"""Zero-dependency local Web GUI (`p-accept ui`) for interactive paper evaluation.

Uses Python's standard-library ThreadingHTTPServer so users get a clean, responsive
browser interface with zero extra installs (no Gradio/Streamlit bloat). Strictly
binds to 127.0.0.1 by default and works fully offline.
"""

from __future__ import annotations

import base64
import json
import tempfile
import threading
import traceback
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from p_accept.blind import (
    RawPaper,
    blind_paper,
    blind_pdf_file,
    compute_equalized_cohort_budget,
    render_blind_page_montages,
)
from p_accept.calibration import (
    DEFAULT_FORWARD_YEAR_RECENCY_OFFSET,
    PriorAdjustedCalibrator,
    classify_positioning,
    oracle_merit_probability,
    predict_fused_with_ci,
)
from p_accept.dossier import TechnicalDossier, extract_dossier
from p_accept.evaluators import CheckpointStore, create_evaluator
from p_accept.fetchers import (
    extract_candidate_topic_query,
    fetch_venue_references,
    load_local_pdf_dir,
    suggest_same_field_papers,
)
from p_accept.ranking import (
    DIMENSIONS,
    DIMENSIONS_V2,
    run_comparative_ranking,
    run_direct_pairwise_verification,
)
from p_accept.report import format_report_markdown

REPO_ROOT = Path(__file__).resolve().parents[2]
VENUES_YAML = REPO_ROOT / "configs" / "venues.yaml"
DEFAULT_V2_WEIGHTS = REPO_ROOT / "configs" / "calibration_weights.json"
DEFAULT_PW_WEIGHTS = REPO_ROOT / "configs" / "calibration_weights_v25_pairwise_sol.json"
EXAMPLE_REPORT_JSON = REPO_ROOT / "examples" / "example_report_ICLR2025_Oral.json"

_JOBS: dict[str, dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()


def _load_venues_payload() -> dict[str, Any]:
    if not VENUES_YAML.exists():
        return {}
    cfg = yaml.safe_load(VENUES_YAML.read_text(encoding="utf-8")) or {}
    return cfg.get("venues") or {}


def _load_sample_report() -> dict[str, Any]:
    if not EXAMPLE_REPORT_JSON.exists():
        return {}
    data = json.loads(EXAMPLE_REPORT_JSON.read_text(encoding="utf-8"))
    cal = data.get("calibration") or {}
    if "positioning" not in cal and "p_accept" in cal and "venue_accept_rate" in cal:
        cal["positioning"] = classify_positioning(cal["p_accept"], cal["venue_accept_rate"])
    if "p_oracle" not in cal and "p_accept" in cal and "venue_accept_rate" in cal:
        pi_v = float(cal["venue_accept_rate"])
        cal["p_oracle"] = oracle_merit_probability(cal["p_accept"], pi_v, venue_noise_ratio=2.73, venue_n_reviewers=3.8)
        if "ci_low" in cal:
            cal["oracle_ci_low"] = oracle_merit_probability(cal["ci_low"], pi_v, venue_noise_ratio=2.73, venue_n_reviewers=3.8)
        if "ci_high" in cal:
            cal["oracle_ci_high"] = oracle_merit_probability(cal["ci_high"], pi_v, venue_noise_ratio=2.73, venue_n_reviewers=3.8)
        data["calibration"] = cal
    # Attach formatted markdown preview
    class _RankProxy:
        def __init__(self, d: dict[str, Any]) -> None:
            for k, v in d.items():
                setattr(self, k, v)

    rk = _RankProxy(data.get("ranking") or {})
    md = format_report_markdown(
        Path(str(data.get("candidate", "Sample_Paper.pdf"))).name,
        str(data.get("venue", "ISCA")),
        rk,
        cal,
        data.get("dossier") or {},
    )
    data["report_markdown"] = md
    return data


def _update_job(job_id: str, **fields: Any) -> None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is not None:
            job.update(fields)


def _append_log(job_id: str, msg: str) -> None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is not None:
            job["logs"].append(msg)


def _run_eval_job(job_id: str, payload: dict[str, Any]) -> None:
    """Execute the full blind P-Accept v2.5 pipeline inside a background worker thread."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from p_accept.cli import _select_pairwise_anchors, lookup_venue_params

    try:
        venue = str(payload.get("venue") or "ICLR").strip()
        year_raw = payload.get("year")
        year = int(year_raw) if year_raw not in (None, "", "null") else None
        accept_override = payload.get("accept_rate")
        k_refs = max(3, min(15, int(payload.get("k", 10))))
        n_perm = max(1, min(5, int(payload.get("permutations", 3))))
        model_spec = str(payload.get("model") or "codex:gpt-6.2-sol").strip()
        ens_model = str(payload.get("ensemble_model") or "").strip() or None
        use_vision = bool(payload.get("use_vision", True))
        use_pairwise = bool(payload.get("use_pairwise", True))
        use_noise = bool(payload.get("use_noise_scaling", True))
        workers = max(1, min(10, int(payload.get("workers", 6))))
        ref_mode = str(payload.get("ref_mode") or "local")

        with tempfile.TemporaryDirectory(prefix="p_accept_ui_") as tmp_s:
            tmp_dir = Path(tmp_s)

            # 1. Load candidate file (either uploaded base64 or local path)
            _update_job(job_id, status="running", progress=8, stage="Preparing & blinding manuscripts")
            if payload.get("candidate_b64") and payload.get("candidate_name"):
                cand_name = Path(str(payload["candidate_name"])).name
                cand_path = tmp_dir / cand_name
                cand_path.write_bytes(base64.b64decode(str(payload["candidate_b64"])))
            elif payload.get("candidate_path"):
                cand_path = Path(str(payload["candidate_path"])).expanduser().resolve()
                if not cand_path.exists():
                    raise FileNotFoundError(f"Candidate file not found: {cand_path}")
            else:
                raise ValueError("Please upload a candidate PDF/Markdown file or specify a valid local file path.")

            _append_log(job_id, f"Loaded candidate: {cand_path.name}")

            # 2. Load candidate early so auto-fetch & local selection stay strictly in the same subfield
            if cand_path.suffix.lower() == ".pdf":
                cand_raw = blind_pdf_file(cand_path, paper_id=f"CAND_{cand_path.stem}", label="candidate")
            else:
                cand_raw = RawPaper(
                    paper_id=f"CAND_{cand_path.stem}",
                    title=cand_path.stem,
                    raw_text=cand_path.read_text(encoding="utf-8"),
                    source_path=str(cand_path),
                    label="candidate",
                )
            cand_query_text = f"{cand_raw.title}\n{cand_raw.abstract or cand_raw.raw_text[:2500]}".strip()

            # 2b. Load same-field reference cohort
            refs: list[RawPaper] = []
            auto_fetched = False
            ref_year = int(payload.get("ref_year") or (year - 1 if year else 2025))
            topic = str(payload.get("arxiv_topic") or "").strip()
            if ref_mode == "upload":
                ref_dir = tmp_dir / "uploaded_refs"
                ref_dir.mkdir(parents=True, exist_ok=True)
                files = payload.get("ref_files") or []
                for idx, rf in enumerate(files, start=1):
                    rname = Path(str(rf.get("name", f"ref_{idx}.pdf"))).name
                    (ref_dir / rname).write_bytes(base64.b64decode(str(rf["b64"])))
                refs = load_local_pdf_dir(
                    ref_dir, venue=venue, limit=k_refs, candidate_text=cand_query_text, strategy="topic_matched"
                )
            elif ref_mode in ("auto", "arxiv"):
                auto_fetched = True
                if not topic:
                    topic = extract_candidate_topic_query(cand_raw, max_terms=5)
                ref_dir = tmp_dir / "auto_refs"
                _append_log(
                    job_id,
                    f"Auto-fetching up to {k_refs} same-field prior-year accepted PDFs "
                    f"({venue} {ref_year}, subfield: '{topic}') via OpenAlex/arXiv...",
                )
                fetch_venue_references(
                    venue=venue,
                    year=ref_year,
                    out_dir=ref_dir,
                    count=k_refs,
                    topic=topic,
                    candidate_text=cand_query_text,
                )
                refs = load_local_pdf_dir(
                    ref_dir, venue=venue, limit=k_refs, candidate_text=cand_query_text, strategy="topic_matched"
                )
            else:
                refs_path = Path(str(payload.get("refs_dir") or "")).expanduser().resolve()
                if not refs_path.exists():
                    raise FileNotFoundError(f"Reference folder not found: {refs_path}")
                refs = load_local_pdf_dir(
                    refs_path, venue=venue, limit=k_refs, candidate_text=cand_query_text, strategy="topic_matched"
                )

            min_needed = min(k_refs, 5) if auto_fetched else 3
            if len(refs) < min_needed:
                eff_topic = topic or extract_candidate_topic_query(cand_raw, max_terms=5)
                suggestions = suggest_same_field_papers(
                    venue, ref_year, topic=eff_topic, candidate_text=cand_query_text, limit=k_refs
                )
                hint = ""
                if suggestions:
                    top_s = "; ".join(f"{s['title']} ({s['url']})" for s in suggestions[:5])
                    hint = f" Suggested closest same-field papers to download: {top_s}"
                raise ValueError(
                    f"Only found {len(refs)}/{k_refs} open-access same-field PDFs for {venue} {ref_year} "
                    f"(subfield: '{eff_topic}'). To avoid an apples-to-pears comparison with unrelated subfields, "
                    f"please download ~{k_refs} accepted {venue} {ref_year} papers in your subfield and upload them "
                    f"or point to a local folder.{hint}"
                )

            # 3. Strict shuffled double-blind sanitization & automated leakage audit
            # (NEVER expose "Candidate" / "Ref_01" / "m_cand" / "m_ref_01" in headers or montage paths!)
            import secrets as _secrets

            if use_vision and cand_path.suffix.lower() != ".pdf":
                use_vision = False

            all_raw_items: list[tuple[bool, RawPaper, Path | None]] = [(True, cand_raw, cand_path)]
            for r in refs:
                all_raw_items.append((False, r, Path(r.source_path) if r.source_path else None))
            _secrets.SystemRandom().shuffle(all_raw_items)

            eff_max_chars, eff_max_montages = compute_equalized_cohort_budget(
                refs, max_body_chars=70000, max_montages=3
            )
            blind_by_pid: dict[str, str] = {}
            slot_by_pid: dict[str, int] = {}
            for slot_idx, (_, raw_p, _) in enumerate(all_raw_items, start=1):
                bp = blind_paper(
                    raw_p, f"Paper_{slot_idx:02d}", max_body_chars=eff_max_chars, include_title=False, strict=True
                )
                blind_by_pid[raw_p.paper_id] = bp.blind_text
                slot_by_pid[raw_p.paper_id] = slot_idx

            cand_blind_text = blind_by_pid[cand_raw.paper_id]
            ref_blind_map = {r.paper_id: blind_by_pid[r.paper_id] for r in refs}
            _append_log(
                job_id,
                f"All {1 + len(refs)} papers passed automated zero-leakage blinding audit "
                f"(equalized budget: {eff_max_chars:,} chars, {eff_max_montages} montage(s)).",
            )

            # Render blind-masked montages in opaque shuffled doc_01..doc_N directories
            imgs_by_pid: dict[str, list[str] | None] = {}
            for _, raw_p, src_p in all_raw_items:
                slot_idx = slot_by_pid[raw_p.paper_id]
                if use_vision and src_p is not None and src_p.suffix.lower() == ".pdf" and src_p.exists():
                    m_paths = render_blind_page_montages(
                        src_p, tmp_dir / f"doc_{slot_idx:02d}", max_montages=eff_max_montages
                    )
                    imgs_by_pid[raw_p.paper_id] = [str(mp) for mp in m_paths]
                else:
                    imgs_by_pid[raw_p.paper_id] = None

            # 4. Stage A + Stage B (single model or 2-model ensemble)
            models = [model_spec] + ([ens_model] if ens_model else [])
            ckpt = CheckpointStore(Path.home() / ".cache" / "p-accept" / "eval_cache.jsonl")
            per_model_results: list[tuple[str, TechnicalDossier, Any]] = []

            for m_idx, m_spec in enumerate(models):
                _update_job(
                    job_id,
                    progress=20 + m_idx * 25,
                    stage=f"Stage A: Parallel full-paper forensic audit ({m_spec})",
                )
                _append_log(job_id, f"Running Stage A forensic dossiers on {1 + len(refs)} papers with {m_spec}...")
                evaluator = create_evaluator(m_spec)
                jobs_a: list[tuple[str, str, list[str] | None]] = [
                    (raw_p.paper_id, blind_by_pid[raw_p.paper_id], imgs_by_pid[raw_p.paper_id])
                    for _, raw_p, _ in all_raw_items
                ]

                dossiers_by_id: dict[str, TechnicalDossier] = {}
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    futs = {
                        ex.submit(
                            extract_dossier,
                            pid,
                            txt,
                            evaluator,
                            checkpoint=ckpt,
                            prompt_version="v3_full_veto",
                            image_paths=imgs,
                        ): pid
                        for pid, txt, imgs in jobs_a
                    }
                    done_a = 0
                    for fut in as_completed(futs):
                        pid = futs[fut]
                        dossiers_by_id[pid] = fut.result()
                        done_a += 1
                        _update_job(job_id, progress=20 + m_idx * 25 + int(20 * done_a / len(jobs_a)))

                _update_job(
                    job_id,
                    progress=42 + m_idx * 25,
                    stage=f"Stage B: KV-cached independent aspect ranking ({m_spec}, M={n_perm})",
                )
                _append_log(
                    job_id,
                    f"Running Stage B read-then-fork independent aspect ranking (K={len(refs)}, M={n_perm})...",
                )
                rk = run_comparative_ranking(
                    dossiers_by_id[cand_raw.paper_id],
                    [dossiers_by_id[r.paper_id] for r in refs],
                    evaluator,
                    n_permutations=n_perm,
                    seed=42,
                    checkpoint=ckpt,
                    prompt_version="v3_full_veto",
                    workers=workers,
                    independent_dims=True,
                )
                per_model_results.append((m_spec, dossiers_by_id[cand_raw.paper_id], rk))

            primary_dossier = per_model_results[0][1]
            primary_rank = per_model_results[0][2]

            # 5. Stage C Direct Pairwise Verification (parallel bidirectional A/B + B/A swaps)
            pairwise_res = None
            if use_pairwise:
                _update_job(job_id, progress=75, stage="Stage C: Parallel A/B+B/A Advocate+Skeptic pairwise verification")
                anchors = _select_pairwise_anchors(primary_rank.ref_ordered_keys, ref_blind_map, n_anchors=3)
                _append_log(job_id, f"Running 3-anchor bidirectional A/B+B/A duels against {[a[0] for a in anchors]}...")
                pairwise_res = run_direct_pairwise_verification(
                    cand_raw.paper_id,
                    cand_blind_text,
                    anchors,
                    create_evaluator(model_spec),
                    seed=42,
                    checkpoint=ckpt,
                    bidirectional=True,
                    workers=workers,
                )

            # 6. Calibration + Positioning
            _update_job(job_id, progress=92, stage="Stage D: Bayesian prior-odds & venue-noise calibration")
            cal_lw = PriorAdjustedCalibrator.load(DEFAULT_V2_WEIGHTS)
            yaml_pi, noise_v, n_rev = lookup_venue_params(venue, year=year)
            pi_v = float(accept_override) if accept_override not in (None, "", "null") else yaml_pi
            if not use_noise:
                noise_v, n_rev = None, None

            if len(per_model_results) == 1:
                feat_dict = primary_rank.feature_dict_v2()
                perm_std = primary_rank.perm_std_overall
            else:
                fdicts = [r.feature_dict_v2() for _, _, r in per_model_results]
                feat_dict = {k: float(np.mean([fd[k] for fd in fdicts])) for k in fdicts[0]}
                perm_std = float(np.mean([r.perm_std_overall for _, _, r in per_model_results]))

            raw_ref_yr = payload.get("ref_year")
            recency_off = (
                0.0
                if (year is not None and raw_ref_yr not in (None, "", "null") and int(raw_ref_yr) >= int(year))
                else DEFAULT_FORWARD_YEAR_RECENCY_OFFSET
            )
            if pairwise_res is not None and DEFAULT_PW_WEIGHTS.exists():
                cal_pw = PriorAdjustedCalibrator.load(DEFAULT_PW_WEIGHTS)
                cal_pred = predict_fused_with_ci(
                    cal_lw,
                    cal_pw,
                    feat_dict,
                    {"pw_win_rate": pairwise_res.pw_win_rate, "pw_margin_mean": pairwise_res.pw_margin_mean},
                    venue_accept_rate=pi_v,
                    alpha_pw=0.35,
                    venue_noise_ratio=noise_v,
                    venue_n_reviewers=n_rev,
                    recency_logit_offset=recency_off,
                    k_refs=len(refs),
                    perm_std_overall=perm_std,
                )
            else:
                cal_pred = cal_lw.predict_with_ci(
                    feat_dict,
                    venue_accept_rate=pi_v,
                    venue_noise_ratio=noise_v,
                    venue_n_reviewers=n_rev,
                    recency_logit_offset=recency_off,
                    k_refs=len(refs),
                    perm_std_overall=perm_std,
                )

            cal_pred["positioning"] = classify_positioning(
                cal_pred["p_accept"],
                pi_v,
                fatal_flaw_severity=primary_dossier.dossier.get("fatal_flaw_severity"),
                champion_strength=primary_dossier.dossier.get("champion_strength"),
            )

            report_md = format_report_markdown(
                cand_path.name,
                venue,
                primary_rank,
                cal_pred,
                primary_dossier.dossier,
                pairwise_res=pairwise_res,
                ensemble_models=[r.model for _, _, r in per_model_results] if len(per_model_results) > 1 else None,
                venue_noise_info=(noise_v, n_rev),
            )
            result_payload: dict[str, Any] = {
                "candidate": cand_path.name,
                "venue": venue,
                "year": year,
                "pipeline": "v2.5" if pairwise_res is not None else "v2",
                "calibration": cal_pred,
                "ranking": primary_rank.to_dict(),
                "dossier": primary_dossier.dossier,
                "report_markdown": report_md,
            }
            if pairwise_res is not None:
                result_payload["pairwise"] = pairwise_res.to_dict()

            _append_log(job_id, f"Done! Verdict: {cal_pred['positioning']['label']} ({cal_pred['p_accept']*100:.1f}%)")
            _update_job(job_id, status="done", progress=100, stage="Complete", result=result_payload)
    except Exception as exc:
        _append_log(job_id, f"ERROR: {exc}")
        _update_job(job_id, status="error", stage="Failed", error=str(exc), traceback=traceback.format_exc())


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>P-Accept Studio — Calibrated Paper Acceptance Verification</title>
<style>
  :root {
    --bg: #f6f8fb; --card: #ffffff; --ink: #0f172a; --muted: #64748b;
    --line: #e2e8f0; --accent: #1d4ed8; --accent-soft: #eff6ff;
    --green: #15803d; --teal: #0d9488; --amber: #d97706; --red: #c0392b;
    --radius: 14px;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, "PingFang SC", "Noto Sans CJK SC", sans-serif;
    background: var(--bg); color: var(--ink); line-height: 1.5;
  }
  header {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
    color: #fff; padding: 18px 28px; display: flex; align-items: center; justify-content: space-between; gap: 16px;
    box-shadow: 0 2px 12px rgba(15,23,42,.15);
  }
  .brand h1 { margin: 0; font-size: 20px; letter-spacing: -0.02em; display: flex; align-items: center; gap: 10px; }
  .pill { font-size: 11px; font-weight: 600; padding: 3px 9px; border-radius: 999px; background: rgba(255,255,255,.16); }
  .brand p { margin: 3px 0 0; font-size: 13px; color: #cbd5e1; }
  .hdr-actions { display: flex; align-items: center; gap: 10px; }
  .btn {
    border: 1px solid var(--line); background: #fff; color: var(--ink);
    padding: 8px 14px; border-radius: 9px; font-size: 13px; font-weight: 600;
    cursor: pointer; transition: all .15s ease;
  }
  .btn:hover { background: #f1f5f9; }
  .btn-primary {
    background: var(--accent); color: #fff; border-color: var(--accent);
    padding: 11px 18px; width: 100%; font-size: 14px;
  }
  .btn-primary:hover { background: #1e40af; }
  .btn-primary:disabled { opacity: .55; cursor: not-allowed; }
  .btn-ghost { background: rgba(255,255,255,.12); color: #fff; border-color: rgba(255,255,255,.22); }
  .btn-ghost:hover { background: rgba(255,255,255,.22); }

  main {
    max-width: 1320px; margin: 22px auto; padding: 0 20px 40px;
    display: grid; grid-template-columns: 420px 1fr; gap: 22px; align-items: start;
  }
  @media (max-width: 980px) { main { grid-template-columns: 1fr; } }
  .card {
    background: var(--card); border: 1px solid var(--line); border-radius: var(--radius);
    padding: 20px; box-shadow: 0 1px 4px rgba(15,23,42,.04);
  }
  .card h2 { margin: 0 0 14px; font-size: 15px; color: var(--ink); display: flex; align-items: center; justify-content: space-between; }
  label { display: block; font-size: 12.5px; font-weight: 600; color: #334155; margin: 12px 0 5px; }
  input[type="text"], input[type="number"], select {
    width: 100%; padding: 9px 11px; border: 1px solid #cbd5e1; border-radius: 8px;
    font-size: 13.5px; background: #fff; color: var(--ink);
  }
  .row-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .dropzone {
    border: 1.8px dashed #94a3b8; border-radius: 10px; padding: 14px; text-align: center;
    background: #f8fafc; cursor: pointer; font-size: 13px; color: var(--muted); transition: all .15s;
  }
  .dropzone:hover, .dropzone.drag { border-color: var(--accent); background: var(--accent-soft); color: var(--accent); }
  .hint { font-size: 11.5px; color: var(--muted); margin-top: 4px; }
  .venue-meta {
    margin-top: 8px; padding: 8px 11px; border-radius: 8px; background: #f1f5f9;
    font-size: 12px; color: #334155; display: flex; justify-content: space-between;
  }
  .tabs { display: flex; gap: 6px; margin-top: 6px; }
  .tab {
    flex: 1; text-align: center; padding: 7px 6px; font-size: 12px; font-weight: 600;
    border: 1px solid var(--line); border-radius: 8px; cursor: pointer; background: #f8fafc; color: #475569;
  }
  .tab.active { background: var(--accent-soft); border-color: var(--accent); color: var(--accent); }
  .checks { display: grid; gap: 7px; margin: 12px 0 16px; }
  .check { display: flex; align-items: center; gap: 8px; font-size: 13px; color: #334155; margin: 0; font-weight: 500; cursor: pointer; }
  .check input { width: auto; accent-color: var(--accent); }

  /* Right panel: Verdict & Results */
  .empty-state { text-align: center; padding: 54px 24px; color: var(--muted); }
  .empty-state h3 { margin: 0 0 8px; color: var(--ink); font-size: 18px; }
  .progress-wrap { margin-bottom: 16px; }
  .prog-bar { height: 9px; background: #e2e8f0; border-radius: 999px; overflow: hidden; margin: 8px 0; }
  .prog-fill { height: 100%; background: linear-gradient(90deg, #2563eb, #0d9488); width: 0%; transition: width .35s ease; }
  .log-box {
    background: #0f172a; color: #e2e8f0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px; border-radius: 10px; padding: 12px; max-height: 150px; overflow-y: auto;
  }

  /* Verdict hero */
  .hero {
    display: grid; grid-template-columns: 1.2fr 1fr; gap: 16px; padding: 18px; border-radius: 12px;
    background: linear-gradient(135deg, #f8fafc 0%, #eff6ff 100%); border: 1px solid #dbeafe; margin-bottom: 18px;
  }
  @media (max-width: 720px) { .hero { grid-template-columns: 1fr; } }
  .verdict-badge {
    display: inline-flex; align-items: center; gap: 8px; padding: 5px 13px; border-radius: 999px;
    color: #fff; font-weight: 700; font-size: 13px; letter-spacing: .01em;
  }
  .big-prob { font-size: 40px; font-weight: 800; letter-spacing: -0.03em; margin: 8px 0 2px; line-height: 1.05; }
  .ci-line { font-size: 13px; color: #475569; }
  .hero-right { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; align-content: center; }
  .kpi { background: #fff; border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; }
  .kpi .k { font-size: 11px; color: var(--muted); letter-spacing: .02em; font-weight: 600; }
  .kpi .v { font-size: 17px; font-weight: 700; margin-top: 2px; }

  /* 5-Tier Positioning Gauge */
  .gauge { display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; margin: 14px 0 18px; }
  .tier-pill {
    text-align: center; padding: 9px 6px; border-radius: 9px; border: 1px solid var(--line);
    background: #f8fafc; font-size: 11.5px; font-weight: 600; color: #64748b; transition: all .2s;
  }
  .tier-pill small { display: block; font-size: 10px; font-weight: 500; opacity: .8; margin-top: 2px; }
  .tier-pill.active { color: #fff; border-color: transparent; transform: translateY(-2px); box-shadow: 0 6px 16px rgba(15,23,42,.15); }

  /* Dimension Bars */
  .dim-grid { display: grid; gap: 10px; margin: 10px 0 18px; }
  .dim-row { display: grid; grid-template-columns: 130px 1fr 62px; align-items: center; gap: 12px; font-size: 13px; }
  .bar-bg { height: 11px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }
  .bar-fg { height: 100%; border-radius: 999px; transition: width .5s ease; }

  /* Pairwise Cards */
  .pw-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; margin: 10px 0 18px; }
  .pw-card { border: 1px solid var(--line); border-radius: 10px; padding: 12px; background: #f8fafc; font-size: 12.5px; }
  .pw-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; font-weight: 700; }
  .tag-win { background: #dcfce7; color: #166534; padding: 2px 8px; border-radius: 999px; font-size: 11px; }
  .tag-loss { background: #fee2e2; color: #991b1b; padding: 2px 8px; border-radius: 999px; font-size: 11px; }

  .diag-cols { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  @media (max-width: 720px) { .diag-cols { grid-template-columns: 1fr; } }
  .diag-box { border: 1px solid var(--line); border-radius: 10px; padding: 14px; background: #fcfdff; }
  .diag-box h3 { margin: 0 0 8px; font-size: 13.5px; }
  .diag-box ul, .diag-box ol { margin: 0; padding-left: 18px; font-size: 12.8px; color: #334155; display: grid; gap: 6px; }
  .export-bar { display: flex; gap: 8px; margin-top: 16px; justify-content: flex-end; }
  .hidden { display: none !important; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>P-Accept Studio <span class="pill">v2.5 · Offline &amp; Blind</span></h1>
    <p id="subtitle">Calibrated paper acceptance verification via blind peer-anchored ranking &amp; direct pairwise adjudication</p>
  </div>
  <div class="hdr-actions">
    <button class="btn btn-ghost" id="btnSample" onclick="loadSample()">Load Sample Report</button>
    <button class="btn btn-ghost" id="btnLang" onclick="toggleLang()">中文</button>
  </div>
</header>

<main>
  <!-- Left: Controls -->
  <section class="card">
    <h2 id="lblSetup">Evaluation Setup</h2>

    <label id="lblCand">1. Candidate Manuscript (PDF or Markdown)</label>
    <div class="dropzone" id="candDrop" onclick="document.getElementById('candFile').click()">
      <div id="candDropText">Drop PDF / .md here or click to choose</div>
      <input type="file" id="candFile" accept=".pdf,.md,.txt" class="hidden" />
    </div>
    <input type="text" id="candPath" placeholder="...or paste local file path (e.g. /path/to/draft.pdf)" style="margin-top:7px" />

    <div class="row-2">
      <div>
        <label id="lblVenue">2. Target Venue</label>
        <select id="venueSelect" onchange="updateVenueInfo()"></select>
      </div>
      <div>
        <label id="lblYear">Target Year</label>
        <input type="number" id="yearInput" value="2026" min="2020" max="2030" onchange="updateVenueInfo()" />
      </div>
    </div>
    <div class="venue-meta" id="venueMeta">Loading venue priors...</div>
    <div id="customVenuePane" class="row-2 hidden" style="margin-top:8px">
      <input type="text" id="customVenueName" placeholder="Venue name (e.g. CHI, CCS)" oninput="updateVenueInfo()" />
      <input type="number" id="customAcceptPct" value="25" min="5" max="75" step="0.5" placeholder="Accept rate %" oninput="updateVenueInfo()" />
    </div>

    <label id="lblRefs">3. Prior-Year Accepted Reference Papers (K ≈ 10)</label>
    <div class="tabs">
      <div class="tab active" id="tabArxiv" onclick="setRefMode('arxiv')">Auto-Fetch</div>
      <div class="tab" id="tabLocal" onclick="setRefMode('local')">Local Folder</div>
      <div class="tab" id="tabUpload" onclick="setRefMode('upload')">Upload PDFs</div>
    </div>
    <div id="refArxivPane" style="margin-top:8px">
      <div class="row-2">
        <input type="number" id="refYear" value="2025" placeholder="Prior Year" />
        <input type="text" id="arxivTopic" placeholder="Optional topic filter" />
      </div>
      <div class="hint">Auto-fetches prior-year accepted PDFs via OpenAlex &amp; arXiv before entering strict offline mode.</div>
    </div>
    <div id="refLocalPane" class="hidden" style="margin-top:8px">
      <input type="text" id="refsDir" placeholder="/path/to/prior_year_accepted_pdfs" />
      <div class="hint">Point to a local folder of 3–15 accepted PDFs (great for closed-review venues like ISCA / MICRO).</div>
    </div>
    <div id="refUploadPane" class="hidden" style="margin-top:8px">
      <div class="dropzone" onclick="document.getElementById('refFiles').click()">
        <div id="refFilesText">Select 3–15 accepted reference PDFs</div>
        <input type="file" id="refFiles" accept=".pdf" multiple class="hidden" />
      </div>
    </div>

    <label id="lblModel">4. Offline Evaluator Model</label>
    <select id="modelSelect">
      <option value="codex:gpt-6.2-sol">codex:gpt-6.2-sol (Calibrated Default)</option>
      <option value="codex:gpt-6.2-astra">codex:gpt-6.2-astra (Flagship Codex)</option>
      <option value="openai:gpt-5.4">openai:gpt-5.4 (OPENAI_API_KEY)</option>
      <option value="gemini:gemini-2.5-pro">gemini:gemini-2.5-pro (GEMINI_API_KEY)</option>
      <option value="claude:claude-sonnet-4-6">claude:claude-sonnet-4-6 (Claude CLI)</option>
      <option value="deepseek:deepseek-chat">deepseek:deepseek-chat (DEEPSEEK_API_KEY)</option>
    </select>

    <label>Optional 2-Model Ensemble (Higher Stability)</label>
    <select id="ensSelect">
      <option value="">None (Single Model)</option>
      <option value="codex:gpt-6.2-astra">codex:gpt-6.2-astra</option>
      <option value="codex:gpt-6.2-sol">codex:gpt-6.2-sol</option>
      <option value="gemini:gemini-2.5-pro">gemini:gemini-2.5-pro</option>
      <option value="claude:claude-sonnet-4-6">claude:claude-sonnet-4-6</option>
    </select>

    <div class="row-2">
      <div>
        <label>Ref Count (K)</label>
        <input type="number" id="kInput" value="10" min="3" max="15" />
      </div>
      <div>
        <label>Permutations (M)</label>
        <select id="permSelect">
          <option value="3" selected>3 (Recommended)</option>
          <option value="1">1 (Fast / Low Cost)</option>
          <option value="5">5 (Max Stability)</option>
        </select>
      </div>
    </div>

    <div class="checks">
      <label class="check"><input type="checkbox" id="chkVision" checked /> Blind-Masked Page Vision (2×2 interior montages)</label>
      <label class="check"><input type="checkbox" id="chkPairwise" checked /> Direct Pairwise Verification (#2/#5/#8 Advocate+Skeptic)</label>
      <label class="check"><input type="checkbox" id="chkNoise" checked /> Arbuzov et al. (2026) Venue Review-Noise Scaling</label>
    </div>

    <button class="btn btn-primary" id="btnRun" onclick="startRun()">Run Blind P-Accept Evaluation</button>
  </section>

  <!-- Right: Progress & Interactive Report -->
  <section class="card" id="rightCard">
    <div id="emptyState" class="empty-state">
      <h3 id="emptyTitle">Ready to Benchmark Your Manuscript</h3>
      <p id="emptyDesc">Upload a draft and choose your target venue on the left — or click <b>Load Sample Report</b> above to inspect a calibrated P-Accept verdict immediately.</p>
    </div>

    <div id="progressBox" class="progress-wrap hidden">
      <div style="display:flex;justify-content:space-between;align-items:center">
        <strong id="stageLabel">Initializing...</strong>
        <span id="pctLabel" style="font-weight:700;color:var(--accent)">0%</span>
      </div>
      <div class="prog-bar"><div class="prog-fill" id="progFill"></div></div>
      <div class="log-box" id="logBox"></div>
    </div>

    <div id="reportBox" class="hidden">
      <div class="hero">
        <div>
          <span class="verdict-badge" id="verdictBadge">ACCEPT</span>
          <div class="big-prob" id="bigProb">45.2%</div>
          <div class="ci-line" id="ciLine">90% CI: [31.0%, 59.8%]</div>
          <p id="verdictSummary" style="margin:10px 0 0;font-size:13px;color:#334155"></p>
        </div>
        <div class="hero-right">
          <div class="kpi"><div class="k">Oracle Merit (P<sub>oracle</sub>)</div><div class="v" id="kpiOracle">—</div></div>
          <div class="kpi"><div class="k">Venue Prior (π<sub>v</sub>)</div><div class="v" id="kpiPrior">—</div></div>
          <div class="kpi"><div class="k">Lift vs. Base Rate</div><div class="v" id="kpiLift">—</div></div>
          <div class="kpi"><div class="k">Log-Odds Lift</div><div class="v" id="kpiLlr">—</div></div>
        </div>
      </div>

      <h2 style="margin-bottom:6px" id="lblGauge">Positioning Spectrum (Venue-Calibrated Cutoffs)</h2>
      <div class="gauge" id="gaugeTrack"></div>

      <h2 id="lblDims">Peer-Anchored Dimension Standing</h2>
      <div class="dim-grid" id="dimGrid"></div>

      <div id="pwSection" class="hidden">
        <h2>Direct Head-to-Head Pairwise Verification (Advocate + Skeptic)</h2>
        <div class="pw-grid" id="pwGrid"></div>
      </div>

      <div class="diag-cols">
        <div class="diag-box">
          <h3 id="lblStr">Where Your Draft Beats Accepted Peers</h3>
          <ul id="strList"></ul>
        </div>
        <div class="diag-box">
          <h3 id="lblGap">Highest-Leverage Revision Priorities</h3>
          <ol id="gapList"></ol>
        </div>
      </div>

      <div class="export-bar">
        <button class="btn" onclick="downloadReport('md')">Download Markdown</button>
        <button class="btn" onclick="downloadReport('json')">Download JSON</button>
      </div>
    </div>
  </section>
</main>

<script>
let VENUES = {};
let REF_MODE = 'arxiv';
let CAND_FILE = null;
let REF_FILES = [];
let LAST_RESULT = null;
let LANG = 'en';

const I18N = {
  en: {
    subtitle: "Calibrated paper acceptance verification via blind peer-anchored ranking & direct pairwise adjudication",
    btnSample: "Load Sample Report", btnLang: "中文", lblSetup: "Evaluation Setup",
    lblCand: "1. Candidate Manuscript (PDF or Markdown)", lblVenue: "2. Target Venue",
    lblYear: "Target Year", lblRefs: "3. Prior-Year Accepted Reference Papers (K ≈ 10)",
    lblModel: "4. Offline Evaluator Model", btnRun: "Run Blind P-Accept Evaluation",
    emptyTitle: "Ready to Benchmark Your Manuscript",
    lblGauge: "Positioning Spectrum (Venue-Calibrated Cutoffs)",
    lblDims: "Peer-Anchored Dimension Standing",
    lblStr: "Where Your Draft Beats Accepted Peers",
    lblGap: "Highest-Leverage Revision Priorities",
  },
  zh: {
    subtitle: "基于严格盲审、往年录用论文锚定对比与直接两两对抗评审的录用概率校准工具",
    btnSample: "加载示例报告", btnLang: "EN", lblSetup: "评估参数设置",
    lblCand: "1. 待评估论文手稿 (PDF 或 Markdown)", lblVenue: "2. 目标会议",
    lblYear: "目标年份", lblRefs: "3. 往年录用参考论文集 (推荐 K ≈ 10 篇)",
    lblModel: "4. 离线评审模型", btnRun: "开始严格盲审评估",
    emptyTitle: "准备评估您的论文手稿",
    lblGauge: "录用定位光谱（按目标会议录用率动态校准）",
    lblDims: "相对往年录用论文的多维百分位",
    lblStr: "超越往年录用论文的核心优势",
    lblGap: "最值得优先修改的提分建议",
  }
};

function toggleLang() {
  LANG = LANG === 'en' ? 'zh' : 'en';
  const t = I18N[LANG];
  for (const [id, text] of Object.entries(t)) {
    const el = document.getElementById(id);
    if (el) el.textContent = text;
  }
  if (LAST_RESULT) renderResult(LAST_RESULT);
}

function setRefMode(mode) {
  REF_MODE = mode;
  ['local','upload','arxiv'].forEach(m => {
    document.getElementById('tab' + m[0].toUpperCase() + m.slice(1)).classList.toggle('active', m === mode);
    document.getElementById('ref' + m[0].toUpperCase() + m.slice(1) + 'Pane').classList.toggle('hidden', m !== mode);
  });
}

function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result.split(',')[1]);
    r.onerror = reject;
    r.readAsDataURL(file);
  });
}

document.getElementById('candFile').addEventListener('change', e => {
  CAND_FILE = e.target.files[0] || null;
  document.getElementById('candDropText').textContent = CAND_FILE ? `Selected: ${CAND_FILE.name}` : 'Drop PDF / .md here or click to choose';
});
document.getElementById('refFiles').addEventListener('change', e => {
  REF_FILES = Array.from(e.target.files || []);
  document.getElementById('refFilesText').textContent = REF_FILES.length ? `Selected ${REF_FILES.length} reference PDFs` : 'Select 3–15 accepted reference PDFs';
});

const dz = document.getElementById('candDrop');
dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('drag'); });
dz.addEventListener('dragleave', () => dz.classList.remove('drag'));
dz.addEventListener('drop', e => {
  e.preventDefault(); dz.classList.remove('drag');
  if (e.dataTransfer.files.length) {
    CAND_FILE = e.dataTransfer.files[0];
    document.getElementById('candDropText').textContent = `Selected: ${CAND_FILE.name}`;
  }
});

async function initVenues() {
  const res = await fetch('/api/venues');
  VENUES = await res.json();
  const sel = document.getElementById('venueSelect');
  const keys = Object.keys(VENUES);
  keys.forEach(v => {
    const opt = document.createElement('option');
    opt.value = v; opt.textContent = v;
    if (v === 'ICLR') opt.selected = true;
    sel.appendChild(opt);
  });
  const cust = document.createElement('option');
  cust.value = '__custom__'; cust.textContent = 'Custom Venue...';
  sel.appendChild(cust);
  updateVenueInfo();
}

function updateVenueInfo() {
  const v = document.getElementById('venueSelect').value;
  const isCustom = (v === '__custom__');
  document.getElementById('customVenuePane').classList.toggle('hidden', !isCustom);
  if (isCustom) {
    const pct = parseFloat(document.getElementById('customAcceptPct').value || '25');
    document.getElementById('venueMeta').innerHTML =
      `<span>Custom Rate <b>π_v = ${pct.toFixed(1)}%</b></span><span>Zero-shot prior transfer</span>`;
    return;
  }
  const yr = document.getElementById('yearInput').value;
  const info = VENUES[v] || {};
  let pi = info.default_accept_rate || 0.25;
  let nv = info.noise_ratio_v;
  let mr = info.n_reviewers;
  if (info.by_year && (info.by_year[yr] || info.by_year[String(yr)])) {
    const y = info.by_year[yr] || info.by_year[String(yr)];
    if (y.accept_rate) pi = y.accept_rate;
    if (y.noise_ratio_v) nv = y.noise_ratio_v;
    if (y.n_reviewers) mr = y.n_reviewers;
  }
  const noiseTxt = (nv && mr) ? `Noise v=${nv}, m=${mr} rev` : 'Standard noise prior';
  document.getElementById('venueMeta').innerHTML =
    `<span>Historical Rate <b>π_v = ${(pi*100).toFixed(1)}%</b></span><span>${noiseTxt}</span>`;
}

async function loadSample() {
  const res = await fetch('/api/sample');
  const data = await res.json();
  document.getElementById('emptyState').classList.add('hidden');
  document.getElementById('progressBox').classList.add('hidden');
  renderResult(data);
}

async function startRun() {
  const btn = document.getElementById('btnRun');
  btn.disabled = true;
  document.getElementById('emptyState').classList.add('hidden');
  document.getElementById('reportBox').classList.add('hidden');
  document.getElementById('progressBox').classList.remove('hidden');
  document.getElementById('logBox').textContent = 'Submitting job...\n';

  try {
    const selVenue = document.getElementById('venueSelect').value;
    const isCustom = (selVenue === '__custom__');
    const payload = {
      venue: isCustom ? (document.getElementById('customVenueName').value.trim() || 'CustomVenue') : selVenue,
      accept_rate: isCustom ? (parseFloat(document.getElementById('customAcceptPct').value || '25') / 100.0) : null,
      year: document.getElementById('yearInput').value,
      k: document.getElementById('kInput').value,
      permutations: document.getElementById('permSelect').value,
      model: document.getElementById('modelSelect').value,
      ensemble_model: document.getElementById('ensSelect').value || null,
      use_vision: document.getElementById('chkVision').checked,
      use_pairwise: document.getElementById('chkPairwise').checked,
      use_noise_scaling: document.getElementById('chkNoise').checked,
      ref_mode: REF_MODE,
      refs_dir: document.getElementById('refsDir').value,
      ref_year: document.getElementById('refYear').value,
      arxiv_topic: document.getElementById('arxivTopic').value,
      candidate_path: document.getElementById('candPath').value,
    };
    if (CAND_FILE) {
      payload.candidate_name = CAND_FILE.name;
      payload.candidate_b64 = await fileToBase64(CAND_FILE);
    }
    if (REF_MODE === 'upload' && REF_FILES.length) {
      payload.ref_files = [];
      for (const f of REF_FILES) {
        payload.ref_files.push({ name: f.name, b64: await fileToBase64(f) });
      }
    }
    const resp = await fetch('/api/evaluate', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)
    });
    const j = await resp.json();
    if (!resp.ok) throw new Error(j.error || 'Request failed');
    pollJob(j.job_id);
  } catch (err) {
    document.getElementById('stageLabel').textContent = 'Error';
    document.getElementById('logBox').textContent += `ERROR: ${err.message}\n`;
    btn.disabled = false;
  }
}

async function pollJob(jobId) {
  const res = await fetch(`/api/status/${jobId}`);
  const st = await res.json();
  document.getElementById('stageLabel').textContent = st.stage || st.status;
  document.getElementById('pctLabel').textContent = `${st.progress || 0}%`;
  document.getElementById('progFill').style.width = `${st.progress || 0}%`;
  document.getElementById('logBox').textContent = (st.logs || []).join('\n');
  document.getElementById('logBox').scrollTop = 99999;

  if (st.status === 'done') {
    document.getElementById('btnRun').disabled = false;
    renderResult(st.result);
  } else if (st.status === 'error') {
    document.getElementById('btnRun').disabled = false;
  } else {
    setTimeout(() => pollJob(jobId), 1000);
  }
}

function renderResult(data) {
  LAST_RESULT = data;
  document.getElementById('reportBox').classList.remove('hidden');
  const cal = data.calibration || {};
  const pos = cal.positioning || {
    tier_index: 2, label: 'Borderline Accept', label_zh: '边缘录用', color: '#2563eb',
    summary: '', llr_vs_prior: 0, lift_vs_prior: 1, venue_cutoffs: {}
  };
  const badge = document.getElementById('verdictBadge');
  badge.style.background = pos.color;
  badge.textContent = LANG === 'zh' ? `${pos.label} · ${pos.label_zh}` : pos.label.toUpperCase();

  const p = (cal.p_accept || 0) * 100;
  const lo = (cal.ci_low || 0) * 100;
  const hi = (cal.ci_high || 0) * 100;
  document.getElementById('bigProb').textContent = `${p.toFixed(1)}%`;
  const candShort = String(data.candidate || '').split('/').pop();
  document.getElementById('ciLine').textContent = `90% CI: [${lo.toFixed(1)}%, ${hi.toFixed(1)}%] · ${candShort} (${data.venue || ''})`;
  document.getElementById('verdictSummary').textContent = pos.summary || '';

  const pOrac = (cal.p_oracle != null ? cal.p_oracle : cal.p_accept || 0) * 100;
  document.getElementById('kpiOracle').textContent = `${pOrac.toFixed(1)}%`;
  document.getElementById('kpiPrior').textContent = `${((cal.venue_accept_rate || 0.25)*100).toFixed(1)}%`;
  document.getElementById('kpiLift').textContent = `${(pos.lift_vs_prior || 1).toFixed(2)}×`;
  document.getElementById('kpiLlr').textContent = `${(pos.llr_vs_prior || 0) >= 0 ? '+' : ''}${(pos.llr_vs_prior || 0).toFixed(2)}`;

  // 5-tier gauge
  const cut = pos.venue_cutoffs || {};
  const tiers = [
    { key: 'reject', en: 'Reject', zh: '拒稿风险高', col: '#c0392b', rng: `<${((cut.borderline_reject||0.14)*100).toFixed(0)}%` },
    { key: 'borderline_reject', en: 'Borderline Rej.', zh: '边缘拒稿', col: '#d97706', rng: `${((cut.borderline_reject||0.14)*100).toFixed(0)}–${((cut.borderline_accept||0.20)*100).toFixed(0)}%` },
    { key: 'borderline_accept', en: 'Borderline Acc.', zh: '边缘录用', col: '#2563eb', rng: `${((cut.borderline_accept||0.20)*100).toFixed(0)}–${((cut.accept||0.29)*100).toFixed(0)}%` },
    { key: 'accept', en: 'Accept', zh: '建议录用', col: '#0d9488', rng: `${((cut.accept||0.29)*100).toFixed(0)}–${((cut.strong_accept||0.42)*100).toFixed(0)}%` },
    { key: 'strong_accept', en: 'Strong Accept', zh: '强烈推荐', col: '#15803d', rng: `≥${((cut.strong_accept||0.42)*100).toFixed(0)}%` },
  ];
  const gauge = document.getElementById('gaugeTrack');
  gauge.innerHTML = '';
  tiers.forEach((t, idx) => {
    const div = document.createElement('div');
    div.className = 'tier-pill' + (idx === pos.tier_index ? ' active' : '');
    if (idx === pos.tier_index) div.style.background = t.col;
    div.innerHTML = `${LANG === 'zh' ? t.zh : t.en}<small>${t.rng}</small>`;
    gauge.appendChild(div);
  });

  // Dimensions
  const rk = data.ranking || {};
  const dims = rk.dim_percentiles || {};
  const dimGrid = document.getElementById('dimGrid');
  dimGrid.innerHTML = '';
  Object.entries(dims).forEach(([k, val]) => {
    const pct = Math.round(val * 1000) / 10;
    const col = pct >= 75 ? '#15803d' : pct >= 50 ? '#2563eb' : pct >= 30 ? '#d97706' : '#c0392b';
    const row = document.createElement('div');
    row.className = 'dim-row';
    row.innerHTML = `
      <span style="font-weight:600;text-transform:capitalize">${k.replace('_',' ')}</span>
      <div class="bar-bg"><div class="bar-fg" style="width:${pct}%;background:${col}"></div></div>
      <strong style="text-align:right">${pct.toFixed(1)}%</strong>`;
    dimGrid.appendChild(row);
  });

  // Pairwise
  const pwSec = document.getElementById('pwSection');
  const pwGrid = document.getElementById('pwGrid');
  if (data.pairwise && data.pairwise.anchor_details && data.pairwise.anchor_details.length) {
    pwSec.classList.remove('hidden');
    pwGrid.innerHTML = '';
    data.pairwise.anchor_details.forEach(d => {
      const card = document.createElement('div');
      card.className = 'pw-card';
      card.innerHTML = `
        <div class="pw-top">
          <span>vs. ${d.ref_key}</span>
          <span class="${d.cand_won ? 'tag-win' : 'tag-loss'}">${d.cand_won ? 'WIN' : 'LOSS'} (${d.cand_margin >= 0 ? '+' : ''}${d.cand_margin})</span>
        </div>
        <div style="color:#475569">${d.verdict_reason || ''}</div>`;
      pwGrid.appendChild(card);
    });
  } else {
    pwSec.classList.add('hidden');
  }

  // Diagnostics
  const dos = data.dossier || {};
  const strList = document.getElementById('strList');
  const gapList = document.getElementById('gapList');
  strList.innerHTML = (dos.key_strengths || []).slice(0, 4).map(s => `<li>${s}</li>`).join('');
  gapList.innerHTML = (dos.key_weaknesses_and_gaps || []).slice(0, 4).map(w => `<li>${w}</li>`).join('');
}

function downloadReport(fmt) {
  if (!LAST_RESULT) return;
  const content = fmt === 'md'
    ? (LAST_RESULT.report_markdown || '')
    : JSON.stringify(LAST_RESULT, null, 2);
  const blob = new Blob([content], { type: fmt === 'md' ? 'text/markdown' : 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `p_accept_report.${fmt}`;
  a.click();
}

initVenues();
const _qs = new URLSearchParams(window.location.search);
if (_qs.get('lang') === 'zh') {
  toggleLang();
}
if (_qs.get('demo') === '1') {
  loadSample();
}
</script>
</body>
</html>
"""


class _PAcceptUIHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return  # keep terminal tidy

    def _send_json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        clean_path = self.path.split("?", 1)[0]
        if clean_path in ("/", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/api/venues":
            self._send_json(_load_venues_payload())
            return
        if self.path == "/api/sample":
            self._send_json(_load_sample_report())
            return
        if self.path.startswith("/api/status/"):
            job_id = self.path.split("/api/status/", 1)[1]
            with _JOBS_LOCK:
                job = _JOBS.get(job_id)
            if job is None:
                self._send_json({"error": "Job not found"}, status=404)
            else:
                self._send_json(job)
            return
        self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/evaluate":
            self._send_json({"error": "Not found"}, status=404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json({"error": f"Invalid JSON: {exc}"}, status=400)
            return

        job_id = uuid.uuid4().hex[:12]
        with _JOBS_LOCK:
            _JOBS[job_id] = {
                "job_id": job_id,
                "status": "queued",
                "progress": 2,
                "stage": "Queued",
                "logs": ["Job accepted. Starting blind P-Accept v2.5 pipeline..."],
                "result": None,
                "error": None,
            }
        t = threading.Thread(target=_run_eval_job, args=(job_id, payload), daemon=True)
        t.start()
        self._send_json({"job_id": job_id})


def launch_ui(host: str = "127.0.0.1", port: int = 7860, open_browser: bool = True) -> None:
    """Start the local P-Accept Studio Web UI server."""
    server = ThreadingHTTPServer((host, port), _PAcceptUIHandler)
    url = f"http://{host}:{port}"
    print(f"P-Accept Studio running at {url}  (Press Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down P-Accept Studio.")
    finally:
        server.server_close()

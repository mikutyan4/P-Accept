"""Workflow script: Experiment 2 on Gemini 4 Neon (streaming semaphore + per-item JSONL checkpoint)."""

import asyncio
import hashlib
import json
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
RAW_EVALS = ROOT / "results" / "raw_evals"
PROVIDER = "antigravity"
MODEL_NAME = "gemini-4-neon"
MODEL_TAG = f"{PROVIDER}:{MODEL_NAME}"

DOS_CKPT = RAW_EVALS / "or_dossiers_antigravity_gemini-4-neon.jsonl"
RANK_CKPT = RAW_EVALS / "or_ranking_antigravity_gemini-4-neon.jsonl"

DOSSIER_SCHEMA = {
    "type": "object",
    "properties": {
        "research_area": {"type": "string"},
        "core_contribution_and_novelty_verdict": {"type": "string"},
        "methodology_and_soundness_audit": {"type": "string"},
        "empirical_strength_and_baseline_audit": {"type": "string"},
        "writing_and_presentation_audit": {"type": "string"},
        "key_strengths": {"type": "array", "items": {"type": "string"}},
        "key_weaknesses_and_gaps": {"type": "array", "items": {"type": "string"}},
        "overall_technical_severity": {"type": "string"},
    },
    "required": [
        "research_area",
        "core_contribution_and_novelty_verdict",
        "methodology_and_soundness_audit",
        "empirical_strength_and_baseline_audit",
        "writing_and_presentation_audit",
        "key_strengths",
        "key_weaknesses_and_gaps",
        "overall_technical_severity",
    ],
}

RANK_SCHEMA = {
    "type": "object",
    "properties": {
        "rankings": {
            "type": "object",
            "properties": {
                "novelty": {"type": "array", "items": {"type": "string"}},
                "methodology": {"type": "array", "items": {"type": "string"}},
                "experiments": {"type": "array", "items": {"type": "string"}},
                "clarity": {"type": "array", "items": {"type": "string"}},
                "overall": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["novelty", "methodology", "experiments", "clarity", "overall"],
        },
        "relative_scores": {"type": "object", "additionalProperties": {"type": "number"}},
        "brief_rationales": {"type": "object", "additionalProperties": {"type": "string"}},
    },
    "required": ["rankings", "relative_scores", "brief_rationales"],
}


def make_key(*parts):
    payload = json.dumps(list(parts), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def load_cache(path):
    cache = {}
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                if "cache_key" in rec:
                    cache[rec["cache_key"]] = rec
            except Exception:
                continue
    return cache


def append_one(path, entry):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def dossier_prompt(blind_text):
    neutral = blind_text
    if neutral.startswith("# [Paper_"):
        nl = neutral.find("\n")
        if nl != -1:
            neutral = "# [Manuscript]" + neutral[nl:]
    return (
        "STRICT OFFLINE BLIND AUDIT: Do NOT call any search, web, or file tools. "
        "Judge EXCLUSIVELY from the anonymized manuscript below. Keep reasoning concise and call `finish` promptly in one turn.\n\n"
        "You are a sharp, skeptical Area Chair writing an unvarnished Forensic Technical Audit of an anonymized manuscript "
        "so it can be compared head-to-head against peer submissions.\n"
        "- DO NOT flatter or smooth over weaknesses. Weak or incremental manuscripts must read clearly weak; genuinely strong, "
        "rigorous manuscripts must read clearly strong.\n"
        "- Cite exact experimental scale (dataset/benchmark sizes, model sizes, synthetic vs. real workloads), missing SOTA baselines, "
        "missing ablations, unproven claims, narrow scope, incremental novelty, or formal/algorithmic flaws directly observed in the text.\n"
        "- Explicitly note genuine conceptual breakthroughs, rigorous proofs/analyses, or unusually comprehensive empirical validation when present.\n"
        "- Do NOT assign an accept/reject decision or numeric grade.\n\n"
        f"MANUSCRIPT TEXT:\n{neutral}"
    )


def render_dossier(d, anon_id):
    strengths = "\n".join(f"  - {s}" for s in (d.get("key_strengths") or [])[:4])
    weaknesses = "\n".join(f"  - {w}" for w in (d.get("key_weaknesses_and_gaps") or [])[:5])
    return (
        f"### [{anon_id}]\n"
        f"- **Area:** {d.get('research_area', 'N/A')}\n"
        f"- **Technical Severity Assessment:** {d.get('overall_technical_severity', '')}\n"
        f"- **Novelty & Contribution Audit:** {d.get('core_contribution_and_novelty_verdict', '')}\n"
        f"- **Methodology & Soundness Audit:** {d.get('methodology_and_soundness_audit', '')}\n"
        f"- **Empirical Strength & Baselines Audit:** {d.get('empirical_strength_and_baseline_audit', '')}\n"
        f"- **Clarity & Presentation Audit:** {d.get('writing_and_presentation_audit', '')}\n"
        f"- **Key Strengths:**\n{strengths}\n"
        f"- **Concrete Weaknesses & Gaps (Most Fatal First):**\n{weaknesses}"
    )


def ranking_prompt(anon_ids, blocks):
    return (
        "STRICT OFFLINE COMPARATIVE RANKING: Do NOT call any search, web, or file tools. "
        "Judge EXCLUSIVELY from the anonymized Forensic Technical Dossiers below. Keep reasoning concise and call `finish` promptly.\n\n"
        f"Compare all {len(anon_ids)} anonymized manuscripts head-to-head across 5 technical dimensions: "
        "`novelty`, `methodology`, `experiments`, `clarity`, and `overall`.\n"
        f"Valid paper IDs (EVERY dimension list MUST contain ALL {len(anon_ids)} IDs exactly once, ordered BEST to WORST with NO ties):\n"
        f"{', '.join(anon_ids)}\n\n"
        "For `relative_scores`, assign each paper a continuous 1.0-10.0 score anchored so the MEDIAN paper of this cohort "
        "sits near 6.5, using the spread (e.g., 3.0 to 9.5) to reflect genuine relative quality gaps.\n"
        "For `brief_rationales`, give 1 concise sentence per paper explaining its standing relative to the cohort.\n\n"
        "COHORT TECHNICAL DOSSIERS:\n" + "\n\n".join(blocks)
    )


def select_refs_deterministic(cand_pid, ref_pool, split_name, k=10):
    eligible = [r for r in ref_pool if r["paper_id"] != cand_pid]
    seed_val = int(hashlib.sha256(f"refsel:{split_name}:{cand_pid}".encode("utf-8")).hexdigest()[:16], 16)
    return random.Random(seed_val).sample(eligible, min(k, len(eligible)))


target_splits = (args.get("splits") if isinstance(args, dict) else None) or ["cal_2023", "test_2025", "iclr26_tier"]
k_refs = int((args.get("k") if isinstance(args, dict) else None) or 10)
n_perm = int((args.get("permutations") if isinstance(args, dict) else None) or 3)
concurrency = int((args.get("concurrency") if isinstance(args, dict) else None) or 20)

split_defs = {
    "cal_2023": (
        json.loads((PROC / "openreview_cal.json").read_text(encoding="utf-8")),
        json.loads((PROC / "openreview_cal_refs.json").read_text(encoding="utf-8")),
    ),
    "test_2025": (
        json.loads((PROC / "openreview_test.json").read_text(encoding="utf-8")),
        json.loads((PROC / "openreview_test_refs.json").read_text(encoding="utf-8")),
    ),
    "iclr26_tier": (
        json.loads((PROC / "iclr26_tier_test.json").read_text(encoding="utf-8")),
        json.loads((PROC / "iclr26_refs.json").read_text(encoding="utf-8")),
    ),
}

dos_cache = load_cache(DOS_CKPT)
unique_papers = {}
for sname in target_splits:
    cands, refs = split_defs[sname]
    for r in cands + refs:
        unique_papers[r["paper_id"]] = r

pending_dos = []
for pid, rec in unique_papers.items():
    ck = make_key("dossier", "v2_forensic", PROVIDER, MODEL_NAME, pid)
    if ck not in dos_cache:
        pending_dos.append((ck, pid, rec["blind_text"]))

log(f"Stage A Forensic Dossiers ({target_splits}): unique={len(unique_papers)}, cached={len(unique_papers)-len(pending_dos)}, pending={len(pending_dos)}")

sem = asyncio.Semaphore(concurrency)
dos_done = 0


async def run_dos(item):
    global dos_done
    ck, pid, txt = item
    async with sem:
        for attempt in range(2):
            try:
                out = await asyncio.wait_for(
                    agent(
                        dossier_prompt(txt),
                        schema=DOSSIER_SCHEMA,
                        role=f"G4N Audit {pid}",
                        type_name="offline_blind_reviewer",
                        model="inherit",
                    ),
                    timeout=180,
                )
                rec = {
                    "cache_key": ck,
                    "saved_at": time.time(),
                    "paper_key": pid,
                    "model": MODEL_TAG,
                    "dossier": out,
                }
                dos_cache[ck] = rec
                append_one(DOS_CKPT, rec)
                dos_done += 1
                if dos_done % 25 == 0 or dos_done == len(pending_dos):
                    log(f"  Stage A progress: {dos_done}/{len(pending_dos)}")
                return True
            except Exception as e:
                if attempt == 1:
                    log(f"  [WARN] Stage A failed {pid}: {str(e)[:100]}")
                    return False


if pending_dos:
    phase(f"Stage A Forensic Audits ({len(pending_dos)} pending, concurrency={concurrency})")
    await asyncio.gather(*[run_dos(it) for it in pending_dos])

dossiers_by_pid = {}
for pid in unique_papers:
    ck = make_key("dossier", "v2_forensic", PROVIDER, MODEL_NAME, pid)
    if ck in dos_cache:
        dossiers_by_pid[pid] = dos_cache[ck]["dossier"]

# Stage B
rank_cache = load_cache(RANK_CKPT)
pending_rank = []
for sname in target_splits:
    cands, refs = split_defs[sname]
    for rec in cands:
        pid = rec["paper_id"]
        if pid not in dossiers_by_pid:
            continue
        chosen_refs = select_refs_deterministic(pid, refs, sname, k=k_refs)
        ref_ids = [r["paper_id"] for r in chosen_refs if r["paper_id"] in dossiers_by_pid]
        if len(ref_ids) < k_refs:
            continue
        cohort_ids = [pid] + ref_ids
        for perm_idx in range(n_perm):
            ck = make_key("rank_perm", "v2_forensic", PROVIDER, MODEL_NAME, pid, ref_ids, perm_idx, 42)
            if ck in rank_cache:
                continue
            seed_mat = f"42:{pid}:{','.join(ref_ids)}:{perm_idx}"
            perm_seed = int(hashlib.sha256(seed_mat.encode("utf-8")).hexdigest()[:16], 16)
            order = list(range(len(cohort_ids)))
            random.Random(perm_seed).shuffle(order)
            anon_ids, blocks, cand_aid = [], [], None
            for pos, idx in enumerate(order, start=1):
                aid = f"Paper_{pos:02d}"
                anon_ids.append(aid)
                blocks.append(render_dossier(dossiers_by_pid[cohort_ids[idx]], aid))
                if idx == 0:
                    cand_aid = aid
            pending_rank.append((ck, sname, pid, ref_ids, perm_idx, cand_aid, anon_ids, blocks))

log(f"Stage B Comparative Ranking ({target_splits}): pending_perms={len(pending_rank)}")
rank_done = 0


async def run_rank(item):
    global rank_done
    ck, sname, pid, ref_ids, perm_idx, cand_aid, anon_ids, blocks = item
    async with sem:
        for attempt in range(2):
            try:
                out = await asyncio.wait_for(
                    agent(
                        ranking_prompt(anon_ids, blocks),
                        schema=RANK_SCHEMA,
                        role=f"G4N Rank {pid} p{perm_idx}",
                        type_name="offline_blind_reviewer",
                        model="inherit",
                    ),
                    timeout=180,
                )
                rec = {
                    "cache_key": ck,
                    "saved_at": time.time(),
                    "split": sname,
                    "candidate_key": pid,
                    "ref_ids": ref_ids,
                    "perm_idx": perm_idx,
                    "candidate_anon_id": cand_aid,
                    "model": MODEL_TAG,
                    "parsed": out,
                }
                append_one(RANK_CKPT, rec)
                rank_done += 1
                if rank_done % 30 == 0 or rank_done == len(pending_rank):
                    log(f"  Stage B progress: {rank_done}/{len(pending_rank)}")
                return True
            except Exception as e:
                if attempt == 1:
                    log(f"  [WARN] Stage B failed {pid} p{perm_idx}: {str(e)[:100]}")
                    return False


if pending_rank:
    phase(f"Stage B Comparative Ranking ({len(pending_rank)} pending, concurrency={concurrency})")
    await asyncio.gather(*[run_rank(it) for it in pending_rank])

# Also compute blind naive baseline for iclr26_tier so Exp 2 compares P-Accept vs Naive on ICLR 2026
if "iclr26_tier" in target_splits:
    NAIVE_CKPT = RAW_EVALS / "or_naive_antigravity_gemini-4-neon.jsonl"
    NAIVE_SCHEMA = {
        "type": "object",
        "properties": {
            "novelty": {"type": "number"},
            "methodology": {"type": "number"},
            "experiments": {"type": "number"},
            "clarity": {"type": "number"},
            "overall_score": {"type": "number"},
            "verbalized_p_accept": {"type": "number"},
            "decision": {"type": "string"},
            "summary": {"type": "string"},
        },
        "required": ["novelty", "methodology", "experiments", "clarity", "overall_score", "verbalized_p_accept", "decision", "summary"],
    }
    n_cache = load_cache(NAIVE_CKPT)
    pending_n = []
    for rec in split_defs["iclr26_tier"][0]:
        pid = rec["paper_id"]
        ck = make_key("naive_abs", "v1", "blind", "ICLR", PROVIDER, MODEL_NAME, pid)
        if ck not in n_cache:
            pending_n.append((ck, pid, rec["blind_text"]))

    async def run_n26(it):
        ck, pid, txt = it
        async with sem:
            for att in range(2):
                try:
                    prompt = (
                        "STRICT OFFLINE BLIND EVALUATION: Do NOT call any search, web, or file tools. "
                        "Judge EXCLUSIVELY from the manuscript text below. Keep reasoning concise and call `finish` promptly.\n\n"
                        "Evaluate the following anonymized manuscript for potential acceptance at ICLR.\n"
                        "overall_score 1-10 (1=strong reject, 5=marginally below, 6=marginally above, 8=accept, 10=strong accept); "
                        "verbalized_p_accept in [0,1]; decision: 'Accept' or 'Reject'; summary: 2 concise sentences.\n\n"
                        f"MANUSCRIPT:\n{txt}"
                    )
                    o = await asyncio.wait_for(
                        agent(prompt, schema=NAIVE_SCHEMA, role=f"G4N N26 {pid}", type_name="offline_blind_reviewer", model="inherit"),
                        timeout=180,
                    )
                    append_one(
                        NAIVE_CKPT,
                        {
                            "cache_key": ck,
                            "saved_at": time.time(),
                            "paper_key": pid,
                            "venue": "ICLR",
                            "condition": "blind",
                            "model": MODEL_TAG,
                            "novelty": float(o.get("novelty", 5.0)),
                            "methodology": float(o.get("methodology", 5.0)),
                            "experiments": float(o.get("experiments", 5.0)),
                            "clarity": float(o.get("clarity", 5.0)),
                            "overall_score": float(o.get("overall_score", 5.0)),
                            "verbalized_p_accept": max(0.0, min(1.0, float(o.get("verbalized_p_accept", 0.5)))),
                            "decision": str(o.get("decision", "")),
                            "summary": str(o.get("summary", "")),
                        },
                    )
                    return True
                except Exception:
                    if att == 1:
                        return False

    if pending_n:
        phase(f"ICLR 2026 Naive Baseline ({len(pending_n)} pending)")
        await asyncio.gather(*[run_n26(it) for it in pending_n])

log(f"Gemini 4 Neon Experiment 2 ({target_splits}) COMPLETE! dos_done={dos_done}, rank_done={rank_done}")

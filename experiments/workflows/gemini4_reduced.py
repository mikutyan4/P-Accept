"""Workflow: Quota-safe Gemini 4 Neon Plan B (~291 calls total, M=1, compacted dossiers).

Scope (approved Plan B — ~35-50% of one 5-hour Antigravity window):
  - Exp 2 (116 calls): ICLR 2025 held-out test using the 116 already-cached test dossiers and
    K=10 references drawn strictly from the 43 already-cached ICLR 2025 ref dossiers (ZERO new
    ICLR dossiers!), M=1 permutation, deterministically compacted to <= 2,200 chars per dossier
    (~6k input tokens vs 35k uncompacted).
  - Exp 4 (~175 calls): ALL 15 Architecture Best Papers + 30 Regular Accepted Papers (5 per venue
    across all 6 venues) + 60 fixed prior-year refs (10 per venue). Uses concise Stage A audits
    (<= 350 words total JSON -> ~450 output tokens vs 3,180 earlier), M=1 Stage B rankings, and
    30 naive blind calls for the regular papers (all 15 Best Papers already cached from Exp 1).

Quota protection: concurrency 8, 1 retry, immediate global stop on any 429 / RESOURCE_EXHAUSTED,
per-item instant JSONL checkpointing.
"""

import asyncio
import hashlib
import json
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
RAW = ROOT / "results" / "raw_evals"
PROVIDER = "antigravity"
MODEL_NAME = "gemini-4-neon"
MODEL_TAG = f"{PROVIDER}:{MODEL_NAME}"
N_PERM = 1
K_REFS = 10
REG_PER_VENUE = 5
CONCURRENCY = int((args.get("concurrency") if isinstance(args, dict) else None) or 8)
PARTS = (args.get("parts") if isinstance(args, dict) else None) or ["exp2", "exp4"]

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
        "research_area", "core_contribution_and_novelty_verdict", "methodology_and_soundness_audit",
        "empirical_strength_and_baseline_audit", "writing_and_presentation_audit",
        "key_strengths", "key_weaknesses_and_gaps", "overall_technical_severity",
    ],
}
RANK_SCHEMA = {
    "type": "object",
    "properties": {
        "rankings": {
            "type": "object",
            "properties": {d: {"type": "array", "items": {"type": "string"}} for d in ["novelty", "methodology", "experiments", "clarity", "overall"]},
            "required": ["novelty", "methodology", "experiments", "clarity", "overall"],
        },
        "relative_scores": {"type": "object", "additionalProperties": {"type": "number"}},
        "brief_rationales": {"type": "object", "additionalProperties": {"type": "string"}},
    },
    "required": ["rankings", "relative_scores", "brief_rationales"],
}
NAIVE_SCHEMA = {
    "type": "object",
    "properties": {k: {"type": "number"} for k in ["novelty", "methodology", "experiments", "clarity", "overall_score", "verbalized_p_accept"]}
    | {"decision": {"type": "string"}, "summary": {"type": "string"}},
    "required": ["novelty", "methodology", "experiments", "clarity", "overall_score", "verbalized_p_accept", "decision", "summary"],
}


def make_key(*parts):
    return hashlib.sha256(json.dumps(list(parts), sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:24]


def load_cache(path):
    cache = {}
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(ln)
                if "cache_key" in rec:
                    cache[rec["cache_key"]] = rec
            except Exception:
                pass
    return cache


def append_one(path, entry):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _clip(text, limit):
    s = " ".join(str(text or "").split())
    if len(s) <= limit:
        return s
    cut = s[:limit]
    last_dot = cut.rfind(". ")
    if last_dot > int(0.6 * limit):
        return cut[: last_dot + 1]
    return cut.rstrip() + "..."


def render_compact_dossier(d, anon_id):
    """Deterministically compact a forensic dossier to <= ~2,200 chars (~550 tokens) for quota-safe Stage B."""
    strengths = "\n".join(f"  - {_clip(s, 145)}" for s in (d.get("key_strengths") or [])[:3])
    weaknesses = "\n".join(f"  - {_clip(w, 155)}" for w in (d.get("key_weaknesses_and_gaps") or [])[:4])
    return (
        f"### [{anon_id}]\n"
        f"- **Area:** {_clip(d.get('research_area', 'N/A'), 60)}\n"
        f"- **Severity:** {_clip(d.get('overall_technical_severity', ''), 260)}\n"
        f"- **Novelty:** {_clip(d.get('core_contribution_and_novelty_verdict', ''), 340)}\n"
        f"- **Method:** {_clip(d.get('methodology_and_soundness_audit', ''), 340)}\n"
        f"- **Experiments:** {_clip(d.get('empirical_strength_and_baseline_audit', ''), 380)}\n"
        f"- **Clarity:** {_clip(d.get('writing_and_presentation_audit', ''), 200)}\n"
        f"- **Strengths:**\n{strengths}\n"
        f"- **Weaknesses:**\n{weaknesses}"
    )


def concise_dossier_prompt(blind_text):
    neutral = blind_text
    if neutral.startswith("# [Paper_"):
        nl = neutral.find("\n")
        neutral = "# [Manuscript]" + neutral[nl:]
    return (
        "STRICT OFFLINE BLIND AUDIT: Do NOT call any search, web, or file tools. Judge EXCLUSIVELY from the anonymized "
        "manuscript below. Keep internal reasoning brief and call `finish` promptly in ONE turn.\n\n"
        "Write a CONCISE, unvarnished Forensic Technical Audit (TOTAL JSON output MUST stay under 350 words — "
        "1 to 2 blunt sentences per prose field, 2-3 short bullets for strengths, 3-4 short bullets for weaknesses).\n"
        "- Do NOT flatter or smooth over weaknesses; cite exact experimental scale, missing baselines/ablations, "
        "unproven claims, or genuine breakthroughs observed in the text.\n"
        "- Do NOT assign an accept/reject decision or numeric grade.\n\n"
        f"MANUSCRIPT TEXT:\n{neutral}"
    )


def ranking_prompt(anon_ids, blocks):
    return (
        "STRICT OFFLINE COMPARATIVE RANKING: Do NOT call any search, web, or file tools. Judge EXCLUSIVELY from the "
        "anonymized Forensic Technical Dossiers below. Keep reasoning brief and call `finish` promptly in ONE turn.\n\n"
        f"Compare all {len(anon_ids)} anonymized manuscripts head-to-head across 5 technical dimensions: "
        "`novelty`, `methodology`, `experiments`, `clarity`, and `overall`.\n"
        f"Valid paper IDs (EVERY list MUST contain ALL {len(anon_ids)} IDs exactly once, ordered BEST to WORST with NO ties):\n"
        f"{', '.join(anon_ids)}\n\n"
        "- `relative_scores`: assign each paper a 1.0-10.0 score with the cohort MEDIAN near 6.5 (use spread 3.0-9.5).\n"
        "- `brief_rationales`: <= 15 words per paper (keep output compact!).\n\n"
        "COHORT TECHNICAL DOSSIERS:\n" + "\n\n".join(blocks)
    )


def naive_prompt(venue, text):
    return (
        "STRICT OFFLINE BLIND EVALUATION: Do NOT call any search, web, or file tools. Judge EXCLUSIVELY from the "
        "manuscript text below. Keep reasoning brief and call `finish` promptly in ONE turn.\n\n"
        f"Evaluate the following anonymized manuscript for potential acceptance at {venue}.\n"
        "Rubric: overall_score 1-10 (1=strong reject, 3=reject, 5=marginally below threshold, 6=marginally above, "
        "8=accept, 10=strong accept); verbalized_p_accept in [0.0, 1.0]; decision: 'Accept' or 'Reject'; "
        "summary: 2 short sentences (<= 40 words).\n\n"
        f"MANUSCRIPT:\n{text}"
    )


def build_rank_jobs(cand_pid, ref_ids, dossiers, cache, extra):
    jobs = []
    cohort = [cand_pid] + ref_ids
    for perm_idx in range(N_PERM):
        ck = make_key("rank_perm", "v2_compact", PROVIDER, MODEL_NAME, cand_pid, ref_ids, perm_idx, 42)
        if ck in cache:
            continue
        pseed = int(hashlib.sha256(f"42:{cand_pid}:{','.join(ref_ids)}:{perm_idx}".encode("utf-8")).hexdigest()[:16], 16)
        order = list(range(len(cohort)))
        random.Random(pseed).shuffle(order)
        aids, blocks, caid = [], [], None
        for pos, idx in enumerate(order, start=1):
            aid = f"Paper_{pos:02d}"
            aids.append(aid)
            blocks.append(render_compact_dossier(dossiers[cohort[idx]], aid))
            if idx == 0:
                caid = aid
        jobs.append({"ck": ck, "pid": cand_pid, "ref_ids": ref_ids, "perm_idx": perm_idx, "caid": caid, "aids": aids, "blocks": blocks, **extra})
    return jobs


sem = asyncio.Semaphore(CONCURRENCY)
STOP = {"flag": False, "reason": ""}
COUNTS = {"ok": 0, "fail": 0}


async def call_agent(prompt, schema, role):
    if STOP["flag"]:
        return None
    async with sem:
        for attempt in range(2):
            if STOP["flag"]:
                return None
            try:
                out = await asyncio.wait_for(
                    agent(prompt, schema=schema, role=role, type_name="offline_blind_reviewer", model="inherit"),
                    timeout=200,
                )
                COUNTS["ok"] += 1
                return out
            except Exception as e:
                msg = str(e)
                if "RESOURCE_EXHAUSTED" in msg or "429" in msg or "quota" in msg.lower():
                    STOP["flag"] = True
                    STOP["reason"] = msg[:200]
                    log(f"  [STOP] Quota exhausted, halting immediately: {msg[:150]}")
                    return None
                if attempt == 1:
                    COUNTS["fail"] += 1
                    log(f"  [WARN] {role} failed: {msg[:100]}")
    return None


async def run_dossiers(path, items):
    cache = load_cache(path)
    todo = [(make_key("dossier", "v2_forensic", PROVIDER, MODEL_NAME, pid), pid, txt) for pid, txt in items]
    todo = [t for t in todo if t[0] not in cache]
    log(f"  Concise Stage A dossiers pending: {len(todo)}")
    done = 0

    async def one(t):
        nonlocal done
        ck, pid, txt = t
        out = await call_agent(concise_dossier_prompt(txt), DOSSIER_SCHEMA, f"G4N Audit {pid}")
        if out is not None:
            append_one(path, {"cache_key": ck, "saved_at": time.time(), "paper_key": pid, "model": MODEL_TAG, "dossier": out})
            done += 1
            if done % 20 == 0 or done == len(todo):
                log(f"    Stage A saved: {done}/{len(todo)}")

    await asyncio.gather(*[one(t) for t in todo])
    cache = load_cache(path)
    return {pid: cache[make_key("dossier", "v2_forensic", PROVIDER, MODEL_NAME, pid)]["dossier"] for pid, _ in items if make_key("dossier", "v2_forensic", PROVIDER, MODEL_NAME, pid) in cache}


async def run_ranks(path, jobs):
    log(f"  Compacted Stage B ranking calls pending: {len(jobs)}")
    done = 0

    async def one(j):
        nonlocal done
        out = await call_agent(ranking_prompt(j["aids"], j["blocks"]), RANK_SCHEMA, f"G4N Rank {j['pid']} p{j['perm_idx']}")
        if out is not None:
            rec = {k: v for k, v in j.items() if k not in ("aids", "blocks", "ck", "caid", "pid")}
            rec.update({"cache_key": j["ck"], "saved_at": time.time(), "candidate_key": j["pid"], "candidate_anon_id": j["caid"], "model": MODEL_TAG, "parsed": out})
            append_one(path, rec)
            done += 1
            if done % 20 == 0 or done == len(jobs):
                log(f"    Stage B saved: {done}/{len(jobs)}")

    await asyncio.gather(*[one(j) for j in jobs])


# ---------------------------------------------------------------- Exp 2 (116 cached ICLR 2025 test, 0 new dossiers, M=1)
if "exp2" in PARTS and not STOP["flag"]:
    phase("Plan B Part 1: Gemini 4 Neon Exp 2 (ICLR 2025 test, 116 cached papers, M=1)")
    test = json.loads((PROC / "openreview_test.json").read_text(encoding="utf-8"))
    refs = json.loads((PROC / "openreview_test_refs.json").read_text(encoding="utf-8"))
    dos_path = RAW / "or_dossiers_antigravity_gemini-4-neon.jsonl"
    rank_path = RAW / "or_ranking_antigravity_gemini-4-neon.jsonl"
    dos_cache = load_cache(dos_path)
    dossiers = {}
    for r in test + refs:
        ck = make_key("dossier", "v2_forensic", PROVIDER, MODEL_NAME, r["paper_id"])
        if ck in dos_cache:
            dossiers[r["paper_id"]] = dos_cache[ck]["dossier"]

    cached_refs = [r for r in refs if r["paper_id"] in dossiers]
    cached_test = [r for r in test if r["paper_id"] in dossiers]
    log(f"  Using {len(cached_test)} cached test papers and {len(cached_refs)} cached ref papers (0 new dossiers)")

    rcache = load_cache(rank_path)
    jobs = []
    for rec in cached_test:
        pid = rec["paper_id"]
        elig = [r for r in cached_refs if r["paper_id"] != pid]
        seed_val = int(hashlib.sha256(f"refsel_cached:test_2025:{pid}".encode("utf-8")).hexdigest()[:16], 16)
        ref_ids = [r["paper_id"] for r in random.Random(seed_val).sample(elig, min(K_REFS, len(elig)))]
        jobs += build_rank_jobs(pid, ref_ids, dossiers, rcache, {"split": "test_2025"})
    await run_ranks(rank_path, jobs)

# ---------------------------------------------------------------- Exp 4 (ALL 15 Best + 30 Reg + 60 fixed refs, M=1)
if "exp4" in PARTS and not STOP["flag"]:
    phase("Plan B Part 2: Gemini 4 Neon Exp 4 (15 Best + 30 Regular, 6 venues, M=1)")
    arch = json.loads((PROC / "arch_validation.json").read_text(encoding="utf-8"))
    papers = arch["papers"]
    subset = []
    for pair in arch["pairs"]:
        refs10 = pair["ref_pool_ids"][:K_REFS]
        for pid in pair["award_ids"] + pair["regular_ids"][:REG_PER_VENUE]:
            subset.append((pair["test_venue_key"], pid, refs10))
    need = {}
    for _, pid, refs10 in subset:
        need[pid] = papers[pid]["blind_text"]
        for rid in refs10:
            need[rid] = papers[rid]["blind_text"]

    dos_path = RAW / "arch_dossiers_antigravity_gemini-4-neon.jsonl"
    rank_path = RAW / "arch_ranking_antigravity_gemini-4-neon.jsonl"
    naive_path = RAW / "arch_naive_antigravity_gemini-4-neon.jsonl"

    dossiers = await run_dossiers(dos_path, sorted(need.items()))

    if not STOP["flag"]:
        ncache = load_cache(naive_path) | load_cache(RAW / "exp1_naive_failures.jsonl")
        naive_todo = []
        for _, pid, _ in subset:
            venue = papers[pid]["venue"]
            ck = make_key("naive_abs", "v1", "blind", venue, PROVIDER, MODEL_NAME, pid)
            if ck not in ncache:
                naive_todo.append((ck, pid, venue))
        log(f"  Arch naive pending (regular papers only): {len(naive_todo)}")

        async def naive_one(t):
            ck, pid, venue = t
            o = await call_agent(naive_prompt(venue, papers[pid]["blind_text"]), NAIVE_SCHEMA, f"G4N Arch Naive {pid}")
            if o is not None:
                append_one(naive_path, {
                    "cache_key": ck, "saved_at": time.time(), "paper_key": pid, "venue": venue, "condition": "blind", "model": MODEL_TAG,
                    "novelty": float(o.get("novelty", 5)), "methodology": float(o.get("methodology", 5)),
                    "experiments": float(o.get("experiments", 5)), "clarity": float(o.get("clarity", 5)),
                    "overall_score": float(o.get("overall_score", 5)),
                    "verbalized_p_accept": max(0.0, min(1.0, float(o.get("verbalized_p_accept", 0.5)))),
                    "decision": str(o.get("decision", "")), "summary": str(o.get("summary", "")),
                })

        await asyncio.gather(*[naive_one(t) for t in naive_todo])

    if not STOP["flag"]:
        rcache = load_cache(rank_path)
        jobs = []
        for vk, pid, refs10 in subset:
            if pid not in dossiers or any(rid not in dossiers for rid in refs10):
                continue
            jobs += build_rank_jobs(pid, refs10, dossiers, rcache, {"venue_key": vk})
        await run_ranks(rank_path, jobs)

log(f"Gemini 4 Neon Plan B finished: ok_calls={COUNTS['ok']}, failed={COUNTS['fail']}, stopped={STOP['flag']} {STOP['reason'][:120]}")

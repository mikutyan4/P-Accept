"""Workflow script: Experiment 3 (Ablations) & Experiment 4 (Computer Architecture Zero-Shot) on Gemini 4 Neon (streaming)."""

import asyncio
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
RAW_EVALS = ROOT / "results" / "raw_evals"
PROVIDER = "antigravity"
MODEL_NAME = "gemini-4-neon"
MODEL_TAG = f"{PROVIDER}:{MODEL_NAME}"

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
        "You are a sharp, skeptical Program Committee Chair writing an unvarnished Forensic Technical Audit of an anonymized manuscript "
        "so it can be compared head-to-head against peer submissions.\n"
        "- DO NOT flatter or smooth over weaknesses. Weak or incremental manuscripts must read clearly weak; genuinely strong, "
        "rigorous manuscripts must read clearly strong.\n"
        "- Cite exact experimental/simulation/hardware scale, missing strong SOTA baselines, missing ablations, unproven claims, "
        "narrow scope, incremental novelty, or architectural/methodological flaws directly observed in the text.\n"
        "- Explicitly note genuine conceptual breakthroughs, end-to-end rigor, or unusually convincing validation when present.\n"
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


def naive_blind_prompt(venue, blind_text):
    return (
        "STRICT OFFLINE BLIND EVALUATION: Do NOT call any search, web, or file tools. "
        "Judge EXCLUSIVELY from the manuscript text below. Keep reasoning concise and call `finish` promptly.\n\n"
        f"Evaluate the following anonymized manuscript for potential acceptance at {venue}.\n"
        "Score rubric: overall_score 1-10 (1=strong reject, 3=reject, 5=marginally below threshold, "
        "6=marginally above threshold, 8=accept, 10=strong accept); verbalized_p_accept in [0.0, 1.0]; "
        "decision: 'Accept' or 'Reject'; summary: 2 concise sentences.\n\n"
        f"MANUSCRIPT:\n{blind_text}"
    )


mode = (args.get("mode") if isinstance(args, dict) else None) or "arch"
concurrency = int((args.get("concurrency") if isinstance(args, dict) else None) or 20)
sem = asyncio.Semaphore(concurrency)

if mode == "arch":
    arch_data = json.loads((PROC / "arch_validation.json").read_text(encoding="utf-8"))
    papers = arch_data["papers"]
    DOS_CKPT = RAW_EVALS / "arch_dossiers_antigravity_gemini-4-neon.jsonl"
    RANK_CKPT = RAW_EVALS / "arch_ranking_antigravity_gemini-4-neon.jsonl"
    NAIVE_CKPT = RAW_EVALS / "arch_naive_antigravity_gemini-4-neon.jsonl"

    dos_cache = load_cache(DOS_CKPT)
    pending_dos = []
    for pid, rec in sorted(papers.items()):
        ck = make_key("dossier", "v2_forensic", PROVIDER, MODEL_NAME, pid)
        if ck not in dos_cache:
            pending_dos.append((ck, pid, rec["blind_text"]))
    log(f"Arch Stage A: unique={len(papers)}, pending={len(pending_dos)}")
    d_cnt = 0

    async def run_d(it):
        global d_cnt
        ck, pid, txt = it
        async with sem:
            for att in range(2):
                try:
                    out = await asyncio.wait_for(
                        agent(dossier_prompt(txt), schema=DOSSIER_SCHEMA, role=f"G4N Arch Audit {pid}", type_name="offline_blind_reviewer", model="inherit"),
                        timeout=180,
                    )
                    r = {"cache_key": ck, "saved_at": time.time(), "paper_key": pid, "model": MODEL_TAG, "dossier": out}
                    dos_cache[ck] = r
                    append_one(DOS_CKPT, r)
                    d_cnt += 1
                    if d_cnt % 30 == 0 or d_cnt == len(pending_dos):
                        log(f"  Arch Stage A: {d_cnt}/{len(pending_dos)}")
                    return True
                except Exception as e:
                    if att == 1:
                        log(f"  [WARN] Arch Stage A failed {pid}: {str(e)[:90]}")
                        return False

    if pending_dos:
        phase(f"Arch Stage A ({len(pending_dos)} pending)")
        await asyncio.gather(*[run_d(it) for it in pending_dos])

    dossiers_by_pid = {
        pid: dos_cache[make_key("dossier", "v2_forensic", PROVIDER, MODEL_NAME, pid)]["dossier"]
        for pid in papers
        if make_key("dossier", "v2_forensic", PROVIDER, MODEL_NAME, pid) in dos_cache
    }

    rank_cache = load_cache(RANK_CKPT)
    naive_cache = load_cache(NAIVE_CKPT)
    pending_rank, pending_naive = [], []
    for pair in arch_data["pairs"]:
        vk = pair["test_venue_key"]
        ref_pool = [rid for rid in pair["ref_pool_ids"] if rid in dossiers_by_pid]
        for pid in pair["award_ids"] + pair["regular_ids"]:
            if pid not in dossiers_by_pid:
                continue
            p = papers[pid]
            nck = make_key("naive_abs", "v1", "blind", p["venue"], PROVIDER, MODEL_NAME, pid)
            if nck not in naive_cache:
                pending_naive.append((nck, pid, p["venue"], p["blind_text"]))
            seed_r = int(hashlib.sha256(f"archref:{vk}:{pid}".encode("utf-8")).hexdigest()[:16], 16)
            eligible = [rid for rid in ref_pool if rid != pid]
            chosen = random.Random(seed_r).sample(eligible, min(10, len(eligible)))
            cohort = [pid] + chosen
            for perm_idx in range(3):
                rck = make_key("rank_perm", "v2_forensic", PROVIDER, MODEL_NAME, pid, chosen, perm_idx, 42)
                if rck in rank_cache:
                    continue
                seed_m = f"42:{pid}:{','.join(chosen)}:{perm_idx}"
                pseed = int(hashlib.sha256(seed_m.encode("utf-8")).hexdigest()[:16], 16)
                order = list(range(len(cohort)))
                random.Random(pseed).shuffle(order)
                aids, blks, caid = [], [], None
                for pos, idx in enumerate(order, start=1):
                    aid = f"Paper_{pos:02d}"
                    aids.append(aid)
                    blks.append(render_dossier(dossiers_by_pid[cohort[idx]], aid))
                    if idx == 0:
                        caid = aid
                pending_rank.append((rck, vk, pid, chosen, perm_idx, caid, aids, blks))

    log(f"Arch Naive pending={len(pending_naive)}, Stage B pending={len(pending_rank)}")
    n_cnt, r_cnt = 0, 0

    async def run_n(it):
        global n_cnt
        ck, pid, venue, txt = it
        async with sem:
            for att in range(2):
                try:
                    o = await asyncio.wait_for(
                        agent(naive_blind_prompt(venue, txt), schema=NAIVE_SCHEMA, role=f"G4N Arch Naive {pid}", type_name="offline_blind_reviewer", model="inherit"),
                        timeout=180,
                    )
                    append_one(
                        NAIVE_CKPT,
                        {
                            "cache_key": ck,
                            "saved_at": time.time(),
                            "paper_key": pid,
                            "venue": venue,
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
                    n_cnt += 1
                    if n_cnt % 25 == 0 or n_cnt == len(pending_naive):
                        log(f"  Arch Naive: {n_cnt}/{len(pending_naive)}")
                    return True
                except Exception as e:
                    if att == 1:
                        log(f"  [WARN] Arch Naive failed {pid}: {str(e)[:90]}")
                        return False

    async def run_r(it):
        global r_cnt
        ck, vk, pid, chosen, perm_idx, caid, aids, blks = it
        async with sem:
            for att in range(2):
                try:
                    o = await asyncio.wait_for(
                        agent(ranking_prompt(aids, blks), schema=RANK_SCHEMA, role=f"G4N Arch Rank {pid} p{perm_idx}", type_name="offline_blind_reviewer", model="inherit"),
                        timeout=180,
                    )
                    append_one(
                        RANK_CKPT,
                        {
                            "cache_key": ck,
                            "saved_at": time.time(),
                            "venue_key": vk,
                            "candidate_key": pid,
                            "ref_ids": chosen,
                            "perm_idx": perm_idx,
                            "candidate_anon_id": caid,
                            "model": MODEL_TAG,
                            "parsed": o,
                        },
                    )
                    r_cnt += 1
                    if r_cnt % 30 == 0 or r_cnt == len(pending_rank):
                        log(f"  Arch Stage B: {r_cnt}/{len(pending_rank)}")
                    return True
                except Exception as e:
                    if att == 1:
                        log(f"  [WARN] Arch Rank failed {pid} p{perm_idx}: {str(e)[:90]}")
                        return False

    if pending_naive:
        phase(f"Arch Naive Baseline ({len(pending_naive)} pending)")
        await asyncio.gather(*[run_n(it) for it in pending_naive])
    if pending_rank:
        phase(f"Arch Stage B Comparative Ranking ({len(pending_rank)} pending)")
        await asyncio.gather(*[run_r(it) for it in pending_rank])
    log(f"Gemini 4 Neon Architecture Exp 4 COMPLETE! dos={d_cnt}, naive={n_cnt}, rank={r_cnt}")

elif mode == "ablations":
    test_data = json.loads((PROC / "openreview_test.json").read_text(encoding="utf-8"))
    test_refs = json.loads((PROC / "openreview_test_refs.json").read_text(encoding="utf-8"))
    abl_ids = set(json.loads((PROC / "exp3_ablation_ids.json").read_text(encoding="utf-8")))
    subset = [r for r in test_data if r["paper_id"] in abl_ids]

    DOS_CKPT = RAW_EVALS / "or_dossiers_antigravity_gemini-4-neon.jsonl"
    ABL_CKPT = RAW_EVALS / "exp3_ablations_antigravity_gemini-4-neon.jsonl"
    dos_cache = load_cache(DOS_CKPT)
    dossiers_by_pid = {
        r["paper_id"]: dos_cache[make_key("dossier", "v2_forensic", PROVIDER, MODEL_NAME, r["paper_id"])]["dossier"]
        for r in subset + test_refs
        if make_key("dossier", "v2_forensic", PROVIDER, MODEL_NAME, r["paper_id"]) in dos_cache
    }

    def tokenize(txt):
        return [w for w in re.findall(r"[a-z]{3,}", txt.lower()) if w not in {"the","and","for","with","that","this","from","are","our","which","have","can","using","paper","model","models","method","methods","results","based","show"}]
    doc_toks = {r["paper_id"]: tokenize(r.get("abstract_snippet") or r["blind_text"][:2000]) for r in subset + test_refs}
    df_cnt = {}
    for toks in doc_toks.values():
        for w in set(toks):
            df_cnt[w] = df_cnt.get(w, 0) + 1
    N_docs = len(doc_toks)
    vecs = {}
    for pid, toks in doc_toks.items():
        tf = {}
        for w in toks:
            tf[w] = tf.get(w, 0) + 1
        vec = {w: c * math.log((N_docs + 1) / (df_cnt.get(w, 1) + 1)) for w, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        vecs[pid] = {w: v / norm for w, v in vec.items()}
    def cos_sim(a, b):
        va, vb = vecs[a], vecs[b]
        return sum(v * vb.get(w, 0.0) for w, v in va.items())

    abl_cache = load_cache(ABL_CKPT)
    configs = [(3, 3, "random"), (5, 3, "random"), (10, 5, "random"), (15, 3, "random"), (10, 3, "topic_matched")]
    pending = []
    for k_val, m_val, strat in configs:
        for rec in subset:
            pid = rec["paper_id"]
            if pid not in dossiers_by_pid:
                continue
            elig = [r["paper_id"] for r in test_refs if r["paper_id"] != pid and r["paper_id"] in dossiers_by_pid]
            if strat == "random":
                s_val = int(hashlib.sha256(f"abl:{strat}:{k_val}:{pid}".encode("utf-8")).hexdigest()[:16], 16)
                chosen = random.Random(s_val).sample(elig, min(k_val, len(elig)))
            else:
                chosen = sorted(elig, key=lambda rid: -cos_sim(pid, rid))[:k_val]
            cohort = [pid] + chosen
            for perm_idx in range(m_val):
                ck = make_key("rank_perm", "v2_forensic", PROVIDER, MODEL_NAME, pid, chosen, perm_idx, 42)
                if ck in abl_cache:
                    continue
                seed_m = f"42:{pid}:{','.join(chosen)}:{perm_idx}"
                pseed = int(hashlib.sha256(seed_m.encode("utf-8")).hexdigest()[:16], 16)
                order = list(range(len(cohort)))
                random.Random(pseed).shuffle(order)
                aids, blks, caid = [], [], None
                for pos, idx in enumerate(order, start=1):
                    aid = f"Paper_{pos:02d}"
                    aids.append(aid)
                    blks.append(render_dossier(dossiers_by_pid[cohort[idx]], aid))
                    if idx == 0:
                        caid = aid
                pending.append((ck, f"K{k_val}_M{m_val}_{strat}", pid, chosen, perm_idx, caid, aids, blks))

    log(f"Exp 3 Ablations pending={len(pending)}")
    a_cnt = 0

    async def run_a(it):
        global a_cnt
        ck, tag, pid, chosen, perm_idx, caid, aids, blks = it
        async with sem:
            for att in range(2):
                try:
                    o = await asyncio.wait_for(
                        agent(ranking_prompt(aids, blks), schema=RANK_SCHEMA, role=f"G4N Abl {tag} {pid} p{perm_idx}", type_name="offline_blind_reviewer", model="inherit"),
                        timeout=180,
                    )
                    append_one(
                        ABL_CKPT,
                        {
                            "cache_key": ck,
                            "saved_at": time.time(),
                            "abl_tag": tag,
                            "candidate_key": pid,
                            "ref_ids": chosen,
                            "perm_idx": perm_idx,
                            "candidate_anon_id": caid,
                            "model": MODEL_TAG,
                            "parsed": o,
                        },
                    )
                    a_cnt += 1
                    if a_cnt % 40 == 0 or a_cnt == len(pending):
                        log(f"  Exp 3 Ablations: {a_cnt}/{len(pending)}")
                    return True
                except Exception as e:
                    if att == 1:
                        log(f"  [WARN] Abl failed {tag} {pid} p{perm_idx}: {str(e)[:90]}")
                        return False

    if pending:
        phase(f"Exp 3 Ablations ({len(pending)} pending)")
        await asyncio.gather(*[run_a(it) for it in pending])
    log(f"Gemini 4 Neon Exp 3 Ablations COMPLETE! done={a_cnt}/{len(pending)}")

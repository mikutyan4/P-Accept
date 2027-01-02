"""Offline citation-retrieval proxy for the catalog search, before PDF availability.

Run with PYTHONPATH pointing at the evaluator checkout's src directory. Use a
private output directory outside Git and the same underlying catalog in both runs.
Freeze once with the baseline checkout. Set PYTHONPATH to the updated src directory
before the final command. For same-year testing, use another DIR, --ref-year 2027
in all commands and --size 100 during the freeze. For the disjoint replication,
use another DIR with --ref-year 2027 and add these flags during the freeze:
    --size 300 --seed 43028 --exclude DIR26/queries.json --exclude DIR27/queries.json
For the pre-contribution hybrid use --ablation hybrid. Optional BM25 controls
use --ablation metadata or --ablation terms in the updated
checkout. Give each control a distinct --run name and --compare baseline.

    python experiments/evaluate_peer_search.py --pool POOL --out DIR --freeze
    python experiments/evaluate_peer_search.py --pool POOL --out DIR --run baseline
    python experiments/evaluate_peer_search.py --pool POOL --out DIR --run hybrid --ablation hybrid --compare baseline
    python experiments/evaluate_peer_search.py --pool POOL --out DIR --run contribution --compare hybrid

POOL contains papers_2027.jsonl and text_2027.jsonl from the archived manuscripts.
Only IDs, hashes, and labels are saved. Search receives the title and abstract only.
Hit measures whether a query retrieves any identified citation. Recall averages
the recovered fraction over queries. The primary endpoint is hit@10 within the
40-paper shortlist, before fetching. The experiment favors cited papers with long
titles and, for same-year retrieval, public preprints. Citation overlap cannot verify
peer quality or acceptance calibration. No model calls or downloads.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

from p_accept import presets

SEED = 43027
REFERENCES = re.compile(r"(?im)^\s*(?:\d+\.?\s*)?(references|bibliography|r e f e r e n c e s)[ \t]*$")
APPENDIX = re.compile(r"(?im)^\s*(?:A\.?\s+)?(?:appendix|appendices|supplementary material)\b|^[ \t]*A\.?[ \t]+[A-Z ]{5,}$")
ID = re.compile(rb'"id"\s*:\s*"([^"]+)"')


def words(text: str) -> tuple[str, ...]:
    text = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])", r"\1\2", text)
    return tuple(re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKD", text).lower()))


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def query_metadata(pool: Path):
    with (pool / "papers_2027.jsonl").open(encoding="utf-8") as f:
        return {p["id"]: (p["title"], p["abstract"]) for p in map(json.loads, f)
                if p.get("title") and p.get("abstract")}


def freeze(pool, queries, refs, size, seed, excluded):
    # Random order before checking citations, with no reviewer or decision fields.
    ref_ids = {p["openreview_id"] for p in refs}
    order = sorted(queries.keys() - excluded - ref_ids, key=lambda pid: digest([seed, pid]))
    candidates = set(order[:max(2048, size * 20)])
    counts = Counter(words(p["title"]) for p in refs)
    titles = defaultdict(list)
    for p in refs:
        key = words(p["title"])
        if len(key) >= 7 and counts[key] == 1:
            titles[key[:4]].append((key, p["openreview_id"]))

    def match(body):
        tokens = words(body)
        return {pid for i in range(len(tokens)) for key, pid in titles.get(tokens[i:i + 4], ())
                if tokens[i:i + len(key)] == key}

    # Read only candidate bibliographies for labels. They never enter the search queries.
    hits = {}
    with (pool / "text_2027.jsonl").open("rb") as f:
        for line in f:
            header = ID.search(line[:128])
            if not header or (pid := header[1].decode()) not in candidates:
                continue
            text = json.loads(line)["text"]
            heading = REFERENCES.search(text)
            if not heading:
                continue
            bib = APPENDIX.split(text[heading.end():], maxsplit=1)[0]
            citation_ids = match(bib) - match(" ".join(queries[pid])) - {pid}
            if citation_ids:
                hits[pid] = citation_ids

    selected = []
    seen = {words(queries[pid][0]) for pid in excluded}
    ref_titles = [presets.title_tokens(p["title"]) for p in refs]
    ref_titles.extend(presets.title_tokens(queries[pid][0]) for pid in excluded)
    for pid in order:
        if pid not in hits:
            continue
        title = queries[pid][0]
        key = words(title)
        if not key or key in counts or key in seen:
            continue
        tokens = presets.title_tokens(title)
        if any(presets.title_jaccard(tokens, t) >= .80 for t in ref_titles):
            continue
        selected.append({"id": pid, "query_hash": digest(queries[pid]), "cited": sorted(hits[pid])})
        seen.add(key)
        if len(selected) == size:
            return selected
    raise ValueError(f"Only {len(selected)} eligible queries. Use a smaller sample.")


@contextmanager
def ablation(mode):
    """Keep candidate filtering and tier balancing identical across BM25 variants."""
    if not mode:
        yield
        return
    from unittest.mock import patch
    from p_accept import peer_search

    original = peer_search.PeerIndex

    def build(records, index_path=None):
        if index_path is None:
            raise ValueError("Ablations require a matching abstract index")
        index = original(records, None if mode == "metadata" else index_path)
        if mode == "terms":
            # Keep lexical features derived from abstracts, disabling only projection.
            index.vectors = None
        return index

    peer_search._catalog_index.cache_clear()
    try:
        with patch.object(peer_search, "PeerIndex", build), patch.object(original, "score", original.topic_scores):
            yield
    finally:
        peer_search._catalog_index.cache_clear()


def evaluate(cases, queries, year):
    for case in cases:
        title, abstract = queries[case["id"]]
        if digest((title, abstract)) != case["query_hash"]:
            raise ValueError("Query metadata changed since freeze")
        _, matches = presets.search_preset_peers(
            abstract, "ICLR", candidate_title=title, ref_year=year, top_k=40,
        )
        ids = [p["openreview_id"] for p in matches]
        if case["id"] in ids or len(set(ids)) != len(ids) or len({words(p["title"]) for p in matches}) != len(ids):
            raise ValueError("Self-match or duplicate in results")
        yield {"id": case["id"], "peers": ids}


def scores(cases, rows):
    if [r["id"] for r in rows] != [c["id"] for c in cases]:
        raise ValueError("Paired comparison requires identical queries in the same order")
    result = {}
    for k in (10, 40):
        counts = [len(set(row["peers"][:k]) & set(c["cited"])) for c, row in zip(cases, rows)]
        result[f"hit@{k}"] = np.array(counts) > 0
        result[f"recall@{k}"] = np.array(counts) / [len(c["cited"]) for c in cases]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ref-year", type=int, choices=[2026, 2027], default=2026)
    parser.add_argument("--size", type=int, default=150)
    parser.add_argument("--seed", type=int, default=SEED, help="Query order when freezing")
    parser.add_argument("--exclude", type=Path, action="append", default=[], help="Prior query manifest to exclude")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--run")
    parser.add_argument("--compare")
    parser.add_argument("--ablation", choices=("metadata", "terms", "hybrid"))
    args = parser.parse_args()
    if args.size < 1 or (args.compare and not args.run):
        parser.error("Use positive sample sizes and --compare only with --run")
    for name in (args.run, args.compare):
        if name is not None and not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            parser.error("Use a simple label for each run")
    if args.run == "queries":
        parser.error("The queries manifest is reserved")
    if args.ablation and (not args.run or not hasattr(presets, "catalog_scores")):
        parser.error("Ablation runs require the updated search code")
    if not args.freeze and (args.exclude or args.seed != SEED):
        parser.error("--seed and --exclude are for --freeze only")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    manifest = args.out / "queries.json"
    queries = query_metadata(args.pool)
    preset = presets.resolve_preset("ICLR", ref_year=args.ref_year)
    if not preset or preset["year"] != args.ref_year:
        parser.error("An exact ICLR catalog is required")
    refs = presets.load_preset_papers(preset)
    catalog_hash = digest(sorted((p["openreview_id"], p["title"]) for p in refs))
    if args.freeze:
        if manifest.exists():
            parser.error("Refusing to replace a frozen query set")
        previous = [json.loads(path.read_text()) for path in args.exclude]
        excluded = {c["id"] for prior in previous for c in prior["cases"]}
        cases = freeze(args.pool, queries, refs, args.size, args.seed, excluded)
        manifest.write_text(json.dumps({"seed": args.seed, "year": args.ref_year,
                                        "excluded_manifest_hashes": [digest(m) for m in previous],
                                        "catalog_hash": catalog_hash, "cases": cases}, indent=2))
        print(f"Frozen {len(cases)} queries with {sum(len(c['cited']) for c in cases)} citation links")
        return
    frozen = json.loads(manifest.read_text())
    if frozen["year"] != args.ref_year or frozen["catalog_hash"] != catalog_hash:
        parser.error("Catalog identity mismatch")
    cases = frozen["cases"]
    run_hashes = {
        "manifest": digest(frozen),
        "catalog": digest(refs),
        "presets.py": hashlib.sha256(Path(presets.__file__).read_bytes()).hexdigest(),
        "experiment": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    if hasattr(presets, "catalog_scores"):
        source = Path(presets.__file__).with_name("peer_search.py")
        index = presets._presets_dir() / f"{preset['key']}.search.npz"
        run_hashes["peer_search.py"] = hashlib.sha256(source.read_bytes()).hexdigest()
        run_hashes["index"] = hashlib.sha256(index.read_bytes()).hexdigest()
    rows = []
    with ablation(args.ablation), (args.out / f"{args.run}.jsonl").open("x") as out:
        for row in evaluate(cases, queries, args.ref_year):
            out.write(json.dumps(row) + "\n")
            out.flush()
            rows.append(row)
    current = scores(cases, rows)
    summary = {"ablation": args.ablation, "hashes": run_hashes, "queries": len(cases), "citations": sum(len(c["cited"]) for c in cases),
               "means": {key: float(values.mean()) for key, values in current.items()}}
    if args.compare:
        prev_hashes = json.loads((args.out / f"{args.compare}.json").read_text()).get("hashes")
        if prev_hashes and any(prev_hashes[k] != run_hashes[k] for k in ("manifest", "catalog")):
            parser.error("Different query manifest or catalog in previous run")
        previous = (args.out / f"{args.compare}.jsonl").read_text().splitlines()
        baseline = scores(cases, list(map(json.loads, previous)))
        summary["baseline_means"] = {k: float(v.mean()) for k, v in baseline.items()}
        rng = np.random.default_rng(frozen["seed"])
        samples = rng.integers(len(cases), size=(10000, len(cases)))
        summary["paired_changes"] = {}
        for metric, values in current.items():
            change = values.astype(float) - baseline[metric]
            summary["paired_changes"][metric] = {
                "mean": float(change.mean()), "bootstrap_95": np.quantile(
                    change[samples].mean(axis=1), [.025, .975]).tolist(),
                "wins": int((change > 0).sum()), "losses": int((change < 0).sum()),
            }
    report = json.dumps(summary, indent=2)
    (args.out / f"{args.run}.json").write_text(report)
    print(report)


if __name__ == "__main__":
    main()

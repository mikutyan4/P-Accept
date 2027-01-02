"""Paired offline diagnostic using body structure as a proxy independent of abstract matching.

Freeze once, then rank with two checkouts and the same manifest. See docs/peer-search.md.
The private directory contains paper IDs and must stay out of version control.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from p_accept.presets import load_preset_papers, resolve_preset, search_preset_peers

SEED = 43030
ID = re.compile(rb'"id"\s*:\s*"([^"]+)"')
INTRO = re.compile(r"(?im)^[ \t]*(?:1\.?\s+)?introduction\s*$")
END = re.compile(r"(?im)^[ \t]*(?:references|bibliography|acknowledg[e]?ments)\s*$")
STATEMENT = re.compile(r"(?im)^[ \t]*(theorem|proposition|lemma)\s+(\d+(?:\.\d+)*)\b")
TABLE = re.compile(r"(?im)^[ \t]*table\s+(\d+)\s*[:.]")
EXPERIMENT = re.compile(r"(?m)^(?:[\d.]+\s+)?[A-Z -]{0,30}\b(?:EXPERIMENTS?|EXPERIMENTAL|EVALUATION|EMPIRICAL)\b[A-Z -]{0,38}$")
METHOD = re.compile(r"(?m)^(?:[\d.]+\s+)?[A-Z -]{0,30}\b(?:METHODS?|METHODOLOGY|APPROACH|ARCHITECTURE|ALGORITHM|FRAMEWORK)\b[A-Z -]{0,38}$")


def body_type(text: str, *, strict: bool = False) -> str:
    """Only the body after the introduction heading supplies the proxy labels."""
    start = INTRO.search(text)
    if start is None:
        return "other"
    text = text[start.end():]
    main = END.split(text, maxsplit=1)[0]
    formal = {(kind.lower(), num) for kind, num in STATEMENT.findall(main)}
    evaluation = EXPERIMENT.search(main)
    tables = set(TABLE.findall(main))
    if strict:
        # Sensitivity check after finding mixed-case headings and run-in captions.
        # Keep borderline/hybrid bodies outside the two high-specificity groups.
        signs = re.search(r"(?i)\b(?:experiments?|experimental (?:results|setup)|"
                          r"ablations?|empirical evaluation|datasets?)\b", main)
        if (len(formal) >= 3 and any(k == "theorem" for k, _ in formal)
                and re.search(r"(?im)^\s*proof\b", text) and not signs and not tables):
            return "theory"
        if (len(tables) >= 3 and EXPERIMENT.search(main.upper()) and METHOD.search(main.upper())
                and not re.search(r"(?i)\b(?:theorem|lemma|proposition|proof)\b", text)):
            return "method"
        return "other"
    if (len(formal) >= 2 and any(kind == 'theorem' for kind, _ in formal)
            and not evaluation and len(tables) <= 1):
        return "theory"
    if (not formal and evaluation and METHOD.search(main) and len(tables) >= 2
            and not re.search(r"(?i)\b(?:theorem|lemma|proposition|proof)\b", text)):
        return "method"
    return "other"


def catalog(year: int) -> dict:
    return {p["openreview_id"]: p["title"] for p in load_preset_papers(resolve_preset("ICLR", ref_year=year))}


def labels(pool: Path, year: int, papers: dict, strict: bool) -> dict:
    result = dict.fromkeys(papers, "other")
    with (pool / f"text_{year}.jsonl").open("rb") as raw:
        for line in raw:
            match = ID.search(line[:128])
            if match and (pid := match[1].decode()) in papers:
                result[pid] = body_type(json.loads(line)["text"], strict=strict)
    return result


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def queries(pool: Path, year: int, ids: set) -> dict:
    if year == 2027:
        import pyarrow.parquet as pq
        records = pq.read_table(pool / "submissions.parquet", columns=["id", "abstract"])
        return {p["id"]: p["abstract"] for p in records.to_pylist() if p["id"] in ids}
    with (pool / "papers_2026.jsonl").open() as raw:
        return {p["id"]: p["abstract"] for p in map(json.loads, raw) if p["id"] in ids}


def freeze(pool: Path, source: dict, target: dict, strict: bool) -> dict:
    year, ref_year = (2027, 2026) if strict else (2026, 2027)
    abstracts = queries(pool, year, set(source))
    source_labels = labels(pool, year, source, strict)
    selected = {}
    areas = {p["openreview_id"]: p["area"] for p in load_preset_papers(resolve_preset("ICLR", ref_year=year))}
    for kind in ("theory", "method"):
        ids = [pid for pid, label in source_labels.items() if label == kind and abstracts[pid]]
        # Exclude all learning-theory queries used in the earlier exploratory check.
        if not strict:
            ids = [pid for pid in ids if areas[pid] != "learning theory"]
        for pid in sorted(ids, key=lambda pid: digest((SEED, pid)))[:150]:
            selected[pid] = kind
    return {"query_types": selected, "types": labels(pool, ref_year, target, strict),
            "inputs": digest([(p, source[p], abstracts[p]) for p in selected]),
            "catalog": digest(target)}


def evaluate(pool: Path, manifest: dict, source: dict, target: dict, strict: bool):
    year, ref_year = (2027, 2026) if strict else (2026, 2027)
    labels = manifest["query_types"]
    abstracts = queries(pool, year, set(labels))
    if manifest["catalog"] != digest(target) or manifest["inputs"] != digest([(p, source[p], abstracts[p]) for p in labels]):
        raise ValueError("The frozen papers have changed")
    for pid, kind in labels.items():
        _, matches = search_preset_peers(abstracts[pid], "ICLR", candidate_title=source[pid], ref_year=ref_year, top_k=40)
        ids = [p["openreview_id"] for p in matches[:10]]
        if pid in ids or len(set(ids)) != 10:
            raise ValueError("Invalid shortlist")
        yield {"query": pid, "type": kind, "peers": ids}


def compare(manifest, runs):
    if any([(r["query"], r["type"]) for r in run] != list(manifest["query_types"].items()) for run in runs):
        raise ValueError("Expected paired cases")
    out = {}
    for kind, opposite in (("theory", "method"), ("method", "theory")):
        metrics = []
        for run in runs:
            bags = [Counter(manifest["types"][p] for p in r["peers"]) for r in run if r["type"] == kind]
            metrics.append(np.array([[c[opposite], c[kind], int(c[opposite] > 0)] for c in bags]))
        before, after = metrics
        n = len(before)
        sample = np.random.default_rng(SEED).integers(n, size=(10000, n))
        delta = (after - before)[sample].mean(axis=1)
        out[kind] = {"n": n}
        for j, key in enumerate(("opposite_slots", "same_slots", "queries_with_opposite")):
            out[kind][key] = {"before": int(before[:, j].sum()), "after": int(after[:, j].sum()),
                              "change_per_query": float((after[:, j] - before[:, j]).mean()),
                              "ci95": np.quantile(delta[:, j], [.025, .975]).tolist()}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", choices=["freeze", "baseline", "updated"], required=True)
    parser.add_argument("--strict", action="store_true", help="Run the stricter 2027-to-2026 sensitivity check")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    archive = args.out / "manifest.json"
    source, target = (catalog(2027), catalog(2026)) if args.strict else (catalog(2026), catalog(2027))
    if args.run == "freeze":
        manifest = freeze(args.pool, source, target, args.strict)
        with archive.open("x") as handle:
            json.dump(manifest, handle)
        print(Counter(manifest["query_types"].values()), Counter(manifest["types"].values()))
        return
    manifest = json.loads(archive.read_text())
    with (args.out / (args.run + ".jsonl")).open("x") as handle:
        for row in evaluate(args.pool, manifest, source, target, args.strict):
            print(json.dumps(row), file=handle, flush=True)
    if args.run == "updated":
        runs = [list(map(json.loads, (args.out / (run + ".jsonl")).read_text().splitlines()))
                for run in ("baseline", "updated")]
        print(json.dumps(compare(manifest, runs), indent=2))


if __name__ == "__main__":
    main()

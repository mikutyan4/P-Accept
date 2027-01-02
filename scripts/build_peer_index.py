"""Rebuild the compact, offline ICLR search indexes from pinned local abstracts."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from p_accept.peer_search import contribution_type, facets, terms

ROOT = Path(__file__).resolve().parents[1]


def abstracts(raw: Path, year: int):
    name = "papers_2026.jsonl" if year == 2026 else "submissions.parquet"
    path = raw / name
    expected = ("08f50d5091701988171e05078a448c1e1ee53eaeb4f700f633dfb0e303f0096d" if year == 2026 else
                json.loads((ROOT / "data/iclr_2027_sources.json").read_bytes())[name]["sha256"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected source file: {name}")
    if year == 2026:
        with path.open() as source:
            return {p["id"]: p["abstract"] for p in map(json.loads, source)}
    import pyarrow.parquet as pq
    rows = pq.read_table(path, columns=["id", "abstract"])
    return {p["id"]: p["abstract"] for p in rows.to_pylist()}


def top_terms(matrix, limit):
    # Only unordered, distinct term IDs are kept. No phrases or document text.
    out = np.full((matrix.shape[0], limit), -1, dtype=np.int16)
    for i in range(len(out)):
        sl = slice(matrix.indptr[i], matrix.indptr[i + 1])
        take = np.argsort(-matrix.data[sl], kind="stable")[:limit]
        out[i, :len(take)] = np.sort(matrix.indices[sl][take])
    return out


def build(raw, year, directory):
    key = f"iclr_{year}"
    papers = json.loads(gzip.decompress((directory / f"{key}.json.gz").read_bytes()))
    lookup = abstracts(raw, year)
    text = [lookup[p["openreview_id"]].strip() for p in papers]
    if not all(text):
        raise ValueError("Missing accepted abstract")
    # One vocabulary per year, fit only on that year's accepted corpus.
    tf = TfidfVectorizer(analyzer=terms, min_df=4, max_df=.5, max_features=14000,
                         sublinear_tf=True, dtype=np.float32)
    matrix = tf.fit_transform(text)
    dimensions = 128
    with threadpool_limits(limits=1):
        model = TruncatedSVD(dimensions, random_state=43, n_iter=7).fit(matrix)
    # Retain the strongest 16 signed coordinates per term to fit the package budget.
    basis = model.components_.T * tf.idf_[:, None]
    axes = np.argsort(-np.abs(basis), axis=1, kind="stable")[:, :16]
    values = np.take_along_axis(basis, axes, axis=1)
    scale = np.maximum(np.abs(values[:, 0]) / 127, 1e-10)
    parts = [facets(a) for a in text]
    problems, methods, evidence = zip(*parts)
    problems = [p["title"] + " " + s for p, s in zip(papers, problems)]
    kinds = [contribution_type(p["title"], a) for p, a in zip(papers, text)]
    destination = directory / f"{key}.search.npz"
    np.savez_compressed(destination, ids=[p["id"] for p in papers],
                        contribution=np.asarray(kinds, dtype=np.uint8),
                        terms=tf.get_feature_names_out().astype(str), dimensions=dimensions,
                        axes=axes.astype(np.uint8), scale=scale,
                        values=np.rint(values / scale[:, None]).astype(np.int8),
                        problem=top_terms(tf.transform(problems), 18),
                        method=top_terms(tf.transform(methods), 18),
                        evaluation=top_terms(tf.transform(evidence), 12))
    print(key, len(papers), destination.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=ROOT / "data/raw/iclr_pool")
    args = parser.parse_args()
    for year in (2026, 2027):
        build(args.pool, year, ROOT / "data/presets")

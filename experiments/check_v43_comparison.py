"""Recompute the ICLR 2027 comparison from anonymized scores and check both README charts."""

import csv
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "v43" / "iclr2027-comparison"
TIERS = ("withdrawn", "desk_reject", "rejected", "accepted", "proxy")


def read_rows(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def paired_auc(rows):
    """Evaluate both methods on every accepted/rejected pair, including proxy orals."""
    scores = np.array([[float(r["p_accept"]), float(r["direct_gpt"])] for r in rows])
    groups = np.array([r["tier"] for r in rows])
    positive = groups != "rejected"
    margins = scores[positive, None, :] - scores[~positive][None, :, :]
    credit = (margins > 1e-12) + 0.5 * (np.abs(margins) <= 1e-12)
    assert credit.shape == (33, 22, 2)

    # Resample papers, keeping the scores paired and each tier's size fixed.
    rng = np.random.default_rng(430055)
    n = 20_000
    index = []
    for tier in ("proxy", "accepted"):
        ids = np.flatnonzero(groups[positive] == tier)
        index.append(rng.choice(ids, size=(n, len(ids))))
    pos = np.concatenate(index, axis=1)
    neg = rng.integers(22, size=(n, 22))
    delta = credit[:, :, 0] - credit[:, :, 1]
    samples = delta[pos[:, :, None], neg[:, None, :]].mean(axis=(1, 2))
    return credit.mean(axis=(0, 1)), np.quantile(samples, [0.025, 0.975])


def main():
    rows = read_rows("scores.csv")
    counts = Counter(r["tier"] for r in rows)
    assert len({r["case"] for r in rows}) == len(rows)
    assert set(counts) == set(TIERS)
    assert (counts["rejected"], counts["accepted"], counts["proxy"]) == (22, 22, 11)
    assert counts["withdrawn"] == 3 * counts["desk_reject"]
    for r in rows:
        assert 0 <= float(r["p_accept"]) <= 1
        assert bool(r["direct_gpt"]) == (r["tier"] in TIERS[2:])
        if r["direct_gpt"]:
            assert 0 <= float(r["direct_gpt"]) <= 1
    means = []
    for tier in TIERS:
        avg = np.mean([float(r["p_accept"]) for r in rows if r["tier"] == tier])
        means.append(f"{avg:.1%}")
        print(f"{tier:12} n={counts[tier]:2d}  {avg:.1%}")

    decided = [r for r in rows if r["direct_gpt"]]
    (pa, direct), (lo, hi) = paired_auc(decided)
    print(f"P-Accept {pa:.4f}  Direct GPT {direct:.4f}")
    print(f"Difference {pa - direct:+.3f}  paired 95% interval [{lo:+.2f}, {hi:+.2f}]")

    # Human estimates are supplied by the archived scoring simulations.
    refs = read_rows("modeled_reviewers.csv")
    ranges = [f'{float(r["discrete"]):.2f}–{float(r["continuous"]):.2f}' for r in refs]
    assert len(ranges) == 2
    for suffix in ("", "_zh"):
        svg = ROOT / "figures" / f"v43_benchmarks{suffix}.svg"
        labels = ElementTree.parse(svg).findall(".//{*}text")
        values = [e.text for e in labels if e.get("text-anchor") == "end"]
        assert values[:10:2] == [f"({counts[tier]})" for tier in TIERS]
        assert values[1:10:2] == means
        assert values[10:14] == [ranges[0], f"{direct:.2f}", f"{pa:.2f}", ranges[1]]
        assert str(len(rows)) in [e.text for e in labels]
        print(f"{svg.name} OK")


if __name__ == "__main__":
    main()

"""Recalculate the README benchmark and check the English and Chinese SVGs."""

import csv
from collections import Counter
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree

from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "v43" / "iclr2027-comparison"
TIERS = ("withdrawn", "rejected", "accepted", "proxy")


def read_rows(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def auc(positive, negative):
    # The same ranking features can differ by one floating-point unit.
    return mean(
        0.5 if abs(a - b) < 1e-12 else int(a > b)
        for a in positive for b in negative
    )


def main():
    rows = read_rows("scores.csv")
    counts = Counter(r["tier"] for r in rows)
    assert len({r["case"] for r in rows}) == len(rows) == 64
    assert counts == dict(zip(TIERS, [9, 22, 22, 11]))
    groups = []
    for tier in TIERS:
        group = [float(r["p_accept"]) for r in rows if r["tier"] == tier]
        assert all(0 <= p <= 1 for p in group)
        groups.append(group)
        print(f"{tier:12} n={len(group):2d}  {mean(group):.1%}")

    withdrawn, rejected, accepted, proxy = groups
    expanded = auc(accepted + proxy, rejected + withdrawn)
    reviewed = auc(accepted + proxy, rejected)
    top = auc(proxy, rejected)
    assert expanded == 745 / 1023 and reviewed == 512.5 / 726 and top == 193 / 242
    decided = [r for r in rows if r["tier"] != "withdrawn"]
    assert len(decided) == 55 and sum(int(r["reviews"]) for r in decided) == 170
    rho = spearmanr(
        [float(r["p_accept"]) for r in decided],
        [float(r["mean_rating"]) for r in decided],
    ).statistic
    print(f"Expanded AUC {expanded:.4f}, reviewed AUC {reviewed:.4f}")
    print(f"Proxy vs reject AUC {top:.4f}, rating correlation {rho:.4f}")

    # The simulation results are supplied as aggregate inputs.
    refs = read_rows("modeled_reviewers.csv")
    ranges = []
    for model in ("one_reviewer", "committee"):
        pair = [r for r in refs if r["model"] == model]
        assert [r["scoring"] for r in pair] == ["discrete", "continuous"]
        metrics = ["auroc_all", "auroc_prx", "spearman_rho_vs_human_mean"]
        values = ["–".join(f"{float(r[key]):.2f}" for r in pair) for key in metrics]
        ranges.append(values[0])
        print(model, *values)

    for suffix in ("", "_zh"):
        svg = ROOT / "figures" / f"v43_benchmarks{suffix}.svg"
        doc = ElementTree.parse(svg)
        labels = doc.findall(".//{*}text")
        values = [e.text for e in labels if e.get("text-anchor") == "end"]
        assert values[:8:2] == [f"({len(g)})" for g in groups]
        assert values[1:8:2] == [f"{mean(g):.1%}" for g in groups]
        assert values[8:11] == [ranges[0], f"{reviewed:.2f}", ranges[1]]
        assert {"64", "0%", "60%", f"{expanded:.2f}"} <= {e.text for e in labels}
        bars = [r for r in doc.findall(".//{*}rect") if r.get("x") == "189"]
        assert len(bars) == 8
        for group, track, bar in zip(groups, bars[::2], bars[1::2]):
            fraction = float(bar.get("width")) / float(track.get("width"))
            assert abs(fraction * 0.60 - mean(group)) < 1e-5
        print(f"{svg.name} OK")


if __name__ == "__main__":
    main()

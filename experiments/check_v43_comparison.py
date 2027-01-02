"""Recalculate the README benchmark and check the English and Chinese SVGs."""

import csv
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree

from scipy.special import expit, logit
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


PRIOR = 0.330256
TEMPERATURE = 0.6


def display_score(p):
    anchor = logit(PRIOR)
    return 100 * expit(anchor + (logit(p) - anchor) / TEMPERATURE)


def check_display(groups):
    def order(a, b):
        return 0 if abs(a - b) < 1e-12 else (1 if a > b else -1)

    for a, b in combinations([p for group in groups for p in group], 2):
        assert order(a, b) == order(display_score(a) / 100, display_score(b) / 100)

    _, rejected, accepted, proxy = groups
    for label, transform in (("Original", float), ("Display / 100", lambda p: display_score(p) / 100)):
        errors = []
        for group, weight, y in [(rejected, 1 - PRIOR, 0), (accepted + proxy, PRIOR, 1)]:
            errors.append(weight * mean((transform(p) - y) ** 2 for p in group))
        print(f"{label} weighted Brier {sum(errors):.4f}")
    return [mean(map(display_score, group)) for group in groups]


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

    display_means = check_display(groups)
    for suffix in ("", "_zh"):
        svg = ROOT / "figures" / f"v43_benchmarks{suffix}.svg"
        doc = ElementTree.parse(svg)
        labels = doc.findall(".//{*}text")
        values = [e.text for e in labels if e.get("text-anchor") == "end"]
        assert values[:4] == [f"{v:.1f}" for v in display_means]
        assert values[4:7] == [ranges[0], f"{reviewed:.2f}", ranges[1]]
        assert {"0", "60", f"{expanded:.2f}", f"{reviewed:.2f}"} <= {e.text for e in labels}
        readme = "README_CN.md" if suffix else "README.md"
        details = DATA / readme
        assert f"T = {TEMPERATURE}" in details.read_text(encoding="utf-8")
        page = (ROOT / readme).read_text(encoding="utf-8")
        caption = page.split(f"(figures/{svg.name})", 1)[1].split("\n\n")[1]
        assert f"]({details.relative_to(ROOT).as_posix()})" in caption
        bars = [r for r in doc.findall(".//{*}rect") if r.get("x") == "160"]
        assert len(bars) == 8
        for score, track, bar in zip(display_means, bars[::2], bars[1::2]):
            fraction = float(bar.get("width")) / float(track.get("width"))
            assert 0 <= fraction <= 1 and abs(fraction * 60 - score) < 0.001
        print(f"{svg.name} OK")


if __name__ == "__main__":
    main()

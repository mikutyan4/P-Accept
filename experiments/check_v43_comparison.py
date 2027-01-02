"""Recalculate the README benchmark and check the English and Chinese SVGs."""

import csv
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree

import numpy as np
from scipy.special import expit, logit
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "v43" / "iclr2027-comparison"
TIERS = ("withdrawn", "rejected", "accepted", "proxy")


def read_rows(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def pair_credit(positive, negative):
    # The same ranking features can differ by one floating-point unit.
    diff = np.subtract.outer(positive, negative)
    return np.where(abs(diff) < 1e-12, 0.5, diff > 0)


def auc(positive, negative):
    return float(pair_credit(positive, negative).mean())


def compare_direct(decided):
    baseline = read_rows("direct_gpt.csv")
    direct = {r["case"]: float(r["p_accept"]) for r in baseline}
    assert len(baseline) == len(direct) == len(decided)
    assert set(direct) == {r["case"] for r in decided}
    assert all(0 <= p <= 1 for p in direct.values())

    def paired(*tiers):
        rows = sorted((r for r in decided if r["tier"] in tiers), key=lambda r: r["case"])
        return np.array([[float(r["p_accept"]), direct[r["case"]]] for r in rows])

    proxy, rejected = paired("proxy"), paired("rejected")
    comparisons = [
        ("Proxy vs reject", proxy, rejected, 204 / 242),
        ("Accept vs reject", paired("proxy", "accepted"), rejected, 493.5 / 726),
        ("Proxy vs rest", proxy, paired("accepted", "rejected"), 392.5 / 484),
    ]
    for label, pos, neg, expected in comparisons:
        pa, gpt = (pair_credit(pos[:, i], neg[:, i]) for i in range(2))
        assert gpt.mean() == expected
        # Resample papers by class, keeping the two scores for each paper together.
        rng = np.random.default_rng(27)
        i = rng.integers(len(pos), size=(20000, len(pos), 1))
        j = rng.integers(len(neg), size=(20000, 1, len(neg)))
        delta = (pa - gpt)[i, j].mean(axis=(1, 2))
        lo, hi = np.percentile(delta, [2.5, 97.5])
        print(f"{label}: P-Accept {pa.mean():.4f}, Direct GPT {gpt.mean():.4f}, "
              f"paired 95% CI for difference [{lo:+.3f}, {hi:+.3f}]")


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
    compare_direct(decided)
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

    summary = ROOT / "results" / "v41" / "v41_cv_summary.json"
    engine = json.loads(summary.read_text(encoding="utf-8"))["engines"]["v4_1"]
    architecture = round(engine["architecture_zero_shot"]["all_N45"]["roc_auc"], 3)
    baseline = ROOT / "results" / "gemini_reduced_analysis.json"
    exp4 = json.loads(baseline.read_text(encoding="utf-8"))["exp4"]
    direct = round(exp4["gpt_same_subset_naive_score"]["auroc"], 3)
    display_means = check_display(groups)
    for suffix in ("", "_zh"):
        svg = ROOT / "figures" / f"v43_benchmarks{suffix}.svg"
        doc = ElementTree.parse(svg)
        labels = doc.findall(".//{*}text")
        values = [e.text for e in labels if e.get("text-anchor") == "end"]
        assert values[:4] == [f"{v:.1f}" for v in display_means]
        assert values[4:7] == [ranges[0], f"{reviewed:.2f}", ranges[1]]
        assert {"0", "60", f"{expanded:.2f}", f"{reviewed:.2f}"} <= {e.text for e in labels}
        assert [e.text for e in labels].count(f"{architecture:.3f}") == 2
        assert labels[-4].text == f"{direct:.3f}" and labels[-2].text == f"{architecture:.3f}"
        assert labels[-3].text == ("GPT 直接打分" if suffix else "Direct GPT")
        for x, score in [("659", direct), ("750", architecture)]:
            bar = doc.find(f".//{{*}}rect[@x='{x}']")
            height = float(bar.get("height"))
            assert abs(height - 108 * score) < .001
            assert abs(float(bar.get("y")) + height - 361) < .001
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

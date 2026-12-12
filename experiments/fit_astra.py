"""Fit and cross-validate the two-stage adjustment from numerical Astra results.

No PDFs, credentials, or model calls are needed to reproduce the fit. The
input is stratified to make oral papers observable. Reweight both training
and evaluation to the venue prior and its accepted-paper tier mix.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from p_accept.adjusted import ACCEPT_LIFT, ASTRA, ASTRA_PROFILE, AcceptanceProfile, adjusted_probability
from p_accept.oral import eligible

OUT = Path(__file__).resolve().parents[1] / "results" / "astra"
# Freeze the ICLR 2025 settings used by the model run, including the original
# venue prior. Counts come from the bundled accepted-paper catalog.
PRIOR = 0.317
COUNTS = {"poster": 3110, "spotlight": 380, "oral": 213}
SEED = 63125


def population_weights(rows):
    """Post-stratification weights, normalized to a mean of one."""
    counts = Counter(row["tier"] for row in rows)
    share = {k: PRIOR * n / sum(COUNTS.values()) for k, n in COUNTS.items()}
    share["reject"] = 1 - PRIOR
    if counts.keys() != share.keys():
        raise ValueError("Expected decided ICLR papers in all four strata.")
    return np.array([len(rows) * share[r["tier"]] / counts[r["tier"]] for r in rows])


def fit(rows):
    """Positive-slope logistic recalibration with shrinkage towards identity."""
    weights = population_weights(rows)
    y = np.array([r["y_accept"] for r in rows])
    first = np.array([r["p_single_shot"] for r in rows])
    if not np.all((first > 0) & (first < 1)) or not np.array_equal(y, [r["tier"] in COUNTS for r in rows]):
        raise ValueError("Inconsistent decision labels or original scores.")
    if any(not 0 <= r["oral_raw"] <= 1 for r in rows):
        raise ValueError("Invalid oral standing.")
    x = np.column_stack((np.ones(len(rows)), logit(first) - logit(PRIOR)))
    identity = np.array([0.0, 1.0])

    def loss(params):
        scores = logit(PRIOR) + x @ params
        residual = params - identity
        # Independent Normal(0, 0.5^2) and Normal(1, 0.5^2) priors.
        value = weights @ (np.logaddexp(0, scores) - y * scores) + 2 * (residual @ residual)
        gradient = x.T @ (weights * (expit(scores) - y)) + 4 * residual
        return value, gradient

    opt = minimize(loss, identity, jac=True, method="L-BFGS-B", bounds=[(None, None), (1e-6, None)])
    if not opt.success:
        raise RuntimeError(opt.message)

    mass = defaultdict(float)
    for row, weight in zip(rows, weights):
        if row["y_accept"]:
            mass[round(row["oral_raw"], 8)] += weight / (len(rows) * PRIOR)
    return AcceptanceProfile(
        ASTRA, float(opt.x[0]), float(opt.x[1]), len(rows), int(y.sum()),
        [[score, mass[score]] for score in sorted(mass)],
    )


def cross_fit(rows):
    """Hold each paper out of both the logistic fit and the percentile lookup."""
    if len({r["paper_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate candidate in benchmark.")
    strata = [r["tier"] for r in rows]
    if not rows or min(Counter(strata).values()) < 4:
        raise ValueError("Four-fold calibration requires at least four members per tier.")
    folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
    result = [None] * len(rows)
    for fold, (train, test) in enumerate(folds.split(rows, strata)):
        profile = fit([rows[i] for i in train])
        for i in test:
            r = rows[i]
            gate = eligible(r["positioning"])
            pct = profile.percentile(r["oral_raw"])
            first, adjusted = adjusted_probability(
                r["p_single_shot"], PRIOR, quality=pct if gate else None, profile=profile
            )
            # Ablation: same attenuation, with the second score held at the median.
            _, fixed = adjusted_probability(
                r["p_single_shot"], PRIOR, quality=0.5 if gate else None, profile=profile
            )
            result[i] = dict(r, fold=fold, gated=gate, percentile_oof=pct, first_oof=first,
                             fixed_median_oof=fixed, adjusted_oof=adjusted)
    return result


def metrics(y, prob, weights):
    w = weights / weights.sum()
    bins = np.minimum((prob * 5).astype(int), 4)
    return {
        "n": len(y),
        "observed_rate": float(w @ y),
        "mean_prediction": float(w @ prob),
        "brier": float(w @ (y - prob) ** 2),
        "log_loss": float(-w @ (y * np.log(prob) + (1 - y) * np.log1p(-prob))),
        "ece_5": float(np.abs(np.bincount(bins, weights=w * (prob - y))).sum()),
        "auc": float(roc_auc_score(y, prob, sample_weight=w)) if len(np.unique(y)) == 2 else None,
    }


def paired_delta(y, original, updated, weights, strata):
    """Stratified paired bootstrap of fixed out-of-fold Brier differences."""
    rng = np.random.default_rng(SEED)
    delta = (updated - y) ** 2 - (original - y) ** 2
    draws = np.zeros(2000)
    for tier in np.unique(strata):
        idx = np.flatnonzero(strata == tier)
        sampled = rng.choice(idx, size=(len(draws), len(idx)))
        draws += (delta[sampled] * weights[sampled]).sum(axis=1) / weights.sum()
    return {
        "difference": float(np.average(delta, weights=weights)),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def oral_vs_poster(rows, *, gated_only=False, draws=5000):
    """Oral as the positive class, excluding spotlights. Resample papers within tier.

    Pairwise AUC gives ties half credit. The same bootstrap indices are used
    for all scores. This is uncertainty conditional on the fitted predictions.
    """
    sample = [r for r in rows if not gated_only or r["gated"]]
    positives = [r for r in sample if r["tier"] == "oral"]
    negatives = [r for r in sample if r["tier"] == "poster"]
    n, m = len(positives), len(negatives)
    if not n or not m:
        return None
    rng = np.random.default_rng(SEED)
    pos = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    neg = rng.multinomial(m, np.full(m, 1 / m), size=draws)
    scores, boot = {}, {}
    for field in ("p_single_shot", "p_oracle", "oral_raw", "percentile_oof"):
        strong = np.array([r[field] for r in positives]).round(12)
        ordinary = np.array([r[field] for r in negatives]).round(12)
        pairs = (1.0 + np.sign(strong[:, None] - ordinary[None, :])) / 2
        boot[field] = ((pos @ pairs) * neg).sum(axis=1) / (n * m)
        scores[field] = dict(auc=float(pairs.mean()), ci95=np.quantile(boot[field], [.025, .975]).tolist())
    delta = boot["oral_raw"] - boot["p_single_shot"]
    return dict(n_oral=n, n_poster=m, scores=scores, draws=draws,
                oral_minus_original=dict(delta=scores["oral_raw"]["auc"] - scores["p_single_shot"]["auc"],
                                         ci95=np.quantile(delta, [.025, .975]).tolist()))


def assess(rows):
    weights = population_weights(rows)
    y = np.array([r["y_accept"] for r in rows])
    tiers = np.array([r["tier"] for r in rows])
    gated = np.array([r["gated"] for r in rows])
    accepted = y == 1
    series = {key: np.array([r[key] for r in rows]) for key in (
        "p_single_shot", "first_oof", "fixed_median_oof", "adjusted_oof"
    )}
    series["venue_prior"] = np.full(len(rows), PRIOR)
    measures = {}
    for label, mask in [("all", np.ones(len(y), dtype=bool)), ("gated", gated), ("below", ~gated)]:
        measures[label] = {
            key: metrics(y[mask], p[mask], weights[mask]) for key, p in series.items()
        } if mask.any() else None
    def brier_deltas(mask):
        return {
            key: paired_delta(y[mask], p[mask], series["adjusted_oof"][mask], weights[mask], tiers[mask])
            for key, p in series.items() if key != "adjusted_oof"
        }
    oral = np.array([r["oral_raw"] for r in rows])
    rank = np.array([r["percentile_oof"] for r in rows])
    standing = {}
    for label, mask in [("accepted", accepted), ("gated_accepted", accepted & gated)]:
        target = tiers[mask] == "oral"
        standing[label] = {
            "n": int(mask.sum()), "n_oral": int(target.sum()),
            "oral_vs_other_auc": {
                key: float(roc_auc_score(target, values[mask])) if len(np.unique(target)) == 2 else None
                for key, values in [("first", series["p_single_shot"]), ("oral_raw", oral), ("percentile_oof", rank)]
            },
        }
    # Check how much additional resolution is available when the draft
    # already leads the overall ranking or wins all first-panel duels.
    saturation = {}
    for label, key, cutoff in [("top_decile", "overall_percentile", 0.9), ("sweep", "first_win_rate", 1.0)]:
        selected = gated & (np.array([r[key] for r in rows]) >= cutoff)
        saturation[label] = {
            "n": int(selected.sum()),
            "distinct_oral_scores": int(len(np.unique(oral[selected].round(8)))),
            "percentile_oof_range": [float(rank[selected].min()), float(rank[selected].max())] if selected.any() else None,
        }
    return {
        "model": ASTRA, "venue": "ICLR 2025", "prior": PRIOR, "accepted_catalog_counts": COUNTS,
        "sample": dict(Counter(tiers.tolist())), "n_folds": 4,
        "gated_sample": dict(Counter(tiers[gated].tolist())),
        "weighted_metrics": measures,
        "adjusted_minus_baseline_brier": brier_deltas(np.ones(len(y), dtype=bool)),
        "gated_adjusted_minus_baseline_brier": brier_deltas(gated) if gated.any() else None,
        "first_minus_original_brier": paired_delta(y, series["p_single_shot"], series["first_oof"], weights, tiers),
        "standing": standing, "saturation": saturation,
        "oral_vs_poster": {"all": oral_vs_poster(rows), "gated": oral_vs_poster(rows, gated_only=True)},
        "oral_swap_agreement": float(np.mean([
            a * b > 0 for r in rows for a, b in r["oral_margins"]
        ])),
        "by_tier": {
            t: {
                key: float(values[tiers == t].mean()) for key, values in
                {**series, "oral_raw": oral, "percentile_oof": rank}.items()
            } for t in sorted(set(tiers))
        },
    }


def write_json(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def plot_curves(profile, path):
    """Illustrate the shipped mapping independently of the validation metrics."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    gate = float(expit(logit(PRIOR) + ACCEPT_LIFT))
    x = np.r_[np.linspace(0.01, gate, 200, endpoint=False), np.linspace(gate, 0.99, 200)]
    high = x >= gate

    def forecast(q):
        return np.array([adjusted_probability(float(p), PRIOR, quality=q, profile=profile)[1] for p in x])

    first = forecast(None)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    fig.subplots_adjust(left=0.085, bottom=0.19, right=0.73, top=0.86)
    fig.text(0.085, 0.92, "How oral comparisons change the acceptance forecast",
             fontsize=16, weight="bold", color="#182d45")
    ax.axvspan(gate, 1, color="#f0f6f6")
    ax.axvline(gate, color="#929ca2", lw=1)
    ax.plot(x[~high], first[~high], color="#182d45", lw=2.6)
    ax.plot(x[high], first[high], color="#566779", lw=1.6, ls="--", label="First estimate alone")
    for q, color in [(0.9, "#087e68"), (0.5, "#2368ac"), (0.1, "#a75a19")]:
        ax.plot(x[high], forecast(q)[high], lw=2.6, color=color, label=f"{q * 100:.0f}th percentile")
    ax.text(gate - 0.015, 0.96, f"Accept at {gate:.1%}", transform=ax.get_xaxis_transform(),
            ha="right", va="top", color="#47596f", fontsize=10)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Original single-committee probability",
           ylabel="Forecast after recalibration")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.grid(axis="y", color="#dae1e6", lw=0.7)
    ax.tick_params(length=0, pad=6, colors="#455467")
    ax.spines[:].set_visible(False)
    ax.legend(title="Standing among\naccepted papers", loc="center left", frameon=False,
              bbox_to_anchor=(1.02, 0.55), title_fontproperties={"weight": "bold", "size": 11}, labelspacing=1.1)
    fig.text(0.085, 0.035, f"GPT-6.3-Astra    /    ICLR 2025 prior {PRIOR:.1%}    /    "
             "Fitted curves assuming no veto cap", color="#55667a", fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=OUT / "iclr2025.json")
    parser.add_argument("--profile", type=Path, default=ASTRA_PROFILE)
    parser.add_argument("--summary", type=Path, default=OUT / "validation.json")
    parser.add_argument("--figure", type=Path, help="Optionally plot the fitted forecast curves")
    args = parser.parse_args()
    data = json.loads(args.features.read_text(encoding="utf-8"))
    if data["model"] != ASTRA:
        parser.error(f"Expected {ASTRA} evaluations")
    rows = data["rows"]
    predictions = cross_fit(rows)
    report = assess(predictions)
    report["oof"] = [
        {k: row[k] for k in ("paper_id", "fold", "gated", "first_oof", "percentile_oof",
                             "fixed_median_oof", "adjusted_oof")} for row in predictions
    ]
    profile = fit(rows)
    profile.save(args.profile)
    write_json(args.summary, report)
    if args.figure:
        plot_curves(profile, args.figure)
    print(json.dumps(report["weighted_metrics"], indent=2))


if __name__ == "__main__":
    main()

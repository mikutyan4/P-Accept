"""Offline regression tests for the blinded, stratified Astra calibration."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from p_accept.adjusted import adjusted_probability
from p_accept.calibration import classify_positioning


@pytest.fixture
def calibration(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments import fit_astra
    return fit_astra


@pytest.fixture
def rows():
    result = []
    for i in range(8):
        for j, tier in enumerate(("reject", "poster", "spotlight", "oral")):
            p = 0.08 + (i + 2 * j) * 0.055
            result.append({
                "paper_id": f"paper-{i}-{j}", "tier": tier, "y_accept": int(j > 0),
                "oral_raw": (i + 2 * j) / 14, "p_single_shot": p, "p_oracle": p,
                "overall_percentile": i / 7, "first_win_rate": j / 3,
                "oral_margins": [[1, 1], [-1, 1], [-1, -1]],
                "positioning": classify_positioning(p, 0.317),
            })
    return result


def test_corrects_oversampling_and_uses_only_accepted_controls(calibration, rows):
    w = calibration.population_weights(rows)
    assert w.mean() == pytest.approx(1)
    assert np.average([r["y_accept"] for r in rows], weights=w) == pytest.approx(calibration.PRIOR)
    for tier, n in calibration.COUNTS.items():
        actual = sum(weight for weight, r in zip(w, rows) if r["tier"] == tier)
        assert actual / w.sum() == pytest.approx(calibration.PRIOR * n / sum(calibration.COUNTS.values()))
    profile = calibration.fit(rows)
    assert (profile.n_decisions, profile.n_accepted) == (32, 24)
    assert profile.slope > 0
    for r in rows:
        if r["tier"] == "reject":
            r["oral_raw"] = 1
    assert calibration.fit(rows) == profile


def test_every_prediction_excludes_its_fold_from_both_transforms(calibration, rows):
    scored = calibration.cross_fit(rows)
    assert {r["fold"] for r in scored} == set(range(4))
    for fold in range(4):
        training = [r for r in scored if r["fold"] != fold]
        profile = calibration.fit(training)
        assert profile.n_decisions == 24
        for row in scored:
            if row["fold"] != fold:
                continue
            pct = profile.percentile(row["oral_raw"])
            first, adjusted = adjusted_probability(
                row["p_single_shot"], calibration.PRIOR,
                profile=profile, quality=pct if row["gated"] else None,
            )
            assert row["percentile_oof"] == pytest.approx(pct)
            assert row["first_oof"] == pytest.approx(first)
            assert row["adjusted_oof"] == pytest.approx(adjusted)
            if not row["gated"]:
                assert row["adjusted_oof"] == row["first_oof"] == row["fixed_median_oof"]

    # Changing every other paper in a held-out fold cannot affect its first row.
    changed = deepcopy(rows)
    for i, r in enumerate(scored):
        if i and r["fold"] == scored[0]["fold"]:
            changed[i].update(p_single_shot=0.99, oral_raw=0.0)
    assert calibration.cross_fit(changed)[0] == scored[0]


def test_brier_deltas_reproduce_and_no_gate_is_supported(calibration, rows):
    report = calibration.assess(calibration.cross_fit(rows))
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    metrics = report["weighted_metrics"]["all"]
    assert metrics["venue_prior"]["observed_rate"] == pytest.approx(calibration.PRIOR)
    assert metrics["venue_prior"]["brier"] == pytest.approx(calibration.PRIOR * (1 - calibration.PRIOR))
    assert report["oral_swap_agreement"] == pytest.approx(2 / 3)
    assert report["saturation"]["sweep"]["distinct_oral_scores"] > 1
    for key, delta in report["adjusted_minus_baseline_brier"].items():
        assert delta["difference"] == pytest.approx(metrics["adjusted_oof"]["brier"] - metrics[key]["brier"])
        assert delta["ci95"][0] <= delta["difference"] <= delta["ci95"][1]
    for row in rows:
        row["positioning"] = classify_positioning(0.15, calibration.PRIOR)
    report = calibration.assess(calibration.cross_fit(rows))
    assert report["weighted_metrics"]["gated"] is None
    assert report["oral_vs_poster"]["gated"] is None
    assert report["standing"]["gated_accepted"]["oral_vs_other_auc"]["oral_raw"] is None
    assert report["adjusted_minus_baseline_brier"]["first_oof"]["difference"] == 0


def test_tier_auc_excludes_spotlights_and_counts_ties(calibration, rows):
    predictions = calibration.cross_fit(rows)
    for r in predictions:
        r["oral_raw"] = 0.6 if r["tier"] in ("oral", "poster") else 0.99
    stats = calibration.oral_vs_poster(predictions)
    assert stats["n_poster"] == stats["n_oral"] == 8
    assert stats["scores"]["oral_raw"] == {"auc": .5, "ci95": [.5, .5]}


def test_refuse_corrupt_inputs(calibration, rows):
    with pytest.raises(ValueError, match="Duplicate"):
        calibration.cross_fit([*rows, rows[0]])
    with pytest.raises(ValueError, match="four members"):
        calibration.cross_fit(rows[:8])
    for field, value in (("tier", "withdrawn"), ("y_accept", 1), ("p_single_shot", 0), ("oral_raw", np.nan)):
        with pytest.raises(ValueError):
            calibration.fit([rows[0] | {field: value}, *rows[1:]])


def test_export_requires_six_margins_matching_the_saved_judgments(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.astra_data import _margins

    pairs = [[1, 2], [-1, 2], [-3, -1]]
    pw = {
        "candidate_key": "draft", "pw_win_rate": 0.5, "pw_margin_mean": 0,
        "anchor_details": [{"margin_cand_first": x, "margin_ref_first": y} for x, y in pairs],
    }
    assert _margins(pw) == pairs
    for key in ("pw_win_rate", "pw_margin_mean"):
        with pytest.raises(ValueError, match="disagree"):
            _margins(pw | {key: 1})
    for bad in [True, None, -4, 0, 0.5]:
        invalid = deepcopy(pw)
        invalid["anchor_details"][0]["margin_cand_first"] = bad
        with pytest.raises(ValueError, match="Invalid"):
            _margins(invalid)


def test_repeat_panels_hold_the_original_fold_fixed_and_exclude_prior_peers(calibration, rows):
    from experiments.astra_stability import assess_stability
    from p_accept.oral import eligible

    alternate = ["a", "b", "c"]
    gated = []
    for row in rows:
        row.update(oral_ids=["d", "e", "f"], ref_ids=["g"])
        if eligible(row["positioning"]):
            gated.append(row["paper_id"])
    repeats = [
        dict(paper_id=k, status="scored", oral_ids=alternate, oral_margins=[[3, 3]] * 3, oral_raw=1)
        for k in gated
    ]
    repeats[-1] = {"paper_id": gated[-1], "status": "unavailable"}
    allowed = set(alternate + ["d", "g"])
    summary = assess_stability(rows, repeats, allowed)
    assert summary["eligible"] == len(gated) and summary["paired"] == len(gated) - 1
    original = calibration.cross_fit(rows)
    changes = []
    for row in original:
        if row["paper_id"] in gated[:-1]:
            fit = calibration.fit([r for r in original if r["fold"] != row["fold"]])
            _, pred = adjusted_probability(
                row["p_single_shot"], calibration.PRIOR, quality=fit.percentile(1), profile=fit
            )
            changes.append(abs(row["adjusted_oof"] - pred))
    assert summary["absolute_change"]["adjusted_oof"]["mean"] == pytest.approx(np.mean(changes))
    with pytest.raises(ValueError, match="every eligible"):
        assess_stability(rows, repeats[:-1], allowed)
    for peer in ["d", "g", "a", "unknown"]:
        invalid = repeats[0] | {"oral_ids": ["a", "b", peer]}
        with pytest.raises(ValueError, match="distinct"):
            assess_stability(rows, [invalid, *repeats[1:]], allowed)
    with pytest.raises(ValueError, match="disagree"):
        assess_stability(rows, [repeats[0] | {"oral_raw": 0}, *repeats[1:]], allowed)


def test_plot_uses_the_fitted_model(tmp_path, calibration, rows):
    figure = tmp_path / "forecast.png"
    calibration.plot_curves(calibration.fit(rows), figure)
    assert figure.read_bytes().startswith(b"\x89PNG")


def test_resumed_batches_use_the_same_manifest_and_keep_labels_private(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments import run_astra
    from p_accept.blind import RawPaper

    records = [
        dict(paper_id=f"paper-{j}", title=f"Study {j}", authors=[], arxiv_id=f"2410.{j:05d}",
             tier="oral", area="optimization", abstract="Matching only",
             pdf_sha256=hashlib.sha256(b"early manuscript").hexdigest())
        for j in range(4)
    ]
    (tmp_path / "test.json").write_text(json.dumps(records), encoding="utf-8")
    (tmp_path / "pdfs").mkdir()
    for j in (1, 2):
        (tmp_path / "pdfs" / f"2410.{j:05d}v1.pdf").write_bytes(b"early manuscript")

    def read_paper(path, **kwargs):
        return RawPaper(raw_text="early manuscript", source_path=str(path), **kwargs)

    monkeypatch.setattr(run_astra, "blind_pdf_file", read_paper)
    selected = run_astra.load_pool(tmp_path, "test", offset=1, limit=2)
    assert [p.paper_id for p in selected] == ["paper-1", "paper-2"]
    assert all(p.label == "" and p.abstract == "" and p.raw_text == "early manuscript" for p in selected)
    (tmp_path / "pdfs" / "2410.00001v1.pdf").write_bytes(b"revised manuscript")
    with pytest.raises(ValueError, match="Unexpected PDF"):
        run_astra.load_pool(tmp_path, "test", offset=1, limit=2)

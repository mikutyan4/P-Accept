"""Boundary, calibration and CLI regression tests for the second score."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import expit, logit

from p_accept import adjusted, cli
from p_accept.adjusted import ACCEPT_LIFT, ASTRA, AcceptanceProfile, adjusted_probability, apply_adjustment
from p_accept.blind import RawPaper
from p_accept.calibration import classify_positioning
from p_accept.evaluators import create_evaluator
from p_accept.evaluators import cli_adapters
from p_accept.oral import eligible


@pytest.fixture()
def profile():
    return AcceptanceProfile(ASTRA, -0.15, 0.82, 24, 12, [[0.1, 0.4], [0.5, 0.45], [0.9, 0.15]])


def test_astra_uses_the_same_isolated_utf8_cli_for_training_and_inference(monkeypatch):
    def run(cmd, **kwargs):
        assert cmd[cmd.index("-m") + 1] == "gpt-6.3-astra"
        assert cmd[cmd.index("--sandbox") + 1] == "read-only"
        assert "--ignore-user-config" in cmd and "--ephemeral" in cmd
        assert 'web_search="disabled"' in cmd and 'model_reasoning_effort="medium"' in cmd
        disabled = {cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--disable"}
        assert {"apps", "plugins", "shell_tool", "unified_exec", "multi_agent"} <= disabled
        assert kwargs["encoding"] == "utf-8" and "Δ 盲审" in kwargs["input"]
        assert not list(Path(kwargs["cwd"]).iterdir())
        return SimpleNamespace(stdout='{"winner": "A"}', returncode=0)

    monkeypatch.setattr(cli_adapters.subprocess, "run", run)
    result = create_evaluator(ASTRA).complete_json("instructions", "Δ 盲审", retries=1)
    assert result.parsed == {"winner": "A"}


@pytest.mark.parametrize("prior", [0.1, 0.317, 0.5, 0.8])
def test_piecewise_probability_is_monotone_continuous_and_moderated(prior, profile):
    def score(z, q):
        return adjusted_probability(float(expit(logit(prior) + z)), prior, quality=q, profile=profile)

    for z in [-12, -1, 0, ACCEPT_LIFT - 1e-6]:
        first, value = score(z, 1.0)
        assert first == value == score(z, 0.0)[1] == score(z, None)[1]
    for z in [ACCEPT_LIFT + 0.01, 1, 2, 4, 10]:
        first, low = score(z, 0.0)
        assert low < score(z, 0.5)[1] < score(z, 1.0)[1] < first
        assert first == score(z, None)[1]
    for q in [0.0, 0.5, 1.0]:
        assert score(ACCEPT_LIFT - 1e-10, q)[1] == pytest.approx(score(ACCEPT_LIFT + 1e-10, q)[1])
        values = [score(z, q)[1] for z in np.linspace(-5, 8, 400)]
        assert np.all(np.diff(values) > 0)
        assert 0 < min(values) < max(values) < 1


def test_percentiles_use_weighted_midranks_and_smooth_endpoints(profile, tmp_path):
    assert 0 < profile.percentile(0) < profile.percentile(0.1)
    assert profile.percentile(0.5) == pytest.approx(((0.4 + 0.45 / 2) * 12 + 0.5) / 13)
    assert profile.percentile(0.9) < profile.percentile(1) < 1
    assert profile.percentile(0.5 + 1e-12) == profile.percentile(0.5)
    path = tmp_path / "profile.json"
    profile.save(path)
    assert AcceptanceProfile.load(path) == profile
    for invalid in [-0.01, 1.01, float("nan")]:
        with pytest.raises(ValueError):
            profile.percentile(invalid)
        with pytest.raises(ValueError):
            adjusted_probability(0.7, 0.2, quality=invalid)
    for scores in ([], [[0.5, 0.2]], [[0.7, 0.5], [0.7, 0.5]], [[0.4, 1.2]]):
        with pytest.raises(ValueError):
            AcceptanceProfile(ASTRA, 0, 1, 4, 2, scores)


def test_profile_never_leaks_between_models_or_custom_weights(tmp_path, monkeypatch, profile):
    path = tmp_path / "model.json"
    profile.save(path)
    monkeypatch.setattr(adjusted, "ASTRA_PROFILE", path)
    protocol = dict(
        compliant=True, vision=True, independent_dims=True, pairwise=True, bidirectional_pairwise=True,
        blinding_audit_passed=True, noise_scaling=True, k_refs=10, permutations=3,
    )
    evaluator = {"model": "codex-cli:gpt-6.3-astra"}
    payload = dict(protocol_audit=protocol, calibration={"alpha_pw": 0.35}, ranking=evaluator, pairwise=evaluator)
    for model in [ASTRA, "codex-cli:gpt-6.3-astra"]:
        assert adjusted.profile_for_run(SimpleNamespace(model=model), payload) == profile
    for settings in [
        {"model": "codex:gpt-6.2-sol"}, {"model": "openai:gpt-6.3-astra"},
        {"weights": "custom.json"}, {"pairwise_weights": "custom.json"},
        {"ensemble_model": ASTRA}, {"max_chars": 1500},
    ]:
        assert adjusted.profile_for_run(SimpleNamespace(**({"model": ASTRA} | settings)), payload) is None
    args = SimpleNamespace(model=ASTRA)
    for key in protocol:
        value = 16 if key in ("k_refs", "permutations") else False
        assert adjusted.profile_for_run(args, payload | {"protocol_audit": protocol | {key: value}}) is None
    for missing in ({"calibration": {}}, {"calibration": {"alpha_pw": 0.9}},
                    {"pairwise": {}}, {"ranking": {"model": "codex-cli:gpt-6.2-sol"}}):
        assert adjusted.profile_for_run(args, payload | missing) is None


def test_veto_and_no_retrieval_below_gate(monkeypatch, tmp_path):
    def forbidden(*a, **kw):
        pytest.fail("A below-threshold paper must not retrieve peers or call the oral evaluator")

    monkeypatch.setattr(cli, "oral_references", forbidden)
    monkeypatch.setattr(cli, "evaluate_oral_pool", forbidden)
    for p, fatal in [(0.1, None), (0.3, None), (0.4, None), (0.99, "fatal")]:
        pos = classify_positioning(p, 0.317, fatal_flaw_severity=fatal)
        assert not eligible(pos)
        result = cli._oral_comparison(SimpleNamespace(), None, [], tmp_path, 2025, None, {"positioning": pos})
        assert result == {"status": "below_threshold"}
    for p in (0.55, 0.95):
        pos = classify_positioning(p, 0.317)
        assert eligible(pos)
        assert cli._oral_comparison(
            SimpleNamespace(no_oral=True), None, [], tmp_path, 2025, None, {"positioning": pos}
        )["status"] == "disabled"


@pytest.mark.parametrize("local", [False, True])
def test_wizard_retains_the_reference_mode(monkeypatch, local):
    answers = ["candidate.pdf", "ICLR", "2026", "l" if local else "a"]
    if local:
        answers.append("my-peers")
    replies = iter(answers + [ASTRA, "", "report.pdf"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(replies))
    monkeypatch.setattr(cli, "fetch_venue_references", lambda **kw: pytest.fail("premature download"))

    def check(args):
        assert args.refs_dir == ("my-peers" if local else None)
        assert args.model == ASTRA
        return 0

    monkeypatch.setattr(cli, "cmd_evaluate", check)
    assert cli.main(["wizard"]) == 0


@pytest.mark.parametrize("status", ["below_threshold", "disabled", "unavailable", "failed", "scored"])
def test_additive_output_preserves_legacy_fields(profile, status):
    prediction = {
        "positioning": classify_positioning(0.9, 0.25, fatal_flaw_severity="fatal" if status == "below_threshold" else None),
        "p_accept": 0.9, "p_oracle": 0.9, "p_single_shot": 0.75, "venue_accept_rate": 0.25,
        "ci_low": 0.6, "ci_high": 0.95,
    }
    original = deepcopy(prediction)
    oral = {"status": status, "raw_score": 0.75}
    apply_adjustment(prediction, oral, profile)
    for key, value in original.items():
        assert prediction[key] == value
    assert prediction["adjustment"]["oral_used"] == (status == "scored")
    assert prediction["adjustment"]["experimental"]
    assert prediction["adjustment"]["method"] == ("accepted_midrank" if status == "scored" else "first_only")
    if status == "scored":
        assert prediction["p_first_committee"] > prediction["p_accept_adjusted"]
        assert oral["accepted_percentile"] == profile.percentile(0.75)
    else:
        assert prediction["p_accept_adjusted"] == prediction["p_first_committee"]
        assert "accepted_percentile" not in oral
    apply_adjustment(prediction, oral, None)
    assert prediction["adjustment"]["method"] == ("raw_oral" if status == "scored" else "first_only")
    assert prediction["adjustment"]["experimental"] == (status == "scored")
    assert prediction["p_first_committee"] == 0.75
    assert oral.get("accepted_percentile") is None


def test_cli_routes_high_scores_after_verdict_and_writes_all_fields(tmp_path, monkeypatch, profile):
    sample = Path(__file__).resolve().parents[1] / "examples/example_report_ICLR2025_Oral.json"
    payload = json.loads(sample.read_text(encoding="utf-8"))
    payload.update(venue="ICLR", year=2026, candidate_title="Test draft",
                   venue_noise_info={"noise_ratio_v": 3.15, "n_reviewers": 3.7},
                   protocol_audit={"compliant": True, "vision": True})
    payload["calibration"].update(
        positioning=classify_positioning(0.8, 0.317), p_single_shot=0.75,
        p_accept=0.8, venue_accept_rate=0.317,
    )
    payload["ranking"]["model"] = ASTRA
    candidate = RawPaper("manuscript", "Test draft", "sparse graph classification")
    refs = [RawPaper(f"peer{i}", "Graph", f"sparse graph classification data experiment {i}") for i in range(10)]
    calls = []
    monkeypatch.setattr(cli, "_load_candidate", lambda _: candidate)
    monkeypatch.setattr(cli, "load_local_pdf_dir", lambda *a, **kw: refs)
    monkeypatch.setattr(cli, "audit_reference_pool", lambda *a, **kw: SimpleNamespace(valid_refs=refs, low_relevance=False))
    monkeypatch.setattr(cli, "profile_for_run", lambda *a: profile)

    def original(*args):
        calls.append("first")
        return deepcopy(payload)

    def collect(cand, pool, venue, year, *, directory, fetch):
        assert cand is candidate and pool is refs and venue == "ICLR" and year == 2025
        assert directory == tmp_path / "oral" and not fetch
        calls.append("retrieve")
        return SimpleNamespace(valid_refs=[1, 2, 3], low_relevance=False)

    def score(*args, **kwargs):
        calls.append("score")
        return {
            "status": "scored", "raw_score": 0.5,
            "references": [{"title": f"Paper {i}", "tier": "oral"} for i in range(3)],
            "pairwise": {"model": ASTRA, "anchor_details": [
                {"outcome": result, "cand_margin": margin}
                for result, margin in (("WIN", 1), ("TIE", 0), ("LOSS", -1))
            ]},
        }

    monkeypatch.setattr(cli, "evaluate_accepted_pool", original)
    monkeypatch.setattr(cli, "oral_references", collect)
    monkeypatch.setattr(cli, "evaluate_oral_pool", score)
    args = ["evaluate", "--candidate", "draft.pdf", "--refs-dir", str(tmp_path), "--venue", "ICLR",
            "--year", "2026", "--model", ASTRA, "--no-cache", "--no-pdf", "--out", str(tmp_path / "report.md")]
    assert cli.main(args) == 0
    assert calls == ["first", "retrieve", "score"]
    result = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert result["oral_comparison"]["accepted_percentile"] == profile.percentile(0.5)
    assert result["calibration"]["p_accept"] == 0.8
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "Adjusted P(accept)" in md and "1W 1T 1L" in md and "Paper 2" in md
    calls.clear()
    payload["calibration"]["positioning"] = classify_positioning(0.8, 0.317, fatal_flaw_severity="fatal")
    assert cli.main(args) == 0
    assert calls == ["first"]
    assert "Oral / award score" not in (tmp_path / "report.md").read_text(encoding="utf-8")

"""Auto-fetch must label peers with the preset catalog year actually used.

Regression test for #82: `evaluate --venue CVPR --year 2027` resolved the
missing CVPR 2026 catalog to cvpr_2025 but still labelled the cohort 2026
(refs folder, receipt, JSON payload and Stage 2 label).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from p_accept import cli


def test_auto_fetch_ref_year_uses_older_catalog_year() -> None:
    # Bundled catalogs: CVPR has 2024/2025 only, ICLR has 2025/2026.
    assert cli._auto_fetch_ref_year("CVPR", 2026) == 2025
    assert cli._auto_fetch_ref_year("CVPR", 2025) == 2025
    assert cli._auto_fetch_ref_year("ICLR", 2026) == 2026
    # No preset catalog: online sources still search the requested year.
    assert cli._auto_fetch_ref_year("NoSuchVenue", 2026) == 2026


def test_evaluate_auto_fetch_uses_catalog_year(monkeypatch, tmp_path: Path, capsys) -> None:
    candidate = tmp_path / "draft.md"
    candidate.write_text("# A Candidate Paper\n\nAbstract text about vision models.\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    fetched: dict = {}

    def _fake_fetch(**kwargs):
        fetched.update(kwargs)
        return []

    def unexpected_download(*args, **kwargs):
        raise AssertionError("Explicit same-venue year must bypass the pinned ICLR pool")

    monkeypatch.setattr(cli, "download_preset_peers", unexpected_download)
    monkeypatch.setattr(cli, "fetch_venue_references", _fake_fetch)
    monkeypatch.setattr(cli, "suggest_same_field_papers", lambda *a, **k: [])

    args = argparse.Namespace(
        candidate=str(candidate),
        refs_dir=None,
        venue="CVPR",
        year=2027,
        # Opt into same-venue peers. CVPR 2027 now defaults to the ICLR 2027 catalog.
        ref_year=2026,
        ref_topic="",
        ref_selection="topic_matched",
        k=10,
        permutations=3,
        pipeline="v2",
        model="auto",
        ensemble_model=None,
        max_chars=None,
        no_vision=False,
        workers=1,
        seed=42,
        allow_nonstandard_protocol=None,
        allow_weak_model=None,
    )
    # No peers are downloaded, so the pool audit blocks the run (rc 2) after
    # the auto-fetch step under test.
    assert cli.cmd_evaluate(args) == 2

    assert fetched["year"] == 2025
    assert Path(fetched["out_dir"]).name == "refs_CVPR_2025"
    out = capsys.readouterr().out
    assert "No CVPR 2026 preset catalog; using the 2025 catalog" in out
    assert "accepted CVPR (2025) papers" in out
    assert "refs_CVPR_2026" not in out


def test_score_stage_d_uses_resolved_ref_year_and_fetch_skips_future_presets(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace
    from p_accept.calibration import PriorAdjustedCalibrator
    from p_accept.dossier import TechnicalDossier
    from p_accept.fetchers import datasets as datasets_mod
    from p_accept.ranking import ComparativeRankResult

    cal = PriorAdjustedCalibrator.load(cli.DEFAULT_WEIGHTS_V41_LW_JSON)
    rk = ComparativeRankResult(
        candidate_key="C", model="m", k_refs=10, n_permutations=1,
        dim_percentiles={d: 0.75 for d in ("novelty", "methodology", "experiments", "clarity", "veto_resistance", "overall")},
        dim_mean_ranks={d: 3.5 for d in ("novelty", "methodology", "experiments", "clarity", "veto_resistance", "overall")},
        pl_theta_candidate=0.5, pl_margin=0.4, rel_score_candidate=0.0, rel_score_ref_mean=0.0,
        rel_score_ref_std=1.0, rel_score_z=0.0, perm_std_overall=0.0,
    )
    dos = TechnicalDossier("C", "m", {"fatal_flaw_severity": "none", "champion_strength": "solid"})
    # Requesting CVPR 2026 peers when actual catalog fell back to 2025 must apply -0.45 recency offset
    args_same_req = SimpleNamespace(year=2026, ref_year=2026, recency_offset=None, pairwise_weights=None, seed=42)
    _, off_fallback = cli._score_stage_d(
        cal, primary_rank=rk, per_model_results=[("m", dos, rk)], pairwise_res=None,
        pi_v=0.25, noise_v=2.5, n_rev=3.0, n_refs=10, args=args_same_req, ref_year=2025,
    )
    _, off_true_same = cli._score_stage_d(
        cal, primary_rank=rk, per_model_results=[("m", dos, rk)], pairwise_res=None,
        pi_v=0.25, noise_v=2.5, n_rev=3.0, n_refs=10, args=args_same_req, ref_year=2026,
    )
    assert off_fallback == cli.DEFAULT_FORWARD_YEAR_RECENCY_OFFSET
    assert off_true_same == 0.0

    # Fetching historical year 2023 must NOT use future 2024+ presets
    monkeypatch.setattr(datasets_mod, "download_preset_peers", lambda *a, **k: (_ for _ in ()).throw(AssertionError("future preset used")))
    monkeypatch.setattr(datasets_mod, "fetch_openalex_references", lambda *a, **k: [])
    monkeypatch.setattr(datasets_mod, "fetch_arxiv_references", lambda *a, **k: [])
    assert datasets_mod.fetch_venue_references("CVPR", 2023, tmp_path / "cvpr23", count=5) == []

"""ICLR 2027 metadata and default AI comparisons. No downloads or inference."""
from collections import Counter
import json
from pathlib import Path
import socket

import pytest
import yaml

from p_accept import cli, oral
from p_accept.blind import RawPaper
from p_accept.pdf_report import build_report_html
from p_accept.presets import (
    ICLR_2027_ALTERNATIVES, PROVISIONAL_TOP, list_presets, load_preset_papers,
    provisional_preset, reference_pool_choice, resolve_preset,
)
from p_accept.sanity import tier_ordinal


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv("P_ACCEPT_PRESETS_DIR", raising=False)
    def deny(*args, **kwargs):
        pytest.fail("Unexpected network access")
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


def test_reference_defaults_by_field_and_explicit_overrides():
    ai = {"ICLR", "ICML", "NeurIPS", "AAAI", "ACL", "EMNLP", "COLM", "CVPR", "ICCV", "ECCV"}
    assert set(ICLR_2027_ALTERNATIVES) == ai
    for target in {p["venue"] for p in list_presets()} | {"Custom"}:
        assert reference_pool_choice(target, 2026, None, None) == (target, None)
        if target not in ai:
            assert reference_pool_choice(target, 2027, None, None) == (target, None)
            continue
        assert reference_pool_choice(target.lower(), 2027, None, None) == ("ICLR", 2027)
        year = max(p["year"] for p in list_presets() if p["venue"] == target and p["year"] < 2027)
        assert ICLR_2027_ALTERNATIVES[target] == year
        assert reference_pool_choice(target, 2027, None, year) == (target, year)
        assert reference_pool_choice(target, 2027, "ACL", 2024) == ("ACL", 2024)


def test_accepted_snapshot_and_provisional_tier():
    preset = provisional_preset("iclr", 2027)
    assert preset["tiers"] == {"main": 10837, PROVISIONAL_TOP: 39}
    assert preset[PROVISIONAL_TOP]["official"] is False
    papers = load_preset_papers(preset)
    assert len({p["openreview_id"] for p in papers}) == len(papers) == 10876
    proxies = [p for p in papers if p["tier"] == PROVISIONAL_TOP]
    assert Counter(p["review_count"] for p in proxies) == {2: 1, 3: 38}
    assert all(p["proxy_basis"] == "unanimous_4_of_4" for p in proxies)
    assert all("award_name" not in p and "abstract" not in p and "authors" not in p for p in papers)
    assert tier_ordinal(PROVISIONAL_TOP) is None
    assert resolve_preset("ICLR", target_year=2027)["year"] == 2027
    assert resolve_preset("ICLR", target_year=2028)["year"] == 2027
    assert provisional_preset("ICLR", 2028) is None
    assert provisional_preset("ICML", 2027) is None
    assert cli.lookup_venue_params("ICLR", 2027) == (pytest.approx(10876/32932), 4.21, 3.10)
    assert cli.lookup_venue_params("ICLR", 2026)[0] == .274
    info = yaml.safe_load(cli.DEFAULT_VENUES_YAML.read_text())["venues"]["ICLR"]["by_year"][2027]
    assert info["decided_accept_rate"] == pytest.approx(10876/32932)
    assert info["public_accept_rate"] == pytest.approx(10876/42762)
    assert cli.DEFAULT_VENUES_YAML.read_bytes() == Path(".agents/skills/p-accept/references/venues.yaml").read_bytes()


def test_search_proxies_excludes_self_and_cannot_supply_official_awards(tmp_path, capsys):
    draft = tmp_path / "draft.md"
    draft.write_text("# Novel algorithms for visual learning\nVision transformer alignment")
    assert cli.main(["search-peers", "--candidate", str(draft), "--venue", "ICLR",
                     "--ref-year", "2027", "--oral-only", "--top", "50", "--json"]) == 0
    found = json.loads(capsys.readouterr().out)["matches"]
    assert len(found) == 39
    assert {p["tier"] for p in found} == {PROVISIONAL_TOP}
    cand = RawPaper("draft", found[0]["title"], "Test")
    _, others, _ = oral.search_oral_peers(cand, "ICLR", ref_year=2027, top_k=50)
    assert len(others) == 38 and found[0] not in others
    for tiers in [oral.AWARD_TIERS, oral.ORAL_ONLY_TIERS]:
        assert oral.search_oral_peers(cand, "ICLR", ref_year=2027, allowed_tiers=tiers)[1] == []


def test_provisional_stage2_never_borrows_other_tiers(monkeypatch, tmp_path):
    cand = RawPaper("draft", "Novel language learning", "Evaluation of a language model for reasoning")
    _, peers, _ = oral.search_oral_peers(cand, "ICLR", ref_year=2027)
    first = RawPaper(peers[0]["id"], peers[0]["title"], "An earlier reference")
    def fake_download(preset, matches, k, cache_dir, **kwargs):
        assert preset["year"] == 2027 and preset["venue"] == "ICLR"
        assert all(p["tier"] == PROVISIONAL_TOP and p["id"] != first.paper_id for p in matches)
        return {"pdf_paths": []}
    monkeypatch.setattr(oral, "download_preset_peers", fake_download)
    pool, cohort = oral.oral_references(cand, [first], "ICLR", 2027, directory=tmp_path, fetch=True)
    assert not pool.valid_refs and cohort == PROVISIONAL_TOP
    for i in range(4):
        (tmp_path / f"{i}.pdf").write_bytes(f"paper {i}".encode())
    def fake_pdf(path, **kwargs):
        i = int(path.stem)
        return RawPaper(str(i), peers[i]["title"] if i < 3 else "Unrelated",
                        f"Research on language model {i} {peers[i]['title']}", source_path=str(path))
    monkeypatch.setattr(oral, "is_valid_pdf", lambda *a, **kw: True)
    monkeypatch.setattr(oral, "blind_pdf_file", fake_pdf)
    pool, cohort = oral.oral_references(cand, [first], "ICLR", 2027, directory=tmp_path, fetch=False)
    assert {p.paper_id for p in pool.valid_refs} == {peers[1]["id"], peers[2]["id"]}
    assert all(p.label == PROVISIONAL_TOP for p in pool.valid_refs)
    assert "Provisional" in oral.cohort_tier_summary([cohort])[1]
    assert "provisional" in oral.format_basket_mix({cohort: 2})


@pytest.mark.parametrize("target", ["ICLR", "ICML", "ACL"])
@pytest.mark.parametrize("mode", ["auto", "local", "local_iclr"])
def test_2027_report_with_selected_peers(tmp_path, monkeypatch, target, mode):
    from test_missing_pairwise_weights import _evaluate, _make_pool, _Scripted

    # Catalog identity matching is covered separately. Use the same synthetic peers in each arm.
    monkeypatch.setattr(cli, "_catalog_peers", lambda candidates, *_: candidates)
    options = ["--venue", target, "--year", "2027", "--ignore-desk-warning"]
    if mode == "auto":
        monkeypatch.chdir(tmp_path)
        cand, refs = _make_pool(tmp_path)
        out = tmp_path / "report.json"

        def fake_download(preset, matches, *, k, cache_dir, **kwargs):
            assert preset["key"] == "iclr_2027" and len(matches) >= k
            refs.rename(cache_dir)
            return {"pdf_paths": list(cache_dir.glob("*.pdf"))}

        monkeypatch.setattr(cli, "download_preset_peers", fake_download)
        monkeypatch.setattr(cli, "min_pages_for_venue", lambda venue: 6)  # Six-page synthetic peers
        monkeypatch.setattr(cli, "create_evaluator", lambda spec: _Scripted())
        assert cli.main(["evaluate", "--candidate", str(cand), "--out", str(out), "--model", "codex:gpt-6.2-sol",
                         "--no-cache", "--no-pdf", "--no-oral", "--workers", "1", *options]) == 0
    else:
        if mode == "local_iclr":
            options += ["--ref-venue", "ICLR"]
        rc, created, out = _evaluate(tmp_path, monkeypatch, options)
        assert rc == 0 and created
    source, year = (target, 2026) if mode == "local" else ("ICLR", 2027)
    r = json.loads(out.read_text())
    assert r["desk_check"]["profile"] == target
    assert r["desk_check"]["counts"]["risk"] >= 1
    assert r["desk_check"]["warning_acknowledged"]
    assert (r["venue"], r["year"]) == (target, 2027)
    assert (r["ref_venue"], r["ref_year"]) == (source, year)
    assert r["protocol_audit"]["ref_venue"] == source
    assert r["protocol_audit"]["main_body_page_limit"] == cli.lookup_venue_page_limit(target, 2027)
    pi, noise, reviewers = cli.lookup_venue_params(target, 2027)
    assert r["calibration"]["venue_accept_rate"] == pi
    assert r["venue_noise_info"] == {"noise_ratio_v": noise, "n_reviewers": reviewers}
    recommended = mode != "local"
    md = out.with_suffix(".md").read_text()
    en, zh = build_report_html(r), build_report_html(r, lang="zh")
    score = r["calibration"]["competitiveness"]
    assert score["temperature"] == .6
    assert f"Competitiveness **{score['score']:.1f}/100**" in md
    assert f"{score['venue_cutoffs']['accept']:.1f} pts" in md
    assert "Competitiveness / 100" in en and "竞争力得分 / 100" in zh
    for html in (en, zh):
        assert f">{score['score']:.1f}<" in html
        assert f">{r['calibration']['p_accept']:.1%}<" in html
    assert ("ICLR 2027 reference pool (recommended)" in md) == recommended
    assert ("ICLR 2027 (recommended)" in en) == recommended
    assert ("ICLR 2027（推荐）" in zh) == recommended
    # Stage 2 was disabled, so the provisional notice must not appear.
    assert "provisional_top" not in r
    assert "provisional Best Paper" not in en
    assert "暂定参照" not in zh


@pytest.mark.parametrize(("venue", "year", "ref_year"), [
    ("ISCA", 2027, 2027), ("ICML", 2028, 2027), ("ACL", 2027, 2026),
])
def test_other_comparisons_do_not_receive_recommendation(tmp_path, venue, year, ref_year):
    out = tmp_path / "report.json"
    args = cli.build_parser().parse_args([
        "evaluate", "--candidate", "draft.pdf", "--venue", venue, "--year", str(year),
        "--ref-venue", "ICLR", "--ref-year", str(ref_year), "--out", str(out), "--no-pdf",
    ])
    payload = {"venue": venue, "year": year, "ref_year": ref_year, "calibration": {"p_accept": .2}}
    assert cli._write_evaluation_outputs(args=args, cand_path=Path("draft.pdf"), report_md="", payload=payload) == 0
    assert "reference pool (recommended)" not in out.with_suffix(".md").read_text()
    assert "(recommended)" not in build_report_html(payload)
    assert "（推荐）" not in build_report_html(payload, lang="zh")


def test_provisional_notice_only_emitted_when_stage2_uses_provisional_cohort(tmp_path):
    preset = provisional_preset("ICLR", 2027)
    assert preset is not None

    for status in (None, {"status": "below_threshold"}, {"status": "disabled"}, {"status": "unavailable"}):
        out = tmp_path / f"no_s2_{status['status'] if status else 'none'}.pdf"
        args = cli.build_parser().parse_args([
            "evaluate", "--candidate", "draft.pdf", "--venue", "ICML", "--year", "2027",
            "--ref-venue", "ICLR", "--out", str(out), "--no-pdf",
        ])
        args = cli._resolve_reference_args(args)
        payload = {
            "venue": "ICML", "year": 2027, "ref_year": 2027,
            "calibration": {"p_accept": 0.2, "venue_accept_rate": 0.269},
            "ranking": {"k_refs": 10, "n_permutations": 1, "dim_mean_ranks": {"overall": 8.0}},
            "oral_comparison": status,
            "protocol_audit": {"k_refs": 10, "permutations": 1, "ref_venue": "ICLR", "ref_year": 2027, "references": []},
        }
        assert cli._write_evaluation_outputs(args=args, cand_path=Path("draft.pdf"), report_md="# Report", payload=payload) == 0
        saved = json.loads(out.with_suffix(".json").read_text())
        assert "provisional_top" not in saved
        assert "provisional" not in out.with_suffix(".md").read_text().lower()
        assert "provisional Best Paper" not in build_report_html(saved)
        assert "暂定参照" not in build_report_html(saved, lang="zh")

    out_scored = tmp_path / "with_s2.pdf"
    args_scored = cli.build_parser().parse_args([
        "evaluate", "--candidate", "draft.pdf", "--venue", "ICML", "--year", "2027",
        "--ref-venue", "ICLR", "--out", str(out_scored), "--no-pdf",
    ])
    args_scored = cli._resolve_reference_args(args_scored)
    payload_scored = {
        "venue": "ICML", "year": 2027, "ref_year": 2027,
        "calibration": {"p_accept": 0.85, "venue_accept_rate": 0.269},
        "ranking": {"k_refs": 10, "n_permutations": 1, "dim_mean_ranks": {"overall": 2.0}},
        "oral_comparison": {
            "status": "scored",
            "cohort_tier": PROVISIONAL_TOP,
            "provisional": preset[PROVISIONAL_TOP],
            "k_refs": 10,
            "ref_venue": "ICLR",
            "ref_year": 2027,
        },
        "protocol_audit": {"k_refs": 10, "permutations": 1, "ref_venue": "ICLR", "ref_year": 2027, "references": []},
    }
    assert cli._write_evaluation_outputs(args=args_scored, cand_path=Path("draft.pdf"), report_md="# Report", payload=payload_scored) == 0
    saved_scored = json.loads(out_scored.with_suffix(".json").read_text())
    assert saved_scored["provisional_top"]["official"] is False
    assert "temporary Best Paper / Oral proxies" in out_scored.with_suffix(".md").read_text()
    assert "ICLR 2027 (recommended)" in build_report_html(saved_scored)
    assert "provisional Best Paper" in build_report_html(saved_scored)
    assert "暂定参照" in build_report_html(saved_scored, lang="zh")


@pytest.mark.parametrize(("target", "prior"), [("ICLR", 2026), ("ICML", 2026), ("ACL", 2025)])
def test_2027_search_uses_matching_preset(tmp_path, capsys, target, prior):
    draft = tmp_path / "draft.md"
    draft.write_text("# A language model for visual learning")
    base = ["search-peers", "--candidate", str(draft), "--venue", target, "--year", "2027", "--json"]
    for args, source, year in [
        ([], "ICLR", 2027), (["--ref-venue", target], target, 2027 if target == "ICLR" else prior),
        (["--ref-venue", "ICLR"], "ICLR", 2027), (["--ref-year", str(prior)], target, prior),
        (["--ref-venue", "ICLR", "--ref-year", "2026"], "ICLR", 2026),
    ]:
        assert cli.main(base + args) == 0
        preview = json.loads(capsys.readouterr().out)
        assert (preview["preset"]["venue"], preview["preset"]["year"]) == (source, year)
        assert preview["main_body_page_limit"] == cli.lookup_venue_page_limit(target, 2027)


def test_other_targets_and_invalid_pools(tmp_path, capsys):
    draft = tmp_path / "draft.md"
    draft.write_text("# A language model for visual learning")
    base = ["search-peers", "--candidate", str(draft), "--venue", "ICML", "--year", "2027", "--json"]
    assert cli.main([
        "search-peers", "--candidate", str(draft), "--venue", "NeurIPS", "--year", "2027",
        "--ref-venue", "ICLR", "--ref-year", "2027", "--json",
    ]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert (preview["preset"]["venue"], preview["preset"]["year"]) == ("ICLR", 2027)
    assert preview["main_body_page_limit"] == cli.lookup_venue_page_limit("NeurIPS", 2027)

    # Non-existent preset venue or missing exact ref-year still fails cleanly.
    assert cli.main(base + ["--ref-venue", "ICLR", "--ref-year", "2020"]) == 2
    assert cli.main(base + ["--ref-venue", "NONEXISTENT_CONF"]) == 2


def test_comparison_keeps_local_paths_and_stage_two_source(tmp_path, monkeypatch):
    args = cli.build_parser().parse_args(["evaluate", "--venue", "ICML", "--year", "2027", "--candidate", "d.pdf",
        "--ref-venue", "ICLR", "--refs-dir", str(tmp_path), "--accept-rate", "0.11"])
    args = cli._resolve_reference_args(args)
    assert args.venue == "ICML" and args.accept_rate == .11 and Path(args.refs_dir) == tmp_path
    sources = []
    def check_peers(cand, refs, venue, year, **kwargs):
        sources.append((venue, year, kwargs["directory"], kwargs["fetch"]))
        return cli.PoolAuditResult(valid_refs=[], peer_audits=[], mean_topic_similarity=0, min_topic_similarity=0), PROVISIONAL_TOP
    monkeypatch.setattr(cli, "oral_references", check_peers)
    result = cli._run_stage2_oral_cohort(
        args=args, cand=RawPaper("draft", "Draft", "Abstract"), cand_path=Path("d.pdf"),
        stage1_refs=[], refs_dir=tmp_path, prior_yr=args.ref_year,
        cal_pred={"positioning":{"tier_key":"accept", "label":"Accept"}, "p_accept":.8},
        models_to_run=["host"], use_v2=True, prompt_ver="v4_1", max_chars=70000,
        use_vision=True, use_indep=True, use_pairwise=True, use_bidir=True, workers=1, ckpt=None)
    assert result["status"] == "unavailable"
    assert sources == [("ICLR", 2027, tmp_path / "oral", False)]


def test_comparison_filters_foreign_cached_papers_and_wrong_years():
    preset = provisional_preset("ICLR", 2027)
    record = load_preset_papers(preset)[0]
    candidate = RawPaper("good", record["title"], "Local manuscript")
    foreign = RawPaper("elsewhere", "Unlisted preprint", "Unlisted manuscript")
    stale = RawPaper("wrong", record["title"], "Earlier version", source_path="old.pdf")
    meta = {"old.pdf": {"year": 2026}}
    assert list(cli._catalog_peers([foreign, stale, candidate], preset, meta)) == [candidate]
    assert candidate.metadata["tier"] == record["tier"]

    # Non-OpenReview presets (without openreview_id) must also work cleanly in _catalog_peers.
    cvpr = resolve_preset("CVPR", ref_year=2025)
    cvpr_rec = load_preset_papers(cvpr)[0]
    assert "openreview_id" not in cvpr_rec
    cvpr_cand = RawPaper("cvpr_good", cvpr_rec["title"], "Local CVPR manuscript", source_path="cvpr.pdf")
    cvpr_meta = {"cvpr.pdf": {"paper_id": cvpr_rec["id"], "venue": "CVPR", "year": 2025}}
    assert list(cli._catalog_peers([cvpr_cand], cvpr, cvpr_meta)) == [cvpr_cand]


def test_unavailable_snapshot_stops_before_evaluation(monkeypatch):
    monkeypatch.setattr(cli, "resolve_preset", lambda *a, **kw: {"year": 2026})
    assert cli.main(["evaluate", "--candidate", "draft.pdf", "--venue", "ICML", "--year", "2027",
                     "--ref-venue", "ICLR"]) == 2


@pytest.mark.parametrize(("target", "prior"), [("ICLR", 2026), ("ICML", 2026), ("ACL", 2025)])
@pytest.mark.parametrize(("reply", "local"), [("", False), ("1", False), ("2", False), ("", True), ("2", True)])
def test_wizard_selects_one_pool(monkeypatch, target, prior, reply, local):
    source = ["l", "my-refs"] if local else ["a"]
    answers = iter(["draft.pdf", target, "2027", reply, *source, "auto", "", ""])
    prompts = []
    def respond(prompt):
        prompts.append(prompt)
        return next(answers)
    monkeypatch.setattr("builtins.input", respond)
    calls = []
    monkeypatch.setattr(cli, "cmd_evaluate", lambda ns: calls.append(cli._resolve_reference_args(ns)) or 0)
    assert cli.main(["wizard"]) == 0
    assert "ICLR 2027 (default)" in prompts[3] and f"{target} {prior}" in prompts[3]
    (args,) = calls
    assert args.venue == target and args.refs_dir == ("my-refs" if local else None)
    expected = (target, prior) if reply == "1" else ("ICLR", 2027)
    if local and not reply:
        expected = (target, None)
    assert (args.ref_venue, args.ref_year) == expected

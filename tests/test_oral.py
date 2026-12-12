"""Ensure the second score comes from disjoint, blinded oral/award duels."""

import json
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from p_accept import cli, oral, presets
from p_accept.blind import RawPaper, blind_pdf_file
from p_accept.evaluators import CheckpointStore
from p_accept.oral import ORAL_TIERS, closest_pool, evaluate_oral_pool, oral_references


def paper(key, word, label="oral"):
    text = (f"Abstract\nA {word} graph embedding classification model.\n1 Introduction\n"
            f"Graph classification with a novel {word} architecture for {word} datasets.")
    return RawPaper(key, f"Specialized methods for {word}", text, label=label)


def pdf(path: Path, topic: str):
    with pymupdf.open() as doc:
        for page in range(5):
            p = doc.new_page()
            p.insert_text((70, 120), f"Graph representation learning for {topic} in iteration {page}.\n"
                          f"{topic} node {page} labels, classification, clustering, sparse networks.")
        doc.save(path)
    return path


def test_retrieval_filters_before_top_k_and_never_uses_spotlights(monkeypatch):
    monkeypatch.setattr(presets, "resolve_preset", lambda *a, **kw: {"year": 2025})
    monkeypatch.setattr(presets, "load_preset_papers", lambda entry: [
        {"title": "Deep Networks", "tier": "poster"}, {"title": "Networks", "tier": "spotlight"},
        {"title": "Sparse Networks", "tier": "oral"}, {"title": "Transformers", "tier": "award"},
        {"title": "Networks and Classifiers", "tier": "oral"}, {"title": "Networks Study"},
    ])
    _, hits = presets.search_preset_peers(
        "Deep Networks", "ICLR", ref_year=2025, top_k=2, candidate_title="Sparse Networks",
        allowed_tiers=ORAL_TIERS,
    )
    assert {p["tier"] for p in hits} == {"oral", "award"}
    _, hits = presets.search_preset_peers("Deep Networks", "ICLR", ref_year=2025, top_k=1)
    assert hits[0]["tier"] == "poster"


def test_missing_title_does_not_let_an_earlier_version_evaluate_itself(monkeypatch):
    candidate = RawPaper("draft", "", "ROBUST LEARNING\n\nIN HIGH-DIMENSIONAL\nPROBABILITY SPACES\n\nAbstract")
    matches = [
        {"id": "self", "title": "Robust Learning in High Dimensional Probability Spaces"},
        {"id": "peer", "title": "Learning with Gaussian Priors"},
    ]

    def search(*a, **kw):
        assert kw["top_k"] == 2 and kw["allowed_tiers"] == ORAL_TIERS
        return {"year": 2025}, matches

    monkeypatch.setattr(oral, "search_preset_peers", search)
    _, found = oral.search_oral_peers(candidate, "ICLR", ref_year=2025, top_k=1)
    assert [p["id"] for p in found] == ["peer"]
    assert oral.search_oral_peers(candidate, "ICLR", ref_year=2024, top_k=1) == (None, [])


def test_topic_ranking_uses_abstracts_instead_of_shared_citations():
    candidate = paper("draft", "embedding", "")
    candidate.metadata["topic_abstract"] = "geometric embedding of cortical surface meshes"
    other = paper("unrelated", "language")
    other.metadata["topic_abstract"] = "transformers for translation"
    target = paper("target", "cortical")
    target.metadata["topic_abstract"] = "cortical surface meshes classification with geometric embedding"
    for p in (candidate, other):
        p.raw_text += "\n" + "Smith et al 2021 and Jones et al 2022 " * 6
    pool = closest_pool(candidate, [other, target], k=1)
    assert [p.paper_id for p in pool.valid_refs] == ["target"]


def test_pdf_retrieval_handles_headings_after_the_abstract_and_short_acronyms():
    abstract = (
        "We study reinforcement learning (RL) in a family of simulated control problems. "
        "An RL agent observes a sequence of movements and learns to manipulate objects. "
        "We compare RL algorithms on tasks with changing dynamics and sparse rewards."
    )
    candidate = RawPaper(
        "draft", "", "A title\n\nAuthor Name\n\n" + abstract +
        "\n\n1\nINTRODUCTION\n\nABSTRACT\n\nFigure 1: Unrelated plot labels.",
    )
    assert oral._topic(candidate).strip() == abstract
    # The text vectorizer ignores two-letter acronyms. With no declared
    # area, the term defined and repeated in the abstract resolves this tie.
    refs = [
        RawPaper(k, f"{key} control problems", f"Simulated control tasks with {word} dynamics.",
                 abstract="We study different methods for control tasks.")
        for k, key, word in (("other", "FL", "cellular"), ("target", "RL", "discrete"))
    ]
    assert closest_pool(candidate, refs, k=1).valid_refs == [refs[1]]
    candidate.metadata["area"] = refs[0].metadata["area"] = "control"
    assert closest_pool(candidate, refs, k=1).valid_refs == [refs[0]]


def test_local_pool_rejects_self_reused_pdf_unlabelled_and_wrong_year(tmp_path, monkeypatch):
    monkeypatch.setattr(oral, "download_preset_peers", lambda *a, **kw: pytest.fail("local mode fetched PDFs"))
    candidate = blind_pdf_file(pdf(tmp_path / "draft.pdf", "protein"), paper_id="candidate")
    first = blind_pdf_file(pdf(tmp_path / "old.pdf", "astronomy"), paper_id="old-peer")
    folder = tmp_path / "oral"
    folder.mkdir()
    provenance = {}
    for name, tier in [
        ("asteroids", "oral"), ("chemistry", "award"), ("logistics", "oral"),
        ("not_eligible", "poster"), ("unknown", None), ("not_oral", "spotlight"),
        ("wrong_year", "oral"), ("wrong_venue", "oral"), ("copy", "oral"),
        ("first", "award"), ("self", "oral"), ("bad", "oral"), ("reencoded", "oral"),
        ("malformed", "oral"), ("wrong_version", "award"),
    ]:
        provenance[name + ".pdf"] = {
            "venue": "ICLR" if name != "wrong_venue" else "ICML",
            "year": 2025 if name != "wrong_year" else 2024,
            "tier": tier, "title": "Graph " + name, "paper_id": name + "-id",
        }
        path = folder / (name + ".pdf")
        if name in ("first", "self", "copy"):
            source = {"copy": folder / "asteroids.pdf", "first": Path(first.source_path),
                      "self": Path(candidate.source_path)}[name]
            path.write_bytes(source.read_bytes())
        elif name == "reencoded":
            pdf(path, "astronomy")
        elif name == "malformed":
            provenance[path.name]["title"] = ["Bad metadata"]
            pdf(path, name)
        elif name == "wrong_version":
            provenance[path.name]["source_url"] = "https://arxiv.org/pdf/2410.01234v3.pdf"
            pdf(path, name)
        elif name == "bad":
            path.write_bytes(b"Invalid PDF")
        else:
            pdf(path, name)
    pdf(folder / "oral-untagged.pdf", "unknown")
    presets.write_peer_provenance(tmp_path, {"old.pdf": {"source_url": "https://arxiv.org/pdf/2410.01234v1"}})
    presets.write_peer_provenance(folder, provenance)
    pool = oral_references(candidate, [first], "iclr", 2025, directory=folder, fetch=False)
    assert {r.paper_id for r in pool.valid_refs} == {"asteroids-id", "chemistry-id", "logistics-id"}
    assert not pool.low_relevance
    assert {r.label for r in pool.valid_refs} == {"award", "oral"}


def test_automatic_pool_does_not_use_future_or_incomplete_catalog(tmp_path, monkeypatch):
    monkeypatch.setattr(oral, "download_preset_peers", lambda *a, **kw: pytest.fail("invalid panel"))
    papers = [{"title": str(i), "tier": "oral"} for i in range(4)]
    for catalog, matches in [({"year": 2026}, papers), ({"year": 2025}, papers[:2]), (None, [])]:
        monkeypatch.setattr(oral, "search_preset_peers", lambda *a, **kw: (catalog, matches))
        pool = oral_references(paper("manuscript", "toys"), [], "ICLR", 2025, directory=tmp_path, fetch=True)
        assert pool.valid_refs == []


def test_automatic_lookup_filters_first_anchors_before_download(tmp_path, monkeypatch):
    candidate, used = paper("draft", "apricots", ""), paper("used", "coconuts")
    matches = [{"id": r.paper_id, "title": r.title, "tier": r.label} for r in [
        used, candidate, paper("a", "spiders"), paper("b", "lemons"), paper("c", "forests", "award"),
    ]]
    monkeypatch.setattr(oral, "search_preset_peers", lambda *a, **kw: ({"year": 2025}, matches))

    def download(preset, selected, *, cache_dir, **kw):
        assert {p["id"] for p in selected} == {"a", "b", "c"}
        paths = [pdf(cache_dir / f"{p['id']}.pdf", p["title"].split()[-1]) for p in selected]
        presets.write_peer_provenance(cache_dir, {
            path.name: dict(m, venue="ICLR", year=2025, paper_id=m["id"]) for path, m in zip(paths, selected)
        })
        return {"pdf_paths": paths}

    monkeypatch.setattr(oral, "download_preset_peers", download)
    result = oral_references(candidate, [used], "ICLR", 2025, directory=tmp_path, fetch=True)
    assert {r.paper_id for r in result.valid_refs} == {"a", "b", "c"}


class Judge:
    provider = "test"
    model = "test-judge"

    def __init__(self, margin=1, invalid=False):
        self.calls = []
        self.margin = margin
        self.invalid = invalid

    def complete_json(self, system, prompt, **kwargs):
        self.calls.append(prompt)
        assert "candidate-id" not in prompt and "oral-id" not in prompt
        assert "Paper_0" not in prompt and "Specialized methods" not in prompt
        assert "oral" not in prompt.lower()
        first = prompt.split("====", 1)[1].split("[Paper_B]")[0]
        win = "apricot" in first
        if "quartz" in prompt:
            win = True  # Always A, so the two orders should yield a tie.
        signed = (self.margin if win else -self.margin) * (-1 if self.invalid else 1)
        return SimpleNamespace(parsed={"winner": "A" if win else "B", "margin_A_minus_B": signed}, latency_s=1)


def test_swapped_duels_cache_and_saturation(monkeypatch, tmp_path):
    candidate = paper("candidate-id", "apricot", "")
    refs = [paper(f"oral-id-{i}", word) for i, word in enumerate(("magnet", "quartz", "butter"))]
    audit = closest_pool(candidate, refs, k=3)
    judge = Judge()
    monkeypatch.setattr(oral, "create_evaluator", lambda _: judge)
    cache = CheckpointStore(tmp_path / "cache.jsonl")

    def evaluate(ckpt):
        return evaluate_oral_pool(candidate, audit, model="test", workers=1, checkpoint=ckpt)

    first = evaluate(cache)
    assert len(judge.calls) == 6
    assert first["pairwise"]["pw_win_rate"] == pytest.approx(2.5 / 3)
    assert first["pairwise"]["pw_margin_mean"] == pytest.approx(2 / 3)
    assert first["raw_score"] == pytest.approx((2.5 / 3 + (3 + 2 / 3) / 6) / 2)
    assert evaluate(cache)["raw_score"] == first["raw_score"]
    assert len(judge.calls) == 6
    judge.margin = 3
    second = evaluate(None)
    assert second["pairwise"]["pw_win_rate"] == first["pairwise"]["pw_win_rate"]
    assert second["raw_score"] > first["raw_score"]
    judge.invalid = True
    with pytest.raises(ValueError, match="margin"):
        evaluate(None)
    refs[0].label = "spotlight"
    with pytest.raises(ValueError, match="oral or award"):
        evaluate(None)


def test_high_paper_handles_missing_anchors_and_failed_evaluation(monkeypatch, tmp_path):
    args = SimpleNamespace(refs_dir=None, venue="ICLR", model="test", workers=1, seed=42)
    calibration = {"positioning": {"tier_key": "accept"}}
    pool = SimpleNamespace(valid_refs=[], low_relevance=False, issues=["No panel"])
    monkeypatch.setattr(cli, "oral_references", lambda *a, **kw: pool)

    def fail(*a, **kw):
        raise RuntimeError("Sensitive evaluator details")

    monkeypatch.setattr(cli, "evaluate_oral_pool", fail)
    for peers, irrelevant, status in (([], False, "unavailable"), ([1, 2, 3], True, "unavailable"),
                                      ([1, 2, 3], False, "failed")):
        pool.valid_refs, pool.low_relevance = peers, irrelevant
        result = cli._oral_comparison(args, None, [], tmp_path, 2025, None, calibration)
        assert result["status"] == status
        assert "Sensitive" not in json.dumps(result)

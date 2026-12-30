"""Search uses only public topic evidence. Auditing runs independently of ranking."""
from pathlib import Path

import numpy as np
import pytest

from p_accept import presets
from p_accept.peer_search import (
    Contribution,
    PeerIndex,
    benchmark_mismatch_flags,
    contribution_type,
    facets,
    is_benchmark_paper,
    local_scores,
)


def test_facet_boundaries():
    query = ("Graph alignment is expensive. We propose a sparsification method. "
             "It drops low-priority edges. Experiments measure runtime on two datasets.")
    problem, method, evidence = facets(query)
    assert problem == "Graph alignment is expensive."
    assert "drops low-priority" in method
    assert evidence.startswith("Experiments")
    assert facets("A new theorem about graphs.")[1:] == ("", "")


def test_disjoint_vocabulary_and_facet_alignment(tmp_path):
    # Two methods use an alias for the query term. Only the first targets the same problem.
    path = tmp_path / "synthetic.search.npz"
    np.savez_compressed(path, ids=["a", "b"], terms=["shortening", "compression", "training"],
                        dimensions=2, axes=np.array([[0], [0], [1]]), values=np.ones((3, 1)),
                        scale=np.ones(3), problem=[[1], [2]], method=[[2], [1]], evaluation=[[-1], [-1]])
    rows = [(item, "Algorithm", "", "", "") for item in ("a", "b")]
    index = PeerIndex(rows, path)
    assert index.score("", "Shortening.").tolist() == pytest.approx([.4, 0])
    assert index.score("", "We propose shortening.").tolist() == pytest.approx([0, .4])
    assert index.score("", "the on and").tolist() == [0, 0]
    with pytest.raises(ValueError, match="does not match"):
        PeerIndex(rows[::-1], path)


@pytest.mark.parametrize("year,count", [(2026, 5351), (2027, 10876)])
def test_abstract_index_matches_public_catalog(monkeypatch, year, count):
    monkeypatch.delenv("P_ACCEPT_PRESETS_DIR", raising=False)
    preset = presets.resolve_preset("ICLR", ref_year=year)
    path = presets._presets_dir() / f"iclr_{year}.search.npz"
    with np.load(path, allow_pickle=False) as index:
        assert len(index["ids"]) == count
        assert index["ids"].tolist() == [p["id"] for p in presets.load_preset_papers(preset)]
        assert set(index.files) == {"ids", "terms", "axes", "scale", "values", "dimensions",
                                    "problem", "method", "evaluation", "contribution"}
        assert index["contribution"].shape == (count,)
        assert set(index["contribution"]) == set(Contribution)
        assert all(" " not in term for term in index["terms"].tolist())
        for name in ("problem", "method", "evaluation"):
            assert index[name].min() >= -1
            assert index[name].max() < len(index["terms"])
    hits = presets.search_preset_peers(
        "Reducing memory use at inference for long sequences. We propose to compress the KV cache.",
        "ICLR", candidate_title="Efficient long-context generation", ref_year=year, top_k=10,
    )[1]
    assert len({paper["id"] for paper in hits}) == 10
    assert any("cache" in p["title"].lower() for p in hits)
    assert all(0 <= p["similarity"] <= 1 and "abstract" not in p for p in hits)


def test_local_match_prefers_distinctive_terms_and_handles_empty_input():
    peers = [("Training", "Language models learn to reason."),
             ("Cache compression", "Efficient decoding of language models.")]
    scores = local_scores("Efficient decoding", "Language models need cache compression.", peers)
    assert scores[1] > scores[0] > 0
    assert local_scores("", "", peers).tolist() == [0., 0.]
    assert local_scores("", "algorithm", [("", "")]).tolist() == [0.]
    assert not local_scores("", "", []).size


def test_search_indexes_fit_preset_budget():
    root = Path(__file__).resolve().parents[1] / "data/presets"
    assert sum(p.stat().st_size for p in root.iterdir() if p.is_file()) <= 8_000_000


def test_retrieval_text_prefers_explicit_abstract_and_skips_pdf_preamble():
    from p_accept.blind import RawPaper, retrieval_text

    paper = RawPaper("p", "Title", "Names\nAbstract\nA specific problem.\n1 Introduction\nLong body.",
                     source_path="example.pdf")
    assert retrieval_text(paper) == "A specific problem."
    paper.abstract = " Curated abstract. "
    assert retrieval_text(paper) == "Curated abstract."
    missing = RawPaper("s", "", "Page 1\n\nA method for cache compression.", source_path="draft.pdf")
    assert "cache compression" in retrieval_text(missing)
    assert retrieval_text(RawPaper("q", "", "A plain text draft.")) == "A plain text draft."
    assert retrieval_text(RawPaper("r", "", "Names\n1 Introduction\nFirst paragraph.",
                                   source_path="draft.pdf")).startswith("1 Introduction")


@pytest.mark.parametrize("venue", ["ICML", "ACL"])
def test_pdf_preview_and_evaluate_request_identical_shortlist(venue, tmp_path, monkeypatch, capsys):
    import json
    from p_accept import cli
    from p_accept.gui.catalog import CatalogService

    monkeypatch.delenv("P_ACCEPT_PRESETS_DIR", raising=False)
    path = Path(__file__).resolve().parents[1] / "examples" / f"example_report_{venue}2027_Desk_submission.pdf"
    monkeypatch.chdir(tmp_path)
    args = ["--candidate", str(path), "--venue", venue, "--year", "2027"]
    assert cli.main(["search-peers", *args, "--json", "--top", "40"]) == 0
    preview = json.loads(capsys.readouterr().out)
    gui = CatalogService(None).search_peers(path, venue=venue, year=2027, top=40)
    expected = [p["id"] for p in preview["matches"]]
    assert len(expected) == 40
    assert expected == [p["id"] for p in gui["matches"]]

    class BeforeDownload(Exception):
        pass

    def check_shortlist(preset, matches, **kwargs):
        assert (preset["venue"], preset["year"]) == ("ICLR", 2027)
        assert expected == [p["id"] for p in matches]
        raise BeforeDownload()

    monkeypatch.setattr(cli, "download_preset_peers", check_shortlist)
    with pytest.raises(BeforeDownload):
        cli.main(["evaluate", *args, "--model", "codex:gpt-6.3-astra", "--out", str(tmp_path / "test")])


def test_random_pool_is_independent_of_preferred_topic_paths(tmp_path, monkeypatch):
    from p_accept.blind import RawPaper
    from p_accept.fetchers import datasets

    for idx in range(10):
        (tmp_path / f"{idx}.pdf").touch()
    monkeypatch.setattr(datasets, "blind_pdf_file", lambda p, **kw: RawPaper(p.stem, "", "", source_path=str(p)))

    def ordered(paths):
        return [Path(r.source_path) for r in datasets.iter_local_pdfs(
            tmp_path, venue="ACL", initial_limit=5, candidate_text="", strategy="random", seed=42,
            prefer_verified=False, provenance={}, preferred_paths=frozenset(paths))]

    expected = ordered([])
    assert ordered(expected[-2:]) == expected


THEORY = "We prove a tight lower bound for quantized regression under noisy gradients."
METHOD = "We propose a model for quantized regression. Experiments show gains on two datasets."


@pytest.mark.parametrize(("title", "text", "expected"), [
    ("Regression", THEORY, Contribution.THEORY),
    ("Regression", "Our analysis provides a generalization bound.", Contribution.THEORY),
    ("A lower bound on sample complexity", "", Contribution.THEORY),
    ("Regression", METHOD, Contribution.METHOD),
    ("Regression", THEORY + " " + METHOD, Contribution.HYBRID),
    ("Regression", "We prove a theorem. Experiments illustrate the bound.", Contribution.THEORY),
    ("Learning theory", "Earlier work proved a theorem. " + METHOD, Contribution.METHOD),
    ("A survey", "We survey theory and compare methods on three benchmarks.", Contribution.UNKNOWN),
    ("", "", Contribution.UNKNOWN),
])
def test_infer_main_contribution_from_claims(title, text, expected):
    assert contribution_type(title, text) is expected


@pytest.mark.parametrize(("query", "expected"), [
    (THEORY, [1, .5, 1, 1]),
    (METHOD, [.5, 1, 1, 1]),
    (METHOD + " " + THEORY, [1, 1, 1, 1]),
    ("Quantized regression.", [1, 1, 1, 1]),
])
def test_local_matching_preserves_uncertain_and_hybrid_peers(query, expected):
    texts = [THEORY, METHOD, THEORY + " " + METHOD, "Quantized regression with noisy gradients."]
    index = PeerIndex([(None, "", "", "", text) for text in texts])
    original = index.topic_scores("", query)
    assert np.all(original > 0)
    np.testing.assert_allclose(local_scores("", query, [("", text) for text in texts]), original * expected)
    # A compatible but unrelated paper cannot gain a match from its label alone.
    assert index.score("", "We prove impossibility for routing.")[-1] == 0


def test_catalog_adjustment_reaches_top_k_and_keeps_eligible_fallback(tmp_path, monkeypatch):
    papers = [{"id": i, "title": "Regression", "tier": "oral"} for i in ("method", "theory", "both")]
    path = tmp_path / "demo.search.npz"
    metadata = dict(ids=[p["id"] for p in papers], terms=["regression"], dimensions=1,
                    axes=np.zeros((1, 1), dtype=int), values=np.ones((1, 1)), scale=np.ones(1),
                    problem=[[0]] * 3, method=[[-1]] * 3, evaluation=[[-1]] * 3)
    np.savez_compressed(path, **metadata, contribution=np.array([2, 1, 3], dtype=np.uint8))
    monkeypatch.setattr(presets, "resolve_preset", lambda *a, **kw: {"key": "demo"})
    monkeypatch.setattr(presets, "load_preset_papers", lambda preset: papers)
    monkeypatch.setattr(presets, "_presets_dir", lambda: tmp_path)
    def matches(query, k):
        return presets.search_preset_peers(query, "ICLR", top_k=k, allowed_tiers=frozenset({"oral"}))[1]
    assert [p["id"] for p in matches(THEORY, 2)] == ["theory", "both"]
    assert [p["id"] for p in matches(METHOD, 2)] == ["method", "both"]
    assert [p["id"] for p in matches(THEORY, 3)] == ["theory", "both", "method"]
    assert matches(THEORY, 1)[0]["similarity"] > matches(THEORY, 3)[2]["similarity"]
    np.savez_compressed(path, **metadata, contribution=np.array([9, 1, 1], dtype=np.uint8))
    with pytest.raises(ValueError, match="Invalid contribution codes"):
        PeerIndex([(p["id"], p["title"], "", "", "") for p in papers], path)


def test_stage2_preserves_theory_preference_after_download(monkeypatch):
    from types import SimpleNamespace
    from p_accept import oral
    from p_accept.blind import RawPaper
    repeated = "Quantized regression under noisy gradients. " * 6
    candidate = RawPaper("q", "Regression", "", abstract=THEORY + repeated)
    peers = [RawPaper("m", "Regression", "", abstract=METHOD + repeated),
             RawPaper("t", "Regression", "", abstract="We establish lower bounds. " + repeated)]
    monkeypatch.setattr(oral, "audit_reference_pool", lambda _, refs, **kw:
                        SimpleNamespace(valid_refs=refs, low_relevance=False))
    result = oral.closest_pool(candidate, peers, k=1)
    assert result.valid_refs == [peers[1]]


def test_abstracts_and_body_proxy_are_independent():
    from experiments.evaluate_contribution_search import body_type

    formal = "INTRODUCTION\nTheorem 1. A.\nLemma 2. B.\nREFERENCES\n"
    empirical = "INTRODUCTION\nMETHOD\nModel.\nEXPERIMENTS\nTable 1: X.\nTable 2: Y.\n"
    assert body_type(METHOD + "\n" + formal) == "theory"
    assert body_type(THEORY + "\n" + empirical) == "method"
    assert body_type(empirical + "\nTheorem 1. A.\nLemma 2. B.") == "other"
    assert body_type(THEORY) == "other"


def test_strict_body_proxy_excludes_run_in_experiments():
    from experiments.evaluate_contribution_search import body_type

    formal = "INTRODUCTION\nTheorem 1. A.\nLemma 2. B.\nLemma 3. C.\nProof. Details."
    assert body_type(formal, strict=True) == "theory"
    mixed = formal + "\nExperiments. We tested this.\nTable 1: Accuracy."
    assert body_type(mixed) == "theory"
    assert body_type(mixed, strict=True) == "other"
    method = "Introduction\nOur method\nExperiments\nTable 1: A.\nTable 2: B.\nTable 3: C."
    assert body_type(method, strict=True) == "method"


@pytest.mark.parametrize(("title", "abstract", "area", "expected"), [
    ("UniG2U-Bench: Do Unified Models Advance Multimodal Understanding?", "", "", True),
    ("FATE: First Agent Teams Exam", "", "", True),
    ("What Defines a High-Quality Generated Material? Stress-Testing Generative Models on Amorphous Matter", "", "", True),
    ("PoseX: AI Defeats Physics-based Methods", "", "datasets and benchmarks", True),
    ("Should, Say, Do", "We introduce Should-Say-Do, a benchmark of 2,000 matched scenarios.", "", True),
    ("Social Sycophancy", "To address this gap, we introduce social sycophancy, and present ELEPHANT, a benchmark for LLMs.", "", True),
    ("Dataset Distillation via Gradient Matching", "We propose a dataset distillation algorithm.", "", False),
    ("Improving Tool Agents on SWE-Bench", "We propose a planning method that outperforms prior agents on SWE-Bench.", "", False),
    ("Universal In-Context Learning", "We adapt a model and curate a benchmark. Our model reaches 0.88 ROC-AUC, improving on the strongest baseline.", "", False),
    ("", "", "", False),
])
def test_is_benchmark_paper_precision_and_guards(title, abstract, area, expected):
    assert is_benchmark_paper(title, abstract, area) is expected


def test_benchmark_mismatch_flags_and_scarce_pool_priority(tmp_path, monkeypatch):
    assert benchmark_mismatch_flags("FooBench", "", []) == []
    peers = [
        ("AlphaBench: A Benchmark for Agents", "", "datasets and benchmarks"),
        ("FastKV: Sparse Attention Caching", "", "foundation models"),
        ("Regret Bounds for Bandit Learning", "", "learning theory"),
    ]
    assert benchmark_mismatch_flags("GammaBench: Agent Benchmark", "", peers) == [False, True, True]
    assert benchmark_mismatch_flags("Efficient KV Caching", "We propose a caching method.", peers) == [True, False, False]

    # When fewer than top_k benchmarks exist, same-class peers still sort first without starving top_k.
    papers = [
        {"id": "b1", "title": "AlphaBench: A Benchmark for Agents", "tier": "main", "area": "datasets and benchmarks"},
        {"id": "m1", "title": "Agent Policy Learning", "tier": "main", "area": "reinforcement learning"},
        {"id": "m2", "title": "Agent Planning Methods", "tier": "main", "area": "reinforcement learning"},
    ]
    monkeypatch.setattr(presets, "resolve_preset", lambda *a, **kw: {"key": "demo"})
    monkeypatch.setattr(presets, "load_preset_papers", lambda preset: papers)
    monkeypatch.setattr(presets, "_presets_dir", lambda: tmp_path)
    hits = presets.search_preset_peers(
        "We introduce GammaBench, a benchmark for agents.",
        "ICLR", candidate_title="GammaBench: Agent Benchmark", top_k=2,
    )[1]
    assert len(hits) == 2 and hits[0]["id"] == "b1"


def test_search_preset_peers_isolates_benchmarks_and_replaces_excluded(tmp_path, monkeypatch):
    papers = [
        {"id": "b1", "title": "AgentBench: A Benchmark for Tool Agents", "tier": "main", "area": "datasets and benchmarks"},
        {"id": "b2", "title": "EvalBench: Stress-Testing Language Models", "tier": "main", "area": "datasets and benchmarks"},
        {"id": "m1", "title": "Adaptive Tool Agent Planning", "tier": "main", "area": "reinforcement learning"},
        {"id": "m2", "title": "Policy Optimization for Tool Agents", "tier": "main", "area": "reinforcement learning"},
    ]
    monkeypatch.setattr(presets, "resolve_preset", lambda *a, **kw: {"key": "demo"})
    monkeypatch.setattr(presets, "load_preset_papers", lambda preset: papers)
    monkeypatch.setattr(presets, "_presets_dir", lambda: tmp_path)

    bench_hits = presets.search_preset_peers(
        "We introduce ToolExam, a benchmark for tool agents.",
        "ICLR", candidate_title="ToolExam: Benchmark for Tool Agents", top_k=2,
    )[1]
    assert {p["id"] for p in bench_hits} == {"b1", "b2"}

    method_hits = presets.search_preset_peers(
        "We propose a reinforcement learning method for tool agents.",
        "ICLR", candidate_title="Reinforcement Learning for Tool Agents", top_k=2,
    )[1]
    assert {p["id"] for p in method_hits} == {"m1", "m2"}


def test_iclr_2027_real_catalog_benchmark_isolation(monkeypatch):
    monkeypatch.delenv("P_ACCEPT_PRESETS_DIR", raising=False)
    bench_hits = presets.search_preset_peers(
        "We introduce MoralBench, a benchmark of 2,000 ethical agent scenarios.",
        "ICLR", candidate_title="MoralBench: Benchmarking Ethical LLM Agents", ref_year=2027, top_k=10,
    )[1]
    assert len(bench_hits) == 10
    assert all(is_benchmark_paper(p["title"], "", p.get("area") or "") for p in bench_hits)

    method_hits = presets.search_preset_peers(
        "We propose a relative advantage reinforcement learning algorithm for open-ended interactive tool agents.",
        "ICLR", candidate_title="Fair Relative Advantage RL for Interactive Agents", ref_year=2027, top_k=10,
    )[1]
    assert len(method_hits) == 10
    assert all(not is_benchmark_paper(p["title"], "", p.get("area") or "") for p in method_hits)


def test_local_selection_and_stage2_isolate_benchmarks(monkeypatch):
    from types import SimpleNamespace
    from p_accept import oral
    from p_accept.blind import RawPaper
    from p_accept.fetchers.datasets import select_reference_pool

    records = [
        {"paper_id": "b1", "title": "ToolBench: Benchmark for Tool Agents", "abstract": "We introduce ToolBench, a benchmark for tool agents."},
        {"paper_id": "m1", "title": "Tool Agent Policy Learning", "abstract": "We propose a reinforcement learning method for tool agents."},
        {"paper_id": "m2", "title": "Multi-Turn Tool Agent Optimization", "abstract": "We propose an optimization algorithm for tool agents."},
    ]
    picked = select_reference_pool(
        "We propose a reinforcement learning method for tool agents.",
        records, k=2, strategy="topic_matched",
    )
    assert {r["paper_id"] for r in picked} == {"m1", "m2"}

    candidate = RawPaper("q", "Tool Agent RL", "", abstract="We propose a reinforcement learning method for tool agents.")
    peers = [
        RawPaper("b1", "ToolBench: Benchmark for Tool Agents", "", abstract="We introduce ToolBench, a benchmark for tool agents."),
        RawPaper("m1", "Tool Agent Policy Learning", "", abstract="We propose a reinforcement learning method for tool agents."),
    ]
    monkeypatch.setattr(oral, "audit_reference_pool", lambda _, refs, **kw:
                        SimpleNamespace(valid_refs=refs, low_relevance=False))
    assert oral.closest_pool(candidate, peers, k=1).valid_refs == [peers[1]]

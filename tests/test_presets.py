import gzip
import io
import json
import urllib.error
import urllib.request
from pathlib import Path

import pymupdf
import pytest

from p_accept import presets
from p_accept.cli import main
from p_accept.fetchers import fetch_open_access_peers, suggest_same_field_papers


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    root = tmp_path / "catalog"
    root.mkdir()
    monkeypatch.setenv("P_ACCEPT_PRESETS_DIR", str(root))
    entries = [
        {
            "venue": "NeurIPS", "slug": "neurips", "year": year,
            "domain": "Machine Learning", "count": 0, "direct_pdf_count": 0,
            "filename": f"neurips_{year}.json.gz",
        }
        for year in (2023, 2025, 2026)
    ]

    def write(papers, year=2025):
        entry = next(item for item in entries if item["year"] == year)
        entry["count"] = len(papers)
        entry["direct_pdf_count"] = sum(bool(p.get("pdf_url")) for p in papers)
        with gzip.open(root / entry["filename"], "wt", encoding="utf-8") as stream:
            json.dump(papers, stream)
        (root / "manifest.json").write_text(json.dumps({"presets": entries}), encoding="utf-8")
        return entry

    for entry in entries:
        write([], year=entry["year"])
    return entries, write


def make_pdf(pages):
    with pymupdf.open() as doc:
        for _ in range(pages):
            doc.new_page()
        return doc.tobytes()


def atom(*entries):
    return ('<feed xmlns="http://www.w3.org/2005/Atom">' + "".join(
        f"<entry><id>https://arxiv.org/abs/{identifier}</id><title>{title}</title></entry>"
        for identifier, title in entries
    ) + "</feed>").encode()


def test_bundled_manifest(monkeypatch, tmp_path):
    monkeypatch.delenv("P_ACCEPT_PRESETS_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    entries = presets.list_presets()
    assert entries
    preset = presets.resolve_preset("iclr", ref_year=2025)
    assert preset in entries
    assert len(presets.load_preset_papers(preset)) == preset["count"]


def test_manifest_override_and_year_resolution(catalog):
    entries, _ = catalog
    assert presets.list_presets() == entries
    assert presets.resolve_preset("  NIPS  ")["year"] == 2026
    assert presets.resolve_preset("neurips", target_year=2026)["year"] == 2025
    assert presets.resolve_preset("NeurIPS", target_year=2025)["year"] == 2023
    assert presets.resolve_preset("nips", target_year=2023)["year"] == 2023
    assert presets.resolve_preset("nips", target_year=2027, ref_year=2024)["year"] == 2023
    assert presets.resolve_preset("nips", ref_year=1900)["year"] == 2023
    assert presets.resolve_preset("nips", ref_year=2099)["year"] == 2026
    assert presets.resolve_preset("unknown") is None
    for name in ("ICLR", "ICML", "CVPR", "ICCV", "ECCV", "ACL", "EMNLP", "AAAI", "COLM", "KDD",
                 "ISCA", "ASPLOS", "MICRO", "HPCA", "DAC", "OSDI", "SOSP", "SIGMOD", "CHI", "CCS"):
        assert presets.normalize_venue_name(name.lower()) == name


def test_search_ranking_and_self_match(catalog):
    _, write = catalog
    entry = write([
        {"title": "Optical Spectroscopy of Galaxies", "tier": "poster"},
        {"title": "Sparse Graph Neural Networks for Molecules", "tier": "poster"},
        {"title": "Node Classification", "area": "graph neural networks", "keywords": ["sparse", "molecules"]},
    ])
    preset, matches = presets.search_preset_peers(
        "graph neural networks with sparse molecular graphs", "nips",
        target_year=2026, candidate_title="Sparse Graph Neural Networks for Molecules!",
    )
    assert preset == entry
    assert [p["title"] for p in matches] == ["Node Classification", "Optical Spectroscopy of Galaxies"]
    assert 0 < matches[0]["similarity"] <= 1
    assert matches[1]["similarity"] == 0
    assert all("similarity" not in p for p in presets.load_preset_papers(entry))


@pytest.mark.parametrize("top", [10, 15])
def test_search_balances_featured_tiers(catalog, top):
    _, write = catalog
    write([
        {"title": f"Graph neural networks {i}", "tier": "oral" if i % 2 else "spotlight"}
        for i in range(8)
    ] + [
        {"title": f"Optical spectroscopy experiment {i}", "tier": "poster"}
        for i in range(15)
    ])
    def search(balanced):
        return presets.search_preset_peers(
            "graph neural networks", "nips", ref_year=2025, top_k=top, balanced_tiers=balanced
        )[1]

    assert len(search(True)) == top
    assert sum(p["tier"] != "poster" for p in search(True)) == max(3, round(0.30 * top))
    assert sum(p["tier"] != "poster" for p in search(False)) == 8


def test_arxiv_title_lookup_rejects_weak_matches(monkeypatch):
    def request(req, timeout):
        assert "max_results=5" in req.full_url
        return io.BytesIO(atom(("2501.00001", "Unrelated optical astronomy")))
    monkeypatch.setattr(urllib.request, "urlopen", request)
    assert presets.resolve_arxiv_pdf_by_title("Sparse Graph Neural Networks") == (None, None)


def test_download_verification_fallbacks_and_cache(tmp_path, catalog, monkeypatch):
    _, write = catalog
    direct = "https://example.org/valid.pdf"
    short = "https://example.org/short.pdf"
    corrupt = "https://example.org/corrupt.pdf"
    review = "https://openreview.net/pdf?id=abc"
    arxiv = "https://arxiv.org/pdf/2501.12345v2.pdf"
    oa = "https://publisher.example/paper.pdf"
    entry = write([])
    matches = [
        {"id": "good", "title": "Direct source", "pdf_url": direct, "similarity": .70},
        {"id": "short", "title": "Short source", "pdf_url": short, "similarity": .99},
        {"id": "corrupt", "title": "Corrupt source", "pdf_url": corrupt, "similarity": .95},
        {"id": "blocked", "title": "Graph Diffusion with Sparse Attention", "pdf_url": review, "similarity": .90},
        {"id": "doi", "title": "A DOI lookup", "doi": "https://doi.org/10.1000/some-paper", "similarity": .65},
    ]
    seen = []

    def request(req, timeout):
        url = req.full_url
        seen.append(url)
        if url == review:
            raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)
        if url.startswith("https://export.arxiv.org/"):
            entries = [("2501.00000", "Unrelated title")]
            if "Sparse" in url:
                entries.append(("2501.12345v2", "Graph Diffusion with Sparse Attention"))
            return io.BytesIO(atom(*entries))
        if url == short:
            return io.BytesIO(make_pdf(3))
        if url == corrupt:
            return io.BytesIO(b"%PDF- broken")
        if url.startswith("https://api.openalex.org/works/https://doi.org/10.1000/"):
            return io.BytesIO(json.dumps({"best_oa_location": {"pdf_url": oa}}).encode())
        assert url in {direct, arxiv, oa}
        return io.BytesIO(make_pdf(4))

    monkeypatch.setattr(urllib.request, "urlopen", request)
    cache = tmp_path / "pdfs"
    result = presets.download_preset_peers(entry, matches, k=3, cache_dir=cache)
    assert result["preset"] == entry
    assert [p.name for p in result["pdf_paths"]] == ["blocked.pdf", "good.pdf", "doi.pdf"]
    assert [p["id"] for p in result["fetched_records"]] == ["blocked", "good", "doi"]
    assert result["suggestions"] == matches
    assert seen[:3] == [short, corrupt, review]
    assert arxiv in seen
    assert sorted(cache.iterdir()) == sorted(result["pdf_paths"])

    def offline(*args, **kwargs):
        pytest.fail("cached matches should not make network requests")
    monkeypatch.setattr(urllib.request, "urlopen", offline)
    cached_matches = [p for p in matches if p["id"] not in {"short", "corrupt"}]
    reused = presets.download_preset_peers(entry, cached_matches, k=3, cache_dir=cache)
    assert reused["pdf_paths"] == result["pdf_paths"]


def test_preset_suggestions_and_complete_download_are_local_first(tmp_path, catalog, monkeypatch):
    _, write = catalog
    url = "https://example.org/graph.pdf"
    write([{"id": "graph", "title": "Graph clustering", "tier": "main", "pdf_url": url}])

    def request(req, timeout):
        assert req.full_url == url
        return io.BytesIO(make_pdf(4))
    monkeypatch.setattr(urllib.request, "urlopen", request)
    suggestions = suggest_same_field_papers("nips", 2025, candidate_text="graph clustering")
    assert suggestions == [{
        "title": "Graph clustering", "year": 2025, "pdf_url": url, "url": url,
        "doi": "", "tier": "main", "similarity": pytest.approx(0.9608),
    }]
    assert fetch_open_access_peers("nips", 2025, tmp_path, k=1) == [tmp_path / "graph.pdf"]


def test_preset_download_tops_up_from_fallbacks_without_duplicates(tmp_path, catalog, monkeypatch):
    _, write = catalog
    write([{"id": "graph", "title": "Graph clustering", "arxiv_id": "2501.00001"}])

    def request(req, timeout):
        url = req.full_url
        if "/sources?" in url:
            return io.BytesIO(b'{"results":[{"id":"https://openalex.org/S1"}]}')
        if "/works?" in url:
            works = [
                {"id": "W1", "best_oa_location": {"pdf_url": "https://arxiv.org/pdf/2501.00001v2"}},
                {"id": "W2", "title": "Tree clustering", "best_oa_location": {"pdf_url": "https://example.org/tree.pdf"}},
            ]
            return io.BytesIO(json.dumps({"results": works}).encode())
        if "export.arxiv.org" in url:
            return io.BytesIO(atom(("2501.00002", "Tree clustering"), ("2501.00003", "Forest clustering")))
        assert url in {
            "https://arxiv.org/pdf/2501.00001.pdf", "https://example.org/tree.pdf",
            "https://arxiv.org/pdf/2501.00003.pdf",
        }
        return io.BytesIO(make_pdf(4))
    monkeypatch.setattr(urllib.request, "urlopen", request)
    paths = fetch_open_access_peers("nips", 2025, tmp_path, k=3)
    assert [p.name for p in paths] == ["graph.pdf", "NeurIPS_2025_W2.pdf", "NeurIPS_2025_2501.00003.pdf"]


def test_cli_presets_and_search_json(tmp_path, catalog, capsys, monkeypatch):
    entries, write = catalog
    url = "https://example.org/graph.pdf"
    write([
        {"id": "self", "title": "Graph Neural Networks", "tier": "poster"},
        {"id": "peer", "title": "Sparse Graph Neural Networks", "tier": "poster", "pdf_url": url},
    ])
    assert main(["presets", "--venue", "nips", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == entries

    def request(req, timeout):
        assert req.full_url == url
        return io.BytesIO(make_pdf(4))
    monkeypatch.setattr(urllib.request, "urlopen", request)
    candidate = tmp_path / "draft.md"
    candidate.write_text("# Graph Neural Networks\n\nSparse graphs for classification.", encoding="utf-8")
    download = tmp_path / "download"
    assert main([
        "search-peers", "--candidate", str(candidate), "--venue", "nips", "--year", "2026",
        "--top", "1", "--download-dir", str(download), "--k", "1", "--json",
    ]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["preset"]["year"] == 2025
    assert [paper["id"] for paper in output["matches"]] == ["peer"]
    assert [Path(path) for path in output["pdf_paths"]] == [download / "peer.pdf"]


def test_cli_search_extracts_pdf_title_and_abstract(tmp_path, catalog, capsys):
    _, write = catalog
    write([
        {"id": "self", "title": "Sparse Models", "tier": "poster"},
        {"id": "related", "title": "Bayesian Regression", "tier": "poster"},
        {"id": "unrelated", "title": "Stellar Spectroscopy", "tier": "poster"},
    ])
    candidate = tmp_path / "draft.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        document.set_metadata({"title": "Sparse Models"})
        for y, text in [
            (80, "Sparse Models"), (150, "Abstract"), (175, "We use Bayesian regression."),
            (210, "1 Introduction"), (240, "Stellar spectroscopy provides a motivating analogy."),
        ]:
            page.insert_text((72, y), text)
        document.save(candidate)
    assert main([
        "search-peers", "--candidate", str(candidate), "--venue", "nips", "--ref-year", "2025", "--json",
    ]) == 0
    output = json.loads(capsys.readouterr().out)
    assert [paper["id"] for paper in output["matches"]] == ["related", "unrelated"]
    assert output["matches"][0]["similarity"] > output["matches"][1]["similarity"]

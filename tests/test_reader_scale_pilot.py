import pytest
import pymupdf
from experiments.reader_scale_pilot import compare, equation_markers, measure, sections, sentences, verify_inventory


def test_abstract_and_intro_exclude_urls_headers_and_citations():
    a, lead = sections("Anonymous\nABSTRACT\nThis experi-\nment uses 2.5% more power. Project page: https://example.org/123\n1\nIntroduction\nX (Lee et al., 2025). We use Fig. 2. End.\n1\narXiv:123")
    assert '2.5%' in a and 'example.org' not in a and '123' not in lead
    assert len(sentences(lead)) == 3
    assert len(sentences(a)) == 1


def test_unavailable_is_not_a_zero():
    with pytest.raises(ValueError):
        sections("Introduction\nno clear abstract")
    with pytest.raises(ValueError):
        measure("∂x")
    summary = compare({"sha256": "a", "abstract": {"numbers": 5}},
                      [{"sha256": "b", "abstract": {"numbers": 5}}, {"sha256": "c"}])
    assert summary["abstract"]["numbers"]["peer_n"] == 1
    assert summary["abstract"]["numbers"]["peers_equal"] == 1
    with pytest.raises(ValueError):
        compare({"sha256": "a"}, [{"sha256": "a"}])


def test_decimals_and_single_letters():
    m = measure("The model uses 64,000 windows in X and yields 2.5% gain. " +
                "For the next iteration a new model uses X = Y and measures ±1.")
    assert m["numbers"] == 3
    assert m["selected_symbols"] == 2
    assert m["relation_or_derivative_symbols"] == 1
    assert m["mean_without_single_letters"] < m["mean_sentence"]


def test_aligned_markers_and_page_provenance():
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        page.insert_text((50, 60), "Study on 3 tasks (1)")
        for i, x in enumerate([512, 512, 480], 1):
            page.insert_text((x, 80 + i * 20), f"({i})")
        assert equation_markers(doc)["marker_pages"] == [1, 1]
        row = {"scope": "benchmark", "evidence": [{"page": 1, "text": "3 tasks"}]}
        assert verify_inventory(doc, row) == row
        row["evidence"][0]["text"] = "19 tasks"
        with pytest.raises(ValueError):
            verify_inventory(doc, row)

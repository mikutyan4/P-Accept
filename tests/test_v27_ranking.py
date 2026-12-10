from types import SimpleNamespace

import numpy as np
import pytest

from p_accept import ranking
from p_accept.blind import _strip_terminal_sections
from p_accept.dossier import TechnicalDossier


@pytest.mark.parametrize(
    "header",
    [
        "R E F E R E N C E S",
        "A C K N O W L E D G M E N T S",
        "A P P E N D I X",
        "B I B L I O G R A P H Y",
        "7\nACKNOWLEDGEMENTS",
        "8\r\nREFERENCES",
        "REFERENCES   [1] An article.",
        "ACKNOWLEDGMENTS   We thank the reviewers.",
    ],
)
def test_strips_terminal_header_variants(header):
    body = "Main-body evidence.\n" * 30
    assert _strip_terminal_sections(body + header + "\nBack matter.") == body.strip()


def test_terminal_header_thresholds():
    text = "a" * 25 + "\nREFERENCES\n" + "b" * 64
    assert _strip_terminal_sections(text) == "a" * 25
    text = "a" * 25 + "\nREFERENCES   [1]\n" + "b" * 56
    assert _strip_terminal_sections(text) == text


def test_pairwise_excerpt_preserves_main_body_and_strips_back_matter():
    body = "a" * 15_000 + "\n4 Experiments\n" + "e" * 19_000 + "\nConclusion"
    blind_text = "# [Paper_01]\n" + body + "\n8\nREFERENCES\n" + "r" * 22_000
    assert ranking._head_tail_excerpt(blind_text) == body

    excerpt = ranking._head_tail_excerpt("a" * 24_000 + "m" * 200 + "z" * 12_000)
    assert excerpt.startswith("a" * 24_000 + "\n")
    assert excerpt.endswith("\n" + "z" * 12_000)


@pytest.mark.parametrize("n_permutations", [1, 3])
@pytest.mark.parametrize("prompt_version,fourth_dim", [("v2", "clarity"), ("v3_full_veto", "veto_resistance")])
def test_plackett_luce_pools_same_dimensions_in_each_permutation(
    monkeypatch, n_permutations, prompt_version, fourth_dim,
):
    core_ranking = ["Paper_01", "Paper_02"]
    excluded_ranking = list(reversed(core_ranking))
    rankings = {
        dim: core_ranking if dim in ("overall", "novelty", "methodology", "experiments", fourth_dim)
        else excluded_ranking
        for dim in ranking.DIMENSIONS_V2
    }
    response = SimpleNamespace(
        parsed={"rankings": rankings}, prompt_tokens=0, completion_tokens=0, latency_s=0.0,
    )
    evaluator = SimpleNamespace(provider="test", model="test", complete_json=lambda *a, **kw: response)

    def check_pl_inputs(rankings, n_items):
        assert n_items == 2
        assert len(rankings) == 5 * n_permutations
        for offset in range(n_permutations):
            assert all(rankings[i] == rankings[offset] for i in range(offset, len(rankings), n_permutations))
        return np.zeros(n_items)

    monkeypatch.setattr(ranking, "fit_plackett_luce", check_pl_inputs)
    ranking.run_comparative_ranking(
        TechnicalDossier("candidate", "test", {}),
        [TechnicalDossier("reference", "test", {})],
        evaluator,
        n_permutations=n_permutations,
        prompt_version=prompt_version,
        independent_dims=False,
    )

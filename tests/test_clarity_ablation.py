"""No external API calls. Run with python -m pytest from the repository root."""
from types import SimpleNamespace

import pytest

from experiments import clarity_ablation as abc
from p_accept.blind import RawPaper
from p_accept.dossier import TechnicalDossier
from p_accept.evaluators.base import CheckpointStore
from p_accept.ranking import _render_v41_aspect_prefix


def test_complete_opening_redacts_and_skips_lists():
    abstract = "Long abstract " * 400 + "final sentence."
    raw = RawPaper("local", "The secret manuscript title", (
        f"Abstract\n{abstract}\n1. Introduction\nFirst paragraph.\n\n"
        "1.1 Contributions\n\n2. We describe two tasks.\n\n"
        "See https://github.\ncom/person/project\n\n"
        "1.2 Related work\nLast sentence.\n\n2. Method\nNot part of the introduction."
    ))
    pair = abc.opening(raw)
    assert pair["abstract"] == abstract
    assert pair["introduction"].endswith("Last sentence.")
    assert "person/project" not in str(pair)
    assert "Not part" not in str(pair)


@pytest.mark.parametrize(("first", "second"), [
    ("I. INTRODUCTION", "II. BACKGROUND"),
    ("1\nIntroduction", "2\nPreliminaries"),
    ("1 Why these models fail", "2 Experiments"),
])
def test_section_boundaries(first, second):
    raw = RawPaper("k", "title", f"Abstract—Summary.\n\n{first}\n\nFinal paragraph.\n\n{second}\nTest.")
    pair = abc.opening(raw)
    assert pair == {"abstract": "Summary.", "introduction": first + "\n\nFinal paragraph."}


def test_missing_boundary_fails_closed():
    with pytest.raises(ValueError):
        abc.opening(RawPaper("k", "", "Abstract\nSummary\n1 Introduction\nOnly one section."))


def test_arms_match_production_and_anonymize():
    co = [TechnicalDossier(k, "m", {"prompt_version": "v4_1"}) for k in ("internalKey", "otherKey")]
    sections = {d.paper_key: {"abstract": "Unique abstract.", "introduction": "An introduction.",
                              "extra": "PRIVATE"} for d in co}
    ids = ["Paper_01", "Paper_02"]
    prefix, _ = _render_v41_aspect_prefix({"cohort_ordered_dossiers": co, "anon_ids": ids}, "clarity", 2)
    _, a = abc.prompts(co, sections, "A")
    sb, b = abc.prompts(co, sections, "B")
    sc, c = abc.prompts(co, sections, "C")
    assert a.startswith(prefix) and "Unique abstract" not in a
    assert sb == sc and b.count("Unique abstract.") == c.count("An introduction.") == 2
    assert b.split("INDEPENDENT SINGLE-ASPECT")[0] == c.split("INDEPENDENT SINGLE-ASPECT")[0]
    assert abc.WRITING in c and abc.WRITING not in b
    assert "internalKey" not in b and "PRIVATE" not in c
    sections["internalKey"]["abstract"] = "https://example.com/secret"
    with pytest.raises(ValueError, match="audit"):
        abc.prompts(co, sections, "B")


def test_checkpoint_and_dry_run(tmp_path):
    cache = CheckpointStore(tmp_path / "calls.jsonl")
    encoder = SimpleNamespace(encode_ordinary=list)
    calls = []

    def complete(*args, **kwargs):
        calls.append(args)
        return SimpleNamespace(parsed={"ranking": ["Paper_02", "Paper_01"]}, raw_text="answer")

    ev = SimpleNamespace(provider="fake", model="test", complete_json=complete)
    args = (["q", "r"], "s", "u", ev, cache, encoder)
    assert abc.evaluate(*args, execute=False) == {"input_tokens": 2}
    assert not calls
    assert abc.evaluate(*args, execute=True)["ranks"] == {"q": 2, "r": 1}
    assert abc.evaluate(*args, execute=True)["output_tokens"] == 6
    assert len(calls) == 1
    abc.evaluate(["q", "r"], "s", "other", ev, cache, encoder, execute=True)
    assert len(calls) == 2

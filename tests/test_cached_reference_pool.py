"""Offline checks for cached catalog identity and package size."""
from io import BytesIO
import json
from types import SimpleNamespace

import pytest

from p_accept import cli
from p_accept.gui import api
from p_accept.gui.contracts import EvaluationRequest
from p_accept.presets import write_peer_provenance


@pytest.fixture
def cached(tmp_path):
    for name in ("a.pdf", "b.pdf"):
        (tmp_path / name).touch()
    write_peer_provenance(tmp_path, {
        "a.pdf": {"venue": "ICLR", "year": 2027},
        "b.pdf": {"venue": "iclr", "year": 2027},
        "removed.pdf": {"venue": "ACL", "year": 2025},
    })
    return tmp_path


@pytest.mark.parametrize("target", ["ACL", "ICML"])
def test_cache_recovers_source_without_changing_target(cached, target):
    args = cli.build_parser().parse_args([
        "evaluate", "--candidate", "draft.pdf", "--venue", target, "--year", "2027", "--refs-dir", str(cached),
    ])
    resolved = cli._resolve_reference_args(args)
    assert (resolved.venue, resolved.ref_venue, resolved.ref_year) == (target, "ICLR", 2027)
    assert resolved.comparison_preset["key"] == "iclr_2027"
    args.ref_year = 2025
    manual = cli._resolve_reference_args(args)
    assert (manual.ref_venue, manual.ref_year) == (target, 2025)


@pytest.mark.parametrize("extra", [{}, {"venue": "ICLR", "year": 2026}, {"venue": "ICML", "year": 2027}])
def test_incomplete_or_mixed_cache_keeps_manual_selection(cached, extra):
    write_peer_provenance(cached, {"a.pdf": {"venue": "ICLR", "year": 2027}, "b.pdf": extra})
    args = cli._resolve_reference_args(SimpleNamespace(venue="ACL", year=2027, refs_dir=cached))
    assert (args.ref_venue, args.ref_year, args.comparison_preset) == ("ACL", None, None)


def test_gui_registered_cache_preview_and_evaluation_agree(cached):
    records = {"f_refs": {"role": "refs_dir", "path": cached}, "f_candidate": {"path": cached / "draft.pdf"}}
    ctx = SimpleNamespace(files=SimpleNamespace(get_record=records.__getitem__),
                          catalog=SimpleNamespace(search_peers=lambda _, **kwargs: kwargs))
    request = json.dumps({"candidate_id": "f_candidate", "venue": "ACL", "year": 2027, "refs_id": "f_refs"}).encode()
    def handler():
        return SimpleNamespace(headers={"Content-Length": len(request)}, rfile=BytesIO(request),
                               send_json=lambda _, data: previews.append(data))
    previews = []
    api._handle_peers_search(handler(), ctx)
    req = EvaluationRequest.from_dict(api._read_peer_request(handler(), ctx))
    assert (req.ref_venue, req.ref_year) == (previews[0]["ref_venue"], previews[0]["ref_year"]) == ("ICLR", 2027)


def test_catalog_size_check_includes_indexes_before_replacing_files(tmp_path, monkeypatch):
    from scripts import build_preset_catalog as catalog

    monkeypatch.setattr(catalog, "OUTPUT", tmp_path)
    with (tmp_path / "iclr_2027.search.npz").open("wb") as index:
        index.truncate(8_000_000)
    paper = {"id": "a", "title": "One paper", "tier": "main"}
    with pytest.raises(ValueError, match="Invalid catalog size"):
        catalog.write_catalog([("ICLR", "iclr", 2027, "AI", "test", [paper])])
    assert not (tmp_path / "iclr_2027.json.gz").exists()

"""Offline controls for paired architecture validation."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

from p_accept.presets import read_peer_provenance, write_peer_provenance
from p_accept.protocol import STANDARD_MIN_K

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.arch_autoresearch import private_report
from experiments.arch_autoresearch.pools import split_pool
from experiments.arch_autoresearch.validation import (
    analyze,
    compare_revisions,
    main,
    paired_summary,
)


def _report(pool: str, probability: float, overall: float = 0.5, *, version: int = 0) -> dict:
    return {
        "venue": "ISCA",
        "year": 2027,
        "candidate": "private-draft.pdf",
        "candidate_sha256": hashlib.sha256(f"manuscript {version}".encode()).hexdigest(),
        "dossier": {"key_strengths": ["private review"]},
        "protocol_audit": {
            "compliant": True,
            "offline_isolated": True,
            "blinding_audit_passed": True,
            "ref_year": 2026,
            "pipeline": "v2.5",
            "vision": True,
            "permutations": 3,
            "k_refs": STANDARD_MIN_K,
            "references": [
                {"sha256_short": f"{pool}{i:011x}", "title": f"private paper {pool} {i}"}
                for i in range(STANDARD_MIN_K)
            ],
        },
        "ranking": {"model": "scripted", "dim_percentiles": {"overall": overall}},
        "calibration": {"p_accept": probability},
    }


def test_split_is_reproducible_and_preserves_only_local_provenance(tmp_path) -> None:
    source = tmp_path / "refs"
    source.mkdir()
    metadata = {}
    for i in range(2 * STANDARD_MIN_K):
        paper = source / f"ref-{i}.pdf"
        paper.write_bytes(f"synthetic paper {i}".encode())
        metadata[paper.name] = {"title": f"Paper {i}", "tier": "main"}
    write_peer_provenance(source, metadata)
    (source / "renamed.pdf").write_bytes((source / "ref-0.pdf").read_bytes())

    sets = []
    for run in ("one", "two"):
        output = tmp_path / run
        main(["split", str(source), str(output), "--seed", "7"])
        for name in ("development", "heldout"):
            folder = output / name
            peers = list(folder.glob("*.pdf"))
            assert len(peers) == STANDARD_MIN_K and all(p.is_symlink() for p in peers)
            assert read_peer_provenance(folder) == {p.name: metadata[p.name] for p in peers}
            sets.append({p.read_bytes() for p in peers})
    assert sets[:2] == sets[2:]
    assert sets[0].isdisjoint(sets[1])
    with pytest.raises(FileExistsError):
        split_pool(source, output)


def test_split_rejects_reencoded_duplicate_without_partial_output(tmp_path) -> None:
    for i in range(2 * STANDARD_MIN_K):
        (tmp_path / f"{i}.pdf").write_bytes(str(i).encode())
    write_peer_provenance(tmp_path, {"0.pdf": {"doi": "10.1/foo"}, "1.pdf": {"doi": "10.1/foo"}})
    dest = tmp_path / "split"
    with pytest.raises(ValueError, match="distinct"):
        split_pool(tmp_path, dest)
    assert not dest.exists()


def test_selection_uses_only_development_and_keeps_regressions() -> None:
    calls = []

    def development(i):
        calls.append(("dev", i))
        return _report("a", [0.8, 0.6, 0.6, 0.3][i], version=i)

    def heldout(i):
        calls.append(("heldout", i))
        return _report("b", {0: 0.4, 2: 0.5}[i], version=i)

    result = compare_revisions(range(4), development, heldout)
    assert calls == [("dev", 0), ("dev", 1), ("dev", 2), ("dev", 3), ("heldout", 0), ("heldout", 2)]
    assert result["selected_iteration"] == 3
    assert result["development_delta"]["p_accept"] == pytest.approx(-0.2)
    assert result["heldout_delta"]["p_accept"] == pytest.approx(0.1)


def test_pairing_follows_candidate_bytes_across_renames_and_rejects_swaps() -> None:
    dev = [_report("a", p, version=i) for i, p in enumerate((0.4, 0.6))]
    held = [_report("b", p, version=i) for i, p in enumerate((0.625, 0.375))]
    for i, report in enumerate(held):
        report["candidate"] = f"renamed-{i}.pdf"
        report["candidate_title"] = f"private title {i}"
    result = compare_revisions(range(2), dev.__getitem__, held.__getitem__)
    assert result["heldout_delta"]["p_accept"] == -0.25
    for report in dev:
        assert report["candidate_sha256"] not in json.dumps(result)

    with pytest.raises(ValueError, match="mismatch.*iteration 1") as exc:
        compare_revisions(range(2), dev.__getitem__, held[::-1].__getitem__)
    assert all(report["candidate_sha256"] not in str(exc.value) for report in dev)

    # A reused baseline can have the right path and title but the wrong bytes.
    held[1]["candidate"] = dev[1]["candidate"]
    held[1]["candidate_title"] = dev[1]["candidate_title"] = "Same title"
    held[1]["candidate_sha256"] = held[0]["candidate_sha256"]
    with pytest.raises(ValueError, match="mismatch.*iteration 2"):
        compare_revisions(range(2), dev.__getitem__, held.__getitem__)


@pytest.mark.parametrize("pool", ["development", "heldout"])
@pytest.mark.parametrize(
    "bad_id",
    [None, "", "a" * 12, "z" * 64, 123],
    ids=["missing", "empty", "truncated", "nonhex", "number"],
)
def test_missing_or_malformed_candidate_identity_is_explicit(pool, bad_id) -> None:
    rows = [{"development": _report("a", p), "heldout": _report("b", p)} for p in (0.4, 0.6)]
    report = rows[1][pool]
    if bad_id is None:
        del report["candidate_sha256"]
    else:
        report["candidate_sha256"] = bad_id
    with pytest.raises(ValueError, match=f"candidate_sha256.*{pool}.*iteration 2"):
        compare_revisions(rows, lambda row: row["development"], lambda row: row["heldout"])


def _private_args(source, output) -> list[str]:
    return ["--candidate", str(source), "--refs-dir", "peers", "--venue", "ISCA", "--out", str(output)]


@pytest.mark.parametrize("suffix", [".pdf", ".md"])
def test_private_report_hashes_the_evaluated_copy_only(tmp_path, monkeypatch, capsys, suffix) -> None:
    source = tmp_path / f"private-version{suffix}"
    data = b"synthetic\r\noriginal bytes\n"
    source.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    output = tmp_path / "reports" / "dev.json"
    staged = []

    def evaluate(args):
        assert digest not in str(vars(args)) and source.name not in str(vars(args))
        staged.append(Path(args.candidate))
        source.write_bytes(b"edited during evaluation")
        assert staged[0].read_bytes() == data
        report = _report("a", 0.4)
        del report["candidate_sha256"]
        Path(args.out).write_text(json.dumps(report), encoding="utf-8")
        print("private review")
        return 0

    monkeypatch.setattr("p_accept.cli.cmd_evaluate", evaluate)
    assert private_report.main(_private_args(source, output)) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["candidate_sha256"] == digest
    assert not staged[0].exists()
    if os.name == "posix":
        assert output.stat().st_mode & 0o077 == 0
    captured = capsys.readouterr()
    assert "private review" not in captured.out and digest not in captured.out + captured.err


def test_pending_evaluation_does_not_bind_a_stale_report(tmp_path, monkeypatch, capsys) -> None:
    draft = tmp_path / "draft.pdf"
    draft.write_bytes(b"new manuscript")
    output = tmp_path / "private.json"
    output.write_text("previous report", encoding="utf-8")

    def pending(args):
        assert Path(args.subagent_dir).parent == output.parent
        print("pending tasks")
        return 3

    monkeypatch.setattr("p_accept.cli.cmd_evaluate", pending)
    assert private_report.main(_private_args(draft, output)) == 3
    assert "pending tasks" in capsys.readouterr().err
    assert output.read_text(encoding="utf-8") == "previous report"


@pytest.mark.parametrize("overlap", ["sha256_short", "title", "source_url"])
def test_overlap_with_any_development_stage_is_rejected(overlap) -> None:
    dev = [_report("a", p) for p in (0.4, 0.3, 0.5)]
    heldout = _report("b", 0.4)
    peer = heldout["protocol_audit"]["references"][0]
    peer["source_url"] = "https://arxiv.org/pdf/2101.99999v2"
    # Even a Stage 2 peer seen only on the discarded revision must stay out of the holdout.
    same = {"sha256_short": "f" * 12}
    same[overlap] = "https://arxiv.org/abs/2101.99999v1" if overlap == "source_url" else peer[overlap]
    dev[1]["oral_comparison"] = {"status": "scored", "references": [same]}
    with pytest.raises(ValueError, match="overlap"):
        compare_revisions(dev, lambda r: r, lambda _: heldout)


def test_rejects_protocol_or_comparison_drift() -> None:
    first, second = _report("a", 0.4), _report("a", 0.5)
    second["protocol_audit"]["compliant"] = False
    with pytest.raises(ValueError, match="standard"):
        compare_revisions([first, second], lambda r: r)
    with pytest.raises(ValueError, match="fixed peers"):
        compare_revisions([first, _report("b", 0.5)], lambda r: r)
    different_model = _report("b", 0.6)
    different_model["ranking"]["model"] = "other"
    with pytest.raises(ValueError, match="settings"):
        compare_revisions([first, first], lambda r: r, lambda _: different_model)


def test_offline_plan_and_batch_summary(tmp_path, capsys) -> None:
    def save(name, data):
        (tmp_path / name).write_text(json.dumps(data), encoding="utf-8")
        return name

    baseline = {"development": save("a1", _report("a", 0.4)), "heldout": "b1"}
    revision = {"development": save("a2", _report("a", 0.6, version=1)), "heldout": "b2"}
    discarded = {"development": save("a3", _report("a", 0.45))}
    manifest = tmp_path / save("study.json", {"x": [baseline, revision, discarded]})
    main(["compare", str(manifest), "--plan"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["manuscripts"]["x"]["selected_iteration"] == 2
    assert "heldout_delta" not in plan["manuscripts"]["x"]

    save("b1", _report("b", 0.5, 0.4))
    save("b2", _report("b", 0.4, 0.6, version=1))
    main(["compare", str(manifest)])
    output = capsys.readouterr().out
    assert "private" not in output and str(tmp_path) not in output
    assert "candidate_sha256" not in output
    for i in (0, 1):
        digest = _report("a", 0.4, version=i)["candidate_sha256"]
        assert digest not in output and digest not in json.dumps(plan)
    result = json.loads(output)
    assert result["paired_changes"]["development_delta"]["p_accept"]["improved"] == 1
    heldout = result["paired_changes"]["heldout_delta"]
    assert heldout["p_accept"]["regressed"] == 1
    assert heldout["overall"]["mean"] == pytest.approx(0.2)
    assert heldout["overall"]["mean_ci95"] is None

    baseline["heldout"], revision["heldout"] = revision["heldout"], baseline["heldout"]
    save("study.json", {"x": [baseline, revision, discarded]})
    with pytest.raises(SystemExit) as exc:
        main(["compare", str(manifest)])
    error = capsys.readouterr()
    assert exc.value.code == 2 and not error.out
    assert "Manuscript x" in error.err and "mismatch" in error.err


def test_paired_summary_resamples_manuscripts() -> None:
    deltas = [0.2, -0.05, 0]
    summary = paired_summary(deltas)
    assert summary == paired_summary(deltas)
    assert summary["mean"] == pytest.approx(0.05)
    assert summary["median"] == 0
    assert summary["improved"] == summary["regressed"] == summary["unchanged"] == 1
    assert summary["mean_ci95"] == pytest.approx([-0.05, 0.2])


def test_batch_weights_each_manuscript_once(tmp_path) -> None:
    cases = {}
    for case_id, scores in (("first", [0.2, 0.4]), ("second", [0.5, 0.45, 0.6, 0.55])):
        revisions = []
        for i, score in enumerate(scores):
            path = tmp_path / f"{case_id}-{i}.json"
            path.write_text(json.dumps(_report("a", score, version=i)), encoding="utf-8")
            revisions.append({"development": path.name})
        cases[case_id] = revisions
    manifest = tmp_path / "batch.json"
    manifest.write_text(json.dumps(cases), encoding="utf-8")

    plan = analyze(manifest, plan=True)
    assert plan["n_manuscripts"] == 2
    assert plan["manuscripts"]["first"]["selected_iteration"] == 2
    assert plan["manuscripts"]["second"]["selected_iteration"] == 3
    with pytest.raises(ValueError, match="first.*heldout"):
        analyze(manifest)
    for case_id, revisions in cases.items():
        best = plan["manuscripts"][case_id]["selected_iteration"]
        for i in (1, best):
            path = tmp_path / f"{case_id}-heldout-{i}.json"
            path.write_text(json.dumps(_report("b", 0.1 * i, version=i - 1)), encoding="utf-8")
            revisions[i - 1]["heldout"] = path.name
    manifest.write_text(json.dumps(cases), encoding="utf-8")
    results = analyze(manifest)["paired_changes"]
    assert results["development_delta"]["p_accept"]["mean"] == pytest.approx(0.15)
    assert results["heldout_delta"]["p_accept"]["mean"] == pytest.approx(0.15)


def test_report_contract_with_bundled_architecture_example() -> None:
    report = json.loads(
        (ROOT / "examples" / "example_report_RPU_vs_ISCA2025.json").read_text(encoding="utf-8")
    )
    # Older reports still work for selection. A comparison must fail before
    # requesting held-out scores if either selected development identity is absent.
    legacy = dict(report)
    legacy.pop("candidate_sha256", None)
    plan = compare_revisions([legacy, legacy], lambda r: r)
    assert plan["development_delta"] == {"p_accept": 0.0, "overall": 0.0}
    current = {**legacy, "candidate_sha256": "a" * 64}
    with pytest.raises(ValueError, match="Missing candidate_sha256.*development.*iteration 2"):
        compare_revisions([current, legacy], lambda r: r, lambda _: pytest.fail("read held-out data"))

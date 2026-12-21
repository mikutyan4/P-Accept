"""Tests for runtime evaluators (Metered, SanitizedCodex, WaveBroker) and S14 manuscript pipeline."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from p_accept.evaluators.base import BaseOfflineEvaluator, CheckpointStore, EvalResponse
from p_accept.evaluators.subagent import HostSubagentOfflineEvaluator

from cbe.contracts import ContractError, IsolationViolationError, RenderTicket, WriterTicket
from cbe.enums import TicketKind
from cbe.manuscript.pipeline import (
    AuditHooks,
    ManuscriptBuildSpec,
    _emit_claim_audit,
    _CompileAuditContext,
    build_manuscript_and_audits,
    verify_pdf_and_tex_freshness,
)
from cbe.runtime.evaluators import (
    AuthExpiredError,
    MeteredConfig,
    MeteredEvaluator,
    SanitizedCodexConfig,
    SanitizedCodexEvaluator,
    WaveBroker,
    _is_auth_failure,
    build_runtime_evaluator,
)
from cbe.runtime.journal import OperationJournal


class _CountingEvaluator(BaseOfflineEvaluator):
    provider = "stub"
    model = "stub-model"
    supports_vision = True

    def __init__(self, prompt_tokens: int = 120, completion_tokens: int = 45) -> None:
        self.call_count = 0
        self._prompt_tokens = prompt_tokens
        self._completion_tokens = completion_tokens

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        schema_hint: dict[str, Any] | None = None,
        image_paths: list[str | Path] | None = None,
        retries: int = 3,
    ) -> EvalResponse:
        self.call_count += 1
        return EvalResponse(
            model=self.model,
            provider=self.provider,
            raw_text='{"ok": true, "answer": 42}',
            parsed={"ok": True, "answer": 42},
            prompt_tokens=self._prompt_tokens,
            completion_tokens=self._completion_tokens,
            latency_s=0.1,
            offline_verified=True,
        )


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def test_metered_evaluator_memoizes_and_tracks_tokens(tmp_path: Path) -> None:
    inner = _CountingEvaluator(prompt_tokens=100, completion_tokens=25)
    with OperationJournal(tmp_path / "run_meter") as journal:
        metered = MeteredEvaluator(inner, journal, MeteredConfig(domain=1, stage="stage_a"))
        first = metered.complete_json("sys", "user prompt")
        second = metered.complete_json("sys", "user prompt")
        assert inner.call_count == 1
        assert first.parsed == {"ok": True, "answer": 42}
        assert second.parsed == {"ok": True, "answer": 42}
        assert first.metadata["cache_hit"] is False
        assert second.metadata["cache_hit"] is True
        assert metered.calls == 1
        assert metered.cache_hits == 1
        assert metered.input_tokens == 100
        assert metered.output_tokens == 25
        assert metered.unmetered_calls == 0


def test_metered_evaluator_estimates_zero_token_cli_calls(tmp_path: Path) -> None:
    inner = _CountingEvaluator(prompt_tokens=0, completion_tokens=0)
    sys_prompt = "S" * 40
    user_prompt = "U" * 80
    expected_input_est = max(1, (len(sys_prompt) + len(user_prompt)) // 4)
    with OperationJournal(tmp_path / "run_cli_est") as journal:
        metered = MeteredEvaluator(
            inner,
            journal,
            MeteredConfig(domain=2, stage="stage_c", require_metered_execution=True),
        )
        resp = metered.complete_json(sys_prompt, user_prompt)
        assert metered.unmetered_calls == 1
        assert metered.input_tokens == expected_input_est
        assert resp.prompt_tokens == expected_input_est
        assert resp.metadata["unmetered_estimated"] is True
        assert metered.output_tokens >= 1


def test_metered_evaluator_proxies_host_subagent_attrs(tmp_path: Path) -> None:
    host = HostSubagentOfflineEvaluator(model="host-test")
    with OperationJournal(tmp_path / "run_proxy") as journal:
        wrapped = MeteredEvaluator(host, journal, MeteredConfig(domain=1, stage="stage_a"))
        assert wrapped.is_host_subagent is True
        wrapped.queue_task(
            cache_key="k1",
            stage="stage_a",
            result_field="parsed",
            system_prompt="sys",
            user_prompt="usr",
        )
        assert len(wrapped.pending_tasks) == 1
        consumed = wrapped.consume_pending_tasks()
        assert len(consumed) == 1
        assert wrapped.pending_tasks == []


def test_sanitized_codex_evaluator_builds_ephemeral_home_and_copies_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    auth_src = tmp_path / "auth.json"
    auth_src.write_text('{"token": "rot-v1"}', encoding="utf-8")
    captured: list[dict[str, Any]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        codex_home = Path(kwargs["env"]["CODEX_HOME"])
        cfg_text = (codex_home / "config.toml").read_text(encoding="utf-8")
        auth_text = (codex_home / "auth.json").read_text(encoding="utf-8")
        captured.append({"cmd": cmd, "cfg": cfg_text, "auth": auth_text, "shell": kwargs["shell"], "close_fds": kwargs["close_fds"]})
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_text('{"verdict": "ok"}', encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    cfg = SanitizedCodexConfig(
        model="gpt-5-codex",
        base_url="https://proxy.example.invalid/v1",
        wire_api="responses",
        reasoning_effort="high",
        source_auth_path=auth_src,
    )
    evaluator = SanitizedCodexEvaluator(cfg)
    resp1 = evaluator.complete_json("sys", "user 1", retries=1)
    assert resp1.parsed == {"verdict": "ok"}
    auth_src.write_text('{"token": "rot-v2"}', encoding="utf-8")
    evaluator.complete_json("sys", "user 2", retries=1)

    assert len(captured) == 2
    assert '"token": "rot-v1"' in captured[0]["auth"]
    assert '"token": "rot-v2"' in captured[1]["auth"]
    for item in captured:
        assert "mcp_servers" not in item["cfg"]
        assert "https://proxy.example.invalid/v1" in item["cfg"]
        assert 'wire_api = "responses"' in item["cfg"]
        assert "--disable" in item["cmd"]
        for feat in ("apps", "plugins", "shell_tool", "unified_exec", "multi_agent"):
            assert feat in item["cmd"]
        assert 'web_search="disabled"' in item["cmd"]
        assert item["shell"] is False
        assert item["close_fds"] is True


def test_sanitized_codex_evaluator_raises_auth_expired_on_401(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_run_401(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="HTTP 401 Unauthorized: token expired")

    monkeypatch.setattr(subprocess, "run", fake_run_401)
    with OperationJournal(tmp_path / "run_401") as journal:
        ev = build_runtime_evaluator(
            "codex-sanitized:gpt-5-codex",
            journal=journal,
            domain=1,
            custom_codex_config={
                "base_url": "https://proxy.example.invalid/v1",
                "wire_api": "responses",
                "reasoning_effort": "medium",
            },
        )
        with pytest.raises(AuthExpiredError, match="401"):
            ev.complete_json("sys", "usr", retries=3)


def test_wave_broker_recovers_partial_wave_from_journal_cache(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_wave"
    ckpt = CheckpointStore(run_dir / "domain1.jsonl")
    wave_dir = (run_dir / "waves" / "d1_proposal_duel").resolve()
    tasks = [
        {
            "cache_key": f"duel_{idx}",
            "stage": "proposal_duel",
            "result_field": "parsed",
            "system_prompt": "judge",
            "user_prompt": f"pair {idx}",
            "max_tokens": 512,
            "record_template": {},
        }
        for idx in range(1, 5)
    ]
    executed: list[str] = []
    should_crash = {"active": True}

    def flaky_worker(task: dict[str, Any]) -> dict[str, Any]:
        key = str(task["cache_key"])
        executed.append(key)
        if should_crash["active"] and key == "duel_3":
            raise RuntimeError("simulated worker crash on task 3/4")
        return {"winner": "A", "reason": f"ok {key}"}

    broker = WaveBroker()
    with OperationJournal(run_dir) as journal:
        with pytest.raises(RuntimeError, match="task 3/4"):
            broker.execute_wave(tasks, domain=1, checkpoint=ckpt, worker_fn=flaky_worker, journal=journal, wave_dir=wave_dir)
        assert executed == ["duel_1", "duel_2", "duel_3"]

        should_crash["active"] = False
        executed.clear()
        newly_run = broker.execute_wave(
            tasks, domain=1, checkpoint=ckpt, worker_fn=flaky_worker, journal=journal, wave_dir=wave_dir
        )
        assert newly_run == 2
        assert executed == ["duel_3", "duel_4"]

    reloaded = CheckpointStore(ckpt.path)
    for idx in range(1, 5):
        entry = reloaded.get(f"duel_{idx}")
        assert entry is not None
        assert entry["parsed"]["winner"] == "A"


def _make_fake_compile_fn(pdf_bytes: bytes = b"%PDF-1.4\nfake\n") -> Any:
    def _compile(tex_path: Path, out_dir: Path) -> subprocess.CompletedProcess[str]:
        (out_dir / f"{tex_path.stem}.pdf").write_bytes(pdf_bytes)
        return subprocess.CompletedProcess(["latexmk", str(tex_path)], 0, stdout="ok", stderr="")

    return _compile


def _make_passing_forensics_fn() -> Any:
    def _forensics(_ms_dir: Path, _pdf_path: Path) -> dict[str, Any]:
        return {"verdict": "PASS", "scanner": "test_anti_autoresearch", "findings": []}

    return _forensics


def _make_valid_spec(run_dir: Path, **overrides: Any) -> ManuscriptBuildSpec:
    art_path = run_dir / "artifacts" / "metrics.json"
    art_path.parent.mkdir(parents=True, exist_ok=True)
    art_bytes = b'{"delta": 0.12}\n'
    art_path.write_bytes(art_bytes)
    fig_path = run_dir / "figures" / "fig1.pdf"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig_path.write_bytes(b"%PDF-1.4 figure\n")
    contract_sha = "a" * 64
    defaults: dict[str, Any] = {
        "run_dir": run_dir,
        "cluster_id": "cluster_alpha",
        "research_contract_sha256": contract_sha,
        "claims": [
            {
                "id": "claim_1",
                "source": "metrics",
                "expected_sha256": _sha256_bytes(art_bytes),
                "statement": "Improves target metric by 0.12.",
            }
        ],
        "artifacts": {"metrics": art_path},
        "bib_entries": [{"cite_key": "smith2025test", "title": "Test Paper", "venue": "ICLR", "year": 2025}],
        "figure_specs": [{"id": "fig_main", "path": fig_path, "caption": "Main result."}],
    }
    defaults.update(overrides)
    return ManuscriptBuildSpec(**defaults)


def test_manuscript_pipeline_full_build_and_freshness_guard(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_ms"
    spec = _make_valid_spec(
        run_dir,
        writer_tickets=(
            WriterTicket(TicketKind.CLARITY_ONLY, "claim_1", "Section 2", "Clarify metric definition."),
        ),
        render_tickets=(
            RenderTicket("claim_1", "fig_main", "small axis labels", "Increase font size to 10pt."),
        ),
    )
    hooks = AuditHooks(compile_fn=_make_fake_compile_fn(), forensics_fn=_make_passing_forensics_fn())
    built = build_manuscript_and_audits(spec, hooks)
    assert built.pdf_path.is_file()
    assert len(built.audit_receipt_digests) == 4
    tex_text = built.tex_path.read_text(encoding="utf-8")
    assert r"\includegraphics[width=0.9\linewidth]{../figures/fig1.pdf}" in tex_text

    audits_dir = run_dir / "audits"
    proof_doc = json.loads((audits_dir / "PROOF_AUDIT.json").read_text(encoding="utf-8"))
    assert proof_doc["verdict"] == "NOT_APPLICABLE"
    assert proof_doc["notes"]

    verify_pdf_and_tex_freshness(
        built.tex_path.parent,
        built.pdf_path,
        built.tex_tree_sha256,
        built.manuscript_pdf_sha256,
        audits_dir,
        spec.research_contract_sha256,
    )

    built.tex_path.write_text(built.tex_path.read_text(encoding="utf-8") + "\n% post-compile edit\n", encoding="utf-8")
    with pytest.raises(ContractError, match="Stale manuscript source tree"):
        verify_pdf_and_tex_freshness(
            built.tex_path.parent,
            built.pdf_path,
            built.tex_tree_sha256,
            built.manuscript_pdf_sha256,
            audits_dir,
            spec.research_contract_sha256,
        )


def test_manuscript_pipeline_blocks_banned_ticket_tokens(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_leak"
    spec = _make_valid_spec(
        run_dir,
        writer_tickets=(
            WriterTicket(TicketKind.CLARITY_ONLY, "claim_1", "Section 2", "Improve p_accept above 0.8."),
        ),
    )
    with pytest.raises(IsolationViolationError, match="firewall"):
        build_manuscript_and_audits(
            spec,
            AuditHooks(compile_fn=_make_fake_compile_fn(), forensics_fn=_make_passing_forensics_fn()),
        )

    render_leak_spec = _make_valid_spec(
        tmp_path / "run_render_leak",
        render_tickets=(
            RenderTicket("claim_1", "fig_main", "low borda percentile", "Fix plot fonts."),
        ),
    )
    with pytest.raises(IsolationViolationError, match="RenderTicket firewall"):
        build_manuscript_and_audits(
            render_leak_spec,
            AuditHooks(compile_fn=_make_fake_compile_fn(), forensics_fn=_make_passing_forensics_fn()),
        )


def test_manuscript_pipeline_fails_closed_on_non_pass_forensics(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_forensics_fail"
    spec = _make_valid_spec(run_dir)

    def failing_forensics(_ms_dir: Path, _pdf_path: Path) -> dict[str, Any]:
        return {"verdict": "FAIL", "findings": ["suspected_number_drift"]}

    with pytest.raises(ContractError, match="INTEGRITY_FORENSICS"):
        build_manuscript_and_audits(
            spec,
            AuditHooks(compile_fn=_make_fake_compile_fn(), forensics_fn=failing_forensics),
        )


def test_manuscript_pipeline_requires_explicit_forensics_and_blocks_theory_na(tmp_path: Path) -> None:
    spec = _make_valid_spec(tmp_path / "run_no_forensics")
    with pytest.raises(ContractError, match="Anti-Autoresearch"):
        build_manuscript_and_audits(spec, AuditHooks(compile_fn=_make_fake_compile_fn()))

    theory_spec = _make_valid_spec(tmp_path / "run_theory_na", is_theory_cluster=True)

    def na_proof_verifier(_ms_dir: Path, _pdf_path: Path) -> dict[str, Any]:
        return {"verdict": "NOT_APPLICABLE", "notes": "skipped"}

    with pytest.raises(ContractError, match="NOT_APPLICABLE"):
        build_manuscript_and_audits(
            theory_spec,
            AuditHooks(
                compile_fn=_make_fake_compile_fn(),
                forensics_fn=_make_passing_forensics_fn(),
                proof_verifier_fn=na_proof_verifier,
            ),
        )


def test_manuscript_figure_safety_freshness_bib_and_exact_claim_id(tmp_path: Path) -> None:
    bad_fig_dir = tmp_path / "run_bad_fig"
    bad_fig = bad_fig_dir / "figures" / "fig{1}.pdf"
    bad_fig.parent.mkdir(parents=True, exist_ok=True)
    bad_fig.write_bytes(b"%PDF-1.4\n")
    bad_spec = _make_valid_spec(
        bad_fig_dir,
        figure_specs=[{"id": "fig{bad}", "path": bad_fig, "caption": "Unsafe"}],
    )
    with pytest.raises(ContractError, match="Unsafe character"):
        build_manuscript_and_audits(
            bad_spec,
            AuditHooks(compile_fn=_make_fake_compile_fn(), forensics_fn=_make_passing_forensics_fn()),
        )

    run_dir = tmp_path / "run_manifest_check"
    spec = _make_valid_spec(
        run_dir,
        bib_entries=[{"cite_key": "doe2025", "title": "Doe", "venue": "ICML", "year": "2025_pre"}],
        figure_specs=[{"id": "fig:main 1", "path": run_dir / "figures" / "fig1.pdf", "caption": "Cap"}],
    )
    built = build_manuscript_and_audits(
        spec,
        AuditHooks(compile_fn=_make_fake_compile_fn(), forensics_fn=_make_passing_forensics_fn()),
    )
    bib_text = (built.tex_path.parent / "references.bib").read_text(encoding="utf-8")
    assert r"2025\_pre" in bib_text
    assert r"\label{fig:main_1}" in built.tex_path.read_text(encoding="utf-8")

    (run_dir / "figures" / "fig1.pdf").write_bytes(b"%PDF-1.4 tampered\n")
    with pytest.raises(ContractError, match="Stale figure artifact"):
        verify_pdf_and_tex_freshness(
            built.tex_path.parent,
            built.pdf_path,
            built.tex_tree_sha256,
            built.manuscript_pdf_sha256,
            run_dir / "audits",
            spec.research_contract_sha256,
        )

    audits_dir = run_dir / "audits_exact"
    audits_dir.mkdir(parents=True, exist_ok=True)
    ctx = _CompileAuditContext(
        spec=spec,
        manuscript_dir=built.tex_path.parent,
        tex_path=built.tex_path,
        latex_text=r"\paragraph{claim\_10} only ten",
        binding={"bound_claims": [{"claim_id": "claim_1"}], "binding_digest": "b" * 64},
        catalog={},
    )
    _emit_claim_audit(audits_dir, ctx, "c" * 64)
    claim_audit = json.loads((audits_dir / "PAPER_CLAIM_AUDIT.json").read_text(encoding="utf-8"))
    assert claim_audit["verdict"] == "FAIL"
    assert claim_audit["missing_claims"] == ["claim_1"]


def test_evaluators_cache_keys_validation_codex_rc_and_auth_regex(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inner = _CountingEvaluator(prompt_tokens=0, completion_tokens=0)
    inner.cache_options = ("opt-a",)
    img = tmp_path / "img.png"
    img.write_bytes(b"fake-png")
    with OperationJournal(tmp_path / "run_eval_fixes") as journal:
        metered = MeteredEvaluator(inner, journal, MeteredConfig(domain=1, stage="stage_a"))
        resp_a = metered.complete_json("sys", "usr", image_paths=[img])
        assert resp_a.prompt_tokens > max(1, len("sysusr") // 4)
        inner.cache_options = ("opt-b",)
        metered.complete_json("sys", "usr", image_paths=[img])
        assert inner.call_count == 2

        ckpt = CheckpointStore(tmp_path / "wave.jsonl")
        broker = WaveBroker()
        wave_dir = (tmp_path / "waves").resolve()
        bad_task = [
            {
                "cache_key": "d_bad",
                "stage": "proposal_duel",
                "result_field": "parsed",
                "system_prompt": "j",
                "user_prompt": "p",
                "max_tokens": 256,
                "record_template": {},
            }
        ]
        with pytest.raises(ContractError, match="failed schema validation"):
            broker.execute_wave(
                bad_task,
                domain=1,
                checkpoint=ckpt,
                worker_fn=lambda _t: {"winner": "INVALID"},
                journal=journal,
                wave_dir=wave_dir,
            )
        calls: list[str] = []

        def good_worker(task: Mapping[str, Any]) -> dict[str, Any]:
            calls.append(str(task["cache_key"]))
            return {"winner": "A", "reason": "valid"}

        assert (
            broker.execute_wave(
                bad_task,
                domain=1,
                checkpoint=ckpt,
                worker_fn=good_worker,
                journal=journal,
                wave_dir=wave_dir,
                model_spec="model-a",
            )
            == 1
        )
        assert (
            broker.execute_wave(
                bad_task,
                domain=1,
                checkpoint=ckpt,
                worker_fn=good_worker,
                journal=journal,
                wave_dir=wave_dir,
                model_spec="model-b",
            )
            == 1
        )
        assert len(calls) == 2

    assert not _is_auth_failure("latency error at row 401")
    assert _is_auth_failure("HTTP 401 error")
    assert _is_auth_failure("status code: 401")

    with pytest.raises(ContractError, match="timeout_s"):
        SanitizedCodexEvaluator(
            SanitizedCodexConfig(model="m", base_url="https://example.invalid/v1", timeout_s=0.0)
        )
    with pytest.raises(ContractError, match="source_auth_path"):
        def fake_ok(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(cmd, 0, stdout='{"ok": true}', stderr="")

        monkeypatch.setattr(subprocess, "run", fake_ok)
        missing_auth = SanitizedCodexEvaluator(
            SanitizedCodexConfig(
                model="m",
                base_url="https://example.invalid/v1",
                source_auth_path=tmp_path / "does_not_exist.json",
            )
        )
        missing_auth.complete_json("s", "u", retries=1)

    def fake_nonzero_with_json(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_text('{"ok": true}', encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 2, stdout='{"ok": true}', stderr="crash")

    monkeypatch.setattr(subprocess, "run", fake_nonzero_with_json)
    failing_ev = SanitizedCodexEvaluator(
        SanitizedCodexConfig(model="m", base_url="https://example.invalid/v1")
    )
    with pytest.raises(RuntimeError, match="codex exec failed"):
        failing_ev.complete_json("s", "u", retries=1)

---
name: cbe-research-loop
description: >-
  Run the Consensus-Breaking Experiments (CBE) outer research loop around frozen
  P-Accept v4.1/v4.1p (`search-peers`, `proposal-check`, Domain 2 `v4_1`
  Evidence-Gap Router, and single-shot sealed `p-accept evaluate`) with optional
  hard-isolated unmodified MIT ARIS execution leaves. Trigger when executing or
  resuming an anomaly-anchored, pre-registered discovery run with `cbe`.
---

# CBE Research Loop (`p-accept-cbe` + Frozen `P-Accept` `0790a18`)

Execute a pre-registered, falsification-first scientific discovery loop while preserving zero modifications to `P-Accept` (`src/p_accept/*`, `prompts/*`, calibration weights) and zero vendoring/forking of upstream MIT ARIS.

> **Runtime scope:** `cbe` provides a crash-safe, event-sourced CLI control plane (`check-compat`, `init`, `extract`, `step`, `override`, `check-drift`, `brief`, `status`, `inspect`, `export-note`, `resume`) plus verified Python API adapters (`paccept_gate`, `aris_wrapper`, `evidence_gap_router`, `sealed_evaluate`). Live GPU execution and unattended ARIS orchestration (`cbe run` / `cbe gate`) intentionally exit `2` until wired to an external sandboxed runner and pinned ARIS checkout.

## Non-Negotiable Rules

1. **Zero-Touch `P-Accept` Firewall:** Never edit `P-Accept` core code or prompts. Anchor all caches and wave exchange files to explicit **absolute paths** under `<abs_run_dir>/caches/domain1_proposal_check/`, `<abs_run_dir>/caches/domain2_evidence_router/`, and `<abs_run_dir>/caches/domain3_sealed_eval/`. Never pass `v4_1p` outputs into `p-accept calibrate`.
2. **Method Generation Gate:** Keep `method_state = "locked_pre_method"` until `S7 PERSISTENT` (with independent replication), `S8` Bits-per-Sample MDL (`M0 - M2 >= threshold` AND `M2 < M1`), and `S9` Commit-Reveal `Y_new` all pass. Only then unlock `method_state = "unlocked_verified"` in `S9_5_M2M_PREP` with a structured `M2MOperatorLock(operator_token, placebo_token, lock_sha256)` verified in rendered Prosecutor inputs before Gate 4.5 (`S10`).
3. **Orthogonal Negative Memory (OT2):** `RESOLVED` writes BOTH `ECL` (protocol confounder) and `ERL` (`H2` failed on `D1`) with matching `artifact_sha256` and embedded `gate_b_state`. `DISCONFIRMED` writes `ERL` only — never `ECL`.
4. **Hard ARIS 6-Skill Isolation:** Require `VerifiedArisCheckout` from `verify_aris_lock()` (40-hex commit + Git `HEAD`, root `LICENSE`, 3 helper scripts, SHA-256 of every allowlisted `SKILL.md`, and pinned `anti_autoresearch` for `integrity-forensics`). Default allowlist ONLY: `experiment-bridge`, `result-to-claim`, `paper-compile`, `paper-claim-audit`, `citation-audit`, `integrity-forensics`. NEVER mount `research-pipeline`, `paper-writing`, `paper-write`, `paper-figure`, `idea-discovery*`, `research-refine*`, or `auto-review-loop*`. `bestpaper-writing` and `anti-defensive-writing` are standalone non-ARIS skills.
5. **Supervisor vs Zero-Tool LLM Split & 6 Host Capability Booleans:** Run `latexmk` (`-no-shell-escape`, clean `env`, `timeout=120`), pinned `Anti-Autoresearch`, deterministic plotting, and SHA-256 artifact-claim binding in the Supervisor. Pass single hash-verified `skill.md` + redacted `input.json` + structured `runtime_policy.json` (`auto_deploy: false`) into zero-tool `claude`/`codex` workers. Host subagents (Antigravity, Claude Code, Codex) fail closed (`rc=7`) unless **ALL 6 exact capability booleans** are attested to `require_verified_host_isolation()`:
   - `skills_mounted: False`, `shell_enabled: False`, `network_enabled: False`, `skill_dispatch_enabled: False`, `host_home_mounted: False`, `isolated_fs: True`.
   - **Three-Host Blinding Rule:** Execute every host subagent as a pure-text single-task prompt with file/shell tools disabled — never let a worker read `<abs_run_dir>/`, `tasks.json` metadata, peer mappings, or `M2MOperatorLock`.
6. **Single-Shot Sealed Evaluation — NEVER Call Raw `p-accept evaluate` Directly:** **FORBIDDEN:** running bare `p-accept evaluate ...` in shell bypasses `O_CREAT|O_EXCL` lineage locking and Science Freeze binding. Always go through `cbe.adapters.sealed_evaluate`: `claim_one_shot_evaluation(EvaluationClaimRequest(...))` (with `registry_dir` **strictly outside** `<abs_run_dir>`, e.g., `~/.cache/cbe/lineage_registry/`) + `build_sealed_evaluate_command(FinalEvaluationSpec(...))` (real vision-capable model — never `claude:*` — and configured `--main-page-limit` unless reviewed exception) + `transition_claim_status(..., "STARTED"|"COMPLETED"|"RECONCILE")` + `verify_sealed_evaluation_receipt(...)` (`status_label == "STANDARD PROTOCOL VERIFIED"`, `len(references) == 10`, finite non-bool `p_accept`).

## Host-Subagent Wave Loop (Domain 1 & Domain 2)

Whenever `cbe.adapters.paccept_gate.evaluate_gate()` (Domain 1) or `extract_router_dossier()` / `run_manuscript_c1_c2()` (Domain 2) raises `SubagentTasksPending(stage, tasks)` (exit `3`):
1. Write `exc.tasks` to an absolute wave file `<abs_run_dir>/caches/domain{1|2}_*/tasks.json` (never include parent run state).
2. Dispatch each task in `tasks.json` as an isolated, tool-free, pure-text single-task subagent prompt (Antigravity / Claude Code / Codex) and collect exact JSON outputs into `responses.json` keyed by `cache_key`.
3. Submit into the domain-isolated checkpoint store:
   ```bash
   p-accept submit-subagent-results --tasks /abs/run/caches/domain1_proposal_check/tasks.json --responses /abs/run/caches/domain1_proposal_check/responses.json --checkpoint /abs/run/caches/domain1_proposal_check/d1.jsonl
   ```
4. Reopen `CheckpointStore(path)` and re-invoke the exact same Python call until it completes without raising `SubagentTasksPending`.

## Copy-Pasteable CLI Workflow

### 0. Compatibility, Initialization & Recovery
```bash
cbe check-compat
cbe init --run-dir /abs/run --run-id my_run --mode interactive_scientist --venue ICLR --year 2026 --topic "robustness"
cbe status --run-dir /abs/run --json
cbe brief --run-dir /abs/run
cbe resume --run-dir /abs/run
```
Repeat `cbe init` on an existing run directory is rejected (`exit 2`). `cbe resume` replays all unapplied `events.jsonl` entries (including pre-snapshot recovery from `RUN_INITIALIZED`).

### 1. Discovery & Gate 1.5 (`S1`–`S4`)
```bash
cbe extract --topic "robustness" --venue ICLR --cutoff-year 2025 --top 5 --run-dir /abs/run
cbe step --run-dir /abs/run --event CLUSTER_SELECTED --payload-json '{"cluster_id": "CL-1"}'
cbe step --run-dir /abs/run --event LEDGER_READY
```
- `cbe extract --run-dir` requires `S0_INIT` or `S1_EXTRACT` (`rc=2` otherwise). To re-extract from `S2_PORTFOLIO_SELECT`, first emit `cbe step --run-dir /abs/run --event QUEUE_EMPTY`.
- Call `cbe.adapters.paccept_gate.evaluate_gate(GateCallInput(...), store=RunStore(...))` for automated Gate 1.5 (`mode="cbe_gate"`, `method_state="locked_pre_method"`). Convert the native record via `native_gate15_to_event(record)` (reading nested `value_bracket.upside_required` and `gate_checks.null_diagnostic_passed_gate15`).
- Feed via `cbe step --run-dir /abs/run --event GATE_1_5_RESULT --payload-file /abs/run/gate15_event.json`.
- **PI Breakpoint α (`H1` — auto-pauses exit `10` in `interactive_scientist`):** Legal verbs: `proceed`, `archive`, `switch_cluster`:
```bash
cbe override --run-dir /abs/run --checkpoint H1 --action proceed --reason "Approved registered probe" --signed-by pi
```

### 2. Flight-Check, Observe, Compress, `Y_new`, `S9_5_M2M_PREP`, Gate 4.5 & `S11A` (`S5`–`S11A`)
- Drive transitions via `cbe step --run-dir /abs/run --event <EVENT> --payload-json '<JSON>'`:
  - `PROBE_SPEC_LOCKED` → `FLIGHT_OK` (or `ENV_ABORT`) → `OBSERVATION_RECORDED` (`{"gate_b_state": "PERSISTENT", "replication_passed": true}`) → `COMPRESS_VERIFIED` → `Y_NEW_VERIFIED` (`{"track_a_subset_ok": true}`) → `M2M_OPERATOR_LOCKED` (`{"m2m_lock_sha256": "<64hex>"}`, or `M2M_DIAGNOSTIC_ONLY`) → `GATE_4_5_RESULT` (from `native_gate45_to_event(record)`).
- **PI Breakpoint β (`H2` — auto-pauses exit `10` in `interactive_scientist` and `shadow_autonomous`):** Legal verbs: `scale_up`, `scale_up_diagnostic_matrix`, `stop_as_diagnostic_note`, `archive`, `switch_cluster`.
- Export a zero-GPU `S11A_DIAG_NOTE` diagnostic note (rejects operator/`T_*`/proposed-module leaks, mismatched `--gate-b`, and OT2 `DISCONFIRMED` in `ECL`), then explicitly exit `S11A`:
```bash
cbe export-note --run-dir /abs/run --cluster CL-1 --gate-b RESOLVED --summary "Confounder isolated at pilot scale" --out /abs/run/diagnostic_note.md
cbe step --run-dir /abs/run --event DIAG_NOTE_EXPORTED_STOP   # -> T_DIAGNOSTIC_NOTE (or DIAG_NOTE_CONTINUE -> S2_PORTFOLIO_SELECT)
```

### 3. Contract Lock, Drift Check, Audits, Router & Sealed Eval (`S12`–`S17`)
- **Python APIs (`cbe.contracts`, `cbe.manuscript.catalog`, `cbe.adapters.sealed_evaluate`):**
  - `build_research_contract(ContractBuildRequest(cluster_id, contract_revision, Epoch15Payload(...), Epoch45Payload(...), Epoch48Payload(...)))`
  - `write_contract_lock(contract, contract_dir) -> str` (archives prior lock to `research_contract.prev.<old_sha8>.json` before replacing)
  - `emit_proof_audit_receipt(ProofAuditReceiptSpec(audits_dir, verdict="PASS"|"FAIL"|"NOT_APPLICABLE", manuscript_pdf_sha256=..., research_contract_sha256=..., notes=...)) -> Path`
  - `build_science_freeze_manifest(ScienceFreezeRequest(lineage_id, audits_dir, manuscript_pdf_sha256, portfolio_lineage_summary, research_contract_sha256, manuscript_pdf_path=..., router_cleared=True))`
  - `claim_one_shot_evaluation(EvaluationClaimRequest(lineage_id, manifest_sha256, sealed_dir, registry_dir, research_contract_sha256, manuscript_pdf_sha256, run_dir=...)) -> Path`
  - `build_sealed_evaluate_command(FinalEvaluationSpec(lineage_id, manuscript_pdf, refs_dir, venue, year, ref_year, model, model_supports_vision, checkpoint_path, out_report_md, seed=42, reasoning_effort="medium", reviewed_page_limit_exception=False))`
- **Verify contract lock before & after every ARIS stage** (pre-lock states exit `2` without mutating state; terminal states check read-only; locked `S12`–`S17` drift halts to `CONTRACT_DRIFT_HALT`, exit `4`):
```bash
cbe check-drift --run-dir /abs/run --cluster CL-1 --expected-sha <64_hex_sha256>
```
- **Complete `S12–S17` `cbe step` events & required payload keys:**
  - `CONTRACT_LOCKED`: `{"research_contract_sha256": "<64hex>"}` (`S12 -> S13`)
  - `SCALE_BOUND`: `{}` (`S13 -> S14`; clears reopen state after `rebind_only`)
  - `AUDITS_EMITTED`: `{"receipt_digests": {"PAPER_CLAIM_AUDIT.json": "...", "CITATION_AUDIT.json": "...", "INTEGRITY_FORENSICS.json": "...", "PROOF_AUDIT.json": "..."}}` (`S14 -> S15`)
  - `ROUTER_TICKETS`: `{"route": "gap_free"|"writer_ticket"|"render_ticket"|"experiment_ticket"|"reopen_gate_4_5", "overflow_blocking": false}` (`S15`)
  - `FREEZE_APPROVED`: `{"science_freeze_sha256": "<64hex>"}` (`S16 -> S17`)
  - `SEALED_EVAL_CLAIMED`: `{"claim_sha256": "<64hex>"}` (consumes `1/1` slot immediately)
  - `SEALED_EVAL_STARTED`: `{}`
  - `SEALED_EVAL_COMPLETED`: `{"receipt_sha256": "<64hex>"}` (`S17 -> T_COMPLETED_SEALED`)
- **Router / Budget Escalation (`H3`):** Legal verbs: `reopen_gate_4_5`, `stop_as_diagnostic_note`, `archive`, `extend_1_round_signed`.
- **PI Breakpoint γ / Science Freeze (`H4` — auto-pauses exit `10` in `interactive_scientist` and `shadow_autonomous`):** Legal verbs: `approve_sealed_evaluate`, `abort`.

## Exit Codes & `WAIT_HUMAN` (`10`) Protocol
`0` OK · `2` config/contract error · `3` awaiting worker · `4` contract drift halt · `5` budget/infra paused · `6` reconcile required · `7` isolation/firewall violation · `10` awaiting human PI decision.

When ANY command returns exit code **`10` (`WAIT_HUMAN`)**: stop automated execution immediately, run `cbe brief --run-dir /abs/run` to inspect `pending_checkpoint` (`H1`/`H2`/`H3`/`H4`), present the brief to the human PI, and wait for a signed `cbe override --run-dir /abs/run --checkpoint <H*> --action <verb> --reason "..." --signed-by <id>` — never blindly retry or bypass a pending checkpoint.

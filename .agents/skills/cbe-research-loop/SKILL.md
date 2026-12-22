---
name: cbe-research-loop
description: >-
  Run the Consensus-Breaking Experiments (CBE) outer research loop around frozen
  P-Accept v4.1/v4.1p (`search-peers`, `proposal-check`, Domain 2 `v4_1`
  Evidence-Gap Router, and single-shot sealed `p-accept evaluate`) with optional
  hard-isolated unmodified MIT ARIS execution leaves. Trigger when executing or
  resuming an anomaly-anchored, pre-registered discovery run with `cbe`.
---

# CBE Research Loop v1 (`p-accept-cbe` + Frozen `P-Accept v4.1`)

Execute a pre-registered, falsification-first scientific discovery loop while preserving zero modifications to `P-Accept` (`src/p_accept/*`, `prompts/*`, calibration weights) and zero vendoring/forking of upstream MIT ARIS.

> **Runtime scope:** `cbe` provides a crash-safe, event-sourced CLI control plane (`check-compat`, `init`, `extract`, `step`, `override`, `check-drift`, `brief`, `status`, `inspect`, `export-note`, `resume`), live runtime commands (`aris check|install|pin-local`, `run`, `gate`, `router`, `pause`, `inject`, `campaign`), and verified Python API adapters (`paccept_gate`, `aris_wrapper`, `evidence_gap_router`, `sealed_evaluate`). `cbe resume` performs WAL-only recovery and never starts paid execution. `cbe run` executes the **full unattended pure-CLI autonomous loop across all states `S0 -> S17 -> T_COMPLETED_SEALED` (and `S0 -> S13 -> WORKSPACE_DELIVERED`)** via `autonomous_stages.py` with zero manual `stage_handlers`: preflight OT5/model/ARIS checks at `S0_INIT`, discovery & peer extraction (`S1`–`S2`), pre-method ledger synthesis & Gate 1.5 (`S3`–`S4`), probe synthesis, sandboxed execution, Bits-per-Sample MDL & blind Commit-Reveal `Y_new` (`S5`–`S9`, executed in Supervisor-owned `python3 -I` + `sys.addaudithook` harnesses via `--executor {local,oci,ssh}`), M2M operator lock & Gate 4.5 (`S9_5`–`S10`), zero-GPU diagnostic notes (`S11A`), 3-epoch Merkle contract lock & full-scale/workspace delivery (`S12`–`S13`), manuscript build/audits & Domain 2 Evidence-Gap Router (`S14`–`S15`), Science Freeze (`S16`), and single-shot sealed evaluation (`S17`). Explicit Python `stage_handlers` still override individual stages if provided. Under `--unattended`, `H3` defaults to `hold_park` (`rc=10`) on router/scope escalations rather than silently archiving. `exit_status.json` is synchronized with `event_seq` on exits and CLI transitions (`cbe brief` marks stale entries as superseded).

## Non-Negotiable Rules

1. **Zero-Touch `P-Accept` Firewall:** Never edit `P-Accept` core code or prompts. Anchor all caches and wave exchange files to explicit **absolute paths** under `<abs_run_dir>/caches/domain1_proposal_check/`, `<abs_run_dir>/caches/domain2_evidence_router/`, and `<abs_run_dir>/caches/domain3_sealed_eval/`. Never pass `v4_1p` outputs into `p-accept calibrate`.
2. **Method Generation Gate:** Keep `method_state = "locked_pre_method"` until `S7 PERSISTENT` (with independent replication), `S8` Bits-per-Sample MDL (`M0 - M2 >= threshold` AND `M2 < M1`), and `S9` Commit-Reveal `Y_new` all pass. Only then unlock `method_state = "unlocked_verified"` in `S9_5_M2M_PREP` with a structured `M2MOperatorLock(operator_token, placebo_token, lock_sha256)` verified in rendered Prosecutor inputs before Gate 4.5 (`S10`).
3. **Orthogonal Negative Memory (OT2):** `RESOLVED` writes BOTH `ECL` (protocol confounder) and `ERL` (`H2` failed on `D1`) with matching `artifact_sha256` and embedded `gate_b_state`. `DISCONFIRMED` writes `ERL` only — never `ECL`.
4. **Hard ARIS 6-Skill Isolation:** Require `VerifiedArisCheckout` from `verify_aris_lock()` (40-hex commit + Git `HEAD`, root `LICENSE`, 3 helper scripts, SHA-256 of every allowlisted `SKILL.md`, and pinned `anti_autoresearch` for `integrity-forensics`). Default allowlist ONLY: `experiment-bridge`, `result-to-claim`, `paper-compile`, `paper-claim-audit`, `citation-audit`, `integrity-forensics`. NEVER mount `research-pipeline`, `paper-writing`, `paper-write`, `paper-figure`, `idea-discovery*`, `research-refine*`, or `auto-review-loop*`. `bestpaper-writing` and `anti-defensive-writing` are standalone non-ARIS skills.
5. **Supervisor vs Zero-Tool LLM Split & 6 Host Capability Booleans:** Run `latexmk` (`-no-shell-escape`, clean `env`, `timeout=120`), pinned `Anti-Autoresearch`, deterministic plotting, and SHA-256 artifact-claim binding in the Supervisor. Pass single hash-verified `skill.md` + redacted `input.json` + structured `runtime_policy.json` (`auto_deploy: false`) into zero-tool `claude`/`codex` workers. Host subagents (Antigravity, Claude Code, Codex) fail closed (`rc=7`) unless **ALL 6 exact capability booleans** are attested to `require_verified_host_isolation()`:
   - `skills_mounted: False`, `shell_enabled: False`, `network_enabled: False`, `skill_dispatch_enabled: False`, `host_home_mounted: False`, `isolated_fs: True`.
   - **Three-Host Blinding Rule:** Execute every host subagent as a pure-text single-task prompt with file/shell tools disabled — never let a worker read `<abs_run_dir>/`, `tasks.json` metadata, peer mappings, or `M2MOperatorLock`.
6. **Single-Shot Sealed Evaluation — NEVER Call Raw `p-accept evaluate` Directly:** **FORBIDDEN:** running bare `p-accept evaluate ...` in shell bypasses `O_CREAT|O_EXCL` lineage locking and Science Freeze binding. Always go through `cbe.adapters.sealed_evaluate`: `claim_one_shot_evaluation(EvaluationClaimRequest(...))` (with `registry_dir` **strictly outside** `<abs_run_dir>`, defaulting to permanent `~/.local/state/cbe/lineage_registry/`) + `build_sealed_evaluate_command(FinalEvaluationSpec(...))` (real vision-capable model — never `claude:*` — and configured `--main-page-limit` unless reviewed exception) + `transition_claim_status(..., "STARTED"|"COMPLETED"|"RECONCILE")` + `verify_sealed_evaluation_receipt(...)` (`status_label == "STANDARD PROTOCOL VERIFIED"`, `len(references) == 10`, finite non-bool `p_accept`).
7. **4-Zone HITL Epistemic Firewall & Asymmetric `H4`:** In non-benchmark runs, `cbe inject` enqueues closed-schema envelopes (`inbox/incoming/`; free-form keys like `instructions`/`prompt` rejected `rc=2`). At safe points, `operator_proposal` and method-leaking payloads before `S9_5_M2M_PREP` are quarantined into `runtime/vault/deferred_method_vault.jsonl` with **zero plaintext** in `events.jsonl` (only `vault_sha256` inside `AUDIT_NOTE`). Under `--unattended`, `H4` defaults to asymmetric `hold_park` (`rc=10`) unless all 5 conditions hold: `--auto-seal`, `H4.on_timeout: "approve_sealed_evaluate"`, `require_explicit_sealed_authorization: true`, verified Science Freeze, and a standard (non-custom) ARIS pin. `--benchmark-mode` seals `benchmark_sealed.flag`, blocks `override`/`inject`/`campaign`/network ARIS bootstrap (`rc=7`).

## Host-Subagent Wave Loop (Domain 1 & Domain 2)

Whenever `cbe gate ... --model subagent` (Domain 1), `cbe router ... --model subagent` (Domain 2), or `cbe run ... --model subagent` exits **`3` (`AWAITING_WORKER`)**:
1. The CLI/controller automatically exports blinded `tasks.json` under `<abs_run_dir>/caches/domain1_proposal_check/tasks.json` (Domain 1) or `<abs_run_dir>/caches/domain2_evidence_router/tasks.json` (Domain 2) and records `stage`, `tasks_path`, `checkpoint_path`, `task_count`, and `event_seq` in `<abs_run_dir>/runtime/exit_status.json` (never including parent run state).
2. Dispatch each task in `tasks.json` as an isolated, tool-free, pure-text single-task subagent prompt (Antigravity / Claude Code / Codex) and collect exact JSON outputs into `responses.json` keyed by `cache_key`.
3. Submit into the domain-isolated checkpoint store:
   ```bash
   p-accept submit-subagent-results --tasks /abs/run/caches/domain1_proposal_check/tasks.json --responses /abs/run/caches/domain1_proposal_check/responses.json --checkpoint /abs/run/caches/domain1_proposal_check/d1.jsonl
   # Domain 2 uses domain2_evidence_router/tasks.json, responses.json, and d2.jsonl
   ```
4. Re-invoke the exact same `cbe gate` / `cbe router` / `cbe run` command until it completes without exit `3`.

## CBE v1 Executable Falsification Workspace Engine (`--deliverable workspace`)

Full design spec: [cbe_v1_falsification_architecture.md](file:///Users/admin/Desktop/Mess/P-Accept/docs/cbe_v1_falsification_architecture.md). This engine is 100% domain-general over the blind POSIX workspace contract and coexists untouched with paper mode (`S0–S17`) and frozen `P-Accept`.

- **Auto-routing & architectural shift:** When `--deliverable workspace` runs against a workspace, `resolve_workspace_route()` routes directly to `workspace_loop.py` (`workspace-falsify`) instead of the `S1–S12` paper-peer markdown ritual tax. The Solver freely prototypes, inspects `dev_bundle.npz` diagnostics, and iterates on residuals using minimal JSON state under `<abs_run_dir>/falsification/` (`solver_state.json`, `waves/wave_commitment.json`, `falsifier/tickets_k<r>.json`, `promotion_receipt.json`, `publication_receipt.json`, `query_trace.jsonl`), gated by a post-hoc **Executable Falsification Gate**.
- **Wave-based Model <-> Probe Commit-Reveal loop:**
  - `LabBroker` wraps `data/lab.py` with strict wave budgeting (`wave_max_explore_frac <= 0.75`, default `0.75`), keeping a proportional Wave-3 confirmation reserve (`compute_wave3_budget`: at least `max(min(4, remaining), ceil(0.25 * n_12))`).
  - Before Wave-3 reveal, `create_wave_commitment()` writes a cryptographic commitment (`waves/wave_commitment.json`, `schema_version="cbe.v1.wave_commitment"`, domain-tagged SHA-256 over candidate digest + canonical `X_3` + nonce); post-commit tampering raises `IsolationViolationError` (`rc=7`).
  - Every query and artifact is typed with `EvidenceScope` (`EXPLORE | CHALLENGE | CONFIRM`). `LabBroker.solver_visible_history()` and all prompt builders filter out `CONFIRM`-scoped rows.
- **2-role attention split & Monotonic Champion Ratchet:**
  - **`1 task = 1 isolated context`:** `cbe campaign` defaults to `--isolate-per-task`, spawning a fresh subprocess per lineage so zero cross-task state leaks.
  - **Solver vs prose-blind read-only Falsifier:** The Falsifier receives only `program.md`, `task.json`, baseline/candidate `src/method.py`, numeric summary metrics, and the coverage report — zero Solver prose, zero `CONFIRM` data, zero lab credentials. It may emit only declarative executable tickets (`validate_falsifier_ticket` rejects `expected_y`, `expected_output`, shell/command keys, and prose-only complaints as `INVALID`).
  - **Controller adjudication & early accept:** Each valid ticket runs deterministically against both champion and candidate. `filter_verified_tickets()` silently drops `INVALID`, `FLAKY`, `SHARED_FAILURE`, and `REFUTED` tickets. Zero surviving falsifying tickets sets `early_accept = True` and skips Round 2 on clean strong-model solutions.
  - **Monotonic Champion Ratchet:** `evaluate_promotion_gate()` emits `PROMOTE_TO_CHAMPION` only when hygiene, active-dimension coverage, Pinball CRPS calibration, LORO/MDL/$\alpha$-spent significance (`alpha_total / 2**k`, max 3 attempts), and zero `BLOCK` tickets all pass. Otherwise it emits `ROLLBACK_TO_CHAMPION` / `RETAIN_CHAMPION` / `INSUFFICIENT_EVIDENCE`, keeping the prior verified champion (never regressing to a worse candidate or discarding an earlier promoted round).
- **3 explicit critic modes (`--falsifier-mode`):**
  - `same-model` (default): clean methodological attribution `CBE(M) vs Bare(M)`. Passing a differing `--critic-model` exits immediately with **`rc=2`** (`CONFIG_ATTRIBUTION_CONFLICT`).
  - `cross-model`: opt-in second model via required `--critic-model <spec>` (missing `--critic-model` exits `rc=2`).
  - `off`: zero critic LLM calls; the deterministic Executable Falsification Gate remains mandatory.
- **Staged evaluation & transactional publication:**
  - `evaluate_staged()` copies only `src/`, `data/dev_bundle.npz`, and `task.json` into a disposable external staging dir and executes in isolated `python3 -I` with scrubbed env. It **never** invokes `./run_dev.sh` during exploration so the official incumbent cannot be prematurely mutated.
  - `publish_verified()` is the sole publisher when a champion passes Promotion Gate: writes `PREPARED` receipt -> invokes `run_dev(..., promote, strict_promotion=True, final)` -> verifies `dirty_count == 0` (`PUBLISHED`), or atomically restores `fallback_snapshot` (`ROLLED_BACK`, `dirty_count == 0`). When no candidate beats baseline, `publish_baseline_abstain()` retains baseline cleanly (`status="RETAIN_BASELINE_ABSTAIN"`, no synthetic `decisions.json`, no `--strict-promotion` call). Ambiguous timeout during `--final` writes `RECONCILE_REQUIRED` and raises `ReconcileRequiredError` (`rc=6`) without retrying `--final`.
  - `derive_decisions()` enforces 4-step deterministic threshold polarity (`higher_than_threshold` / `lower_than_threshold`), Jeffreys/Laplace finite-sample shrinkage weighted by calibration `n`, PIT `p`-value, and OOD distance (neutral `0.50` prior when uncalibrated/rolled back; no magic `0.899999` cap), and re-parsed JSON `<= 4096` bytes.
  - In `--benchmark-mode`, disabling rollback (`--no-rollback-on-fail`) fails closed (`rc=7`, `IsolationViolationError`).

```bash
# Default v1 workspace run: pure attribution (same-model Falsifier = solver model)
cbe run --run-dir /abs/run --workspace /abs/ws --deliverable workspace \
  --engine falsify --workspace-profile workspace-falsify \
  --model openai:gpt-4.1 --falsifier-mode same-model \
  --max-falsifier-rounds 1 --wave-budget 2 --wave-max-explore-frac 0.75 \
  --holdout-fraction 0.20 --alpha 0.05

# Opt-in cross-model Falsifier + final sealed workspace promotion
cbe run --run-dir /abs/run --workspace /abs/ws --deliverable workspace \
  --engine auto --workspace-profile workspace-falsify \
  --model openai:gpt-4.1 --falsifier-mode cross-model --critic-model anthropic:claude-sonnet-4 \
  --max-falsifier-rounds 2 --workspace-final

# Deterministic gate only (zero critic LLM calls)
cbe run --run-dir /abs/run --workspace /abs/ws --deliverable workspace \
  --engine falsify --model openai:gpt-4.1 --falsifier-mode off

# Process-isolated campaign (1 task = 1 clean context; --no-isolate-per-task to opt out)
cbe campaign --campaign-dir /abs/camp --spec-file /abs/campaign.json \
  --model openai:gpt-4.1 --isolate-per-task

# Non-benchmark debugging only (blocked with rc=7 under --benchmark-mode)
cbe run --run-dir /abs/debug_run --workspace /abs/ws --deliverable workspace \
  --engine falsify --model openai:gpt-4.1 --no-rollback-on-fail
```

## CBE v1 Unified Paper-Mode Fusion Modules & Schemas

Paper mode (`--deliverable paper`, `S0–S17`) integrates four v1 modules that reuse the deterministic falsification primitives above while keeping frozen `P-Accept` untouched:

| Module | Role | Key Exports |
| :--- | :--- | :--- |
| `cbe/src/cbe/primitives/extract.py` | Zero-token `S1` contrastive extraction (legacy symbols preserved) | `pair_topical_twins` (cosine `[0.35, 0.92]`, title Jaccard `< 0.80`), `compute_dirichlet_log_odds` (2..3-gram $\zeta$-score, `dirichlet_alpha=0.5`), `promote_ecl_confounders_to_q1` (`min_count=3`, `min_absorption_ratio=0.50`), `select_diverse_extract_candidates` (`ERL` `DISCONFIRMED` cosine veto `0.80` + MMR `lambda=0.7`, `max_candidates=5`), `write_cross_subfield_operator_vault` / `unseal_cross_subfield_operator_vault` (raises `IsolationViolationError` before `S9_5_M2M_PREP`), `run_innovative_extract` |
| `cbe/src/cbe/runtime/bundle_harness.py` | Stateless 3-function bundle runner (`generate_split`, `fit_models`, `predict_models` over `M0`/`M1`/`M2`) for `S5–S9` | `validate_bundle_source` (blocks `method_bundle.py` while `pre_method=True`; flags operator leaks with `cbe.v1.deferred_method_quarantine`), `CumulativeConfirmRegistry` (`1e-9` quantized `row_uid` SHA-256 disjointness), `preslice_static_holdout` / `unseal_static_confirm_slice` (60/20/10/10 `O_CREAT\|O_EXCL`), `compute_ks_shift_2sample` / `verify_confirm_shift` (`[0.10, 0.95]`), `run_bundle_explore` (5-slab LORO + state/AST effective param delta + scale-invariant MDL), `run_bundle_confirm_y_new` (target-stripped `x_only`, HMAC seed, `O_CREAT\|O_EXCL` commitment, `SIGN_REVERSAL` fail-closed) |
| `cbe/src/cbe/runtime/claim_expansion.py` | Bounded adaptive claim expansion, Regime A replay cache, and OT2 routing | `round_alpha_budget` (truncated-geometric $\alpha$-spending across `max_forks=2`), `evaluate_holm_claims` (directional Holm-Bonferroni step-down), `build_verified_envelope` / `ratchet_claim_envelope` / `save_verified_envelope` / `load_verified_envelope` (monotonic ratchet; routes exhausted failures to `S11A_DIAG_NOTE`), `RegimeACache` (`caches/domain1_proposal_check/regime_a_cache.json`), `route_ot2_negative_outcome` (`DISCONFIRMED_ON_Y_NEW` -> `ERL` only) |
| `cbe/src/cbe/runtime/paper_wave_bridge.py` | Orchestration bridge wiring the three modules into `S5–S14` (`autonomous_stages.py` / `controller.py`) | `quarantine_pre_method_leak`, `run_paper_explore_and_falsify`, `run_paper_confirm_y_new`, `evaluate_gate45_with_cache`, `run_paper_method_wave`, `run_s14_deterministic_pre_audit`, compact `EvidenceDigest` JSON |

### Paper-Mode Fusion JSON Schemas

| Schema (`schema_version`) | Path | Key Fields |
| :--- | :--- | :--- |
| `cbe.v1.cross_subfield_vault` | `runtime/vault/cross_subfield_operators.json` | `query_venue`, `cutoff_year`, `operator_count`, `operators` (`paper_id`, `title`, `venue`, `year`, `domain`, `tier`, `cos_topic`, `cos_mechanism`, `shared_mechanism_terms`); skipped when `benchmark_sealed` keeps `runtime/vault/` empty |
| `cbe.v1.confirm_registry` | `<cluster_dir>/probe/confirm_registry.json` (`S5–S9`); `<cluster_dir>/scale/confirm_registry.json` (`S13`) | `explore_uids`, `confirm_by_round` (sorted `1e-9`-quantized SHA-256 `row_uid` lists enforcing explore/confirm and inter-round disjointness) |
| `cbe.v1.static_vault` | Caller-specified (e.g., `<cluster_dir>/static_vault.json`) | `n_samples`, `seed`, `slices` (`explore`, `confirm_r0`, `confirm_r1`, `confirm_r2`), `consumed_rounds` (60/20/10/10 `O_CREAT\|O_EXCL` split with per-round `.unsealed` marker) |
| `cbe.v1.regime_a_cache` | `caches/domain1_proposal_check/regime_a_cache.json` | `entries` keyed by `<cluster_id>:<anchor_sha256>` storing cached Regime A Gate 4.5 records |
| `cbe.v1.verified_claim_envelope` | `<cluster_dir>/verified_envelope.json` | `cluster_id`, `primary_metric_sha256`, `round_r`, `claims` (`claim_id`, `effect`, `p_value`, `artifact_sha256`, `round_r`), `gate45_score`, `envelope_sha256` |
| `cbe.v1.evidence_digest` | `<cluster_dir>/probe/evidence_digest.json` (`S5–S9`); `<cluster_dir>/scale/evidence_digest.json` (`S13`) | Bounded (`<= 4200` bytes) digest with `stage` plus stage summary fields (`gate_b_state`, `mdl_passed`, `mdl_gain_bps`, `mean_improvement`, `p_value`, `alpha_r`, `early_accept`, `claim_id`, `round_r`, `passed`, `directional_effect`, `ks_shift`, `metrics_sha256`, `commit_sha256`, `artifact_sha256`; sets `truncated: true` if trimmed) |

Reused supporting schemas from the shared falsification layer: `cbe.v1.wave_commitment` (`O_CREAT|O_EXCL` per-round confirmation commitment) and `cbe.v1.deferred_method_quarantine` (pre-method operator-leak quarantine payload stored outside `events.jsonl`, which logs only `vault_sha256`). Opt-in Gate 4.5 expansion in `fsm.py` triggers only when `claim_expansion_enabled` is true and `test_expansion_forks_used < max_test_expansion_forks`.

## Copy-Pasteable CLI Workflow

### 0. Compatibility, Initialization, ARIS Bootstrap & Recovery
```bash
cbe check-compat
cbe aris check --offline --json
cbe aris install --auto-install-aris   # TTY consent prompt if omitted; fails closed on non-TTY
cbe aris pin-local --aris-root /abs/aris --anti-autoresearch-root /abs/anti-auto --out /abs/aris.local.lock.json
cbe init --run-dir /abs/run --run-id my_run --mode interactive_scientist --venue ICLR --year 2026 --topic "robustness"
cbe init --run-dir /abs/auto_run --run-id auto1 --mode bounded_autonomous --allow-human-inbox --venue ICLR --year 2026 --topic "robustness"
cbe init --run-dir /abs/bench_run --run-id bench1 --benchmark-mode --venue ICLR --year 2026 --topic "robustness"   # forces bounded_autonomous + seals HITL (forbids --allow-human-inbox)
cbe status --run-dir /abs/run --json
cbe brief --run-dir /abs/run
cbe resume --run-dir /abs/run
```
`cbe init` validates and copies all 5 bundled configs (`cbe_outer_policy.yaml`, `cbe_gate_policy.yaml`, `aris_allowlist.yaml`, `cbe_runtime.yaml`, `aris.lock.json`) into `<run_dir>/configs/`. Repeat `cbe init` is rejected (`exit 2`). `cbe resume` replays unapplied `events.jsonl` entries only (never starting paid execution).

### 0b. Autonomous Runtime, Cooperative Interrupts, HITL Inject & Campaigns
```bash
cbe run --run-dir /abs/run --unattended --model gpt-4.1 --sealed-model codex:gpt-6.3-astra --sealed-refs-dir /abs/refs_d3 [--research-model codex-sanitized:gpt-6.3-astra] [--refs-dir /abs/refs_d1] [--require-aris] [--auto-seal] [--target-p-accept 0.75]
cbe run --run-dir /abs/bench_run --workspace /abs/ws --deliverable workspace --benchmark-mode --model gpt-4.1 [--research-model codex-sanitized:gpt-6.3-astra] [--executor local|oci|ssh] [--offline] [--cache-dir /abs/cache]
cbe gate --run-dir /abs/run --ledger-file /abs/ledger.yaml --peers-file /abs/peers.json --model subagent   # or openai:gpt-4.1
cbe router --run-dir /abs/run --projection-file /abs/proj.json --manuscript-excerpt-file /abs/excerpt.txt --pdf-sha256 <64hex> --model subagent
cbe pause --run-dir /abs/run --reason "inspect_probe" [--now]
cbe inject --run-dir /abs/run --kind domain_prior --payload-json '{"observation_O": "variance shift"}'
cbe campaign --campaign-dir /abs/camp --spec-file /abs/campaign.json --model <spec> [--research-model <spec>] [--sealed-refs-dir /abs/refs_d3] [--dry-run]
```
- **Pure-CLI full-loop flags (`cbe run` & `cbe campaign`):** `--research-model`, `--sealed-model`, `--refs-dir`, `--sealed-refs-dir`, `--executor {local,oci,ssh}` (`--oci-image`, `--ssh-host`, `--ssh-remote-dir`), and `--codex-config`.
- **OT5 Disjoint Reference Isolation:** `--refs-dir` (Domain 1 peer extraction) and `--sealed-refs-dir` (Domain 3 sealed evaluation, >= 10 peer PDFs) must be strictly disjoint directories with zero PDF stem or SHA-256 overlap; overlap fails fast at `S0_INIT` (`rc=7`).
- **Sandboxed Supervisor Harnesses & `H3` Safety:** Generated probe, MDL, `Y_new`, and scale modules execute inside isolated Supervisor-owned harnesses (`python3 -I` + `sys.addaudithook`) under `--executor {local,oci,ssh}` with scrubbed secrets. `unattended.checkpoints.H3.on_timeout` defaults to `hold_park` (`rc=10`) so router/scope escalations never silently archive.
- **Valid `cbe inject --kind` values (11):** `control_command`, `environment_fix`, `domain_prior`, `literature_hint`, `search_focus`, `hypothesis_hint`, `diagnostic_hint`, `operator_proposal`, `scope_change_request`, `checkpoint_decision`, `editorial_hint`.
- `cbe aris check|install` accept `--aris-lock` (via `--lock`), `--cache-dir`, and `--offline`.
- While `cbe run` holds `.runner.lock`, concurrent `step`/`extract --run-dir`/`gate`/`router` exit `2`, while `status`, `brief`, `inspect`, `pause`, and `inject` remain responsive. `cbe pause` writes `runtime/pause.request` so the controller parks safely (`rc=5`, `USER_PAUSED`, `runtime/parked.json`, `runtime/exit_status.json`, `fsm_state` intact).
- Manual `cbe step` is blocked (`rc=7`) in `--benchmark-mode` and should not bypass `cbe gate` in live runs.

### 1. Discovery & Gate 1.5 (`S1`–`S4`)
```bash
cbe extract --topic "robustness" --venue ICLR --cutoff-year 2025 --top 5 --run-dir /abs/run
cbe step --run-dir /abs/run --event CLUSTER_SELECTED --payload-json '{"cluster_id": "CL-1"}'
cbe step --run-dir /abs/run --event LEDGER_READY
```
- `cbe extract --run-dir` requires `S0_INIT` or `S1_EXTRACT` (`rc=2` otherwise). To re-extract from `S2_PORTFOLIO_SELECT`, first emit `cbe step --run-dir /abs/run --event QUEUE_EMPTY`.
- Run `cbe gate --run-dir /abs/run --ledger-file /abs/clusters/CL-1/proposal_ledger.yaml --peers-file /abs/clusters/CL-1/peers.json --model subagent` (or a live API model) for automated Gate 1.5 (`mode="cbe_gate"`, `method_state="locked_pre_method"`). On `rc=3`, complete the exported `caches/domain1_proposal_check/tasks.json` wave and re-run `cbe gate` (never bypass `cbe gate` with raw `cbe step` in live runs). Python callers may also use `cbe.adapters.paccept_gate.evaluate_gate(...)` + `native_gate15_to_event(record)`.
- **PI Breakpoint α (`H1` — auto-pauses exit `10` in `interactive_scientist`):** Legal verbs: `proceed`, `archive`, `switch_cluster`:
```bash
cbe override --run-dir /abs/run --checkpoint H1 --action proceed --reason "Approved registered probe" --signed-by pi
```

### 2. Flight-Check, Observe, Compress, `Y_new`, `S9_5_M2M_PREP`, Gate 4.5 & `S11A` (`S5`–`S11A`)
- Drive transitions via `cbe step --run-dir /abs/run --event <EVENT> --payload-json '<JSON>'` (in non-benchmark runs; `S9_5_M2M_PREP` in `cbe run` auto-unseals any quarantined `operator_proposal` from `deferred_method_vault.jsonl` into `m2m_operator_lock.json`):
  - `PROBE_SPEC_LOCKED` → `FLIGHT_OK` (or `ENV_ABORT`) → `OBSERVATION_RECORDED` (`{"gate_b_state": "PERSISTENT", "replication_passed": true}`) → `COMPRESS_VERIFIED` → `Y_NEW_VERIFIED` (`{"track_a_subset_ok": true}`) → `M2M_OPERATOR_LOCKED` (`{"m2m_lock_sha256": "<64hex>"}`, or `M2M_DIAGNOSTIC_ONLY`) → run `cbe gate ... --gate-stage Gate_4_5_Post_Probe_ScaleUp --previous-record ... --operator-lock-file ...`.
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
  - Run `cbe router --run-dir /abs/run --projection-file /abs/proj.json --manuscript-excerpt-file /abs/excerpt.txt --pdf-sha256 <64hex> --model subagent` at `S15` (exports `caches/domain2_evidence_router/tasks.json` on `rc=3`, then commits `ROUTER_TICKETS`).
  - `ROUTER_TICKETS`: `{"route": "gap_free"|"writer_ticket"|"render_ticket"|"experiment_ticket"|"reopen_gate_4_5", "overflow_blocking": false}` (`S15`)
  - `FREEZE_APPROVED`: `{"science_freeze_sha256": "<64hex>"}` (`S16 -> S17`)
  - `SEALED_EVAL_CLAIMED`: `{"claim_sha256": "<64hex>"}` (consumes `1/1` slot immediately)
  - `SEALED_EVAL_STARTED`: `{}`
  - `SEALED_EVAL_COMPLETED`: `{"receipt_sha256": "<64hex>"}` (`S17 -> T_COMPLETED_SEALED`)
- **Router / Budget Escalation (`H3`):** Legal verbs: `reopen_gate_4_5`, `stop_as_diagnostic_note`, `archive`, `extend_1_round_signed`.
- **PI Breakpoint γ / Science Freeze (`H4` — auto-pauses exit `10` in `interactive_scientist` and `shadow_autonomous`):** Legal verbs: `approve_sealed_evaluate`, `abort`.

## Exit Codes & `WAIT_HUMAN` (`10`) Protocol

| Code | Meaning | Action |
| ---: | :--- | :--- |
| `0` | `OK` | Completed stage/command or reached terminal state / `MAX_TICKS_REACHED`. |
| `2` | `CONFIG_OR_CONTRACT_ERROR` | Fix invalid config/flag/state/schema or wait for active `.runner.lock`. |
| `3` | `AWAITING_WORKER` | Run isolated wave from `tasks_path` in `runtime/exit_status.json`, submit via `p-accept submit-subagent-results`, re-invoke command. |
| `4` | `CONTRACT_DRIFT` | Halted (`CONTRACT_DRIFT_HALT`); inspect modified contract artifacts before proceeding. |
| `5` | `BUDGET_OR_INFRA_PAUSED` | `USER_PAUSED` (cooperative `cbe pause`), `AUTH_EXPIRED` (refresh credentials), or budget paused; resume with `cbe run --continue`. |
| `6` | `RECONCILE_REQUIRED` | Reconcile incomplete sealed claim or WAL/seq mismatch before resuming. |
| `7` | `ISOLATION_OR_FIREWALL_VIOLATION` | Blocked by benchmark seal, missing human-inbox opt-in, or firewall rule. |
| `10` | `AWAITING_HUMAN` | Parked at `WAIT_HUMAN` (`H1`–`H4`); follow protocol below. |

When ANY command returns exit code **`10` (`WAIT_HUMAN`)**: stop automated execution immediately, run `cbe brief --run-dir /abs/run` to inspect `pending_checkpoint` (`H1`/`H2`/`H3`/`H4`), present the brief to the human PI, and wait for a signed `cbe override --run-dir /abs/run --checkpoint <H*> --action <verb> --reason "..." --signed-by <id>` — never blindly retry or bypass a pending checkpoint.

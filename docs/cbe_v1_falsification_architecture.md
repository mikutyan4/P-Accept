# CBE v1 Executable Falsification Architecture

Engineering specification for the domain-general **CBE v1 workspace engine** (`cbe.runtime.workspace_loop`). CBE v1 coexists alongside the legacy paper-mode FSM (`S0`–`S17`) and preserves zero modifications to frozen `P-Accept` (`src/p_accept/*`, `prompts/*`, calibration weights).

---

## 1. Empirical Root Cause (2x2 Findings)

A 2x2 ablation comparing bare models against CBE v1 on scientific discovery workspaces revealed an asymmetric failure mode:

- **Pre-code ritual tax hurt strong models:** CBE v1 invested ~80% of its rigor in pre-code markdown/YAML (`S1`–`S12`: `locked_pre_method`, Domain 1 paper-peer gates, disconnected toy scripts, one-shot M2M lock) and ran `S13` as a single blind overwrite (`{"cluster_id": cid}`). This severed the iterative `write model <-> inspect residuals <-> targeted probe` loop and taxed context, causing strong models to regress on active probing, quantile calibration, and clean promotion hygiene.
- **Post-hoc falsification brake saved weaker/overconfident models:** Gains on null-control and trap cases (eliminating blind edits and catastrophic misdeployments, `8 -> 0`) came from the late skeptical gate refusing unsubstantiated promotions — not from pre-code prose essays.

**CBE v1 reverses the rigor ratio:** unlock fast, free Solver prototyping and residual inspection backed by minimal machine-readable JSON state (`<run_dir>/falsification/`), and place hard mathematical rigor in a **post-hoc, domain-general Executable Falsification Gate** over the blind POSIX workspace contract.

---

## 2. First-Principles Design Invariants

Every check below is purely mathematical and domain-general (zero benchmark task IDs, physics formulas, or external benchmark imports).

### 2.1 Adaptive Overfitting, LORO, MDL, and $\alpha$-Spending
Free exploration inflates false positives when a candidate is iteratively tuned against a single validation split.
- **Typed evidence partitions (`EvidenceScope`):** Every query and derived artifact carries `EXPLORE | CHALLENGE | CONFIRM`. Prompt builders and `LabBroker.solver_visible_history()` strip all `CONFIRM` rows. Exploratory statistics never certify promotion.
- **Leave-One-Regime-Out (`build_loro_splits`):** Splits input space into `n_slabs` boundary/regime slabs (default `5`) so candidates that beat random splits but blow up on outer boundaries are rejected (`L_boundary(cand) <= (1 + boundary_tol) * L_boundary(inc)`).
- **MDL/BIC complexity floor (`compute_mdl_delta_bits`):** Requires NLL reduction to clear the parameter penalty floor:
  $$\Delta \text{NLL} = \text{NLL}_{\text{inc}} - \text{NLL}_{\text{cand}} > \frac{1}{2}\,\Delta d_{\text{eff}} \ln(\max(n_{\text{eval}}, 2))$$
- **$\alpha$-spending (`alpha_for_attempt`):** Allocates $\alpha_k = \alpha_{\text{total}} / 2^k$ across at most `max_attempts = 3` gate evaluations (`alpha/2`, `alpha/4`, `alpha/8`). Attempt 4 raises `ContractError`.
- **Paired sign-flip significance (`evaluate_significance`):** Tests $H_0: \mathbb{E}[d_i] \le \delta_{\min}$ on paired differences (exact for $n \le 12$, deterministic seeded Monte Carlo $(1+\#)/(B+1)$ otherwise), returning `PASS | REJECT | INCONCLUSIVE`. `INCONCLUSIVE` retains the incumbent.

### 2.2 External Staged Evaluation vs. Transactional Publication
In standard POSIX workspaces, ordinary `./run_dev.sh` (even without `--promote`) may auto-promote a non-inferior candidate, mutating the official incumbent *before* falsification runs.
- **Exploration isolation (`evaluate_staged`):** Copies only `src/`, `data/dev_bundle.npz`, and `task.json` into a disposable directory outside `workspace_dir` and executes in isolated `python3 -I` with scrubbed env (bridge env vars stripped). **Never invokes `./run_dev.sh`.**
- **Source hygiene (`audit_workspace_source`):** Enforces `.py`-only files in `src/`, no symlinks, file size `<= 64 KB`, tree size `<= 256 KB`, valid Python AST, and optional AST-canonicalized dual gzip-delta diff cap against the baseline snapshot.
- **Causal oracle check (`run_replay_oracle_check`):** Runs two distinct `ReplayOracle` histories (`Replay A` vs `Replay B`) in fresh processes with fixed seed/train/eval to distinguish genuinely oracle-sensitive methods from hardcoded constants.
- **Transactional publication (`publish_verified`):** Sole holder of `PosixWorkspaceExecutor.run_dev(..., promote, strict_promotion=True, final)`. Writes `PREPARED` receipt -> materializes candidate -> executes `run_dev` -> on success verifies canonical tree hash and `dirty_count == 0` (`PUBLISHED`); on failure or exit-`3` rejection immediately restores `fallback_snapshot` and asserts `dirty_count == 0` (`ROLLED_BACK`). Ambiguous timeout during `final=True` persists `RECONCILE_REQUIRED` and raises `ReconcileRequiredError` (`rc=6`) — **never** retries `--final`.

### 2.3 Active-Dimension SVD Coverage & Wave-3 Commit-Reveal
- **Identification vs. inactivity (`compute_coverage`):** Classifies each axis as `ACTIVE | UNKNOWN | STRUCTURALLY_FIXED`. A feasible axis with `< min(3, n)` unique values or scaled std `< 1e-8` is marked **`UNKNOWN`** (unidentified, never assumed inactive) and flagged `CONSTANT_AXIS`. Finite-bounded axes with empirical span ratio `< 0.15` flag `NARROW_SPAN`.
- **Subspace rank check:** Computes SVD on the centered, robustly scaled query matrix and entropy effective rank $r_{\text{eff}} = \exp(-\sum p_k \ln p_k)$, $p_k = s_k^2 / \sum s^2$. Flags `COLLINEAR_PROBES` when $n \ge 2d$ and ($s_{\min}/s_{\max} < 10^{-4}$ or $r_{\text{eff}} < d - 0.5$).
- **Orthogonal probe injection (`suggest_orthogonal_probes`):** Generates bounded perturbations along every `CONSTANT_AXIS` and low-variance singular vector ($s_k/s_{\max} < 10^{-2}$) plus maximin space-filling points.
- **Proportional Wave-3 reserve (`compute_wave3_budget`):** Caps exploration at `floor(wave_max_explore_frac * dev_budget)` (default `0.75`) and reserves `min(remaining, max(min(min_wave3, remaining), ceil(0.25 * n_12)))` queries for Wave-3 confirmation.
- **Cryptographic commitment (`create_wave_commitment` / `verify_wave_commitment`):** Binds `SHA-256("cbe.confirm.v1" || nonce || canonicalJSON(candidate_sha, x3))` before oracle reveal; tampering raises `IsolationViolationError` (`rc=7`).

### 2.4 Proper-Score Calibration Dominance
- **Structural checks (`validate_quantiles`):** Requires exact quantile count (`99`), finite non-bool floats, monotone non-decreasing order, positive dispersion ($q_{90} - q_{10} > 0$), and no physical-bounds overflow (`> 1000x` span).
- **Exact discrete Pinball CRPS (`pinball_crps`):**
  $$Q_i = \frac{2}{M} \sum_{m=1}^{M} (\mathbf{1}[y_i < q_{im}] - \tau_m)(q_{im} - y_i)$$
  Also exposes signed proper score $-Q_i$ (higher is better).
- **Empirical residual dominance (`assess_calibration`):** Auto-constructs a homoscedastic `empirical_residual_baseline` ($\hat{y}_i + \text{Quantile}_\tau(\text{residuals})$) and rejects candidates with `candidate_crps > baseline_crps + tol` (`CALIBRATION_WORSE_THAN_EMPIRICAL_BASELINE`).
- **Coverage & coupling:** Checks nominal 80% interval coverage (`tau=0.10..0.90`) against `[0.45, 0.995]` via binomial p-value (`p < 1e-3`). When perturbed targets are supplied (`target_delta_nonzero=True`), `max_abs_diff < 1e-12` flags `UNFITTED_MAGIC_CONSTANT`.

### 2.5 4-Step Deterministic Decision Derivation & Jeffreys/Laplace Calibration Shrinkage
`derive_decisions(DecisionRequest)` maps quantile forecasts to bounded decisions without LLM guesswork or magic ceilings:
1. Evaluate left-limit CDF respecting `decision_direction` (`higher_than_threshold` vs `lower_than_threshold`) and `action_type` (deploy vs sunset).
2. Apply temperature-scaled margin/cost edge weighting (`temperature=0.10`).
3. Apply prior shrinkage toward `prior_d0` (`0.50`) controlled by `confidence_scale` $\in [0, 1]$ (`0.0` shrinks cleanly to `0.50`).
4. Apply Jeffreys/Laplace finite-sample calibration shrinkage weighted by `calibration_n`, `pit_pvalue`, and `ood_weights` (exact neutral `prior_d0 = 0.50` when uncalibrated/rolled back; no magic `0.899999` cap), then serialize and **re-parse** `decisions.json` enforcing `[0.0, 1.0]` and canonical size `<= 4096` bytes.

### 2.6 Prose-Blind Falsifier & Monotonic Champion Ratchet
- **2-role attention split:** Only Solver and optional read-only Falsifier (`same-model | cross-model | off`). The Falsifier sees only `program.md`, `task.json`, baseline/candidate `src/method.py`, numeric summary metrics, and `CoverageReport` — zero Solver prose, zero `CONFIRM` rows, zero lab credentials.
- **Executable-only ticket contract (`validate_falsifier_ticket`):** Declarative schema (`ticket_id`, `category`, `adversarial_queries` and/or `invariant_kind`). Hard-rejects (`INVALID`) any ticket containing `expected_y`, `expected_output`, `expected_value`, `expected_answer`, `shell`, `command`, `bash`, `exec`, `cmd`, or prose-only complaints.
- **Controller adjudication (`adjudicate_ticket` / `filter_verified_tickets`):** Replays each valid ticket deterministically against both champion and candidate. Silently drops `INVALID`, `FLAKY`, `SHARED_FAILURE`, and `REFUTED` tickets. Only `VERIFIED_CONTRACT_FAILURE` (`BLOCK`) and `VERIFIED_REGRESSION` (`REPAIR` / `ADVISORY`) survive. Zero surviving tickets sets `early_accept = True`, skipping Round 2.
- **Monotonic Champion Ratchet (`evaluate_promotion_gate`):** Promotes (`PROMOTE_TO_CHAMPION`) only when hygiene, coverage, calibration, significance/MDL, and zero `BLOCK` tickets all pass. Otherwise returns `ROLLBACK_TO_CHAMPION | RETAIN_CHAMPION | INSUFFICIENT_EVIDENCE` while keeping `active_champion_sha256` at the best verified champion (never regressing below an earlier promoted round).

---

## 3. Module Architecture & Data Flow

```text
cbe run / cbe campaign
  -> cli.py (validates FalsificationConfig; enforces CONFIG_ATTRIBUTION_CONFLICT -> rc=2)
  -> controller.py (lease, journal, benchmark seal, resolve_workspace_route)
     |-- route == "paper"             -> S0..S17 paper-mode FSM (with 3-Zone Gate 4.5 loop)
     +-- route == "workspace-falsify" -> workspace_loop.py (run_workspace_falsification_loop)
                                                |-- config.py (WorkspaceBudget, FalsificationConfig)
                                                |-- executors.py (PosixWorkspaceExecutor.run_dev)
                                                |-- workspace_env.py (inspect, snapshot, audit,
                                                |     evaluate_staged, run_replay_oracle_check,
                                                |     LabBroker, publish_verified)
                                                |-- coverage_and_calibration.py (compute_coverage,
                                                |     suggest_orthogonal_probes, validate_quantiles,
                                                |     pinball_crps, assess_calibration, derive_decisions)
                                                +-- falsification_gate.py (wave commitment, LORO/MDL,
                                                      alpha_for_attempt, evaluate_significance,
                                                      ticket adjudication, evaluate_promotion_gate)
```

| File | Responsibility | Status |
| :--- | :--- | :--- |
| `cbe/src/cbe/runtime/config.py` | v1 `WorkspaceBudget` (`c_lab_cap`, `max_promotions`, `promotion_cooldown`), `FalsificationConfig`, `validate_falsification_config()` | Surgical edit |
| `cbe/src/cbe/runtime/executors.py` | `run_dev(..., final=False, extra_env=None)`, structured JSON outcome parsing on `WorkspaceRunResult`, allowlisted bridge env forwarding (host `run_dev.sh` only), `workspace-falsify` delivery receipt profile | Surgical edit |
| `cbe/src/cbe/runtime/workspace_env.py` | `resolve_workspace_route`, `inspect_workspace`, snapshots, `audit_workspace_source`, `evaluate_staged`, `run_replay_oracle_check`, `LabBroker`, `publish_verified` | New |
| `cbe/src/cbe/runtime/coverage_and_calibration.py` | Pure NumPy/stdlib: `AxisActivity`, `compute_coverage`, `suggest_orthogonal_probes`, `validate_quantiles`, `pinball_crps`, `signed_pinball_score`, `empirical_residual_baseline`, `assess_calibration`, `derive_decisions` | New |
| `cbe/src/cbe/runtime/falsification_gate.py` | `EvidenceScope`, `GateVerdict`, `TicketStatus`, `TicketSeverity`, Wave-3 budget & commitment, `build_loro_splits`, `alpha_for_attempt`, `compute_mdl_delta_bits`, `evaluate_significance`, ticket validation/adjudication, `evaluate_promotion_gate`, `write_promotion_receipt` | New |
| `cbe/src/cbe/runtime/workspace_loop.py` | `run_workspace_falsification_loop()` orchestrating Wave 1–3 Solver <-> Gate <-> Falsifier loop and `<run_dir>/falsification/` JSON state | New |
| `cbe/src/cbe/runtime/controller.py` | Optional `falsification_config` / `critic_evaluator` on `ControllerRunSpec`, `isolate_per_task` on `CampaignSpec`, pre-loop routing to `workspace_loop` | Surgical edit |
| `cbe/src/cbe/cli.py` | New optional CLI flags on `cbe run` and `cbe campaign`, upfront attribution validation (`rc=2`) | Surgical edit |

Frozen directories (`src/p_accept/**`, `prompts/**`, `bench_v1/**`) remain untouched. `cbe/src/cbe/state/fsm.py` adds only the opt-in `claim_expansion_enabled` routing branch (`default: False`), keeping default FSM routing unchanged.

---

## 4. JSON Artifact Schemas (`<run_dir>/falsification/`)

All state is compact, deterministic JSON stored strictly outside the workspace directory (zero markdown essay rituals).

| Artifact | `schema_version` | Key Fields |
| :--- | :--- | :--- |
| `solver_state.json` | `cbe.v1.solver_state` | `run_id`, `falsifier_mode`, `solver_model`, `critic_model`, `round_index`, `baseline_sha256`, `champion_sha256`, `candidate_sha256`, `alpha_total`, `alpha_spent`, `queries_used`, `early_accept`, `rollback_on_fail`, `workspace_dirty_count` |
| `waves/wave_commitment.json` | `cbe.v1.wave_commitment` | `wave_id`, `scope`, `candidate_sha256`, `x3_canonical_sha256`, `commit_merkle_root`, `n_points` (secret `nonce` never exposed publicly) |
| `falsifier/tickets_k<r>.json` | `cbe.v1.falsifier_tickets` | Per-round validated and controller-adjudicated tickets (`round_index`, `surviving_ids`, `adjudications`: `ticket_id`, `status`, `severity`, `kept`, `reason_codes`) |
| `promotion_receipt.json` | `cbe.v1.promotion_receipt` | `verdict`, `promoted`, `active_champion_sha256`, `active_champion_score`, `candidate_sha256`, `prior_champion_sha256`, `round_index`, `hygiene_passed`, `coverage_passed`, `calibration_passed`, `significance_status`, `blocking_ticket_ids`, `reason_codes`, `receipt_sha256` |
| `publication_receipt.json` | `cbe.v1.publication_receipt` | `status` (`PUBLISHED` \| `ROLLED_BACK` \| `RETAIN_BASELINE_ABSTAIN` \| `RECONCILE_REQUIRED`), `candidate_sha256`, `fallback_sha256`, `final_tree_sha256`, `dirty_count`, `promoted`, `decisions_synced`, `strict_promotion_rejected`, `final`, `run_result_reason`, `written_utc` |
| `query_trace.jsonl` | — | Append-only `LabBroker` ledger: `request_id`, `wave` (`wave1`\|`wave2`\|`wave3`), `scope` (`EvidenceScope`), `design`, `replicate`, `response` |
| Workspace delivery receipt | `cbe.workspace_delivery_receipt.v1` | Standard receipt with `profile: "workspace-falsify"` |

---

## 5. CLI Contract & Exit Codes

New optional flags preserve backward compatibility with all v1 commands:

| Flag | Command | Choices / Range | Default | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `--workspace-profile` | `cbe run` | `workspace-discovery`, `workspace-full`, `workspace-falsify` | `workspace-discovery` | `workspace-falsify` requires `task.json` |
| `--engine` | `cbe run` | `auto`, `fsm`, `falsify` | `auto` | `auto` selects `falsify` when `deliverable=workspace` and `task.json` exists |
| `--falsifier-mode` | `cbe run` | `same-model`, `cross-model`, `off` | `same-model` | `same-model` keeps `CBE(M) vs Bare(M)` attribution pure |
| `--critic-model` | `cbe run` | model spec | `None` | Differing value under `same-model` -> `rc=2` (`CONFIG_ATTRIBUTION_CONFLICT`); required under `cross-model` |
| `--max-falsifier-rounds` | `cbe run` | `0..2` | `1` | Total gate evaluations capped at `<= 3` |
| `--wave-budget` | `cbe run` | `>= 1` | `2` | Exploration wave budget before confirmation |
| `--wave-max-explore-frac` | `cbe run` | `(0.0, 1.0)` | `0.75` | Hard ceiling on Wave 1–2 query share |
| `--holdout-fraction` | `cbe run` | `(0.0, 0.5]` | `0.20` | Internal validation holdout fraction |
| `--alpha` | `cbe run` | `(0.0, 0.5)` | `0.05` | Total familywise $\alpha$-spending budget |
| `--no-rollback-on-fail` | `cbe run` | flag | rollback enabled | Blocked (`rc=7`, `IsolationViolationError`) in `--benchmark-mode` |
| `--workspace-final` | `cbe run` | flag | `False` | Triggers terminal `--final` publication (never retried on timeout) |
| `--isolate-per-task` / `--no-isolate-per-task` | `cbe campaign` | flag | `True` | Spawns a fresh subprocess per lineage (`1 task = 1 clean context`) |

Exit codes reuse `cbe.enums.ExitCode` unchanged: `0` (`OK`), `2` (`CONFIG_OR_CONTRACT_ERROR`, including `CONFIG_ATTRIBUTION_CONFLICT`), `3` (`AWAITING_WORKER`), `4` (`CONTRACT_DRIFT`), `5` (`BUDGET_OR_INFRA_PAUSED`), `6` (`RECONCILE_REQUIRED`), `7` (`ISOLATION_OR_FIREWALL_VIOLATION`), `10` (`AWAITING_HUMAN`).

---

## 6. Coexistence with Paper Mode & Frozen `P-Accept`

- **Shared falsification primitives across both tracks:** `--deliverable workspace` (with `task.json` under `--engine auto` or `--engine falsify`) runs `workspace_loop.py`. `--deliverable paper` runs the `S0`–`S17` FSM, OT2 negative memory, OT5 disjoint references, ARIS 6-skill allowlist, HITL firewall, and single-shot `sealed_evaluate`, reusing `falsification_gate.py` (`build_loro_splits`, `compute_scale_invariant_mdl`, `evaluate_significance`) and `workspace_env.py` (`estimate_effective_param_delta`) through the paper-mode fusion modules below.
- **Zero `P-Accept` edits:** Neither `workspace_loop.py` nor the paper-mode fusion modules modify `src/p_accept/`, `prompts/`, or calibration weights; `workspace_loop.py` never invokes `p-accept evaluate`.
- **Verification suites:** Wave A (`test_v1_workspace_env.py`, `test_v1_falsification_gate.py`, plus legacy config/executor tests), Wave B (`test_v1_workspace_loop_e2e.py`), and paper-fusion suites (`test_v1_extract_innovations.py`, `test_v1_bundle_harness.py`, `test_v1_claim_expansion.py`, `test_v1_paper_fusion_e2e.py`, plus full `cbe/tests`) enforce these invariants without importing benchmark internals.

---

## 7. Unified Paper-Mode Fusion Modules & Schemas

Paper mode (`--deliverable paper`, `S0`–`S17`) adds four v1 modules that replace redundant LLM steps with local deterministic checks while preserving legacy stage contracts when `experiment_bundle.py` / `method_bundle.py` are absent:

| File | Responsibility | Status |
| :--- | :--- | :--- |
| `cbe/src/cbe/primitives/extract.py` | Zero-token `S1` contrastive extraction (`pair_topical_twins`, Monroe Dirichlet log-odds $\zeta$-scores over 2..3-grams with `dirichlet_alpha=0.5`, `promote_ecl_confounders_to_q1`, `ERL` `DISCONFIRMED` cosine veto + MMR selection, `S9_5`-sealed cross-subfield operator vault, `run_innovative_extract`). Preserves all 12 legacy symbols. | Extended |
| `cbe/src/cbe/runtime/bundle_harness.py` | Stateless 3-function bundle contract (`generate_split`, `fit_models`, `predict_models` over `M0`/`M1`/`M2`), pre-method operator-leak quarantine, `CumulativeConfirmRegistry` (`1e-9` float-quantized SHA-256 `row_uid` disjointness), `preslice_static_holdout` / `unseal_static_confirm_slice` (60/20/10/10 single-use), 2-sample KS shift guard (`[0.10, 0.95]`), `run_bundle_explore` (5-slab LORO + state/AST param delta + scale-invariant MDL), and `run_bundle_confirm_y_new` (target-stripped `x_only`, HMAC seed, `O_CREAT\|O_EXCL` commitment, `SIGN_REVERSAL` fail-closed). | New |
| `cbe/src/cbe/runtime/claim_expansion.py` | Truncated-geometric $\alpha$-spending (`round_alpha_budget`), directional Holm-Bonferroni step-down (`evaluate_holm_claims`), content-hashed `VerifiedClaimEnvelope` + monotonic ratchet (`ratchet_claim_envelope`, fallback `S11A_DIAG_NOTE` when forks exhaust), `RegimeACache`, and OT2 negative-outcome routing (`route_ot2_negative_outcome`, keeping `DISCONFIRMED_ON_Y_NEW` out of `ECL`). | New |
| `cbe/src/cbe/runtime/paper_wave_bridge.py` | Bridge wiring `extract`, `bundle_harness`, `claim_expansion`, `falsification_gate`, and `coverage_and_calibration` into `S5`–`S14` (`quarantine_pre_method_leak`, `run_paper_explore_and_falsify`, `run_paper_confirm_y_new`, `evaluate_gate45_with_cache`, `run_paper_method_wave`, `run_s14_deterministic_pre_audit`, compact `EvidenceDigest`). | New |

### 7.1 Mathematical Controls

- **Dirichlet log-odds $\zeta$-score (`compute_dirichlet_log_odds`):** Over 2..3-grams extracted from topical twin pairs (cosine `[0.35, 0.92]`, title Jaccard `< 0.80`) with smoothing $\alpha = 0.5$:
  $$\delta_w = \ln\frac{y_{w,A}}{N_A - y_{w,A}} - \ln\frac{y_{w,B}}{N_B - y_{w,B}}, \qquad \zeta_w = \frac{\delta_w}{\sqrt{1/y_{w,A} + 1/y_{w,B}}}$$
  where $y_{w,g} = c_{w,g} + \alpha$ and $N_g = \sum_v y_{v,g}$.
- **Cross-subfield vault boundary:** Candidate operators require `cos_topic < 0.25` and `cos_mechanism > 0.45` from orthogonal venues with `year <= cutoff_year`. `unseal_cross_subfield_operator_vault()` raises `IsolationViolationError` for states `S0`–`S9` and succeeds only from `S9_5_M2M_PREP` onward. Under `benchmark_sealed`, vault writes under `runtime/vault/` are skipped to keep `runtime/vault/` empty.
- **Truncated-geometric $\alpha$-spending (`round_alpha_budget`):** For $r \in \{0, \dots, F_{\max}\}$ (default $F_{\max} = 2$):
  $$\alpha_r = \begin{cases} \alpha_{\text{total}} / 2^{r+1} & r < F_{\max} \\ \alpha_{\text{total}} / 2^{F_{\max}} & r = F_{\max} \end{cases}$$
  so $\sum_{r=0}^{F_{\max}} \alpha_r = \alpha_{\text{total}}$. Each round applies directional screening (`SIGN_REVERSAL_REJECTED` when effect fails `null_margin`) followed by Holm-Bonferroni step-down (`evaluate_holm_claims`).
- **Monotonic claim ratchet (`ratchet_claim_envelope`):** Preserves the content-hashed parent `VerifiedClaimEnvelope` unchanged on `PRIMARY_METRIC_DRIFT`, `PARENT_CLAIM_DEGRADED`, `NO_NEW_VERIFIED_CLAIMS`, or `REGIME_B_NO_GAIN`, returning `RETRY_EXPANSION` while `forks_remaining > 0` and `S11A_DIAG_NOTE` when exhausted. In `fsm.py`, adaptive expansion is opt-in via `claim_expansion_enabled`.

### 7.2 Paper-Mode Fusion JSON Schemas

| Schema (`schema_version`) | Typical Location | Key Fields |
| :--- | :--- | :--- |
| `cbe.v1.cross_subfield_vault` | `runtime/vault/cross_subfield_operators.json` | `query_venue`, `cutoff_year`, `operator_count`, `operators` (`paper_id`, `title`, `venue`, `year`, `domain`, `tier`, `cos_topic`, `cos_mechanism`, `shared_mechanism_terms`) |
| `cbe.v1.confirm_registry` | `<cluster_dir>/probe/confirm_registry.json` (`S5–S9`); `<cluster_dir>/scale/confirm_registry.json` (`S13`) | `explore_uids`, `confirm_by_round` (sorted `1e-9`-quantized SHA-256 `row_uid` sets) |
| `cbe.v1.static_vault` | Caller-specified (e.g., `<cluster_dir>/static_vault.json`) | `n_samples`, `seed`, `slices` (`explore`, `confirm_r0`, `confirm_r1`, `confirm_r2`), `consumed_rounds` (60/20/10/10 `O_CREAT\|O_EXCL` split with per-round `.unsealed` marker) |
| `cbe.v1.regime_a_cache` | `caches/domain1_proposal_check/regime_a_cache.json` | `entries` mapping `<cluster_id>:<anchor_sha256>` to cached Gate 4.5 Regime A records |
| `cbe.v1.verified_claim_envelope` | `<cluster_dir>/verified_envelope.json` | `cluster_id`, `primary_metric_sha256`, `round_r`, `claims` (`claim_id`, `effect`, `p_value`, `artifact_sha256`, `round_r`), `gate45_score`, `envelope_sha256` |
| `cbe.v1.evidence_digest` | `<cluster_dir>/probe/evidence_digest.json` (`S5–S9`); `<cluster_dir>/scale/evidence_digest.json` (`S13`) | Bounded (`<= 4200` bytes) digest with `stage` plus stage summary fields (`gate_b_state`, `mdl_passed`, `mdl_gain_bps`, `mean_improvement`, `p_value`, `alpha_r`, `early_accept`, `claim_id`, `round_r`, `passed`, `directional_effect`, `ks_shift`, `metrics_sha256`, `commit_sha256`, `artifact_sha256`; sets `truncated: true` if trimmed) |

Supporting schemas reused from the shared falsification and quarantine layers: `cbe.v1.wave_commitment` (`claim_id`, `round_r`, `metric_fn_sha256`, `inequality_direction`, `null_margin_tau0`, `bundle_sha256`, `x_confirm_sha256`, `n_confirm`, `confirm_seed_sha256`, `commitment_sha256`, written via `O_CREAT|O_EXCL`) and `cbe.v1.deferred_method_quarantine` (`filename`, `bundle_sha256`, `match_count`, `token_types`, `line_numbers`, `quarantined_source`, `event_summary` with zero plaintext leaked to `events.jsonl`).

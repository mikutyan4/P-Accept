---
name: p-accept
description: >-
  Estimate a research paper's calibrated acceptance probability P(Accept) at a
  target academic conference (ICLR, NeurIPS, ICML, ISCA, ASPLOS, MICRO, HPCA,
  CVPR, ACL, OSDI, SOSP, MICCAI, etc.) using blind, offline, peer-anchored comparative
  ranking against ~10 prior-year accepted papers. Trigger whenever the user asks
  to estimate acceptance probability, predict whether a paper will get accepted,
  benchmark a draft against a venue's bar, or run a blind peer-anchored review.
---

# P-Accept v3.0: Calibrated Paper Acceptance Verification

Estimate a manuscript's **calibrated acceptance probability $P(\text{Accept})$** at any target academic venue by eliminating the three failure modes of naive LLM-as-a-Reviewer:
1. **Model Scoring Bias** → neutralized via **Peer-Anchored Comparative Ranking** against $K=10$ same-field prior-year accepted papers plus **Direct Full-Paper Advocate + Skeptic Pairwise Verification** against 3 stratified accepted anchors (`#2 / #5 / #8`).
2. **Ownership & Sycophancy Bias** → eliminated via **Strict Blind Preprocessing** (70k full-paper text + blind-masked interior page montages stripping Page 0, headers/footers, author blocks, venues, copyright, awards, URLs, and terminal sections) + **Strict Offline Isolation** (zero web search / zero external lookups).
3. **Uncalibrated Probability Distributions & Cross-Venue Noise** → grounded via an **OpenReview-Calibrated Bayesian Prior-Odds + Arbuzov et al. (2026) Venue Review-Noise Model** reporting de-noised **Oracle Consensus Merit $P(\text{Accept})$** alongside the noisy Single-Shot Committee Lottery $P_{\text{1-shot}}$.

---

## MANDATORY PROTOCOL — DO NOT MODIFY WITHOUT EXPLICIT USER PERMISSION

AI agents executing this skill **MUST** follow the Standard Protocol verbatim. The CLI enforces these rules programmatically (exiting with code `2` on any unauthorized deviation) and stamps a tamper-visible **Protocol Compliance Receipt** onto Page 1 of every PDF, Markdown, and JSON report.

**Standard Protocol Requirements (all required by default):**
- **Reference Pool Size:** **`K >= 10`** unique, valid (`>= 4` pages) accepted papers from the target venue's prior year (never duplicate PDFs, never include the candidate).
- **Same-Field Relevance:** **`--ref-selection topic_matched`** — you MUST actively search for and select **same-field** prior-year accepted papers matching the candidate's subfield (validated by TF-IDF relevance audit).
- **Full Pipeline Integrity:** **`M >= 3`** blind permutations (`--permutations 3`), **`--pipeline v2`**, **vision ON**, **independent KV-cached aspect forks ON**, **bidirectional `A/B + B/A` pairwise verification ON**, **Arbuzov venue noise scaling ON**, and **strict offline blinding ON**.
- **Output Deliverable:** Always generate and present the **Dashboard PDF Review Report** (`<out>.pdf`, created automatically alongside `.md` and `.json`).

**Strictly Forbidden Agent Shortcuts:**
1. **NEVER** reduce `K < 10` or `M < 3`, or pass `--no-vision`, `--no-pairwise`, `--no-swap-pairwise`, `--joint-dims`, `--pipeline v1`, `--ref-selection random`, or `--no-noise-scaling` without asking the user first and receiving explicit approval.
2. **NEVER** skip searching for same-field accepted papers, and **NEVER** fill `--refs-dir` with random arXiv preprints, workshop papers, unverified drafts, or off-topic papers just to satisfy `K = 10`.
3. **NEVER** pass `--allow-nonstandard-protocol` or `--allow-weak-model` on your own initiative. Those flags are strictly scoped and require explicit user approval (`--allow-nonstandard-protocol` covers pool/protocol deviations; `--allow-weak-model` covers weak-model or failed runtime sanity overrides), with reasons printed at the top of the report.
4. **NEVER** hand-estimate or fabricate `P(Accept)`, percentiles, or pairwise outcomes outside `p-accept evaluate`.
5. **STOP AND ASK when blocked:** If auto-fetching or local search yields fewer than 10 verified same-field accepted papers (or `p-accept evaluate` exits with code `2` and `[PROTOCOL GUARD — USER PERMISSION REQUIRED]`), **STOP immediately**, show the user how many verified peers were found vs. missing along with `SUGGESTED_PAPERS_TO_DOWNLOAD.md`, and wait for the user's decision before proceeding.

---

## Prerequisites

Ensure the `p-accept` Python package is installed in the workspace (or run from the repository root):

```bash
uv pip install -e .
```

Pick one strict-offline evaluator backend (default `--model auto` respects `P_ACCEPT_MODEL` first, then **respects active non-Codex agent hosts** such as Antigravity / Claude Code / Gemini CLI / Cursor / OpenCode by routing to isolated `host:<model>` subagents instead of silently spending another vendor's local CLI quota; in Codex or standalone terminals it probes `codex:*` → `GEMINI_API_KEY` / `OPENAI_API_KEY` / `OPENROUTER_API_KEY` / `DEEPSEEK_API_KEY` → `claude:*` → local `ollama:*` → `host:subagent`):
- **Cross-vendor quota rule for agents:** Never switch to `--model codex:...` or another vendor's local CLI/API backend from a non-Codex host session without asking the user first.
- **Recommended frontier evaluator models:** **GPT 6.3 Astra**, **GPT 6.2 Sol**, **Gemini 4 Neon**, **Gemini 4 Carbon**, **Opus 5.5**, and **Fable 5.2**.
- `codex:<model>` — Codex CLI with your ChatGPT login (e.g., `codex:gpt-6.3-astra` or `codex:gpt-6.2-sol`; optional 2-model ensemble via `--ensemble-model`; runs in an empty read-only temp dir with `--ignore-user-config`, `web_search="disabled"`, and `model_reasoning_effort="medium"` by default—override via `--reasoning-effort` or `P_ACCEPT_CODEX_REASONING_EFFORT`)
- `openai:<model>`, `gemini:<model>`, `deepseek:<model>` — set `OPENAI_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, or `DEEPSEEK_API_KEY`
- `ollama:<model>` — local model
- `host:<model>` — isolated host-subagent mode (automatic default inside Antigravity / Claude Code / Gemini CLI / Cursor / OpenCode sessions, or pass `--model host:<current_model>` explicitly; warn the user if the host session uses a lightweight/fast model rather than a frontier model)

The shipped v2.7 calibrators (`references/calibration_weights.json` Dawes equal-weight Core6 listwise calibrator fitted on $N=200$ topic-matched ICLR 2023 papers + `references/calibration_weights_v25_pairwise_sol.json` equal-weight pairwise calibrator fitted on $N=120$ ICLR 2023 pairwise matchups) were fitted on GPT-6.2-Sol features and transfer zero-shot across models and venues.

---

## 3-Step Workflow

### Step 1 — Assemble the Target Venue Reference Pool (~10 Prior-Year Accepted Papers)

Ask the user for:
- **Candidate manuscript path** (PDF or Markdown)
- **Target venue and year** (e.g., `ICLR 2026`, `ISCA 2026`, `ASPLOS 2026`, `NeurIPS 2025`)
- **Reference papers source** (choose the cleanest option available):

1. **Option A — Preset-First Automatic Same-Field Peer Fetching (Default & Recommended!):**
   P-Accept ships a verified, metadata-only **Preset Conference Catalog** (`data/presets/`, **36 conferences / 55,787 verified accepted main-track papers** across `ICLR`, `NeurIPS`, `ICML`, `COLM`, `AAAI`, `CVPR`, `ICCV`, `ECCV`, `ACL`, `EMNLP`, `KDD`, `ISCA`, `ASPLOS`, `MICRO`, `HPCA`, `DAC`, `OSDI`, `SOSP`, `SIGMOD`, `CHI`, `CCS`, `MICCAI`).
   - Check bundled presets or inspect top-matched verified prior-year peers **before** downloading:
     ```bash
     p-accept presets
     p-accept search-peers --candidate /path/to/my_paper.pdf --venue ICLR --year 2027 --top 15
     # Optionally download the top 10 verified PDFs directly:
     p-accept search-peers --candidate /path/to/my_paper.pdf --venue ICLR --year 2027 --download-dir ./refs_ICLR_2026 --k 10
     ```
   - Or simply omit `--refs-dir` when calling `p-accept evaluate` (or run `p-accept fetch-refs --source auto --venue <V> --year <PRIOR_YEAR> --count 10 --out-dir ./refs_<V>_<PRIOR_YEAR>`): P-Accept **searches our local preset catalog first** via TF-IDF (excluding candidate self-matches and balancing Poster/Spotlight/Oral tiers), fetches **official camera-ready proceedings PDFs first** (`CVF`, `ACL Anthology`, `AAAI`, `USENIX`, `OpenReview` / `api2.openreview.net`), and applies **4 strict arXiv version guards** when falling back to arXiv (title Jaccard $\ge 0.90$ + colon-prefix lock, date-window check, workshop/stub comment rejection with venue-confirmation priority, and venue-aware minimum page count $\ge 7$ pages for full papers / $\ge 5$ for 6-page EDA), stamping each peer's source provenance (`Official PDF` / `arXiv Verified` / `arXiv Preprint` / `Local PDF`) onto the report and Protocol Compliance Receipt before locking into strict offline mode.
   - **Important:** If fewer than 10 open-access same-field PDFs exist online (e.g., paywalled IEEE/ACM venues), P-Accept **stops and asks the user to download them**, printing the exact top-matched prior-year accepted paper titles & DOI links from the preset catalog into `SUGGESTED_PAPERS_TO_DOWNLOAD.md` instead of silently substituting off-topic papers!
   - *(Pass `--ref-selection random` only if you explicitly want venue-wide random peers instead of same-field peers.)*

2. **Option B — Local PDF folder (for paywalled / closed-proceedings venues with few open-access PDFs):**
   ```bash
   p-accept fetch-refs --source local --local-dir /path/to/prior_year_pdfs \
     --venue ISCA --year 2025 --count 10 --out-dir ./refs_ISCA_2025
   ```
   *(For any custom venue not in `references/venues.yaml`, pass `--accept-rate <0.XX>` to `p-accept evaluate`!)*

3. **Option C — Guided Agent Gathering (proceedings sites / DBLP / OpenReview):**
   Gather 10 accepted papers from the target venue's previous year into `./refs_<VENUE>_<PRIOR_YEAR>/*.pdf` **before** entering the offline evaluation step.

> **Important:** Download/collect all reference papers in Step 1 **before** Step 2 begins. Never access the internet during Step 2.

---

### Step 2 — Run Strict Blind Preprocessing & Offline Standard-Protocol Evaluation

Run the end-to-end P-Accept pipeline (this automatically generates the Markdown report, JSON payload, and **Dashboard PDF Review Report**):

```bash
p-accept evaluate \
  --candidate /path/to/my_paper.pdf \
  --refs-dir ./refs_<VENUE>_<PRIOR_YEAR> \
  --venue <VENUE> \
  --year <YEAR> \
  --k 10 \
  --permutations 3 \
  --model auto \
  --out ./p_accept_report.pdf
```

*(Passing `--out ./p_accept_report.pdf` or `--out ./p_accept_report.md` writes all three files: `.pdf`, `.md`, and `.json`. Pass `--lang zh` whenever the user prefers a Chinese PDF report. For high-stakes submissions, you may add `--ensemble-model codex:gpt-6.2-astra` for 2-model ensembling. Do **not** pass shortcut/downgrade flags or `--allow-nonstandard-protocol` unless the user explicitly approves.)*

**If `p-accept evaluate` runs in `host-subagent` mode (exit code `3`):**
1. Never evaluate directly inside the main chat session, and **never** expose candidate filenames, `refs_dir` paths, reference titles, or `sealed_manifest.json` to any subagent.
2. Read the exported `<subagent_dir>/tasks.json` and spawn **one fresh, isolated subagent per task** (passing ONLY that task's `system_prompt`, `user_prompt`, and staged masked `image_paths`, instructing zero web search and zero workspace file reads outside those masked images).
3. Save JSON outputs keyed by `cache_key` (or `task_id`) to `<subagent_dir>/responses.json`, run `p-accept submit-subagent-results --tasks <subagent_dir>/tasks.json --responses <subagent_dir>/responses.json`, and re-run `p-accept evaluate` until exit code `0` (covering Stage 1 and Stage 2 waves).

**What P-Accept enforces automatically:**
- **Hard Protocol Guard & Reference Pool Audit (`protocol.py`):** Refuses to run with `< 10` unique valid peers, `< 3` permutations, random/off-topic reference pools, or disabled vision/pairwise/aspect-fork checks unless the user explicitly approves `--allow-nonstandard-protocol "<reason>"`. Rejects duplicate PDFs, `< 4`-page non-papers, and candidate self-inclusion, and embeds a tamper-visible **Protocol Compliance Receipt** into every `.pdf`, `.md`, and `.json` output.
- **Evaluator Sanity Check & Peer Alignment (`sanity.py`):** Pre-flight checks block known lightweight, distilled, or `<30B` models (requiring explicit user `--allow-weak-model "<reason>"` to override) and tag uncatalogued/opaque specs `unverified`. Right after Stage B (before Stage C), runtime scoring computes blind concordance $C_{\text{tier}}$, Somers' $D$, and a permutation $p$-value over available `Award > Oral > Spotlight > Poster/Main` pairs while leaving Stage 1 sampling untouched: Stage 1 concordance `<35%` ($\ge 6$ pairs) halts before Stage C, `<55%` warns, single-tier pools report `insufficient_tiers` (`UNVERIFIED`), and Stage 2 alignment is advisory.
- **Zero-Leakage Shuffled Blinding & Cohort Length Equalization (`blind.py`):** Cryptographically shuffles candidate + references into identical opaque `Paper_01..Paper_N` IDs and `doc_01..doc_N/page_m*.jpg` montage paths, automatically caps text & visual page-montage budgets to the target venue's reference format (so a 13-page draft never overwhelms 6-page DAC/ASP-DAC peers), enforces PDF/Markdown modality symmetry, and runs an **automated leakage audit** plus Stage A runtime guards.
- **Strict Offline Isolation & Content-Hashed Cache:** Zero tools, web search disabled, `:online` rejected; unchanged peer dossiers are cached by SHA-256 content hash (`~/.cache/p-accept/eval_cache.jsonl`) while revised drafts auto-invalidate.
- **Four-Stage Comparative Architecture:**
  - *Stage A (Parallel Forensic Audit):* Full-paper + blind-masked 2×2 interior visual audit capturing `fatal_flaw_severity` and `champion_strength` with explicit anti-clarity-tax guidance.
  - *Stage B (KV-Cached Read-Then-Fork Independent Aspect Ranking):* $M=3$ shuffled cohorts; each permutation warms the server-side KV cache with the shared dossier prefix (`overall` fork) then fans out 5 isolated aspect forks (`novelty`, `methodology`, `experiments`, `clarity`, `veto_resistance`) in parallel—preventing cross-aspect LLM balancing without 6× prefill cost—aggregated via Plackett-Luce MLE.
  - *Stage C (Parallel Bidirectional `A/B + B/A` Pairwise Verification):* Direct full-paper head+tail (25k char) Advocate + Skeptic matchups against 3 stratified accepted anchors (`#2 / #5 / #8`) run in **both** orientations concurrently (exact zero position bias; order-flips scored as `0.5` ties), fused via $\alpha_{\text{pw}} = 0.35$.
  - *Stage D (Prior-Odds + Arbuzov Noise + Oracle De-Attenuation & Veto Guard):* Adjusts LLRs by $\gamma_v = \sqrt{(\sigma_{\text{AI}}^2 + v_{\text{tr}}/m_{\text{tr}})/(\sigma_{\text{AI}}^2 + v_v/m_v)}$ across 19 built-in venues (`references/venues.yaml`) or any custom `--accept-rate`, applies forward-year recency-drift correction (`-0.45` logit vs. prior-year peers; `0.0` for same-year pools), propagates finite-$K$/permutation/bootstrap uncertainty into a 90% CI, de-attenuates committee lottery noise $v_v/m_v$ so the headline reported $P(\text{Accept})$ reflects **Oracle Consensus Merit** ($P(s^* > \tau^* \mid \hat{s})$, preserving $\mathbb{E}[P(\text{Accept})] = \pi_v$) while showing the noisy single-shot lottery probability $P_{\text{1-shot}}$ alongside, and maps to tightened veto-guarded Positioning tiers.
  - *Stage 2 (Automatic Parallel Best-Paper + Oral / Nominees Standing — Only for `Accept` / `Strong Accept`):* Whenever Stage 1 ends at **Accept** or **Strong Accept**, tell the user clearly: *"Your paper has a strong chance of acceptance, so we are taking a little extra time in parallel to assess its standing among 10 top-tier papers from `<Venue> <PriorYear>`."* P-Accept automatically reuses the exact same parallel blind Stage A+B+C protocol against `K = 10` disjoint top-tier peers—reserving up to `--oral-awards 3` slots for verified official Best / Outstanding / Honorable Mention papers + `7` same-field Orals/Spotlights on AI venues, or expanding up to `6` verified Best Papers & Best Paper Nominees + disjoint same-field accepted peers on award-only architecture/systems venues (`ISCA`, `MICRO`, `ASPLOS`, `HPCA`, `OSDI`, `SOSP`)—reporting the draft's **Accepted Score** and blind standing vs. the Best Papers **without recalibrating or changing Stage 1's $P(\text{Accept})$**. When Stage 2 is scored, retaining the **Strong Accept** positioning label also requires **Stage 2 Accepted Score > 50%** (papers clearing the Stage 1 Strong Accept probability bar with Stage 2 score $\le 50\%$ are capped at **Accept**, with $P(\text{Accept})$ untouched). If Stage 2 is `unavailable`, `disabled` or `failed`, the Stage 1 label is kept and the report shows the Stage 2 status in place of a score. Use `--oral-refs-dir` for a local folder (local PDFs are auto-matched against bundled preset awards/nominees) or `--no-oral` to skip.

---

### Step 3 — Deliver the Two-Part PDF Report & Actionable Diagnostics

Read the generated `p_accept_report.md` (and `.json`), verify that `p_accept_report.pdf` was generated (or re-render anytime with `p-accept render-pdf p_accept_report.json --lang en|zh --out p_accept_report.pdf`; if the user asked in Chinese, pass `--lang zh` and optionally translate the Part II dossier/pairwise prose into natural Chinese in a localized JSON before rendering so the entire PDF reads in cohesive Chinese), and present to the user:
1. **Dashboard PDF Review Report:** Link prominently to the generated `p_accept_report.pdf` (plus `.md` and `.json`), confirm the **Protocol Compliance Receipt** (`STANDARD PROTOCOL VERIFIED`, exact `K`, `M`, and mean same-field similarity), and report the **Peer Alignment (Sanity Check)** result (concordance, Somers' $D$, permutation $p$-value, or `UNVERIFIED` when no tier contrast exists, plus any `WARN`/`FAIL` banner).
2. **Positioning Verdict & Calibrated Acceptance Probability:** Present the 5-tier venue-calibrated positioning band (**Reject → Borderline Reject → Borderline Accept → Accept → Strong Accept**), headline Oracle Consensus Merit $P(\text{Accept})$ with 90% CI and base-rate lift ratio (plotted directly on the Page-1 `0% → 100%` number line), alongside the Single-Shot Committee Lottery $P_{\text{1-shot}}$, listwise/pairwise breakdown, and Arbuzov noise multiplier $\gamma_v$. When Stage 2 ran, also report the draft's **Accepted Score** (percentile, mean rank `#X.X/11`, exact basket mix e.g. `3 Best/Award + 7 Oral`, blind standing vs. the Best Papers, and `#2/#5/#8` top-tier anchor duels) while keeping Stage 1's $P(\text{Accept})$ untouched.
3. **Peer-Anchored Dimension Profile:** Mean rank and peer percentile vs. prior-year accepted papers across **Novelty, Methodology, Experiments, Clarity, Veto Resistance, and Overall Merit**.
4. **Direct Head-to-Head Pairwise Verdicts:** Win/tie/loss outcomes and Advocate/Skeptic verdict summaries against the `#2`, `#5`, and `#8` accepted anchors.
5. **Actionable Revision Priorities:** Concrete strengths where the draft beats accepted peers, the specific technical/empirical gaps hurting its standing, and the **top 3 highest-leverage revisions** before submission.

---

## Honest Limits (tell the user)

- Peer review itself has substantial irreducible noise near the decision cutoff (Arbuzov et al., 2026: even top-10% ICLR papers face ~15–25% single-shot rejection). A strong paper realistically lands in the **45%–75%** range rather than 95%+.
- On held-out unfiltered ICLR 2025 ($N=184$), v2.5 achieves strict 6-tier monotonicity (`Desk-Rej 21.5% < Withdrawn 33.9% < Reject 37.4% < Poster 43.1% < Spotlight 47.6% < Oral 58.6%`), Spearman $\rho = 0.493$ ($p = 1.1 \times 10^{-12}$), and `ECE 0.106`.
- On zero-shot Computer Architecture (`ISCA/ASPLOS/MICRO/HPCA`, $N=45$), v2.5 separates Best Papers from regular accepted papers at **`AUROC 0.804`** ($p = 0.00051$; `0.773` on 2026 post-cutoff only) with zero architecture retraining, though 15 award papers still carry CI width `[0.64, 0.94]`.
- Treat the output as a calibrated, peer-anchored second opinion with a 90% confidence interval—not an oracle verdict.

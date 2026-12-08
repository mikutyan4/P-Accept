---
name: p-accept
description: >-
  Estimate a research paper's calibrated acceptance probability P(Accept) at a
  target academic conference (ICLR, NeurIPS, ICML, ISCA, ASPLOS, MICRO, HPCA,
  CVPR, ACL, OSDI, SOSP, etc.) using blind, offline, peer-anchored comparative
  ranking against ~10 prior-year accepted papers. Trigger whenever the user asks
  to estimate acceptance probability, predict whether a paper will get accepted,
  benchmark a draft against a venue's bar, or run a blind peer-anchored review.
---

# P-Accept v2.5: Calibrated Paper Acceptance Verification

Estimate a manuscript's **calibrated acceptance probability $P(\text{Accept})$** at any target academic venue by eliminating the three failure modes of naive LLM-as-a-Reviewer:
1. **Model Scoring Bias** → neutralized via **Peer-Anchored Comparative Ranking** against $K=10$ prior-year accepted papers plus **Direct Full-Paper Advocate + Skeptic Pairwise Verification** against 3 stratified accepted anchors (`#2 / #5 / #8`).
2. **Ownership & Sycophancy Bias** → eliminated via **Strict Blind Preprocessing** (70k full-paper text + blind-masked interior page montages stripping Page 0, headers/footers, author blocks, venues, copyright, awards, URLs, and terminal sections) + **Strict Offline Isolation** (zero web search / zero external lookups).
3. **Uncalibrated Probability Distributions & Cross-Venue Noise** → grounded via an **OpenReview-Calibrated Bayesian Prior-Odds + Arbuzov et al. (2026) Venue Review-Noise Model** that transfers zero-shot to any venue using its acceptance rate $\pi_v$ and review-committee noise parameters $(v_v, m_v)$.

---

## Prerequisites

Ensure the `p-accept` Python package is installed in the workspace (or run from the repository root):

```bash
uv pip install -e .
```

Pick one strict-offline evaluator backend (all run with zero tools and no web search):
- `codex:<model>` — Codex CLI with your ChatGPT login (default `codex:gpt-6.2-sol`; optional 2-model ensemble via `--ensemble-model codex:gpt-6.2-astra`; runs in an empty read-only temp dir with `web_search="disabled"`)
- `openai:<model>`, `gemini:<model>`, `deepseek:<model>` — set `OPENAI_API_KEY`, `GEMINI_API_KEY`, or `DEEPSEEK_API_KEY`
- `ollama:<model>` — local model

The shipped v2.5 calibrators (`references/calibration_weights.json` fitted on $N=400$ unbiased ICLR 2023 full-body papers + `references/calibration_weights_v25_pairwise_sol.json` tier-debiased standalone pairwise calibrator) were fitted on GPT-6.2-Sol features and transfer zero-shot across models and venues.

---

## 3-Step Workflow

### Step 1 — Assemble the Target Venue Reference Pool (~10 Prior-Year Accepted Papers)

Ask the user for:
- **Candidate manuscript path** (PDF or Markdown)
- **Target venue and year** (e.g., `ICLR 2026`, `ISCA 2026`, `ASPLOS 2026`, `NeurIPS 2025`)
- **Reference papers source** (choose the cleanest option available):

1. **Option A — Automatic Same-Field Peer Fetching (Zero Manual Setup — Default!):**
   Simply omit `--refs-dir` when calling `p-accept evaluate`, or run:
   ```bash
   p-accept fetch-refs --source auto --venue ICLR --year 2025 \
     --count 10 --topic "<subfield keywords>" --out-dir ./refs_ICLR_2025
   ```
   P-Accept automatically extracts the candidate's subfield keywords, queries **OpenAlex** (primary main conference track only) + **arXiv fallback**, filters by TF-IDF abstract similarity so you get **same-field peers** (never apples-to-pears unrelated subfields), and *then* enters strict offline mode.
   - **Important:** If fewer than enough open-access same-field PDFs exist online (common for paywalled IEEE/ACM venues like ISCA/MICRO/DAC), P-Accept **stops and asks the user to download them**, printing the exact closest prior-year accepted paper titles & DOI links into `SUGGESTED_PAPERS_TO_DOWNLOAD.md` instead of silently substituting off-topic papers!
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

### Step 2 — Run Strict Blind Preprocessing & Offline v2.5 Evaluation

Run the end-to-end P-Accept v2.5 pipeline:

```bash
p-accept evaluate \
  --candidate /path/to/my_paper.pdf \
  --refs-dir ./refs_<VENUE>_<PRIOR_YEAR> \
  --venue <VENUE> \
  --year <YEAR> \
  --k 10 \
  --permutations 3 \
  --model codex:gpt-6.2-sol \
  --checkpoint ./p_accept_cache.jsonl \
  --out ./p_accept_report.md
```

*(For maximum accuracy on high-stakes submissions, add `--ensemble-model codex:gpt-6.2-astra` for 2-model ensembling. Useful optional flags: `--ref-selection random` for venue-wide peers, `--joint-dims` for legacy single-call 6-dim ranking, `--no-swap-pairwise` for single-order Stage C, `--recency-offset 0.0` for same-year pools, `--no-cache` to bypass `~/.cache/p-accept/eval_cache.jsonl`, or `--no-vision` / `--no-pairwise` for quick draft checks.)*

**What v2.5 enforces automatically:**
- **Zero-Leakage Shuffled Blinding & Cohort Length Equalization (`blind.py`):** Cryptographically shuffles candidate + references into identical opaque `Paper_01..Paper_N` IDs and `doc_01..doc_N/page_m*.jpg` montage paths, automatically caps text & visual page-montage budgets to the target venue's reference format (so a 13-page draft never overwhelms 6-page DAC/ASP-DAC peers), enforces PDF/Markdown modality symmetry, and runs an **automated leakage audit** plus Stage A runtime guards.
- **Strict Offline Isolation & Content-Hashed Cache:** Zero tools, web search disabled, `:online` rejected; unchanged peer dossiers are cached by SHA-256 content hash (`~/.cache/p-accept/eval_cache.jsonl`) while revised drafts auto-invalidate.
- **Four-Stage Comparative Architecture:**
  - *Stage A (Parallel Forensic Audit):* Full-paper + blind-masked 2×2 interior visual audit capturing `fatal_flaw_severity` and `champion_strength` with explicit anti-clarity-tax guidance.
  - *Stage B (KV-Cached Read-Then-Fork Independent Aspect Ranking):* $M=3$ shuffled cohorts; each permutation warms the server-side KV cache with the shared dossier prefix (`overall` fork) then fans out 5 isolated aspect forks (`novelty`, `methodology`, `experiments`, `clarity`, `veto_resistance`) in parallel—preventing cross-aspect LLM balancing without 6× prefill cost—aggregated via Plackett-Luce MLE.
  - *Stage C (Parallel Bidirectional `A/B + B/A` Pairwise Verification):* Direct full-paper head+tail (25k char) Advocate + Skeptic matchups against 3 stratified accepted anchors (`#2 / #5 / #8`) run in **both** orientations concurrently (exact zero position bias; order-flips scored as `0.5` ties), fused via $\alpha_{\text{pw}} = 0.35$.
  - *Stage D (Prior-Odds + Arbuzov Noise + Recency & Veto Guard):* Adjusts LLRs by $\gamma_v = \sqrt{(\sigma_{\text{AI}}^2 + v_{\text{tr}}/m_{\text{tr}})/(\sigma_{\text{AI}}^2 + v_v/m_v)}$ across 18 built-in venues (`references/venues.yaml`) or any custom `--accept-rate`, applies forward-year recency-drift correction (`-0.25` vs. prior-year peers), propagates finite-$K$/permutation/bootstrap uncertainty into a 90% CI, and maps to tightened veto-guarded Positioning tiers (`Accept ≥ +0.65`, `Strong Accept ≥ +1.40` LLR).

---

### Step 3 — Present the Calibrated Report & Actionable Diagnostics

Read the generated `p_accept_report.md` (and `.json`) and present to the user:
1. **Positioning Verdict & Calibrated Acceptance Probability:** Present the 5-tier venue-calibrated positioning band (**Reject → Borderline Reject → Borderline Accept → Accept → Strong Accept**), calibrated $P(\text{Accept})$ with 90% CI, base-rate lift ratio (e.g., `1.72×` venue prior $\pi_v$), listwise/pairwise breakdown, and Arbuzov noise multiplier $\gamma_v$.
2. **Peer-Anchored Dimension Profile:** Mean rank and peer percentile vs. prior-year accepted papers across **Novelty, Methodology, Experiments, Clarity, Veto Resistance, and Overall Merit**.
3. **Direct Head-to-Head Pairwise Verdicts:** Win/loss outcomes and Advocate/Skeptic verdict summaries against the `#2`, `#5`, and `#8` accepted anchors.
4. **Actionable Revision Priorities:** Concrete strengths where the draft beats accepted peers, the specific technical/empirical gaps hurting its standing, and the **top 3 highest-leverage revisions** before submission.

---

## Honest Limits (tell the user)

- Peer review itself has substantial irreducible noise near the decision cutoff (Arbuzov et al., 2026: even top-10% ICLR papers face ~15–25% single-shot rejection). A strong paper realistically lands in the **45%–75%** range rather than 95%+.
- On held-out unfiltered ICLR 2025 ($N=184$), v2.5 achieves strict 6-tier monotonicity (`Desk-Rej 21.5% < Withdrawn 33.9% < Reject 37.4% < Poster 43.1% < Spotlight 47.6% < Oral 58.6%`), Spearman $\rho = 0.493$ ($p = 1.1 \times 10^{-12}$), and `ECE 0.106`.
- On zero-shot Computer Architecture (`ISCA/ASPLOS/MICRO/HPCA`, $N=45$), v2.5 separates Best Papers from regular accepted papers at **`AUROC 0.804`** ($p = 0.00051$; `0.773` on 2026 post-cutoff only) with zero architecture retraining, though 15 award papers still carry CI width `[0.64, 0.94]`.
- Treat the output as a calibrated, peer-anchored second opinion with a 90% confidence interval—not an oracle verdict.

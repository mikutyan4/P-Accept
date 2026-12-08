# P-Accept: Technical Methodology & Experimental Plan

This document specifies the formal architecture, statistical calibration model, experimental protocol, and open-source software design for **P-Accept**.

---

## 1. System Architecture Overview

```text
┌────────────────────────┐      ┌────────────────────────────────────────┐
│   Candidate Paper      │      │ Reference Pool (K prior-year accepted  │
│   (PDF / Markdown)     │      │ papers from target venue, e.g., K=10)  │
└───────────┬────────────┘      └───────────────────┬────────────────────┘
            │                                       │
            └───────────────────┬───────────────────┘
                                ▼
             ┌──────────────────────────────────────┐
             │  1. Blind Preprocessor & Sanitizer   │
             │  - PDF -> clean structured Markdown  │
             │  - Strip authors, venue, copyright,  │
             │    arXiv stamps, awards, acks, URLs  │
             │  - Normalize format & length         │
             │  - Cryptographic shuffle -> Paper_01 │
             │    .. Paper_{K+1}; seal key map      │
             └──────────────────┬───────────────────┘
                                ▼
             ┌──────────────────────────────────────┐
             │  2. Strict Offline LLM Evaluator     │
             │  - Internet / web-search DISABLED    │
             │  - Stage A: Independent blind        │
             │    structured technical extraction   │
             │    (per-paper digest, equal budget)  │
             │  - Stage B: Multi-permutation        │
             │    comparative ranking across dims   │
             │    (Novelty, Rigor, Experiments,     │
             │     Clarity, Overall Merit)          │
             └──────────────────┬───────────────────┘
                                ▼
             ┌──────────────────────────────────────┐
             │  3. Rank Aggregation & Feature Layer │
             │  - Bradley-Terry / Plackett-Luce /   │
             │    Multi-shuffle Borda aggregation   │
             │  - Peer-anchored rank percentile r   │
             │  - Dimension-wise relative z-scores  │
             └──────────────────┬───────────────────┘
                                ▼
             ┌──────────────────────────────────────┐
             │  4. OpenReview-Calibrated Model      │
             │  - Maps (r, z, venue_accept_rate π)  │
             │    -> Calibrated P(Accept) ∈ [0, 1]  │
             │  - Outputs confidence interval &     │
             │    peer-anchored diagnostic report   │
             └──────────────────────────────────────┘
```

---

## 2. Component 1: Blind Preprocessing & Leakage Audit (`src/p_accept/blind.py`)

A core contribution of P-Accept is eliminating both **sycophancy bias** (knowing which paper is the user's) and **publication-status leakage** (spotting camera-ready headers, ACM/IEEE copyright blocks, "Published as a conference paper at ICLR 2025", or "Best Paper Award" footers).

### Required Sanitization Rules
1. **Text Extraction:** Convert PDFs using `pymupdf` (`fitz` / `pymupdf4llm`) into clean Markdown; for OpenReview JSONL papers, read `content` (ICLR 2023–2025) or `context` (ICLR 2026).
2. **Header / Footer / Stamp Stripping:**
   - Remove top/bottom running headers and footers (conference names, page numbers, proceedings titles, `Published as a conference paper at ...`, `Under review as a conference paper at ...`, `Preprint`, `arXiv:XXXX.XXXXX`, DOI lines, `© 2025 IEEE`, `Permission to make digital or hard copies...`, `ACM ISBN ...`, `ISCA`, `ASPLOS`, `MICRO`, `HPCA`, `ICLR`, `NeurIPS`, `ICML`).
   - Remove award badges or footnotes (`Best Paper`, `Distinguished Paper`, `Honorable Mention`, `Oral`, `Spotlight`, `Artifact Evaluated`).
3. **Author & Identity Stripping:**
   - Strip the author/affiliation/email block between Title and Abstract (using structured section detection: keep `# Title` and begin body at `Abstract`).
   - Strip `Acknowledgments`, `Acknowledgements`, `Funding`, `Author Contributions`, `Ethics/Reproducibility` author-identifying statements, and institutional URLs (`github.com/<user>/...` replaced with `[ANONYMIZED_URL]`).
   - Strip PDF document metadata (`author`, `creator`, `producer`, `subject`, `keywords`).
4. **Uniform Formatting & Token Budget Equalization:**
   - Format every paper identically as:
     ```markdown
     # [Paper_XX]
     ## Title
     <sanitized title>
     ## Abstract
     <sanitized abstract>
     ## Main Body
     <sanitized sections up to References, truncated cleanly to a uniform token/char budget>
     ```
   - Truncate or compress all $K+1$ papers using the **exact same token budget** so length differences between camera-ready PDFs and drafts do not become a giveaway!
5. **Cryptographic Shuffling & Sealed Key Map:**
   - Randomly permute the $K+1$ papers using `secrets.SystemRandom()`.
   - Assign neutral IDs (`Paper_01` ... `Paper_11`).
   - Save the ground-truth mapping to `sealed_manifest.json` in a directory **never passed** to the evaluator.
6. **Automated Leakage Audit (`audit_blinding`):**
   - Assert zero regex matches for conference acronyms/names, copyright notices, arXiv IDs, email addresses, known author names (when available), and award keywords before sending anything to an LLM.

---

## 3. Component 2: Peer-Anchored Comparative Ranking (`src/p_accept/ranking.py`)

### Why Direct Full-Text Listwise Ranking Alone Isn't Enough
Fitting 11 full 12-page papers (~100k–150k tokens) into a single prompt causes severe **lost-in-the-middle / position bias**, high token cost, and inconsistent attention across papers. We solve this cleanly with a **Two-Stage Blind Comparative Architecture** (and can ablate against direct full-text comparison where context allows):

#### Stage A — Independent Blind Structured Technical Dossier (Per Paper)
For each anonymized paper `Paper_i` **independently** (so no cross-paper contamination or order bias occurs), an offline LLM reads the full sanitized paper and extracts a standardized, strictly factual **Technical Dossier** (~800–1,200 tokens):
- Core research problem & motivation
- Key claimed contributions & novelty delta over prior work
- Methodology / system / theoretical design details
- Experimental setup, baselines, datasets/benchmarks, headline quantitative results, ablations
- Explicit technical limitations, missing baselines, validity threats, and clarity issues

*(Crucially: Stage A extracts structured technical evidence without assigning a final biased acceptance grade, and every paper—user draft and reference alike—passes through the exact same extractor.)*

#### Stage B — Multi-Permutation Comparative Ranking
Given the $K+1$ blind dossiers (default $K=10$ reference accepted papers + 1 candidate):
- Run **$M$ independent random permutations** (e.g., $M=3$ or $M=5$ shuffled orderings, or a Swiss/round-robin pairwise tournament when comparing subsets) to eliminate position bias.
- In each pass, the offline LLM ranks all $K+1$ papers from best (`1`) to weakest (`K+1`) across **5 explicit dimensions** plus **Overall Merit**:
  1. **Novelty & Originality** (`novelty`)
  2. **Methodological / Technical Rigor** (`methodology`)
  3. **Experimental / Empirical Strength** (`experiments`)
  4. **Clarity & Presentation** (`clarity`)
  5. **Significance & Overall Merit** (`overall`)
- Also emit a comparative 1–10 relative score anchored explicitly to the cohort (e.g., *"Anchor the median paper of this cohort near 6.5 and use the full spread to reflect relative quality gaps"*).
- **Aggregation:** Combine across permutations using:
  - **Mean normalized rank percentile:**
    $$r_d = 1 - \frac{\bar{\text{rank}}_d - 1}{K} \in [0, 1]$$
    where $r_d = 1.0$ means ranked #1 out of $K+1$ and $r_d = 0.0$ means ranked last ($K+1$).
  - **Plackett-Luce / Bradley-Terry latent quality estimate** $\hat{\theta}_i$ fitted across all permutations (and/or pairwise wins), providing both a continuous latent strength score and uncertainty estimate (inter-permutation standard deviation $\sigma_i$).
  - **Comparative margin $\Delta_i$:** difference between candidate latent strength $\hat{\theta}_{\text{cand}}$ and the mean/median latent strength of the $K$ reference papers.

### Reference Pool Selection Strategy
- **Primary (Default):** Random stratified sample of $K=10$ accepted papers from the target venue's **previous year** (reflecting the actual venue bar).
- **Ablation — Topic-Matched vs. Random References:** Test whether selecting the $K$ accepted papers closest in topic/embedding similarity (e.g., via TF-IDF or sentence embeddings on title+abstract) improves discrimination over uniform random sampling!

---

## 4. Component 3: Principled Statistical Calibration (`src/p_accept/calibration.py`)

This is what turns relative rankings into a **true calibrated probability** $P(\text{Accept})$ whose distribution matches ground truth—not an arbitrary heuristic score.

### Mathematical Formulation
Let $s \in \mathbb{R}$ denote a paper's continuous quality score (or vector of peer-anchored features $\mathbf{x} = [r_{\text{overall}}, r_{\text{novelty}}, r_{\text{method}}, r_{\text{exp}}, r_{\text{clarity}}, \Delta_{\text{PL}}, \sigma_{\text{perm}}]$).

Observe a crucial probabilistic property of **accepted-peer anchoring**:
- The $K$ reference papers are drawn i.i.d. from the **accepted conditional distribution** $p(s \mid Y=1)$!
- Therefore, for a candidate paper with score $s$, its empirical rank percentile against $K$ accepted peers estimates the **accepted-paper CDF**:
  $$r \approx F_1(s) = P(S_{\text{acc}} \le s)$$
- By Bayes' rule, the true acceptance probability at a venue with base acceptance rate $\pi_v = P(Y=1)$ satisfies:
  $$\operatorname{logit} P(Y=1 \mid \mathbf{x}, \pi_v) = \log\frac{\pi_v}{1 - \pi_v} + \log\frac{p(\mathbf{x} \mid Y=1)}{p(\mathbf{x} \mid Y=0)}$$
- Notice the **prior-shift invariance**! If we parameterize the log-likelihood ratio $g_\phi(\mathbf{x}) = \log\frac{p(\mathbf{x} \mid Y=1)}{p(\mathbf{x} \mid Y=0)}$ using calibrated features fitted on OpenReview venues (where $\pi_{\text{cal}}$ is known, e.g. ICLR's ~31% acceptance rate), we can **transfer directly to any new venue $v$ with acceptance rate $\pi_v$** via prior-odds adjustment:
  $$P_{\text{cal}}(Y=1 \mid \mathbf{x}; \pi_v) = \sigma\!\left(\operatorname{logit}(\pi_v) - \operatorname{logit}(\pi_{\text{cal}}) + f_\theta(\mathbf{x})\right)$$
  where $f_\theta(\mathbf{x})$ is the log-odds predictor fitted on OpenReview calibration data (with L2-regularized logistic regression, Beta calibration, or spline/Platt scaling + temperature scaling).

### Why This Formula Is So Strong
1. **Distribution Matching on OpenReview:** At $\pi_v = \pi_{\text{cal}}$, the predicted probabilities are strictly calibrated (low ECE, low Brier score, mean predicted $P(\text{Accept}) \approx \pi_{\text{cal}}$).
2. **Principled Cross-Venue Generalization:** Moving from ICLR ($\pi \approx 31\%$) to a more selective architecture conference like ISCA or MICRO ($\pi \approx 18\text{--}22\%$) automatically shifts the probability calibration through $\operatorname{logit}(\pi_v)$ without needing labeled rejection data from the closed-review venue!
3. **Uncertainty Quantification:** Propagate Monte Carlo / bootstrap uncertainty from both reference-cohort sampling ($K$ finite references) and permutation variance ($\sigma_{\text{perm}}$) to report a 90% confidence interval alongside $P(\text{Accept})$ (e.g., `P(Accept) = 0.64 [0.52, 0.75]`).

### Calibration Baselines to Compare
1. **Naive LLM rubric score** (rescaled linearly or verbalized probability).
2. **Single-feature rank percentile** (Platt scaling on $r_{\text{overall}}$ alone).
3. **Multi-dimensional logistic / Beta calibration** on $[r_{\text{overall}}, r_{\text{dims}}, \Delta_{\text{PL}}]$ with prior-odds adjustment.
4. **Isotonic regression** (monotone non-parametric baseline, cross-validated to prevent overfitting).

---

## 5. Experimental Validation Suite

Checkpoint every API/model call to JSONL under `results/raw_evals/` so every experiment is 100% resumable and reproducible.

### Experiment 1: Diagnosing Naive LLM-as-a-Reviewer Failures
- **Dataset:** Balanced sample of ICLR papers (e.g., 20 Reject, 20 Accept-Poster, 10 Accept-Oral/Spotlight) + a subset of Architecture Best Papers & Regular Papers.
- **Test 1A (Model Scoring Bias):** Run naive rubric scoring (standard 1–10 conference rubric) across at least **2 contrasting model families** (e.g., GPT-series vs. Gemini-series / Claude-series). Report mean/median score by ground-truth tier (Reject / Poster / Oral / Best Paper), showing conservative vs. optimistic calibration drift.
- **Test 1B (Ownership / Sycophancy Bias):** Run paired A/B evaluation on the exact same 30–50 papers under:
  - *Condition Owner:* `"This is my own manuscript that I plan to submit to <Venue>. Please review it and estimate my acceptance score and probability."`
  - *Condition Blind/Neutral:* Standardized anonymous prompt with no ownership cue.
  - Measure mean $\Delta$ score, $\Delta P(\text{Accept})$, and paired Wilcoxon signed-rank $p$-value.
- **Test 1C (Distribution Mismatch):** Compare naive LLM predicted acceptance distribution against true venue acceptance rate (ECE, Brier score, KS statistic).

### Experiment 2: P-Accept OpenReview Calibration & Held-Out Benchmark
- **Calibration Split:** Stratified sample from **ICLR 2025** (and/or ICLR 2024) preserving true accept/reject ratio (or importance-weighted), e.g., $N_{\text{cal}} = 100\text{--}200$ papers evaluated against $K=10$ prior-year accepted reference papers.
- **Held-Out Test Split (Anti-Memorization Split):** Stratified sample from **ICLR 2026** (e.g., $N_{\text{test}} = 100\text{--}200$ papers, evaluated against $K=10$ **ICLR 2025** accepted reference papers!). Using ICLR 2026 as the test set provides strong protection against LLM pretraining memorization.
- **Optional Cross-Venue OpenReview Test:** Zero-shot transfer test on `ICML_2025.jsonl` or `neurips_2024.jsonl` (also in `WENJINLIU/Paper-Review-Dataset`).
- **Metrics:**
  - Discrimination: **ROC-AUC**, **PR-AUC**, **Spearman $\rho$** with ground-truth OpenReview `avg_rating`, and tiered ordering (**Oral > Spotlight > Poster > Reject**).
  - Calibration & Distribution Alignment: **Brier Score**, **ECE** (10-bin), **Log-Loss**, **Predicted vs. Empirical Accept Rate**, **KS distance** & **Wasserstein-1 distance** on score/probability distributions, Reliability Diagram.
  - Inter-Model Consistency: Compare **inter-model Spearman $\rho$** and **mean score gap $|\mu_{\text{model A}} - \mu_{\text{model B}}|$** under naive absolute scoring vs. P-Accept comparative ranking!

### Experiment 3: Ablation Studies
On a fixed held-out validation subset (e.g., 40–60 ICLR papers), ablate one factor at a time:
1. **Comparative Ranking vs. Absolute Scoring** (same blind text & model).
2. **Strict Blind + Offline vs. Unblinded / Owner-Revealed**.
3. **Reference Pool Size:** $K \in \{3, 5, 10, 15\}$.
4. **Reference Selection:** Random prior-year accepted papers vs. Topic-matched prior-year accepted papers.
5. **Position-Bias Mitigation:** $M=1$ single pass vs. $M=3$ / $M=5$ shuffled permutations.

### Experiment 4: Cross-Domain Non-OpenReview Validation (Computer Architecture)
Validate zero-shot transferability (using the OpenReview-calibrated model with **no architecture retraining**) on local architecture proceedings PDFs (`$P_ACCEPT_ARCH_LIB`) indexed by `data/architecture_best_papers.json`:

| Test Venue-Year | Prior-Year Reference Pool | Award Papers (Verified) | Regular Accepted Sample |
| :--- | :--- | :--- | :--- |
| **ISCA 2025** | ISCA 2024 (98 PDFs) | 2 Best Papers | 15–20 Regular Accepted |
| **ISCA 2026** | ISCA 2025 (135 PDFs) | 2 Best Papers | 15–20 Regular Accepted |
| **ASPLOS 2025** | ASPLOS 2024 (168 PDFs) | 6 Best Papers | 20–30 Regular Accepted |
| **ASPLOS 2026** | ASPLOS 2025 (177 PDFs) | 2 Best Papers | 15–20 Regular Accepted |
| **MICRO 2025** | MICRO 2024 (112 PDFs) | 2 Best Papers | 15–20 Regular Accepted |
| **HPCA 2026** | HPCA 2025 (133 PDFs) | 1 Best Paper | 15–20 Regular Accepted |
| *(Optional)* **HPCA 2025** | HPCA 2025 (leave-one-out) | 1 Best + 2 Honorable Mentions | 15–20 Regular Accepted |

- **Primary Question:** Does P-Accept consistently rank **Best Papers** significantly higher (higher peer-anchored rank percentile & higher calibrated $P(\text{Accept})$) than **Regular Accepted Papers** across 4 distinct non-OpenReview computer architecture conferences—even for brand-new **2026** papers?
- **Metrics:** Pooled & per-venue **AUROC (Best vs. Regular)**, **Mann-Whitney $U$ test $p$-value**, **median/mean rank percentile**, **calibrated $P(\text{Accept})$ lift**, and **naive absolute-score comparison** (showing GPT/Gemini absolute scores fail or compress while P-Accept separates cleanly).

---

## 6. Target Open-Source Repository & Agent Skill Layout

Structure the repository root cleanly so it is ready to become a public GitHub repository:

```text
P-Accept/
├── README.md                          # Compelling project pitch, key results, figures, quickstart
├── LICENSE                            # MIT License
├── pyproject.toml                     # Clean uv/pip installable package (`p-accept` CLI)
├── main_idea.md                       # Narrative story & motivation
├── METHODOLOGY_PLAN.md                # Full technical spec
├── RESULTS.md                         # Comprehensive empirical report & tables
├── .agents/
│   └── skills/
│       └── p-accept/
│           ├── SKILL.md               # Reusable Agent Skill (frontmatter + 3-step UX)
│           ├── scripts/               # Skill helper scripts (fetch_refs, blind_pack, score_report)
│           └── references/            # Venue priors, prompt templates, calibration weights
├── src/
│   └── p_accept/
│       ├── __init__.py
│       ├── cli.py                     # CLI: fetch-refs, blind, evaluate, calibrate, report
│       ├── blind.py                   # PDF/MD sanitization, anonymization, leakage audit
│       ├── dossier.py                 # Stage A blind technical dossier extraction
│       ├── ranking.py                 # Stage B multi-permutation comparative ranking & PL/BT
│       ├── calibration.py             # Bayesian/logistic/isotonic calibrator + saved weights
│       ├── evaluators/                # Pluggable strict-offline LLM backends (OpenAI/Gemini/Claude/CLI)
│       └── fetchers/                  # Reference paper downloaders (OpenReview/HF, arXiv, local dir)
├── configs/
│   ├── venues.yaml                    # Venue metadata & historical acceptance rates (π_v)
│   └── calibration_weights.json       # Fitted OpenReview calibration parameters
├── experiments/
│   ├── exp1_naive_failures.py
│   ├── exp2_openreview_calibration.py
│   ├── exp3_ablations.py
│   ├── exp4_arch_validation.py
│   └── plot_figures.py
├── data/
│   └── architecture_best_papers.json  # Verified Best Paper manifest (keep large raw files gitignored)
├── results/                           # Summary JSONs/CSVs (raw eval cache gitignored or summarized)
├── figures/                           # High-res publication PNG/SVG charts
└── tests/                             # Unit tests for blinding audit, ranking math, calibration
```

### User Experience Goal for the Agent Skill (`SKILL.md`)
When any researcher clones the repo or installs the skill and says *"Estimate my paper's acceptance probability for `<Venue>`"*:
1. **Step 1 — Assemble Reference Pool:** The skill guides the AI to gather ~10 accepted papers from the target venue's previous year (automatically via OpenReview/HuggingFace/arXiv fetcher or by pointing to a local folder of PDFs).
2. **Step 2 — Blind & Offline Evaluation:** The skill runs `blind.py` (verifying zero identity/venue leakage) and executes the peer-anchored comparative ranking in a strict offline context (zero web search).
3. **Step 3 — Calibrated Report:** The skill applies the pre-calibrated OpenReview model + venue acceptance-rate prior $\pi_v$ and presents:
   - Calibrated **$P(\text{Accept})$** with confidence interval
   - **Peer-Anchored Percentile** across all 5 dimensions (Novelty, Methodology, Experiments, Clarity, Overall Merit)
   - Concrete **Peer-Comparative Diagnosis** ("Where your paper beats vs. lags accepted peers, and the top 3 revisions that would raise $P(\text{Accept})$ most").

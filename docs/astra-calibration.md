# Adjusted P(accept) and standing among accepted papers

A paper can rank first in a panel of ten accepted papers without being a likely oral. Once that first panel has given an **Accept** or **Strong Accept** verdict, a second panel of oral or award papers tests how much stronger the draft looks. The forecast still allows for ordinary disagreement among reviewers.

**The forecast is experimental.** The second panel separated some first-panel ties. On the 96 ICLR 2025 papers, the adjusted forecast reduced five-bin calibration error, but its Brier score and log loss were worse than the original committee estimate. Keep the original estimate visible when deciding where to submit.

## What changed for a strong paper

The [Kinetix report](../examples/example_report_astra_Kinetix.pdf) uses [an early public draft](https://arxiv.org/abs/2410.23208v1) excluded from all three study groups. The original **Strong Accept** verdict, 93.8% consensus merit and 77.3% single-committee estimate reproduced exactly. The Astra recalibration gave 68.1% before the oral comparison. Kinetix won all three matchups in both orders, scoring **88.9/100** and placing near the **89th percentile** of accepted controls. The adjusted estimate was **56.4%**. This is a forecast for one committee. The 89th percentile describes standing in the reference population.

Even a sweep can leave the estimate lower because the adjustment limits the evidence above the Accept threshold. At the same first score, a higher percentile always gives a higher adjusted estimate for an eligible draft above the threshold. Comparing the colored curves at a fixed original probability shows the effect of the second score.

![Fitted single-committee forecast at the 10th, 50th and 90th accepted-paper percentiles. The curves coincide below Accept and separate above it.](../figures/astra_adjustment.png)

## Validation

Each draft was held out of its own calibration and percentile lookup. Both panels were measured on all 96 papers to estimate the accepted-paper distribution. Only **20** met the original threshold, including 14 Accept and six Strong Accept. The 76 below it received the first estimate unchanged. The tables use weights that restore venue prevalence and the mix of accepted tiers. Brier score is the mean squared probability error. Lower Brier, log loss and five-bin expected calibration error (ECE) are better. Higher AUC means better ranking.

| All 96 papers | Mean forecast | Brier | Log loss | ECE | AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Venue prior only | 31.7% | 0.2165 | 0.6246 | 0.00% | 0.500 |
| Original committee estimate | 29.5% | **0.1989** | **0.5876** | 6.53% | **0.673** |
| Recalibrated first score | 31.4% | 0.2015 | 0.5903 | 5.20% | 0.658 |
| Same cap, percentile fixed at 50 | 30.0% | 0.2035 | 0.5943 | 3.39% | 0.654 |
| Two scores | 30.3% | 0.2032 | 0.5937 | 4.36% | 0.653 |

The venue-only forecast has zero ECE by construction because the weights set the observed rate to 31.7%. A small ECE can accompany poor discrimination. Holding the second score at the median isolates the effect of limiting the upper tail. Replacing that constant with measured standing reduced Brier by only 0.0003.

| Papers reaching Accept or Strong Accept | Mean forecast | Brier | Log loss | ECE |
| --- | ---: | ---: | ---: | ---: |
| Original committee estimate | 64.4% | **0.2211** | **0.6336** | 10.61% |
| Recalibrated first score | 59.8% | 0.2374 | 0.6677 | 6.69% |
| Same cap, percentile fixed at 50 | 51.1% | 0.2497 | 0.6925 | 4.99% |
| Two scores | 52.7% | 0.2479 | 0.6887 | 3.38% |

The 20 eligible papers comprised five rejections, seven posters, one spotlight and seven orals. Their weighted acceptance rate was 56.1%. Below the threshold it was 27.0%, compared with a 25.9% mean first estimate. The small eligible sample makes comparisons imprecise.

| Adjusted minus baseline Brier | Difference | Paired 95% interval |
| --- | ---: | ---: |
| Original committee estimate, all | +0.0043 | [−0.0073, +0.0156] |
| Recalibrated first score, all | +0.0017 | [−0.0054, +0.0078] |
| Fixed 50th percentile, all | −0.0003 | [−0.0027, +0.0023] |
| Original committee estimate, eligible | +0.0269 | [−0.0136, +0.0643] |

**Poster versus oral.** This comparison excludes spotlights and rejections. Higher AUC means an actual oral more often outranks a poster. Ties count as half a win.

| ICLR 2025 sample | Original committee AUC | Raw second AUC | Cross-fitted percentile AUC | Second minus original AUC, paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| All 12 orals and 24 posters | 0.590 | 0.578 | 0.559 | −0.012 [−0.198, +0.161] |
| Seven orals and seven posters reaching Accept | 0.224 | 0.510 | 0.480 | +0.286 [−0.031, +0.643] |

The intervals use 5,000 paired bootstrap draws, resampling papers within each tier and holding predictions fixed. They exclude uncertainty from refitting, reviewer sampling and reference selection. Both include zero. Conditioning on an already high first score narrows its range. Fourteen qualifying papers give too little evidence to claim improved tier prediction. This cohort has no separate award labels, so it cannot validate award discrimination.

**Resolution and ranking.** Ten eligible papers won all three first-panel duels. They had five distinct oral scores from 34.7 to 94.4 out of 100, spanning the 37th to 99th out-of-fold percentiles. Among the eight eligible papers in the top decile of the original overall ranking, there were four distinct oral scores. Across the full study the same paper won in both orders in 280 of 288 matchups (97.2%).

The raw second score averaged 26.4 for rejections, 38.2 for posters, 39.2 for spotlights and 49.7 for orals. Distinguishing the 12 actual orals from the 36 other accepted papers gave unweighted AUCs of 0.639 for the original committee estimate, 0.563 for the raw second score and 0.558 for its cross-fitted percentile. Among only the 15 eligible accepted papers, these AUCs were 0.304, 0.446 and 0.420. The second score resolves some ties, but it is a weak predictor of program tier. It should not be used as an oral-selection probability.

### Sensitivity to the choice of oral peers

For all 20 eligible papers, we removed their original three oral peers and repeated the six judgments against three different peers. These 120 new judgments stayed out of the calibration. The out-of-fold percentile moved **16.9 points** in the median case and as much as 56.7 points. Treat the displayed percentile as a rough indication of standing. The probability was less sensitive because the second score affects only the bounded excess over Accept.

| Absolute change after replacing the three oral peers | Median | Mean | Maximum |
| --- | ---: | ---: | ---: |
| Oral score out of 100 | 16.7 | 21.0 | 58.3 |
| Accepted-paper percentile points | 16.9 | 21.0 | 56.7 |
| Adjusted probability in percentage points | 0.33 | 0.86 | 3.47 |

The [numeric results](../results/astra/iclr2025.json), [out-of-fold predictions and metrics](../results/astra/validation.json), [alternate panels](../results/astra/stability.json) and [fitted profile](../configs/adjusted_codex_gpt-6.3-astra.json) allow independent checks without inference calls.

## Running a review

```bash
p-accept evaluate --candidate draft.pdf --venue ICLR --year 2026 \
  --model codex:gpt-6.3-astra --out report.pdf
```

Use a PDF with the standard settings for the fitted model. Page one shows the adjusted chance of acceptance, the first-stage estimate, the venue rate and the original scores. Eligible papers also show standing, score and win/tie/loss counts when a panel is available. The feedback section lists the three peers and the two signed margins against each. Positive margins favor the draft even when the draft appeared second. Use `--lang zh` for Chinese labels. Re-rendering a historical JSON file preserves the information in that file.

The original score and verdict use the existing ranker, pairwise anchors, Sol weights, review-noise model, recency correction and veto checks. The Astra fit is a separate post-processing step on the original committee probability. It requires the single Codex evaluator `codex:gpt-6.3-astra` (also `codex-cli:gpt-6.3-astra`), the standard PDF protocol, ten peers, three permutations, the default text budget, weights and pairwise fusion. Other evaluators and settings get the original committee estimate and, when a panel is scored, an exploratory adjustment using its raw score. This keeps the percentile specific to the measured model.

### Reference options

- In automatic mode the CLI searches the same venue and reference year for a second panel **after** the final verdict, filtering for `oral` and `award` before ranking. A catalog with only poster and spotlight labels cannot supply this panel. The evaluator has no browsing role. Only the retrieval step can download peers.
- `--refs-dir refs` reads accepted PDFs from that directory. Oral PDFs go in `refs/oral/` or a separate `--oral-refs-dir`. Explicit local folders never trigger an oral download. A cloud evaluator still requires its ordinary inference connection.
- `--no-oral` skips the second panel. If the panel is missing, off topic, or incomplete, the first estimate stands. A failed call is never counted as a loss.

Preview or download a few extra candidates to allow for exclusions.

```bash
p-accept search-peers --candidate draft.pdf --venue ICLR --year 2026 \
  --oral-only --top 15 --download-dir refs/oral --k 6
p-accept evaluate --candidate draft.pdf --venue ICLR --year 2026 \
  --refs-dir refs --oral-refs-dir refs/oral --model codex:gpt-6.3-astra
```

The downloader writes `peer_provenance.json`. For a manual panel, put one entry per PDF in that file, using the exact published title and tier. For example, a single entry could look like this.

```json
{
  "peer.pdf": {
    "paper_id": "ICLR2025_zCxGCdzreM",
    "title": "Kinetix: Investigating the Training of General Agents through Open-Ended Physics-Based Control Tasks",
    "venue": "ICLR",
    "year": 2025,
    "tier": "oral",
    "provenance": "arxiv_preprint",
    "source_url": "https://arxiv.org/pdf/2410.23208v1"
  }
}
```

The minimum is **three distinct, relevant peers** after excluding the submission and the first panel. Matching checks available IDs, title similarity, title text near the start of the PDF, source identities, file hashes and normalized manuscript text. Filenames alone cannot establish a tier. For local files the supplied labels and the match between each file and its metadata are the user's responsibility.

For live PDF matching, the selector looks for the abstract even when extraction puts headings after the first page of text. A shared abbreviation such as RL receives a small similarity bonus when the draft defines and repeats it and no primary area is available. The final relevance audit still applies. Inspect the three titles in the report, particularly for interdisciplinary work where shared terminology can be misleading.

### JSON fields

| Field | Interpretation |
| --- | --- |
| `calibration.p_accept`, `p_oracle`, `ci_low`, `ci_high` | Original consensus merit and its original interval. |
| `calibration.p_single_shot` | Original probability for one committee. |
| `calibration.positioning` | Unchanged final verdict, including any veto cap. |
| `calibration.p_first_committee` | First-only forecast, with model-specific recalibration when applicable. |
| `calibration.p_accept_adjusted` | Forecast for a single committee after any eligible comparison. |
| `calibration.adjustment` | Fit, sample counts, experimental flag and whether the second score was used. |
| `oral_comparison.status` | `below_threshold`, `disabled`, `unavailable`, `failed` or `scored`. |
| `oral_comparison.raw_score` | Fraction from 0 to 1. Multiply by 100 for the displayed score. |
| `oral_comparison.accepted_percentile` | Estimated accepted-paper percentile as a fraction, absent or null without a fitted comparison. |
| `oral_comparison.references`, `pairwise` | Anchor identities and detailed outcomes, kept outside the evaluator prompts. |

## The two estimates

### 1. Evidence near the acceptance threshold

Let $\pi$ be the venue rate, $p_0$ the unchanged single-shot probability and $z=\operatorname{logit}(p_0)-\operatorname{logit}(\pi)$. The first-stage estimate is

$$
p_1=\sigma\left(\operatorname{logit}(\pi)+a+bz\right), \quad b>0.
$$

We estimate $a,b$ from acceptance decisions by weighted logistic regression. Independent normal priors centered at 0 and 1 with standard deviation 0.5 shrink the fit toward the unchanged probability. The 96-paper fit gave $a=0.09853$ and $b=0.71658$. Without a matching profile the first estimate is exactly $p_0$. The **original** verdict determines eligibility, including the fatal-flaw cap. Changing a fit or rounding a display value cannot move a draft through the gate.

### 2. Standing in the accepted population

The comparator sees anonymized, length-matched main-body excerpts, up to 24,000 initial and 12,000 final characters per paper. It sees neither the program decision nor reference tiers. Three peers each appear in both orders, yielding six candidate-oriented margins $m_j\in\{-3,-2,-1,1,2,3\}$. A reversed winner contributes half a win. The raw score is

$$
s=\tfrac12\,\mathrm{win\ rate}+\tfrac12\,\frac{\overline m+3}{6}.
$$

A narrow sweep and a decisive sweep therefore receive different scores. The fit converts $s$ to a weighted midrank among accepted controls, including those that fell below the first-stage gate. Controls tied at $s$ contribute half their mass. For $n_A$ accepted controls and weighted midrank $F_{\rm mid}$, the percentile fraction is $q=(n_A F_{\rm mid}(s)+0.5)/(n_A+1)$. The half counts avoid reporting certainty in either tail. A high percentile describes comparative standing. It does not predict an oral invitation.

### 3. Moderate growth above Accept

The original Accept threshold is $g=0.65$ log-odds above the venue prior. When the verdict is ineligible, the panel is unavailable, or $z\le g$, return $p_1$. Otherwise use

$$
d=z-g,\qquad
z_* = g+\frac{H d}{H+d}\,(0.2+0.8q),\qquad
p_{\rm adj}=\sigma\left(\operatorname{logit}(\pi)+a+b z_*\right).
$$

$H=1.5$ is twice the gap from Accept to Strong Accept. The bounded excess still increases with the first score, and standing controls 80% of its multiplier. At the boundary the extra term is zero for every $q$. Above it, the derivative with respect to $z$ is $(0.2+0.8q)H^2/(H+d)^2$, so growth in log-odds slows for very high scores. At fixed standing this adjustment can only reduce the first-only estimate above the threshold. A stronger panel result retains more of the excess. The cap and 20/80 split are modeling choices. They should be tested again on other cohorts.

## How the benchmark was built

| Role | Reject | Poster | Spotlight | Oral | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Labeled candidates | 48 | 24 | 12 | 12 | 96 |
| Accepted reference library | 0 | 126 | 18 | 8 | 152 |
| Oral reference library | 0 | 0 | 0 | 96 | 96 |

The [cohort manifest](../results/astra/cohort.json) pins all three roles by public OpenReview identifier, tier, arXiv identifier and PDF SHA-256. The primary panels used 148 of the 152 accepted references and 82 of the 96 oral references at least once. Kinetix was reserved separately as a demonstration. No manuscript appears in two roles. The original calibration weights are frozen throughout.

The signed-in evaluator used Codex CLI 0.177.1 and GPT-6.3-Astra at medium reasoning effort. The adapter starts each call in an empty temporary directory with search, tools, apps, plugins and personal configuration disabled. The evaluator receives the blinded material by inference API. This study used Python 3.12.10, NumPy 2.5.5, SciPy 1.18.1 and scikit-learn 1.9.1.

- We joined the [ReviewerToo ICLR 2025 2k table](https://huggingface.co/datasets/demfier/reviewertoo-iclr2025/tree/de498c4caffc8d804096c51b4b8efa578733ef59) to [Paper Copilot's decisions](https://github.com/papercopilot/paperlists/blob/fa6768382a72b39c691aeb3ed78af56daeed0974/iclr/iclr2025.json) and cross-checked accepted tiers against the bundled ICLR 2025 catalog. Withdrawals and desk rejections were excluded. Only arXiv **v1** manuscripts with identifiers through November 2024 were eligible. We screened first-page title overlap, document length and blinding before use. An early public version can differ from the actual anonymous submission.
- We sampled within tiers using seed 63125, with one oral and one spotlight per block of eight candidates. The reference libraries were separate. The expanded libraries improve topic coverage after an initial retrieval pilot. Pilot scores are excluded. Only identical, content-keyed evaluator calls can be reused.
- Each panel is ranked by TF-IDF similarity of title and abstract, with a 0.08 bonus for matching primary area when available. The original relevance audit runs again on the selected papers. If it fails, the original relevance metric reorders a shortlist of twice the desired size, subject to the same cutoff. Matching metadata never replaces the early draft in the evaluation prompt.
- The experiment uses same-year panels, the project's ICLR 2025 prior of 31.7% and no forward-year correction. For each candidate the original review uses 10 peers, three permutations, six independent aspects, masked page images, three bidirectional direct comparisons and the original 0.35 fusion weight. The second panel is measured on every candidate for **benchmarking only**. Only eligible cases use it in the forecast.
- Replaying the saved ranking, duel and veto evidence through [the original code](https://github.com/mikutyan4/P-Accept/commit/b8070fc3a34e32ad013f0cd68fb897d07db95921) reproduced all 19 original calibration fields for all 96 candidates, including the intervals and two capped verdicts. A separate check matched all 1,056 dossier uses to the blinded text and page-image counts in the Astra cache. Some PDFs caused color-space warnings. The masked images had visible content, but this check cannot establish faithful color rendering.
- Training and evaluation restore the venue prior and the accepted-tier proportions in the bundled catalog (3,110 posters, 380 spotlights, 213 orals). This corrects the designed tier imbalance. Public preprint availability and the source table can still introduce selection bias. The results measure this cohort and have no prospective guarantee.
- Four stratified folds hold each candidate out of both the probability fit and the percentile lookup. The deployed profile then uses the whole cohort. Confidence intervals on Brier differences use 2,000 stratified paired bootstrap draws of the fixed out-of-fold predictions. They do not capture refitting, evaluator randomness, or uncertainty from sharing reference papers. The original score intervals do not cover the new forecast.
- A separate sensitivity check repeats the comparison for every eligible draft. It removes all three original oral peers before selecting the closest remaining peers under the same audit. The first score and the out-of-fold calibration profile stay fixed. We report absolute changes for each quantity in its original units, giving each eligible draft equal weight. The alternate judgments never enter either fit. This tests a different, typically more distant panel and includes ordinary evaluator variability.

## Reproducing the study

From an editable installation, recompute the fitted profile and validation metrics using the published numeric features. This step does not require a model or any PDFs.

```bash
python experiments/fit_astra.py --figure figures/astra_adjustment.png
python experiments/astra_stability.py
```

For a full replay, install the optional data dependency and download the pinned [metadata table](https://huggingface.co/datasets/demfier/reviewertoo-iclr2025/resolve/de498c4caffc8d804096c51b4b8efa578733ef59/iclr2025_2k.parquet) as `data/raw/astra/iclr2025_2k.parquet`. The following commands fetch the public v1 PDFs, verify hashes and check both reference panels before making any model calls.

```bash
python -m pip install -e ".[experiments]"
python experiments/astra_data.py prepare
python experiments/run_astra.py --stage first --dry-run
python experiments/run_astra.py --stage oral --dry-run
```

The next commands require a signed-in Codex CLI with GPT-6.3-Astra access and use substantial model quota. Individual calls are cached in `data/raw/astra/astra.jsonl`. Results are resumable. A new inference run can produce different judgments.

```bash
python experiments/run_astra.py --stage first
python experiments/run_astra.py --stage oral
python experiments/astra_data.py export
python experiments/fit_astra.py
python experiments/astra_stability.py --dry-run
python experiments/astra_stability.py --evaluate
```

If memory is limited, run each main stage in blocks. For example, `python experiments/run_astra.py --stage first --offset 16 --limit 8` processes candidates 17–24. Run the same command with `--stage oral` for the other panel. An offset skips candidates in the fixed manifest order. Reusing the same data directory keeps completed results and checks that the selected peer IDs have stayed the same. The sensitivity check uses its own `astra_stability.jsonl` cache.

The exporter checks the model, protocol flags, candidate and peer hashes, reference roles, and all twelve signed margins against the two panel summaries. The published `first_features` and `first_margins` reproduce the original point estimates with the frozen weights. The pairs in `first_margins` and `oral_margins` follow `first_anchor_ids` and `oral_ids` respectively. Within each pair, the draft was shown first and then second. Both signs are from the draft's perspective. Keep manuscripts, blind text, model checkpoints and the public source table outside Git.

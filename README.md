<div align="center">

<h1><img src="figures/p_accept_icon.svg" width="40" height="40" alt="P-Accept" align="absmiddle">&nbsp; P-Accept v4.3</h1>

### Know where your paper stands — *before* you wait months for reviews.

**Compare your draft with ten related accepted papers in a blind review. Get an acceptance estimate and see what to revise first.**

**How P-Accept works** · [English video (YouTube)](https://youtu.be/ANQ8s4Qlc74) · [中文视频（哔哩哔哩）](https://www.bilibili.com/video/BV1gtU5zcEC9)

**How P-Accept assesses novelty** · [English video (YouTube)](https://youtu.be/Ruo38LDmRMA) · [中文视频（哔哩哔哩）](https://www.bilibili.com/video/BV1URUBzfEJx/)

[English](README.md) · [简体中文](README_CN.md) · [Quick start](#quick-start) · [Local GUI](#local-gui) · [Example report](examples/example_report_ICLR2025_Oral.pdf) · [Reliability](#how-reliable-is-it) · [v3.0 technical report](docs/P_Accept_Technical_Report.pdf)

[![Version](https://img.shields.io/badge/version-v4.3-0f172a.svg)](pyproject.toml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-1d4ed8.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-0d9488.svg)](LICENSE)
[![Agent Skill](https://img.shields.io/badge/Agent%20Skill-Codex%20%C2%B7%20Claude%20%C2%B7%20Gemini%20%C2%B7%20Cursor-15803d.svg)](#quick-start)

<a href="https://trendshift.io/repositories/409813?utm_source=trendshift-badge&amp;utm_medium=badge&amp;utm_campaign=badge-trendshift-409813" target="_blank" rel="noopener noreferrer"><img src="https://trendshift.io/api/badge/trendshift/repositories/409813/daily?language=Python&amp;theme=dark" alt="mikutyan4%2FP-Accept | Trendshift" width="250" height="55"/></a>
<a href="https://trendshift.io/repositories/409813?utm_source=trendshift-badge&amp;utm_medium=badge&amp;utm_campaign=badge-trendshift-409813" target="_blank" rel="noopener noreferrer"><img src="https://trendshift.io/api/badge/trendshift/repositories/409813/daily?theme=dark" alt="mikutyan4%2FP-Accept | Trendshift" width="250" height="55"/></a>

</div>

## What's new in v4.3?

- **Check submission rules before spending tokens.** If P-Accept flags a likely violation, read the [one-page warning](examples/example_report_ACL2027_Desk_warning.pdf) and choose whether to fix the draft or continue. If the check passes, the review starts automatically.
- **Compare similar contributions.** If your paper introduces a benchmark, P-Accept looks for other benchmark papers first. For ICLR 2026 and 2027, it also uses abstracts to distinguish theory papers from empirical methods.
- **Check the appendix for missing evidence.** If a claim looks unsupported in the main text, P-Accept can check the relevant appendix passages for a proof, experiment or comparison.
- **Spend fewer tokens on verification.** We removed six head-to-head verdicts. P-Accept still challenges claims, checks evidence and reports all six dimensions, including veto resistance.

## Quick start

Install with Python 3.10+ on macOS or Linux. You can preview papers and check formatting locally. A full review requires an AI model.

```bash
git clone https://github.com/mikutyan4/P-Accept.git
cd P-Accept
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

**Check your provider before reviewing an unpublished draft.** Automatic selection may use a paid API. Cloud models receive anonymized manuscript text and possibly page images. Choose a provider with `--model`.

[Local GUI](#local-gui) · [AI agent](#use-your-ai-agent) · [Terminal](#terminal)

### Local GUI

```bash
p-accept gui --port 0 --open --background
```

Drop in a PDF or Markdown draft and choose a venue. Preview the matched papers and anonymized text before spending tokens. During review, follow progress and read the PDF alongside the results.

[![P-Accept local GUI workbench showing a calibrated Strong Accept verdict card, calibration ruler, V-H diagnostics, and side-by-side Report PDF.](figures/v42_gui_preview.png)](examples/example_report_CLM_ICLR2027.pdf)

### Use your AI agent

```bash
p-accept install-skill --agent codex
```

Replace `codex` with `claude`, `gemini`, `cursor`, or `all` as needed. Open your agent in the folder containing your draft. Try this prompt.

> Use P-Accept to review `draft.pdf` for ICLR 2027. Generate a PDF report and tell me which revision would make the biggest difference.

If you leave out the filename, the agent opens the workbench. You can close it and get the verdict, revision priorities and PDF path in chat.

### Terminal

```bash
p-accept evaluate --candidate ./draft.pdf --venue ICLR --year 2027 --out ./report.pdf
```

Run `p-accept wizard` for guided setup. Add `--lang zh` to `evaluate` for a Chinese report.

## Before the review

`evaluate` checks the target venue’s requirements locally. A pass continues automatically. A likely violation pauses the run **before peer search or model calls**. Read the [one-page warning](examples/example_report_ACL2027_Desk_warning.pdf), then fix the draft or choose **Continue anyway** (type `yes` in the terminal). The report keeps the warning. It does not affect the score.

<details>
<summary>Check submission rules or figures without a model</summary>

```bash
p-accept desk-check --venue ACL --year 2027 --paper-type short --candidate draft.pdf --out checks.json
p-accept desk-check --venue ICML --year 2027 --candidate draft.pdf --out check.pdf
```

ACL defaults to long papers. For another track, use `--paper-type short` or `--paper-type other` as appropriate. The [submission guide](docs/submission-checks.md) covers template and bibliography checks, page limits, examples and how to resume scripts after a warning.

```bash
p-accept figures --candidate ./draft.pdf --html
```

`figures` checks lettering, contrast, resolution, colors and fonts. The optional `--review` uses a vision model and consumes tokens. Figure checks leave the acceptance estimate unchanged.

</details>

## What you get

You get a PDF review, a Markdown report and a JSON file. Use the six rankings to decide what to revise first.

Kinetix ranked second for novelty but closer to fifth for experiments. The [review summary](figures/v41_overview.svg) suggests testing whether the agent can handle tasks unlike those it trained on.

[![Kinetix v3.0 review card showing a 91.3% acceptance estimate and peer rankings.](figures/report_pdf_preview.png)](examples/example_report_ICLR2025_Oral.pdf)

*Kinetix · ICLR 2025 · v3.0 example*   [Open the full PDF](examples/example_report_ICLR2025_Oral.pdf) · [中文 PDF](examples/example_report_ICLR2025_Oral_zh.pdf)

| Example from v3.0 | Target | Estimated P(Accept) | Verdict |
|---|---|---:|---|
| [Kinetix · PDF](examples/example_report_ICLR2025_Oral.pdf) | ICLR | 91.3% | Strong Accept |
| [Context Language Models · PDF](examples/example_report_CLM_ICLR2027.pdf) | ICLR | 86.9% | Strong Accept |
| [RPU · PDF](examples/example_report_RPU_vs_ISCA2025.pdf) | ISCA | 17.7% | Borderline Reject |

## Choose a token mode

**Save is the default.** All three modes evaluate novelty, methodology, experiments, clarity, potential reasons for rejection, and overall contribution.

| Mode | Papers compared with your draft | How it works |
|---|---:|---|
| **Save** (`save`) | 10 | One run for all six dimensions |
| **Standard** (`standard`) | 10 | Three runs for all six dimensions |
| **Min** (`min`) | 6 | The same review schedule as Save, with a smaller comparison group |

Ask your agent to use **Min** for a first look or add `--token-mode standard` for a more thorough check. Actual token use depends on the papers, model, and cache. Strong submissions can trigger a second comparison with award or oral papers. Add `--no-oral` to skip it.

## How it works

[![Match ten papers, hide identities, compare value and evidence, and produce a review.](figures/v41_workflow.svg)](prompts/README.md)

1. **Find comparable papers.** For ICLR 2026 and 2027, [search](docs/peer-search.md) uses titles and abstracts to match the problem, method and evaluation setting. It downranks clear mismatches between theory and empirical methods. Hybrid papers remain eligible.
2. **Blind the review.** P-Accept removes identifying cues, checks for leaks and shuffles the papers. The evaluator works from the supplied material without web search.
3. **Compare value and evidence.** If the claims hold, what can we do or understand that we couldn’t before? How well do the proofs, experiments and comparisons support those claims? The reviewer ranks the papers and checks objections against the draft.
4. **Estimate acceptance.** P-Accept combines the rankings with historical reviews and the target venue’s acceptance rate. The report includes an uncertainty interval.

For **clarity**, P-Accept compares its summaries of the anonymous papers. It looks at how precisely each paper states its claims, assumptions and methods. We don’t yet know how closely this rank matches readers’ judgments of the writing.

**ICML 2027 and ACL 2027 default to ICLR 2027 peers.** For a same-venue comparison, select ICML 2026 or ACL 2025. ICLR 2027 submissions default to ICLR 2026 peers. Changing the pool leaves the target venue’s submission rules and acceptance rate in place.

<details>
<summary>Preview matches, change the reference pool or use your own papers</summary>

```bash
p-accept search-peers --candidate ./draft.pdf --venue ICML --year 2027
p-accept evaluate --candidate ./draft.pdf --venue ICML --year 2027 --ref-venue ICML --out ./review.pdf
p-accept evaluate --candidate ./draft.pdf --venue ACL --year 2027 --ref-venue ACL --out ./review.pdf
```

Use **Other Preset Pool** in the GUI or `--ref-venue <VENUE> --ref-year <YEAR>` in the terminal. Run `p-accept presets` for available venues and years. For local PDFs use `--refs-dir PATH`, with oral or award references in `PATH/oral/`. For local ICLR 2027 papers, add `--ref-venue ICLR --ref-year 2027`.

The [ICLR 2027 catalog](DATA_SOURCES.md#iclr-2027) includes 10,876 accepted papers. For Stage 2, the 39 with unanimous 4/4 reviews serve as **provisional Best Paper / Oral references** pending official designations. Preview these locally with `p-accept search-peers --candidate ./draft.pdf --venue ICLR --ref-year 2027 --oral-only`.

For computer architecture, try `--venue MICRO`. For a custom venue, supply the accepted PDFs and historical acceptance rate.

```bash
p-accept evaluate --candidate ./draft.pdf --refs-dir ./accepted_papers \
  --venue MyConference --year 2027 --accept-rate 0.25 --out ./report.pdf
```

</details>

## How reliable is it?

![ICLR 2027 mean P(Accept) by outcome. Withdrawn 19.4%, desk reject 39.6%, reject 27.3%, other accept 39.4%, proxy oral 49.6%. AUC on 55 reviewed papers was 0.71 for P-Accept and 0.68 for Direct GPT. The lower panels show v4.1 model agreement and architecture awards.](figures/v43_benchmarks.svg)

On the same **55 ICLR 2027 papers**, P-Accept scored **0.71 AUC** and Direct GPT scored **0.68**. Both used GPT-6.3 Astra Medium. The sample is too small to establish a clear winner.

<details>
<summary>Which papers and scores are included?</summary>

- The left panel adds 9 withdrawn and 3 desk-rejected papers to the 55 reviewed submissions. These are recorded submission outcomes. P-Accept’s local desk check does not affect the scores.
- The right panel compares 33 accepts with 22 rejects. The 11 accepts with unanimous full scores serve as proxy orals. The two human ranges model different scoring assumptions using 170 reviews.
- Direct GPT estimated acceptance from each blinded manuscript in one call. P-Accept compared it with ten accepted ICLR 2027 peers. The AUC difference was +0.026 (paired 95% bootstrap interval −0.10 to +0.15, resampling papers within each group).

[Scores and methods](results/v43/iclr2027-comparison/)

</details>

Use the report to prioritize revisions. Results depend on the model and comparison papers. In a [separate test with ICLR 2026 peers](docs/iclr-2027-evaluation.md), ranking on fresh submissions was close to chance.

[Peer search tests](docs/peer-search.md)

<details>
<summary>Earlier releases (v4.2 and v4.1) and benchmarks</summary>

- **v4.2** introduced the [local workbench](#local-gui) with peer previews, live progress and a side-by-side PDF viewer.
- **v4.1** separated scientific value from the strength of the evidence. The [novelty simulation](figures/v41_novelty.svg) tested the scoring rule on synthetic profiles. [Code](experiments/cv_v41_validation.py) · [Data](results/v41/v41_cv_summary.json)

Earlier studies · [Benchmarks](figures/v41_benchmarks.svg) · [ICLR 2025 outcomes](figures/v41_outcomes.svg) · [Model agreement](figures/v41_agreement.svg) · [Historical results](RESULTS.md) · [Mathematical details](PROOF.md)

</details>

## What counts as novelty in your field?

Does a new hardware design change what fits within a power budget? Does a shorter proof remove an assumption everyone thought was necessary?

Help us improve the [novelty prompt](prompts/v41_stage_b_value_system.md). [Open a public issue](https://github.com/mikutyan4/P-Accept/issues/new) with your field, a public or invented example, and the question you wish the reviewer had asked. A pair of examples that should score differently is especially useful.

## Can you fool P-Accept?

Did an AI-generated paper get a high score for a trivial idea? Did we miss a genuinely original contribution? We care about the quality of the idea, regardless of who wrote the paper.

**Keep private material out of GitHub issues and pull requests.** Never share a manuscript you received in confidence as a reviewer.

**[Upload a PDF or leave a message](https://docs.google.com/forms/d/e/1FAIpQLSdqP-5tZoQCueEXCd4qZYNE1FvcNoQRaAaaH6etKGUVtW-NAA/viewform?usp=header)**

Both fields are optional. Attach one PDF (up to 100 MB), tell us what the review missed, or do both. Google requires sign-in and records your account name, email, and photo when you upload a file. Share only material you have permission to share.

Only the project owner reviews submissions. We use them to improve P-Accept and delete them within 90 days. We never publish your paper or identity. We’ll ask separately before using external AI or sharing anonymized findings. For early deletion, use the same form and mention the filename and submission date.

## Contributing

We welcome new venues, model adapters, reproducible tests, and ways to reduce token use. See the [contributing guide](CONTRIBUTING.md), [prompt library](prompts/README.md), and [data sources](DATA_SOURCES.md).

Released under the [MIT License](LICENSE).

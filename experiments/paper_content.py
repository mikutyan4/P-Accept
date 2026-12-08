"""Full-length ICLR-formatted HTML generator for the P-Accept Technical Report.

Generates an authentic ~12-13 page ICLR conference paper matching ``iclr2025_conference.sty``
typography (US Letter, 1.0in top/bottom, 1.5in left/right, 5.5in text width, 10pt Nimbus Roman,
pure booktabs tables, native MathML display equations, and full-width 5.5in figures).

Exposes ``build_full_iclr_html(fig_dir: Path) -> str`` for compilation via headless Chromium
into ``docs/P_Accept_Technical_Report.pdf``.
"""

from __future__ import annotations

import base64
from pathlib import Path


def _embed_figure(fig_dir: Path, filename: str) -> str:
    """Return a base64 data URI for an SVG or PNG figure in ``fig_dir``.

    Falls back to a matching ``.png`` if an ``.svg`` is absent, or to an inline
    placeholder SVG if neither exists during dry-run import checks.
    """
    path = fig_dir / filename
    if not path.exists() and path.suffix.lower() == ".svg":
        alt = path.with_suffix(".png")
        if alt.exists():
            path = alt
    if not path.exists():
        placeholder = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="550" height="190">'
            '<rect width="100%" height="100%" fill="#fafafa" stroke="#888" stroke-dasharray="4 3"/>'
            f'<text x="275" y="98" font-family="serif" font-size="12" text-anchor="middle" fill="#444">'
            f'Figure pending: {filename}</text></svg>'
        ).encode("utf-8")
        return "data:image/svg+xml;base64," + base64.b64encode(placeholder).decode("ascii")

    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    ext = path.suffix.lower()
    if ext == ".svg":
        mime = "image/svg+xml"
    elif ext in (".jpg", ".jpeg"):
        mime = "image/jpeg"
    else:
        mime = "image/png"
    return f"data:{mime};base64,{b64}"


def _iclr_css() -> str:
    """Return authentic iclr2025_conference.sty CSS styling."""
    return """
  @page {
    size: letter;
    margin: 1.0in 1.5in 1.0in 1.5in;
    @top-left {
      content: "Preprint. Technical Report.";
      font-family: "Nimbus Roman", "Liberation Serif", "Times New Roman", serif;
      font-size: 9pt;
      color: #000000;
      border-bottom: 0.5pt solid #000000;
      width: 100%;
      padding-bottom: 3pt;
      margin-bottom: 10pt;
    }
    @top-right {
      content: "";
      border-bottom: 0.5pt solid #000000;
      padding-bottom: 3pt;
      margin-bottom: 10pt;
    }
    @bottom-center {
      content: counter(page);
      font-family: "Nimbus Roman", "Liberation Serif", "Times New Roman", serif;
      font-size: 9.5pt;
      color: #000000;
    }
  }
  @page :first {
    @top-left { content: none; border-bottom: none; }
    @top-right { content: none; border-bottom: none; }
  }

  * { box-sizing: border-box; }

  body {
    font-family: "Nimbus Roman", "Liberation Serif", "Times New Roman", serif;
    color: #000000;
    font-size: 10pt;
    line-height: 1.15;
    margin: 0;
    padding: 0;
    text-align: justify;
    hyphens: auto;
    -webkit-hyphens: auto;
  }

  /* Authentic ICLR Title Block */
  .iclr-title-top {
    border-top: 4pt solid #000000;
    padding-top: 9pt;
    margin-bottom: 0;
  }
  .iclr-title {
    font-size: 17pt;
    font-weight: 700;
    text-transform: uppercase;
    text-align: left;
    line-height: 1.14;
    margin: 0 0 9pt 0;
    letter-spacing: 0.01em;
    hyphens: none;
  }
  .iclr-title-bot {
    border-top: 1pt solid #000000;
    margin-bottom: 11pt;
  }
  .authors {
    text-align: left;
    margin: 0 0 10pt 0;
    font-size: 9.8pt;
    line-height: 1.24;
    hyphens: none;
  }
  .authors .name { font-weight: 700; }
  .authors .affil { font-weight: 400; }
  .authors .mono {
    font-family: "Nimbus Mono PS", "Liberation Mono", "Courier New", monospace;
    font-size: 8.6pt;
  }

  /* Authentic ICLR Abstract */
  .abstract-heading {
    text-align: center;
    font-size: 12pt;
    font-weight: 400;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    margin: 0 0 5pt 0;
    hyphens: none;
  }
  .abstract-body {
    margin: 0 0.45in 10pt 0.45in;
    font-size: 9.8pt;
    line-height: 1.16;
    text-align: justify;
  }

  /* ICLR Section & Subsection Headings */
  h1 {
    font-size: 12pt;
    font-weight: 400;
    text-transform: uppercase;
    text-align: left;
    margin: 10pt 0 4pt 0;
    letter-spacing: 0.01em;
    page-break-after: avoid;
    break-after: avoid;
    hyphens: none;
  }
  h1 .secnum { display: inline-block; min-width: 17pt; }

  h2 {
    font-size: 10pt;
    font-weight: 400;
    text-transform: uppercase;
    text-align: left;
    margin: 7.5pt 0 3.5pt 0;
    page-break-after: avoid;
    break-after: avoid;
    hyphens: none;
  }
  h2 .secnum { display: inline-block; min-width: 23pt; }

  p {
    margin: 0 0 5.5pt 0;
    text-indent: 0;
  }

  ol, ul {
    margin: 1pt 0 5pt 0;
    padding-left: 16pt;
  }
  li {
    margin-bottom: 1.5pt;
  }

  code {
    font-family: "Nimbus Mono PS", "Liberation Mono", "Courier New", monospace;
    font-size: 8.3pt;
  }

  /* Clean LaTeX Display Equations (zero gray fills or boxes) */
  .eq-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 4pt 0 4.5pt 0;
    page-break-inside: avoid;
    break-inside: avoid;
  }
  .eq-math {
    flex: 1;
    text-align: center;
    font-size: 9.6pt;
  }
  .eq-num {
    width: 24pt;
    text-align: right;
    font-size: 9.6pt;
    flex-shrink: 0;
  }
  math {
    font-family: "Nimbus Roman", "STIX Two Math", "Cambria Math", "Times New Roman", serif;
    font-size: 9.6pt;
  }

  /* Pure LaTeX booktabs Tables (ZERO colored fills, captions ABOVE) */
  .tbl-wrap {
    margin: 4.5pt 0 5.5pt 0;
    page-break-inside: avoid;
    break-inside: avoid;
  }
  .tbl-cap {
    font-size: 8.5pt;
    line-height: 1.15;
    margin-bottom: 3pt;
    text-align: left;
    hyphens: none;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 7.8pt;
    line-height: 1.12;
    border-top: 1.1pt solid #000000;
    border-bottom: 1.1pt solid #000000;
    background: transparent;
  }
  thead tr {
    border-bottom: 0.6pt solid #000000;
  }
  th {
    font-weight: 700;
    text-align: left;
    padding: 2.5pt 2.8pt;
    vertical-align: bottom;
    background: transparent;
    hyphens: none;
  }
  td {
    padding: 1.8pt 2.8pt;
    vertical-align: top;
    text-align: left;
    background: transparent;
    hyphens: none;
  }
  th.c, td.c { text-align: center; }
  th.r, td.r { text-align: right; }
  td.nw, th.nw { white-space: nowrap; }
  tr.mid-rule td { border-top: 0.5pt solid #333333; }
  tr.sub-head td {
    border-top: 0.6pt solid #000000;
    border-bottom: 0.45pt solid #444444;
    font-weight: 700;
    padding-top: 2.5pt;
    padding-bottom: 2.0pt;
  }

  /* Full-Width 5.5in Figures (ONE figure per block, NEVER side-by-side) */
  .fig-wrap {
    width: 100%;
    margin: 4.5pt 0 5.5pt 0;
    text-align: center;
    page-break-inside: avoid;
    break-inside: avoid;
  }
  .fig-wrap img {
    width: 100%;
    max-width: 5.5in;
    height: auto;
    display: block;
    margin: 0 auto;
  }
  .fig-cap {
    font-size: 8.5pt;
    line-height: 1.15;
    margin-top: 3.5pt;
    text-align: left;
    hyphens: auto;
  }

  /* References */
  .refs p {
    font-size: 8.4pt;
    line-height: 1.13;
    padding-left: 13pt;
    text-indent: -13pt;
    margin-bottom: 2.4pt;
    text-align: left;
  }
"""


def build_full_iclr_html(fig_dir: Path) -> str:
    """Build the complete publication-grade ICLR HTML document with embedded figures."""
    fig_dir = Path(fig_dir)
    fig1 = _embed_figure(fig_dir, "paper_fig1_naive_failures.svg")
    fig2 = _embed_figure(fig_dir, "paper_fig2_architecture.svg")
    fig3 = _embed_figure(fig_dir, "paper_fig3_iclr_calibration.svg")
    fig4 = _embed_figure(fig_dir, "paper_fig4_intermodel_alignment.svg")
    fig5 = _embed_figure(fig_dir, "paper_fig5_ablations.svg")
    fig6 = _embed_figure(fig_dir, "paper_fig6_v25_unfiltered_and_arch.svg")
    fig7 = _embed_figure(fig_dir, "paper_fig7_arch_zeroshot_detail.svg")

    css = _iclr_css()

    template = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>P-Accept: Calibrated Paper Acceptance Verification via Blind Peer-Anchored Ranking</title>
<style>
__CSS__
</style>
</head>
<body>

<div class="iclr-title-top">
  <div class="iclr-title">P-Accept: Calibrated Paper Acceptance Verification via Blind Peer-Anchored Ranking</div>
</div>
<div class="iclr-title-bot"></div>

<div class="authors">
  <span class="name">The P-Accept Contributors</span><br/>
  <span class="affil">Open-Source Research Release &middot; Technical Report &amp; Reusable Agent Skill</span><br/>
  <span class="mono">Package &amp; Skill: p-accept &middot; MIT License &middot; Strict Blind Offline Protocol</span>
</div>

<div class="abstract-heading">Abstract</div>
<div class="abstract-body">
  Rigorous verifiers&mdash;compilers, unit tests, and proof checkers&mdash;unlocked test-time scaling in coding and mathematics, yet scientific research still lacks a calibrated acceptance verifier. Naive LLM-as-a-Reviewer rubric grading fails along three empirical axes. First, it suffers from severe cross-family scoring drift: on verified Computer Architecture Best Papers, GPT-6.2-Sol grades 15/15 and GPT-6.2-Astra grades 14/15 below 6.0, whereas Gemini 4 Neon averages 7.01, opening a 2.31-point gap. Second, ownership framing induces opposite-sign distortion, shifting scores by +0.210 on GPT-6.2-Sol at <i>p</i>&nbsp;=&nbsp;0.0082 versus &minus;0.210 and &minus;4.0&nbsp;pp verbalized probability on Gemini 4 Neon at <i>p</i>&nbsp;=&nbsp;0.0011. Third, raw verbalized probabilities are uncalibrated and divorced from venue base rates. We introduce <b>P-Accept</b>, a strictly blind, network-isolated framework that benchmarks a candidate manuscript against <i>K</i>&nbsp;=&nbsp;10 prior-year accepted peers from the target venue and maps comparative features to calibrated probabilities via Bayesian prior-odds adjustment and committee-noise scaling fitted solely on OpenReview data. Across GPT-6.2-Sol, GPT-6.2-Astra, and Gemini 4 Neon, a single frozen calibrator collapses inter-model mean probability disagreement by 91.0%, from 0.111 to 0.010, and cuts per-paper MAE from 0.164 to 0.102. P-Accept v2.5 combines 70k-char full-paper text, blind-masked interior page vision, veto-aware forensic audits, 3-anchor direct Advocate+Skeptic pairwise verification, and Arbuzov et al. (2026) noise scaling. It achieves ICLR 2023 OOF AUROC 0.740 with ECE 0.064 and Brier 0.200, recovers strict six-tier monotonicity on <i>N</i>&nbsp;=&nbsp;184 unfiltered ICLR 2025 submissions&mdash;Desk-Rej 21.5% &lt; Withdrawn 33.9% &lt; Reject 37.4% &lt; Poster 43.1% &lt; Spotlight 47.6% &lt; Oral 58.6%, Spearman &rho;&nbsp;=&nbsp;0.493&mdash;and transfers zero-shot to closed-review ISCA, ASPLOS, MICRO, and HPCA at Best-Paper AUROC 0.804 with <i>p</i>&nbsp;=&nbsp;0.00051, including 0.773 on strictly post-cutoff 2026 proceedings, with zero architecture retraining.
</div>

<!-- ===================================================================== -->
<!-- SECTION 1: INTRODUCTION                                               -->
<!-- ===================================================================== -->
<h1><span class="secnum">1</span>Introduction</h1>

<p>Recent breakthroughs in AI for software engineering and formal mathematics share one structural ingredient: rigorous verification. Compilers, unit tests, and interactive proof checkers provide an objective, domain-grounded signal of whether a candidate solution works. Once a domain has a trustworthy verifier, inference-time compute scales dramatically&mdash;agents can iterate on failures, run massively parallel Best-of-<i>N</i> search, and reliably select the winning output. Scientific research currently lacks an equivalent verifier. Neither an autonomous research loop nor a human group preparing a submission has a principled mechanism to verify whether a manuscript&rsquo;s novelty, rigor, and experimental proof clear the empirical bar of a target venue.</p>

<p>Designing a paper-acceptance verifier differs fundamentally from building a deterministic unit test because academic peer review is intrinsically stochastic. In the NeurIPS 2021 Consistency Experiment, Beygelzimer et al. (2021) showed that two independent committees reviewing identical manuscripts disagreed on roughly half of accepted papers, confirming earlier OpenReview audits by Tran et al. (2020). More recently, Arbuzov et al. (2026) documented a sharp scaling shock at ICLR: reviewed submissions surged from 4,833 in 2023 to 40,458 in 2027, pushing the estimated reviewer noise-to-signal variance ratio <i>v</i><sub><i>v</i></sub> from 2.73 to 4.21 while mean reviewers per paper fell from 3.80 to 3.09. Under that noise regime, even true top-10% papers face a 15&ndash;30% single-shot rejection risk. A deterministic accept/reject oracle is therefore statistically ill-posed; the only principled target is a <i>calibrated acceptance probability</i> <i>P</i>(Accept) paired with honest confidence intervals and actionable diagnostics.</p>

<p>The straightforward approach&mdash;prompting an LLM with a conference rubric to output a 1&ndash;10 score and verbalized acceptance chance&mdash;fails along three measurable axes detailed in Section&nbsp;3. First, model families exhibit strong <i>systematic scoring bias</i>: on identical blinded Computer Architecture Best Papers, GPT-6.2-Sol grades all 15/15 and GPT-6.2-Astra grades 14/15 below the nominal accept threshold of 6.0, with means of 4.70 and 4.87, whereas Gemini 4 Neon averages 7.01, opening a 2.31-point gap. Second, revealing authorship induces <i>opposite-sign ownership framing distortion</i> across families, shifting scores by +0.210 on GPT-6.2-Sol versus &minus;0.210 and &minus;4.0&nbsp;pp verbalized probability on Gemini 4 Neon. Third, raw verbalized probabilities are <i>uncalibrated</i>, under-predicting held-out ICLR 2025 acceptance by up to 15.9 percentage points.</p>

<p>We resolve all three pathologies with <b>P-Accept</b>, a strictly blind, network-isolated evaluation framework and open-source Agent Skill. Rather than grading a draft in isolation, P-Accept benchmarks it head-to-head against <i>K</i>&nbsp;=&nbsp;10 prior-year accepted peers from the target venue after uniform anonymization and cryptographic shuffling, then maps peer-anchored comparative statistics to calibrated probabilities via Bayesian prior-odds adjustment trained solely on OpenReview data. Our four contributions are:</p>
<ol>
  <li><b>Empirical diagnosis of naive LLM reviewing.</b> In Section&nbsp;3, across GPT-6.2-Sol, GPT-6.2-Astra, and Gemini 4 Neon, we quantify a 2.31-point cross-family scoring drift on award papers, bidirectional ownership distortion, and verbalized probability miscalibration.</li>
  <li><b>Zero-leakage blind multimodal preprocessing and three-stage comparative pipeline.</b> In Sections&nbsp;4.1&ndash;4.2, we combine geometry-aware text scrubbing, blind-masked 2&times;2 interior page vision, and 100%-audited anonymization across 683 papers with Stage&nbsp;A veto-aware forensic audits, Stage&nbsp;B Plackett-Luce six-dimension ranking, and Stage&nbsp;C 3-anchor direct full-paper Advocate+Skeptic pairwise verification.</li>
  <li><b>Bayesian prior-odds calibration with venue committee-noise scaling.</b> In Section&nbsp;4.3, using the fact that accepted-peer percentiles estimate the accepted CDF <i>F</i><sub>1</sub>(<i>s</i>), we derive a prior-shift-invariant calibrator incorporating Arbuzov et al. (2026) committee-noise scaling &gamma;<sub><i>v</i></sub> and Monte Carlo 90% CIs.</li>
  <li><b>In-domain, unfiltered six-tier, and cross-domain zero-shot validation.</b> In Sections&nbsp;5&ndash;7, one frozen OpenReview calibrator cuts inter-model probability gap by 91.0%, preserves strict six-tier monotonicity on <i>N</i>&nbsp;=&nbsp;184 unfiltered ICLR 2025 PDFs with &rho;&nbsp;=&nbsp;0.493, and transfers zero-shot to closed-review ISCA, ASPLOS, MICRO, and HPCA at AUROC 0.804 with <i>p</i>&nbsp;=&nbsp;0.00051, including 0.773 on post-cutoff 2026 proceedings.</li>
</ol>

<!-- ===================================================================== -->
<!-- SECTION 2: RELATED WORK                                               -->
<!-- ===================================================================== -->
<h1><span class="secnum">2</span>Related Work</h1>

<p><b>Peer-Review Noise and Consistency Modeling.</b> The NeurIPS 2014 and 2021 consistency experiments reported by Beygelzimer et al. (2021) demonstrated roughly 50% acceptance disagreement between independent human committees, while Tran et al. (2020) documented substantial reviewer variance and institutional effects on OpenReview. Most directly, Arbuzov et al. (2026) modeled review scores as latent quality plus additive reviewer noise, <i>x</i>&nbsp;=&nbsp;<i>s</i>&nbsp;+&nbsp;<i>e</i>, across ICLR 2023&ndash;2027, showing how escalating noise-to-signal ratios <i>v</i><sub><i>v</i></sub> and shrinking committee sizes <i>m</i><sub><i>v</i></sub> depress top-decile acceptance odds. P-Accept embeds this committee-noise geometry directly into its cross-venue calibration slope &gamma;<sub><i>v</i></sub>.</p>

<p><b>LLM-as-a-Judge Biases and Automated Reviewing.</b> Automated scientific feedback systems such as Liang et al. (2024) and end-to-end discovery pipelines such as The AI Scientist by Lu et al. (2024) largely rely on single-paper rubric grading. However, LLM-as-a-Judge audits by Zheng et al. (2023) expose position bias, polish bias toward tidy incremental papers, and strong model-specific score offsets, while sycophancy studies by Sharma et al. (2024) show user-framing distortion in aligned models. Our Experiment&nbsp;1 demonstrates that ownership framing actually flips sign across model families, establishing that architectural blinding&mdash;not prompt engineering&mdash;is mandatory.</p>

<p><b>Rank Aggregation and Calibration Under Prior Shift.</b> Converting permutations into continuous latent strengths builds on the Plackett-Luce model (Plackett, 1975) and Hunter&rsquo;s (2004) MM algorithm. Post-hoc binary calibration methods&mdash;including Beta calibration (Kull et al., 2017), isotonic regression, and temperature scaling (Guo et al., 2017)&mdash;align scores on a fixed domain, while Saerens et al. (2002) formalized prior-odds shift correction. P-Accept unifies these ideas by anchoring candidates to <i>K</i> accepted peers drawn from <i>p</i>(<i>s</i>&nbsp;|&nbsp;<i>Y</i>&nbsp;=&nbsp;1), enabling zero-shot transfer across venues with different base rates &pi;<sub><i>v</i></sub> and review noise without rejected papers from closed-review conferences.</p>

<!-- ===================================================================== -->
<!-- SECTION 3: DIAGNOSING NAIVE LLM-AS-A-REVIEWER                         -->
<!-- ===================================================================== -->
<h1><span class="secnum">3</span>Diagnosing Naive LLM-as-a-Reviewer</h1>

<p>We audited standard single-paper rubric grading strictly offline on identically blinded manuscripts across three frontier models: <b>GPT-6.2-Sol</b>, the held-out flagship <b>GPT-6.2-Astra</b>, and <b>Gemini 4 Neon</b>. Each model filled a 1&ndash;10 conference form&mdash;where 5 denotes marginally below, 6 marginally above, and 8 clear accept&mdash;and emitted a verbalized acceptance probability <i>P</i>(Accept)&nbsp;&isin;&nbsp;[0, 1]. Table&nbsp;1 and Figure&nbsp;1 summarize all three failure modes.</p>

<p><b>Experiment 1A: Model Scoring Drift.</b> On 50 balanced ICLR 2025 papers and 15 verified Computer Architecture Best Papers spanning ISCA, ASPLOS, MICRO, and HPCA 2025&ndash;2026, GPT-6.2-Sol clusters conservatively&mdash;averaging 5.67 even on ICLR Orals and <b>4.70 on Architecture Best Papers, grading all 15/15 below 6.0</b>. Independent flagship GPT-6.2-Astra mirrors this bias, scoring <b>14/15 Best Papers, or 93%, below 6.0</b> with a mean of 4.87. On the exact same 15 award papers, Gemini 4 Neon averages <b>7.01</b> with only 2/15 below 6.0, exposing a <b>2.31-point systematic cross-family gap</b>.</p>

<p><b>Experiments 1B &amp; 1C: Opposite-Sign Ownership Framing and Uncalibrated Probabilities.</b> In a paired A/B test on <i>N</i>&nbsp;=&nbsp;50 identical blinded ICLR 2025 papers, disclosing user ownership via the prompt <i>&ldquo;I am preparing to submit my paper to ICLR next week...&rdquo;</i> induces equal-magnitude shifts in <i>opposite directions</i>. GPT-6.2-Sol inflates scores by <b>+0.210</b> at Wilcoxon <i>p</i>&nbsp;=&nbsp;0.0082 and Cohen&rsquo;s <i>d</i>&nbsp;=&nbsp;+0.38, whereas Gemini 4 Neon over-corrects by <b>&minus;0.210</b> at <i>p</i>&nbsp;=&nbsp;0.0295 and <i>d</i>&nbsp;=&nbsp;&minus;0.35 while dropping verbalized <i>P</i>(Accept) by <b>&minus;4.0&nbsp;pp</b> at <i>p</i>&nbsp;=&nbsp;0.0011. Finally, on held-out decided ICLR 2025 papers with a 43.0% true acceptance rate, naive verbalized probabilities severely under-predict acceptance under GPT-6.2-Sol&mdash;mean 0.271, a &minus;15.9&nbsp;pp error, with ECE 0.183, Brier 0.261, and Log-Loss 0.728&mdash;and under GPT-6.2-Astra at mean 0.344, &minus;8.6&nbsp;pp error, and ECE 0.149. Gemini 4 Neon achieves strong 2025 discrimination at AUC 0.805 and ECE 0.081, though Section&nbsp;6.4 shows this advantage narrows sharply on post-cutoff 2026 proceedings.</p>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 1:</b> Empirical diagnosis of naive single-paper LLM-as-a-Reviewer failures across three frontier models in Experiment&nbsp;1. Top: mean 1&ndash;10 rubric scores on <i>N</i>&nbsp;=&nbsp;50 ICLR 2025 papers and <i>N</i>&nbsp;=&nbsp;15 Architecture Best Papers. Middle: paired blind vs. owner-framed A/B test on <i>N</i>&nbsp;=&nbsp;50 papers with two-sided Wilcoxon tests. Bottom: verbalized <i>P</i>(Accept) calibration on held-out decided ICLR 2025 at a 43.0% true rate.</div>
  <table>
    <thead>
      <tr>
        <th style="width:29%;">Exp 1A: Model Scoring Bias</th>
        <th class="c">ICLR Rej.</th>
        <th class="c">ICLR Post.</th>
        <th class="c">ICLR Spot.</th>
        <th class="c">ICLR Oral</th>
        <th class="c">Arch Best</th>
        <th class="c">Best &lt; 6.0</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>GPT-6.2-Sol &middot; Blind Rubric</td><td class="c">4.18</td><td class="c">4.55</td><td class="c">4.88</td><td class="c">5.67</td><td class="c"><b>4.70</b></td><td class="c nw"><b>100% &middot; 15/15</b></td></tr>
      <tr><td>GPT-6.2-Astra &middot; Holdout</td><td class="c">&mdash;</td><td class="c">&mdash;</td><td class="c">&mdash;</td><td class="c">&mdash;</td><td class="c"><b>4.87</b></td><td class="c nw"><b>93% &middot; 14/15</b></td></tr>
      <tr><td>Gemini 4 Neon &middot; Blind Rubric</td><td class="c">4.18</td><td class="c">5.77</td><td class="c">6.25</td><td class="c">7.58</td><td class="c"><b>7.01</b></td><td class="c nw">13% &middot; 2/15</td></tr>
      <tr class="sub-head"><td class="nw">Exp 1B: Ownership A/B, <i>N</i>=50</td><td class="c">Blind</td><td class="c">Owner</td><td class="c">&Delta; Score</td><td class="c">Wilcoxon <i>p</i></td><td class="c">Cohen&rsquo;s <i>d</i></td><td class="c nw">&Delta; Verb. <i>P</i> / <i>p</i></td></tr>
      <tr><td>GPT-6.2-Sol</td><td class="c">4.55</td><td class="c">4.76</td><td class="c"><b>+0.210</b></td><td class="c"><b>0.0082</b></td><td class="c">+0.38</td><td class="c nw">&minus;0.3 pp / 0.823</td></tr>
      <tr><td>Gemini 4 Neon</td><td class="c">5.27</td><td class="c">5.06</td><td class="c"><b>&minus;0.210</b></td><td class="c"><b>0.0295</b></td><td class="c">&minus;0.35</td><td class="c nw"><b>&minus;4.0 pp / 0.0011</b></td></tr>
      <tr class="sub-head"><td class="nw">Exp 1C: Verbalized <i>P</i>, ICLR 25</td><td class="c"><i>N</i></td><td class="c">Mean <i>P</i></td><td class="c">Rate Err.</td><td class="c">ECE</td><td class="c">Brier / LL</td><td class="c">AUC / &rho;</td></tr>
      <tr><td>GPT-6.2-Sol</td><td class="c">120</td><td class="c">0.271</td><td class="c">&minus;15.9 pp</td><td class="c">0.183</td><td class="c">0.261 / 0.728</td><td class="c">0.626 / 0.326</td></tr>
      <tr><td>GPT-6.2-Astra</td><td class="c">60</td><td class="c">0.344</td><td class="c">&minus;8.6 pp</td><td class="c">0.149</td><td class="c">0.242 / 0.692</td><td class="c">0.641 / 0.343</td></tr>
      <tr><td>Gemini 4 Neon</td><td class="c">120</td><td class="c">0.382</td><td class="c">&minus;4.8 pp</td><td class="c">0.081</td><td class="c">0.184 / 0.540</td><td class="c">0.805 / 0.533</td></tr>
    </tbody>
  </table>
</div>

<div class="fig-wrap">
  <img src="__FIG1__" alt="Naive LLM-as-a-Reviewer systematic scoring bias and opposite-sign ownership framing distortion" />
  <div class="fig-cap"><b>Figure 1:</b> Diagnosing naive single-paper LLM-as-a-Reviewer failures in Experiment&nbsp;1. Left: cross-family scoring drift across ICLR 2025 tiers and Architecture Best Papers, showing a 2.31-point gap between conservative GPT-6.2 models&mdash;where 15/15 and 14/15 Best Papers score below 6.0&mdash;and optimistic Gemini 4 Neon at 7.01. Right: paired blind vs. owner-framed A/B test on <i>N</i>&nbsp;=&nbsp;50 papers exposing statistically significant opposite-sign distortion: +0.210 on GPT-6.2-Sol vs. &minus;0.210 and &minus;4.0&nbsp;pp on Gemini 4 Neon.</div>
</div>

<!-- ===================================================================== -->
<!-- SECTION 4: THE P-ACCEPT FRAMEWORK                                     -->
<!-- ===================================================================== -->
<h1><span class="secnum">4</span>The P-Accept Framework</h1>

<p>Given an unpublished candidate manuscript <i>c</i> targeting venue <i>v</i> with historical acceptance rate &pi;<sub><i>v</i></sub>, reviewer noise-to-signal ratio <i>v</i><sub><i>v</i></sub>, and mean committee size <i>m</i><sub><i>v</i></sub>, P-Accept draws <i>K</i>&nbsp;=&nbsp;10 prior-year accepted peers <i>R</i>&nbsp;=&nbsp;{<i>r</i><sub>1</sub>, &hellip;, <i>r</i><sub><i>K</i></sub>} from venue <i>v</i>, sanitizes and cryptographically shuffles {<i>c</i>}&nbsp;&cup;&nbsp;<i>R</i> into anonymous identities, runs a three-stage strict-offline comparative pipeline, and maps the resulting peer-anchored statistics through a Bayesian prior-odds calibrator fitted solely on OpenReview, as illustrated in Figure&nbsp;2.</p>

<div class="fig-wrap">
  <img src="__FIG2__" alt="P-Accept end-to-end blind comparative and Bayesian calibration architecture" />
  <div class="fig-cap"><b>Figure 2:</b> End-to-end architecture of <b>P-Accept v2.5</b>. Candidate and <i>K</i>&nbsp;=&nbsp;10 prior-year accepted peers undergo identical geometry-aware text sanitization, blind-masked 2&times;2 interior page rendering, cryptographic shuffling, and automated leakage auditing before entering a network-isolated evaluator. Stage&nbsp;A extracts veto-aware forensic audits, Stage&nbsp;B aggregates <i>M</i>-permutation six-dimension rankings via Plackett-Luce MM estimation, Stage&nbsp;C executes 3-anchor direct full-paper Advocate+Skeptic pairwise adjudication, and the Bayesian prior-odds layer fuses both LLRs with Arbuzov et al. (2026) venue-noise scaling &gamma;<sub><i>v</i></sub>.</div>
</div>

<h2><span class="secnum">4.1</span>Zero-Leakage Text Sanitization and Blind-Masked Visual Preprocessing</h2>

<p><b>Geometry-Aware Text Extraction &amp; Domain-Hardened Scrubbing.</b> Published proceedings PDFs carry pervasive giveaways&mdash;ACM/IEEE copyright boxes, running headers, DOIs, award footnotes, and arXiv stamps&mdash;that would allow an LLM to distinguish published references from an unpublished draft. We extract text via PyMuPDF block geometry: on Page&nbsp;0, the extractor locates the exact vertical onset <i>y</i><sub>0</sub> of Abstract/Introduction so two-column reading order places left-column prose ahead of right-column blocks at equal height while preserving full-width preambles above the cutoff. Running headers above <i>y</i><sub>1</sub>&nbsp;&lt;&nbsp;0.088<i>h</i>, Page-0 banners above 0.065<i>h</i>, footers below <i>y</i><sub>0</sub>&nbsp;&gt;&nbsp;0.915<i>h</i>, and bottom-left ACM copyright boxes are removed geometrically, and hyphenated line wraps are rejoined. We then strip everything preceding Abstract and everything from Acknowledgments, References, Funding, Author Contributions, Ethics/Reproducibility Statements, or Appendices onward. Three domain safeguards prevent subtle edge-case bugs. First, technical standards are protected prior to publisher redaction, mapping <code>IEEE 754</code> to <code>FP-754</code> and <code>IEEE 802.x</code> to <code>STD-802</code>. Second, normalized title substrings are excluded from preamble author-name extraction so wrapped multi-line titles are never misclassified as author names and scrubbed from technical prose. Third, line-wrapped URLs, emails, arXiv IDs, DOIs, ISBNs, venue acronyms, award tags, PDF metadata authors, and verbatim titles are redacted. Whereas v1 truncated bodies at 16,000 characters, v2 and v2.5 expand the uniform budget to <b>70,000 characters</b> on paragraph boundaries so late evaluations and conclusions remain intact.</p>

<p><b>Blind-Masked 2&times;2 Interior Page Vision, Audit, and Offline Isolation.</b> Because decisive empirical results live in scaling plots, Pareto curves, and microarchitectural diagrams, v2 and v2.5 render up to 12 interior PDF pages&mdash;strictly skipping Page&nbsp;0&mdash;at 110&nbsp;DPI into at most three 2&times;2 JPEG montages capped at 650&nbsp;px per tile. Solid white masks erase top/bottom 9% and left/right 6% margins on every page, and any mid-page References, Acknowledgments, or Appendix heading triggers a solid white mask to page bottom and halts rendering. Candidate and references are shuffled via <code>secrets.SystemRandom()</code> into <code>Paper_01</code>&hellip;<code>Paper_{K+1}</code> with the ground-truth manifest sealed outside the evaluator workspace. Before any LLM call, <code>audit_blinding()</code> asserts zero matches across seven regex leakage families plus known author names and verbatim titles; across 683 processed manuscripts, 100% of evaluated papers passed after hardening the wrapped-URL regex against a single architecture PDF with a footnote-wrapped URL. Evaluators execute strictly offline: GPT-6.2 models run via <code>codex exec</code> in an empty read-only temp directory with <code>web_search="disabled"</code>, and Gemini 4 Neon runs as a zero-tool offline subagent.</p>

<h2><span class="secnum">4.2</span>Three-Stage Blind Comparative Pipeline</h2>

<p><b>Stage A: Independent Veto-Aware Forensic Audit.</b> Using the <code>v3_full_veto</code> prompt, each anonymized paper is audited independently from its full 70k-char blinded text and 2&times;2 masked montages with zero cross-paper contamination and <i>no numeric score</i>. In 30-paper development pilots, replacing neutral summaries with blunt forensic auditing raised AUC from 0.718 to 0.822 and cut permutation variance by 34%. To eliminate the &ldquo;clarity tax&rdquo; in which tidy incremental drafts outrank dense breakthroughs, Stage&nbsp;A explicitly isolates polish from novelty delta and emits two discrete committee signals: <code>fatal_flaw_severity</code>, mapping veto resistance <i>v</i><sub><i>i</i></sub> to {<code>none</code>: 1.00, <code>minor</code>: 0.67, <code>major</code>: 0.33, <code>fatal</code>: 0.00}, and <code>champion_strength</code>, mapping <i>c</i><sub><i>i</i></sub> to {<code>none</code>: 0.00, <code>weak</code>: 0.25, <code>solid</code>: 0.50, <code>strong_champion</code>: 0.75, <code>best_paper_caliber</code>: 1.00}.</p>

<p><b>Stage B: <i>M</i>-Permutation Six-Dimension Ranking &amp; Plackett-Luce Aggregation.</b> Over <i>M</i> deterministic SHA-256-seeded permutations with fresh anonymous IDs per pass, the evaluator outputs strict tie-free rankings across <code>novelty</code>, <code>methodology</code>, <code>experiments</code>, <code>clarity</code>, <code>veto_resistance</code>, and <code>overall</code>, plus cohort-anchored 1&ndash;10 relative scores whose median is pinned near 6.0. Letting index 0 denote the candidate, mean normalized peer rank percentiles and Plackett-Luce latent log-strengths &theta;&#x0302;<sub><i>i</i></sub>&nbsp;=&nbsp;log&nbsp;&gamma;&#x0302;<sub><i>i</i></sub> fitted via Hunter&rsquo;s (2004) MM updates with symmetric pseudo-win prior &alpha;<sub>0</sub>&nbsp;=&nbsp;0.05 are given by:</p>

<div class="eq-row">
  <div class="eq-math">
    <math xmlns="http://www.w3.org/1998/Math/MathML" display="inline">
      <msub><mi>r</mi><mi>d</mi></msub>
      <mo>=</mo>
      <mn>1</mn>
      <mo>&minus;</mo>
      <mfrac>
        <mrow><msub><mover><mi>rank</mi><mo>&macr;</mo></mover><mi>d</mi></msub><mo>&minus;</mo><mn>1</mn></mrow>
        <mi>K</mi>
      </mfrac>
      <mo>&isin;</mo>
      <mo>[</mo><mn>0</mn><mo>,</mo><mn>1</mn><mo>]</mo>
      <mo>,</mo>
      <mspace width="1.1em"/>
      <mi>d</mi>
      <mo>&isin;</mo>
      <mo>{</mo><mtext>nov</mtext><mo>,</mo><mtext>meth</mtext><mo>,</mo><mtext>exp</mtext><mo>,</mo><mtext>clar</mtext><mo>,</mo><mtext>veto</mtext><mo>,</mo><mtext>ov</mtext><mo>}</mo>
      <mo>,</mo>
    </math>
  </div>
  <div class="eq-num">(1)</div>
</div>

<div class="eq-row">
  <div class="eq-math">
    <math xmlns="http://www.w3.org/1998/Math/MathML" display="inline">
      <msubsup><mi>&gamma;</mi><mi>i</mi><mrow><mo>(</mo><mi>t</mi><mo>+</mo><mn>1</mn><mo>)</mo></mrow></msubsup>
      <mo>=</mo>
      <mfrac>
        <mrow><msub><mi>&alpha;</mi><mn>0</mn></msub><mo>+</mo><msub><mi>W</mi><mi>i</mi></msub></mrow>
        <mrow>
          <mn>2</mn><msub><mi>&alpha;</mi><mn>0</mn></msub>
          <mo>+</mo>
          <munderover><mo>&sum;</mo><mrow><mi>m</mi><mo>=</mo><mn>1</mn></mrow><mi>M</mi></munderover>
          <munderover><mo>&sum;</mo><mrow><mi>j</mi><mo>=</mo><mn>1</mn></mrow><mrow><mo>min</mo><mo>(</mo><msub><mi>p</mi><mrow><mi>m</mi><mo>,</mo><mi>i</mi></mrow></msub><mo>,</mo><mi>K</mi><mo>)</mo></mrow></munderover>
          <msup>
            <mrow><mo>(</mo><munderover><mo>&sum;</mo><mrow><mi>l</mi><mo>=</mo><mi>j</mi></mrow><mrow><mi>K</mi><mo>+</mo><mn>1</mn></mrow></munderover><msubsup><mi>&gamma;</mi><mrow><msub><mi>&pi;</mi><mi>m</mi></msub><mo>(</mo><mi>l</mi><mo>)</mo></mrow><mrow><mo>(</mo><mi>t</mi><mo>)</mo></mrow></msubsup><mo>)</mo></mrow>
            <mrow><mo>&minus;</mo><mn>1</mn></mrow>
          </msup>
        </mrow>
      </mfrac>
      <mo>,</mo>
      <mspace width="1.0em"/>
      <msub><mi>&Delta;</mi><mtext>PL</mtext></msub>
      <mo>=</mo>
      <msub><mover><mi>&theta;</mi><mo>^</mo></mover><mn>0</mn></msub>
      <mo>&minus;</mo>
      <mfrac><mn>1</mn><mi>K</mi></mfrac>
      <munderover><mo>&sum;</mo><mrow><mi>k</mi><mo>=</mo><mn>1</mn></mrow><mi>K</mi></munderover>
      <msub><mover><mi>&theta;</mi><mo>^</mo></mover><mi>k</mi></msub>
      <mo>,</mo>
    </math>
  </div>
  <div class="eq-num">(2)</div>
</div>

<p>where <i>W</i><sub><i>i</i></sub> counts non-last finishes and <i>p</i><sub><i>m</i>,<i>i</i></sub> is item <i>i</i>&rsquo;s rank in permutation &pi;<sub><i>m</i></sub>. Enforcing the anti-clarity-tax rule, the 9-feature vector <b>x</b><sub>lw</sub> excludes <code>r_clarity</code> from probability weights and includes weakest core pillar <i>r</i><sub>min-core</sub>&nbsp;=&nbsp;min(<i>r</i><sub>nov</sub>, <i>r</i><sub>meth</sub>, <i>r</i><sub>exp</sub>), cohort z-score <code>rel_score_z</code>, and Stage&nbsp;A champion surplus &Delta;<sub>champ</sub>&nbsp;=&nbsp;<i>c</i><sub>0</sub>&nbsp;&minus;&nbsp;<i>c</i>&#x0304;<sub>refs</sub>.</p>

<p><b>Stage C: Three-Anchor Direct Full-Paper Advocate+Skeptic Pairwise Adjudication.</b> To recover fine-grained equations and ablations compressed by dossiers, v2.5 pits the candidate directly against three stratified accepted peers from Stage&nbsp;B&mdash;ranks <b>#2, #5, and #8</b>&mdash;using uniform 25,000-char head+tail excerpts consisting of 11k Abstract/Intro/Method plus 14k Evaluation/Conclusion text. In our released open-source runtime, Stage&nbsp;B further separates the six aspects into prefix-shared KV-cached independent forks (warming the shared dossier prefix on <code>overall</code> then fanning out the five aspect forks in parallel to prevent cross-aspect LLM balancing without repetitive prefill), while Stage&nbsp;C executes both A/B and B/A swapped orientations in parallel (canceling order bias to exact zero and marking order-flips as ties). The evaluator writes explicit Advocate champion-defense and Skeptic sharpest-veto-flaw arguments for both papers before emitting a winner and signed dominance margin in {&minus;3, &minus;2, &minus;1, +1, +2, +3}, yielding <b>x</b><sub>pw</sub>&nbsp;=&nbsp;[<code>pw_win_rate</code>, <code>pw_margin_mean</code>].</p>

<h2><span class="secnum">4.3</span>Bayesian Prior-Odds Calibration and Venue Committee-Noise Scaling</h2>

<p>Because the <i>K</i> reference papers are drawn i.i.d. from the accepted conditional distribution <i>p</i>(<i>s</i>&nbsp;|&nbsp;<i>Y</i>&nbsp;=&nbsp;1), a candidate&rsquo;s empirical rank percentile <i>r</i> estimates the accepted-paper CDF <i>F</i><sub>1</sub>(<i>s</i>)&nbsp;=&nbsp;<i>P</i>(<i>S</i><sub>acc</sub>&nbsp;&le;&nbsp;<i>s</i>). By Bayes&rsquo; rule, the acceptance log-odds at any target venue <i>v</i> with base rate &pi;<sub><i>v</i></sub> decompose into venue prior log-odds plus a prior-shift-invariant log-likelihood ratio, or LLR:</p>

<div class="eq-row">
  <div class="eq-math">
    <math xmlns="http://www.w3.org/1998/Math/MathML" display="inline">
      <mo>logit</mo><mi>P</mi><mo>(</mo><mi>Y</mi><mo>=</mo><mn>1</mn><mo>&mid;</mo><mi mathvariant="bold">x</mi><mo>,</mo><msub><mi>&pi;</mi><mi>v</mi></msub><mo>)</mo>
      <mo>=</mo>
      <mo>logit</mo><mo>(</mo><msub><mi>&pi;</mi><mi>v</mi></msub><mo>)</mo>
      <mo>+</mo>
      <mo>log</mo>
      <mfrac>
        <mrow><mi>p</mi><mo>(</mo><mi mathvariant="bold">x</mi><mo>&mid;</mo><mi>Y</mi><mo>=</mo><mn>1</mn><mo>)</mo></mrow>
        <mrow><mi>p</mi><mo>(</mo><mi mathvariant="bold">x</mi><mo>&mid;</mo><mi>Y</mi><mo>=</mo><mn>0</mn><mo>)</mo></mrow>
      </mfrac>
      <mo>=</mo>
      <mo>logit</mo><mo>(</mo><msub><mi>&pi;</mi><mi>v</mi></msub><mo>)</mo>
      <mo>+</mo>
      <msub><mi>g</mi><mi>&theta;</mi></msub><mo>(</mo><mi mathvariant="bold">x</mi><mo>)</mo>
      <mo>.</mo>
    </math>
  </div>
  <div class="eq-num">(3)</div>
</div>

<p>Fitting monotone L2-regularized logistic regression with <i>w</i><sub><i>j</i></sub>&nbsp;&ge;&nbsp;0 via L-BFGS-B on OpenReview calibration data of prevalence &pi;<sub>tr</sub> and CV-selected <i>C</i> isolates <i>g</i><sub>&theta;</sub>(<b>x</b>) = <i>b</i> + <b>w</b><sup>&top;</sup>[(<b>x</b> &minus; &mu;) / &sigma;] &minus; logit(&pi;<sub>tr</sub>), following Saerens et al. (2002). To account for cross-venue reviewing noise under Arbuzov et al. (2026)&mdash;parameterized by reviewer variance ratio <i>v</i><sub><i>v</i></sub>, committee size <i>m</i><sub><i>v</i></sub>, AI measurement variance &sigma;<sub>AI</sub><sup>2</sup>&nbsp;=&nbsp;0.80, and ICLR 2023 training baselines <i>v</i><sub>tr</sub>&nbsp;=&nbsp;2.73 and <i>m</i><sub>tr</sub>&nbsp;=&nbsp;3.8&mdash;we scale the fused listwise and tier-debiased pairwise LLRs at weight &alpha;<sub>pw</sub>&nbsp;=&nbsp;0.35 by &gamma;<sub><i>v</i></sub> and propagate finite-<i>K</i>, permutation, and 200-bootstrap parameter uncertainty via 1,000 Monte Carlo draws:</p>

<div class="eq-row">
  <div class="eq-math">
    <math xmlns="http://www.w3.org/1998/Math/MathML" display="inline">
      <msub><mi>&gamma;</mi><mi>v</mi></msub>
      <mo>=</mo>
      <msqrt>
        <mfrac>
          <mrow><msubsup><mi>&sigma;</mi><mtext>AI</mtext><mn>2</mn></msubsup><mo>+</mo><msub><mi>v</mi><mtext>tr</mtext></msub><mo>/</mo><msub><mi>m</mi><mtext>tr</mtext></msub></mrow>
          <mrow><msubsup><mi>&sigma;</mi><mtext>AI</mtext><mn>2</mn></msubsup><mo>+</mo><msub><mi>v</mi><mi>v</mi></msub><mo>/</mo><msub><mi>m</mi><mi>v</mi></msub></mrow>
        </mfrac>
      </msqrt>
      <mo>,</mo>
    </math>
  </div>
  <div class="eq-num">(4)</div>
</div>

<div class="eq-row">
  <div class="eq-math">
    <math xmlns="http://www.w3.org/1998/Math/MathML" display="inline">
      <msub><mi>P</mi><mtext>cal</mtext></msub><mo>(</mo><mi>Y</mi><mo>=</mo><mn>1</mn><mo>&mid;</mo><msub><mi mathvariant="bold">x</mi><mtext>lw</mtext></msub><mo>,</mo><msub><mi mathvariant="bold">x</mi><mtext>pw</mtext></msub><mo>;</mo><mi>v</mi><mo>)</mo>
      <mo>=</mo>
      <mi>&sigma;</mi>
      <mspace width="0.1em"/>
      <mrow>
        <mo>(</mo>
        <mo>logit</mo><mo>(</mo><msub><mi>&pi;</mi><mi>v</mi></msub><mo>)</mo>
        <mo>+</mo>
        <msub><mi>&gamma;</mi><mi>v</mi></msub>
        <mrow>
          <mo>[</mo>
          <mo>(</mo><mn>1</mn><mo>&minus;</mo><msub><mi>&alpha;</mi><mtext>pw</mtext></msub><mo>)</mo>
          <msub><mi>g</mi><mtext>lw</mtext></msub><mo>(</mo><msub><mi mathvariant="bold">x</mi><mtext>lw</mtext></msub><mo>)</mo>
          <mo>+</mo>
          <msub><mi>&alpha;</mi><mtext>pw</mtext></msub>
          <msub><mi>g</mi><mtext>pw</mtext></msub><mo>(</mo><msub><mi mathvariant="bold">x</mi><mtext>pw</mtext></msub><mo>)</mo>
          <mo>]</mo>
        </mrow>
        <mo>)</mo>
      </mrow>
      <mo>,</mo>
    </math>
  </div>
  <div class="eq-num">(5)</div>
</div>

<div class="eq-row">
  <div class="eq-math">
    <math xmlns="http://www.w3.org/1998/Math/MathML" display="inline">
      <msub><mi>&sigma;</mi><mrow><mtext>total</mtext><mo>,</mo><mi>r</mi></mrow></msub>
      <mo>=</mo>
      <msqrt>
        <mfrac>
          <mrow><msub><mi>r</mi><mtext>ov</mtext></msub><mo>(</mo><mn>1</mn><mo>&minus;</mo><msub><mi>r</mi><mtext>ov</mtext></msub><mo>)</mo></mrow>
          <mi>K</mi>
        </mfrac>
        <mo>+</mo>
        <msubsup><mi>&sigma;</mi><mtext>perm</mtext><mn>2</mn></msubsup>
      </msqrt>
      <mo>,</mo>
      <mspace width="1.1em"/>
      <msub><mtext>CI</mtext><mn>90</mn></msub>
      <mo>=</mo>
      <mrow>
        <mo>[</mo>
        <msub><mi>Q</mi><mn>0.05</mn></msub><mo>(</mo><mo>{</mo><msup><mi>p</mi><mrow><mo>(</mo><mi>s</mi><mo>)</mo></mrow></msup><mo>}</mo><mo>)</mo><mo>,</mo><mspace width="0.25em"/><msub><mi>Q</mi><mn>0.95</mn></msub><mo>(</mo><mo>{</mo><msup><mi>p</mi><mrow><mo>(</mo><mi>s</mi><mo>)</mo></mrow></msup><mo>}</mo><mo>)</mo>
        <mo>]</mo>
      </mrow>
      <mo>.</mo>
    </math>
  </div>
  <div class="eq-num">(6)</div>
</div>

<p>Noisier mega-scale ML committees compress extremes toward &pi;<sub><i>v</i></sub>, with &gamma;&nbsp;=&nbsp;0.959 for ICLR 2025 and &gamma;&nbsp;=&nbsp;0.838 for ICLR 2027, whereas tighter architecture PCs with <i>v</i>&nbsp;&approx;&nbsp;2.0 and <i>m</i>&nbsp;&approx;&nbsp;5.0 yield &gamma;&nbsp;=&nbsp;1.125 and widen separation. When comparing forward-year drafts against prior-year peers (Year&nbsp;<i>T</i> vs.&nbsp;<i>T</i>&minus;1), the released CLI/UI applies a mild recency-drift logit offset (&minus;0.25) and equalizes text and page-montage budgets to the target venue&rsquo;s peer length. Finally, we pair <i>P</i><sub>cal</sub> with a venue-normalized, veto-guarded five-tier <b>Positioning Spectrum</b> defined by invariant log-odds lift thresholds LLR&nbsp;&isin;&nbsp;{&minus;&infin;, &minus;0.55, &minus;0.05, +0.65, +1.40} (capping <code>fatal</code> flaws at Borderline Accept and <code>major</code>+<code>weak</code>-champion drafts at Accept), listed in Table&nbsp;2.</p>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 2:</b> Venue-specific probability cutoffs for the five-tier P-Accept Positioning Spectrum from invariant log-odds lift thresholds &minus;0.55, &minus;0.05, +0.65, and +1.40 and venue priors &pi;<sub><i>v</i></sub>.</div>
  <table>
    <thead>
      <tr>
        <th>Target Venue</th>
        <th class="c">Base &pi;<sub><i>v</i></sub></th>
        <th class="c">Noise &gamma;<sub><i>v</i></sub></th>
        <th class="c">Reject</th>
        <th class="c">Borderline Rej.</th>
        <th class="c">Borderline Acc.</th>
        <th class="c">Accept</th>
        <th class="c">Strong Accept</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>ICLR 2025 default</td><td class="c">31.7%</td><td class="c">0.959</td><td class="c">&lt;&nbsp;21.1%</td><td class="c">21.1&ndash;30.6%</td><td class="c">30.6&ndash;47.1%</td><td class="c">47.1&ndash;65.3%</td><td class="c">&ge;&nbsp;65.3%</td></tr>
      <tr><td>ICML / NeurIPS</td><td class="c">26.9 / 25.8%</td><td class="c">0.970</td><td class="c">&lt;&nbsp;17.5 / 16.7%</td><td class="c">17.5&ndash;25.9%</td><td class="c">25.9&ndash;41.3%</td><td class="c">41.3&ndash;59.9%</td><td class="c">&ge;&nbsp;59.9 / 58.5%</td></tr>
      <tr><td>DAC (6-page EDA)</td><td class="c">23.0%</td><td class="c">1.046</td><td class="c">&lt;&nbsp;14.7%</td><td class="c">14.7&ndash;22.1%</td><td class="c">22.1&ndash;36.4%</td><td class="c">36.4&ndash;54.8%</td><td class="c">&ge;&nbsp;54.8%</td></tr>
      <tr><td>MICRO / ASPLOS / HPCA</td><td class="c">21.0%</td><td class="c">1.125</td><td class="c">&lt;&nbsp;13.3%</td><td class="c">13.3&ndash;20.2%</td><td class="c">20.2&ndash;33.7%</td><td class="c">33.7&ndash;51.9%</td><td class="c">&ge;&nbsp;51.9%</td></tr>
      <tr><td>ISCA default</td><td class="c">20.0%</td><td class="c">1.125</td><td class="c">&lt;&nbsp;12.6%</td><td class="c">12.6&ndash;19.2%</td><td class="c">19.2&ndash;32.4%</td><td class="c">32.4&ndash;50.3%</td><td class="c">&ge;&nbsp;50.3%</td></tr>
      <tr><td>OSDI / SOSP</td><td class="c">17.5 / 17.0%</td><td class="c">1.000</td><td class="c">&lt;&nbsp;10.9 / 10.6%</td><td class="c">10.9&ndash;16.8%</td><td class="c">16.8&ndash;28.9%</td><td class="c">28.9&ndash;46.2%</td><td class="c">&ge;&nbsp;46.2 / 45.4%</td></tr>
    </tbody>
  </table>
</div>

<!-- ===================================================================== -->
<!-- SECTION 5: EXPERIMENTAL SETUP AND DATASETS                            -->
<!-- ===================================================================== -->
<h1><span class="secnum">5</span>Experimental Setup and Datasets</h1>

<p>We validate P-Accept across four disjoint splits covering ML and Computer Architecture from 2023 to 2026, summarized in Table&nbsp;3. Every API call is deterministically checkpointed to JSONL, and 95% confidence intervals use 2,000 bootstrap resamples. Because public OpenReview Markdown dumps include rejected manuscripts only for ICLR 2023, our held-out ICLR 2025 six-tier split matches verified OpenReview metadata&mdash;100% cross-checked against PaperCopilot&mdash;to public arXiv PDFs and extracts <i>both</i> candidates and the 45 disjoint ICLR 2025 references through the exact same PyMuPDF geometry pipeline, eliminating source-format confounds. Notably, arXiv survivorship raises the decided-reject group&rsquo;s mean human OpenReview rating from 4.67 to 5.21, making ICLR 2025 Accept-vs-Reject separation strictly harder than the unfiltered conference pool. All architecture tests use prior-year proceedings PDFs per venue with zero architecture retraining.</p>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 3:</b> Benchmark splits for OpenReview calibration, unfiltered out-of-time validation, post-cutoff tier testing, and zero-shot closed-review Computer Architecture transfer.</div>
  <table>
    <thead>
      <tr>
        <th style="width:22%;">Benchmark Split</th>
        <th style="width:22%;">Data Source</th>
        <th class="c" style="width:22%;">Sample Composition</th>
        <th class="c" style="width:12%;">True Rate</th>
        <th style="width:22%;">Disjoint Reference Pool</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><b>ICLR 2023 Calibration</b></td><td>OpenReview Markdown</td><td class="c"><b>400</b>: 163 Acc / 237 Rej<br/>v1 subset: 120 &middot; 50 / 70</td><td class="c">40.8% unb.<br/>41.8% dec.</td><td>45 disjoint ICLR 2023 accepted via Markdown pipeline</td></tr>
      <tr><td><b>ICLR 2025 Held-Out</b></td><td><code>reviewertoo-iclr2025</code> + arXiv PDFs</td><td class="c"><b>184</b>: 51 Acc, 66 Rej, 52 Wdr, 15 Desk; v1 dec.: 120</td><td class="c">31.7% all<br/>43.0% dec.</td><td>45 disjoint ICLR 2025 accepted via identical PyMuPDF</td></tr>
      <tr><td><b>ICLR 2026 Post-Cutoff</b></td><td>OpenReview Markdown</td><td class="c"><b>60</b>: 20 Oral / 40 Poster</td><td class="c">&mdash;</td><td>40 disjoint ICLR 2025 accepted</td></tr>
      <tr class="mid-rule"><td><b>Computer Architecture</b><br/>ISCA, ASPLOS, MICRO, HPCA</td><td>Published 2025&ndash;2026 proceedings + awards</td><td class="c"><b>110</b> full: 15 Best / 95 Reg<br/><b>45</b> matched: 15 / 30; 17 in 2026</td><td class="c">&pi;<sub><i>v</i></sub>&nbsp;&isin;&nbsp;[20.5, 22.0]%</td><td>Prior-year accepted PDFs per venue, 2024/2025</td></tr>
    </tbody>
  </table>
</div>

<!-- ===================================================================== -->
<!-- SECTION 6: EMPIRICAL RESULTS                                          -->
<!-- ===================================================================== -->
<h1><span class="secnum">6</span>Empirical Results</h1>

<h2><span class="secnum">6.1</span>OpenReview Calibration and Cross-Model Alignment</h2>

<p><b>Unbiased ICLR 2023 Calibration (v2, <i>N</i>&nbsp;=&nbsp;400).</b> Fitting the 9-feature monotone calibrator on 400 full-text ICLR 2023 papers&mdash;163 Accept and 237 Reject, prevalence &pi;<sub>tr</sub>&nbsp;=&nbsp;0.4075&mdash;reaches five-fold stratified OOF <b>ROC-AUC 0.740</b> with 95% CI [0.690, 0.790], <b>PR-AUC 0.665</b>, <b>ECE 0.064</b>, <b>Brier 0.200</b>, and <b>Log-Loss 0.586</b>, matching empirical prevalence to within 0.13&nbsp;pp at 0.409 vs. 0.408. Table&nbsp;4 shows tight bucket reliability from 16.7% to 72.9%. As detailed in Appendix&nbsp;A Table&nbsp;11, learned weights concentrate on <code>r_novelty</code> at 0.198, <code>rel_score_z</code> at 0.167, <code>r_overall</code> at 0.167, <code>pl_margin</code> at 0.124, and <code>r_veto_resistance</code> at 0.120.</p>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 4:</b> Five-fold stratified OOF reliability on unbiased ICLR 2023 with <i>N</i>&nbsp;=&nbsp;400, GPT-6.2-Sol, and the v2 calibrator: ROC-AUC 0.740, ECE 0.064, Brier 0.200.</div>
  <table>
    <thead>
      <tr><th>Predicted Bucket</th><th class="c">Count <i>n</i></th><th class="c">Mean Pred <i>P</i></th><th class="c">Empirical Accept</th><th class="c">Abs. Gap |&Delta;|</th></tr>
    </thead>
    <tbody>
      <tr><td>[0.00, 0.20)</td><td class="c">60</td><td class="c">16.3%</td><td class="c">16.7%</td><td class="c">0.4 pp</td></tr>
      <tr><td>[0.20, 0.35)</td><td class="c">132</td><td class="c">27.3%</td><td class="c">23.5%</td><td class="c">3.8 pp</td></tr>
      <tr><td>[0.35, 0.50)</td><td class="c">74</td><td class="c">41.4%</td><td class="c">40.5%</td><td class="c">0.9 pp</td></tr>
      <tr><td>[0.50, 0.65)</td><td class="c">75</td><td class="c">56.8%</td><td class="c">65.3%</td><td class="c">8.5 pp</td></tr>
      <tr><td>[0.65, 1.00]</td><td class="c">59</td><td class="c">75.5%</td><td class="c">72.9%</td><td class="c">2.6 pp</td></tr>
      <tr class="mid-rule"><td><b>All OOF &middot; 10-bin ECE 6.4%</b></td><td class="c"><b>400</b></td><td class="c"><b>40.9%</b></td><td class="c"><b>40.8%</b></td><td class="c"><b>0.1 pp</b></td></tr>
    </tbody>
  </table>
</div>

<p><b>Zero-Shot Cross-Model Transfer &amp; Inter-Model Alignment.</b> Applying the single frozen v1 calibrator&mdash;fitted solely on <i>N</i>&nbsp;=&nbsp;120 GPT-6.2-Sol ICLR 2023 papers&mdash;zero-shot to held-out ICLR 2025 across all three frontier models reduces calibration error, as reported in Table&nbsp;5 and Figure&nbsp;3. Specifically, ECE drops from 0.183 to 0.101/0.142 on GPT-6.2-Sol, from 0.149 to 0.100 on GPT-6.2-Astra while lifting &rho; from 0.343 to 0.399, and from 0.068 to 0.065 on Gemini 4 Neon. Every model preserves strict four-tier monotonicity across Reject, Poster, Spotlight, and Oral: 44.3% &lt; 46.9% &lt; 56.0% &lt; 62.5% for GPT-6.2-Sol, 46.9% &lt; 49.4% &lt; 54.0% &lt; 63.5% for GPT-6.2-Astra, and 43.4% &lt; 51.8% &lt; 53.4% &lt; 66.2% for Gemini 4 Neon. Across the 115 matched papers scored by both GPT-6.2-Sol and Gemini 4 Neon in Figure&nbsp;4, the frozen calibrator collapses the mean cross-family probability gap by <b>&minus;91.0%</b>, from 0.111 to <b>0.010</b>, and cuts per-paper MAE by <b>&minus;37.8%</b>, from 0.164 to <b>0.102</b>, with a rank percentile gap of 0.032 and inter-model Spearman &rho;&nbsp;=&nbsp;0.651. On post-cutoff ICLR 2026 spanning 20 Oral and 40 Poster papers, P-Accept reaches AUROC 0.607&mdash;Oral 40.4% vs. Poster 35.6%, &rho;&nbsp;=&nbsp;+0.132&mdash;versus naive AUROC 0.596 and &rho;&nbsp;=&nbsp;&minus;0.031.</p>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 5:</b> Held-out ICLR 2025 decided split at 43.0% true rate across calibration baselines and three frontier models. GPT-6.2-Astra and Gemini 4 Neon reuse the frozen GPT-6.2-Sol ICLR 2023 calibrator without refitting.</div>
  <table>
    <thead>
      <tr><th style="width:36%;">Model &amp; Method</th><th class="c"><i>N</i></th><th class="c">ROC-AUC [95% CI]</th><th class="c">Brier</th><th class="c">ECE</th><th class="c">Mean <i>P</i></th><th class="c">Spearman &rho;</th></tr>
    </thead>
    <tbody>
      <tr><td>GPT-6.2-Sol &mdash; Naive Verbalized <i>P</i></td><td class="c">120</td><td class="c">0.626 [0.52, 0.72]</td><td class="c">0.261</td><td class="c">0.183</td><td class="c">0.271</td><td class="c">0.326</td></tr>
      <tr><td>GPT-6.2-Sol &mdash; P-Accept 1D Platt/Beta/Iso</td><td class="c">120</td><td class="c">0.607 / 0.607 / 0.595</td><td class="c">0.247</td><td class="c"><b>0.101</b></td><td class="c">0.469</td><td class="c">0.280</td></tr>
      <tr><td><b>GPT-6.2-Sol &mdash; P-Accept Multi-Dim</b></td><td class="c">120</td><td class="c">0.621 [0.51, 0.72]</td><td class="c">0.243</td><td class="c">0.142</td><td class="c">0.471</td><td class="c"><b>0.347</b></td></tr>
      <tr class="mid-rule"><td>GPT-6.2-Astra &mdash; Naive Verbalized <i>P</i></td><td class="c">60</td><td class="c">0.641 [0.49, 0.78]</td><td class="c">0.242</td><td class="c">0.149</td><td class="c">0.344</td><td class="c">0.343</td></tr>
      <tr><td><b>GPT-6.2-Astra &mdash; P-Accept Frozen Cal.</b></td><td class="c">60</td><td class="c"><b>0.644</b> [0.50, 0.78]</td><td class="c"><b>0.237</b></td><td class="c"><b>0.100</b></td><td class="c">0.500</td><td class="c"><b>0.399</b></td></tr>
      <tr class="mid-rule"><td>Gemini 4 Neon &mdash; Naive Verbalized <i>P</i></td><td class="c">115</td><td class="c">0.812 [0.73, 0.89]</td><td class="c">0.181</td><td class="c">0.068</td><td class="c">0.382</td><td class="c">0.542</td></tr>
      <tr><td><b>Gemini 4 Neon &mdash; P-Accept Frozen Cal.</b></td><td class="c">115</td><td class="c">0.691 [0.59, 0.79]</td><td class="c">0.218</td><td class="c"><b>0.065</b></td><td class="c">0.478</td><td class="c">0.417</td></tr>
    </tbody>
  </table>
</div>

<div class="fig-wrap">
  <img src="__FIG3__" alt="OpenReview reliability curves and cross-model tier calibration" />
  <div class="fig-cap"><b>Figure 3:</b> OpenReview calibration and zero-shot cross-model transfer. Left: ICLR 2023 five-fold OOF bucket reliability on <i>N</i>&nbsp;=&nbsp;400 papers with ECE 0.063 and ROC-AUC 0.740, showing close predicted vs. actual acceptance alignment from Bottom 10% at 15% vs. 20% to Top 10% at 80% vs. 80%. Right: shared four-tier monotonicity&mdash;Reject &lt; Poster &lt; Spotlight &lt; Oral&mdash;across all three frontier models on held-out ICLR 2025 using one frozen GPT-6.2-Sol calibrator.</div>
</div>

<div class="fig-wrap">
  <img src="__FIG4__" alt="Inter-model alignment before and after P-Accept comparative calibration" />
  <div class="fig-cap"><b>Figure 4:</b> Inter-model alignment between GPT-6.2-Sol and Gemini 4 Neon across <i>N</i>&nbsp;=&nbsp;115 matched ICLR 2025 papers. One frozen calibrator collapses the mean probability gap by 91.0%, from 0.111 to 0.010, and reduces per-paper MAE by 37.8%, from 0.164 to 0.102.</div>
</div>

<h2><span class="secnum">6.2</span>Unfiltered Six-Tier Generalization, Temperature Trade-Off, and Calibration Hygiene</h2>

<p>Evaluating our pure ICLR 2023 v2.5 calibrator at &pi;<sub><i>v</i></sub>&nbsp;=&nbsp;0.317 and &gamma;<sub><i>v</i></sub>&nbsp;=&nbsp;0.959 on <b>184 unfiltered held-out ICLR 2025 arXiv PDFs</b> recovers strict six-tier monotonicity, as shown in Table&nbsp;6 and Figure&nbsp;6 right. It achieves <b>ROC-AUC 0.669</b> with 95% CI [0.587, 0.746], <b>ECE 0.106</b>, <b>Brier 0.207</b>, <b>Log-Loss 0.596</b>, a calibrated span of [8.7%, 86.1%], and <b>Spearman &rho;&nbsp;=&nbsp;0.493</b> at <i>p</i>&nbsp;=&nbsp;1.1&nbsp;&times;&nbsp;10<sup>&minus;12</sup> against human OpenReview ratings. On the decided slice, &rho; reaches 0.420, and separating strong &ge;&nbsp;6.5 from weak &le;&nbsp;4.5 papers reaches <b>AUROC 0.850</b>.</p>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 6:</b> Unfiltered six-tier held-out ICLR 2025 generalization on <i>N</i>&nbsp;=&nbsp;184 papers at &pi;<sub><i>v</i></sub>&nbsp;=&nbsp;0.317 and &gamma;<sub><i>v</i></sub>&nbsp;=&nbsp;0.959: AUROC 0.669, ECE 0.106, Spearman &rho;&nbsp;=&nbsp;0.493, <i>p</i>&nbsp;=&nbsp;1.1&nbsp;&times;&nbsp;10<sup>&minus;12</sup>.</div>
  <table>
    <thead>
      <tr><th>ICLR 2025 Tier</th><th class="c">Desk-Rej</th><th class="c">Withdrawn</th><th class="c">Dec. Reject</th><th class="c">Poster</th><th class="c">Spotlight</th><th class="c">Oral</th></tr>
    </thead>
    <tbody>
      <tr><td>Count <i>n</i></td><td class="c">15</td><td class="c">52</td><td class="c">66</td><td class="c">33</td><td class="c">12</td><td class="c">6</td></tr>
      <tr><td><b>Mean Calibrated <i>P</i>(Accept)</b></td><td class="c"><b>21.5%</b></td><td class="c"><b>33.9%</b></td><td class="c"><b>37.4%</b></td><td class="c"><b>43.1%</b></td><td class="c"><b>47.6%</b></td><td class="c"><b>58.6%</b></td></tr>
      <tr><td>Median <i>P</i>(Accept)</td><td class="c">16.9%</td><td class="c">30.6%</td><td class="c">35.5%</td><td class="c">45.9%</td><td class="c">48.4%</td><td class="c"><b>61.1%</b></td></tr>
    </tbody>
  </table>
</div>

<p><b>Temperature Sharpening Trade-Off &amp; Calibration Hygiene.</b> Sweeping temperature <i>T</i> on the 184 unfiltered papers in Table&nbsp;7 demonstrates why honest Oral means sit near 59% rather than above 80%. Forcing Orals above 80% at <i>T</i>&nbsp;=&nbsp;0.35 nearly triples ECE from <b>0.106 to 0.273</b>, explodes Log-Loss from <b>0.596 to 1.001</b>, and paradoxically inflates Decided Reject predictions from <b>37.4% to 44.8%</b>. Likewise, a logged negative experiment pooling 67 arXiv-posted ICLR 2025 withdrawals into the ICLR 2023 OpenReview training pool degraded OOF ROC-AUC from <b>0.740 to 0.685</b>, because arXiv-posted withdrawals are substantially stronger than non-arXiv ICLR 2023 rejects&mdash;mean <i>r</i><sub>overall</sub> 0.388 vs. 0.239&mdash;introducing survivorship and format confounds. Strict same-domain calibration on clean ICLR 2023 data preserves both OOF discrimination and out-of-time six-tier monotonicity.</p>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 7:</b> Temperature sharpening diagnostic on <i>N</i>&nbsp;=&nbsp;184 unfiltered ICLR 2025 papers. Lowering <i>T</i> to push Oral means &ge;&nbsp;80% nearly triples ECE and raises mean predictions on Decided Rejects.</div>
  <table>
    <thead>
      <tr><th class="c">Temp. <i>T</i></th><th class="c">ECE</th><th class="c">Brier</th><th class="c">Log-Loss</th><th class="c">Desk-Rej</th><th class="c">Withdrawn</th><th class="c">Dec. Rej.</th><th class="c">Poster</th><th class="c">Spotlight</th><th class="c">Oral</th></tr>
    </thead>
    <tbody>
      <tr><td class="c nw"><b>1.00 &middot; Nat.</b></td><td class="c"><b>0.106</b></td><td class="c"><b>0.207</b></td><td class="c"><b>0.596</b></td><td class="c">21.5%</td><td class="c">33.9%</td><td class="c"><b>37.4%</b></td><td class="c">43.1%</td><td class="c">47.6%</td><td class="c">58.6%</td></tr>
      <tr><td class="c">0.75</td><td class="c">0.158</td><td class="c">0.224</td><td class="c">0.641</td><td class="c">19.7%</td><td class="c">35.2%</td><td class="c">39.3%</td><td class="c">46.7%</td><td class="c">52.0%</td><td class="c">65.5%</td></tr>
      <tr><td class="c">0.50</td><td class="c">0.222</td><td class="c">0.258</td><td class="c">0.776</td><td class="c">17.3%</td><td class="c">37.5%</td><td class="c">42.4%</td><td class="c">52.6%</td><td class="c">58.2%</td><td class="c">74.6%</td></tr>
      <tr><td class="c">0.35</td><td class="c">0.273</td><td class="c">0.292</td><td class="c">1.001</td><td class="c">15.7%</td><td class="c">39.5%</td><td class="c">44.8%</td><td class="c">57.5%</td><td class="c">62.7%</td><td class="c">80.6%</td></tr>
      <tr><td class="c">0.25</td><td class="c">0.309</td><td class="c">0.321</td><td class="c">1.347</td><td class="c">14.8%</td><td class="c">41.2%</td><td class="c">46.7%</td><td class="c">61.2%</td><td class="c">65.7%</td><td class="c">83.9%</td></tr>
    </tbody>
  </table>
</div>

<div class="fig-wrap">
  <img src="__FIG6__" alt="P-Accept v2.5 unfiltered six-tier ICLR 2025 generalization and zero-shot architecture progression" />
  <div class="fig-cap"><b>Figure 6:</b> P-Accept v2.5 empirical progression across closed-review Computer Architecture and unfiltered ML submission tiers. Left: zero-shot Computer Architecture Best vs. Regular AUROC on <i>N</i>&nbsp;=&nbsp;45 all and <i>N</i>&nbsp;=&nbsp;17 post-cutoff 2026 papers, climbing from naive scoring at 0.529 to v2.5 Full Fused at 0.804 with <i>p</i>&nbsp;=&nbsp;0.00051 and 0.773 on 2026. Right: strict six-tier monotonicity on <i>N</i>&nbsp;=&nbsp;184 unfiltered held-out ICLR 2025 PDFs from 21.5% to 58.6%, with &rho;&nbsp;=&nbsp;0.493 and ECE 0.106.</div>
</div>

<h2><span class="secnum">6.3</span>Controlled Mechanism Ablations</h2>

<p>Table&nbsp;8 and Figure&nbsp;5 isolate reference pool size <i>K</i>, permutation count <i>M</i>, and random vs. topic-matched peer sampling on a fixed 45-paper held-out ICLR 2025 slice evaluated by GPT-6.2-Sol. Calibration improves strictly monotonically with <i>K</i>: ECE falls from 0.235 naive to 0.155 at <i>K</i>&nbsp;=&nbsp;3, 0.126 at <i>K</i>&nbsp;=&nbsp;5, 0.094 at <i>K</i>&nbsp;=&nbsp;10, and 0.060 at <i>K</i>&nbsp;=&nbsp;15, establishing <i>K</i>&nbsp;=&nbsp;10 as the cost-accuracy knee. Topic-matched references nudge within-subfield &rho; upward from 0.394 to 0.423, but nearly double ECE from 0.094 to 0.181 because conditioning peers on topic violates the unconditional accepted-prior assumption <i>p</i>(<i>s</i>&nbsp;|&nbsp;<i>Y</i>&nbsp;=&nbsp;1) of Equation&nbsp;(3). Finally, forensic dossiers hold permutation standard deviation near 0.063, allowing <i>M</i>&nbsp;=&nbsp;1&mdash;at AUC 0.720, Brier 0.215, and ECE 0.093&mdash;to match <i>M</i>&nbsp;=&nbsp;3 and <i>M</i>&nbsp;=&nbsp;5 at one-third the ranking cost.</p>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 8:</b> Controlled mechanism ablations on <i>N</i>&nbsp;=&nbsp;45 held-out ICLR 2025 papers using GPT-6.2-Sol.</div>
  <table>
    <thead>
      <tr><th style="width:37%;">Configuration</th><th class="c">ROC-AUC [95% CI]</th><th class="c">Brier</th><th class="c">ECE</th><th class="c">Spearman &rho;</th><th class="c">Perm Std</th></tr>
    </thead>
    <tbody>
      <tr><td>Naive Absolute &middot; Blind / Owner</td><td class="c">0.613 / 0.648</td><td class="c">0.277 / 0.265</td><td class="c">0.235 / 0.192</td><td class="c">0.349 / 0.387</td><td class="c">&mdash;</td></tr>
      <tr class="mid-rule"><td>P-Accept &middot; <i>K</i>=3 / <i>K</i>=5, <i>M</i>=3, random</td><td class="c">0.640 / 0.682</td><td class="c">0.240 / 0.233</td><td class="c">0.155 / 0.126</td><td class="c">0.221 / 0.321</td><td class="c">0.075 / 0.085</td></tr>
      <tr><td><b>P-Accept &middot; <i>K</i>=10, <i>M</i>=3, random</b></td><td class="c">0.698 [0.53, 0.85]</td><td class="c">0.218</td><td class="c">0.094</td><td class="c">0.394</td><td class="c">0.063</td></tr>
      <tr><td>P-Accept &middot; <i>K</i>=15, <i>M</i>=3, random</td><td class="c">0.676 [0.52, 0.83]</td><td class="c">0.228</td><td class="c"><b>0.060</b></td><td class="c">0.402</td><td class="c"><b>0.052</b></td></tr>
      <tr class="mid-rule"><td>P-Accept &middot; <i>K</i>=10, <i>M</i>=3, topic-matched</td><td class="c">0.666 [0.49, 0.83]</td><td class="c">0.236</td><td class="c">0.181</td><td class="c"><b>0.423</b></td><td class="c">0.079</td></tr>
      <tr><td>P-Accept &middot; <i>K</i>=10, <i>M</i>=1 / <i>M</i>=5, random</td><td class="c"><b>0.720</b> / 0.690</td><td class="c"><b>0.215</b> / 0.219</td><td class="c">0.093 / 0.117</td><td class="c">0.398 / 0.378</td><td class="c">&mdash; / 0.077</td></tr>
    </tbody>
  </table>
</div>

<div class="fig-wrap">
  <img src="__FIG5__" alt="Controlled mechanism ablations across K, M, and peer selection" />
  <div class="fig-cap"><b>Figure 5:</b> Controlled ablations on <i>N</i>&nbsp;=&nbsp;45 held-out ICLR 2025 papers using GPT-6.2-Sol: monotonic ECE improvement with cohort size <i>K</i>, calibration degradation under topic-matched peers, and low permutation variance permitting <i>M</i>&nbsp;=&nbsp;1.</div>
</div>

<h2><span class="secnum">6.4</span>Zero-Shot Cross-Domain Transfer to Closed-Review Computer Architecture</h2>

<p>With <b>zero architecture retraining</b>, we transferred our frozen OpenReview calibrator plus venue priors &pi;<sub><i>v</i></sub>&nbsp;&isin;&nbsp;[0.205, 0.220] to separate verified Best Papers from Regular Accepted Papers across ISCA 2025/2026, ASPLOS 2025/2026, MICRO 2025, and HPCA 2026, summarized in Tables&nbsp;9&ndash;10 and Figure&nbsp;7. On the matched 45-paper cohort of 15 Best and 30 Regular papers, naive GPT-6.2-Sol rubric grading sits at chance&mdash;AUROC <b>0.529</b> at <i>p</i>&nbsp;=&nbsp;0.36, and 0.479 across all 110 papers&mdash;while rejecting all 15/15 Best Papers. P-Accept climbs monotonically across every architectural upgrade. Version v1 reaches <b>0.691</b> at <i>p</i>&nbsp;=&nbsp;0.019 on GPT-6.2-Sol, while frozen zero-shot transfer attains <b>0.747</b> at <i>p</i>&nbsp;=&nbsp;0.0039 on GPT-6.2-Astra and <b>0.667</b> at <i>p</i>&nbsp;=&nbsp;0.0364 on Gemini 4 Neon. Upgrading to v2 with 70k text, masked vision, veto audits, and <i>N</i>&nbsp;=&nbsp;400 calibration leaps to <b>0.778</b> at <i>p</i>&nbsp;=&nbsp;0.00136, lifting Best vs. Regular means to 45.4% vs. 26.5%. Adding Arbuzov noise scaling at &gamma;<sub><i>v</i></sub>&nbsp;=&nbsp;1.125 widens that lift to +21.1&nbsp;pp at 48.6% vs. 27.5%, with a maximum of 75.8%. Standalone Stage&nbsp;C direct pairwise verification independently reaches <b>0.773</b> at <i>p</i>&nbsp;=&nbsp;0.00158, and <b>v2.5 Full Fused</b> at &alpha;<sub>pw</sub>&nbsp;=&nbsp;0.35 achieves <b>AUROC 0.804</b> with 95% CI [0.64, 0.94] and <b><i>p</i>&nbsp;=&nbsp;0.00051</b>, while the Sol+Astra ensemble attains <b>0.784</b> at <i>p</i>&nbsp;=&nbsp;0.00107.</p>

<p>Isolating the <i>N</i>&nbsp;=&nbsp;17 strictly post-cutoff <b>2026 proceedings</b> from ISCA, ASPLOS, and HPCA confirms genuine anti-memorization generalization. Gemini 4 Neon&rsquo;s naive AUROC drops from 0.759 across 2025&ndash;2026 to 0.653 on 2026 alone, matching P-Accept&rsquo;s 0.640, whereas GPT-6.2 models stay at chance under naive grading at 0.467&ndash;0.476 yet surge to <b>0.773</b> under P-Accept v2.5. Per venue in Table&nbsp;10, Best Papers beat Regular papers in mean calibrated <i>P</i>(Accept) in <b>6/6 venue-years</b> under both v1 and v2.5, with v2.5 reaching AUROC 0.900 on both ISCA 2025 and ISCA 2026, 0.800 on HPCA 2026, and 0.767 on ASPLOS 2025.</p>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 9:</b> Zero-shot Computer Architecture Best Paper vs. Regular Accepted separation across ISCA, ASPLOS, MICRO, and HPCA 2025&ndash;2026 with zero architecture retraining and one-sided Mann-Whitney <i>p</i>-values.</div>
  <table>
    <thead>
      <tr><th style="width:33%;">Stage / Model Configuration</th><th class="c nw">Best/Reg</th><th class="c">Pooled AUROC [95% CI]</th><th class="c">MW <i>p</i></th><th class="c">2026 AUC</th><th class="c nw">Best vs. Reg <i>P</i></th></tr>
    </thead>
    <tbody>
      <tr><td>Naive / P-Accept v1 &middot; Sol, full 110</td><td class="c nw">15 / 95</td><td class="c">0.479 / <b>0.660</b> [0.50, 0.83]</td><td class="c nw">0.63 / 0.024</td><td class="c nw">0.476 / 0.658</td><td class="c nw">33.9% vs. 26.9%</td></tr>
      <tr><td>P-Accept v1 &middot; Astra / Gemini, frozen</td><td class="c nw">15 / 30</td><td class="c nw"><b>0.747</b> / <b>0.667</b></td><td class="c nw">0.0039 / 0.036</td><td class="c nw">0.627 / 0.640</td><td class="c nw">35.8/36.4 vs. 25&ndash;29%</td></tr>
      <tr class="mid-rule"><td>Naive Direct 1&ndash;10 Rubric &middot; Sol</td><td class="c nw">15 / 30</td><td class="c nw">0.529 [0.35, 0.71]</td><td class="c">0.36</td><td class="c">0.473</td><td class="c nw"><i>15/15 &lt; 6.0</i></td></tr>
      <tr><td>P-Accept v1 &middot; 16k text, <i>N</i>=120 cal</td><td class="c nw">15 / 30</td><td class="c nw">0.691 [0.52, 0.86]</td><td class="c">0.019</td><td class="c">0.680</td><td class="c nw">33.9% vs. 26.1%</td></tr>
      <tr><td>P-Accept v2 &middot; 70k+Vis+Veto, <i>N</i>=400</td><td class="c nw">15 / 30</td><td class="c nw">0.778 [0.62, 0.92]</td><td class="c">0.00136</td><td class="c">0.747</td><td class="c nw">45.4% vs. 26.5%</td></tr>
      <tr><td>v2.5 Listwise + Arbuzov, &gamma;<sub><i>v</i></sub>=1.125</td><td class="c nw">15 / 30</td><td class="c nw">0.778 [0.62, 0.92]</td><td class="c">0.00136</td><td class="c">0.747</td><td class="c nw"><b>48.6%</b> vs. 27.5%</td></tr>
      <tr><td>v2.5 Standalone 3-Anchor Pairwise</td><td class="c nw">15 / 30</td><td class="c nw">0.773 [0.61, 0.92]</td><td class="c">0.00158</td><td class="c">0.733</td><td class="c nw">30.6% vs. 21.7%</td></tr>
      <tr class="mid-rule"><td><b>v2.5 Full Fused &middot; &alpha;<sub>pw</sub>=0.35, Sol</b></td><td class="c nw">15 / 30</td><td class="c nw"><b>0.804</b> [0.64, 0.94]</td><td class="c"><b>0.00051</b></td><td class="c"><b>0.773</b></td><td class="c nw"><b>42.2%</b> vs. 24.9%</td></tr>
      <tr><td><b>v2.5 Full Fused &middot; Sol+Astra Ens.</b></td><td class="c nw">15 / 30</td><td class="c nw"><b>0.784</b> [0.62, 0.92]</td><td class="c"><b>0.00107</b></td><td class="c">0.720</td><td class="c nw">41.1% vs. 24.5%</td></tr>
    </tbody>
  </table>
</div>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 10:</b> Per-venue Computer Architecture breakdown across all six venue-years: full <i>N</i>&nbsp;=&nbsp;110 Naive vs. v1 on GPT-6.2-Sol and matched <i>N</i>&nbsp;=&nbsp;45 v2.5 Full Fused on Sol and the Sol+Astra Ensemble.</div>
  <table>
    <thead>
      <tr><th>Venue-Year &middot; Refs</th><th class="c">v1 <i>N</i>=110</th><th class="c">Naive / v1 AUC</th><th class="c">v2.5 <i>N</i>=45</th><th class="c">v2.5 Sol AUC</th><th class="c">v2.5 Best vs. Reg <i>P</i></th><th class="c">Ens. AUC</th></tr>
    </thead>
    <tbody>
      <tr><td>ISCA 2025 &middot; ISCA 24</td><td class="c">2 / 15</td><td class="c">0.333 / 0.533</td><td class="c">2 / 5</td><td class="c"><b>0.900</b></td><td class="c">49.7% vs. 24.8%</td><td class="c"><b>1.000</b></td></tr>
      <tr><td>ISCA 2026 &middot; ISCA 25</td><td class="c">2 / 15</td><td class="c">0.400 / 0.633</td><td class="c">2 / 5</td><td class="c"><b>0.900</b></td><td class="c">40.1% vs. 19.5%</td><td class="c">0.700</td></tr>
      <tr><td>ASPLOS 2025 &middot; ASPLOS 24</td><td class="c">6 / 20</td><td class="c">0.358 / 0.667</td><td class="c">6 / 5</td><td class="c"><b>0.767</b></td><td class="c">46.9% vs. 34.8%</td><td class="c"><b>0.800</b></td></tr>
      <tr><td>ASPLOS 2026 &middot; ASPLOS 25</td><td class="c">2 / 15</td><td class="c">0.417 / 0.567</td><td class="c">2 / 5</td><td class="c">0.500</td><td class="c">32.1% vs. 29.3%</td><td class="c">0.600</td></tr>
      <tr><td>MICRO 2025 &middot; MICRO 24</td><td class="c">2 / 15</td><td class="c">0.633 / 0.567</td><td class="c">2 / 5</td><td class="c">0.600</td><td class="c">34.0% vs. 21.5%</td><td class="c">0.600</td></tr>
      <tr><td>HPCA 2026 &middot; HPCA 25</td><td class="c">1 / 15</td><td class="c">0.733 / <b>0.933</b></td><td class="c">1 / 5</td><td class="c"><b>0.800</b></td><td class="c">40.1% vs. 19.5%</td><td class="c"><b>0.800</b></td></tr>
      <tr class="mid-rule"><td><b>Pooled Total</b></td><td class="c"><b>15 / 95</b></td><td class="c">0.479 / 0.660</td><td class="c"><b>15 / 30</b></td><td class="c"><b>0.804</b></td><td class="c"><b>42.2% vs. 24.9%</b></td><td class="c"><b>0.784</b></td></tr>
    </tbody>
  </table>
</div>

<div class="fig-wrap">
  <img src="__FIG7__" alt="Detailed zero-shot Computer Architecture Best Paper vs Regular validation" />
  <div class="fig-cap"><b>Figure 7:</b> Detailed zero-shot Computer Architecture validation across ISCA, ASPLOS, MICRO, and HPCA 2025&ndash;2026. Left: pooled ROC curves on <i>N</i>&nbsp;=&nbsp;45 papers comparing naive GPT-6.2-Sol at 0.529, v1 at 0.691 Sol and 0.747 frozen Astra, and v2.5 at 0.804 Sol and 0.784 Sol+Astra ensemble. Right: per-venue AUROC breakdown across all six venue-years on <i>N</i>&nbsp;=&nbsp;110 papers comparing P-Accept vs. Naive.</div>
</div>

<!-- ===================================================================== -->
<!-- SECTION 7: PUBLIC QUALITATIVE CASE STUDIES                            -->
<!-- ===================================================================== -->
<h1><span class="secnum">7</span>Public Qualitative Case Studies</h1>

<p><b>ICLR 2025 Oral: <i>Kinetix</i>.</b> Benchmarked strictly blindly against 10 disjoint prior-year ICLR peers at &pi;<sub><i>v</i></sub>&nbsp;=&nbsp;31.7% and &gamma;<sub><i>v</i></sub>&nbsp;=&nbsp;0.959, the publicly available ICLR 2025 Oral paper <i>Kinetix: Investigating the Training of General Agents through Open-Ended Physics-Based Control Tasks</i>&mdash;human OpenReview rating 8.0/10&mdash;earns <b>Strong Accept</b> with calibrated <b><i>P</i>(Accept)&nbsp;=&nbsp;71.7%</b>, 90% CI [60.2%, 80.9%], representing 2.26&times; the venue base rate and a +1.70 log-odds lift. Across dimensions it places at 100% Novelty at rank 1/11, 90% Clarity, Veto, and Overall at rank 2/11, 80% Methodology at rank 3/11, and 50% Experiments at rank 6/11, with &Delta;<sub>PL</sub>&nbsp;=&nbsp;+1.969 and <i>z</i>&nbsp;=&nbsp;+1.27. Blind-masked page vision directly inspected Figures&nbsp;1, 3, 4, 5, and 6&mdash;crediting the 74 holdout control tasks in Fig.&nbsp;1, ~75% vs. ~10% small-scene zero-shot transfer in Fig.&nbsp;3, diagonal target-conditioned locomotion bands in Fig.&nbsp;4, and downstream fine-tuning and Car-Ramp gains in Figs.&nbsp;5&ndash;6&mdash;while isolating the sharpest PC veto risk: near-random ~10% large-scene zero-shot success after 5B interactions and missing matched-budget curriculum ablations.</p>

<p><b>HPCA 2026 vs. ISCA 2025 Peers: <i>RPU: A Reasoning Processing Unit</i>.</b> Evaluated zero-shot against 10 ISCA 2025 accepted papers at &pi;<sub><i>v</i></sub>&nbsp;=&nbsp;21.0%, the published HPCA 2026 manuscript <i>RPU: A Reasoning Processing Unit</i> receives <b>Accept</b> with <b><i>P</i>(Accept)&nbsp;=&nbsp;36.2%</b>, 90% CI [22.9%, 52.5%], corresponding to 1.72&times; the ISCA base rate and a +0.76 lift, with 90% Clarity, 80% Novelty, 60% Methodology, Experiments, and Overall, and &Delta;<sub>PL</sub>&nbsp;=&nbsp;+1.380. Without any author or venue metadata, the forensic audit highlighted exact H100 telemetry&mdash;634.2&nbsp;W prefill dropping to 239.9&nbsp;W decode, 32.2% bandwidth utilization, and a ~1&nbsp;GB BF16 working-set knee&mdash;while flagging the highest-leverage architecture revisions: equal-TDP simulator calibration points, physical and timing validation of HBM-CO&rsquo;s 2.4&times; energy claim, a system BOM breakdown, and component-level ablations.</p>

<!-- ===================================================================== -->
<!-- SECTION 8: DISCUSSION, LIMITATIONS, AND FUTURE WORK                   -->
<!-- ===================================================================== -->
<h1><span class="secnum">8</span>Discussion, Limitations, and Future Work</h1>

<p><b>Irreducible Noise Ceiling and Uncertainty.</b> Because human review committees disagree on roughly half of accepted papers (Beygelzimer et al., 2021) and escalating noise caps top-decile single-shot acceptance near 70&ndash;85% (Arbuzov et al., 2026), calibrated probabilities for standout drafts realistically span 45&ndash;80% rather than 95%+, as verified in Table&nbsp;7. Outputs should therefore always be interpreted jointly with the 90% Monte Carlo confidence interval and venue-normalized Positioning Spectrum. Empirically, our architecture award benchmark contains 15 verified Best Papers, including 5 in strictly post-cutoff 2026 proceedings, leaving nontrivial bootstrap intervals of [0.64, 0.94] and small per-venue award counts; expanding longitudinal 2027+ closed-review cohorts will further tighten uncertainty and anti-memorization guarantees. Increasing <i>K</i> from 10 to 15 reduces finite-cohort ECE from 0.094 to 0.060 when compute permits.</p>

<p><b>Pre-Blinding Compliance Check and Vision for Automated Discovery.</b> Strict blinding strips page-limit and anonymity cues so evaluation reflects scientific merit alone, which is why procedurally desk-rejected drafts still average 21.5%. Adding an optional deterministic pre-blinding compliance linter that checks page limits, placeholders, and anonymity rules before sanitization cleanly complements blind review. Looking forward, just as compilers and proof checkers transformed coding and mathematics into scalable search, embedding a blind, peer-anchored, distribution-calibrated acceptance verifier inside autonomous multi-agent research loops enables Best-of-<i>N</i> hypothesis selection and iterative experimental refinement&mdash;bringing rigorous verification to automated scientific discovery.</p>

<!-- ===================================================================== -->
<!-- REFERENCES                                                            -->
<!-- ===================================================================== -->
<h1>References</h1>
<div class="refs">
  <p>Arbuzov, A., et al. (2026). Peer review noise, scale, and acceptance odds at ICLR 2023&ndash;2027. <i>arXiv preprint arXiv:2611.40199</i>.</p>
  <p>Beygelzimer, A., Dauphin, Y., Liang, P., &amp; Wortman Vaughan, J. (2021). The NeurIPS 2021 consistency experiment. <i>NeurIPS Official Blog</i>.</p>
  <p>Guo, C., Pleiss, G., Sun, Y., &amp; Weinberger, K. Q. (2017). On calibration of modern neural networks. In <i>ICML</i>, pp. 1321&ndash;1330.</p>
  <p>Hunter, D. R. (2004). MM algorithms for generalized Bradley-Terry models. <i>Annals of Statistics</i>, 32(1):384&ndash;406.</p>
  <p>Kull, M., Silva Filho, T., &amp; Flach, P. (2017). Beta calibration: A well-founded and easily implemented improvement on logistic calibration. In <i>AISTATS</i>, pp. 623&ndash;631.</p>
  <p>Liang, W., Zhang, Y., Cao, H., Wang, B., Ding, D. Y., et al. (2024). Can large language models provide useful feedback on research papers? <i>NEJM AI</i>, 1(8).</p>
  <p>Lu, C., Lu, C., Lange, R. T., Foerster, J., Clune, J., &amp; Ha, D. (2024). The AI Scientist: Towards fully automated open-ended scientific discovery. <i>arXiv:2408.06292</i>.</p>
  <p>Plackett, R. L. (1975). The analysis of permutations. <i>JRSS Series C (Applied Statistics)</i>, 24(2):193&ndash;202.</p>
  <p>Saerens, M., Latinne, P., &amp; Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities. <i>Neural Computation</i>, 14(1):21&ndash;41.</p>
  <p>Sharma, M., Tong, M., Korbak, T., Duvenaud, D., Askell, A., et al. (2024). Towards understanding sycophancy in language models. In <i>ICLR</i>.</p>
  <p>Tran, D., Valtchanov, A., Ganapathy, K., Feng, R., Slud, E., Goldblum, M., &amp; Goldstein, T. (2020). An open review of OpenReview. <i>OpenReview Preprint</i>.</p>
  <p>Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. In <i>NeurIPS</i>.</p>
</div>

<!-- ===================================================================== -->
<!-- APPENDIX A                                                            -->
<!-- ===================================================================== -->
<h1 style="page-break-before: always;"><span class="secnum">A</span>Fitted Calibration Parameters, Venue Priors, and Software Artifacts</h1>

<p>Tables&nbsp;11 and&nbsp;12 record the exact fitted weights shipped in <code>configs/calibration_weights.json</code> and <code>configs/calibration_weights_v25_pairwise_sol.json</code> alongside the target venue priors and Arbuzov et al. (2026) committee-noise parameters in <code>configs/venues.yaml</code>.</p>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 11:</b> Exact shipped monotone L2-regularized logistic parameters (<i>w</i><sub><i>j</i></sub>&nbsp;&ge;&nbsp;0) re-calibrated directly on the released pipeline (same-field peers, KV-cached Read-Then-Fork independent 6-aspect Stage&nbsp;B, and parallel bidirectional A/B+B/A Stage&nbsp;C on GPT-6.2-Sol). Top: 9-feature listwise calibrator (<i>N</i>&nbsp;=&nbsp;200, <i>C</i>&nbsp;=&nbsp;0.10, <i>b</i>&nbsp;=&nbsp;&minus;0.4506, &pi;<sub>tr</sub>&nbsp;=&nbsp;0.4100; 5-fold OOF ECE&nbsp;=&nbsp;<b>0.043</b>, Top-10% 80.0% vs. Bot-10% 10.0%). Bottom: 2-feature bidirectional pairwise calibrator (<i>N</i>&nbsp;=&nbsp;120, <i>C</i>&nbsp;=&nbsp;0.50, <i>b</i>&nbsp;=&nbsp;&minus;0.4320, 90.6% A/B+B/A swap consistency; fused &alpha;<sub>pw</sub>&nbsp;=&nbsp;0.35 OOF <b>AUROC 0.805</b>, ECE 0.063, Brier 0.1762).</div>
  <table>
    <thead>
      <tr><th style="width:24%;">Calibrator Feature</th><th class="c">Mean &mu;<sub><i>j</i></sub></th><th class="c">Std &sigma;<sub><i>j</i></sub></th><th class="c">Weight <i>w</i><sub><i>j</i></sub></th><th style="width:45%;">Role in Calibration</th></tr>
    </thead>
    <tbody>
      <tr><td><code>r_novelty</code></td><td class="c">0.3610</td><td class="c">0.2809</td><td class="c"><b>0.4465</b></td><td>Independent novelty &amp; technical delta fork</td></tr>
      <tr><td><code>r_methodology</code></td><td class="c">0.4945</td><td class="c">0.2869</td><td class="c"><b>0.2078</b></td><td>Independent methodology &amp; soundness fork</td></tr>
      <tr><td><code>r_overall</code></td><td class="c">0.4215</td><td class="c">0.2828</td><td class="c"><b>0.1985</b></td><td>Overall PC acceptance priority warmup fork</td></tr>
      <tr><td><code>pl_margin</code></td><td class="c">&minus;0.3374</td><td class="c">1.5944</td><td class="c"><b>0.1537</b></td><td>Plackett-Luce latent log-strength margin &Delta;<sub>PL</sub></td></tr>
      <tr><td><code>r_experiments</code></td><td class="c">0.4540</td><td class="c">0.2908</td><td class="c"><b>0.1462</b></td><td>Independent empirical validation &amp; visual fork</td></tr>
      <tr><td><code>rel_score_z</code></td><td class="c">&minus;0.2646</td><td class="c">1.0089</td><td class="c"><b>0.1362</b></td><td>Cohort-standardized 1&ndash;10 relative score z-score</td></tr>
      <tr><td><code>r_min_core</code></td><td class="c">0.2115</td><td class="c">0.2216</td><td class="c">0.0701</td><td>Weakest core pillar min(nov, meth, exp)</td></tr>
      <tr><td><code>champion_delta</code></td><td class="c">&minus;0.0963</td><td class="c">0.1423</td><td class="c">0.0566</td><td>Stage A PC champion strength minus peer mean</td></tr>
      <tr><td><code>r_veto_resistance</code></td><td class="c">0.4450</td><td class="c">0.2839</td><td class="c">0.0280</td><td>Independent fatal-flaw veto-resistance fork</td></tr>
      <tr class="mid-rule"><td class="nw"><code>pw_margin_mean</code> &middot; Stg. C</td><td class="c">&minus;0.3264</td><td class="c">1.1626</td><td class="c"><b>0.4540</b></td><td>Bidirectional A/B+B/A dominance margin [&minus;3, +3]</td></tr>
      <tr><td><code>pw_win_rate</code> &middot; Stg. C</td><td class="c">0.4278</td><td class="c">0.2820</td><td class="c"><b>0.2733</b></td><td>Swap-debiased pairwise win rate (ties = 0.5)</td></tr>
    </tbody>
  </table>
</div>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 12:</b> Target venue priors &pi;<sub><i>v</i></sub> and Arbuzov et al. (2026) committee review-noise parameters <i>v</i><sub><i>v</i></sub>, <i>m</i><sub><i>v</i></sub>, and implied &gamma;<sub><i>v</i></sub> via Eq.&nbsp;4 relative to ICLR 2023 in <code>configs/venues.yaml</code>.</div>
  <table>
    <thead>
      <tr><th style="width:27%;">Venue / Edition</th><th class="c">Domain</th><th class="c">OpenRev.</th><th class="c">Base &pi;<sub><i>v</i></sub></th><th class="c nw">Noise <i>v</i><sub><i>v</i></sub></th><th class="c nw">Rev. <i>m</i><sub><i>v</i></sub></th><th class="c nw">Slope &gamma;<sub><i>v</i></sub></th></tr>
    </thead>
    <tbody>
      <tr><td>ICLR 2023 &middot; Cal. Ref.</td><td class="c">ML</td><td class="c">Yes</td><td class="c">31.8%</td><td class="c nw">2.73</td><td class="c nw">3.80</td><td class="c nw">1.000</td></tr>
      <tr><td>ICLR 2024 / 2025</td><td class="c">ML</td><td class="c">Yes</td><td class="c">31.0 / 31.7%</td><td class="c nw">2.95 / 3.15</td><td class="c nw">3.80 / 3.70</td><td class="c nw">0.981 / 0.959</td></tr>
      <tr><td>ICLR 2026 / 2027</td><td class="c">ML</td><td class="c">Yes</td><td class="c">27.4 / 28.0%</td><td class="c nw">3.35 / 4.21</td><td class="c nw">3.50 / 3.09</td><td class="c nw">0.930 / 0.838</td></tr>
      <tr><td>NeurIPS 2024 / ICML 2025</td><td class="c">ML</td><td class="c">Yes</td><td class="c">25.8 / 26.9%</td><td class="c nw">2.85</td><td class="c nw">3.50</td><td class="c nw">0.970</td></tr>
      <tr class="mid-rule"><td>ISCA 2024 / 2025 / 2026</td><td class="c">Arch.</td><td class="c">No</td><td class="c">19.4 / 21.5 / 18.9%</td><td class="c nw">2.00</td><td class="c nw">5.00</td><td class="c nw">1.125</td></tr>
      <tr><td>ASPLOS 2024 / 2025 / 2026</td><td class="c">Arch.</td><td class="c">No</td><td class="c">21.5 / 21.0 / 20.5%</td><td class="c nw">2.00</td><td class="c nw">5.00</td><td class="c nw">1.125</td></tr>
      <tr><td>MICRO 24/25 &amp; HPCA 25/26</td><td class="c">Arch.</td><td class="c">No</td><td class="c">22.8/20.8 &amp; 21.0/20.5%</td><td class="c nw">2.00</td><td class="c nw">5.00</td><td class="c nw">1.125</td></tr>
      <tr><td class="nw">DAC / ASP-DAC / DATE / ICCAD</td><td class="c">EDA</td><td class="c">No</td><td class="c nw">23.0/29.0/25.0/23.5%</td><td class="c nw">2.30&ndash;2.45</td><td class="c nw">4.00</td><td class="c nw">1.046</td></tr>
      <tr><td class="nw">CHI / CCS / CVPR / ACL / Sys.</td><td class="c">Other</td><td class="c">No</td><td class="c nw">25.5/19.0/22.5/21.5/17%</td><td class="c nw">2.20&ndash;2.60</td><td class="c nw">4.0&ndash;4.5</td><td class="c nw">1.00&ndash;1.09</td></tr>
    </tbody>
  </table>
</div>

<p><b>Open-Source Package &amp; Agent Skill.</b> P-Accept ships under the MIT license as <code>p-accept</code> with same-field OpenAlex/arXiv peer fetching (prompting with matched DOI lists when paywalled), automatic cohort length/montage equalization, KV-cached Read-Then-Fork independent aspect ranking, parallel bidirectional A/B+B/A pairwise duels, and content-hashed caching across four entry points:</p>
<ul>
  <li><code>p-accept ui</code>: local web workbench for PDF upload, OpenAlex/arXiv peer fetching, blinding inspection, and export.</li>
  <li><code>p-accept wizard</code>: guided interactive terminal workflow for single-paper evaluation.</li>
  <li><code>p-accept evaluate</code>: resumable SHA-256 JSONL CLI runner across offline evaluator backends.</li>
  <li><code>p-accept install-skill</code>: installs <code>.agents/skills/p-accept/SKILL.md</code> for autonomous research agents.</li>
</ul>

</body>
</html>
"""
    return (
        template.replace("__CSS__", css)
        .replace("__FIG1__", fig1)
        .replace("__FIG2__", fig2)
        .replace("__FIG3__", fig3)
        .replace("__FIG4__", fig4)
        .replace("__FIG5__", fig5)
        .replace("__FIG6__", fig6)
        .replace("__FIG7__", fig7)
    )

"""Build the P-Accept Technical Report PDF using authentic ICLR conference paper formatting.

Matches official iclr2025_conference.sty typography:
  - US Letter (8.5in x 11in), 5.5in text block (1.5in left/right, 1.0in top/bottom)
  - Nimbus Roman (Times Roman metric-identical clone) 10pt body, 0pt indent, 5.5pt parskip
  - Left-aligned 17pt ALL-CAPS bold title framed by 4pt top rule and 1pt bottom rule
  - Centered 12pt ABSTRACT with 0.5in left/right indentation
  - 12pt UPPERCASE section headings, 10pt UPPERCASE subsection headings
  - Classic LaTeX booktabs tables (captions above, toprule/midrule/bottomrule, zero fills)
  - Strictly public OpenReview and published proceedings benchmarks only (zero private drafts).
"""

from __future__ import annotations

import base64
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
OUT_PDF = ROOT / "docs" / "P_Accept_Technical_Report.pdf"


def _img_data_uri(name: str) -> str:
    p = FIG_DIR / name
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_iclr_html() -> str:
    fig1 = _img_data_uri("fig1_model_scoring_bias.png")
    fig2 = _img_data_uri("fig2_sycophancy_ab.png")
    fig3 = _img_data_uri("fig3_openreview_calibration.png")
    fig4 = _img_data_uri("fig4_intermodel_alignment.png")
    fig5 = _img_data_uri("fig5_ablations.png")
    fig7 = _img_data_uri("fig7_v25_progression.png")

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>P-Accept: Calibrated Paper Acceptance Verification via Blind Peer-Anchored Ranking</title>
<style>
  @page {{
    size: letter;
    margin: 0.90in 1.48in 0.90in 1.48in;
    @top-left {{
      content: "Preprint. Technical Report.";
      font-family: "Nimbus Roman", "Liberation Serif", "Times New Roman", serif;
      font-size: 9pt;
      color: #000;
      border-bottom: 0.5pt solid #000;
      width: 100%;
      padding-bottom: 3pt;
      margin-bottom: 12pt;
    }}
    @top-right {{
      content: "";
      border-bottom: 0.5pt solid #000;
      padding-bottom: 3pt;
      margin-bottom: 12pt;
    }}
    @bottom-center {{
      content: counter(page);
      font-family: "Nimbus Roman", "Liberation Serif", "Times New Roman", serif;
      font-size: 9.5pt;
      color: #000;
    }}
  }}
  @page :first {{
    @top-left {{ content: none; border-bottom: none; }}
    @top-right {{ content: none; border-bottom: none; }}
  }}

  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Nimbus Roman", "Liberation Serif", "Times New Roman", serif;
    color: #000;
    font-size: 9.8pt;
    line-height: 1.21;
    margin: 0;
    text-align: justify;
    hyphens: auto;
  }}

  /* Authentic ICLR Title Block */
  .iclr-title-top {{
    border-top: 4pt solid #000;
    padding-top: 10pt;
    margin-bottom: 0;
  }}
  .iclr-title {{
    font-size: 16.5pt;
    font-weight: 700;
    text-transform: uppercase;
    text-align: left;
    line-height: 1.18;
    margin: 0 0 10pt 0;
    letter-spacing: 0.01em;
    hyphens: none;
  }}
  .iclr-title-bot {{
    border-top: 1pt solid #000;
    margin-bottom: 14pt;
  }}
  .authors {{
    text-align: left;
    margin: 0 0 18pt 0;
    font-size: 10pt;
    line-height: 1.32;
  }}
  .authors .name {{ font-weight: 700; }}
  .authors .affil {{ font-weight: 400; }}
  .authors .url {{ font-family: "Nimbus Mono PS", "Courier New", monospace; font-size: 9pt; }}

  /* Authentic ICLR Abstract */
  .abstract-heading {{
    text-align: center;
    font-size: 12pt;
    font-weight: 400;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    margin: 0 0 7pt 0;
  }}
  .abstract-body {{
    margin: 0 0.45in 16pt 0.45in;
    font-size: 10pt;
    line-height: 1.22;
    text-align: justify;
  }}

  /* ICLR Section Headings: 12pt UPPERCASE, 10pt UPPERCASE */
  h1 {{
    font-size: 12pt;
    font-weight: 400;
    text-transform: uppercase;
    text-align: left;
    margin: 15pt 0 6pt 0;
    letter-spacing: 0.01em;
    page-break-after: avoid;
    hyphens: none;
  }}
  h1 .secnum {{ display: inline-block; min-width: 18pt; }}
  h2 {{
    font-size: 10pt;
    font-weight: 400;
    text-transform: uppercase;
    text-align: left;
    margin: 11pt 0 5pt 0;
    page-break-after: avoid;
    hyphens: none;
  }}
  h2 .secnum {{ display: inline-block; min-width: 24pt; }}
  h3 {{
    font-size: 10pt;
    font-weight: 700;
    text-align: left;
    margin: 9pt 0 4pt 0;
    page-break-after: avoid;
  }}

  p {{
    margin: 0 0 6pt 0;
    text-indent: 0;
  }}
  ul, ol {{
    margin: 2pt 0 7pt 0;
    padding-left: 18pt;
  }}
  li {{
    margin-bottom: 3pt;
  }}

  /* Pure LaTeX Display Equations (no boxes or fills) */
  .eq-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 8pt 0 9pt 0;
    page-break-inside: avoid;
  }}
  .eq-math {{
    flex: 1;
    text-align: center;
    font-size: 10pt;
  }}
  .eq-num {{
    width: 28pt;
    text-align: right;
    font-size: 10pt;
  }}

  /* Pure LaTeX booktabs Tables */
  .tbl-wrap {{
    margin: 10pt 0 12pt 0;
    page-break-inside: avoid;
  }}
  .tbl-cap {{
    font-size: 9pt;
    line-height: 1.22;
    margin-bottom: 4pt;
    text-align: left;
    hyphens: none;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.4pt;
    line-height: 1.22;
    border-top: 1.1pt solid #000;
    border-bottom: 1.1pt solid #000;
  }}
  thead tr {{
    border-bottom: 0.6pt solid #000;
  }}
  th {{
    font-weight: 700;
    text-align: left;
    padding: 4pt 4pt;
    vertical-align: bottom;
  }}
  td {{
    padding: 3.0pt 4pt;
    vertical-align: top;
    text-align: left;
  }}
  th.c, td.c {{ text-align: center; }}
  td.nw {{ white-space: nowrap; }}
  tr.mid-rule td {{ border-top: 0.5pt solid #666; }}

  /* Pure LaTeX Figures */
  .fig-wrap {{
    margin: 10pt 0 12pt 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  .fig-wrap img {{
    max-width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  .fig-cap {{
    font-size: 9pt;
    line-height: 1.22;
    margin-top: 5pt;
    text-align: left;
  }}
  .fig-row {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10pt;
    margin: 10pt 0 12pt 0;
    page-break-inside: avoid;
  }}
  .fig-row .fig-wrap {{ margin: 0; }}

  code {{
    font-family: "Nimbus Mono PS", "Courier New", monospace;
    font-size: 8.6pt;
  }}

  .refs {{
    font-size: 9.2pt;
    line-height: 1.24;
  }}
  .refs p {{
    padding-left: 16pt;
    text-indent: -16pt;
    margin-bottom: 5pt;
    text-align: left;
  }}
</style>
</head>
<body>

<div class="iclr-title-top">
  <div class="iclr-title">P-Accept: Calibrated Paper Acceptance Verification via Blind Peer-Anchored Comparative Ranking</div>
</div>
<div class="iclr-title-bot"></div>

<div class="authors">
  <div class="name">P-Accept Contributors</div>
  <div class="affil">Open-Source Research Release (v2.5, MIT License)</div>
  <div class="url">https://github.com/mikutyan4/P-Accept</div>
</div>

<div class="abstract-heading">Abstract</div>
<div class="abstract-body">
Directly prompting large language models (LLMs) to evaluate research manuscripts exhibits three measurable failure modes: (i) <i>model scoring bias</i>—on 15 verified Computer Architecture Best Papers, GPT-6.2-Sol scores 100% below the nominal accept threshold (mean 4.70/10), whereas Gemini 4 Neon scores the exact same PDFs 2.31 points higher (mean 7.01/10); (ii) <i>ownership framing bias</i>—disclosing &ldquo;this is my paper&rdquo; induces statistically significant score shifts in opposite directions across model families (GPT-6.2-Sol +0.21, <i>p</i>=0.008; Gemini 4 Neon &minus;0.21, <i>p</i>=0.030); and (iii) <i>uncalibrated probability estimates</i> detached from real venue acceptance rates and peer-review noise. We present <b>P-Accept (v2.5)</b>, a strictly blind, strictly offline verification framework that anchors every candidate manuscript against <i>K</i>=10 prior-year accepted papers from the target conference using full-paper text (70,000 characters) and blind-masked interior page vision, veto-aware multi-permutation Plackett-Luce ranking, 3-anchor direct full-paper Advocate+Skeptic pairwise adjudication, and an OpenReview-calibrated Bayesian prior-odds model scaled by venue review-noise parameters (Arbuzov et al., 2026). Fitted once on unbiased ICLR 2023 submissions (<i>N</i>=400, 5-fold OOF ROC-AUC 0.740, ECE 0.063; Top-10% bucket predicts 79.5% vs. 80.0% actual acceptance), a single frozen calibrator collapses the GPT-vs-Gemini probability discrepancy by 91% (0.111 &rarr; 0.010), recovers strict 6-tier monotonicity on unfiltered held-out ICLR 2025 (<i>N</i>=184, Spearman &rho;=0.493, <i>p</i>=1.1&times;10<sup>&minus;12</sup>), and transfers zero-shot with zero retraining to closed-review Computer Architecture venues (ISCA, ASPLOS, MICRO, HPCA), raising Best Paper vs. Regular AUROC from chance (0.529, <i>p</i>=0.36) to <b>0.804</b> (<i>p</i>=0.00051; 0.773 on strictly post-cutoff 2026 papers).
</div>

<h1><span class="secnum">1</span>Introduction</h1>
<p>Submitting a manuscript to a selective machine learning or systems conference commits months of author time to a noisy review cycle. Researchers increasingly rely on frontier LLMs as pre-submission reviewers, yet naive &ldquo;rate this paper from 1 to 10&rdquo; prompts conflate manuscript quality with model-specific harshness, sycophancy toward author framing, and ungrounded base rates. Beyond assisting human authors today, calibrated paper verification is also a prerequisite for automated scientific discovery: autonomous research agents require an objective, model-agnostic acceptance verifier rather than unanchored self-evaluation.</p>
<p>In this report, we first quantify three concrete failure modes of naive LLM-as-a-Reviewer prompts across three frontier models from two model families (<b>GPT-6.2-Sol</b>, <b>GPT-6.2-Astra</b>, and <b>Gemini 4 Neon</b>). We then formalize <b>P-Accept (v2.5)</b>, which converts paper evaluation into a strictly blind, offline comparative ranking problem anchored to prior-year accepted papers from the target venue. Because peer-anchored rank features live on a model-invariant and discipline-invariant relative scale, a monotone Bayesian prior-odds calibrator fitted once on public OpenReview data (ICLR 2023) transfers zero-shot across model families, future conference years, and even closed-review computer architecture conferences with zero domain retraining.</p>

<div class="fig-row">
  <div class="fig-wrap">
    <img src="{fig1}" alt="Model Scoring Bias" />
    <div class="fig-cap">Figure 1: Systematic scoring bias across frontier model families on identical strictly blinded manuscripts (Exp 1A). GPT-6.2-Sol scores all 15/15 verified Architecture Best Papers below 6.0 (mean 4.70) while Gemini 4 Neon averages 7.01 (+2.31-pt gap).</div>
  </div>
  <div class="fig-wrap">
    <img src="{fig2}" alt="Ownership Framing Bias" />
    <div class="fig-cap">Figure 2: Paired ownership framing test (Exp 1B, <i>N</i>=50 ICLR 2025 papers). Disclosing &ldquo;this is my paper&rdquo; shifts scores in opposite directions: GPT-6.2-Sol inflates (+0.21, <i>p</i>=0.008) while Gemini 4 Neon penalizes (&minus;0.21, <i>p</i>=0.030; &minus;4.0 pp <i>P</i>, <i>p</i>=0.001).</div>
  </div>
</div>

<div class="tbl-wrap">
  <div class="tbl-cap">Table 1: Naive 1&ndash;10 direct rubric scores and uncalibrated verbalized probability ECE across three frontier models on identical strictly blinded papers (Exp 1A &amp; 1C).</div>
  <table>
    <thead>
      <tr>
        <th>Frontier Model</th>
        <th class="c">ICLR Rej</th><th class="c">ICLR Pos</th><th class="c">ICLR Spot</th><th class="c">ICLR Oral</th>
        <th class="c">Arch Best</th><th class="c">Best &lt; 6.0</th><th class="c">ICLR25 ECE</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>GPT-6.2-Sol</td><td class="c">4.18</td><td class="c">4.55</td><td class="c">4.88</td><td class="c">5.67</td><td class="c">4.70</td><td class="c"><b>100% (15/15)</b></td><td class="c">0.183</td></tr>
      <tr><td>GPT-6.2-Astra (holdout)</td><td class="c">&mdash;</td><td class="c">&mdash;</td><td class="c">&mdash;</td><td class="c">&mdash;</td><td class="c">4.87</td><td class="c"><b>93% (14/15)</b></td><td class="c">0.149</td></tr>
      <tr><td>Gemini 4 Neon</td><td class="c">4.18</td><td class="c">5.77</td><td class="c">6.25</td><td class="c">7.58</td><td class="c">7.01</td><td class="c">13% (2/15)</td><td class="c">0.081</td></tr>
    </tbody>
  </table>
</div>

<h1><span class="secnum">2</span>Methodology</h1>
<p>Given a candidate manuscript <i>d</i><sub>0</sub> targeting venue <i>v</i> with historical acceptance rate &pi;<sub><i>v</i></sub> and committee noise parameters (<i>v<sub>v</sub></i>, <i>m<sub>v</sub></i>), P-Accept samples <i>K</i>=10 prior-year accepted papers {{<i>d</i><sub>1</sub>, &hellip;, <i>d<sub>K</sub></i>}} from venue <i>v</i>, sanitizes all <i>K</i>+1 manuscripts identically, runs a three-stage offline comparative evaluation, and outputs a calibrated acceptance probability <i>P</i>(Accept) with a 90% confidence interval and a 5-tier venue-relative positioning verdict.</p>

<h2><span class="secnum">2.1</span>Zero-Leakage Text and Visual Blinding</h2>
<p>Every candidate and reference PDF undergoes deterministic preprocessing in <code>blind.py</code> before entering the offline evaluator:</p>
<ul>
  <li><b>Full-Body Structural Extraction (70,000 chars):</b> Uses PyMuPDF block geometry (<code>page0_body_y0</code>) to isolate body text from abstract through conclusion while stripping title headers, author/affiliation blocks, running headers/footers, ACM/IEEE copyright notices, DOIs, emails, URLs, arXiv stamps, award badges, acknowledgments, and references. Technical standards (e.g., <code>IEEE 754</code> &rarr; <code>FP-754</code>) are protected prior to publisher-acronym redaction.</li>
  <li><b>Blind-Masked Page Vision:</b> Skips Page 0 entirely (where title/author metadata resides), masks 9% top/bottom header-footer bands and 6% side margins in solid white, detects mid-page <i>Acknowledgments</i>, <i>References</i>, or <i>Appendix</i> headings to redact all lower regions, and packs up to 12 interior pages into at most three 2&times;2 JPEG montages so evaluators inspect figures, plots, and tables without metadata leakage.</li>
  <li><b>Automated Leakage Audit and Offline Isolation:</b> Programmatic regex audits abort execution if any venue acronym, author token, email, URL, DOI, arXiv ID, copyright notice, or award cue survives. All evaluator adapters disable tools and web search (e.g., <code>codex exec</code> in an empty read-only temporary directory with <code>web_search="disabled"</code>; <code>:online</code> model slugs are rejected).</li>
</ul>

<h2><span class="secnum">2.2</span>Three-Stage Blind Comparative Pipeline</h2>
<ol>
  <li><b>Stage A &mdash; Parallel Full-Paper + Vision Forensic Audit (<code>v3_full_veto</code>):</b> Independently inspects each anonymized paper (full text + blind-masked page montages) without assigning a numeric grade. Extracts verifiable claims, baseline fairness, ablation rigor, explicit <code>fatal_flaw_severity</code> (&isin; {{<code>none</code>, <code>minor</code>, <code>major</code>, <code>fatal</code>}}), and <code>champion_strength</code> (&isin; {{<code>none</code>, <code>lukewarm</code>, <code>solid</code>, <code>strong_champion</code>}}) under an anti-clarity-tax rubric preventing superficial polish from overriding deep technical breakthroughs.</li>
  <li><b>Stage B &mdash; Multi-Permutation Listwise Ranking &amp; Plackett-Luce Aggregation:</b> Combines the candidate with <i>K</i>=10 accepted peers under freshly shuffled anonymous labels (<code>Paper_01</code>&ndash;<code>Paper_11</code>) across <i>M</i>=3 permutations. Elicits strict complete orderings on six dimensions (<code>novelty</code>, <code>methodology</code>, <code>experiments</code>, <code>clarity</code>, <code>veto_resistance</code>, <code>overall</code>) plus cohort-anchored relative scores. Aggregates mean rank percentiles <i>r<sub>d</sub></i> &isin; [0,1], weakest core pillar <i>r</i><sub>min_core</sub> = min(<i>r</i><sub>nov</sub>, <i>r</i><sub>meth</sub>, <i>r</i><sub>exp</sub>), Plackett-Luce latent margin &Delta;<sub>PL</sub> via Hunter's MM algorithm (Hunter, 2004), cohort relative z-score <i>z</i><sub>rel</sub>, and peer-centered champion delta &Delta;<sub>champ</sub>.</li>
  <li><b>Stage C &mdash; Direct Full-Paper Advocate + Skeptic Pairwise Verification:</b> Selects three stratified accepted anchor peers ranked #2, #5, and #8 from Stage B and runs direct head-to-head comparisons on 25,000-character head+tail full-text excerpts (preserving Abstract/Intro/Method and full Evaluation/Conclusion) under deterministic 50/50 A/B placement randomization. The judge articulates both an <i>Advocate</i> defense and a <i>Skeptic</i> veto audit for each paper before emitting a signed dominance margin in [&minus;3, +3], yielding pairwise win rate and mean margin <b>z</b> = (<code>pw_win_rate</code>, <code>pw_margin_mean</code>).</li>
</ol>

<h2><span class="secnum">2.3</span>Bayesian Prior-Odds and Venue-Noise Calibration</h2>
<p>Because the <i>K</i> reference peers are drawn unconditionally from the venue's accepted distribution <i>p</i>(<i>s</i> | <i>Y</i>=1), peer-anchored features <b>x</b> &isin; &#x211D;<sup>9</sup> and <b>z</b> &isin; &#x211D;<sup>2</sup> are invariant to additive model scoring shifts and venue-level quality baselines. Fitting L2-regularized logistic models with non-negative monotonic constraints (<b>w</b> &ge; 0) on OpenReview decouples the estimated log-likelihood ratio (LLR) from training prevalence &pi;<sub>train</sub>:</p>

<div class="eq-row">
  <div class="eq-math">
    LLR<sub>lw</sub>(<b>x</b>) = <i>b</i><sub>lw</sub> + <b>w</b><sub>lw</sub><sup>&top;</sup><b>x&#x0303;</b> &minus; logit(&pi;<sub>train</sub>), &nbsp;&nbsp;&nbsp;
    LLR<sub>pw</sub>(<b>z</b>) = <i>b</i><sub>pw</sub> + <b>w</b><sub>pw</sub><sup>&top;</sup><b>z&#x0303;</b> &minus; logit(&pi;<sub>train</sub>),
  </div>
  <div class="eq-num">(1)</div>
</div>

<p>where <b>x&#x0303;</b> and <b>z&#x0303;</b> denote standardized features. Following the latent-quality peer-review model of Arbuzov et al. (2026)&mdash;in which each rating satisfies <i>x</i> = <i>s</i> + <i>e</i> with reviewer error-to-signal ratio <i>v<sub>v</sub></i> and mean reviewers <i>m<sub>v</sub></i>&mdash;we scale the fused LLR by the committee-noise factor &gamma;<sub><i>v</i></sub> relative to ICLR 2023 (<i>v</i><sub>tr</sub>=2.73, <i>m</i><sub>tr</sub>=3.8, &sigma;<sub>AI</sub><sup>2</sup>=0.80):</p>

<div class="eq-row">
  <div class="eq-math">
    <math xmlns="http://www.w3.org/1998/Math/MathML" display="inline" style="font-size:10pt;">
      <msub><mi>&gamma;</mi><mi>v</mi></msub>
      <mo>=</mo>
      <msqrt>
        <mfrac>
          <mrow><msubsup><mi>&sigma;</mi><mtext>AI</mtext><mn>2</mn></msubsup><mo>+</mo><msub><mi>v</mi><mtext>tr</mtext></msub><mo>/</mo><msub><mi>m</mi><mtext>tr</mtext></msub></mrow>
          <mrow><msubsup><mi>&sigma;</mi><mtext>AI</mtext><mn>2</mn></msubsup><mo>+</mo><msub><mi>v</mi><mi>v</mi></msub><mo>/</mo><msub><mi>m</mi><mi>v</mi></msub></mrow>
        </mfrac>
      </msqrt>
    </math>, &nbsp;&nbsp;&nbsp;
    <i>P</i><sub>cal</sub>(<i>Y</i>=1 | <b>x</b>, <b>z</b>; &pi;<sub><i>v</i></sub>, <i>v<sub>v</sub></i>, <i>m<sub>v</sub></i>) = &sigma;&thinsp;[&thinsp;logit(&pi;<sub><i>v</i></sub>) + &gamma;<sub><i>v</i></sub>((1 &minus; &alpha;<sub>pw</sub>)LLR<sub>lw</sub>(<b>x</b>) + &alpha;<sub>pw</sub>LLR<sub>pw</sub>(<b>z</b>))&thinsp;].
  </div>
  <div class="eq-num">(2)</div>
</div>

<p>At default fusion weight &alpha;<sub>pw</sub>=0.35, noisier mega-conferences (ICLR 2025: <i>v</i>=3.15, <i>m</i>=3.7 &rArr; &gamma;=0.959; ICLR 2027: <i>v</i>=4.21, <i>m</i>=3.09 &rArr; &gamma;=0.838) conservatively compress extreme predictions toward &pi;<sub><i>v</i></sub>, whereas tighter 5-reviewer systems PCs (ISCA/ASPLOS/MICRO/HPCA: <i>v</i>&approx;2.0, <i>m</i>&approx;5.0 &rArr; &gamma;=1.125) preserve sharper separation. 90% confidence intervals propagate 200-bootstrap epistemic uncertainty, finite-<i>K</i> rank sampling std &radic;(<i>r</i>(1&minus;<i>r</i>)/<i>K</i>), permutation variance &sigma;<sub>perm</sub>, and finite-anchor pairwise noise via 1,000 Monte Carlo draws.</p>

<h2><span class="secnum">2.4</span>Venue-Calibrated 5-Tier Positioning Spectrum</h2>
<p>Because identical acceptance probabilities imply different standings at a 21% vs. 32% conference, P-Accept maps Bayesian log-odds lift &Delta;<sub>LLR</sub> = logit(<i>P</i>) &minus; logit(&pi;<sub><i>v</i></sub>) to five interpretable positioning tiers: <b>Reject</b> (&Delta;<sub>LLR</sub> &lt; &minus;0.55), <b>Borderline Reject</b> [&minus;0.55, &minus;0.05), <b>Borderline Accept</b> [&minus;0.05, +0.45), <b>Accept</b> [+0.45, +1.00), and <b>Strong Accept</b> (&ge; +1.00, i.e., &ge; 2.72&times; base acceptance odds).</p>

<h1><span class="secnum">3</span>Experiments: Cross-Model Calibration and Ablations</h1>
<p>We evaluate P-Accept on public OpenReview benchmarks (<code>WENJINLIU/Paper-Review-Dataset</code> for ICLR 2023/2026; <code>demfier/reviewertoo-iclr2025</code> + public arXiv PDFs verified 100% against Paper Copilot for ICLR 2025) and published camera-ready Computer Architecture proceedings across <b>ISCA 2025/2026</b>, <b>ASPLOS 2025/2026</b>, <b>MICRO 2025</b>, and <b>HPCA 2026</b>. All 683 evaluated manuscripts passed automated blinding audits.</p>

<h2><span class="secnum">3.1</span>OpenReview Calibration and Inter-Model Alignment (Exp 2)</h2>
<p>In <b>P-Accept v1</b> (16k text, <i>N</i>=120 ICLR 2023 fit, CV <i>C</i>=0.05), applying a single frozen GPT-6.2-Sol calibrator zero-shot to held-out ICLR 2025 reduces ECE across every frontier model, recovers strictly monotonic <code>Reject &lt; Poster &lt; Spotlight &lt; Oral</code> ordering across all three models on a shared probability scale (Table 2), and collapses the GPT-6.2-Sol vs. Gemini 4 Neon mean probability discrepancy by <b>91.0%</b> (0.111 &rarr; 0.010; per-paper MAE 0.164 &rarr; 0.102, Figure 4).</p>

<div class="tbl-wrap">
  <div class="tbl-cap">Table 2: Held-out ICLR 2025 performance (decided rate &pi;=0.430) under one single frozen GPT-6.2-Sol ICLR 2023 calibrator (v1). Zero retraining was performed for GPT-6.2-Astra or Gemini 4 Neon.</div>
  <table>
    <thead>
      <tr>
        <th>Model &amp; Method</th>
        <th class="c"><i>N</i></th><th class="c">ROC-AUC [95% CI]</th><th class="c">Brier</th><th class="c">ECE &darr;</th>
        <th class="c">Rej</th><th class="c">Pos</th><th class="c">Spot</th><th class="c">Oral</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>GPT-6.2-Sol &mdash; Naive Verbalized <i>P</i></td><td class="c">120</td><td class="c">0.626 [0.52, 0.72]</td><td class="c">0.261</td><td class="c">0.183</td><td class="c">&mdash;</td><td class="c">&mdash;</td><td class="c">&mdash;</td><td class="c">&mdash;</td></tr>
      <tr><td><b>GPT-6.2-Sol &mdash; P-Accept (1D / Multi)</b></td><td class="c">120</td><td class="c">0.621 [0.51, 0.72]</td><td class="c">0.243</td><td class="c"><b>0.101&ndash;0.142</b></td><td class="c">44.3%</td><td class="c">46.9%</td><td class="c">56.0%</td><td class="c">62.5%</td></tr>
      <tr class="mid-rule"><td>GPT-6.2-Astra &mdash; Naive Verbalized <i>P</i></td><td class="c">60</td><td class="c">0.641 [0.49, 0.78]</td><td class="c">0.242</td><td class="c">0.149</td><td class="c">&mdash;</td><td class="c">&mdash;</td><td class="c">&mdash;</td><td class="c">&mdash;</td></tr>
      <tr><td><b>GPT-6.2-Astra &mdash; P-Accept (Frozen)</b></td><td class="c">60</td><td class="c"><b>0.644</b> [0.50, 0.78]</td><td class="c"><b>0.237</b></td><td class="c"><b>0.100</b></td><td class="c">46.9%</td><td class="c">49.4%</td><td class="c">54.0%</td><td class="c">63.5%</td></tr>
      <tr class="mid-rule"><td>Gemini 4 Neon &mdash; Naive Verbalized <i>P</i></td><td class="c">115</td><td class="c">0.812 [0.73, 0.89]</td><td class="c">0.181</td><td class="c">0.068</td><td class="c">&mdash;</td><td class="c">&mdash;</td><td class="c">&mdash;</td><td class="c">&mdash;</td></tr>
      <tr><td><b>Gemini 4 Neon &mdash; P-Accept (Frozen)</b></td><td class="c">115</td><td class="c">0.691 [0.59, 0.79]</td><td class="c">0.218</td><td class="c"><b>0.065</b></td><td class="c">43.4%</td><td class="c">51.8%</td><td class="c">53.4%</td><td class="c">66.2%</td></tr>
    </tbody>
  </table>
</div>

<div class="fig-row">
  <div class="fig-wrap">
    <img src="{fig3}" alt="OpenReview Calibration" />
    <div class="fig-cap">Figure 3: Held-out ICLR 2025 reliability curves and cross-model tier alignment using one frozen ICLR 2023 calibrator.</div>
  </div>
  <div class="fig-wrap">
    <img src="{fig4}" alt="Inter-Model Alignment" />
    <div class="fig-cap">Figure 4: Inter-model consistency (GPT-6.2-Sol vs. Gemini 4 Neon, <i>N</i>=115): P-Accept cuts mean gap by 91% (0.111 &rarr; 0.010) and MAE by 38% (0.164 &rarr; 0.102).</div>
  </div>
</div>

<h2><span class="secnum">3.2</span>Controlled Ablations (Exp 3)</h2>
<div class="fig-wrap">
  <img src="{fig5}" alt="Ablations" style="max-height:2.2in" />
  <div class="fig-cap">Figure 5: Controlled ablations on held-out ICLR 2025 (<i>N</i>=45, GPT-6.2-Sol). (a) ECE drops monotonically with cohort size <i>K</i>: 0.155 (<i>K</i>=3) &rarr; 0.126 (<i>K</i>=5) &rarr; 0.094 (<i>K</i>=10) &rarr; 0.060 (<i>K</i>=15). (b) Forensic dossiers keep permutation variance low (~0.06), making <i>M</i>=1 viable on tight budgets. (c) Random accepted peers yield substantially better probability calibration (ECE 0.094) than topic-matched peers (ECE 0.181), confirming the unconditional <i>p</i>(<i>s</i>|<i>Y</i>=1) calibration assumption.</div>
</div>

<h1><span class="secnum">4</span>P-Accept v2.5: Full-Paper Vision, Noise Scaling, and Pairwise Verification</h1>
<p>Expanding calibration to an unbiased <b><i>N</i>=400 full-body ICLR 2023</b> cohort (163 Accept / 237 Reject, 70k text, <code>v3_full_veto</code>) yields 5-fold out-of-fold <b>ROC-AUC 0.740 [0.690, 0.790]</b>, <b>ECE 0.063</b>, and <b>Brier 0.200</b>. Across 6 out-of-fold predicted-probability buckets, predicted <i>P</i>(Accept) tracks actual human ICLR acceptance tightly: Bottom 10% predicts <b>15.0%</b> vs. <b>20.0%</b> actual; 10&ndash;25% predicts 20.9% vs. 21.7%; 25&ndash;50% predicts 30.1% vs. 25.0%; 50&ndash;75% predicts 45.8% vs. 50.0%; 75&ndash;90% predicts 62.2% vs. 58.3%; and Top 10% predicts <b>79.5%</b> vs. <b>80.0%</b> actual acceptance. A separate tier-debiased pairwise calibrator (<code>pw_win_rate</code>, <code>pw_margin_mean</code>; <i>N</i>=120 ICLR 2023 importance-weighted to match natural tier prevalence 0.408) is fused at &alpha;<sub>pw</sub>=0.35.</p>

<div class="fig-wrap">
  <img src="{fig7}" alt="v2.5 Progression" />
  <div class="fig-cap">Figure 6: P-Accept v2.5 empirical progression. (a) Zero-shot Computer Architecture Best Paper vs. Regular AUROC improves steadily from Naive 1&ndash;10 (0.529) &rarr; v1 (0.691*) &rarr; v2 (0.778**) &rarr; v2.5 Full (<b>0.804***</b>, <i>p</i>=0.00051; <b>0.773</b> on strictly post-cutoff 2026 papers). (b) Unfiltered held-out ICLR 2025 (<i>N</i>=184) achieves strict 6-tier monotonicity (21.5% &rarr; 58.6%) with Spearman &rho;=0.493 (<i>p</i>=1.1&times;10<sup>&minus;12</sup>) and ECE 0.106.</div>
</div>

<h2><span class="secnum">4.1</span>Unfiltered Held-Out ICLR 2025 Across All Six Tiers</h2>
<p>Evaluating the frozen unbiased ICLR 2023 calibrator with Arbuzov ICLR 2025 noise scaling (&pi;<sub><i>v</i></sub>=0.317, <i>v</i>=3.15, <i>m</i>=3.7 &rArr; &gamma;=0.959) on <b>184 held-out ICLR 2025 arXiv PDFs</b> (51 Accept, 66 Decided Reject, 52 Withdrawn, 15 Desk-Rejected) achieves <b>ROC-AUC 0.669 [0.587, 0.746]</b>, <b>ECE 0.106</b>, <b>Brier 0.207</b>, range <b>[8.7%, 86.1%]</b>, Spearman <b>&rho;=0.493</b> (<i>p</i>=1.1&times;10<sup>&minus;12</sup>), and <b>AUROC 0.850</b> separating strong decided papers (&ge;6.5) from weak ones (&le;4.5) (Table 3). Note that 13 of 15 desk-rejected papers fall in the bottom 20% (median <i>P</i>=16.9%), while 2 procedurally desk-rejected drafts carry solid scientific content once formatting cues are stripped. Pooling arXiv-posted ICLR 2025 withdrawals directly into ICLR 2023 Markdown calibration introduced a survivorship/format confound (arXiv withdrawals averaged <i>r</i><sub>overall</sub>=0.388 vs. 0.239 for non-arXiv rejects, lowering OOF AUC 0.740 &rarr; 0.685); keeping calibration strictly same-domain on ICLR 2023 preserves both OOF discrimination and out-of-time calibration.</p>

<div class="tbl-wrap">
  <div class="tbl-cap">Table 3: Unfiltered held-out ICLR 2025 calibrated probabilities across all six OpenReview outcome tiers (<i>N</i>=184, &pi;<sub><i>v</i></sub>=0.317, &gamma;<sub><i>v</i></sub>=0.959).</div>
  <table>
    <thead>
      <tr>
        <th>Outcome Tier</th>
        <th class="c">Desk-Rej</th><th class="c">Withdrawn</th><th class="c">Reject</th>
        <th class="c">Poster</th><th class="c">Spotlight</th><th class="c">Oral</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>Sample Size (<i>n</i>)</td><td class="c">15</td><td class="c">52</td><td class="c">66</td><td class="c">33</td><td class="c">12</td><td class="c">6</td></tr>
      <tr><td><b>Mean Calibrated <i>P</i>(Accept)</b></td><td class="c"><b>21.5%</b></td><td class="c"><b>33.9%</b></td><td class="c"><b>37.4%</b></td><td class="c"><b>43.1%</b></td><td class="c"><b>47.6%</b></td><td class="c"><b>58.6%</b></td></tr>
      <tr><td>Median Calibrated <i>P</i>(Accept)</td><td class="c">16.9%</td><td class="c">30.6%</td><td class="c">35.5%</td><td class="c">45.9%</td><td class="c">48.4%</td><td class="c">61.1%</td></tr>
    </tbody>
  </table>
</div>

<h2><span class="secnum">4.2</span>Zero-Shot Transfer to Computer Architecture (Exp 4)</h2>
<p>Using the exact frozen ICLR 2023 weights (zero architecture retraining) plus each conference's acceptance prior (&pi;<sub><i>v</i></sub> &isin; [0.205, 0.220]) and PC noise factor (&gamma;=1.125), we evaluate Best Paper vs. Regular Accepted separation across 45 matched papers (15 Best, 30 Regular) from ISCA 2025/2026, ASPLOS 2025/2026, MICRO 2025, and HPCA 2026 (Table 4). Full-paper vision, veto-aware auditing, Arbuzov noise scaling, and 3-anchor direct pairwise fusion lift AUROC monotonically from 0.529 to <b>0.804</b> (<i>p</i>=0.00051), and to <b>0.773</b> on strictly post-cutoff 2026 manuscripts (<i>N</i>=17) where pretraining exposure is excluded.</p>

<div class="tbl-wrap">
  <div class="tbl-cap">Table 4: Zero-shot Computer Architecture Best Paper vs. Regular Accepted separation (<i>N</i>=45: 15 Best vs. 30 Regular across ISCA, ASPLOS, MICRO, HPCA; zero architecture retraining).</div>
  <table>
    <thead>
      <tr>
        <th>Pipeline Stage (<code>GPT-6.2-Sol</code> unless noted)</th>
        <th class="c">AUROC [95% CI]</th><th class="c">MW-U <i>p</i></th>
        <th class="c">2026 AUROC</th><th class="c">Best Mean (Max)</th><th class="c">Reg</th><th class="c">Gap</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>Naive 1&ndash;10 Direct Rubric</td><td class="c">0.529 [0.35, 0.71]</td><td class="c">0.36</td><td class="c">0.473</td><td class="c"><i>15/15 &lt; 6.0</i></td><td class="c">&mdash;</td><td class="c">&mdash;</td></tr>
      <tr><td>P-Accept v1 (16k text, <i>N</i>=120 cal)</td><td class="c">0.691 [0.52, 0.86]</td><td class="c">0.019</td><td class="c">0.680</td><td class="c">33.9% (49.7%)</td><td class="c">26.1%</td><td class="c nw">+7.8 pp</td></tr>
      <tr><td>P-Accept v1 Zero-Shot (<code>GPT-6.2-Astra</code>)</td><td class="c">0.747 [0.57, 0.90]</td><td class="c">0.0039</td><td class="c">0.627</td><td class="c">35.8% (51.2%)</td><td class="c">24.9%</td><td class="c nw">+10.9 pp</td></tr>
      <tr class="mid-rule"><td>P-Accept v2 (70k + Vision + Veto, <i>N</i>=400)</td><td class="c">0.778 [0.62, 0.92]</td><td class="c">0.00136</td><td class="c">0.747</td><td class="c">45.4% (70.6%)</td><td class="c">26.5%</td><td class="c nw">+18.9 pp</td></tr>
      <tr><td>v2.5 Listwise + Arbuzov Noise (&gamma;=1.125)</td><td class="c">0.778 [0.62, 0.92]</td><td class="c">0.00136</td><td class="c">0.747</td><td class="c"><b>48.6% (75.8%)</b></td><td class="c">27.5%</td><td class="c nw"><b>+21.1 pp</b></td></tr>
      <tr><td>v2.5 Standalone 3-Anchor Direct Pairwise</td><td class="c">0.773 [0.61, 0.92]</td><td class="c">0.00158</td><td class="c">0.733</td><td class="c">30.6% (42.7%)</td><td class="c">21.7%</td><td class="c nw">+8.9 pp</td></tr>
      <tr class="mid-rule"><td><b>v2.5 Full Fused (&alpha;<sub>pw</sub>=0.35, Sol)</b></td><td class="c"><b>0.804</b> [0.64, 0.94]</td><td class="c"><b>0.00051</b></td><td class="c"><b>0.773</b></td><td class="c">42.2% (64.1%)</td><td class="c">24.9%</td><td class="c nw">+17.3 pp</td></tr>
      <tr><td><b>v2.5 Full Fused (Sol + Astra Ensemble)</b></td><td class="c"><b>0.784</b> [0.62, 0.92]</td><td class="c"><b>0.00107</b></td><td class="c">0.720</td><td class="c">41.1% (66.2%)</td><td class="c">24.5%</td><td class="c nw">+16.5 pp</td></tr>
    </tbody>
  </table>
</div>

<h1><span class="secnum">5</span>Public Case Studies and Limitations</h1>
<p><b>Public AI Case Study (ICLR 2025 Oral).</b> On the publicly available paper <i>Kinetix: Investigating the Training of General Agents through Open-Ended Physics-Based Control Tasks</i> (OpenReview average rating 8.0/10), blind P-Accept outputs <b>Strong Accept</b> with <b><i>P</i>(Accept) = 71.7%</b> (90% CI: [60.2%, 80.9%], 2.26&times; ICLR base rate) and peer percentiles of Novelty 100%, Methodology 80%, Experiments 50%, Clarity 90%, Veto Resistance 90%, and Overall 90%. Blind-masked visual auditing directly inspected Figures 1, 3, 4, 5, and 6, crediting small-scene zero-shot transfer while pinpointing large-scene scaling ablations as the highest-leverage revision.</p>
<p><b>Public Cross-Domain Case Study (HPCA 2026).</b> Evaluated zero-shot against 10 prior-year ISCA 2025 accepted papers, the published HPCA 2026 paper <i>RPU: A Reasoning Processing Unit</i> receives <b>Accept</b> with <b><i>P</i>(Accept) = 36.2%</b> (90% CI: [22.9%, 52.5%], 1.72&times; ISCA base rate), Novelty 80%, Clarity 90%, Methodology/Experiments/Overall 60%, highlighting concrete H100 prefill-to-decode power telemetry while flagging simulator calibration and component ablations.</p>
<p><b>Limitations and Calibration Ceiling.</b> Meta-analyses of human peer review (Beygelzimer et al., 2021; Tran et al., 2020; Arbuzov et al., 2026) demonstrate that independent committees disagree on roughly half of accepted papers and that even top-decile submissions face 15&ndash;30% single-submission rejection. Artificially sharpening temperature to push Oral group means above 80% degrades held-out ICLR 2025 ECE nearly threefold (0.106 &rarr; 0.273) and Log-Loss from 0.596 to 1.001. Consequently, honest calibrated probabilities for standout drafts realistically span 50&ndash;82%, and outputs should be interpreted alongside the reported 90% confidence interval and 5-tier positioning band. Finally, architecture validation rests on 15 verified award papers across six venue-years; expanding multi-venue benchmarks and adding an optional pre-blinding formatting/completeness desk-reject check remain promising future directions.</p>

<h1>References</h1>
<div class="refs">
  <p>Arbuzov, A., et al. (2026). Peer review noise, scale, and acceptance odds at ICLR 2023&ndash;2027. <i>arXiv preprint arXiv:2611.40199</i>.</p>
  <p>Beygelzimer, A., Dauphin, Y., Liang, P., &amp; Wortman Vaughan, J. (2021). The NeurIPS 2021 consistency experiment. <i>NeurIPS Official Blog</i>.</p>
  <p>Hunter, D. R. (2004). MM algorithms for generalized Bradley-Terry models. <i>Annals of Statistics</i>, 32(1):384&ndash;406.</p>
  <p>Tran, D., Valtchanov, A., Ganapathy, K., Feng, R., Slud, E., Goldblum, M., &amp; Goldstein, T. (2020). An open review of OpenReview: A critical analysis of the machine learning conference review process. <i>OpenReview Preprint</i>.</p>
</div>

</body>
</html>
"""


def main() -> None:
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "iclr_report.html"
        hp.write_text(build_iclr_html(), encoding="utf-8")
        subprocess.run(
            [
                "google-chrome",
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--no-pdf-header-footer",
                f"--print-to-pdf={OUT_PDF}",
                hp.as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    print(f"Generated authentic ICLR-styled PDF -> {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

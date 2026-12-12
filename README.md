<div align="center">

# P-Accept

[Codex side panel and standalone web app · installation and privacy](docs/codex-panel.md)

### Know where your AI paper really stands — *before* you wait 6 months for reviews.

**Blind, peer-anchored acceptance probability & positioning for top AI conferences (`ICLR`, `NeurIPS`, `ICML`, `CVPR`, `ACL`) — and technically works for *any* peer-reviewed conference or journal (`ISCA`, `ASPLOS`, `MICRO`, `HPCA`, `OSDI`, `SOSP`, `CHI`, `CCS`, or any custom venue).**

[English](README.md) · [简体中文](README_CN.md) · [**Technical Report (PDF)**](docs/P_Accept_Technical_Report.pdf) · [**Astra calibration**](docs/astra-calibration.md) · [**Two-stage report (PDF)**](examples/example_report_astra_Kinetix.pdf)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-1d4ed8.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-0d9488.svg)](LICENSE)
[![Technical Report](https://img.shields.io/badge/Technical%20Report-16--Page%20PDF-dc2626.svg)](docs/P_Accept_Technical_Report.pdf)
[![Agent Skill](https://img.shields.io/badge/Agent%20Skill-Codex%20%C2%B7%20Claude%20%C2%B7%20Gemini%20%C2%B7%20Cursor-15803d.svg)](#1-use-directly-with-your-ai-agent-recommended)

</div>

---

![P-Accept At-a-Glance Benchmark Results](figures/hero_summary.png)

> *Full methodology, three-verifier Oracle analysis, calibration theory, ablations, and 3-model benchmarks (`GPT-6.2-Sol`, `GPT-6.2-Astra`, `Gemini 4 Neon`) are in the **[16-Page Technical Report (PDF)](docs/P_Accept_Technical_Report.pdf)**.*

---

## Review a PDF on your computer

The [desktop and web guide](docs/codex-panel.md) covers the Codex plugin, standalone launchers and local API option. Both interfaces use the same two-stage evaluator, history and reports. You can compare up to four runs and keep the references fixed when reviewing a revision.

From a checkout, run `python scripts/install_codex_plugin.py` to install the desktop plugin or `python scripts/install_codex_plugin.py --web` to open the standalone interface. With an installed wheel, run `p-accept web`. The Codex path uses the local ChatGPT sign-in. New reviews consume quota. Viewing the bundled example or an existing report makes no model requests.

## How to read the two scores

For the experimental two-stage forecast, select **GPT-6.3-Astra**. The original peer ranking, veto checks, merit score and positioning bands stay in place.

```bash
p-accept evaluate --candidate draft.pdf --venue ICLR --year 2026 \
  --model codex:gpt-6.3-astra --out report.pdf
```

1. **First estimate** recalibrates the original single-committee probability. Below **Accept**, it is the entire forecast and no oral peers are requested.
2. **Accepted-paper standing** appears at **Accept** or **Strong Accept**. The draft faces three additional oral or award papers in both orders. The report shows the raw score out of 100 and, with the Astra fit, its estimated percentile among accepted papers. A percentile of 80 means the score exceeds roughly 80% of accepted controls.
3. **Adjusted P(accept)** estimates the chance of acceptance by one committee. Above the threshold it gives more weight to standing and limits how fast the estimate can rise. The original 90% interval still belongs to the original score.

Automatic mode searches the same reference year for oral peers. With `--refs-dir refs`, put labeled PDFs in `refs/oral/` or pass `--oral-refs-dir other_folder`. Use `--no-oral` to skip the comparison. If three distinct, relevant papers cannot be verified, the report explains why it used the first estimate alone. The default model remains `codex:gpt-6.2-sol`. Other models can show raw oral results and an exploratory adjustment, without an Astra percentile.

**Example.** In a [held-out Kinetix review](examples/example_report_astra_Kinetix.pdf), the draft won all three oral comparisons for **88.9/100** and placed near the **89th percentile**. The 68.1% recalibrated first estimate became **56.4%** after limiting the gain above Accept. [Markdown](examples/example_report_astra_Kinetix.md) · [JSON](examples/example_report_astra_Kinetix.json)

**Validation.** In four-fold testing on 96 ICLR 2025 papers, ten eligible drafts that swept the first panel received five distinct oral scores. Replacing all three oral peers for the 20 eligible papers moved the percentile by a median 16.9 points and the adjusted probability by 0.33 percentage points. Five-bin calibration error decreased from 6.53% to 4.36%, but Brier score worsened from 0.1989 to 0.2032. This study does not establish a predictive improvement. [Full results, local folder format and reproduction](docs/astra-calibration.md)

---

## How It Works & Why It Transfers to Any Venue

Asking an LLM to *"rate my paper 1–10"* in isolation fails because different models have wildly different harshness scales (**2+ point gaps** on identical papers), *"this is my draft"* cues trigger sycophancy or over-correction, and raw scores ignore real conference acceptance bars.

**P-Accept solves this by reframing review as a blind, peer-anchored comparison:** because your draft is ranked directly against ~10 real accepted papers from your target venue's previous year, model harshness cancels out and the relative standing naturally transfers across disciplines—even to closed-review venues with no public rejected papers, using only the venue's historical acceptance rate $\pi_v$.

![How P-Accept Works](figures/workflow_overview.png)

- **Built-In Preset Conference Catalog (Preset-First Same-Field Fetching):** Ships a compact, metadata-only catalog of **33 top conferences / 52,739 verified accepted main-track papers** (`data/presets/`: `ICLR`, `NeurIPS`, `ICML`, `COLM`, `AAAI`, `CVPR`, `ICCV`, `ECCV`, `ACL`, `EMNLP`, `KDD`, `ISCA`, `ASPLOS`, `MICRO`, `HPCA`, `DAC`, `OSDI`, `SOSP`, `SIGMOD`, `CHI`, `CCS`). Just pass your target venue and year—P-Accept **searches the preset catalog locally first** via TF-IDF (excluding self-matches and balancing Poster/Spotlight/Oral tiers), downloads the top-10 verified open-access PDFs directly (with exact-title arXiv resolution for ACM/IEEE & OpenReview papers, falling back to OpenAlex only for custom venues), and keeps the evaluator isolated from retrieval. High-scoring drafts can trigger a second catalog search between evaluations. If fewer than 10 public PDFs exist for a paywalled venue, P-Accept prints the exact closest preset paper titles & DOIs for `--refs-dir` rather than substituting off-topic papers.
- **Zero-Leak Blinding & Cohort Equalization:** Cryptographically shuffles candidate and peers into identical opaque slots (`Paper_01..Paper_N`, `doc_01..doc_N/page_m*.jpg`) and automatically equalizes text length & visual page-montage counts to match the target venue's format (so a 13-page draft never gets 2× more text than 6-page DAC/ASP-DAC peers).
- **Independent Aspects, Bidirectional Duels & Fast Caching:** Ranks all 6 aspects (`novelty`, `methodology`, `experiments`, `clarity`, `veto_resistance`, `overall`) via **KV-cached Read-Then-Fork independent calls** (preventing LLM cross-aspect "balancing" without 6× prefill cost), runs parallel **bidirectional `A/B + B/A` swapped Advocate vs. Skeptic duels** (to reduce order effects), and caches unchanged peer dossiers by SHA-256 content hash (`~/.cache/p-accept/eval_cache.jsonl`) for ~60–90s re-runs after draft edits.
- **Strict Anti-Shortcut Protocol Lock:** Enforces the full Standard Protocol in code (`K >= 10` unique valid same-field peers, `M >= 3` permutations, vision ON, independent aspect forks ON, bidirectional `A/B + B/A` pairwise ON)—refusing silent degradation by AI agents without explicit user permission (`--allow-nonstandard-protocol`) and stamping a tamper-visible **Protocol Compliance Receipt** onto Page 1 of every report.
- **Supports Any Venue:** Works out of the box for **18 built-in conferences** (`configs/venues.yaml`: `ICLR`, `NeurIPS`, `ICML`, `CVPR`, `ACL`, `ISCA`, `ASPLOS`, `MICRO`, `HPCA`, `DAC`, `ASP-DAC`, `DATE`, `ICCAD`, `OSDI`, `SOSP`, `SIGMOD`, `CHI`, `CCS`) and **any custom conference or journal** (`--accept-rate 0.25`), with forward-year recency-drift correction and forensic veto-consistency guards.

---

## What Your Agent Returns (Editorial Two-Part PDF Review Report — EN & 中文)

Just ask your AI agent to evaluate your manuscript PDF. P-Accept automatically outputs a clean, publication-grade two-part **PDF Review Report** (**Part I: Review Card** + **Part II: Review Feedback**, supporting both English `--lang en` and Simplified Chinese `--lang zh`, alongside `.md` and `.json`):

![P-Accept Editorial PDF Review Report Preview](figures/report_pdf_preview.png)

| Positioning Tier | What It Means for Your Submission |
| :--- | :--- |
| **Strong Accept** | Well above accepted peers — competitive for Oral / Spotlight / Best Paper |
| **Accept** | Comfortably above the target venue's typical acceptance bar |
| **Borderline Accept** | Right around the cutoff — reviewer assignment and rebuttal matter heavily |
| **Borderline Reject** | Below accepted peer median — targeted revisions recommended before submitting |
| **Reject** | Substantially below accepted peers — major technical or empirical rework needed |

*Earlier reports with the original merit headline include **[ICLR 2025 Oral (`Kinetix` — Strong Accept, 89.2% PDF)](examples/example_report_ICLR2025_Oral.pdf)** ([MD](examples/example_report_ICLR2025_Oral.md)) · **[Cross-Domain Architecture (`RPU` vs. ISCA — Accept, 39.5% PDF)](examples/example_report_RPU_vs_ISCA2025.pdf)** ([MD](examples/example_report_RPU_vs_ISCA2025.md)) · **[Statistical Learning Theory (`Scale-Sensitive Shattering`, ICLR 2027 — Accept 52.7% MD)](examples/example_report_Scale_Sensitive_Shattering_ICLR2027.md)**.*

---

## Get Started in 30 Seconds

```bash
git clone https://github.com/mikutyan4/P-Accept.git && cd P-Accept
uv venv && uv pip install -e ".[dev]"
# Or with pip: python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
```

### 1. Use Directly with Your AI Agent *(Recommended)*

Install P-Accept as a native **Agent Skill** across Codex, Claude Code, Gemini/Antigravity, and Cursor in one command—then just ask your agent to review your paper:

```bash
p-accept install-skill --agent all
# Or directly: ./scripts/install_skill.sh all
```

| AI Agent | Just Ask |
| :--- | :--- |
| **Codex CLI** | *"Use P-Accept to evaluate my draft paper for ICLR 2027."* |
| **Claude Code** | *"Run a blind P-Accept review on `draft.pdf` for NeurIPS 2026."* |
| **Gemini CLI / Antigravity** | *"Benchmark `paper.pdf` for ICML 2026 with P-Accept and list what to fix."* |
| **Cursor** | *"Use the P-Accept workflow to evaluate my manuscript for CVPR 2026."* |

### 2. One-Command CLI or Guided Wizard

```bash
# Interactive step-by-step wizard (no flags to remember)
p-accept wizard

# Browse all 33 bundled preset conferences (52,739 verified accepted papers) or preview same-field peers first:
p-accept presets
p-accept search-peers --candidate ./my_draft.pdf --venue ICLR --year 2027 --top 15

# Or 1-command automatic CLI (searches presets first -> fetches 10 same-field prior-year peers -> runs offline -> outputs .pdf + .md + .json!):
p-accept evaluate --candidate ./my_draft.pdf --venue ICLR --year 2027 --out ./p_accept_report.pdf

# Any other venue or custom conference (supply historical acceptance rate pi_v):
p-accept evaluate --candidate ./my_draft.pdf --venue CHI --year 2026 --accept-rate 0.25 --out ./report.pdf

# Optional: use your own local folder of accepted PDFs (for paywalled venues) or 2-model ensemble:
p-accept evaluate --candidate ./my_draft.pdf --refs-dir ./refs_ISCA_2025 --venue ISCA --year 2026 \
  --model codex:gpt-6.2-sol --ensemble-model codex:gpt-6.2-astra --out ./report.pdf

# Re-render any existing JSON evaluation into an English or Chinese PDF anytime:
p-accept render-pdf ./report.json --lang en --out ./report.pdf
p-accept render-pdf ./report.json --lang zh --out ./report_zh.pdf
```

*Supports offline backends `codex:*`, `openai:*`, `gemini:*`, `claude:*`, `deepseek:*`, and `ollama:*`.*

---

## Documentation & License

| Resource | Description |
| :--- | :--- |
| **[Technical Report (PDF)](docs/P_Accept_Technical_Report.pdf)** | Full 16-page technical report: three-verifier Oracle analysis, theory, ablations & 3-model results |
| [`RESULTS.md`](RESULTS.md) | Complete numerical benchmark tables & 95% confidence intervals |
| [`main_idea.md`](main_idea.md) | Motivation & vision toward calibrated AI-for-Science verification |
| [`DATA_SOURCES.md`](DATA_SOURCES.md) | Public OpenReview & proceedings dataset reconstruction guide |

Released under the **MIT License** ([`LICENSE`](LICENSE)). Copyrighted paper texts are never redistributed.

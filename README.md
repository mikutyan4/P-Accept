<div align="center">

# P-Accept

### Know where your AI paper really stands — *before* you wait 6 months for reviews.

**Blind, peer-anchored acceptance probability & positioning for top AI conferences (`ICLR`, `NeurIPS`, `ICML`, `CVPR`, `ACL`) — and technically works for *any* peer-reviewed conference or journal (`ISCA`, `ASPLOS`, `MICRO`, `HPCA`, `OSDI`, `SOSP`, `CHI`, `CCS`, or any custom venue).**

[English](README.md) · [简体中文](README_CN.md) · [**Technical Report (PDF)**](docs/P_Accept_Technical_Report.pdf) · [Example Report](examples/example_report_ICLR2025_Oral.md)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-1d4ed8.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-0d9488.svg)](LICENSE)
[![Technical Report](https://img.shields.io/badge/Technical%20Report-13--Page%20ICLR%20PDF-dc2626.svg)](docs/P_Accept_Technical_Report.pdf)
[![Web GUI](https://img.shields.io/badge/UI-P--Accept%20Studio-2563eb.svg)](#1-local-web-gui-zero-extra-dependencies)
[![Agent Skill](https://img.shields.io/badge/Agent%20Skill-Codex%20%C2%B7%20Claude%20%C2%B7%20Gemini-15803d.svg)](#2-use-inside-codex-claude-code-gemini--cursor)

</div>

---

![P-Accept At-a-Glance Benchmark Results](figures/hero_summary.png)

> *Full methodology, calibration theory, ablations, and 3-model benchmarks (`GPT-6.2-Sol`, `GPT-6.2-Astra`, `Gemini 4 Neon`) are in the **[13-Page ICLR Technical Report (PDF)](docs/P_Accept_Technical_Report.pdf)**.*

---

## How It Works & Why It Transfers to Any Venue

Asking an LLM to *"rate my paper 1–10"* in isolation fails because different models have wildly different harshness scales (**2+ point gaps** on identical papers), *"this is my draft"* cues trigger sycophancy or over-correction, and raw scores ignore real conference acceptance bars.

**P-Accept solves this by reframing review as a blind, peer-anchored comparison:** because your draft is ranked directly against ~10 real accepted papers from your target venue's previous year, model harshness cancels out and the relative standing naturally transfers across disciplines—even to closed-review venues with no public rejected papers, using only the venue's historical acceptance rate $\pi_v$.

```mermaid
flowchart LR
    A["1. Auto-Fetch Peers (Online)\n~10 prior-year accepted PDFs\nvia OpenAlex / arXiv\n(or local PDF folder)"] --> B["2. Strict Blinding\nStrip authors, venue, awards,\nURLs & page margins;\nshuffle anonymously"]
    B --> C["3. Offline Review\nFull text + masked figures;\nmulti-shuffle ranking &\nAdvocate vs. Skeptic duels"]
    C --> D["4. Calibrated Verdict\n5-tier Positioning Spectrum,\nP(Accept) [90% CI] &\npriority revisions"]
```

- **Automatic Reference Gathering:** Just pass your target venue and year—P-Accept automatically fetches ~10 open-access accepted papers from the previous year via **OpenAlex** (covering ICLR, NeurIPS, ICML, CVPR, ACL, ISCA, CHI, CCS, and most academic venues) with an **arXiv fallback** *before* locking into strict offline mode. For paywalled venues with few open-access PDFs, simply point `--refs-dir` (or drag & drop in the Web GUI) to a local folder of ~10 prior-year accepted papers.
- **Supports Any Venue:** Works out of the box for 12 built-in conferences (`configs/venues.yaml`) and **any custom conference or journal** by supplying its historical acceptance rate (`--accept-rate 0.25`, or choosing *"Custom Venue..."* in the Web UI).

---

## What You Get (Interactive Report & Positioning)

![P-Accept Studio Local Web GUI](figures/p_accept_studio_ui.png)

```text
[ Reject ] ── [ Borderline Reject ] ── [ Borderline Accept ] ── [ Accept ] ── [ ★ STRONG ACCEPT ★ ]
```

| Positioning Tier | What It Means for Your Submission |
| :--- | :--- |
| **Strong Accept** | Well above accepted peers — competitive for Oral / Spotlight / Best Paper |
| **Accept** | Comfortably above the target venue's typical acceptance bar |
| **Borderline Accept** | Right around the cutoff — reviewer assignment and rebuttal matter heavily |
| **Borderline Reject** | Below accepted peer median — targeted revisions recommended before submitting |
| **Reject** | Substantially below accepted peers — major technical or empirical rework needed |

*Browse full real example reports: **[ICLR 2025 Oral (`Kinetix` — Strong Accept, 71.7%)](examples/example_report_ICLR2025_Oral.md)** · [Cross-Domain Architecture (`RPU` vs. ISCA — Accept, 36.2%)](examples/example_report_RPU_vs_ISCA2025.md).*

---

## Get Started in 30 Seconds

```bash
git clone https://github.com/mikutyan4/P-Accept.git && cd P-Accept
uv venv && uv pip install -e ".[dev]"
# Or with pip: python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
```

### 1. Local Web GUI (Zero Extra Dependencies)

Drag & drop your PDF, pick any built-in or **Custom Venue**, auto-fetch prior-year peers with one click, and view an interactive bilingual (`EN / 中文`) report:

```bash
p-accept ui
# Opens http://127.0.0.1:7860 — click "Load Sample Report" to preview right away!
```

### 2. Use Inside Codex, Claude Code, Gemini & Cursor

Install P-Accept as a native **Agent Skill** across all your AI coding assistants in one command:

```bash
p-accept install-skill --agent all
# Or directly: ./scripts/install_skill.sh all
```

| AI Agent | Just Ask |
| :--- | :--- |
| **Codex CLI** | *"Use P-Accept to evaluate my draft paper for ICLR 2026."* |
| **Claude Code** | *"Run a blind P-Accept review on `draft.pdf` for NeurIPS 2026."* |
| **Gemini CLI / Antigravity** | *"Benchmark `paper.pdf` for ICML 2026 with P-Accept and list what to fix."* |
| **Cursor** | *"Use the P-Accept workflow to evaluate my manuscript for CVPR 2026."* |

### 3. One-Command CLI or Guided Wizard

```bash
# Interactive step-by-step wizard (no flags to remember)
p-accept wizard

# Or 1-command automatic CLI (auto-fetches prior-year accepted peers via OpenAlex/arXiv, then runs offline!):
p-accept evaluate --candidate ./my_draft.pdf --venue ICLR --year 2026 --out ./p_accept_report.md

# Any other venue or custom conference (supply historical acceptance rate pi_v):
p-accept evaluate --candidate ./my_draft.pdf --venue CHI --year 2026 --accept-rate 0.25 --out ./report.md

# Optional: use your own local folder of accepted PDFs (for paywalled venues) or 2-model ensemble:
p-accept evaluate --candidate ./my_draft.pdf --refs-dir ./refs_ISCA_2025 --venue ISCA --year 2026 \
  --model codex:gpt-6.2-sol --ensemble-model codex:gpt-6.2-astra --out ./report.md
```

*Supports offline backends `codex:*`, `openai:*`, `gemini:*`, `claude:*`, `deepseek:*`, and `ollama:*`.*

---

## Documentation & License

| Resource | Description |
| :--- | :--- |
| **[Technical Report (PDF)](docs/P_Accept_Technical_Report.pdf)** | Full 13-page ICLR-format paper: methodology, theory, ablations & 3-model results |
| [`RESULTS.md`](RESULTS.md) | Complete numerical benchmark tables & 95% confidence intervals |
| [`main_idea.md`](main_idea.md) | Motivation & vision toward calibrated AI-for-Science verification |
| [`DATA_SOURCES.md`](DATA_SOURCES.md) | Public OpenReview & proceedings dataset reconstruction guide |

Released under the **MIT License** ([`LICENSE`](LICENSE)). Copyrighted paper texts are never redistributed.

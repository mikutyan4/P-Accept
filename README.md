<div align="center">

# P-Accept

### Know where your AI paper really stands — *before* you wait 6 months for reviews.

**Blind, peer-anchored acceptance probability & positioning for top AI conferences (`ICLR`, `NeurIPS`, `ICML`, `CVPR`, `ACL`) — with proven zero-shot transfer to architecture & systems venues (`ISCA`, `ASPLOS`, `MICRO`, `HPCA`).**

[English](README.md) · [简体中文](README_CN.md) · [**Technical Report (PDF)**](docs/P_Accept_Technical_Report.pdf) · [Example Report](examples/example_report_ICLR2025_Oral.md)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-1d4ed8.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-0d9488.svg)](LICENSE)
[![Technical Report](https://img.shields.io/badge/Technical%20Report-PDF-dc2626.svg)](docs/P_Accept_Technical_Report.pdf)
[![Web GUI](https://img.shields.io/badge/UI-P--Accept%20Studio-2563eb.svg)](#1-local-web-gui-zero-extra-dependencies)
[![Agent Skill](https://img.shields.io/badge/Agent%20Skill-Codex%20%C2%B7%20Claude%20%C2%B7%20Gemini-15803d.svg)](#2-use-inside-codex-claude-code-gemini--cursor)

</div>

---

![P-Accept At-a-Glance Benchmark Results](figures/hero_summary.png)

> *Full methodology, calibration theory, ablations, and 3-model benchmarks (`GPT-6.2-Sol`, `GPT-6.2-Astra`, `Gemini 4 Neon`) are in the **[Technical Report (PDF)](docs/P_Accept_Technical_Report.pdf)**.*

---

## Why P-Accept?

Direct *"rate my paper 1–10"* LLM prompts are unreliable: different models disagree by **2+ points** on identical papers, telling an LLM *"this is my draft"* skews the grade, and raw percentages ignore real conference acceptance bars.

**P-Accept fixes this in one blind, offline workflow:**
- **Peer-Anchored, Not Uncalibrated Guesses:** Strips all identifying info and benchmarks your draft directly against ~10 real accepted papers from your target conference's prior year.
- **Instant Positioning Verdict:** Gives you a clear 5-tier standing (**Strong Accept → Accept → Borderline Accept → Borderline Reject → Reject**), calibrated **$P(\text{Accept})$ with 90% CI**, dimension bars, and prioritized revision advice.
- **Built for AI, Transfers Anywhere:** Calibrated for top AI venues (`ICLR`, `NeurIPS`, `ICML`, `CVPR`, `ACL`) and proven to transfer zero-shot even to closed-review computer architecture conferences (`ISCA`, `ASPLOS`, `MICRO`, `HPCA`).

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

Drag & drop your PDF, pick your target conference, auto-fetch prior-year arXiv references, and view an interactive bilingual (`EN / 中文`) report:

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

### 3. Guided Terminal Wizard or CLI

```bash
# Interactive step-by-step wizard (no flags to remember)
p-accept wizard
```

Or run the CLI directly (supports `codex:*`, `openai:*`, `gemini:*`, `claude:*`, `deepseek:*`, `ollama:*`, plus optional 2-model ensembling via `--ensemble-model`):

```bash
# 1. Auto-fetch ~10 prior-year accepted papers from arXiv (or use --source local for closed venues like ISCA)
p-accept fetch-refs --source arxiv --venue ICLR --year 2025 --count 10 --out-dir ./refs_ICLR_2025

# 2. Run strict blind evaluation and generate a calibrated report
p-accept evaluate \
  --candidate ./my_draft.pdf \
  --refs-dir ./refs_ICLR_2025 \
  --venue ICLR --year 2026 \
  --model codex:gpt-6.2-sol \
  --out ./p_accept_report.md
```

---

## Documentation & License

| Resource | Description |
| :--- | :--- |
| **[Technical Report (PDF)](docs/P_Accept_Technical_Report.pdf)** | Complete methodology, mathematical calibration, blinding design, ablations & 3-model results |
| [`RESULTS.md`](RESULTS.md) | Full numerical benchmark tables & 95% confidence intervals |
| [`main_idea.md`](main_idea.md) | Motivation & vision toward calibrated AI-for-Science verification |
| [`DATA_SOURCES.md`](DATA_SOURCES.md) | Public OpenReview & proceedings dataset reconstruction guide |

Released under the **MIT License** ([`LICENSE`](LICENSE)). Copyrighted paper texts are never redistributed.

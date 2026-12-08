<div align="center">

# P-Accept

### 在苦等 6 个月审稿结果之前，先看清你的 AI 论文真实站位。

**面向顶级 AI 会议（`ICLR`、`NeurIPS`、`ICML`、`CVPR`、`ACL`）的严格盲审录用概率与定位评估工具——并已验证可零样本迁移至体系结构与系统顶会（`ISCA`、`ASPLOS`、`MICRO`、`HPCA`）。**

[English](README.md) · [简体中文](README_CN.md) · [**技术报告 (PDF)**](docs/P_Accept_Technical_Report.pdf) · [报告示例](examples/example_report_ICLR2025_Oral.md)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-1d4ed8.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-0d9488.svg)](LICENSE)
[![Technical Report](https://img.shields.io/badge/技术报告-PDF-dc2626.svg)](docs/P_Accept_Technical_Report.pdf)
[![Web GUI](https://img.shields.io/badge/可视化界面-P--Accept%20Studio-2563eb.svg)](#1-本地可视化界面零额外依赖)
[![Agent Skill](https://img.shields.io/badge/Agent%20Skill-Codex%20%C2%B7%20Claude%20%C2%B7%20Gemini-15803d.svg)](#2-一键接入-codex--claude-code--gemini--cursor)

</div>

---

![P-Accept 核心实测效果一览](figures/hero_summary_zh.png)

> *完整算法原理、统计校准推导、消融实验及三款前沿大模型（`GPT-6.2-Sol`、`GPT-6.2-Astra`、`Gemini 4 Neon`）评测细节，请查阅 **[完整技术报告 (PDF)](docs/P_Accept_Technical_Report.pdf)**。*

---

## 为什么选择 P-Accept？

直接让大模型“给论文打 1–10 分”并不可靠：同一篇论文在不同模型间可能相差 **2 分以上**，告诉模型“这是我的论文”会直接扭曲打分，而且模型给出的百分比完全脱离真实顶会录用线。

**P-Accept 用一套严格离线的盲审流程彻底解决这些问题：**
- **往年录用论文真实锚定：** 自动剥离作者、会议、链接等全部线索，将你的手稿匿名混入目标会议前一年录用的约 10 篇真实论文中同台对比。
- **一眼看懂的录用定位：** 输出清晰的 5 档录用定位（**Strong Accept → Accept → Borderline Accept → Borderline Reject → Reject**）、带 **90% 置信区间**的校准 $P(\text{Accept})$、分维度对比进度条以及最值得优先修改的提分建议。
- **专注 AI 顶会，兼顾跨学科零样本迁移：** 面向 `ICLR / NeurIPS / ICML / CVPR / ACL` 等 AI 会议校准，同时零微调即可迁移至 `ISCA / ASPLOS / MICRO / HPCA` 等非 OpenReview 体系结构会议。

---

## 直观的输出体验（可视化界面与 5 档定位）

![P-Accept Studio 本地可视化界面](figures/p_accept_studio_ui_zh.png)

```text
[ Reject 拒稿风险高 ] ── [ Borderline Reject 边缘拒稿 ] ── [ Borderline Accept 边缘录用 ] ── [ Accept 建议录用 ] ── [ ★ STRONG ACCEPT 强烈推荐 ★ ]
```

| 定位档位 | 投稿含义 |
| :--- | :--- |
| **Strong Accept（强烈推荐）** | 显著领先往年录用论文，具备 Oral / Spotlight / Best Paper 竞争力 |
| **Accept（建议录用）** | 稳健高于目标会议往年平均录用门槛 |
| **Borderline Accept（边缘录用）** | 处于录用分数线附近，审稿人匹配与 Rebuttal 影响较大 |
| **Borderline Reject（边缘拒稿）** | 略低于往年录用中位数，建议按诊断意见补强后再投 |
| **Reject（拒稿风险高）** | 与往年录用水平差距明显，建议进行较大规模重做 |

*查看真实生成的完整示例报告：**[ICLR 2025 Oral（`Kinetix` — Strong Accept, 71.7%）](examples/example_report_ICLR2025_Oral.md)** · [跨学科迁移至体系结构（`RPU` vs. ISCA — Accept, 36.2%）](examples/example_report_RPU_vs_ISCA2025.md)。*

---

## 30 秒快速上手

```bash
git clone https://github.com/mikutyan4/P-Accept.git && cd P-Accept
uv venv && uv pip install -e ".[dev]"
# 或使用标准 pip: python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
```

### 1. 本地可视化界面（零额外依赖）

拖拽上传 PDF、选择目标会议、一键自动从 arXiv 拉取往年录用参考论文，即刻查看中英双语交互报告：

```bash
p-accept ui
# 自动打开 http://127.0.0.1:7860 —— 点击右上角「加载示例报告」即可立即体验！
```

### 2. 一键接入 Codex / Claude Code / Gemini / Cursor

一行命令将 P-Accept 安装为所有主流 AI 助手的原生 **Agent Skill**：

```bash
p-accept install-skill --agent all
# 或直接运行脚本: ./scripts/install_skill.sh all
```

| AI 助手 | 直接这样说 |
| :--- | :--- |
| **Codex CLI** | *“用 P-Accept 帮我盲审评估这篇论文投 ICLR 2026 的录用概率。”* |
| **Claude Code** | *“用 P-Accept 对 `draft.pdf` 跑一次 NeurIPS 2026 盲审对比。”* |
| **Gemini CLI / Antigravity** | *“用 P-Accept 评估 `paper.pdf` 投 ICML 2026 的定位，并给出最优先的修改项。”* |
| **Cursor** | *“按照 P-Accept 流程评估我的 CVPR 2026 手稿。”* |

### 3. 交互式命令行向导或 CLI

```bash
# 交互式引导向导（无需记忆参数）
p-accept wizard
```

或直接使用命令行（支持 `codex:*`、`openai:*`、`gemini:*`、`claude:*`、`deepseek:*`、`ollama:*`，可通过 `--ensemble-model` 开启双模型集成）：

```bash
# 1. 自动从 arXiv 拉取目标 AI 会议前一年约 10 篇录用论文（闭源会议如 ISCA 可改用 --source local）
p-accept fetch-refs --source arxiv --venue ICLR --year 2025 --count 10 --out-dir ./refs_ICLR_2025

# 2. 运行严格盲审并生成校准报告
p-accept evaluate \
  --candidate ./my_draft.pdf \
  --refs-dir ./refs_ICLR_2025 \
  --venue ICLR --year 2026 \
  --model codex:gpt-6.2-sol \
  --out ./p_accept_report.md
```

---

## 技术文档与开源协议

| 文档 | 说明 |
| :--- | :--- |
| **[技术报告 (PDF)](docs/P_Accept_Technical_Report.pdf)** | 完整方法设计、数学校准推导、盲审架构、消融与三模型实验报告 |
| [`RESULTS.md`](RESULTS.md) | 全部实验数据表格与 95% 置信区间 |
| [`main_idea.md`](main_idea.md) | 项目核心动机与面向 AI 自主科研验证的愿景 |
| [`DATA_SOURCES.md`](DATA_SOURCES.md) | 公开 OpenReview 与会议论文集重建指南 |

代码基于 **MIT 协议**开源（[`LICENSE`](LICENSE)）。本仓库绝不分发任何受版权保护的论文全文。

<div align="center">

# P-Accept

### 在苦等 6 个月审稿结果之前，先看清你的 AI 论文真实站位。

**面向顶级 AI 会议（`ICLR`、`NeurIPS`、`ICML`、`CVPR`、`ACL`）的严格盲审录用概率与定位评估工具——且在原理与工程上通用支持任意同行评审会议或期刊（如 `ISCA`、`ASPLOS`、`MICRO`、`HPCA`、`OSDI`、`SOSP`、`CHI`、`CCS` 或任意自定义会议）。**

[English](README.md) · [简体中文](README_CN.md) · [**技术报告 (PDF)**](docs/P_Accept_Technical_Report.pdf) · [报告示例](examples/example_report_ICLR2025_Oral.md)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-1d4ed8.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-0d9488.svg)](LICENSE)
[![Technical Report](https://img.shields.io/badge/技术报告-16页%20PDF-dc2626.svg)](docs/P_Accept_Technical_Report.pdf)
[![Web GUI](https://img.shields.io/badge/可视化界面-P--Accept%20Studio-2563eb.svg)](#1-本地可视化界面零额外依赖)
[![Agent Skill](https://img.shields.io/badge/Agent%20Skill-Codex%20%C2%B7%20Claude%20%C2%B7%20Gemini-15803d.svg)](#2-一键接入-codex--claude-code--gemini--cursor)

</div>

---

![P-Accept 核心实测效果一览](figures/hero_summary_zh.png)

> *完整算法设计、三验证器 Oracle 理论分析、数学校准推导、消融实验及三款前沿大模型（`GPT-6.2-Sol`、`GPT-6.2-Astra`、`Gemini 4 Neon`）评测细节，请参阅 **[16 页技术报告 (PDF)](docs/P_Accept_Technical_Report.pdf)**。*

---

## 核心原理与全流程：为什么能支持任意会议？

直接让大模型孤立地“给论文打 1–10 分”会严重失真：不同模型的严苛程度相差 **2 分以上**，告诉模型“这是我的论文”会触发讨好或反向扣分，且原始打分完全脱离真实会议的录用门槛。

**P-Accept 将审稿重构为“严格盲审的同行锚定对比”：** 把你的手稿与目标会议前一年真实录用的约 10 篇论文匿名混在一起对比排名，不同模型的全局打分偏置自动抵消；再结合目标会议的历史录用率 $\pi_v$ 做贝叶斯先验赔率校准——因此**无需收集闭源会议的拒稿论文，即可零微调迁移至几乎任意学术会议或期刊**。

![P-Accept 全自动盲审工作流](figures/workflow_overview_zh.png)

- **全自动同领域参考论文匹配：** 只需指定目标会议与年份，P-Accept 会自动从你的草稿中提取细分领域关键词，通过 **OpenAlex + arXiv** 自动拉取前一年**同细分领域**约 10 篇开放获取的主会录用论文（过滤掉无关子方向与 Workshop，杜绝“拿苹果比梨”），随后锁定进入严格离线盲审。如果目标会议为付费闭源论文集、线上找不到足够多的同领域开放 PDF，P-Accept **绝不会拿无关领域论文凑数**，而是会直接列出最相近的往年录用论文标题与 DOI 链接，提示你下载到本地目录并通过 `--refs-dir`（或 Web 界面上传）传入。
- **零泄漏盲审与自动篇幅对齐：** 将草稿与参考论文随机洗牌为完全一致的匿名槽位（`Paper_01..Paper_N`、`doc_01..doc_N/page_m*.jpg`），并自动按目标会议的参考论文篇幅对齐文本与脱敏图页上限（避免 13 页长稿在 6 页制 DAC/ASP-DAC 会议上获得篇幅红利）。
- **KV 缓存独立分维评审、双向换位对抗与持久化缓存：** 默认采用 **单次读入→KV 缓存分叉（Read-Then-Fork）** 独立评估 6 个维度（杜绝模型跨维度“端水平衡”且复用前缀缓存），阶段 C 并行执行 **双向 `A/B + B/A` 换位正反辩护裁决**（彻底消除顺序偏置），并通过内容哈希持久化缓存参考论文档案（`~/.cache/p-accept/eval_cache.jsonl`），修改草稿后复测仅需 ~60–90 秒。
- **任意会议通用：** 内置 **18 个主流顶会配置**（`configs/venues.yaml`：`ICLR`、`NeurIPS`、`ICML`、`CVPR`、`ACL`、`ISCA`、`ASPLOS`、`MICRO`、`HPCA`、`DAC`、`ASP-DAC`、`DATE`、`ICCAD`、`OSDI`、`SOSP`、`SIGMOD`、`CHI`、`CCS`），并支持通过 `--accept-rate`（或在 Web 界面选择 **Custom Venue...**）一键评估任意自定义会议或期刊，内置跨年新近度漂移修正与致命伤档位拦截。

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

*查看真实生成的完整示例报告：**[ICLR 2025 Oral（`Kinetix` — Strong Accept，单次 71.7% / Oracle 过线 89.2%）](examples/example_report_ICLR2025_Oral.md)** · [跨学科迁移至体系结构（`RPU` vs. ISCA — Accept，36.2% / Oracle 39.5%）](examples/example_report_RPU_vs_ISCA2025.md) · [统计学习理论（Scale-Sensitive Shattering，ICLR 2027，Accept 52.7%）](examples/example_report_Scale_Sensitive_Shattering_ICLR2027.md)。*

---

## 30 秒快速上手

```bash
git clone https://github.com/mikutyan4/P-Accept.git && cd P-Accept
uv venv && uv pip install -e ".[dev]"
# 或使用标准 pip: python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
```

### 1. 本地可视化界面（零额外依赖）

拖拽上传 PDF、选择内置或 **自定义会议（Custom Venue）**、一键自动拉取往年录用参考论文，即刻查看中英双语交互报告：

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

### 3. 一行全自动 CLI 或交互式向导

```bash
# 交互式引导向导（无需记忆参数）
p-accept wizard

# 一行命令全自动评估（自动通过 OpenAlex/arXiv 拉取前一年录用论文，随后进入严格离线盲审）：
p-accept evaluate --candidate ./my_draft.pdf --venue ICLR --year 2026 --out ./p_accept_report.md

# 任意其他会议或自定义会议（只需传入历史录用率 --accept-rate）：
p-accept evaluate --candidate ./my_draft.pdf --venue CHI --year 2026 --accept-rate 0.25 --out ./report.md

# 可选：对付费闭源会议指定本地参考 PDF 目录，或开启双模型集成：
p-accept evaluate --candidate ./my_draft.pdf --refs-dir ./refs_ISCA_2025 --venue ISCA --year 2026 \
  --model codex:gpt-6.2-sol --ensemble-model codex:gpt-6.2-astra --out ./report.md
```

*支持严格离线后端：`codex:*`、`openai:*`、`gemini:*`、`claude:*`、`deepseek:*` 与 `ollama:*`。*

---

## 技术文档与开源协议

| 文档 | 说明 |
| :--- | :--- |
| **[技术报告 (PDF)](docs/P_Accept_Technical_Report.pdf)** | 完整 16 页技术报告：三验证器 Oracle 分析、方法推导、盲审架构、消融与三模型实验 |
| [`RESULTS.md`](RESULTS.md) | 全部实验数据表格与 95% 置信区间 |
| [`main_idea.md`](main_idea.md) | 项目核心动机与面向 AI 自主科研验证的愿景 |
| [`DATA_SOURCES.md`](DATA_SOURCES.md) | 公开 OpenReview 与会议论文集重建指南 |

代码基于 **MIT 协议**开源（[`LICENSE`](LICENSE)）。本仓库绝不分发任何受版权保护的论文全文。

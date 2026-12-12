<div align="center">

# P-Accept

[Codex 原生侧栏与独立网页版 · 安装、使用和隐私说明](docs/codex-panel.md)

### 在苦等 6 个月审稿结果之前，先看清你的 AI 论文真实站位。

**面向顶级 AI 会议（`ICLR`、`NeurIPS`、`ICML`、`CVPR`、`ACL`）的严格盲审录用概率与定位评估工具——且在原理与工程上通用支持任意同行评审会议或期刊（如 `ISCA`、`ASPLOS`、`MICRO`、`HPCA`、`OSDI`、`SOSP`、`CHI`、`CCS` 或任意自定义会议）。**

[English](README.md) · [简体中文](README_CN.md) · [**技术报告 (PDF)**](docs/P_Accept_Technical_Report.pdf) · [**Astra 校准实验**](docs/astra-calibration.md) · [**两阶段中文评审报告 (PDF)**](examples/example_report_astra_Kinetix_zh.pdf)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-1d4ed8.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-0d9488.svg)](LICENSE)
[![Technical Report](https://img.shields.io/badge/技术报告-16页%20PDF-dc2626.svg)](docs/P_Accept_Technical_Report.pdf)
[![Agent Skill](https://img.shields.io/badge/Agent%20Skill-Codex%20%C2%B7%20Claude%20%C2%B7%20Gemini%20%C2%B7%20Cursor-15803d.svg)](#1-直接通过你的-ai-agent-使用推荐)

</div>

---

![P-Accept 核心实测效果一览](figures/hero_summary_zh.png)

> *完整算法设计、三验证器 Oracle 理论分析、数学校准推导、消融实验及三款前沿大模型（`GPT-6.2-Sol`、`GPT-6.2-Astra`、`Gemini 4 Neon`）评测细节，请参阅 **[16 页技术报告 (PDF)](docs/P_Accept_Technical_Report.pdf)**。*

---

## 在本机评审 PDF

在源码目录执行 `python scripts/install_codex_plugin.py` 安装桌面插件，或执行 `python scripts/install_codex_plugin.py --web` 打开独立网页。安装过 Python 包后，也可以直接运行 `p-accept web`。Windows 发行包提供双击启动脚本，详见[使用指南](docs/codex-panel.md)。

插件和网页共用评审引擎、历史记录与报告。可勾选 2–4 次评审进行对比，也可以固定参考论文复评新稿。插件使用本机 Codex 的 ChatGPT 登录。新评审会消耗额度，查看示例、历史记录和重新导出 PDF 均无需调用模型。

## 如何解读两阶段评分

选择 **GPT-6.3-Astra** 即可使用实验性的两阶段校准。原有的同行排序、技术缺陷检查、共识水平和五档评级均保留。

```bash
p-accept evaluate --candidate draft.pdf --venue ICLR --year 2026 \
  --model codex:gpt-6.3-astra --lang zh --out report.pdf
```

1. **第一阶段估计**对原有的单次录用概率重新校准。评级低于「建议录用」时，直接采用该估计，不检索口头报告论文。
2. **录用论文中的百分位**在达到「建议录用」或「强烈推荐」时计算。系统另选三篇口头报告或获奖论文，每组交换顺序评审两次。报告列出百分制对比得分，并在有 Astra 校准数据时给出相对排名。例如，第 80 百分位表示得分超过约 80% 的录用对照论文。
3. **调整后录用概率**估计稿件在一次真实评审中获录用的可能性。超过门槛后，系统更看重第二阶段的相对排名，同时限制概率的增长幅度。原有的 90% 区间仍对应原始分数。

自动模式会从同一参考年份检索口头报告论文。使用 `--refs-dir refs` 时，请把带有类别标注的论文放入 `refs/oral/`，或用 `--oral-refs-dir other_folder` 指定目录。`--no-oral` 可跳过第二阶段。如果找不到三篇独立且相关的论文，报告会说明原因，并仅采用第一阶段估计。默认模型仍为 `codex:gpt-6.2-sol`。其他模型可以给出原始对比得分和探索性的调整结果，不套用 Astra 的百分位校准。

**报告示例**　[未参与校准的 Kinetix 稿件](examples/example_report_astra_Kinetix_zh.pdf)在与三篇口头报告论文的对比中全胜，得分 **88.9/100**，约位于录用论文的**第 89 百分位**。第一阶段校准后估计为 68.1%。由于超过录用门槛后概率增幅受限，调整后的估计为 **56.4%**。中文版保留评审模型的英文反馈。[Markdown](examples/example_report_astra_Kinetix.md) · [JSON](examples/example_report_astra_Kinetix.json)

**验证结果**　在 96 篇 ICLR 2025 论文上进行四折交叉验证。第一阶段达到录用门槛且三次对比全胜的 10 篇稿件，在第二阶段得到 5 种不同的分数。给 20 篇达到门槛的稿件全部更换三篇口头报告参考论文后，百分位变化的中位数为 16.9 个点，调整后录用概率变化的中位数为 0.33 个百分点。五组校准误差从 6.53% 降至 4.36%，但 Brier 分数从 0.1989 升至 0.2032，目前还无法断言预测更准确。[完整结果、本地目录格式与复现方法](docs/astra-calibration.md)

---

## 核心原理与全流程：为什么能支持任意会议？

直接让大模型孤立地“给论文打 1–10 分”会严重失真：不同模型的严苛程度相差 **2 分以上**，告诉模型“这是我的论文”会触发讨好或反向扣分，且原始打分完全脱离真实会议的录用门槛。

**P-Accept 将审稿重构为“严格盲审的同行锚定对比”：** 把你的手稿与目标会议前一年真实录用的约 10 篇论文匿名混在一起对比排名，不同模型的全局打分偏置自动抵消；再结合目标会议的历史录用率 $\pi_v$ 做贝叶斯先验赔率校准——因此**无需收集闭源会议的拒稿论文，即可零微调迁移至几乎任意学术会议或期刊**。

![P-Accept 全自动盲审工作流](figures/workflow_overview_zh.png)

- **内置顶会预设论文目录（预设优先同领域检索）：** 内置轻量级纯元数据**顶会录用论文预设目录**（`data/presets/`，覆盖 **33 届顶会 / 52,739 篇经核验的主会录用论文**：`ICLR`、`NeurIPS`、`ICML`、`COLM`、`AAAI`、`CVPR`、`ICCV`、`ECCV`、`ACL`、`EMNLP`、`KDD`、`ISCA`、`ASPLOS`、`MICRO`、`HPCA`、`DAC`、`OSDI`、`SOSP`、`SIGMOD`、`CHI`、`CCS`）。只需指定目标会议与年份，P-Accept 会**优先在本地预设目录中通过 TF-IDF 毫秒级匹配同细分领域论文**（自动排除自匹配并保持 Poster/Spotlight/Oral 比例均衡），直接拉取对应开放获取 PDF（对 IEEE/ACM 及受限链接自动执行精确标题 arXiv 检索，仅对目录外会议回退到 OpenAlex），并将检索与盲审隔离。较高评级可在两次评审之间触发第二次目录检索。若付费会议开放 PDF 不足 10 篇，则直接输出预设目录中最相近的论文标题与 DOI 供 `--refs-dir` 手动补充，绝不拿无关论文凑数。
- **零泄漏盲审与自动篇幅对齐：** 将草稿与参考论文随机洗牌为完全一致的匿名槽位（`Paper_01..Paper_N`、`doc_01..doc_N/page_m*.jpg`），并自动按目标会议的参考论文篇幅对齐文本与脱敏图页上限（避免 13 页长稿在 6 页制 DAC/ASP-DAC 会议上获得篇幅红利）。
- **KV 缓存独立分维评审、双向换位对抗与持久化缓存：** 默认采用 **单次读入→KV 缓存分叉（Read-Then-Fork）** 独立评估 6 个维度（杜绝模型跨维度“端水平衡”且复用前缀缓存），阶段 C 并行执行 **双向 `A/B + B/A` 换位正反辩护裁决**（彻底消除顺序偏置），并通过内容哈希持久化缓存参考论文档案（`~/.cache/p-accept/eval_cache.jsonl`），修改草稿后复测仅需 ~60–90 秒。
- **代码级反偷工减料协议锁（Protocol Guard）：** 从底层代码严格强制执行标准评测流程（至少 `K >= 10` 篇去重有效的同领域参考论文、`M >= 3` 轮置换、视觉审计、独立分维与双向换位对抗全开）——AI Agent 未经用户明确许可（`--allow-nonstandard-protocol`）无法擅自缩减参考论文数量或跳过任何环节，且每份 PDF/Markdown/JSON 报告首页均带有防篡改的**协议合规回执（Protocol Compliance Receipt）**。
- **任意会议通用：** 内置 **18 个主流顶会配置**（`configs/venues.yaml`：`ICLR`、`NeurIPS`、`ICML`、`CVPR`、`ACL`、`ISCA`、`ASPLOS`、`MICRO`、`HPCA`、`DAC`、`ASP-DAC`、`DATE`、`ICCAD`、`OSDI`、`SOSP`、`SIGMOD`、`CHI`、`CCS`），并支持通过 `--accept-rate` 一键评估任意自定义会议或期刊，内置跨年新近度漂移修正与致命伤档位拦截。

---

## Agent 直接输出的出版级两段式 PDF 评审报告（支持中英文）

只需让你的 AI Agent 对论文 PDF 运行盲审，P-Accept 会自动生成一份排版清爽、适合直接阅读与分享的**两段式 PDF 评审报告**（**第一部分：评审概览卡** + **第二部分：详细评审意见**，支持 `--lang zh` 中文版与 `--lang en` 英文版，同时保存 `.md` 与 `.json`）：

![P-Accept 中文两段式 PDF 评审报告预览](figures/report_pdf_preview_zh.png)

| 定位档位 | 投稿含义 |
| :--- | :--- |
| **Strong Accept（强烈推荐）** | 显著领先往年录用论文，具备 Oral / Spotlight / Best Paper 竞争力 |
| **Accept（建议录用）** | 稳健高于目标会议往年平均录用门槛 |
| **Borderline Accept（边缘录用）** | 处于录用分数线附近，审稿人匹配与 Rebuttal 影响较大 |
| **Borderline Reject（边缘拒稿）** | 略低于往年录用中位数，建议按诊断意见补强后再投 |
| **Reject（拒稿风险高）** | 与往年录用水平差距明显，建议进行较大规模重做 |

*以下历史示例的主分数为原始共识水平。**[ICLR 2025 Oral 中文 PDF（`Kinetix` — 强烈推荐，89.2%）](examples/example_report_ICLR2025_Oral_zh.pdf)** · **[英文 PDF](examples/example_report_ICLR2025_Oral.pdf)**（[MD](examples/example_report_ICLR2025_Oral.md)） · **[跨学科体系结构（`RPU` vs. ISCA — 建议录用，39.5% PDF）](examples/example_report_RPU_vs_ISCA2025.pdf)** · **[统计学习理论（Scale-Sensitive Shattering，ICLR 2027 — Accept 52.7% MD）](examples/example_report_Scale_Sensitive_Shattering_ICLR2027.md)**。*

---

## 30 秒快速上手

```bash
git clone https://github.com/mikutyan4/P-Accept.git && cd P-Accept
uv venv && uv pip install -e ".[dev]"
# 或使用标准 pip: python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
```

### 1. 直接通过你的 AI Agent 使用（推荐）

一行命令将 P-Accept 安装为 Codex / Claude Code / Gemini / Antigravity / Cursor 的原生 **Agent Skill**，之后直接对话即可完成盲审并输出 PDF 报告：

```bash
p-accept install-skill --agent all
# 或直接运行脚本: ./scripts/install_skill.sh all
```

| AI 助手 | 直接这样说 |
| :--- | :--- |
| **Codex CLI** | *“用 P-Accept 帮我盲审评估这篇论文投 ICLR 2027 的录用概率。”* |
| **Claude Code** | *“用 P-Accept 对 `draft.pdf` 跑一次 NeurIPS 2026 盲审对比。”* |
| **Gemini CLI / Antigravity** | *“用 P-Accept 评估 `paper.pdf` 投 ICML 2026 的定位，并给出最优先的修改项。”* |
| **Cursor** | *“按照 P-Accept 流程评估我的 CVPR 2026 手稿。”* |

### 2. 一行全自动 CLI 或交互式向导

```bash
# 交互式引导向导（无需记忆参数）
p-accept wizard

# 查看全部 33 届内置顶会预设目录（52,739 篇录用论文），或预先检索同领域参考论文：
p-accept presets
p-accept search-peers --candidate ./my_draft.pdf --venue ICLR --year 2027 --top 15

# 一行命令全自动评估（优先从预设目录匹配并下载 10 篇同领域前一年录用论文，离线盲审并自动输出中文 .pdf + .md + .json）：
p-accept evaluate --candidate ./my_draft.pdf --venue ICLR --year 2027 --lang zh --out ./p_accept_report.pdf

# 任意其他会议或自定义会议（只需传入历史录用率 --accept-rate）：
p-accept evaluate --candidate ./my_draft.pdf --venue CHI --year 2026 --accept-rate 0.25 --lang zh --out ./report.pdf

# 可选：对付费闭源会议指定本地参考 PDF 目录，或开启双模型集成：
p-accept evaluate --candidate ./my_draft.pdf --refs-dir ./refs_ISCA_2025 --venue ISCA --year 2026 \
  --model codex:gpt-6.2-sol --ensemble-model codex:gpt-6.2-astra --lang zh --out ./report.pdf

# 随时将任意已有 JSON 报告重新渲染为中文或英文 PDF：
p-accept render-pdf ./report.json --lang zh --out ./report_zh.pdf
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

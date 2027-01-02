<div align="center">

<h1><img src="figures/p_accept_icon.svg" width="40" height="40" alt="P-Accept" align="absmiddle">&nbsp; P-Accept v4.3</h1>

### 不用等几个月才拿到审稿意见。投稿前，先看看你的论文处在什么水平。

**P-Accept 默认将你的稿件与十篇相关的已录用论文一起盲评，估算录用概率，指出最值得优先修改的地方。**

**P-Accept 的整体原理** · [中文视频（哔哩哔哩）](https://www.bilibili.com/video/BV1gtU5zcEC9) · [English video (YouTube)](https://youtu.be/ANQ8s4Qlc74)

**如何判断创新性** · [中文视频（哔哩哔哩）](https://www.bilibili.com/video/BV1URUBzfEJx/) · [English video (YouTube)](https://youtu.be/Ruo38LDmRMA)

[English](README.md) · [简体中文](README_CN.md) · [快速上手](#快速上手) · [本地 GUI](#本地工作台) · [中文报告示例](examples/example_report_ICLR2025_Oral_zh.pdf) · [可靠性](#结果有多可靠) · [v3.0 技术报告](docs/P_Accept_Technical_Report.pdf)

[![版本](https://img.shields.io/badge/version-v4.3-0f172a.svg)](pyproject.toml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-1d4ed8.svg)](pyproject.toml)
[![MIT 许可证](https://img.shields.io/badge/license-MIT-0d9488.svg)](LICENSE)
[![Agent Skill](https://img.shields.io/badge/Agent%20Skill-Codex%20%C2%B7%20Claude%20%C2%B7%20Gemini%20%C2%B7%20Cursor-15803d.svg)](#快速上手)

<a href="https://trendshift.io/repositories/409813?utm_source=trendshift-badge&amp;utm_medium=badge&amp;utm_campaign=badge-trendshift-409813" target="_blank" rel="noopener noreferrer"><img src="https://trendshift.io/api/badge/trendshift/repositories/409813/daily?language=Python&amp;theme=dark" alt="mikutyan4%2FP-Accept | Trendshift" width="250" height="55"/></a>
<a href="https://trendshift.io/repositories/409813?utm_source=trendshift-badge&amp;utm_medium=badge&amp;utm_campaign=badge-trendshift-409813" target="_blank" rel="noopener noreferrer"><img src="https://trendshift.io/api/badge/trendshift/repositories/409813/daily?theme=dark" alt="mikutyan4%2FP-Accept | Trendshift" width="250" height="55"/></a>

</div>

## v4.3 更新

- **先查投稿要求，再调用模型。** 如果发现可能导致直接拒稿的问题，P-Accept 会暂停评估。你可以查看[单页警告](examples/example_report_ACL2027_Desk_warning.pdf)，修改稿件或选择继续。检查通过后自动开始评审。
- **按贡献类型匹配论文。** 如果你的主要贡献是提出新基准，系统会优先匹配其他基准论文。检索 ICLR 2026 和 2027 论文时，系统还会根据摘要区分理论研究和实证方法。
- **回到附录核实证据。** 如果正文中的论点看起来缺少依据，P-Accept 会按需查阅附录中的相关段落，寻找证明、实验或对比结果。
- **减少核查所需的 Token。** 我们去掉了六次两两裁决。P-Accept 仍会质疑论点并核查证据，报告也保留了否决抵抗力等六个维度。

## 快速上手

在 macOS 或 Linux 上使用 Python 3.10 及以上版本安装。预览参照论文、检查格式都可以在本地完成。完整评审需要可用的 AI 模型。

```bash
git clone https://github.com/mikutyan4/P-Accept.git
cd P-Accept
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

**评估未公开的稿件前，请先确认使用哪个模型。** 自动选择模型时，程序可能调用已配置的 API 并产生费用。匿名化在本地完成，使用云端模型时，稿件内容仍会发送给服务商，其中可能包括页面图片。可通过 `--model` 指定模型。

[本地工作台](#本地工作台) · [AI 助手](#直接交给-ai-助手) · [命令行](#命令行)

### 本地工作台

```bash
p-accept gui --port 0 --open --background
```

拖入 PDF 或 Markdown 稿件，选择目标会议。评审前可以免费预览匹配的论文和匿名化后的文本。评审开始后，可以跟踪进度，对照查看评分和 PDF 报告。

[![P-Accept 本地可视化工作台中文界面，左侧展示校准后的强烈推荐录用结论卡、概率标尺与多维诊断，右侧同步预览中文评审报告 PDF。](figures/v42_gui_preview_zh.png)](examples/example_report_ICLR2025_Oral_zh.pdf)

### 直接交给 AI 助手

```bash
p-accept install-skill --agent codex
```

如果使用其他助手，把 `codex` 换成 `claude`、`gemini`、`cursor` 或 `all`。在稿件所在目录打开助手，试试下面这句话。

> 用 P-Accept 帮我评估 `draft.pdf` 投稿 ICLR 2027 的录用概率，生成一份中文 PDF 报告，告诉我优先改哪一点最有帮助。

未指定文件时，助手会打开工作台。关闭网页后，你仍能在对话中收到评审结论、修改建议和 PDF 路径。

### 命令行

```bash
p-accept evaluate --candidate ./draft.pdf --venue ICLR --year 2027 --lang zh --out ./report.pdf
```

运行 `p-accept wizard` 可以逐步配置评审。需要英文报告时，去掉 `--lang zh`。

## 投稿前检查

`evaluate` 会先在本地检查目标会议的投稿要求。通过后自动继续。如有明显风险，程序会在**检索论文和调用模型之前**暂停。查看[单页警告](examples/example_report_ACL2027_Desk_warning.pdf)后，可以修改稿件，也可以选择“忽略警告并继续”（终端输入 `yes`）。报告会保留警告，评分不受影响。

<details>
<summary>只检查投稿格式或论文插图，无需调用模型</summary>

```bash
p-accept desk-check --venue ACL --year 2027 --paper-type short --candidate draft.pdf --out checks.json
p-accept desk-check --venue ICML --year 2027 --candidate draft.pdf --out check.pdf
```

ACL 默认检查长文。短文请加 `--paper-type short`，其他赛道可用 `--paper-type other`。[投稿检查指南](docs/submission-checks.md)包含模板、参考文献、页数规则、示例和脚本暂停后的恢复方法。

```bash
p-accept figures --candidate ./draft.pdf --lang zh --html
```

`figures` 检查图中文字的大小、对比度、分辨率、配色和字体。可选的 `--review` 会调用视觉模型并消耗 Token。插图检查不影响录用概率。

</details>

## 你会拿到什么？

评审结果包含 PDF、Markdown 和 JSON。可以对照六个维度的排名，决定优先修改哪一点。

Kinetix 在创新性上排第 2，实验排名则接近第 5。[评审速览](figures/v41_overview_zh.svg)指出，模型在熟悉的任务上表现不错，但面对结构不同的新任务，还能做得一样好吗？

[![Kinetix 的 v3.0 中文评审报告首页，估计录用概率为 91.3%，含各维度排名。](figures/report_pdf_preview_zh.png)](examples/example_report_ICLR2025_Oral_zh.pdf)

*Kinetix · ICLR 2025 · v3.0 报告示例*　[查看完整中文 PDF](examples/example_report_ICLR2025_Oral_zh.pdf) · [英文 PDF](examples/example_report_ICLR2025_Oral.pdf)

| v3.0 报告示例 | 目标会议 | 估计录用概率 | 评估结论 |
|---|---|---:|---|
| [Kinetix · 中文 PDF](examples/example_report_ICLR2025_Oral_zh.pdf) | ICLR | 91.3% | Strong Accept |
| [Context Language Models · PDF](examples/example_report_CLM_ICLR2027.pdf) | ICLR | 86.9% | Strong Accept |
| [RPU · PDF](examples/example_report_RPU_vs_ISCA2025.pdf) | ISCA | 17.7% | Borderline Reject |

## 如何选择 Token 模式？

**默认使用 Save。** 三种模式都会评估创新性、研究方法、实验、表达清晰度、可能导致拒稿的关键问题和整体贡献。

| 模式 | 参评论文数（不含你的稿件） | 评估方式 |
|---|---:|---|
| **Save**（`save`） | 10 | 六个维度各排一次 |
| **Standard**（`standard`） | 10 | 六个维度各排三次 |
| **Min**（`min`） | 6 | 与 Save 的评估方式相同，减少参评论文数量 |

初稿想先看个大概，可以让助手使用 **Min**。投稿前想做更完整的检查，可以加上 `--token-mode standard`。实际消耗取决于论文长度、模型和缓存命中情况。表现较好的稿件还可能进入第二轮，与获奖论文或口头报告论文比较。加上 `--no-oral` 可以跳过第二轮。

## 工作原理

[![将稿件与十篇论文一同匿名化，打乱顺序，分别评估价值和证据，再给出录用概率与修改建议。](figures/v41_workflow_zh.svg)](prompts/README.md)

1. **寻找可比的论文。** [检索 ICLR 2026 和 2027 论文](docs/peer-search.md)时，系统根据标题和摘要比较研究问题、方法和实验条件。理论与实证方法明显不匹配时会降权，兼具两类贡献的论文仍可参与比较。
2. **匿名盲评。** 程序去除身份线索，检查是否有遗漏，再打乱论文顺序。评审期间，模型只能依据提供的材料判断，不能联网检索。
3. **分别判断价值和证据。** 如果结论成立，这项工作能让我们做到或理解哪些过去做不到、想不明白的事？证明、实验和对比能在多大程度上支撑结论？模型对论文进行排名，再回到稿件中核查疑点。
4. **估算录用概率。** 程序结合排名、历史评审数据和目标会议录用率给出估计值，报告中也会提供不确定性区间。

评估**清晰度**时，P-Accept 根据模型为每篇匿名论文生成的技术摘要，比较论文对论点、假设和方法的表述是否准确。这个排名与读者对原文的评价有多一致，目前还缺乏充分证据。

**ICML 2027 和 ACL 2027 默认与 ICLR 2027 录用论文比较。** 如需同一会议的参照论文，可改选 ICML 2026 或 ACL 2025。ICLR 2027 投稿默认与 ICLR 2026 比较。更换参照论文集不会改变目标会议的投稿要求和录用率。

<details>
<summary>预览匹配结果、更换参照论文集或使用本地论文</summary>

```bash
p-accept search-peers --candidate ./draft.pdf --venue ICML --year 2027
p-accept evaluate --candidate ./draft.pdf --venue ICML --year 2027 --ref-venue ICML --out ./review.pdf
p-accept evaluate --candidate ./draft.pdf --venue ACL --year 2027 --ref-venue ACL --out ./review.pdf
```

在工作台选择「使用其他预设参考池」，或在命令行指定 `--ref-venue <会议> --ref-year <年份>`。运行 `p-accept presets` 查看可选的会议及年份。使用本地 PDF 时，指定 `--refs-dir PATH`，将口头报告或获奖论文放在 `PATH/oral/`。如使用本地 ICLR 2027 论文，请加上 `--ref-venue ICLR --ref-year 2027`。

[ICLR 2027 目录](DATA_SOURCES.md#iclr-2027) 收录了 10,876 篇已确认录用的论文。其中 39 篇获得全体审稿人满分（4/4），在官方名单公布前，暂用作第二阶段的**最佳论文及口头报告参照组**。可用 `p-accept search-peers --candidate ./draft.pdf --venue ICLR --ref-year 2027 --oral-only` 在本地预览。

体系结构论文可用 `--venue MICRO`。自定义会议时，请提供已录用论文的 PDF 和历史录用率。

```bash
p-accept evaluate --candidate ./draft.pdf --refs-dir ./accepted_papers \
  --venue MyConference --year 2027 --accept-rate 0.25 --lang zh --out ./report.pdf
```

</details>

## 结果有多可靠？

![ICLR 2027 各组平均预测录用概率为撤稿 19.4%、初审拒稿 39.6%、拒稿 27.3%、普通录用 39.4%、口头报告代理组 49.6%。在同一批 55 篇论文上，P-Accept 的 AUC 为 0.71，GPT 直接打分为 0.68。下排为 v4.1 模型排名一致性和体系结构获奖预测。](figures/v43_benchmarks_zh.svg)

在同一批 **55 篇 ICLR 2027 论文**上，P-Accept 的 **AUC 为 0.71**，GPT 直接打分为 **0.68**。两者都使用 GPT-6.3 Astra Medium。样本量较小，目前还无法确定哪种方法更好。

<details>
<summary>样本和指标如何计算？</summary>

- 左图在 55 篇经过评审的论文之外，另列 9 篇撤稿和 3 篇初审拒稿。分组依据是会议记录的投稿状态。P-Accept 的本地初审检查不影响分数。
- 右图比较 33 篇录用和 22 篇拒稿。其中 11 篇全体评审均给满分的录用论文作为口头报告代理组。人类评审的两个区间来自基于 170 份评审的两种评分模拟。
- GPT 直接阅读每篇匿名稿件，一次给出录用概率。P-Accept 将每篇稿件与 10 篇 ICLR 2027 录用论文比较。AUC 相差 +0.026，按组对论文做配对自助重采样得到的 95% 区间为 −0.10 至 +0.15。

[分数与计算方法](results/v43/iclr2027-comparison/)

</details>

建议用报告确定修改的优先级。结果会受到模型和参照论文的影响。在[另一项使用 ICLR 2026 参照论文的测试](docs/iclr-2027-evaluation.md)中，模型对新增稿件的排序接近随机。

[论文检索测试](docs/peer-search.md)

<details>
<summary>早期版本（v4.2、v4.1）与实验结果</summary>

- **v4.2** 推出[本地工作台](#本地工作台)，支持预览参照论文、查看实时进度和分屏阅读 PDF。
- **v4.1** 分开评估科学价值与证据强度。[创新性模拟实验](figures/v41_novelty_zh.svg)使用合成评分检验计分规则。[代码](experiments/cv_v41_validation.py) · [数据](results/v41/v41_cv_summary.json)

早期实验 · [基准测试](figures/v41_benchmarks_zh.svg) · [ICLR 2025 结果](figures/v41_outcomes_zh.svg) · [模型间一致性](figures/v41_agreement_zh.svg) · [历史实验结果](RESULTS.md) · [数学原理](PROOF.md)

</details>

## 你的领域如何判断创新性？

新的硬件设计能否让过去超出功耗预算的任务跑起来？一份更短的证明，是否去掉了大家一直以为必不可少的假设？

欢迎一起改进[创新性评估提示词](prompts/v41_stage_b_value_system.md)。你可以[提交公开 Issue](https://github.com/mikutyan4/P-Accept/issues/new)，写明研究领域，给出公开或虚构的例子，再告诉我们审稿人应该多问哪一个问题。如果能提供一对理应得到不同评价的例子，就更有帮助了。

## 你的论文能骗过 P-Accept 吗？

AI 生成的论文想法平平，却拿到了高分？一个真正有新意的工作反而被低估了？无论谁写了这篇论文，我们都想知道系统在哪里判断错了。

**请勿在公开 Issue 或 PR 中上传私密材料。** 请勿提交你以审稿人身份收到的保密稿件。

**[上传 PDF 或留言](https://docs.google.com/forms/d/e/1FAIpQLSdqP-5tZoQCueEXCd4qZYNE1FvcNoQRaAaaH6etKGUVtW-NAA/viewform?usp=header)**

表单只有两项，均可选。一份 PDF（最多 100 MB），以及一段说明误判原因的留言。Google 表单要求登录。上传时会记录账号姓名、邮箱和头像。请只分享有权提供的材料。

仅项目负责人可查看反馈，材料只用于改进 P-Accept，90 天内删除。我们不会公开稿件或身份信息。使用外部 AI 或公开匿名结论前，我们会另行征得同意。如需提前删除，请在同一表单中留言告知文件名和提交日期。

## 参与贡献

欢迎补充会议数据、适配新模型、设计可复现的测试，或帮助减少 Token 消耗。详见[贡献指南](CONTRIBUTING.md)、[评审提示词](prompts/README.md)和[数据来源](DATA_SOURCES.md)。

本项目采用 [MIT 许可证](LICENSE)。

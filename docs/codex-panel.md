# P-Accept 桌面插件与独立网页

[English guide](#desktop-and-web-guide) · [校准方法与局限](astra-calibration.md)

两个界面调用同一套评审引擎，使用同一份本地历史记录。保留原有 `p-accept evaluate` 命令。当前为开发预览，尚未在 OpenAI 官方目录上架。

## 选择一种安装方式

**Windows x64 发行包**。解压到路径较短、长期保留的可写文件夹。双击 `Install-P-Accept.cmd` 注册本地 Codex 插件，或双击 `Start-P-Accept.cmd` 启动独立网页。首次启动时，随包提供的 uv 会按需下载 Python 3.12，校验并安装依赖。首次安装需要联网。不要直接在压缩包内运行。

**便携包**。macOS 或 Linux 需要先安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，再运行 `sh Install-P-Accept.sh` 或 `sh Start-P-Accept.sh`。需要图形桌面和 Tk 才能使用原生文件选择器。生成中文报告时建议安装思源黑体或 Noto Sans CJK SC。

网络受限时，可提前准备适合目标系统的 Python 3.12，并将依赖的 wheel 文件放到解压目录下的 `packages/wheels/`。如果这个目录存在，安装器只使用本地依赖并检查锁定的哈希。离线安装不影响实际评审对模型服务和参考文献检索的联网需求。

**源码安装**。在安装 Python 3.10 或更新版本的电脑上，从源码根目录执行以下命令之一。脚本会准备本地虚拟环境。插件安装和 Codex 模型评审需要可执行的 Codex CLI。

```sh
python scripts/install_codex_plugin.py
python scripts/install_codex_plugin.py --web
```

**GitHub 开发源**。已有 uv、Git 和 Codex CLI 时，可以直接从开发分支安装。此方式会在首次启动时获取固定提交对应的引擎和依赖。请选择一种安装来源，避免同时启用两个同名服务。

```sh
codex plugin marketplace add mikutyan4/P-Accept --ref codex/native-review-panel
codex plugin add p-accept@p-accept-github
```

## 如何打开与刷新

1. 在本机 Codex CLI 用 ChatGPT 登录。安装后新建本地对话，在右侧点 **＋ → P-Accept 论文盲评**。旧版 Demo 只检查连接。
2. 右上角显示 **会话侧栏 · 0.3.0**，并可打开 **历史记录**，就说明新版侧栏已加载。全屏应用与独立网页有各自的标签。打开 Kinetix 示例可以免费检查报告展示。
3. 安装前已打开的标签可能仍显示旧界面。先关掉这个标签再重新添加。如果显示找不到 MCP 服务，保存工作、完全退出并重新启动 Codex，再进入本地对话。面板内的“刷新”只更新登录状态及配置。
4. 已有运行环境时，在原目录重新运行安装脚本可更新本地安装。不要移动已注册的安装目录。若要切换位置，先移除旧的本地注册。

## 评审和复评

1. 选 PDF、目标会议、投稿年份、模型和报告语言。网页还支持拖放单个 PDF，最大 64 MiB。默认使用下一年的 ICLR 和 GPT-6.3 Astra。参考年份为投稿年份减一。面板只列出已配置会议先验的会议。
2. 先看目录覆盖和额度提示。程序附带 33 个会议年份索引，共 52,739 条元数据。需要联网获取相关论文全文，索引数量不保证有足够的同领域可用 PDF。第一阶段需要 10 篇相关录用论文，通过完整性、重复和相关性检查后才评审。
3. 点击 **开始评审** 后可以切换任务或关闭面板。通过 **历史记录** 恢复进度。同一用户的本机库一次允许一个评审任务。停止任务会结束其评审进程。中断超过两分钟未更新时，重新选择相同 PDF 可复用匹配的缓存。已完成或已发送的请求仍可能计入额度。
4. 只有 Accept 和 Strong Accept 才尝试与另外 3 篇经核验的 Oral 或获奖论文双向比较。缺少合格对照时保留第一阶段估计，第二分留空。百分位是相对已录用论文的位置，不能当作成为 Oral 的概率。96 篇 ICLR 2025 数据上的结果有好有坏，调整后概率仅供参考。
5. 从历史记录按顺序勾选 2–4 项，第一项为基准。比较时检查会议、年份、模型、盲评顺序、校准及参考组差异。复评可锁定已有参考论文与设置，仍须通过新稿的相关性检查。已保存的 JSON 可直接重新导出中英文 PDF，保留原评语的语言。

可以在启用插件后对 Codex 说“使用 P-Accept 为这个 PDF 生成一份 ICLR 2027 中文盲评报告”。也可要求“对比这两次评审，说明哪些指标有变化”。自然语言入口与面板共用评审记录。

## Desktop and web guide

Choose one installation route. The local plugin and standalone app share the CLI evaluator and review library. This development preview is distributed outside the official OpenAI directory.

| Route | How to start |
| --- | --- |
| Windows x64 archive | Extract it permanently. Open `Install-P-Accept.cmd` for Codex or `Start-P-Accept.cmd` for the web app. The archive includes uv. |
| Portable archive | Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run `sh Install-P-Accept.sh` or `sh Start-P-Accept.sh`. The launchers provision Python 3.12 and hash-verified dependencies. |
| Source checkout | Use Python 3.10+ with Tk. Run `python scripts/install_codex_plugin.py` or add `--web`. The installer prepares an editable environment in `.venv`. Keep this checkout in place. |
| GitHub marketplace | With uv and Git on PATH, run the two `codex plugin` commands above. The initial launch downloads a pinned engine revision and resolves its dependencies. |
| Existing Python package | Run `p-accept web` or `p-accept-web`. Add `--no-open` to print a private loopback URL without launching a browser. |

Use Codex CLI signed in with ChatGPT. From a new local conversation choose **＋ → P-Accept 论文盲评**. Check for **Side panel · 0.3.0** after switching to English. Reopen old tabs after upgrades. Restart Codex if an older session reports an unknown MCP server. Preview the example to verify the interface without starting a model review.

Choose a PDF, submission year, venue, reviewer and report language. The default is next year's ICLR with GPT-6.3 Astra. The app looks up the preceding year's peers. Only configured venues appear in the menu. The CLI also supports manual libraries and custom venues. See [calibration evidence](astra-calibration.md) for the distinction between merit, accepted-paper percentile and the experimental probability of a committee accepting a paper.

A separate worker can continue while the UI is closed. Reopen **History** to see progress, stop a run or retry an interrupted job with the identical PDF. Only one app job may run per local library. An operating system shutdown can interrupt a worker. After two minutes without a heartbeat, the UI recovers any complete report or offers a retry. Matching cached judgments can be reused. Earlier image-count-only dossier entries are skipped to avoid stale judgments when only a figure changes.

Select two to four completed runs in order. Changes are relative to the first. Settings and reference differences are flagged. **Review a revision with the same peers** verifies the saved PDFs, keeps the original panel order and repeats the usual relevance checks. The first verdict must still qualify for the second panel. Missing second scores have no numerical delta. You can export English or Chinese templates from saved results without running a model. Reviewer comments retain their original language.

## 额度与隐私 / Usage and privacy

- 新评审可能使用订阅额度。标准流程有 35 项模型任务，达到门槛时再增加 6 项。面板分别统计已完成判断、缓存命中和请求尝试。重试会影响消耗，计数无法换算成实际扣费。示例、历史、对比、导出不调用模型。
- 检索可能向学术服务发送主题词。所选模型会收到盲化后的论文内容和页面图像。请仅提交有权处理的材料。插件不读取登录令牌，也不要求另填 API 密钥。
- 原生模式读取所选文件。网页在本机暂存上传内容，成功启动后任务目录保留一份临时副本，任务正常结束时清理。异常退出可能留下临时文件。请保管好网页地址、本地报告、参考全文和缓存。
- The Codex route uses local ChatGPT sign-in. It strips API key overrides and checks sign-in without reading tokens. A standard run involves 35 model tasks plus six if eligible. Cache hits can reduce usage. Attempts include retries and cannot establish billing.
- Reference lookup can send topic terms to scholarly services. The chosen reviewer receives blinded text and masked page images. Use only manuscripts you may process. The web server listens on the loopback interface. Keep its random URL private. Normal completion clears the temporary upload. Abrupt termination may leave files behind.
- Reports, peer PDFs and job records live under `~/P-Accept/reviews`. Reports can contain local paths. Checkpoints in `~/.cache/p-accept` can contain model output. Protect both directories. The native picker reads the original file in place.
- The standalone web app can optionally use an image-capable API model. Set the matching key in the server environment, then run `p-accept web --api-model openai:MODEL`, `gemini:MODEL` or `openrouter:MODEL`. The corresponding variables are `OPENAI_API_KEY`, `GEMINI_API_KEY` and `OPENROUTER_API_KEY`. The browser receives only the model name. This route can incur provider charges and does not use the Astra percentile fit.

## Verify and remove

On restricted networks, supply Python 3.12 and place the platform-specific dependency wheels in `packages/wheels/` next to the bundled lock file. The installer uses only that directory when present, with the same hash checks. See [release checks](plugin-release.md) for packaging instructions.

Run `python scripts/check_codex_plugin.py` for an ephemeral [Codex app-server](https://developers.openai.com/codex/app-server/) test. It loads both versioned resources and the example without starting a model turn. Only the desktop can confirm the visible surface. The last visible native app records its version, timestamp, surface and dimensions in `~/.cache/p-accept/last-thread.json` or `last-global.json`. A browser preview creates neither file. The optional `codex_plugin/preview.py` helper expires after 30 inactive minutes.

To remove the local registration, run the commands below. For the GitHub route, replace `p-accept-reviews` with `p-accept-github`. The checkout, local reports and cache remain.

```sh
codex plugin remove p-accept@p-accept-reviews
codex plugin marketplace remove p-accept-reviews
```

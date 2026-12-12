# P-Accept in Codex Desktop

The local plugin adds **P-Accept 论文盲评** to the conversation tab menu and global navigation. Both surfaces use the same UI and installed P-Accept CLI. The existing standalone commands and Agent Skill remain available. This is a development installation from a trusted checkout. It has not been published to a public marketplace.

## Install

Use Python 3.10+ with Tk, a desktop session, and a Codex CLI on PATH signed in with ChatGPT. From the checkout run

```sh
python scripts/install_codex_plugin.py
```

The installer creates or reuses the checkout’s `.venv`, installs P-Accept in editable mode if needed and generates a local marketplace in the ignored `build/codex-market` directory. It registers the local marketplace with Codex and installs the app. Keep the checkout and virtual environment at the same path. Re-run the installer after updating. Use `--stage-only` to build the local files without registering the plugin.

In a new local conversation, select **＋ → P-Accept 论文盲评** on the right. If an older conversation reports an unknown MCP server, start a new local conversation after installation or restart the desktop client after saving your work. The older **P-Accept Demo** only checks connectivity.

## Review a paper

1. **选择论文 PDF** opens a system dialog with a 90-second timeout. Choose a local manuscript. The native picker returns a temporary selection ID and file name to the panel.
2. Pick the venue, target year, model and report language. The default is next year’s ICLR with GPT-6.3 Astra. The reference year is the previous year. GPT-6.2 Sol provides exploratory adjustment without the Astra percentile. Report language changes the report template. Evaluator comments can retain their original language.
3. **开始评审** runs the standard CLI protocol in a separate directory. The app checks `codex login status` for ChatGPT authentication and removes OpenAI API key overrides from the worker environment. Opening the panel or viewing the Kinetix example does not run inference. A full review makes multiple model requests and uses account quota. Availability and limits depend on your account.
4. Keep the panel open. It shows the current stage and elapsed time. **停止评审** stops the local process tree. Completed calls can still count toward usage. If the server exits, an active run can be interrupted. Each running server manages one review at a time.
5. At Accept or Strong Accept, the CLI attempts three additional oral or award comparisons. If unavailable, the report explains the fallback. See [calibration and limitations](astra-calibration.md). Select **打开 PDF 报告** to launch the system reader. Reports are written under `~/P-Accept/reviews` in separate run folders with Markdown and JSON. For manually supplied references, use the [CLI](../README.md) with `--refs-dir`.

### Data handling

The original manuscript stays at its selected location in native mode. Reference retrieval can send topic queries to public scholarly services. Codex receives blinded paper material, including rendered page images. Use only papers you have permission to process. The CLI stores downloaded peers, reports with local paths, and evaluation checkpoints on disk. Protect the review directory and `~/.cache/p-accept` accordingly. The app does not request an API key or read login tokens. Login checks do not verify billing details.

## Verify the integration

Run `python -m pytest tests/test_codex_panel.py` from the project environment. Check `codex mcp get p-accept --json` for the installed transport. Run `python scripts/check_codex_plugin.py` to load both resources and the example in a fresh ephemeral [Codex app-server](https://learn.chatgpt.com/docs/app-server) session. The check does not start a model turn. A successful resource read alone cannot confirm that the desktop displayed the panel.

The two app-only entry tools serve distinct HTML resources following the [OpenAI entrypoint specification](https://github.com/openai/mcp-extensions/blob/main/docs/spec.md). The top-right label identifies the surface.

| Label | Source | Expected evidence |
| --- | --- | --- |
| 会话侧栏 | Native conversation tab | `~/.cache/p-accept/last-thread.json` |
| 全屏应用 | Native global entry | `~/.cache/p-accept/last-global.json` |
| 本机预览 | Temporary browser preview | No native receipt |

The two local receipts store only the last visible dimensions, surface, visibility and timestamp from the Codex MCP client. Check the timestamp when retesting. Host display mode alone can be ambiguous.

To test the browser fallback from the checkout, use `.venv/Scripts/python.exe -I -B -X utf8 codex_plugin/preview.py` on Windows or `.venv/bin/python -I -B -X utf8 codex_plugin/preview.py` on macOS or Linux. Open the printed loopback URL locally and keep it private. It authorizes access to this preview. The preview copies the chosen PDF (up to 64 MiB) into a local temporary directory until replacement or normal server exit. It expires after 30 minutes, extended during a running review. The browser preview has the same live review button as the native app.

## Uninstall

```sh
codex plugin remove p-accept@p-accept-reviews
codex plugin marketplace remove p-accept-reviews
```

This leaves your checkout, reports and evaluation cache in place.

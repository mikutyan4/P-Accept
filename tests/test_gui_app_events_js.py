"""Node ESM regression tests for GUI app.js SSE snapshot, progress/cache, and error handling."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from p_accept.progress import STAGE_IDS


REPO_ROOT = Path(__file__).resolve().parents[1]
JS_DIR = REPO_ROOT / "src" / "p_accept" / "gui" / "static" / "js"
APP_JS = JS_DIR / "app.js"

_BOOT_LINES = (
    "detectInitialModes();",
    "wireEvents();",
    "bootstrapApp();",
)


def _prepare_testable_app_module(tmp_path: Path) -> Path:
    source = APP_JS.read_text(encoding="utf-8")
    rewritten = re.sub(
        r'from "(\./[^"]+)"',
        lambda m: f'from "{(JS_DIR / m.group(1)).resolve().as_uri()}"',
        source,
    )
    lines = rewritten.splitlines()
    for boot in _BOOT_LINES:
        assert boot in lines, f"Expected boot line {boot!r} in app.js"
    lines = [ln for ln in lines if ln.strip() not in _BOOT_LINES]
    lines.append(
        "export { state, formatJobError, computeStagesProgressPct, "
        "applyJobSnapshot, handleJobEvent, renderLive, renderBenchmarksContent, setLang, runPageCheck, runPreflight, confirmDeskWarning, handleStartClick, "
        "buildVerdictCard, renderCalibrationRuler, buildVenueSection, buildEvalRequest, buildCliPreviewString, selectReferencePool, runPeerPreview };"
    )
    lines.append("""
export function mockEvaluationFlow(check, launch) {
  runPreflight = check;
  launchEvaluation = launch;
}
""")
    out = tmp_path / "app_under_test.mjs"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def _run_node_harness(tmp_path: Path, body_js: str) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")

    app_mod = _prepare_testable_app_module(tmp_path)
    api_mod = (JS_DIR / "api.js").resolve().as_uri()
    script = f"""
const nodes = new Map();
class MockClassList {{
  constructor(node) {{ this.node = node; this.set = new Set(); }}
  add(...names) {{ for (const n of names) this.set.add(n); }}
  remove(...names) {{ for (const n of names) this.set.delete(n); }}
  toggle(name, force) {{
    if (force === undefined) {{
      if (this.set.has(name)) {{ this.set.delete(name); return false; }}
      this.set.add(name); return true;
    }}
    if (force) this.set.add(name); else this.set.delete(name);
    return Boolean(force);
  }}
  contains(name) {{ return this.set.has(name); }}
}}
class MockNode {{
  constructor(tag, id = "") {{
    this.tagName = tag;
    this.id = id;
    this.className = "";
    this.classList = new MockClassList(this);
    this.children = [];
    this.attributes = {{}};
    this.style = {{ setProperty() {{}} }};
    this.textContent = "";
    this.disabled = false;
  }}
  appendChild(ch) {{
    this.children.push(ch);
    if (ch?.id) nodes.set(ch.id, ch);
    return ch;
  }}
  append(...list) {{ for (const c of list) this.appendChild(c); }}
  removeChild(ch) {{ this.children = this.children.filter((x) => x !== ch); return ch; }}
  replaceChildren(...list) {{ this.children = list.flat(); }}
  setAttribute(k, v) {{ this.attributes[k] = String(v); if (k === "id") nodes.set(String(v), this); }}
  getAttribute(k) {{ return this.attributes[k] ?? null; }}
  addEventListener(type, action) {{ this["on" + type] = action; }}
  querySelector(sel) {{
    if (sel.startsWith("#")) return nodes.get(sel.slice(1)) || new MockNode("div", sel.slice(1));
    return null;
  }}
  querySelectorAll() {{ return []; }}
}}
function descendants(node) {{
  return [node, ...node.children.flatMap(descendants)];
}}
function nodeText(node) {{
  return descendants(node).map(n => n.textContent).filter(Boolean).join(" ");
}}
function getEl(id) {{
  if (!nodes.has(id)) nodes.set(id, new MockNode("div", id));
  return nodes.get(id);
}}

globalThis.document = {{
  documentElement: new MockNode("html"),
  getElementById: getEl,
  createElement: (tag) => new MockNode(tag),
  createElementNS: (_ns, tag) => new MockNode(tag),
  createDocumentFragment: () => new MockNode("#fragment"),
  createTextNode: (t) => Object.assign(new MockNode("#text"), {{ textContent: String(t) }}),
  querySelectorAll: () => [],
  addEventListener: () => {{}},
}};
globalThis.window = {{
  innerWidth: 1280,
  scrollX: 0,
  scrollY: 0,
  scrollTo() {{}},
  addEventListener() {{}},
  matchMedia: () => ({{ matches: false }}),
}};
globalThis.requestAnimationFrame = (cb) => cb();

const {{ api }} = await import({json.dumps(api_mod)});
const mod = await import({json.dumps(app_mod.as_uri())});
const {{ state, formatJobError, computeStagesProgressPct, applyJobSnapshot, handleJobEvent, renderLive }} = mod;

const flush = () => new Promise((r) => setTimeout(r, 0));
const out = await (async () => {{
{body_js}
}})();
process.stdout.write(JSON.stringify(out));
process.exit(0);
"""
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    return json.loads(proc.stdout)


def test_gui_benchmarks_use_bilingual_readme_figures(tmp_path: Path) -> None:
    result = _run_node_harness(tmp_path, """
return ["en", "zh"].map(lang => {
  mod.setLang(lang);
  const host = document.createElement("div");
  mod.renderBenchmarksContent(host, {headline: [
    {id: "iclr2027_reviewed", n: 55}, {id: "iclr2027_expanded", n: 64},
  ]});
  const [chart, note, guide, history] = host.children;
  return [chart.getAttribute("src"), note.textContent.includes("55") && note.textContent.includes("64"),
          guide.getAttribute("href").split("/").pop(), history.tagName];
});
""")
    assert result == [
        ["/figures/v43_benchmarks.svg", True, "README.md", "details"],
        ["/figures/v43_benchmarks_zh.svg", True, "README_CN.md", "details"],
    ]


def test_page_check_tracks_pool_changes_and_ignores_stale_results(tmp_path: Path) -> None:
    result = _run_node_harness(tmp_path, """
state.candidate = { id: "f_draft", name: "draft.pdf", pages: 5 };
state.uploadedRefPool = { refs_id: "f_pool", pdf_count: 10 };
let finishOld;
const requests = [];
api.pageCheck = async (id, req) => {
  requests.push(req.refs_id);
  if (requests.length === 1) return new Promise(resolve => { finishOld = resolve; });
  return { status: req.refs_id ? "no_limit" : "reject" };
};
const old = mod.runPageCheck();
mod.selectReferencePool("local");
await flush();
finishOld({ status: "reject" });
await old;
const local = state.pageCheckResult.status;
api.preflightCheck = async () => ({ compliant: true, page_check: { status: "reject", limit: 8, will_reject: true } });
await mod.runPreflight();
const limit = state.pageCheckResult.limit;
const tone = getEl("toast").className;
mod.selectReferencePool("preset");
await flush();
return { requests, local, limit, tone, preset: state.pageCheckResult.status };
""")
    assert result == {
        "requests": [None, "f_pool", None], "local": "no_limit", "limit": 8, "tone": "toast error", "preset": "reject",
    }


def test_format_job_error_and_progress_pct_helpers(tmp_path: Path) -> None:
    res = _run_node_harness(
        tmp_path,
        """
return {
  errNull: formatJobError(null),
  errUndef: formatJobError(undefined),
  errEmpty: formatJobError(""),
  errStr: formatJobError("plain failure"),
  errObjMsg: formatJobError({ code: "EVAL_FAILED", message: "boom" }),
  errObjCode: formatJobError({ code: "TIMEOUT" }),
  errObjEmpty: formatJobError({}),
  pctEmpty: computeStagesProgressPct([]),
  pctOne: computeStagesProgressPct([{ id: "preflight", state: "completed" }]),
  pctThree: computeStagesProgressPct([
    { id: "preflight", state: "completed" },
    { id: "peers", state: "completed" },
    { id: "blinding", state: "skipped" },
  ]),
  pctAll: computeStagesProgressPct(STAGES_FROM_BACKEND.map(
    (id, i) => ({ id, state: i % 2 === 0 ? "completed" : "skipped" })
  )),
};
""".replace("STAGES_FROM_BACKEND", json.dumps(STAGE_IDS)),
    )
    assert res["errNull"] == ""
    assert res["errUndef"] == ""
    assert res["errEmpty"] == ""
    assert res["errStr"] == "plain failure"
    assert res["errObjMsg"] == "boom"
    assert res["errObjCode"] == "TIMEOUT"
    assert res["errObjEmpty"] == ""
    assert res["pctEmpty"] == 0
    assert res["pctOne"] == 8.3
    assert res["pctThree"] == 25
    assert res["pctAll"] == 100


def test_snapshot_event_syncs_state_logs_handoff_and_terminal_cleanup(tmp_path: Path) -> None:
    res = _run_node_harness(
        tmp_path,
        """
let closed = 0;
let handoffCalls = 0;
let reportCalls = [];
state.activeJob = { job_id: "j1", state: "running", stages: [], current_stage: "preflight" };
state.jobLogs = ["l1", "l2"];
state.sseUnsub = () => { closed += 1; };
state.elapsedTimer = setInterval(() => {}, 60000);
api.getHandoff = async (id) => { handoffCalls += 1; return { job_id: id, skill_prompt: "run" }; };
api.getReport = async (id) => { reportCalls.push(id); return { report_id: id, payload: null, artifacts: {} }; };

// Shorter logs_tail must not wipe existing logs; awaiting_host fetches handoff when missing
handleJobEvent({
  job_id: "j1",
  state: "awaiting_host",
  stages: [{ id: "preflight", state: "completed" }],
  logs_tail: ["l1"],
  progress_pct: 8.3,
  cache_hits: 2,
}, "snapshot");
await flush();
const afterWait = {
  state: state.activeJob.state,
  logs: state.jobLogs.slice(),
  handoff: state.handoff,
  handoffCalls,
  cacheText: getEl("ribbon-cache").textContent,
  progText: getEl("ribbon-progress").textContent,
};

// Terminal snapshot closes SSE, stops ticker, replaces longer logs, and opens report once
handleJobEvent({
  job_id: "j1",
  state: "succeeded",
  report_id: "rep_42",
  stages: [{ id: "preflight", state: "completed" }],
  logs_tail: ["l1", "l2", "l3"],
  progress_pct: 100,
  cache_hits: 5,
}, "snapshot");
await flush();
const timerAfterTerm = state.elapsedTimer;
handleJobEvent({
  job_id: "j1",
  state: "succeeded",
  report_id: "rep_42",
  stages: [],
  logs_tail: [],
}, "snapshot");
await flush();

return {
  afterWait,
  closed,
  timerStopped: timerAfterTerm === null,
  logsAfterTerm: state.jobLogs,
  reportCalls,
};
""",
    )
    assert res["afterWait"]["state"] == "awaiting_host"
    assert res["afterWait"]["logs"] == ["l1", "l2"]
    assert res["afterWait"]["handoff"] == {"job_id": "j1", "skill_prompt": "run"}
    assert res["afterWait"]["handoffCalls"] == 1
    assert res["afterWait"]["cacheText"] == "2"
    assert res["afterWait"]["progText"] == "8%"
    assert res["closed"] == 1
    assert res["timerStopped"] is True
    assert res["logsAfterTerm"] == ["l1", "l2", "l3"]
    assert res["reportCalls"] == ["rep_42"]


def test_stage_and_cache_events_and_terminal_failure_rendering(tmp_path: Path) -> None:
    res = _run_node_harness(
        tmp_path,
        """
let closed = 0;
state.activeJob = {
  job_id: "j2",
  state: "running",
  current_stage: "peers",
  stages: [{ id: "peers", state: "running", message: "" }],
  progress_pct: 0,
  cache_hits: 0,
  error: null,
};
state.sseUnsub = () => { closed += 1; };

// Completed stage without progress_pct recomputes pct and preserves running current_stage
handleJobEvent({ kind: "stage", stage: "preflight", state: "completed", message: "ok" }, "stage");
const afterStage = {
  current_stage: state.activeJob.current_stage,
  progress_pct: state.activeJob.progress_pct,
};

// Cache-only stage event updates cache_hits + progress_pct without touching stages
handleJobEvent({ kind: "stage", cache_hits: 4, progress_pct: 25 }, "stage");
const afterCache = {
  cache_hits: state.activeJob.cache_hits,
  progress_pct: state.activeJob.progress_pct,
  stageCount: state.activeJob.stages.length,
  cacheText: getEl("ribbon-cache").textContent,
  progText: getEl("ribbon-progress").textContent,
};

// Terminal failure renders immediately before api.getJob settles, and surfaces refresh errors via toast
let rejectRefresh;
api.getJob = () => new Promise((_res, rej) => { rejectRefresh = rej; });
handleJobEvent({ kind: "state", state: "failed", message: "CLI crashed" }, "state");
const immediate = {
  state: state.activeJob.state,
  closed,
  error: state.activeJob.error,
  msgText: getEl("ribbon-msg").textContent,
};
rejectRefresh(new Error("refresh boom"));
await flush();
const afterReject = {
  toastText: getEl("toast").textContent,
  msgText: getEl("ribbon-msg").textContent,
};

// Structured error object in renderLive never prints [object Object]
state.activeJob.error = { code: "PROTOCOL_BLOCKED", message: "Override required" };
renderLive();
const structuredMsg = getEl("ribbon-msg").textContent;

return { afterStage, afterCache, immediate, afterReject, structuredMsg };
""",
    )
    assert res["afterStage"] == {"current_stage": "peers", "progress_pct": 8.3}
    assert res["afterCache"] == {
        "cache_hits": 4,
        "progress_pct": 25,
        "stageCount": 2,
        "cacheText": "4",
        "progText": "25%",
    }
    assert res["immediate"] == {
        "state": "failed",
        "closed": 1,
        "error": {"message": "CLI crashed"},
        "msgText": "CLI crashed",
    }
    assert res["afterReject"] == {
        "toastText": "refresh boom",
        "msgText": "CLI crashed",
    }
    assert res["structuredMsg"] == "Override required"


@pytest.mark.parametrize(("venue", "prior"), [("ICLR", 2026), ("ICML", 2026), ("ACL", 2025), ("NeurIPS", 2025), ("CVPR", 2025)])
def test_2027_gui_reference_pool(tmp_path: Path, venue: str, prior: int) -> None:
    result = _run_node_harness(tmp_path, """
state.form.venue = "TARGET";
state.form.year = "2027";
state.viewerTab = "peers";
state.candidate = {id: "draft", name: "draft.pdf"};
const previews = [];
api.searchPeers = async req => { previews.push([req.ref_venue, req.ref_year, req.refs_id]); return {matches: []}; };
state.presetsData.presets = [
  { venue: "ICML", year: 2026, key: "icml_2026" },
  { venue: "NeurIPS", year: 2025, key: "neurips_2025" },
  { venue: "CVPR", year: 2025, key: "cvpr_2025" },
  { venue: "ACL", year: 2024, key: "acl_2024" },
  { venue: "ACL", year: 2025, key: "acl_2025" },
  { venue: "ICLR", year: 2026, key: "iclr_2026" },
  { venue: "ICLR", year: 2027, key: "iclr_2027" },
];
const read = () => {
  const {venue, year, ref_venue, ref_year, refs_id} = mod.buildEvalRequest();
  return [venue, year, ref_venue, ref_year, refs_id];
};
mod.buildVenueSection();
const quick = getEl("sel-ref-venue");
const initial = read();
await mod.runPeerPreview();
const cli = mod.buildCliPreviewString();
const selected = quick.children.filter(opt => opt.selected).map(opt => opt.value);
const alternate = quick.children.find(opt => !opt.selected);
quick.onchange({target: alternate});
const changed = read();
await mod.runPeerPreview();
quick.onchange({target: {value: "iclr_2027"}});
const restored = read();
mod.selectReferencePool("other_preset", "acl_2024");
const custom = read();
mod.selectReferencePool("local");
state.uploadedRefPool = {refs_id: "local-pool"};
const local = read();
const localCli = mod.buildCliPreviewString();
await mod.runPeerPreview();
mod.selectReferencePool("preset");
state.form.year = "2026";
const older = read();
state.form.year = "2027";
state.form.venue = "ICLR";
return {initial, cli, selected, changed, restored, custom, local, localCli, older, iclr: read(), previews};
""".replace("TARGET", venue))
    assert result["initial"] == result["restored"] == [venue, 2027, "ICLR", 2027, None]
    assert f"--venue {venue} --year 2027 --ref-venue ICLR --ref-year 2027" in result["cli"]
    assert result["selected"] == ["iclr_2027"]
    assert result["previews"] == [["ICLR", 2027, None], [venue, prior, None], [None, None, "local-pool"]]
    assert result["changed"] == [venue, 2027, venue, prior, None]
    assert result["custom"] == [venue, 2027, "ACL", 2024, None]
    assert result["local"] == [venue, 2027, None, None, "local-pool"]
    assert "--refs-dir" in result["localCli"] and "--ref-venue" not in result["localCli"]
    assert result["older"] == [venue, 2026, None, None, None]
    assert result["iclr"] == ["ICLR", 2027, "ICLR", 2027, None]


def test_desk_warning_only_continues_on_explicit_choice(tmp_path: Path) -> None:
    result = _run_node_harness(tmp_path, """
document.body = new MockNode("body");
const choices = ["", "back", "continue", ""];
const labels = [];
let content;
MockNode.prototype.showModal = function() {
  const nodes = descendants(this);
  const link = nodes.find(node => node.tagName === "a" && node.getAttribute("download"));
  content = {
    text: nodeText(this),
    issues: nodes.filter(node => node.tagName === "li").map(nodeText),
    download: link?.getAttribute("download"),
    href: link?.getAttribute("href"),
  };
  const form = nodes.find(node => node.tagName === "form");
  labels.push(descendants(form).filter(node => node.tagName === "button").map(button => button.value));
  this.returnValue = choices.shift();
  this.onclose();
};
MockNode.prototype.remove = function() { document.body.removeChild(this); };
const desk_check = { venue: "ICML", year: 2027, paper_type: "main",
  checks: [
    {status: "risk", missing_section: "Impact Statement", detail: "Missing statement"},
    {status: "review", detail: "Inspect links"},
    {status: "pass", detail: "Correct margins"},
    {status: "risk", layout_issues: ["line numbers", "running header"], detail: "Incorrect layout"},
  ] };
const decisions = [];
while (choices.length) {
  decisions.push(await mod.confirmDeskWarning({page_check: {desk_check}, desk_warning_pdf: "JVBERg=="}));
}
return {decisions, labels, content, remaining: document.body.children.length};
""")
    content = result["content"]
    assert "ICML 2027 · Main track" in " ".join(content["text"].split())
    assert content["issues"] == [
        "We couldn’t find the “Impact Statement” section. Check the heading or add the missing section.",
        "This PDF doesn’t match the ICML review template. Check line numbers and the running header.",
    ]
    assert content["download"].endswith(".pdf")
    assert content["href"].startswith("blob:")
    assert result["labels"] == [["back", "continue"]] * 4
    assert result["decisions"] == [False, False, True, False]
    assert result["remaining"] == 0


def test_start_continues_on_pass_and_binds_consent_to_one_request(tmp_path: Path) -> None:
    result = _run_node_harness(tmp_path, """
document.body = new MockNode("body");
const calls = [];
const choices = ["back", "continue", ""];
MockNode.prototype.showModal = function() {
  const reasons = this.querySelector("#desk-reasons");
  calls.push([reasons.className.split(" ").includes("desk-risk"), nodeText(reasons)]);
  this.returnValue = choices.shift();
  this.onclose();
};
MockNode.prototype.remove = function() { document.body.removeChild(this); };
const pass = {page_check: {desk_check: {counts: {pass: 10}}}};
const warning = {page_check: {desk_check: {venue: "ACL", year: 2027, paper_type: "long",
  checks: [{status: "risk", detail: "Missing Limitations"}]}}, desk_warning_pdf: "JVBERg=="};
const screens = [pass, warning, warning, warning, pass, {page_check:{will_reject:true}}];
mod.mockEvaluationFlow(async () => screens.shift(), async req => calls.push(["start", !!req.ignore_desk_warning]));
while (screens.length) await mod.handleStartClick();
return calls;
""")
    risk = [True, "Missing Limitations"]
    assert result == [["start", False], risk, risk, ["start", True], risk, ["start", False]]


def test_default_pool_in_gui_matches_backend_across_fields(tmp_path: Path) -> None:
    from p_accept.presets import list_presets, reference_pool_choice

    targets = sorted({p["venue"] for p in list_presets()})
    result = _run_node_harness(tmp_path, """
state.form.year = "2027";
return TARGETS.map(venue => {
  state.form.venue = venue;
  const req = mod.buildEvalRequest();
  return [req.ref_venue || venue, req.ref_year];
});
""".replace("TARGETS", json.dumps(targets)))
    assert result == [list(reference_pool_choice(v, 2027, None, None)) for v in targets]


def test_verdict_shows_points_and_separate_probability(tmp_path: Path) -> None:
    result = _run_node_harness(tmp_path, """
const cal = {p_accept: .45, p_single_shot: .4, ci_low: .35, ci_high: .55, venue_accept_rate: .3};
const legacy = mod.renderCalibrationRuler(new MockNode("div"), cal).metrics;
cal.competitiveness = {score: 56, ci_low: 38, ci_high: 70, venue_cutoffs: {accept: 87, strong_accept: 98}};
const {metrics, svg} = mod.renderCalibrationRuler(new MockNode("div"), cal);
return {legacy, metrics, text: nodeText(mod.buildVerdictCard({calibration: cal})), ruler: nodeText(svg)};
""")
    assert result["legacy"]["pAccept"] == .45
    assert result["legacy"]["pSingleShot"] == .4
    assert result["metrics"]["pAccept"] == .56
    assert result["metrics"]["pSingleShot"] is None
    assert result["metrics"]["ciLow"] == .38 and result["metrics"]["ciHigh"] == .7
    assert result["metrics"]["cutoffs"][-2:] == [.87, .98]
    assert "56.0%" not in result["ruler"] and "56.0" in result["ruler"]
    assert "Competitiveness / 100" in result["text"] and "45.0%" in result["text"]

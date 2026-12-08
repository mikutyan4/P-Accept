#!/usr/bin/env bash
# One-command P-Accept v2.5 skill helper script
# Usage: ./run_p_accept.sh <candidate.pdf> <refs_dir> <venue> [year] [model_spec] [out_report.md]

set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 <candidate_path> <refs_dir> <venue> [year] [model_spec] [out_report.md]" >&2
  exit 1
fi

CANDIDATE="$1"
REFS_DIR="$2"
VENUE="$3"
YEAR="${4:-}"
MODEL="${5:-codex:gpt-6.2-sol}"
OUT_REPORT="${6:-p_accept_report.md}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"

if [[ -x "${REPO_ROOT}/.venv/bin/p-accept" ]]; then
  P_ACCEPT_BIN="${REPO_ROOT}/.venv/bin/p-accept"
else
  P_ACCEPT_BIN="p-accept"
fi

EXTRA_ARGS=()
if [[ -n "${YEAR}" ]]; then
  EXTRA_ARGS+=(--year "${YEAR}")
fi

exec "${P_ACCEPT_BIN}" evaluate \
  --candidate "${CANDIDATE}" \
  --refs-dir "${REFS_DIR}" \
  --venue "${VENUE}" \
  "${EXTRA_ARGS[@]}" \
  --k 10 \
  --permutations 3 \
  --model "${MODEL}" \
  --checkpoint "${REPO_ROOT}/results/raw_evals/skill_eval_cache.jsonl" \
  --out "${OUT_REPORT}"

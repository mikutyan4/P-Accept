# Third-Party Notices

## P-Accept
- **License:** MIT License (`Copyright (c) 2026 P-Accept Contributors`)
- **Role:** Frozen offline peer-anchored evaluation, preset catalog, and `v4_1` / `v4_1p` gating dependency.
- **Boundary:** Consumed one-way (`cbe -> p_accept`) with zero modifications to `src/p_accept/*`, `prompts/*`, or calibration weights.

## ARIS — Auto-Research-In-Sleep (Optional External Dependency)
- **Upstream:** https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep
- **License:** MIT License (`Copyright (c) 2026 wanshuiyin`)
- **Role:** Optional downstream execution and factual-audit skill suite invoked strictly via unmodified external checkout pinned by `aris.lock.json` (40-hex commit SHA + SHA-256 hashes).
- **Zero Vendoring / Zero Forking:** ARIS source code, prompts, and `tools/*.py` scripts are NOT bundled, vendored, or modified by `p-accept-cbe`.
- **Integration Scope:** Default v1 allowlist is restricted to six atomic skills (`experiment-bridge`, `result-to-claim`, `paper-claim-audit`, `citation-audit`, `integrity-forensics`, `paper-compile`). This integration does not imply upstream endorsement.
- **Transitive Dependency Note:** `integrity-forensics` references `Anti-Autoresearch`, which must be audited and pinned independently in `aris.lock.json` before live execution.

## Standalone Optional Writing Skills (Non-ARIS)
- `bestpaper-writing` and `anti-defensive-writing` are independent user-installed skills outside the ARIS tree. They are NOT attributed to ARIS, NOT bundled with `p-accept-cbe`, and NOT mounted automatically inside CBE workers.

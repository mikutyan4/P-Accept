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

## External Cache Acquisition (Zero Vendoring)
- **Cache Location:** Optional external checkouts are fetched out-of-tree under `~/.cache/cbe/external/` (XDG cache root; never vendored into this repository).
- **Pinned MIT Commits (`cbe/configs/aris.lock.json`):**
  - ARIS (`Auto-claude-code-research-in-sleep`): `cc50a8d9471dc39dbda1c6487ffcb65deeda3e96`
  - Anti-Autoresearch (`Anti-Autoresearch`): `b47af6f983b38347b6d2110379e266400597cf66`
- **License Retention:** Each cached checkout retains its unmodified upstream `LICENSE` file, verified by SHA-256 against `aris.lock.json` prior to staging or execution.

## Standalone Optional Skills (Non-ARIS, Zero Vendoring)
- **`scientific-visualization`** (v1.2, MIT License, `K-Dense Inc.`, Scientific Agent Skills): Optional procedural visualization guidance read strictly inside the Supervisor process when installed locally; never bundled, vendored, attributed to ARIS, or mounted into workers. Citation: `Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents. arXiv:2609.00065. https://doi.org/10.48550/arXiv.2609.00065`.
- **`bestpaper-writing`** and **`anti-defensive-writing`**: Independent user-installed non-ARIS writing skills. They are NOT attributed to ARIS, NOT bundled or vendored with `p-accept-cbe`, and NOT mounted automatically inside CBE workers.

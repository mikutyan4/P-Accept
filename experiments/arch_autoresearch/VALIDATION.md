# Phase 3a · Held-out validation

Does a revision selected on one set of accepted papers also improve against
a different set? The `split`, `compare` and `compare --plan` commands use only
local files. Generating a new private report runs the standard evaluator and
may use model credits.

## 1. Split the peers before revising

From the repository root, use an [editable install](../../CONTRIBUTING.md).
For each topic, start with at least 20 verified same-field, prior-year accepted
PDFs. Exclude every version of the candidate. Keep the source directory fixed.

```bash
python -m experiments.arch_autoresearch.validation split \
  scratch/isca/peers scratch/isca/pools --seed 42
```

The [splitter](pools.py) samples 10 papers per group with a fixed seed after
deduplicating by content and available catalog identities. It creates
`development/` and `heldout/` under a **new** destination, with local symlinks
and matching entries from `peer_provenance.json`. It needs symlink support.
The standard evaluator still handles eligibility, relevance and PDF audits.

Use only development peers for revision feedback. Keep any Stage 2 peers
separate across groups as well. Decide the revision budget and stopping rule
before looking at held-out results.

## 2. Select a revision

Keep the study manifest and reports in a private, ignored directory. Use an
opaque ID per manuscript. List the original first and all completed revisions
in order. Paths are relative to the manifest. A minimal `scratch/study.json`
for one manuscript looks like this.

```json
{
  "m01": [
    {"development": "m01/dev-1.json", "heldout": "m01/test-1.json"},
    {"development": "m01/dev-2.json", "heldout": "m01/test-2.json"},
    {"development": "m01/dev-3.json", "heldout": "m01/test-3.json"}
  ]
}
```

For each development version, run the [private report writer](private_report.py)
with the usual `p-accept evaluate` options and an explicit JSON output path.

```bash
python -m experiments.arch_autoresearch.private_report \
  --candidate draft-v1.pdf --refs-dir scratch/isca/pools/development \
  --venue ISCA --year 2027 --model host --out scratch/m01/dev-1.json
```

The writer evaluates a byte-for-byte copy under a stable filename and adds
`candidate_sha256` to the private JSON only after success. For a pending host
evaluation (exit 3), complete the isolated tasks and repeat the same command.
Keep that candidate unchanged across retries. A session summary alone lacks
the individual peer hashes needed to detect partial overlap.

```bash
python -m experiments.arch_autoresearch.validation compare scratch/study.json --plan
```

Planning reads only development reports, including older reports without a
candidate digest. The highest Stage 1 `p_accept` among
**revisions** wins, with ties going to the latest. Iteration 1 is always the
baseline, so a manuscript whose revisions all regressed stays in the study.
Save the plan and freeze the development inputs before testing.

## 3. Compare the frozen pair

Run the same writer with `--refs-dir scratch/isca/pools/heldout` and the
corresponding `test-*.json` paths for iteration 1 and the selected iteration
only. Other `heldout` paths may be omitted. Never choose a different revision
after seeing its held-out score.

```bash
python -m experiments.arch_autoresearch.validation compare scratch/study.json
```

For each selected iteration, both reports must contain the same full
`candidate_sha256` (64 hex digits over the original PDF or Markdown bytes).
Renaming a file is fine. Editing or re-encoding it changes its identity.
Regenerate reports missing this field from the frozen manuscripts. The analyzer
never guesses identity from a title, filename or the current file at a saved path.
The [Python interface](validation.py) accepts report-producing callbacks via
`compare_revisions(revisions, development, heldout)` with the same field.

The analyzer also checks standard blind and offline receipts,
fixed Stage 1 peers within each group, comparable evaluation settings and
disjoint identities across groups. The overlap check includes scored Stage 2
peers from every development revision. Renamed copies are detected by hash.
Detecting a re-encoded copy depends on the available titles and source identifiers.

Each delta is the selected revision minus the original. A delta of 0.03 means
three percentage points. `p_accept` measures calibrated probability and
`overall` measures blind Stage 1 percentile. Each manuscript contributes one
paired change per metric, regardless of revision count. The summary reports
means, medians, signs and a 95% percentile bootstrap interval for each mean
(2,000 manuscript resamples, seed 42). A single manuscript has no interval.
Small or dependent samples warrant caution. These comparisons alone cannot
establish that the feedback caused the change.

Only case IDs, iteration numbers and numeric summaries are printed. Keep
source files and reports private. Real manuscript evaluations belong to the
separate Phase 3b study.

Run the [offline tests](../../tests/test_arch_validation.py) with
`pytest -q tests/test_arch_validation.py`.

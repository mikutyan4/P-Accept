# Architecture autoresearch

Track one manuscript across blind evaluations at ISCA, MICRO, HPCA, ASPLOS, DAC,
ICCAD, DATE or ASP-DAC using the [existing venue priors](../../configs/venues.yaml).
Each run evaluates a revision you supply and suggests
experiments for the next one. You decide what to test and revise.

## Run a session

From the repository root, use an [editable installation](../../CONTRIBUTING.md).
Prepare a fixed local pool of 10 same-field papers accepted in the previous year.
Put disjoint top-tier peers in the pool's `oral/` subdirectory or pass
`--oral-refs-dir`. Keep both pools and the evaluator fixed across revisions.

```bash
python -m experiments.arch_autoresearch init scratch/isca.json \
  --venue ISCA --year 2027 --topic "Memory scheduling"

python -m experiments.arch_autoresearch run scratch/isca.json \
  --candidate draft-v1.pdf --refs-dir refs_ISCA_2026 --model auto \
  --hypothesis "The scheduler improves throughput under contention" \
  --revision-summary "Initial evaluation"

python -m experiments.arch_autoresearch run scratch/isca.json \
  --candidate draft-v2.pdf --refs-dir refs_ISCA_2026 --model auto \
  --hypothesis "The gains persist at equal memory bandwidth" \
  --revision-summary "Matched bandwidth across all baselines"
```

Run the second revision only if the first summary has a null `stop_reason`.
To use an existing Phase 1 session, skip `init` and pass its JSON file to `run`.
The [session policy](schema.py) stops at the target probability, the iteration
limit or a plateau. Set `--target-p-accept`, `--max-iterations`, `--patience`
and `--min-delta` at initialization to change the defaults (0.65, 5, 2 and 0.02).

## Interpret the output

- `p_accept`, `delta` and `best_iteration` use the calibrated Stage 1 probability.
  The first delta is null. `positioning_tier` is the pipeline's final verdict.
  Check `sanity_status` before interpreting small changes.
- `stage2_score` is the separate Accepted Score. It is null when Stage 2 was
  below threshold, unavailable or failed. See `stage2_status` for the reason.
- `weakest_aspect` is the lowest Stage 1 percentile excluding overall merit.
  [Diagnostics](diagnostics.py) match English terms in serious veto reasons and
  ranked gaps to workload coverage, simulator validity, hardware cost or baseline
  fairness. Without a match, the weakest dimension supplies the suggestion.
  Each suggestion pairs a hypothesis with a test. These are heuristics.

## Evaluation and privacy

The [runner](runner.py) invokes the standard [evaluation CLI](../../src/p_accept/cli.py)
with local peers, its usual protocol guards, offline evaluator and SHA-256 cache.
A stable temporary manuscript name keeps revision names out of the ranking seed.
The topic, hypothesis, revision notes and previous scores stay outside the evaluator.

The session stores user-supplied metadata, scores, status fields, diagnostic keys
and a fingerprint of the actual Stage 1 peers and evaluation settings. The runner
rejects a changed fingerprint before appending. Earlier Phase 1 records remain
readable but have no fingerprint for comparison. Keep manuscript text and raw
reviews out of the metadata fields. Temporary manuscript and report files are
removed after each attempt.

A blocked or pending evaluation leaves the session unchanged. For exit code 3,
complete the isolated host tasks at the printed path, submit the responses with
`p-accept submit-subagent-results`, then repeat the same `run` command. The core
cache and host task bundles live under `~/.cache/p-accept/`, outside the session.

Phase 3 will test whether gains persist against held-out peers.
Run the [offline tests](../../tests/test_arch_autoresearch.py) with
`pytest -q tests/test_arch_autoresearch.py`.

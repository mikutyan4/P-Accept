# Clarity replay

Run this research script separately from acceptance estimation. The replay reuses v4.1 Stage A records and reruns only the clarity comparison. It never updates a production score, report, prompt or checkpoint.

| Arm | Evidence | Criterion |
| --- | --- | --- |
| A | Saved clarity view | Current clarity and reproducibility |
| B | Same view plus the complete blinded abstract and introduction | Same as A |
| C | Same input as B | Motivation, contribution, logical links, wording and method intuition |

C adapts five questions from the [CCFA writing rubric](https://github.com/mikubaka88/CCFA-Skills/blob/main/ccf-paper-reviewer/references/writing-review/writing-review-rubric.md) into one comparative order. Each arm receives identical paper IDs and presentation order within each permutation. Reproducibility evidence remains in the matched input so only the ranking instruction changes from B to C. The experiment leaves methodology untouched.

## Reproduce

Use a private directory outside the checkout for inputs and results. Install the project dependencies and the optional tokenizer with `python -m pip install tiktoken`. Cache the o200k_base vocabulary before going offline. Run from the repository root.

Create a JSON array with the candidate first, then the original peers in reference-pool order. Each row needs these fields.

- `paper_key` is the local ID from the saved run.
- `pdf` is the PDF path relative to the manifest, or an absolute path.
- `sha256` is the expected PDF digest from that run.
- `dossier` is the complete v4_1 Stage A object from the matching checkpoint row.

To compare a collection without saved dossiers, omit that field on **every** row. This selects a separate opening-only test. X uses the existing writing criteria observable in the opening. Y uses the five questions. These rankings cannot substitute for a matched A/B/C replay.

```sh
PYTHONPATH=src python experiments/clarity_ablation.py /private/manifest.json /private/results
```

By default the script extracts and audits the sections, counts tokens and reads any matching checkpoints. Inspect the section boundaries before evaluation. PDF extraction is heuristic and can include diagram labels or lose reading order. The extractor supports numbered sections and fails on missing detected boundaries. A missing boundary needs manual inspection of the source.

Append `--execute` only for papers authorized for the Codex cloud evaluator. The CLI runs with tools disabled. The default is three permutations with seed 42. Set `--permutations 1` for one pass. The output contains local paper keys and should stay private.

Use the mean of each manuscript's positions within a pool, with 1 as best. Compare prompt token differences within each permutation. Counts cover rendered system and user text plus the visible answer separately. They exclude images, CLI overhead, reasoning, retries and cache discounts. Treat disagreement across permutations as uncertainty. A ranking change by itself provides no evidence of agreement with human reviewers.

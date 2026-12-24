# Reading and scale pilot

Run this offline on an existing cohort of English PDFs. It extracts descriptive measures for a private audit and never calls an evaluator or changes a P-Accept result. Use the same peer files as the original review. Keep the JSON outside Git because it includes verbatim excerpts, file hashes and optional study records.

```sh
umask 077
python experiments/reader_scale_pilot.py --candidate draft.pdf --refs-dir refs --out /tmp/reading-pilot.json
```

## Reading measurements

The pilot expects separate Abstract and 1 Introduction headings on the first page, in PDF text order. Inspect the extracted longest passages and sentence lengths. A missing section is reported as unavailable. Peer denominators can differ. The program rejects byte-identical duplicates.

* The abstract and first three complete introduction sentences are measured separately. The opening is a fixed comparison window. It cannot stand for the whole introduction or the paper.
* Counts use alphabetic tokens, including hyphenated words. Additional measures drop isolated letters to reduce the influence of notation. The simple sentence splitter protects several common abbreviations and omits parenthetical year citations, numeric bracket citations and URLs. It can still split prose incorrectly or discard math. Numbers include decimals, identifiers and subscripts. Percentage signs provide a separate check.
* Selected symbol counts cover `= ≤ ≥ ≡ ∂ ± → ×`. The smaller subset covers `= ≤ ≥ ≡ ∂`. They depend on PDF encoding.
* For pages 1–10 the parser looks for a consecutive series of parenthesized numbers starting at 1 in the rightmost 23% of the page with right edges within two PDF points. It retains the longest sequence. It can miss unnumbered displays, multi-column or section-based numbering, or pick up unrelated labels. Zero means no sequence detected. Check the page list before interpreting it.

## Experimental scale

An optional `--inventory private.json` joins manually coded records by PDF SHA-256. Each record needs a scope and an evidence list. The script checks whether each supplied span occurs on its specified one-based page after whitespace and Unicode normalization. It does not interpret tables or verify the authors' results. Missing records remain null. Example of a fictional entry follows.

```json
{
  "<sha256>": {
    "scope": "Training a forecasting model",
    "model": "2M parameters",
    "work": "20,000 windows",
    "evidence": [{"page": 4, "text": "2M parameters on 20,000 windows"}]
  }
}
```

Separate proposed models from baselines and frozen backbones. Record the unit of training data and the axis varied within the study. Compare like quantities only. A depth sweep, a model-size sweep and a data sweep test different hypotheses.

These are screening observations. To validate against readers, freeze the parser and recruit independent readers familiar with the subject. Randomize anonymous excerpts, ask readers to identify the mechanism and its limits, and record time, accuracy and where rereading occurred. Use separate papers for setting thresholds and evaluating them. Check false alerts on clear but math-heavy papers before proposing any release.

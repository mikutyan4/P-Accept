"""Offline paired screen on real PDF layouts with controlled submission endings.

Use only local PDFs. Preserve the first two pages in a temporary directory, then
append an artificial ending with or without one required section. Labels apply
only to the disclosure rule. The short extracts cannot pass the full length and
layout checks. Record all risks in a separate column.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path
import tempfile

import pymupdf

from p_accept.desk import inspect_submission


def compare_layouts(folder: Path, output: Path) -> Counter:
    files = sorted(folder.glob("*.pdf"))
    if not files:
        raise ValueError("No PDFs found")
    counts = Counter()
    with tempfile.TemporaryDirectory() as td, output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["layout", "venue", "disclosure", "expected_ai", "actual_ai", "risks", "outcome"])
        for i, source in enumerate(files, 1):
            venue = "ICLR" if i % 2 else "ICML"
            heading = "AI use statement" if venue == "ICLR" else "AI Disclosure Statement"
            with pymupdf.open(source) as original:
                for present in (True, False):
                    path = Path(td) / f"{i}-{present}.pdf"
                    with pymupdf.open() as doc:
                        doc.insert_pdf(original, from_page=0, to_page=1)
                        page = doc.new_page(width=612, height=792)
                        text = "Conclusion\nOur conclusions are limited to the evaluation above.\n"
                        if venue == "ICML":
                            text += "Impact Statement\nThe evaluation could overlook less common failure cases.\n"
                        if present:
                            text += heading + "\nLanguage tools assisted with proofreading the test fixture.\n"
                        text += "References\n[1] Example citation for this controlled test."
                        page.insert_text((80, 105), text, fontsize=11)
                        doc.save(path)
                    desk = inspect_submission(path, venue, 2027)
                    risks = [c["rule"] for c in desk["checks"] if c["status"] == "risk"]
                    expected = "clear" if present else "risk"
                    actual = "risk" if "ai" in risks else "clear"
                    label = ("FP" if present else "TP") if "ai" in risks else ("TN" if present else "FN")
                    if desk["counts"].get("blocked"):
                        actual = label = "blocked"
                    counts[label] += 1
                    writer.writerow([i, venue, "present" if present else "absent", expected, actual,
                                     " ".join(risks), label])
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(compare_layouts(args.source, args.out))

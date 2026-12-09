"""Build the full-length P-Accept Technical Report PDF (`docs/P_Accept_Technical_Report.pdf`).

Uses `experiments.paper_content.build_full_iclr_html` with full-width vector SVG figures
from `figures/paper/` and renders via headless Chrome into a publication-grade PDF.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.paper_content import build_full_iclr_html
PAPER_FIG_DIR = ROOT / "figures" / "paper"
OUT_PDF = ROOT / "docs" / "P_Accept_Technical_Report.pdf"


def main() -> None:
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    html = build_full_iclr_html(PAPER_FIG_DIR)
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "technical_report.html"
        hp.write_text(html, encoding="utf-8")
        subprocess.run(
            [
                "google-chrome",
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--no-pdf-header-footer",
                f"--print-to-pdf={OUT_PDF}",
                hp.as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    print(f"Generated Technical Report PDF -> {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

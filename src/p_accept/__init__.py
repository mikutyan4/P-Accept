"""P-Accept: Calibrated paper acceptance verification via blind peer-anchored ranking."""

from pathlib import Path

__version__ = "0.3.0"

# Wheels bundle the same offline tables and examples as an editable checkout.
_package = Path(__file__).resolve().parent
RESOURCE_ROOT = _package / "resources"
if not RESOURCE_ROOT.is_dir():
    RESOURCE_ROOT = _package.parents[1]

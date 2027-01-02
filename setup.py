"""Build hook that ships the repository data trees inside the wheel.

Project metadata lives in pyproject.toml; this file only customises
``build_py`` so a non-editable install (wheel, ``pip install git+...``)
contains the configs, preset catalogs and Agent Skill that the code reads at
runtime.  They are copied into ``p_accept/_bundled/`` preserving their
repository-relative layout, where ``p_accept.resources.bundled_path`` finds
them.  Editable installs keep reading the checkout directly.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

# Repository-relative trees the installed package needs at runtime.
BUNDLED_TREES = (
    Path("configs"),
    Path("data") / "presets",
    Path("prompts"),
    Path(".agents") / "skills" / "p-accept",
)


class BuildPyWithBundledData(build_py):
    def run(self) -> None:
        super().run()
        root = Path(__file__).resolve().parent
        bundled_root = Path(self.build_lib) / "p_accept" / "_bundled"
        # The workbench displays the same two SVGs as the bilingual README.
        (bundled_root / "figures").mkdir(parents=True, exist_ok=True)
        for name in ("v43_benchmarks.svg", "v43_benchmarks_zh.svg"):
            shutil.copy2(root / "figures" / name, bundled_root / "figures" / name)
        for tree in BUNDLED_TREES:
            source = root / tree
            if not source.is_dir():
                raise FileNotFoundError(f"bundled data tree missing from checkout: {tree}")
            shutil.copytree(
                source,
                bundled_root / tree,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )


setup(cmdclass={"build_py": BuildPyWithBundledData})

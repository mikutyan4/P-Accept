"""Keep one canonical copy of the offline catalog and calibration tables in Git."""
from pathlib import Path
from setuptools import setup
from setuptools.command.build_py import build_py


class BuildWithResources(build_py):
    def run(self):
        super().run()
        if self.editable_mode:
            return
        root = Path(__file__).resolve().parent
        destination = Path(self.build_lib) / "p_accept/resources"
        for pattern in (
            "configs/*.yaml", "configs/*.json", "data/presets/manifest.json", "data/presets/*.json.gz",
            "examples/example_report_astra_Kinetix.json", "examples/example_report_astra_Kinetix.pdf",
            ".agents/skills/p-accept/SKILL.md", ".agents/skills/p-accept/references/*",
            ".agents/skills/p-accept/scripts/*.sh",
        ):
            for path in root.glob(pattern):
                if path.is_file():
                    target = destination / path.relative_to(root)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    self.copy_file(str(path), str(target))


setup(cmdclass={"build_py": BuildWithResources})

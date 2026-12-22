"""Read-only Supervisor-side resolver for optional standalone non-ARIS skills."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

_DEFAULT_EXCERPT_CHARS = 2400
_DEFAULT_SKILL_ROOTS: tuple[Path, ...] = (Path("~/.agents/skills"),)


@dataclass(frozen=True)
class LoadedSkillExcerpt:
    """Digest-bound excerpt read from an optional local non-ARIS SKILL.md."""

    skill_name: str
    sha256: str
    excerpt: str


def _read_verified_skill_file(root: Path, skill_name: str, max_chars: int) -> LoadedSkillExcerpt | None:
    if not skill_name or "/" in skill_name or "\\" in skill_name or ".." in skill_name:
        return None
    expanded_root = root.expanduser()
    if expanded_root.is_symlink() or not expanded_root.is_dir():
        return None
    skill_dir = expanded_root / skill_name
    if skill_dir.is_symlink() or not skill_dir.is_dir():
        return None
    skill_md = skill_dir / "SKILL.md"
    if skill_md.is_symlink() or not skill_md.is_file():
        return None
    resolved_root = expanded_root.resolve()
    resolved_md = skill_md.resolve()
    if not resolved_md.is_relative_to(resolved_root):
        return None
    raw_bytes = resolved_md.read_bytes()
    text = raw_bytes.decode("utf-8")
    digest = hashlib.sha256(raw_bytes).hexdigest()
    return LoadedSkillExcerpt(skill_name=skill_name, sha256=digest, excerpt=text[:max_chars].strip())


def load_optional_skill_excerpt(
    skill_name: str,
    *,
    skill_roots: Sequence[Path] | None = None,
    sealed_run: bool = False,
    max_chars: int = _DEFAULT_EXCERPT_CHARS,
) -> LoadedSkillExcerpt | None:
    """Resolve one optional local non-ARIS SKILL.md in the Supervisor process only."""
    if sealed_run:
        return None
    roots = tuple(skill_roots) if skill_roots is not None else _DEFAULT_SKILL_ROOTS
    for root in roots:
        loaded = _read_verified_skill_file(root, skill_name, max_chars)
        if loaded is not None:
            return loaded
    return None

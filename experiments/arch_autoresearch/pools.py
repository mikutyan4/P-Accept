"""Split a curated same-field peer pool without copying the papers."""

from __future__ import annotations

import hashlib
import random
import tempfile
from pathlib import Path

from p_accept.presets import (
    paper_identity_keys,
    read_peer_provenance,
    write_peer_provenance,
)
from p_accept.protocol import STANDARD_MIN_K


def peer_keys(digest: str, metadata: dict) -> set[tuple[str, str]]:
    """Use the same title, DOI and URL normalization as the preset catalog."""
    if metadata.get("source_url"):
        metadata = {**metadata, "download_url": metadata["source_url"]}
    keys = paper_identity_keys(metadata)
    keys.add(("sha256", digest))
    return keys


def _unique_papers(source: Path, provenance: dict) -> list[Path]:
    # Prefer a catalogued copy over a renamed duplicate with no provenance.
    by_hash = {}
    for path in sorted(source.glob("*.pdf"), key=lambda p: (p.name not in provenance, p.name)):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        by_hash.setdefault(digest, path)
    seen = set()
    papers = []
    for digest, path in sorted(by_hash.items()):
        keys = peer_keys(digest, provenance.get(path.name, {}))
        if not seen.intersection(keys):
            papers.append(path)
        seen.update(keys)
    return papers


def split_pool(source: Path, destination: Path, *, seed: int = 42) -> None:
    """Stage two reproducible, disjoint local folders for standard evaluations."""
    provenance = read_peer_provenance(source)
    papers = _unique_papers(source, provenance)
    count = 2 * STANDARD_MIN_K
    if len(papers) < count:
        raise ValueError(f"Need {count} distinct source papers, found {len(papers)}")
    if destination.exists():
        raise FileExistsError(f"Pool directory already exists: {destination}")

    chosen = random.Random(seed).sample(papers, count)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        for i, name in enumerate(("development", "heldout")):
            folder = Path(tmp) / name
            folder.mkdir()
            subset = chosen[i::2]
            for paper in subset:
                (folder / paper.name).symlink_to(paper.resolve())
            if provenance:
                write_peer_provenance(
                    folder, {p.name: provenance[p.name] for p in subset if p.name in provenance}
                )
        Path(tmp).rename(destination)

"""Reference and benchmark dataset fetchers/loaders for P-Accept."""

from p_accept.fetchers.datasets import (
    fetch_arxiv_references,
    fetch_openalex_references,
    fetch_venue_references,
    load_arch_venue_papers,
    load_iclr_2026_records,
    load_iclr_merged_records,
    load_local_pdf_dir,
    select_reference_pool,
)

__all__ = [
    "load_iclr_2026_records",
    "load_iclr_merged_records",
    "load_arch_venue_papers",
    "load_local_pdf_dir",
    "fetch_arxiv_references",
    "fetch_openalex_references",
    "fetch_venue_references",
    "select_reference_pool",
]

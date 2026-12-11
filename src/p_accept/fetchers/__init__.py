"""Reference and benchmark dataset fetchers/loaders for P-Accept."""

from p_accept.fetchers.datasets import (
    extract_candidate_topic_query,
    fetch_arxiv_references,
    fetch_open_access_peers,
    fetch_openalex_references,
    fetch_venue_references,
    load_arch_venue_papers,
    load_iclr_2026_records,
    load_iclr_merged_records,
    load_local_pdf_dir,
    select_reference_pool,
    suggest_same_field_papers,
)

__all__ = [
    "extract_candidate_topic_query",
    "load_iclr_2026_records",
    "load_iclr_merged_records",
    "load_arch_venue_papers",
    "load_local_pdf_dir",
    "fetch_arxiv_references",
    "fetch_open_access_peers",
    "fetch_openalex_references",
    "fetch_venue_references",
    "select_reference_pool",
    "suggest_same_field_papers",
]

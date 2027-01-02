"""Lock-serialized PyMuPDF inspection, bounded PNG LRU rendering, and page-limit checks."""

from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
import threading
from typing import Any

import pymupdf

from p_accept.blind import blind_pdf_file
from p_accept.cli import resolve_evaluation_page_limit
from p_accept.desk import inspect_submission
from p_accept.desk_warning import warning_pdf
from p_accept.gui.contracts import GuiError

MIN_WIDTH = 240
MAX_WIDTH = 1600
MAX_PIXELS = 4_200_000


def main_body_page_count(path: Path) -> int:
    """Reuse the CLI's geometry-aware count across registration, previews and launch."""
    stat = path.stat()
    return _cached_body_count(path, (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


@lru_cache(maxsize=32)
def _cached_body_count(path: Path, version: tuple[int, ...]) -> int:
    # Cache only the count, never the manuscript text or the pool's mutable page limit.
    return int(blind_pdf_file(path).metadata["main_body_pages"])


class PdfService:
    """Thread-safe PDF inspector and bounded LRU page renderer."""

    def __init__(self, max_pages: int = 12, max_bytes: int = 32 * 1024 * 1024) -> None:
        self._max_pages = max(1, int(max_pages))
        self._max_bytes = max(1024 * 1024, int(max_bytes))
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple[str, int, int, int, int], bytes] = OrderedDict()
        self._cache_bytes = 0

    def inspect(self, path: Path) -> dict[str, Any]:
        """Inspect a PDF file and return page counts, title, and page-1 geometry."""
        pdf_path = _validate_pdf_path(path)
        with self._lock:
            try:
                with pymupdf.open(str(pdf_path)) as doc:
                    page_count = len(doc)
                    meta = doc.metadata or {}
                    title = str(meta.get("title") or "").strip()
                    width_pt, height_pt = 0.0, 0.0
                    if page_count > 0:
                        rect = doc[0].rect
                        width_pt, height_pt = round(float(rect.width), 2), round(float(rect.height), 2)
                main_body = main_body_page_count(pdf_path)
            except (RuntimeError, ValueError, OSError) as exc:
                raise GuiError(422, "PDF_INVALID", f"Unable to extract manuscript text from {pdf_path.name}.") from exc
        return {
            "pages": page_count,
            "main_body_pages": int(main_body),
            "title": title,
            "width_pt": width_pt,
            "height_pt": height_pt,
        }

    def render_page_png(self, path: Path, page_num: int, *, width: int = 960) -> bytes:
        """Render a 1-based PDF page as PNG bytes using a bounded LRU cache."""
        pdf_path = _validate_pdf_path(path)
        try:
            page_idx = int(page_num) - 1
        except (TypeError, ValueError) as exc:
            raise GuiError(400, "INVALID_PAGE", f"Invalid page number: {page_num!r}", field="page") from exc
        clamped_w = max(MIN_WIDTH, min(MAX_WIDTH, int(width)))
        stat = pdf_path.stat()
        key = (str(pdf_path.resolve()), stat.st_mtime_ns, stat.st_size, page_idx, clamped_w)

        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached
            png = self._render_unlocked(pdf_path, page_idx, clamped_w)
            self._store_unlocked(key, png)
            return png

    def page_check(
        self,
        path: Path,
        *,
        venue: str,
        year: int | None = None,
        main_page_limit: int | None = None,
        refs_dir: Path | None = None,
        ref_venue: str | None = None,
        paper_type: str = "main",
    ) -> dict[str, Any]:
        """Use the same review profile as the CLI. Page limits are upper bounds."""
        budget = resolve_evaluation_page_limit(
            venue, year, main_page_limit=main_page_limit, refs_dir=refs_dir, ref_venue=ref_venue,
        ) if paper_type == "main" else None
        with self._lock:
            desk = inspect_submission(path, venue, year, paper_type=paper_type, page_limit=budget)
        if path.suffix.lower() != ".pdf":
            return dict(total_pages=None, main_body_pages=None, limit=desk["page_limit"], desk_check=desk,
                        will_reject=False, status="warn" if desk["counts"].get("risk") else "not_applicable",
                        message="Verify the rendered PDF separately.")
        total, main_body, limit = desk.get("total_pages"), desk["main_pages"], desk["page_limit"]
        excess = main_body and limit and main_body > limit
        warnings = any(desk["counts"].get(k) for k in ("risk", "review", "blocked"))
        msg = f"Local desk check ({desk['paper_type']}) - {desk['counts']}"
        risks = [item["detail"] for item in desk["checks"] if item["status"] == "risk"]
        if desk["counts"].get("blocked"):
            msg = "Cannot read this PDF. Repair or unlock the file before evaluating."
        elif risks:
            msg = "Desk rejection warning. " + risks[0]
        elif desk["profile"] == "general":
            msg = next(c["detail"] for c in desk["checks"] if c["rule"] == "length")
        if excess:
            msg = f"Estimated main text ({main_body} pages) exceeds the {limit}-page budget. {msg}"
        return {
            "total_pages": total, "main_body_pages": main_body or total, "limit": limit,
            "will_reject": bool(desk["counts"].get("blocked")),
            "status": "warn" if warnings else ("ok" if limit else "no_limit"),
            "message": msg, "desk_check": desk,
        }

    def desk_warning_pdf(self, desk: dict[str, Any]) -> bytes:
        with self._lock:
            return warning_pdf(desk)

    def _render_unlocked(self, pdf_path: Path, page_idx: int, width: int) -> bytes:
        try:
            with pymupdf.open(str(pdf_path)) as doc:
                if page_idx < 0 or page_idx >= len(doc):
                    raise GuiError(
                        404,
                        "PAGE_OUT_OF_RANGE",
                        f"Page {page_idx + 1} is out of range (1..{len(doc)}).",
                        field="page",
                    )
                page = doc[page_idx]
                rect = page.rect
                scale = width / max(float(rect.width), 1.0)
                est_pixels = (rect.width * scale) * (rect.height * scale)
                if est_pixels > MAX_PIXELS:
                    scale *= (MAX_PIXELS / est_pixels) ** 0.5
                pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
                return pix.tobytes("png")
        except GuiError:
            raise
        except (RuntimeError, ValueError, OSError) as exc:
            raise GuiError(422, "PDF_RENDER_FAILED", f"Failed to render page {page_idx + 1}: {exc}") from exc

    def _store_unlocked(self, key: tuple[str, int, int, int, int], data: bytes) -> None:
        if len(data) > self._max_bytes:
            return
        self._cache[key] = data
        self._cache_bytes += len(data)
        self._cache.move_to_end(key)
        while len(self._cache) > self._max_pages or self._cache_bytes > self._max_bytes:
            _, evicted = self._cache.popitem(last=False)
            self._cache_bytes -= len(evicted)


def _validate_pdf_path(path: Path) -> Path:
    if not path.exists() or not path.is_file():
        raise GuiError(404, "FILE_NOT_FOUND", f"PDF not found: {path.name}")
    if path.suffix.lower() != ".pdf":
        raise GuiError(415, "NOT_A_PDF", f"Expected a PDF file, got {path.suffix or 'unknown'}.")
    return path

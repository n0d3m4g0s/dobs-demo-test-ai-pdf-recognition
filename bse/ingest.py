"""L1: Ingest and OCR cascade.

extract_text_layer  — PyMuPDF, primary path.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
from collections.abc import Callable
from pathlib import Path

import pymupdf

from bse.schemas import Document, Page, WordBBox

logger = logging.getLogger(__name__)

# Max in-flight OCR calls. Z.ai layout_parsing rate-limits aggressively on
# the free/community tier (frequent 429s plus a hard cap that surfaces as
# APIReachLimitError after the SDK exhausts its internal retries). Default
# of 2 keeps us under that ceiling while staying ~3x faster than serial.
# Tunable via env on paid plans.
_OCR_CONCURRENCY = int(os.environ.get("BSE_OCR_MAX_CONCURRENCY", "2"))


def extract_text_layer(pdf_path: Path | str) -> list[Page]:
    """Extract text + word bboxes per page via PyMuPDF.

    Returns a list of Page objects with source="text_layer" and
    confidence=1.0. Pages with no extractable text return empty words and
    empty text — the caller decides whether to fall back to OCR.
    """
    pdf_path = Path(pdf_path)
    doc = pymupdf.open(str(pdf_path))
    pages: list[Page] = []
    try:
        for i, page in enumerate(doc, start=1):
            words_raw = page.get_text("words")  # list of (x0, y0, x1, y1, text, ...)
            words: list[WordBBox] = []
            text_parts: list[str] = []
            for w in words_raw:
                x0, y0, x1, y1, text, *_ = w
                words.append(WordBBox(
                    text=text,
                    page=i,
                    x=float(x0),
                    y=float(y0),
                    w=float(x1 - x0),
                    h=float(y1 - y0),
                ))
                text_parts.append(text)
            pages.append(Page(
                number=i,
                text=" ".join(text_parts),
                words=words,
                source="text_layer",
                confidence=1.0,
            ))
    finally:
        doc.close()
    return pages


def reading_order_entropy(words: list[WordBBox]) -> float:
    """Fraction of y-coordinate back-jumps between consecutive words.

    A page where PyMuPDF returns words in proper reading order has a low
    score (close to 0). A multi-column layout where columns are interleaved
    produces many back-jumps and a high score.
    """
    if len(words) < 2:
        return 0.0
    back_jumps = 0
    for prev, curr in zip(words, words[1:]):
        if curr.y < prev.y:
            back_jumps += 1
    return back_jumps / (len(words) - 1)


OCRFn = Callable[[Path, int], tuple[str, list[WordBBox]]]
VisionFn = Callable[[Path, int], tuple[str, list[WordBBox]]]


def _text_layer_is_good(page: Page) -> bool:
    """Decide whether to keep the text-layer extraction for this page.

    Thresholds calibrated on real US bank statements:
    - len(words) >= 30: pages with fewer are usually blank, image-only, or
      pure-header pages that we'd rather route through OCR.
    - entropy < 0.3: multi-column or fragmented PDFs where MuPDF interleaves
      columns produce many y-back-jumps and score above this.
    """
    return len(page.words) >= 30 and reading_order_entropy(page.words) < 0.3


def ingest_document(
    pdf_path: Path | str,
    ocr_fn: OCRFn | None = None,
    vision_fn: VisionFn | None = None,
    cache_dir: Path | None = None,
) -> Document:
    """Run the L1 cascade on a PDF, producing a unified IR.

    Pages whose text layer is good are kept synchronously (PyMuPDF is fast
    enough to stay on the calling thread). Pages that need OCR / vision
    fallback are dispatched in parallel through asyncio + Semaphore — on
    a 99-page scan this turns a 15-minute serial walk into a ~3-minute
    parallel run while staying within Z.ai's per-tier concurrency limit.

    Results are cached on disk by md5 when ``cache_dir`` is provided.
    Per-page caching also lives in ``cache_dir/pages/<md5>/<page>.json`` so
    a mid-run crash doesn't force re-OCRing pages that already succeeded.
    """
    pdf_path = Path(pdf_path)
    md5 = hashlib.md5(pdf_path.read_bytes()).hexdigest()
    cache_file: Path | None = None
    page_cache_dir: Path | None = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"{md5}.json"
        if cache_file.exists():
            return Document.model_validate_json(cache_file.read_text())
        page_cache_dir = cache_dir / "pages" / md5
        page_cache_dir.mkdir(parents=True, exist_ok=True)
    text_pages = extract_text_layer(pdf_path)

    def _load_page_cache(page_number: int) -> Page | None:
        if page_cache_dir is None:
            return None
        f = page_cache_dir / f"{page_number}.json"
        if not f.exists():
            return None
        return Page.model_validate_json(f.read_text())

    def _save_page_cache(page: Page) -> None:
        if page_cache_dir is None:
            return
        f = page_cache_dir / f"{page.number}.json"
        f.write_text(page.model_dump_json())

    # First pass: reuse any cached OCR pages on disk; recompute the
    # needs-OCR list excluding the cached ones.
    result: list[Page] = list(text_pages)
    cached_pages = 0
    pages_needing_ocr: list[int] = []
    for i, p in enumerate(text_pages):
        if _text_layer_is_good(p):
            continue
        cached = _load_page_cache(p.number)
        if cached is not None:
            result[i] = cached
            cached_pages += 1
        else:
            pages_needing_ocr.append(i)
    logger.info(
        "ingest_document: %d pages total, %d cached, %d need OCR fallback",
        len(text_pages), cached_pages, len(pages_needing_ocr),
    )

    if pages_needing_ocr and (ocr_fn is not None or vision_fn is not None):
        async def _ocr_one(idx: int) -> Page:
            page = text_pages[idx]
            if ocr_fn is not None:
                try:
                    text, words = await asyncio.to_thread(
                        ocr_fn, pdf_path, page.number
                    )
                except Exception as e:
                    logger.error(
                        "ocr_fn failed on page %d: %s: %s — keeping text-layer page",
                        page.number, type(e).__name__, str(e)[:200],
                    )
                    text, words = "", []
                if text.strip():
                    new_page = Page(
                        number=page.number, text=text, words=words,
                        source="ocr", confidence=0.85,
                    )
                    _save_page_cache(new_page)
                    return new_page
            if vision_fn is not None:
                try:
                    text, words = await asyncio.to_thread(
                        vision_fn, pdf_path, page.number
                    )
                except Exception as e:
                    logger.error(
                        "vision_fn failed on page %d: %s: %s — keeping text-layer page",
                        page.number, type(e).__name__, str(e)[:200],
                    )
                    return page
                new_page = Page(
                    number=page.number, text=text, words=words,
                    source="vision", confidence=0.70,
                )
                _save_page_cache(new_page)
                return new_page
            return page

        async def _run() -> list[tuple[int, Page]]:
            sem = asyncio.Semaphore(_OCR_CONCURRENCY)

            async def _guarded(i: int) -> tuple[int, Page]:
                async with sem:
                    return (i, await _ocr_one(i))
            return await asyncio.gather(*(_guarded(i) for i in pages_needing_ocr))

        # If an event loop is already running (e.g. called from async code),
        # asyncio.run would raise. The orchestrator calls ingest_document
        # synchronously inside the agent's async run(), so we need a fresh
        # loop on a background thread to avoid the conflict.
        try:
            asyncio.get_running_loop()
            in_loop = True
        except RuntimeError:
            in_loop = False
        if in_loop:
            import threading
            holder: dict = {}

            def _bg():
                try:
                    holder["out"] = asyncio.run(_run())
                except Exception as e:
                    holder["err"] = e
            t = threading.Thread(target=_bg)
            t.start()
            t.join()
            if "err" in holder:
                logger.error(
                    "ingest_document: OCR thread crashed (%s); keeping text-layer pages",
                    holder["err"],
                )
                ocr_results = []
            else:
                ocr_results = holder["out"]
        else:
            try:
                ocr_results = asyncio.run(_run())
            except Exception as e:
                logger.error(
                    "ingest_document: OCR run crashed (%s); keeping text-layer pages",
                    e,
                )
                ocr_results = []

        for idx, page in ocr_results:
            result[idx] = page

    doc = Document(pages=result, md5=md5)
    if cache_file is not None:
        cache_file.write_text(doc.model_dump_json())
    return doc

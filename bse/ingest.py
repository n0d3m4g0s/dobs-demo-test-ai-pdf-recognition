"""L1: Ingest and OCR cascade.

extract_text_layer  — PyMuPDF, primary path.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

import pymupdf

from bse.schemas import Document, Page, WordBBox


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

    For each page:
      1. Try PyMuPDF text layer; accept if >=30 words and entropy < 0.3.
      2. Else call ocr_fn(pdf, page); accept if non-empty.
      3. Else call vision_fn(pdf, page) as last resort.

    Results are cached on disk by md5 when ``cache_dir`` is provided.
    """
    pdf_path = Path(pdf_path)
    md5 = hashlib.md5(pdf_path.read_bytes()).hexdigest()
    cache_file: Path | None = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"{md5}.json"
        if cache_file.exists():
            return Document.model_validate_json(cache_file.read_text())
    text_pages = extract_text_layer(pdf_path)
    result: list[Page] = []
    for page in text_pages:
        if _text_layer_is_good(page):
            result.append(page)
            continue
        if ocr_fn is not None:
            text, words = ocr_fn(pdf_path, page.number)
            if text.strip():
                result.append(Page(
                    number=page.number, text=text, words=words,
                    source="ocr", confidence=0.85,
                ))
                continue
        if vision_fn is not None:
            text, words = vision_fn(pdf_path, page.number)
            result.append(Page(
                number=page.number, text=text, words=words,
                source="vision", confidence=0.70,
            ))
            continue
        # No fallback wired and text layer is bad: keep the empty page.
        result.append(page)
        continue
    doc = Document(pages=result, md5=md5)
    if cache_file is not None:
        cache_file.write_text(doc.model_dump_json())
    return doc

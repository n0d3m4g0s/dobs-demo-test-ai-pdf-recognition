"""L1: Ingest and OCR cascade.

extract_text_layer  — PyMuPDF, primary path.
"""
from __future__ import annotations

from pathlib import Path

import pymupdf

from bse.schemas import Page, WordBBox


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

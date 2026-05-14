from pathlib import Path

from bse.ingest import extract_text_layer
from bse.schemas import Page


def test_text_layer_extracts_words_and_bboxes(text_pdf_path: Path):
    pages = extract_text_layer(text_pdf_path)
    assert len(pages) == 2
    assert isinstance(pages[0], Page)
    assert pages[0].source == "text_layer"
    assert any("Beginning" in w.text for w in pages[0].words)
    # Sanity: bboxes are non-zero.
    assert all(w.w > 0 and w.h > 0 for w in pages[0].words)


def test_text_layer_returns_empty_pages_for_blank_pdf(empty_pdf_path: Path):
    pages = extract_text_layer(empty_pdf_path)
    assert len(pages) == 1
    assert pages[0].words == []
    assert pages[0].text == ""

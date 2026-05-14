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


from bse.ingest import reading_order_entropy
from bse.schemas import WordBBox


def _w(text: str, y: float) -> WordBBox:
    return WordBBox(text=text, page=1, x=0.0, y=y, w=10.0, h=2.0)


def test_entropy_zero_for_monotonic_words():
    words = [_w("a", 0), _w("b", 10), _w("c", 20), _w("d", 30)]
    assert reading_order_entropy(words) == 0.0


def test_entropy_high_for_shuffled_words():
    words = [_w("a", 0), _w("b", 30), _w("c", 10), _w("d", 40), _w("e", 5)]
    # 2 back-jumps (b->c and d->e) out of 4 transitions = 0.5
    assert reading_order_entropy(words) == 0.5


def test_entropy_empty_words_returns_zero():
    assert reading_order_entropy([]) == 0.0

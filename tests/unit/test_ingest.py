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


import hashlib

from bse.ingest import ingest_document
from bse.schemas import Document


def test_ingest_uses_text_layer_when_quality_is_good(text_pdf_path: Path):
    doc = ingest_document(text_pdf_path, ocr_fn=None, vision_fn=None)
    assert isinstance(doc, Document)
    assert all(p.source == "text_layer" for p in doc.pages)
    assert doc.md5 == hashlib.md5(text_pdf_path.read_bytes()).hexdigest()


def test_ingest_falls_back_to_ocr_when_text_layer_empty(empty_pdf_path: Path):
    calls: list[int] = []

    def fake_ocr(pdf_path: Path, page_number: int) -> tuple[str, list]:
        calls.append(page_number)
        return ("OCR-derived text", [])

    doc = ingest_document(empty_pdf_path, ocr_fn=fake_ocr, vision_fn=None)
    assert calls == [1]
    assert doc.pages[0].source == "ocr"
    assert doc.pages[0].text == "OCR-derived text"


def test_ingest_falls_back_to_vision_when_ocr_returns_empty(empty_pdf_path: Path):
    def empty_ocr(pdf_path: Path, page_number: int) -> tuple[str, list]:
        return ("", [])

    vision_calls: list[int] = []

    def fake_vision(pdf_path: Path, page_number: int) -> tuple[str, list]:
        vision_calls.append(page_number)
        return ("vision text", [])

    doc = ingest_document(empty_pdf_path, ocr_fn=empty_ocr, vision_fn=fake_vision)
    assert vision_calls == [1]
    assert doc.pages[0].source == "vision"


def test_ingest_uses_cache_on_second_call(text_pdf_path: Path, tmp_path: Path):
    cache_dir = tmp_path / "cache"
    doc1 = ingest_document(text_pdf_path, ocr_fn=None, vision_fn=None,
                           cache_dir=cache_dir)
    # Mutate the underlying file? No — we just want a second call to be a hit.
    doc2 = ingest_document(text_pdf_path, ocr_fn=None, vision_fn=None,
                           cache_dir=cache_dir)
    assert doc1.model_dump() == doc2.model_dump()
    # Cache file should exist.
    assert (cache_dir / f"{doc1.md5}.json").exists()

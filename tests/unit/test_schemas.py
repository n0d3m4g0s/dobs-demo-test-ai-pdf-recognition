from bse.schemas import Document, Page, WordBBox


def test_page_round_trip():
    p = Page(
        number=1,
        text="hello world",
        words=[WordBBox(text="hello", page=1, x=0.0, y=0.0, w=10.0, h=2.0)],
        source="text_layer",
        confidence=1.0,
    )
    assert p.model_dump()["source"] == "text_layer"


def test_document_holds_pages():
    p = Page(number=1, text="", words=[], source="ocr", confidence=0.8)
    d = Document(pages=[p], md5="abc")
    assert d.md5 == "abc"
    assert d.pages[0].number == 1

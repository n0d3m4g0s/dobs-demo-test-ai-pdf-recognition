from bse.segment import (
    find_beginning_balance, find_ending_balance, find_account_last4, find_page_marker,
)


def test_find_beginning_balance_matches_ixonia():
    m = find_beginning_balance("Beginning Balance as of 04/01/2025 $597,068.70")
    assert m == "04/01/2025"


def test_find_ending_balance_case_insensitive():
    m = find_ending_balance("ending balance as of 04/30/2025")
    assert m == "04/30/2025"


def test_find_account_last4_handles_masking():
    assert find_account_last4("Account Number: XXXXXX4664") == "4664"
    assert find_account_last4("Account Number 4664") == "4664"
    assert find_account_last4("no number here") is None


def test_find_page_marker_returns_index_when_present():
    assert find_page_marker("Page 1 of 9") == (1, 9)
    assert find_page_marker("Page 7") == (7, None)
    assert find_page_marker("no page") is None


from datetime import date

from bse.schemas import Page
from bse.segment import PageAnchors, scan_page


def _page(num: int, text: str) -> Page:
    return Page(number=num, text=text, words=[], source="text_layer", confidence=1.0)


def test_scan_page_finds_full_anchors():
    p = _page(1, "Beginning Balance as of 04/01/2025\nAccount Number XXXXXX4664\nPage 1 of 9")
    a = scan_page(p)
    assert a.beginning_balance_date == date(2025, 4, 1)
    assert a.account_last4 == "4664"
    assert a.page_index == 1
    assert a.is_first_page is True


def test_scan_page_partial():
    p = _page(3, "Apr 03 PAYMENT 1611.95")
    a = scan_page(p)
    assert a.beginning_balance_date is None
    assert a.is_first_page is False


from bse.schemas import Document
from bse.segment import segment_by_anchors


def _doc(pages: list[Page]) -> Document:
    return Document(pages=pages, md5="x")


def test_segment_single_statement():
    doc = _doc([
        _page(1, "Beginning Balance as of 04/01/2025 Account Number 4664 Page 1 of 2"),
        _page(2, "Ending Balance as of 04/30/2025 Page 2 of 2"),
    ])
    spans = segment_by_anchors(doc)
    assert len(spans) == 1
    assert spans[0].account_last4 == "4664"
    assert spans[0].period_start == date(2025, 4, 1)
    assert spans[0].period_end == date(2025, 4, 30)
    assert [p.number for p in spans[0].pages] == [1, 2]


def test_segment_bundle_two_statements():
    doc = _doc([
        _page(1, "Beginning Balance as of 04/01/2025 Account 4664 Page 1 of 2"),
        _page(2, "Ending Balance as of 04/30/2025 Page 2 of 2"),
        _page(3, "Beginning Balance as of 05/01/2025 Account 4664 Page 1 of 2"),
        _page(4, "Ending Balance as of 05/31/2025 Page 2 of 2"),
    ])
    spans = segment_by_anchors(doc)
    assert len(spans) == 2
    assert spans[0].period_start == date(2025, 4, 1)
    assert spans[1].period_start == date(2025, 5, 1)


def test_segment_two_accounts_in_same_month():
    doc = _doc([
        _page(1, "Beginning Balance as of 09/01/2024 Account 4664 Page 1 of 1"),
        _page(2, "Beginning Balance as of 09/01/2024 Account 4623 Page 1 of 1"),
    ])
    spans = segment_by_anchors(doc)
    assert len(spans) == 2
    accounts = sorted(s.account_last4 for s in spans)
    assert accounts == ["4623", "4664"]


import pytest


@pytest.mark.asyncio
async def test_segment_falls_back_to_llm_when_no_anchors():
    doc = _doc([_page(1, "some random text with no markers")])
    from bse.schemas import DetectedSpan, SegmentationResult

    async def fake_llm(pages: list[Page]) -> SegmentationResult:
        return SegmentationResult(
            spans=[DetectedSpan(
                page_start=1, page_end=1, account_last4="0000",
                period_start=date(2025, 1, 1), period_end=date(2025, 1, 31),
            )],
            confidence=0.9,
        )

    from bse.segment import segment_bundle
    spans = await segment_bundle(doc, llm_fallback=fake_llm)
    assert len(spans) == 1
    assert spans[0].detection_method == "llm_fallback"
    assert spans[0].account_last4 == "0000"


@pytest.mark.asyncio
async def test_segment_skips_llm_when_anchors_succeed():
    doc = _doc([_page(1, "Beginning Balance as of 04/01/2025 Account 4664 Page 1 of 1")])
    called = []

    async def fake_llm(pages):
        called.append(True)
        raise AssertionError("should not be called")

    from bse.segment import segment_bundle
    spans = await segment_bundle(doc, llm_fallback=fake_llm)
    assert called == []
    assert spans[0].detection_method == "anchor"

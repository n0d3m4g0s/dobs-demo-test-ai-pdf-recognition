"""L2: Bundle segmentation. Anchor-based detector + LLM fallback."""
from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date, datetime

from bse.schemas import (
    DetectedSpan,
    Document,
    Page,
    SegmentationResult,
    StatementSpan,
)

_BEGIN_RE = re.compile(r"beginning balance as of\s+(\d{1,2}/\d{1,2}/\d{4})", re.IGNORECASE)
_END_RE = re.compile(r"ending balance as of\s+(\d{1,2}/\d{1,2}/\d{4})", re.IGNORECASE)
# Trailing \b prevents capturing the first 3-4 digits of a longer number
# (e.g. an inline balance like "account 100000" — without \b this would
# match "1000" as a phantom last4).
_ACCT_RE = re.compile(r"account(?:\s+number)?[:\s]*[*X]*(\d{3,4})\b", re.IGNORECASE)
_PAGE_OF_RE = re.compile(r"page\s+(\d+)\s+of\s+(\d+)", re.IGNORECASE)
_PAGE_RE = re.compile(r"\bpage\s+(\d+)\b", re.IGNORECASE)


def find_beginning_balance(text: str) -> str | None:
    m = _BEGIN_RE.search(text)
    return m.group(1) if m else None


def find_ending_balance(text: str) -> str | None:
    m = _END_RE.search(text)
    return m.group(1) if m else None


def find_account_last4(text: str) -> str | None:
    m = _ACCT_RE.search(text)
    return m.group(1) if m else None


def find_page_marker(text: str) -> tuple[int, int | None] | None:
    """Locate a "Page X of N" or "Page X" marker.

    Returns (index, total) when both are present (Page X of N),
    (index, None) when only "Page X" is found, or None on no match.
    """
    m = _PAGE_OF_RE.search(text)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = _PAGE_RE.search(text)
    if m:
        return int(m.group(1)), None
    return None


@dataclass
class PageAnchors:
    page_number: int
    beginning_balance_date: date | None = None
    ending_balance_date: date | None = None
    account_last4: str | None = None
    page_index: int | None = None         # the "X" in "Page X of N", 1-indexed
    page_total: int | None = None          # the "N" in "Page X of N"

    @property
    def is_first_page(self) -> bool:
        return (self.beginning_balance_date is not None) or (self.page_index == 1)


def _parse_us_date(s: str) -> date:
    return datetime.strptime(s, "%m/%d/%Y").date()


def scan_page(page: Page) -> PageAnchors:
    pa = PageAnchors(page_number=page.number)
    if (bb := find_beginning_balance(page.text)):
        pa.beginning_balance_date = _parse_us_date(bb)
    if (eb := find_ending_balance(page.text)):
        pa.ending_balance_date = _parse_us_date(eb)
    if (acct := find_account_last4(page.text)):
        pa.account_last4 = acct
    if (mark := find_page_marker(page.text)):
        pa.page_index, pa.page_total = mark
    return pa


def segment_by_anchors(doc: Document) -> list[StatementSpan]:
    """Group document pages into StatementSpans using anchor heuristics.

    A new span opens when a page contains either:
      * "Beginning Balance as of <date>", or
      * "Page 1 of N" without a Beginning Balance for the current span.

    All pages until the next opener (exclusive) belong to the current span.
    The account_last4 with the most digits wins within a span (4-digit
    captures beat 3-digit OCR artifacts).
    """
    if not doc.pages:
        return []

    anchors = [scan_page(p) for p in doc.pages]
    spans: list[StatementSpan] = []
    current_pages: list[Page] = []
    current_account: str | None = None
    current_start: date | None = None
    current_end: date | None = None

    def _flush() -> None:
        nonlocal current_pages, current_account, current_start, current_end
        if not current_pages:
            return
        spans.append(StatementSpan(
            pages=current_pages,
            account_last4=current_account,
            period_start=current_start,
            period_end=current_end,
            detection_method="anchor",
        ))
        current_pages = []
        current_account = None
        current_start = None
        current_end = None

    for page, anc in zip(doc.pages, anchors):
        opens_new = (
            anc.beginning_balance_date is not None
            or (anc.page_index == 1 and current_pages)
        )
        if opens_new:
            _flush()
            current_start = anc.beginning_balance_date
        if anc.account_last4 and (
            current_account is None or len(anc.account_last4) > len(current_account)
        ):
            current_account = anc.account_last4
        if anc.ending_balance_date:
            current_end = anc.ending_balance_date
        current_pages.append(page)
    _flush()
    return spans


LLMSegFn = Callable[[list[Page]], Awaitable[SegmentationResult]]


def _anchor_segmentation_is_suspect(doc: Document) -> bool:
    """True when no page in the doc carries any segmentation anchor.

    Called only after `segment_by_anchors` returned at least one span; the
    case where it returned zero spans is handled separately by the caller.
    """
    for page in doc.pages:
        anchors = scan_page(page)
        if anchors.beginning_balance_date or anchors.page_index:
            return False
    return True


async def segment_bundle(
    doc: Document,
    llm_fallback: LLMSegFn | None = None,
) -> list[StatementSpan]:
    """Public segmentation entry point. Anchor-first with optional LLM fallback.

    The LLM callback, when invoked, receives at most the first 2 pages of the
    document so the prompt stays small. Its response is mapped 1-1 to
    StatementSpans, slicing the original document by page_start/page_end.
    """
    spans = segment_by_anchors(doc)
    if spans and not _anchor_segmentation_is_suspect(doc):
        return spans
    if llm_fallback is None:
        # No fallback wired — return whatever we have, even if it's one big span.
        if not spans:
            return [StatementSpan(pages=doc.pages, detection_method="anchor")]
        return spans
    result = await llm_fallback(doc.pages[:2])
    out: list[StatementSpan] = []
    for ds in result.spans:
        page_slice = doc.pages[ds.page_start - 1: (ds.page_end or len(doc.pages))]
        out.append(StatementSpan(
            pages=page_slice,
            account_last4=ds.account_last4,
            period_start=ds.period_start,
            period_end=ds.period_end,
            detection_method="llm_fallback",
        ))
    return out

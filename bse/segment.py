"""L2: Bundle segmentation. Anchor-based detector + LLM fallback."""
from __future__ import annotations

import re
from datetime import date, datetime

from bse.schemas import Page

_BEGIN_RE = re.compile(r"beginning balance as of\s+(\d{1,2}/\d{1,2}/\d{4})", re.IGNORECASE)
_END_RE = re.compile(r"ending balance as of\s+(\d{1,2}/\d{1,2}/\d{4})", re.IGNORECASE)
_ACCT_RE = re.compile(r"account(?:\s+number)?[:\s]*[*X]*(\d{3,4})", re.IGNORECASE)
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
    m = _PAGE_OF_RE.search(text)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = _PAGE_RE.search(text)
    if m:
        return int(m.group(1)), None
    return None


from dataclasses import dataclass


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


from bse.schemas import Document, StatementSpan


def segment_by_anchors(doc: Document) -> list[StatementSpan]:
    """Group document pages into StatementSpans using anchor heuristics.

    A new span opens when a page contains either:
      * "Beginning Balance as of <date>", or
      * "Page 1 of N" without a Beginning Balance for the current span.

    All pages until the next opener (exclusive) belong to the current span.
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

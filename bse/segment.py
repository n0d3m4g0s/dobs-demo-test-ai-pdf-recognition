"""L2: Bundle segmentation. Anchor-based detector + LLM fallback."""
from __future__ import annotations

import re
from datetime import date, datetime

from bse.schemas import Page

_BEGIN_RE = re.compile(r"beginning balance as of\s+(\d{1,2}/\d{1,2}/\d{4})", re.IGNORECASE)
_END_RE = re.compile(r"ending balance as of\s+(\d{1,2}/\d{1,2}/\d{4})", re.IGNORECASE)
_ACCT_RE = re.compile(r"account number[:\s]*[*X]*(\d{3,4})", re.IGNORECASE)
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

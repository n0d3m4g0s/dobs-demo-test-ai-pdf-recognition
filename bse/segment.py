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

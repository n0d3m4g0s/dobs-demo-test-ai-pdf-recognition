"""L3: Extraction engine -- header, SLIDE map-reduce, reconciliation loop."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Protocol

from bs4 import BeautifulSoup
from pydantic import ValidationError

# structured_vision_complete is imported at module level so test monkeypatch
# can substitute the live API call. (reprocess_transaction passes it through;
# extract_statement calls it indirectly via vision_repair_fn.)
from bse.llm import WINDOW_TIMEOUT_S as _WINDOW_TIMEOUT_S  # noqa: F401
from bse.llm import structured_vision_complete  # noqa: F401
from zai.core._errors import (
    APIInternalError,
    APIReachLimitError,
    APIServerFlowExceedError,
    APITimeoutError,
    ZaiError,
)

from bse.schemas import (
    Account,
    BankConfig,
    BBox,
    Page,
    Reconciliation,
    Statement,
    StatementSpan,
    Summary,
    Transaction,
    WordBBox,
)

logger = logging.getLogger(__name__)

# DPI at which GLM-OCR receives PDF pages. Mirrored from
# render_page_png() in bse.llm. Used to convert GLM-OCR pixel-coordinates
# (in the rendered PNG's frame) back to PDF points so Streamlit's
# pdf_viewer can lay annotation rectangles over the original PDF.
_OCR_RENDER_DPI = 200


def _px_to_pt(px: float) -> float:
    """Convert a length in rendered-PNG pixels to PDF points."""
    return float(px) * 72.0 / _OCR_RENDER_DPI


@dataclass
class HeaderResult:
    account: Account
    summary: Summary


class HeaderLLMCall(Protocol):
    async def __call__(self, prompt: str) -> tuple[Account, Summary]: ...


def _build_header_prompt(span: StatementSpan, bank_config: BankConfig | None) -> str:
    bank_hint = f"Bank: {bank_config.name}\n" if bank_config else ""
    page_text = span.pages[0].text if span.pages else ""
    return (
        f"{bank_hint}"
        "Extract the account header and balance summary from this bank-statement page.\n"
        "Return strict structured output via the tool call.\n\n"
        f"=== PAGE TEXT ===\n{page_text}"
    )


async def extract_header(
    span: StatementSpan,
    *,
    bank_config: BankConfig | None,
    llm_call: HeaderLLMCall,
) -> HeaderResult:
    prompt = _build_header_prompt(span, bank_config)
    account, summary = await llm_call(prompt)
    return HeaderResult(account=account, summary=summary)


def slide_windows(lines: list[str], *, window: int, overlap: int) -> list[list[str]]:
    """Split a list of lines into overlapping windows.

    Each window has `window` lines; consecutive windows share `overlap` lines
    at the boundary. The last window is truncated and contains the document
    tail.
    """
    if overlap >= window:
        raise ValueError("overlap must be smaller than window")
    if not lines:
        return []
    if len(lines) <= window:
        return [list(lines)]
    step = window - overlap
    windows: list[list[str]] = []
    for start in range(0, len(lines), step):
        chunk = lines[start: start + window]
        if not chunk:
            break
        windows.append(list(chunk))
        if start + window >= len(lines):
            break
    return windows


def _span_text_lines(span: StatementSpan) -> list[str]:
    out: list[str] = []
    for p in span.pages:
        out.extend(p.text.splitlines())
    return out


def _table_slice(lines: list[str], bank_config: BankConfig | None) -> list[str]:
    """Trim lines to the transaction table region, using bank_config anchors."""
    if bank_config is None:
        return lines
    starts = bank_config.table.section_anchors.get("transactions", [])
    start_idx = 0
    for i, line in enumerate(lines):
        if any(s.lower() in line.lower() for s in starts):
            start_idx = i + 1
            break
    return lines[start_idx:]


def _txn_signature(t: Transaction) -> str:
    """Dedupe key tight enough to distinguish two same-amount same-desc rows
    on the same day. Real statements often have a repeated $25 wire fee or
    similar; only when running_balance also matches is the row a true dupe
    (e.g. an overlap between consecutive SLIDE windows).
    """
    desc_hash = hashlib.md5(t.description.encode()).hexdigest()[:8]
    amt = t.deposit if t.deposit is not None else (t.withdrawal or 0)
    bal = t.running_balance if t.running_balance is not None else "_"
    return f"{t.date.isoformat()}|{amt}|{desc_hash}|{bal}"


# ---- Direct HTML-table extraction (fast path) -------------------------------
#
# When OCR (e.g. GLM-OCR via Z.ai layout_parsing) returns the transactions
# section as a <table> already split into <td> cells, we can read each row
# deterministically — no LLM call needed for the bulk of transactions. This
# avoids the slow / unreliable SLIDE map-reduce path on 100+ row tables.
# We only fall back to LLM if no parseable table is found in the span.

_AMOUNT_RE = re.compile(r"[^0-9.\-]")
_MONTH_DATE_RE = re.compile(
    r"^(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+(\d{1,2})$",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_US_DATE_RE = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{2,4})$")

_MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


def _parse_amount(cell: str) -> Decimal | None:
    """Parse '1,809.28' / '$1,809.28' / '(20.50)' / '' into Decimal.

    Returns None when the cell is empty, malformed, or the parsed value
    looks like a misaligned column artifact:
      - reference numbers (8+ digits, no decimal point) — Real US bank
        statements always print cents;
      - bare date tokens ("Sep 25") — alphabetic characters mean this is
        not a dollar amount even though digits could be stripped out;
      - amounts above $100M — orders of magnitude past any real bank
        transaction.
    """
    s = (cell or "").strip()
    if not s:
        return None
    # Parenthesis-negative convention (accountant minus).
    negative = s.startswith("(") and s.endswith(")")
    if negative:
        s = s[1:-1]
    # Reject strings with embedded alphabetic characters — Real amounts
    # contain at most a leading "$" and digits / comma / period / minus.
    # Strings like "Sep 25" would otherwise get stripped to "25" and parse
    # as $25, polluting transaction extraction with OCR-merged garbage.
    if any(c.isalpha() for c in s):
        return None
    # Reject strings that look like reference numbers: lots of digits and
    # no decimal point.
    digits = sum(c.isdigit() for c in s)
    has_dot = "." in s
    if digits >= 8 and not has_dot:
        return None
    clean = _AMOUNT_RE.sub("", s)
    if not clean or clean in ("-", "."):
        return None
    try:
        v = Decimal(clean)
    except (InvalidOperation, ValueError):
        return None
    if abs(v) > Decimal("100_000_000"):
        return None
    return -v if negative else v


def _parse_date(cell: str, year_hint: int | None) -> date | None:
    """Parse 'Apr 01' / '04/01/2025' / '2025-04-01' / ''.

    For month-day forms (no year), use year_hint (typically span.period_start.year).
    """
    s = (cell or "").strip().rstrip(",.")
    if not s:
        return None
    if (m := _ISO_DATE_RE.match(s)):
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    if (m := _US_DATE_RE.match(s)):
        mon, day, yr = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if yr < 100:
            yr += 2000
        try:
            return date(yr, mon, day)
        except ValueError:
            return None
    if (m := _MONTH_DATE_RE.match(s)):
        month = _MONTH_MAP[m.group(1).lower()[:3]]
        day = int(m.group(2))
        year = year_hint or datetime.now().year
        try:
            return date(year, month, day)
        except ValueError:
            return None
    return None


def _find_html_tables(span_text: str) -> list[str]:
    """Return all <table>...</table> fragments embedded in the span text."""
    return re.findall(r"<table\b[^>]*>.*?</table>", span_text, re.DOTALL | re.IGNORECASE)


def _is_transactions_table(table_html: str) -> bool:
    """Heuristic: a transactions table has at least 3 of the column tokens we
    expect (date / description / deposit / withdrawal / balance / amount).
    """
    soup = BeautifulSoup(table_html, "lxml")
    headers = " ".join(th.get_text(" ", strip=True).lower() for th in soup.find_all("th"))
    if not headers:
        # No <thead>: peek first row as header candidate.
        first_row = soup.find("tr")
        if first_row:
            headers = first_row.get_text(" ", strip=True).lower()
    tokens = ("date", "description", "deposit", "withdrawal", "balance", "amount", "credit", "debit")
    return sum(1 for t in tokens if t in headers) >= 3


@dataclass
class _ParsedRow:
    """Intermediate row from the first parse pass.

    `pending_recovery` marks rows where the canonical layout failed: date is
    valid, but neither deposit nor withdrawal was extracted while cells[-1]
    holds a plausible amount. Such rows likely had their balance column
    dropped by OCR, shifting the amount left into the balance slot. The
    recovery pass uses neighbouring `running_balance` anchors to back-solve
    the missing amount and direction.

    `sentinel` marks balance-only rows (BEGINNING / ENDING BALANCE): we
    keep them out of the emitted transactions but still let them act as
    balance anchors for recovery.
    """
    dt: date
    description: str
    deposit: Decimal | None
    withdrawal: Decimal | None
    running_balance: Decimal | None
    pending_recovery: bool = False
    sentinel: bool = False
    # When pending_recovery, the cell that *looks* like an amount-in-balance-slot.
    # The recovery pass will move it into deposit or withdrawal and recompute
    # the actual running balance.
    candidate_amount: Decimal | None = None


def _parse_one_row(cells: list[str], year_hint: int | None) -> _ParsedRow | None:
    """Convert one <tr>'s cells to a _ParsedRow, or None to skip the row.

    Returns None when the row isn't a real transaction line (header, junk).
    A sentinel row (BEGINNING / ENDING BALANCE) returns _ParsedRow with
    sentinel=True so the caller can still use its running_balance as an
    anchor without emitting a transaction.
    """
    if len(cells) < 4:
        return None
    dt = _parse_date(cells[0], year_hint)
    if dt is None:
        return None

    if len(cells) == 5:
        desc = cells[1]
        deposit = _parse_amount(cells[2])
        withdrawal = _parse_amount(cells[3])
        running = _parse_amount(cells[4])
        if deposit is None and withdrawal is None and running is not None:
            # Either a sentinel (BEGINNING / ENDING BALANCE) or a broken row
            # whose balance column got dropped by OCR. Distinguish by desc.
            desc_upper = " ".join(c for c in cells[1:4] if c).upper()
            if "BEGINNING BALANCE" in desc_upper or "ENDING BALANCE" in desc_upper:
                return _ParsedRow(dt=dt, description=desc, deposit=None,
                                  withdrawal=None, running_balance=running,
                                  sentinel=True)
            # Broken row: the amount-looking value in cells[-1] is the
            # transaction amount, NOT the running balance. Description is
            # whatever non-amount text we have in cells[1..3].
            desc = " ".join(
                c for c in cells[1:4]
                if c.strip() and _parse_amount(c) is None
            ).strip()
            return _ParsedRow(dt=dt, description=desc, deposit=None,
                              withdrawal=None, running_balance=None,
                              pending_recovery=True, candidate_amount=running)
        return _ParsedRow(dt=dt, description=desc, deposit=deposit,
                          withdrawal=withdrawal, running_balance=running)

    # Non-canonical row count: take running balance from right-most amount
    # cell, transaction amount from the cell just before it. Direction can
    # only be set later (we need the previous balance).
    running = _parse_amount(cells[-1])
    amount = _parse_amount(cells[-2]) if len(cells) >= 2 else None
    desc_cells = cells[1:-2] if len(cells) >= 3 else []
    desc = " ".join(c for c in desc_cells if c).strip()
    if amount is None and running is not None:
        return _ParsedRow(dt=dt, description=desc, deposit=None,
                          withdrawal=None, running_balance=None,
                          pending_recovery=True, candidate_amount=running)
    return _ParsedRow(dt=dt, description=desc, deposit=amount,
                      withdrawal=None, running_balance=running)


def _recover_broken_rows(rows: list[_ParsedRow]) -> None:
    """Second pass: back-solve missing amount + direction for broken rows.

    For each contiguous block of `pending_recovery` rows, find the anchor
    balances immediately before and after. The block must satisfy:
        prev_balance - next_balance = Σ candidate_amounts + Σ known_amounts_between
    where known_amounts_between is the signed delta from any non-pending
    rows that sit inside the same anchor pair (deposits add, withdrawals
    subtract). When the equation holds, attribute each broken row's
    candidate_amount as a deposit or withdrawal by examining the sign of
    `prev_balance - next_balance - known_delta` summed over the block: if
    the block as a whole reduced the balance, all candidates are
    withdrawals; otherwise deposits. (Mixed-direction blocks would be
    ambiguous and require Vision fallback; left for L3 retry.)

    Mutates `rows` in place. Rows where recovery fails keep
    `pending_recovery=True` and will be filtered out by the caller.
    """
    n = len(rows)
    i = 0
    while i < n:
        if not rows[i].pending_recovery:
            i += 1
            continue
        # Found start of a broken block; scan forward to its end.
        j = i
        while j < n and rows[j].pending_recovery:
            j += 1
        # Anchor before: nearest row strictly before i with a known balance.
        prev_balance = None
        for k in range(i - 1, -1, -1):
            if rows[k].running_balance is not None:
                prev_balance = rows[k].running_balance
                break
        # Anchor after: nearest row at index >= j with a known balance.
        post_balance = None
        known_between: list[tuple[Decimal, Decimal]] = []
        post_idx = None
        for k in range(j, n):
            if rows[k].running_balance is not None:
                post_balance = rows[k].running_balance
                post_idx = k
                break
        # Sum known signed deltas between the block and the post anchor
        # (exclusive of the broken rows themselves, inclusive of the post
        # anchor row's own dep/wd which contribute to its balance).
        if post_idx is not None:
            for k in range(j, post_idx + 1):
                dep = rows[k].deposit or Decimal(0)
                wd = rows[k].withdrawal or Decimal(0)
                if dep or wd:
                    known_between.append((dep, wd))
        if prev_balance is None or post_balance is None:
            # Can't anchor on both sides; leave block unresolved.
            i = j
            continue
        # known signed delta from non-broken rows after the block
        known_delta = sum(
            (d - w for d, w in known_between), Decimal(0)
        )
        # Net change the broken block must account for:
        # post_balance = prev_balance + Σ broken_signed + known_delta
        # => Σ broken_signed = post_balance - prev_balance - known_delta
        broken_net = post_balance - prev_balance - known_delta
        broken_sum_abs = sum(
            (r.candidate_amount for r in rows[i:j] if r.candidate_amount is not None),
            Decimal(0),
        )
        # All-deposit block (broken_net positive) or all-withdrawal block
        # (broken_net negative)? Verify magnitudes match within 0.01.
        if abs(abs(broken_net) - broken_sum_abs) <= Decimal("0.01"):
            direction = "deposit" if broken_net > 0 else "withdrawal"
            running = prev_balance
            for r in rows[i:j]:
                amt = r.candidate_amount or Decimal(0)
                if direction == "deposit":
                    r.deposit = amt
                    running = running + amt
                else:
                    r.withdrawal = amt
                    running = running - amt
                r.running_balance = running
                r.pending_recovery = False
                r.candidate_amount = None
        # else: ambiguous (e.g. mixed-direction block). Leave for caller.
        i = j


def _parse_transactions_table(
    table_html: str, year_hint: int | None,
) -> list[Transaction]:
    """Pull transactions out of one OCR-emitted <table>.

    Canonical column order (Ixonia layout):
        Date | Description | Deposits | Withdrawals | Balance

    Two-pass: first the canonical cell-by-cell parse, marking any
    OCR-misaligned rows as `pending_recovery`. Second pass uses
    balance-arithmetic between surrounding anchor rows to back-solve the
    missing amount and direction. See `_recover_broken_rows`.
    """
    soup = BeautifulSoup(table_html, "lxml")
    parsed: list[_ParsedRow] = []
    for tr in soup.find_all("tr"):
        cells = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
        row = _parse_one_row(cells, year_hint)
        if row is None:
            # Header / junk row breaks the running-balance chain. Insert a
            # synthetic separator that has running_balance=None so the
            # recovery anchor search won't cross it. Achieved implicitly
            # by simply skipping (recovery uses nearest known balance,
            # which is what we want).
            continue
        parsed.append(row)

    _recover_broken_rows(parsed)

    out: list[Transaction] = []
    for r in parsed:
        if r.sentinel:
            continue
        # Drop rows where recovery failed (still pending_recovery and no
        # amount on either side). Reconciliation will flag the gap.
        if r.pending_recovery and r.deposit is None and r.withdrawal is None:
            continue
        # Drop rows where both deposit and withdrawal are zero or None and
        # there's no real running_balance either — these are OCR artefacts
        # (e.g. a "0.00" balance-only row that was never a transaction).
        amt = r.deposit if r.deposit is not None else r.withdrawal
        if (amt is None or amt == Decimal(0)) and (
            r.running_balance is None or r.running_balance == Decimal(0)
        ):
            continue
        out.append(Transaction(
            date=r.dt, description=r.description.strip(),
            deposit=r.deposit, withdrawal=r.withdrawal,
            running_balance=r.running_balance,
        ))
    return out


# ---- Deterministic summary extraction (Balance Summary table) --------------
#
# Every Ixonia statement (and many other US banks) prints a "Balance Summary"
# block: 4 labelled rows with the beginning balance, total deposits + count,
# total withdrawals + count, and ending balance. When OCR returns these as
# HTML rows we can parse them directly. Keeps the public Summary fields
# deterministic and rate-limit-proof; the LLM header path is only a backstop.

_BEGIN_LABEL_RE = re.compile(r"beginning\s+balance", re.IGNORECASE)
_END_LABEL_RE = re.compile(r"ending\s+balance", re.IGNORECASE)
_DEP_LABEL_RE = re.compile(
    r"deposits?\s*(?:and|&)?\s*credits?\s*\(?\s*(\d+)\s*\)?", re.IGNORECASE
)
_WD_LABEL_RE = re.compile(
    r"withdrawals?\s*(?:and|&)?\s*debits?\s*\(?\s*(\d+)\s*\)?", re.IGNORECASE
)


def extract_summary_from_html(span: StatementSpan) -> Summary | None:
    """Pull beginning / ending balance + deposit / withdrawal totals and
    counts out of an OCR-emitted Balance Summary table.

    Returns None when the four required signals are not all present in
    the span. Callers should fall back to the LLM header path in that
    case.
    """
    span_text = "\n".join(p.text for p in span.pages)
    tables = re.findall(r"<table\b[^>]*>.*?</table>", span_text, re.DOTALL | re.IGNORECASE)
    if not tables:
        return None
    beginning: Decimal | None = None
    ending: Decimal | None = None
    dep_total: Decimal | None = None
    dep_count: int | None = None
    wd_total: Decimal | None = None
    wd_count: int | None = None
    for table_html in tables:
        soup = BeautifulSoup(table_html, "lxml")
        for tr in soup.find_all("tr"):
            cells = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
            if len(cells) < 2:
                continue
            label = cells[0]
            amount = _parse_amount(cells[-1])
            if amount is None:
                continue
            if beginning is None and _BEGIN_LABEL_RE.search(label):
                beginning = amount
                continue
            if ending is None and _END_LABEL_RE.search(label):
                ending = amount
                continue
            if dep_count is None and (m := _DEP_LABEL_RE.search(label)):
                dep_count = int(m.group(1))
                dep_total = amount
                continue
            if wd_count is None and (m := _WD_LABEL_RE.search(label)):
                wd_count = int(m.group(1))
                wd_total = amount
                continue
    if None in (beginning, ending, dep_total, dep_count, wd_total, wd_count):
        return None
    return Summary(
        beginning_balance=beginning,
        ending_balance=ending,
        deposits_total=dep_total,
        deposits_count=dep_count,
        withdrawals_total=wd_total,
        withdrawals_count=wd_count,
    )


def extract_transactions_from_html(
    span: StatementSpan,
) -> list[Transaction] | None:
    """Try to extract transactions deterministically from OCR-emitted HTML
    tables in the span. Returns None when no parseable table is found, so
    the caller can fall back to the SLIDE LLM path.

    Source bbox attachment: when a table comes from a GLM-OCR region (its
    bbox is in the page.words list as a single WordBBox covering the whole
    table), every Transaction parsed from that table gets the table's
    region bbox as its source_bbox — split per-row by uniform row height.
    Coordinates are converted from rendered-PNG pixels to PDF points using
    the OCR render DPI (see `_OCR_RENDER_DPI`). This makes Streamlit's
    pdf_viewer annotations land roughly on the right rows for OCR'ed
    statements.
    """
    year_hint = span.period_start.year if span.period_start else None
    found_any = False
    txs: list[Transaction] = []
    seen: set[str] = set()
    # We need page-level slicing now to keep per-table bbox provenance.
    for page in span.pages:
        page_tables = _find_html_tables(page.text)
        # Try to associate each HTML <table> with the WordBBox region whose
        # text contains its opening tag. GLM-OCR emits one region per
        # <table>; PyMuPDF text-layer pages have no such region so the
        # mapping is allowed to be empty (bbox stays None for those txs).
        table_regions: list = []
        for region in page.words:
            if region.text and region.text.lstrip().startswith("<table"):
                table_regions.append(region)
        # Naive pairing: take regions in order. _find_html_tables returns
        # tables in source order too, so positional zip is good enough for
        # the typical "1 transactions table per page" layout. When mismatch
        # happens (e.g. 2 tables in source vs 1 region or vice versa), txs
        # without a paired region just get source_bbox=None.
        paired = list(zip(page_tables, table_regions))
        for table_html, region in paired:
            if not _is_transactions_table(table_html):
                continue
            found_any = True
            parsed = _parse_transactions_table(table_html, year_hint)
            n = len(parsed)
            if n == 0:
                continue
            row_h = region.h / n if n > 0 else region.h
            for i, t in enumerate(parsed):
                sig = _txn_signature(t)
                if sig in seen:
                    continue
                seen.add(sig)
                bbox = BBox(
                    page=region.page,
                    x=_px_to_pt(region.x),
                    y=_px_to_pt(region.y + i * row_h),
                    w=_px_to_pt(region.w),
                    h=_px_to_pt(row_h),
                )
                txs.append(t.model_copy(update={"source_bbox": bbox}))
        # Handle tables that had no region (PyMuPDF text-layer pages or
        # region count mismatch): parse them without bbox.
        if len(paired) < len(page_tables):
            for table_html in page_tables[len(paired):]:
                if not _is_transactions_table(table_html):
                    continue
                found_any = True
                for t in _parse_transactions_table(table_html, year_hint):
                    sig = _txn_signature(t)
                    if sig in seen:
                        continue
                    seen.add(sig)
                    txs.append(t)
    if not found_any:
        return None
    # Stable-sort by date only. Within a date we preserve OCR's reading
    # order, which already matches the printed statement order. Sorting by
    # running_balance breaks ties wrong: balances fall during a stretch of
    # withdrawals, so ascending-balance order is reverse chronological.
    txs.sort(key=lambda t: t.date)
    logger.info("extract_transactions_from_html: %d transactions", len(txs))
    return txs


WindowLLMCall = Callable[[str], Awaitable[list[Transaction]]]


async def extract_transactions(
    span: StatementSpan,
    *,
    bank_config: BankConfig | None,
    window_llm: WindowLLMCall,
    window: int = 30,
    overlap: int = 4,
) -> list[Transaction]:
    """SLIDE map-reduce: window the table region, extract per window, merge."""
    lines = _table_slice(_span_text_lines(span), bank_config)
    windows = slide_windows(lines, window=window, overlap=overlap)
    if not windows:
        return []
    header_hint = ""
    if bank_config and bank_config.table.columns:
        cols = bank_config.table.columns
        header_hint = (
            f"Columns: date={cols.date}, description={cols.description}, "
            f"deposit={cols.deposit}, withdrawal={cols.withdrawal}, "
            f"balance={cols.balance}\n"
        )
    bank_hint = f"Bank: {bank_config.name}\n" if bank_config else ""

    async def _one(window_lines: list[str]) -> list[Transaction]:
        prompt = (
            f"{bank_hint}{header_hint}"
            "Extract all transactions from the table fragment below. "
            "Return one row per transaction via the tool call. "
            "Use null for the column that does not apply.\n\n"
            "=== TABLE FRAGMENT ===\n" + "\n".join(window_lines)
        )
        return await window_llm(prompt)

    results = await asyncio.gather(
        *(_one(w) for w in windows), return_exceptions=True
    )

    seen: set[str] = set()
    merged: list[Transaction] = []
    for batch in results:
        if isinstance(batch, BaseException):
            # One window's LLM call failed; skip it. Reconciliation will catch
            # the resulting gap if it's large enough to break the balance.
            continue
        for t in batch:
            sig = _txn_signature(t)
            if sig in seen:
                continue
            seen.add(sig)
            merged.append(t)
    merged.sort(key=lambda t: (t.date, t.running_balance if t.running_balance is not None else Decimal(0)))
    return merged


def _make_hinted_llm(window_llm: WindowLLMCall, delta: Decimal) -> WindowLLMCall:
    """Wrap a window_llm to inject a reconciliation hint into the prompt.

    Captures `delta` by signature parameter rather than by closure to keep
    the binding explicit and refactor-safe.
    """
    async def hinted(prompt: str) -> list[Transaction]:
        hinted_prompt = (
            "PREVIOUS ATTEMPT FAILED. Balance equation off by "
            f"{delta}. Common causes: digit-flip, swapped deposit/"
            "withdrawal column, missed transaction, parenthesis-negative "
            "not parsed. Re-examine carefully and return corrected rows."
            "\n\n" + prompt
        )
        return await window_llm(hinted_prompt)
    return hinted


def _txn_match_key(t: Transaction) -> tuple[str, str]:
    """Return (description-token, amount-token) used to find the bbox on a page."""
    amt = t.deposit if t.deposit is not None else t.withdrawal
    return (t.description.split()[0] if t.description else "",
            f"{amt:.2f}" if amt is not None else "")


def attach_bboxes(
    transactions: list[Transaction], span: StatementSpan,
    *, row_bucket_pts: float = 4.0,
) -> list[Transaction]:
    """For each transaction, find a row on a page where description-token and
    amount-token co-occur on similar y. Attach a single source_bbox covering
    that row.

    Words within `row_bucket_pts` of the same y are treated as one row.
    Default 4.0 ~= half a 10-pt line height; adjust for banks with
    tighter/looser table rows.
    """
    rows: list[tuple[int, float, list[WordBBox]]] = []  # (page, y, words)
    for page in span.pages:
        by_y: dict[float, list[WordBBox]] = {}
        for w in page.words:
            key = round(w.y / row_bucket_pts) * row_bucket_pts
            by_y.setdefault(key, []).append(w)
        for y_key, ws in by_y.items():
            rows.append((page.number, float(y_key), ws))

    enriched: list[Transaction] = []
    for tx in transactions:
        desc, amt = _txn_match_key(tx)
        best: tuple[int, float, list[WordBBox]] | None = None
        for page_num, y, ws in rows:
            texts = {w.text for w in ws}
            if desc and amt and desc in texts and amt in texts:
                best = (page_num, y, ws)
                break
        if best is None:
            enriched.append(tx)
            continue
        page_num, y, ws = best
        x0 = min(w.x for w in ws)
        y0 = min(w.y for w in ws)
        x1 = max(w.x + w.w for w in ws)
        y1 = max(w.y + w.h for w in ws)
        bbox = BBox(page=page_num, x=x0, y=y0, w=x1 - x0, h=y1 - y0)
        enriched.append(tx.model_copy(update={"source_bbox": bbox}))
    return enriched


def _compute_reconciliation(
    summary: Summary, txs: list[Transaction], *, iteration: int = 0
) -> Reconciliation:
    deposits = sum((t.deposit for t in txs if t.deposit is not None), Decimal(0))
    withdrawals = sum((t.withdrawal for t in txs if t.withdrawal is not None), Decimal(0))
    expected = summary.beginning_balance + deposits - withdrawals
    delta = summary.ending_balance - expected
    ok = abs(delta) <= Decimal("0.01")
    return Reconciliation(
        ok=ok, delta=delta, iterations=iteration,
        reason=None if ok else f"Balance equation off by {delta}",
    )


VisionRepairFn = Callable[[StatementSpan, list[Transaction], Decimal], Awaitable[list[Transaction]]]


async def extract_statement(
    span: StatementSpan,
    *,
    bank_config: BankConfig | None,
    header_llm: HeaderLLMCall,
    window_llm: WindowLLMCall,
    vision_repair_fn: VisionRepairFn | None = None,
    window: int = 30,
    overlap: int = 4,
    max_retries: int = 2,
) -> Statement:
    t_start = time.monotonic()
    logger.info(
        "extract_statement.start pages=%d account_last4=%s period=%s..%s",
        len(span.pages), span.account_last4, span.period_start, span.period_end,
    )

    # Fast path: deterministic summary from the Balance Summary table in
    # OCR HTML. Skips header_llm entirely on Ixonia-style statements,
    # avoiding the LLM rate-limit failure mode that erases summary
    # information when the API is busy.
    #
    # BSE_DISABLE_HTML_FASTPATH=1 forces the LLM path even when the HTML
    # summary is available -- used by `bse eval --no-html-fastpath` to
    # exercise the real header_llm / batch endpoint on Ixonia-style
    # bundles.
    _disable_html_fastpath = os.environ.get("BSE_DISABLE_HTML_FASTPATH") == "1"
    summary_from_html = (
        None if _disable_html_fastpath else extract_summary_from_html(span)
    )
    header: HeaderResult | None = None
    if summary_from_html is not None:
        from bse.schemas import Period
        header = HeaderResult(
            account=Account(
                bank=span.bank_name,
                account_last4=span.account_last4,
                period=Period(
                    start=span.period_start or date.today(),
                    end=span.period_end or date.today(),
                ),
            ),
            summary=summary_from_html,
        )
        logger.info(
            "extract_statement.summary_from_html beg=%s end=%s dep=%s/%d wd=%s/%d",
            summary_from_html.beginning_balance, summary_from_html.ending_balance,
            summary_from_html.deposits_total, summary_from_html.deposits_count,
            summary_from_html.withdrawals_total, summary_from_html.withdrawals_count,
        )
    else:
        try:
            header = await extract_header(
                span, bank_config=bank_config, llm_call=header_llm,
            )
        except (APIReachLimitError, APIServerFlowExceedError, APITimeoutError,
                ValidationError, ZaiError) as e:
            logger.error(
                "extract_statement.header_failed (%s); falling back to span anchors + zero summary",
                type(e).__name__,
            )
            from bse.schemas import Period
            header = HeaderResult(
                account=Account(
                    bank=span.bank_name,
                    account_last4=span.account_last4,
                    period=Period(
                        start=span.period_start or date.today(),
                        end=span.period_end or date.today(),
                    ),
                ),
                summary=Summary(
                    beginning_balance=Decimal(0), ending_balance=Decimal(0),
                    deposits_total=Decimal(0), deposits_count=0,
                    withdrawals_total=Decimal(0), withdrawals_count=0,
                ),
            )

    # Overlay span's anchor-detected fields onto header.account when the LLM
    # left them blank. Anchor detection is deterministic and high-precision;
    # the LLM is only a backstop for these specific fields.
    if not header.account.account_last4 and span.account_last4:
        header.account = header.account.model_copy(
            update={"account_last4": span.account_last4}
        )
    if not header.account.bank and span.bank_name:
        header.account = header.account.model_copy(
            update={"bank": span.bank_name}
        )

    logger.info("extract_statement.header_done elapsed=%.1fs", time.monotonic() - t_start)

    # Fast path: parse transactions deterministically from OCR-emitted HTML
    # tables when available. Falls through to LLM SLIDE if no parseable
    # table is found in the span.
    html_txs = (
        None if _disable_html_fastpath else extract_transactions_from_html(span)
    )
    used_html = html_txs is not None and len(html_txs) > 0
    if used_html:
        txs = html_txs
        logger.info(
            "extract_statement.html_path %d transactions parsed without LLM",
            len(txs),
        )
    else:
        logger.info("extract_statement.slide_fallback running SLIDE map-reduce")
        txs = await extract_transactions(
            span, bank_config=bank_config, window_llm=window_llm,
            window=window, overlap=overlap,
        )
    txs = attach_bboxes(txs, span)
    recon = _compute_reconciliation(header.summary, txs)
    logger.info(
        "extract_statement.first_recon ok=%s delta=%s txs=%d elapsed=%.1fs",
        recon.ok, recon.delta, len(txs), time.monotonic() - t_start,
    )

    # If the header LLM failed entirely (zero summary), don't try to
    # reconcile or retry — there is no oracle to reconcile against, and
    # SLIDE / vision retries would chase a phantom delta. Surface the
    # extraction as-is with reconciliation.ok=False so a human can review.
    header_is_empty = (
        header.summary.beginning_balance == Decimal(0)
        and header.summary.ending_balance == Decimal(0)
        and header.summary.deposits_total == Decimal(0)
        and header.summary.withdrawals_total == Decimal(0)
    )

    iteration = 0
    # Catch-all wrapper around the retry loop: never lose the honest header
    # summary + html-extracted txs because of an unexpected exception in
    # retry path. Narrow except tuples inside vision_repair / SLIDE branches
    # cover known transient API errors, but any other exception (Pydantic
    # ValidationError from a malformed response, RuntimeError, etc.) would
    # otherwise bubble up to orchestrator and get wrapped in _failure_sentinel
    # which zeroes the summary -- exactly the regression we hit on sid=2.
    try:
        while not recon.ok and iteration < max_retries and not header_is_empty:
            iteration += 1
            logger.info("extract_statement.retry %d/%d delta=%s", iteration, max_retries, recon.delta)
            # First retry: vision-LLM repair on the page where balance broke.
            # The HTML extractor closes most gaps deterministically; the cases
            # that survive are usually a row GLM-OCR dropped entirely. Vision
            # at 300 DPI can pick it up because it re-reads the rendered page.
            prev_txs = list(txs)
            if iteration == 1 and vision_repair_fn is not None and used_html and txs:
                try:
                    repaired = await vision_repair_fn(
                        span, txs, header.summary.beginning_balance,
                    )
                    # Only accept repair when it strictly grew the row count;
                    # vision should add the missing row, not replace the set.
                    if repaired and len(repaired) > len(txs):
                        txs = attach_bboxes(repaired, span)
                except (APIReachLimitError, APIServerFlowExceedError, APITimeoutError,
                        APIInternalError, ValidationError, ZaiError) as e:
                    logger.error("vision_repair_fn failed: %s — falling through to SLIDE", e)
            else:
                # Second retry: SLIDE map-reduce with a reconciliation hint.
                # Used when vision repair wasn't wired in or didn't close the gap.
                try:
                    slide_txs = await extract_transactions(
                        span, bank_config=bank_config,
                        window_llm=_make_hinted_llm(window_llm, recon.delta),
                        window=window, overlap=overlap,
                    )
                except (APIReachLimitError, APIServerFlowExceedError, APITimeoutError,
                        APIInternalError, ValidationError, ZaiError) as e:
                    logger.error("SLIDE retry failed: %s — keeping HTML rows", e)
                    slide_txs = []
                # Only accept SLIDE output if it has at least as many rows as
                # the deterministic HTML pass — anything fewer is almost
                # certainly a rate-limited / truncated result that would
                # destroy the previously good extraction.
                if len(slide_txs) >= len(prev_txs):
                    txs = attach_bboxes(slide_txs, span)
            new_recon = _compute_reconciliation(header.summary, txs, iteration=iteration)
            # If the retry didn't improve delta, revert to previous txs.
            if abs(new_recon.delta) >= abs(recon.delta):
                txs = prev_txs
                recon = recon.model_copy(update={"iterations": iteration})
            else:
                recon = new_recon
    except asyncio.CancelledError:
        # Propagate parent cancellation: don't smother SIGINT / web abort.
        raise
    except Exception as e:
        logger.error(
            "extract_statement.retry_path_failed err=%s: %s — returning partial result",
            type(e).__name__, str(e)[:200],
        )
        recon = Reconciliation(
            ok=False,
            delta=recon.delta,
            iterations=iteration,
            reason=f"retry path failed: {type(e).__name__}: {str(e)[:200]}",
        )

    fields = dict(
        account=header.account,
        summary=header.summary,
        transactions=txs,
        reconciliation=recon,
    )
    logger.info(
        "extract_statement.done ok=%s iterations=%d txs=%d total_elapsed=%.1fs",
        recon.ok, iteration, len(txs), time.monotonic() - t_start,
    )
    if recon.ok:
        return Statement(**fields, confidence=1.0)
    return Statement.unvalidated(**fields, confidence=0.5)


def find_first_balance_break(
    txs: list[Transaction], opening: Decimal, *, epsilon: Decimal = Decimal("0.01"),
) -> int | None:
    """Return the index of the first transaction whose running balance does
    not match the previous running balance plus/minus this row's amount."""
    if not txs or any(t.running_balance is None for t in txs):
        return None
    prev = opening
    for i, t in enumerate(txs):
        delta = (t.deposit or Decimal(0)) - (t.withdrawal or Decimal(0))
        expected = prev + delta
        if abs(t.running_balance - expected) > epsilon:
            return i
        prev = t.running_balance
    return None


# --- Reprocess a single transaction row via vision LLM ---------------------
# Used by the Streamlit "Re-extract row" button when the user spots a row
# that looks wrong in the extracted table. The vision LLM gets only the
# cropped pixmap of that row, so the prompt can be aggressive about a
# single-row contract without confusing the model with surrounding context.

from pydantic import BaseModel as _BaseModel  # noqa: E402  (kept near use site)


class _SingleTxResponse(_BaseModel):
    transaction: Transaction


async def reprocess_transaction(
    *,
    pdf_path,
    bbox: dict,
    llm,
) -> Transaction:
    """Re-extract a single transaction by cropping its bbox at 200 DPI and
    asking the vision LLM for the structured row.

    bbox is the plain dict serialized from `Transaction.source_bbox`
    (page/x/y/w/h, all numeric). A small 5px margin is added on every side
    so descenders / left-edge dollar signs aren't cropped off.

    Returns a fresh Transaction validated through the Pydantic model.
    Raises on validation failure after structured_vision_complete's retry
    policy is exhausted -- caller (UI) surfaces that to the user.
    """
    import base64

    import pymupdf

    pdf_path = str(pdf_path)
    page_number = int(bbox["page"])
    x, y = float(bbox["x"]), float(bbox["y"])
    w, h = float(bbox["w"]), float(bbox["h"])

    doc = pymupdf.open(pdf_path)
    try:
        page = doc[page_number - 1]
        rect = pymupdf.Rect(
            max(0.0, x - 5.0),
            max(0.0, y - 5.0),
            x + w + 5.0,
            y + h + 5.0,
        )
        pix = page.get_pixmap(dpi=200, clip=rect)
        png = pix.tobytes("png")
    finally:
        doc.close()

    data_url = f"data:image/png;base64,{base64.b64encode(png).decode()}"
    messages = [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": data_url}},
            {"type": "text", "text": (
                "This image shows a single row from a bank statement transactions table. "
                "Return a JSON object with field `transaction` containing: "
                "date (ISO YYYY-MM-DD), description, deposit (number or null), "
                "withdrawal (number or null), running_balance (number or null). "
                "Use null when a field is not present in the row; do not invent values."
            )},
        ],
    }]
    result, _usage = await structured_vision_complete(
        llm.zai_vision(),
        response_model=_SingleTxResponse,
        messages=messages,
        model=llm.vision_model,
        timeout_s=_WINDOW_TIMEOUT_S,
    )
    tx = result.transaction
    if tx.source_bbox is None:
        tx = tx.model_copy(update={"source_bbox": BBox(
            page=page_number, x=x, y=y, w=w, h=h,
        )})
    return tx

"""L3: Extraction engine -- header, SLIDE map-reduce, reconciliation loop."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Protocol

from bs4 import BeautifulSoup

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
    desc_hash = hashlib.md5(t.description.encode()).hexdigest()[:8]
    amt = t.deposit if t.deposit is not None else (t.withdrawal or 0)
    return f"{t.date.isoformat()}|{amt}|{desc_hash}"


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
    looks like a misaligned column artifact (e.g. an ACH reference number
    of 10+ digits pretending to be a dollar amount). Sanity threshold is
    $100M — well above any real bank-statement transaction we expect.
    """
    s = (cell or "").strip()
    if not s:
        return None
    # Parenthesis-negative convention (accountant minus).
    negative = s.startswith("(") and s.endswith(")")
    if negative:
        s = s[1:-1]
    # Reject strings that look like reference numbers: lots of digits and
    # no decimal point. Real US bank statements always print cents.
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


def _parse_transactions_table(
    table_html: str, year_hint: int | None,
) -> list[Transaction]:
    """Pull transactions out of one OCR-emitted <table>.

    Canonical column order (Ixonia layout):
        Date | Description | Deposits | Withdrawals | Balance

    When OCR misaligns cells (e.g. a description containing a long ACH
    reference number gets split into two <td>'s), we recover by anchoring
    on the last two cells: the right-most cell with a real money-looking
    value is the running balance, and the cell just before it is the
    transaction amount (deposit OR withdrawal — decided by whether the
    balance grew vs. the previous row). Rows without a valid date are
    skipped (header rows, "BEGINNING BALANCE" sentinel rows etc.).
    """
    soup = BeautifulSoup(table_html, "lxml")
    out: list[Transaction] = []
    prev_balance: Decimal | None = None
    for tr in soup.find_all("tr"):
        cells = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
        if len(cells) < 4:
            continue
        dt = _parse_date(cells[0], year_hint)
        if dt is None:
            # Could be a header row; reset running-balance anchor and continue.
            prev_balance = None
            continue

        # Canonical 5-cell layout: date | desc | dep | wd | bal
        if len(cells) == 5:
            desc = cells[1]
            deposit = _parse_amount(cells[2])
            withdrawal = _parse_amount(cells[3])
            running = _parse_amount(cells[4])
            # If canonical parse failed to find an amount but the row has
            # both a running balance and at least one non-empty middle cell
            # holding a reference-like string, fall back to anchor recovery
            # (some OCR rows shift the "Description" column into the
            # "Deposits" slot when descriptions contain long numbers).
            if (deposit is None and withdrawal is None
                    and running is not None
                    and any(cells[i].strip() for i in (2, 3))):
                amount = None
                for cand in (cells[3], cells[2]):
                    if (amt := _parse_amount(cand)) is not None:
                        amount = amt
                        break
                if amount is not None and prev_balance is not None:
                    if running >= prev_balance:
                        deposit = amount
                    else:
                        withdrawal = amount
                # Description = anything in cells[1..3] that isn't an amount.
                desc = " ".join(
                    c for c in cells[1:4]
                    if c.strip() and _parse_amount(c) is None
                ).strip()
        else:
            # Anchor-based recovery: take running balance from the
            # right-most amount-looking cell, and amount from the cell
            # just before it.
            running = _parse_amount(cells[-1])
            amount_cell = cells[-2] if len(cells) >= 2 else ""
            amount = _parse_amount(amount_cell)
            # Description = everything between date and amount.
            desc_cells = cells[1:-2] if len(cells) >= 3 else []
            desc = " ".join(c for c in desc_cells if c).strip()
            deposit, withdrawal = None, None
            if amount is not None:
                # Decide deposit vs withdrawal by running-balance direction.
                if prev_balance is not None and running is not None:
                    if running >= prev_balance:
                        deposit = amount
                    else:
                        withdrawal = amount
                else:
                    # No anchor yet — leave the amount unclassified.
                    # The reconciliation loop will surface this.
                    deposit = amount

        # Drop pure-balance lines (no deposit AND no withdrawal but with a
        # running balance) — these are the "BEGINNING BALANCE" / "Ending
        # Balance" sentinel rows.
        if deposit is None and withdrawal is None and running is not None:
            prev_balance = running
            continue
        if running is not None:
            prev_balance = running
        out.append(Transaction(
            date=dt, description=desc.strip(),
            deposit=deposit, withdrawal=withdrawal, running_balance=running,
        ))
    return out


def extract_transactions_from_html(
    span: StatementSpan,
) -> list[Transaction] | None:
    """Try to extract transactions deterministically from OCR-emitted HTML
    tables in the span. Returns None when no parseable table is found, so
    the caller can fall back to the SLIDE LLM path.
    """
    span_text = "\n".join(p.text for p in span.pages)
    tables = _find_html_tables(span_text)
    if not tables:
        return None
    year_hint = span.period_start.year if span.period_start else None
    found_any = False
    txs: list[Transaction] = []
    seen: set[str] = set()
    for table_html in tables:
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
    txs.sort(key=lambda t: (t.date, t.running_balance if t.running_balance is not None else Decimal(0)))
    logger.info("extract_transactions_from_html: %d transactions across %d table(s)", len(txs), len(tables))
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


async def extract_statement(
    span: StatementSpan,
    *,
    bank_config: BankConfig | None,
    header_llm: HeaderLLMCall,
    window_llm: WindowLLMCall,
    window: int = 30,
    overlap: int = 4,
    max_retries: int = 2,
) -> Statement:
    t_start = time.monotonic()
    logger.info(
        "extract_statement.start pages=%d account_last4=%s period=%s..%s",
        len(span.pages), span.account_last4, span.period_start, span.period_end,
    )
    header = await extract_header(span, bank_config=bank_config, llm_call=header_llm)
    logger.info("extract_statement.header_done elapsed=%.1fs", time.monotonic() - t_start)

    # Fast path: parse transactions deterministically from OCR-emitted HTML
    # tables when available. Falls through to LLM SLIDE if no parseable
    # table is found in the span.
    html_txs = extract_transactions_from_html(span)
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

    iteration = 0
    while not recon.ok and iteration < max_retries:
        iteration += 1
        logger.info("extract_statement.retry %d/%d delta=%s", iteration, max_retries, recon.delta)
        # Retry path: if we used the deterministic HTML extractor and still
        # didn't balance, switch to SLIDE for the retry — the LLM may pick
        # up rows the table parser missed (e.g. visually merged rows).
        txs = await extract_transactions(
            span, bank_config=bank_config,
            window_llm=_make_hinted_llm(window_llm, recon.delta),
            window=window, overlap=overlap,
        )
        txs = attach_bboxes(txs, span)
        recon = _compute_reconciliation(header.summary, txs, iteration=iteration)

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

"""L3: Extraction engine -- header, SLIDE map-reduce, reconciliation loop."""
from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol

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
    header = await extract_header(span, bank_config=bank_config, llm_call=header_llm)
    txs = await extract_transactions(
        span, bank_config=bank_config, window_llm=window_llm,
        window=window, overlap=overlap,
    )
    txs = attach_bboxes(txs, span)
    recon = _compute_reconciliation(header.summary, txs)
    iteration = 0
    while not recon.ok and iteration < max_retries:
        iteration += 1
        # Full reparse with delta hint injected via window_llm wrapper.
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

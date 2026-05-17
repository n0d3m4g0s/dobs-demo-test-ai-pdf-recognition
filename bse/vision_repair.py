"""Vision-LLM repair pass for OCR-missed transaction rows.

The HTML extractor closes most reconciliation gaps deterministically. The
remaining failures are cases where GLM-OCR dropped a transaction line
entirely from the rendered HTML — the missing row simply does not exist
in the IR. Recovery cannot back-solve it from running-balance arithmetic
alone because we do not have the line at all.

The repair pass renders the affected PDF page at 300 DPI and asks a
vision LLM (GLM-4.6V) to enumerate every transaction visible on that
page in a strict structured form. We then keep the additional rows the
HTML extractor missed (matched by date + running_balance) and discard
the ones it already had.

This is intentionally scoped: we only call vision when reconcile.ok is
False *and* HTML extraction produced rows. It never runs on the happy
path, so the extra latency / cost stays bounded to actual mismatches.
"""
from __future__ import annotations

import base64
import logging
from collections.abc import Awaitable, Callable
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel, Field

from bse.schemas import StatementSpan, Transaction

logger = logging.getLogger(__name__)


class _VisionTransaction(BaseModel):
    """One transaction row as the vision LLM is asked to emit it."""
    date: str = Field(description="YYYY-MM-DD")
    description: str
    deposit: Decimal | None = None
    withdrawal: Decimal | None = None
    running_balance: Decimal | None = None


class _VisionPageResult(BaseModel):
    transactions: list[_VisionTransaction]


VisionPageLLMCall = Callable[[bytes, str], Awaitable[_VisionPageResult]]
"""Signature: (png_bytes, prompt) -> _VisionPageResult"""


def _find_balance_break_page(
    txs: list[Transaction], span: StatementSpan, opening_balance: Decimal,
) -> int | None:
    """Locate the page number where the running balance first fails to
    add up. Returns the 1-indexed page number or None when the chain is
    intact (or running_balance is missing on some row).
    """
    if not txs:
        return None
    if any(t.running_balance is None for t in txs):
        return None
    prev = opening_balance
    for t in txs:
        delta = (t.deposit or Decimal(0)) - (t.withdrawal or Decimal(0))
        expected = prev + delta
        if abs(t.running_balance - expected) > Decimal("0.01"):
            # Walk the span pages and pick the one whose text contains
            # the balance we just disagreed about.
            target = f"{t.running_balance:,.2f}"
            for p in span.pages:
                if target in p.text:
                    return p.number
            # Fallback: middle of span.
            return span.pages[len(span.pages) // 2].number
        prev = t.running_balance
    return None


def _render_page_png(pdf_path: Path, page_number: int, dpi: int = 300) -> bytes:
    """Local import to avoid pulling pymupdf at module load time in tests
    that stub out the repair path entirely.
    """
    import pymupdf
    doc = pymupdf.open(str(pdf_path))
    try:
        page = doc[page_number - 1]
        pix = page.get_pixmap(dpi=dpi)
        return pix.tobytes("png")
    finally:
        doc.close()


def _make_repair_prompt(
    span: StatementSpan, page_number: int,
    known_txs_on_page: list[Transaction],
) -> str:
    known_brief = "\n".join(
        f"- {t.date.isoformat()} desc={t.description[:60]!r} "
        f"dep={t.deposit} wd={t.withdrawal} bal={t.running_balance}"
        for t in known_txs_on_page
    ) or "(none extracted by HTML pass)"
    return (
        "You are looking at one page of a US bank statement. List EVERY "
        "transaction row visible on this page, in the order shown.\n\n"
        "Return a JSON OBJECT (not a bare array) with a single key "
        '"transactions" whose value is the list. Example shape:\n'
        '{"transactions": [{"date": "...", "description": "...", '
        '"deposit": ..., "withdrawal": ..., "running_balance": ...}, ...]}\n\n'
        "Each transaction entry: date (YYYY-MM-DD, infer the year from the "
        "period below), description (verbatim, keep ACH reference numbers), "
        "deposit (the credit column), withdrawal (the debit column), and "
        "running_balance (the balance column). Use null for any cell that "
        "is blank. If no transactions are visible on this page, return "
        '{"transactions": []}.\n\n'
        f"Statement period: {span.period_start} to {span.period_end}\n\n"
        "For reference, the HTML/OCR pass already extracted these rows "
        "from this page (some may be wrong, some may be missing):\n"
        f"{known_brief}\n\n"
        "Return EVERY row you can see, not just the missing ones."
    )


async def vision_repair_span(
    span: StatementSpan,
    *,
    pdf_path: Path,
    extracted: list[Transaction],
    opening_balance: Decimal,
    vision_call: VisionPageLLMCall,
) -> list[Transaction]:
    """Run a vision-LLM repair pass when running balance is broken.

    Returns the merged transaction list (original + recovered). Recovery
    rows are matched against `extracted` by (date, running_balance) so we
    don't duplicate ones HTML already had.
    """
    break_page = _find_balance_break_page(extracted, span, opening_balance)
    if break_page is None:
        logger.info("vision_repair_span: no break page identified; nothing to repair")
        return extracted

    logger.info("vision_repair_span: repairing page %d", break_page)
    page_known = [
        t for t in extracted
        if any(
            t.running_balance is not None
            and f"{t.running_balance:,.2f}" in p.text
            and p.number == break_page
            for p in span.pages
        )
    ]
    png = _render_page_png(pdf_path, break_page, dpi=300)
    prompt = _make_repair_prompt(span, break_page, page_known)
    try:
        result = await vision_call(png, prompt)
    except Exception as e:
        logger.error("vision_repair_span: vision call failed: %s", e)
        return extracted

    # Match new rows by (date, running_balance) — that pair is unique
    # within a single statement page.
    known_keys = {
        (t.date.isoformat(), t.running_balance) for t in extracted
        if t.running_balance is not None
    }
    added: list[Transaction] = []
    from datetime import date as _date
    for v in result.transactions:
        try:
            d = _date.fromisoformat(v.date)
        except ValueError:
            continue
        key = (d.isoformat(), v.running_balance)
        if key in known_keys:
            continue
        if v.deposit is None and v.withdrawal is None:
            continue
        added.append(Transaction(
            date=d, description=v.description,
            deposit=v.deposit, withdrawal=v.withdrawal,
            running_balance=v.running_balance,
        ))
    logger.info("vision_repair_span: added %d transactions", len(added))
    merged = list(extracted) + added
    merged.sort(key=lambda t: t.date)
    return merged

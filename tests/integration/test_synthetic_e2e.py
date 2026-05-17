"""End-to-end test on a reportlab-generated synthetic PDF with stub LLMs.

Goal of this test is to verify the wiring -- ingest -> segment -> extract ->
reconciliation -- end to end without touching any external API. The stub
header_llm / window_llm return hand-crafted data, so a green run proves that
each layer correctly consumes the previous layer's output, not that the LLM
got the right answer.
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from reportlab.pdfgen import canvas

from bse.extract_engine import extract_statement
from bse.ingest import ingest_document
from bse.schemas import Account, Period, Summary, Transaction
from bse.segment import segment_bundle


@pytest.fixture()
def synthetic_pdf(tmp_path: Path) -> Path:
    """A tiny but valid statement: header anchors, a 2-row table, footer."""
    p = tmp_path / "synth.pdf"
    c = canvas.Canvas(str(p))
    c.setFont("Helvetica", 12)
    # Enough words on page 1 to clear the >=30-word threshold in
    # bse.ingest._text_layer_is_good so the cascade stays on text_layer.
    lines = [
        "Demo Bank Account Statement",
        "Account ending in 0001",
        "Statement period 01/01/2025 to 01/31/2025",
        "Beginning Balance as of 01/01/2025 500.00",
        "MISCELLANEOUS DEBITS AND CREDITS",
        "Date Description Deposits Withdrawals Balance",
        "Jan 01 SALARY PAYMENT 100.00 600.00",
        "Jan 02 SERVICE FEE 40.00 560.00",
        "Ending Balance as of 01/31/2025 560.00",
        "End of statement, page 1 of 1",
    ]
    y = 740
    for line in lines:
        c.drawString(72, y, line)
        y -= 20
    c.showPage()
    c.save()
    return p


@pytest.mark.asyncio
async def test_synthetic_e2e_reconciles(synthetic_pdf: Path):
    """Pipeline produces one reconciled Statement with two transactions."""
    doc = ingest_document(synthetic_pdf)
    assert len(doc.pages) >= 1
    assert doc.pages[0].source == "text_layer", (
        "synthetic PDF should pass the text-layer threshold; if this flips to "
        "OCR/vision the test would hit real LLMs"
    )

    spans = await segment_bundle(doc, llm_fallback=None)
    assert len(spans) >= 1, "anchor-based segmenter should detect the statement"
    span = spans[0]

    async def header_llm(_prompt):
        return Account(
            bank="Demo Bank",
            account_last4="0001",
            period=Period(start=date(2025, 1, 1), end=date(2025, 1, 31)),
        ), Summary(
            beginning_balance=Decimal("500"),
            ending_balance=Decimal("560"),
            deposits_total=Decimal("100"),
            deposits_count=1,
            withdrawals_total=Decimal("40"),
            withdrawals_count=1,
        )

    async def window_llm(_prompt):
        return [
            Transaction(
                date=date(2025, 1, 1), description="SALARY PAYMENT",
                deposit=Decimal("100"), withdrawal=None,
                running_balance=Decimal("600"),
            ),
            Transaction(
                date=date(2025, 1, 2), description="SERVICE FEE",
                deposit=None, withdrawal=Decimal("40"),
                running_balance=Decimal("560"),
            ),
        ]

    stmt = await extract_statement(
        span, bank_config=None,
        header_llm=header_llm, window_llm=window_llm,
    )

    assert stmt.reconciliation.ok is True
    assert stmt.reconciliation.delta == Decimal("0")
    assert len(stmt.transactions) == 2
    assert stmt.summary.beginning_balance == Decimal("500")
    assert stmt.summary.ending_balance == Decimal("560")
    assert stmt.account.account_last4 == "0001"

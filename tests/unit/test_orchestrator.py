from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from bse.orchestrator import StatementExtractionAgent
from bse.schemas import (
    Account, Document, Page, Period, Reconciliation, Statement, StatementSpan,
    Summary, Transaction,
)


def _stub_extract(span: StatementSpan) -> Statement:
    return Statement(
        account=Account(
            bank="Ixonia Bank", account_last4=span.account_last4 or "0000",
            period=Period(start=span.period_start or date(2025, 1, 1),
                          end=span.period_end or date(2025, 1, 31)),
        ),
        summary=Summary(
            beginning_balance=Decimal("500"), ending_balance=Decimal("500"),
            deposits_total=Decimal("0"), deposits_count=0,
            withdrawals_total=Decimal("0"), withdrawals_count=0,
        ),
        transactions=[],
        reconciliation=Reconciliation(ok=True, delta=Decimal("0"), iterations=0),
        confidence=1.0,
    )


@pytest.mark.asyncio
async def test_orchestrator_runs_pipeline(text_pdf_path: Path):
    agent = StatementExtractionAgent.for_test(per_statement=_stub_extract)
    result = await agent.run(text_pdf_path)
    assert result.bundle is False
    assert len(result.statements) == 1

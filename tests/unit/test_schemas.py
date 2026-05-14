from decimal import Decimal
from datetime import date

from bse.schemas import (
    Account, BBox, Document, Page, Period, Reconciliation, Statement, Summary,
    Transaction, WordBBox,
)
import pytest


def test_page_round_trip():
    p = Page(
        number=1,
        text="hello world",
        words=[WordBBox(text="hello", page=1, x=0.0, y=0.0, w=10.0, h=2.0)],
        source="text_layer",
        confidence=1.0,
    )
    assert p.model_dump()["source"] == "text_layer"


def test_document_holds_pages():
    p = Page(number=1, text="", words=[], source="ocr", confidence=0.8)
    d = Document(pages=[p], md5="abc")
    assert d.md5 == "abc"
    assert d.pages[0].number == 1


def _make_summary(b: str, e: str, dt: str, dc: int, wt: str, wc: int) -> Summary:
    return Summary(
        beginning_balance=Decimal(b),
        ending_balance=Decimal(e),
        deposits_total=Decimal(dt),
        deposits_count=dc,
        withdrawals_total=Decimal(wt),
        withdrawals_count=wc,
    )


def _t(d: str, dep: str | None, wd: str | None) -> Transaction:
    return Transaction(
        date=date.fromisoformat(d),
        description="x",
        deposit=Decimal(dep) if dep else None,
        withdrawal=Decimal(wd) if wd else None,
    )


def _stmt(txs: list[Transaction], summary: Summary) -> Statement:
    return Statement(
        account=Account(
            bank="X Bank",
            account_last4="0001",
            period=Period(start=date(2025, 1, 1), end=date(2025, 1, 31)),
        ),
        summary=summary,
        transactions=txs,
        reconciliation=Reconciliation(ok=True, delta=Decimal("0"), iterations=0, reason=None),
        confidence=1.0,
    )


def test_reconcile_passes_when_balanced():
    s = _stmt(
        [_t("2025-01-01", "100", None), _t("2025-01-02", None, "40")],
        _make_summary("500", "560", "100", 1, "40", 1),
    )
    assert s.reconciliation.ok is True


def test_reconcile_fails_on_imbalance():
    with pytest.raises(ValueError, match="Balance equation off"):
        _stmt(
            [_t("2025-01-01", "100", None)],
            _make_summary("500", "999", "100", 1, "0", 0),
        )


def test_transaction_allows_optional_bbox_and_running_balance():
    t = Transaction(
        date=date(2025, 1, 1),
        description="x",
        deposit=Decimal("10"),
        withdrawal=None,
        running_balance=Decimal("510"),
        source_bbox=BBox(page=1, x=1, y=1, w=1, h=1),
        redacted=False,
    )
    assert t.source_bbox.page == 1


def test_statement_unvalidated_skips_reconcile_check():
    # An imbalanced Statement should be constructable when we want to surface
    # reconciliation.ok=False without throwing.
    s = Statement.unvalidated(
        account=Account(
            bank="X", account_last4="0001",
            period=Period(start=date(2025, 1, 1), end=date(2025, 1, 31)),
        ),
        summary=_make_summary("500", "999", "0", 0, "0", 0),
        transactions=[],
        reconciliation=Reconciliation(
            ok=False, delta=Decimal("-499"), iterations=2, reason="exhausted retries"
        ),
        confidence=0.3,
    )
    assert s.reconciliation.ok is False
    assert s.summary.ending_balance == Decimal("999")

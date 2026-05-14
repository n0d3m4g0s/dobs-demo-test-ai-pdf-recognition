from decimal import Decimal
from datetime import date

from bse.schemas import (
    Account, BBox, Document, Page, Period, Reconciliation, Statement, Summary,
    Transaction, WordBBox,
)
from bse.schemas import (
    BankConfig, BankConfigCandidate, DetectedSpan, ExtractionResult,
    SegmentationResult, StatementSpan,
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


def test_statement_span_minimal():
    page = Page(number=1, text="", words=[], source="text_layer", confidence=1.0)
    span = StatementSpan(
        pages=[page],
        account_last4="4664",
        period_start=date(2025, 4, 1),
        period_end=date(2025, 4, 30),
        bank_name="Ixonia Bank",
        detection_method="anchor",
    )
    assert span.detection_method == "anchor"


def test_bank_config_loads_from_dict():
    cfg = BankConfig.model_validate({
        "name": "Ixonia Bank",
        "aliases": ["Ixonia"],
        "detection": {"required_tokens": ["Ixonia Bank"], "account_format": "XXXXXX####"},
        "period": {"date_format": "%m/%d/%Y",
                   "period_anchors": {"start": "Beginning Balance as of",
                                      "end": "Ending Balance as of"}},
        "table": {
            "section_anchors": {"transactions": ["MISCELLANEOUS DEBITS & CREDITS"]},
            "columns": {"date": ["Date"], "description": ["Description"],
                        "deposit": ["Deposits"], "withdrawal": ["Withdrawals"],
                        "balance": ["Balance"]},
            "date_in_description": False,
        },
        "currency": {"default": "USD", "symbol": "$"},
    })
    assert cfg.name == "Ixonia Bank"


def test_extraction_result_round_trip():
    page = Page(number=1, text="", words=[], source="text_layer", confidence=1.0)
    stmt = _stmt(
        [_t("2025-01-01", "100", None), _t("2025-01-02", None, "40")],
        _make_summary("500", "560", "100", 1, "40", 1),
    )
    er = ExtractionResult(
        statements=[stmt],
        bundle=False,
        document_md5="abc",
        total_pages=1,
        total_extraction_seconds=1.0,
        total_cost_usd=0.01,
    )
    assert er.bundle is False

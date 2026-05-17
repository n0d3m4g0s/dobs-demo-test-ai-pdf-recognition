from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from bse.extract_engine import (
    attach_bboxes,
    extract_header,
    extract_statement,
    extract_transactions,
    find_first_balance_break,
    slide_windows,
)
from bse.schemas import (
    Account,
    BBox,
    Page,
    Period,
    StatementSpan,
    Summary,
    Transaction,
    WordBBox,
)


def _span(text: str) -> StatementSpan:
    p = Page(number=1, text=text, words=[], source="text_layer", confidence=1.0)
    return StatementSpan(pages=[p])


@pytest.mark.asyncio
async def test_extract_header_calls_llm_and_returns_account_summary():
    captured = {}

    class _Fake:
        async def __call__(self, prompt: str):
            captured["prompt"] = prompt
            return Account(
                bank="Ixonia Bank",
                account_last4="4664",
                period=Period(start=date(2025, 4, 1), end=date(2025, 4, 30)),
            ), Summary(
                beginning_balance=Decimal("597068.70"),
                ending_balance=Decimal("509121.59"),
                deposits_total=Decimal("1214254.05"),
                deposits_count=81,
                withdrawals_total=Decimal("1302201.16"),
                withdrawals_count=111,
            )

    header = await extract_header(_span("Beginning Balance as of 04/01/2025"),
                                  bank_config=None, llm_call=_Fake())
    assert header.account.account_last4 == "4664"
    assert header.summary.deposits_count == 81
    assert "Beginning Balance" in captured["prompt"]


def test_slide_windows_basic():
    lines = [f"line {i}" for i in range(10)]
    windows = slide_windows(lines, window=4, overlap=1)
    # 10 lines, window=4, step=3 -> windows of [0:4], [3:7], [6:10]
    assert [w[0] for w in windows] == ["line 0", "line 3", "line 6"]
    assert [len(w) for w in windows] == [4, 4, 4]


def test_slide_windows_handles_short_input():
    lines = ["a", "b", "c"]
    assert slide_windows(lines, window=10, overlap=2) == [["a", "b", "c"]]


def test_slide_windows_validates_overlap():
    with pytest.raises(ValueError):
        slide_windows(["a", "b"], window=5, overlap=5)


@pytest.mark.asyncio
async def test_extract_transactions_calls_window_llm_and_merges():
    span = _span(
        "MISCELLANEOUS DEBITS & CREDITS\n"
        "Date Description Deposits Withdrawals Balance\n"
        "Apr 01 PAYMENT 1809.28 598877.98\n"
        "Apr 02 DEPOSIT 7075.60 605953.58\n"
    )
    call_count = 0

    async def fake_window_llm(prompt: str):
        nonlocal call_count
        call_count += 1
        return [
            Transaction(
                date=date(2025, 4, 1), description="PAYMENT",
                deposit=Decimal("1809.28"), withdrawal=None,
            ),
            Transaction(
                date=date(2025, 4, 2), description="DEPOSIT",
                deposit=Decimal("7075.60"), withdrawal=None,
            ),
        ]

    txs = await extract_transactions(
        span, bank_config=None, window_llm=fake_window_llm,
        window=30, overlap=4,
    )
    assert call_count >= 1
    assert [t.description for t in txs] == ["PAYMENT", "DEPOSIT"]


def test_attach_bboxes_finds_matching_word_line():
    page = Page(
        number=2,
        text="Apr 01 PAYMENT 1809.28",
        words=[
            WordBBox(text="Apr", page=2, x=10, y=100, w=20, h=10),
            WordBBox(text="01", page=2, x=35, y=100, w=15, h=10),
            WordBBox(text="PAYMENT", page=2, x=55, y=100, w=70, h=10),
            WordBBox(text="1809.28", page=2, x=200, y=100, w=50, h=10),
        ],
        source="text_layer", confidence=1.0,
    )
    span = StatementSpan(pages=[page])
    tx = Transaction(date=date(2025, 4, 1), description="PAYMENT",
                     deposit=Decimal("1809.28"), withdrawal=None)
    result = attach_bboxes([tx], span)
    assert result[0].source_bbox is not None
    assert result[0].source_bbox.page == 2


@pytest.mark.asyncio
async def test_extract_statement_succeeds_first_try():
    span = _span("...")

    async def header_llm(prompt):
        return Account(
            bank="X", account_last4="0001",
            period=Period(start=date(2025, 1, 1), end=date(2025, 1, 31)),
        ), Summary(
            beginning_balance=Decimal("500"), ending_balance=Decimal("560"),
            deposits_total=Decimal("100"), deposits_count=1,
            withdrawals_total=Decimal("40"), withdrawals_count=1,
        )

    async def window_llm(prompt):
        return [
            Transaction(date=date(2025, 1, 1), description="A",
                        deposit=Decimal("100"), withdrawal=None),
            Transaction(date=date(2025, 1, 2), description="B",
                        deposit=None, withdrawal=Decimal("40")),
        ]

    stmt = await extract_statement(span, bank_config=None,
                                   header_llm=header_llm, window_llm=window_llm)
    assert stmt.reconciliation.ok is True
    assert stmt.reconciliation.iterations == 0


@pytest.mark.asyncio
async def test_extract_statement_marks_unreconciled_after_retries():
    span = _span("...")
    bad_summary = Summary(
        beginning_balance=Decimal("500"), ending_balance=Decimal("999"),
        deposits_total=Decimal("100"), deposits_count=1,
        withdrawals_total=Decimal("40"), withdrawals_count=1,
    )

    async def header_llm(prompt):
        return Account(
            bank="X", account_last4="0001",
            period=Period(start=date(2025, 1, 1), end=date(2025, 1, 31)),
        ), bad_summary

    calls = 0

    async def window_llm(prompt):
        nonlocal calls
        calls += 1
        return [Transaction(date=date(2025, 1, 1), description="A",
                            deposit=Decimal("100"), withdrawal=None)]

    stmt = await extract_statement(span, bank_config=None,
                                   header_llm=header_llm, window_llm=window_llm,
                                   max_retries=2)
    assert stmt.reconciliation.ok is False
    assert stmt.reconciliation.iterations == 2
    # window_llm called once initially + 2 retries = 3 times
    assert calls == 3


def test_find_first_balance_break_returns_none_when_consistent():
    txs = [
        Transaction(date=date(2025, 1, 1), description="A",
                    deposit=Decimal("100"), withdrawal=None,
                    running_balance=Decimal("600")),
        Transaction(date=date(2025, 1, 2), description="B",
                    deposit=None, withdrawal=Decimal("40"),
                    running_balance=Decimal("560")),
    ]
    assert find_first_balance_break(txs, opening=Decimal("500")) is None


def test_find_first_balance_break_locates_break():
    txs = [
        Transaction(date=date(2025, 1, 1), description="A",
                    deposit=Decimal("100"), withdrawal=None,
                    running_balance=Decimal("600")),
        Transaction(date=date(2025, 1, 2), description="B",
                    deposit=Decimal("50"), withdrawal=None,
                    running_balance=Decimal("700")),  # should be 650
    ]
    idx = find_first_balance_break(txs, opening=Decimal("500"))
    assert idx == 1


def test_find_first_balance_break_returns_none_when_balance_missing():
    txs = [
        Transaction(date=date(2025, 1, 1), description="A",
                    deposit=Decimal("100"), withdrawal=None),
    ]
    assert find_first_balance_break(txs, opening=Decimal("500")) is None


@pytest.mark.asyncio
async def test_extract_transactions_dedups_duplicate_across_windows():
    """When a transaction appears in two overlapping windows, only one survives."""
    span = _span(
        "MISCELLANEOUS DEBITS & CREDITS\n"
        + "\n".join(f"row {i}" for i in range(100))  # long enough to force multiple windows
    )
    duplicate_tx = Transaction(
        date=date(2025, 4, 1), description="DUPLICATE",
        deposit=Decimal("100.00"), withdrawal=None,
    )

    async def window_llm_returns_same_tx(prompt: str):
        return [duplicate_tx]

    txs = await extract_transactions(
        span, bank_config=None, window_llm=window_llm_returns_same_tx,
        window=30, overlap=4,
    )
    # Multiple windows -> multiple invocations -> single deduped result.
    assert len(txs) == 1
    assert txs[0].description == "DUPLICATE"


# ---- HTML table extractor ---------------------------------------------------

from bse.extract_engine import (
    _parse_amount,
    _parse_date,
    extract_transactions_from_html,
)


def test_parse_amount_handles_commas_and_dollar():
    assert _parse_amount("1,809.28") == Decimal("1809.28")
    assert _parse_amount("$1,809.28") == Decimal("1809.28")
    assert _parse_amount("") is None
    assert _parse_amount("(20.50)") == Decimal("-20.50")
    assert _parse_amount("$0.00") == Decimal("0.00")


def test_parse_date_handles_us_and_short_month():
    assert _parse_date("Apr 01", year_hint=2025) == date(2025, 4, 1)
    assert _parse_date("04/01/2025", year_hint=None) == date(2025, 4, 1)
    assert _parse_date("2025-04-01", year_hint=None) == date(2025, 4, 1)
    assert _parse_date("", year_hint=2025) is None
    assert _parse_date("nonsense", year_hint=2025) is None


def test_extract_transactions_from_html_parses_ixonia_style_table():
    page_text = (
        "## MISCELLANEOUS DEBITS & CREDITS\n\n"
        '<table><thead><tr><th>Date</th><th>Description</th><th>Deposits</th>'
        '<th>Withdrawals</th><th>Balance</th></tr></thead><tbody>'
        '<tr><td>Apr 01</td><td>BEGINNING BALANCE</td><td></td><td></td>'
        '<td>$597,068.70</td></tr>'
        '<tr><td>Apr 01</td><td>AIRLINEHYD VENDOR PMT</td><td>1,809.28</td>'
        '<td></td><td>598,877.98</td></tr>'
        '<tr><td>Apr 01</td><td>MID ATLANTIC TR</td><td></td><td>1,852.51</td>'
        '<td>611,134.39</td></tr>'
        "</tbody></table>"
    )
    page = Page(number=1, text=page_text, words=[], source="ocr", confidence=0.85)
    span = StatementSpan(pages=[page], period_start=date(2025, 4, 1),
                         period_end=date(2025, 4, 30))
    txs = extract_transactions_from_html(span)
    assert txs is not None
    # BEGINNING BALANCE row has no deposit/withdrawal -> skipped.
    assert len(txs) == 2
    assert txs[0].date == date(2025, 4, 1)
    assert txs[0].description == "AIRLINEHYD VENDOR PMT"
    assert txs[0].deposit == Decimal("1809.28")
    assert txs[0].withdrawal is None
    assert txs[0].running_balance == Decimal("598877.98")
    assert txs[1].withdrawal == Decimal("1852.51")


def test_extract_transactions_from_html_returns_none_when_no_table():
    page = Page(number=1, text="just some plain text, no tables here.",
                words=[], source="ocr", confidence=0.85)
    span = StatementSpan(pages=[page])
    assert extract_transactions_from_html(span) is None


def test_extract_transactions_from_html_skips_non_transaction_table():
    """A summary table (Balance Summary) should not be parsed as transactions."""
    page_text = (
        '<table><tr><td>Beginning Balance as of 04/01/2025</td><td>$597,068.70</td></tr>'
        '<tr><td>Ending Balance as of 04/30/2025</td><td>$509,121.59</td></tr></table>'
    )
    page = Page(number=1, text=page_text, words=[], source="ocr", confidence=0.85)
    span = StatementSpan(pages=[page])
    # No header tokens (date/description/deposit/...): returns None.
    assert extract_transactions_from_html(span) is None


def test_extract_transactions_from_html_recovers_dropped_balance_column():
    """OCR sometimes drops the balance cell, shifting the amount into the
    balance slot. The recovery pass should use the surrounding running
    balances to infer the missing amount and direction (deposit/withdrawal).

    Synthetic scenario mirrors the Ixonia Apr 24 Apr 24 break:
    - row N-1 balance:   1000.00
    - row N (broken):    desc only, amount-in-balance-slot = 100.00
    - row N+1 balance:   850.00, with explicit wd=50.00
    => row N must be inferred as withdrawal=100.00 (1000 - 100 - 50 = 850).
    """
    page_text = (
        '<table><thead><tr><th>Date</th><th>Description</th><th>Deposits</th>'
        '<th>Withdrawals</th><th>Balance</th></tr></thead><tbody>'
        # anchor row before break: balance=1000.00, wd=200.00
        '<tr><td>Apr 24</td><td>ANCHOR PRE</td><td></td><td>200.00</td>'
        '<td>1,000.00</td></tr>'
        # broken row: OCR dropped balance cell, so wd=100.00 lives where
        # balance "should" be; deposits AND withdrawals slots are empty.
        '<tr><td>Apr 24</td><td>BROKEN DESC PAYABLES 1452496195</td>'
        '<td></td><td></td><td>100.00</td></tr>'
        # next anchor: balance=850.00, wd=50.00
        '<tr><td>Apr 24</td><td>ANCHOR POST</td><td></td><td>50.00</td>'
        '<td>850.00</td></tr>'
        "</tbody></table>"
    )
    page = Page(number=1, text=page_text, words=[], source="ocr", confidence=0.85)
    span = StatementSpan(pages=[page], period_start=date(2025, 4, 1),
                         period_end=date(2025, 4, 30))
    txs = extract_transactions_from_html(span)
    assert txs is not None
    assert len(txs) == 3
    broken = txs[1]
    assert broken.deposit is None
    assert broken.withdrawal == Decimal("100.00")
    assert broken.running_balance == Decimal("900.00")  # 1000 - 100
    assert "BROKEN DESC" in broken.description


def test_extract_transactions_from_html_recovers_dropped_balance_as_deposit():
    """Same recovery but the broken row is a deposit (balance grew)."""
    page_text = (
        '<table><thead><tr><th>Date</th><th>Description</th><th>Deposits</th>'
        '<th>Withdrawals</th><th>Balance</th></tr></thead><tbody>'
        '<tr><td>Apr 24</td><td>ANCHOR PRE</td><td></td><td>0.00</td>'
        '<td>1,000.00</td></tr>'
        # broken: amount-in-balance-slot, no dep/wd, but balance grows
        '<tr><td>Apr 24</td><td>INCOMING WIRE</td><td></td><td></td>'
        '<td>500.00</td></tr>'
        '<tr><td>Apr 24</td><td>ANCHOR POST</td><td></td><td>0.00</td>'
        '<td>1,500.00</td></tr>'
        "</tbody></table>"
    )
    page = Page(number=1, text=page_text, words=[], source="ocr", confidence=0.85)
    span = StatementSpan(pages=[page], period_start=date(2025, 4, 1),
                         period_end=date(2025, 4, 30))
    txs = extract_transactions_from_html(span)
    assert txs is not None
    assert len(txs) == 3
    broken = txs[1]
    assert broken.deposit == Decimal("500.00")
    assert broken.withdrawal is None
    assert broken.running_balance == Decimal("1500.00")


def test_extract_transactions_from_html_recovers_two_consecutive_broken_rows():
    """Two broken rows in a row: their amounts must sum to (prev - next)
    and recovery should still attribute each amount correctly because the
    individual values are unambiguous (the OCR'd "balance" slot already
    holds each row's amount).

    Mirrors the actual Ixonia Apr 24 break exactly.
    """
    page_text = (
        '<table><thead><tr><th>Date</th><th>Description</th><th>Deposits</th>'
        '<th>Withdrawals</th><th>Balance</th></tr></thead><tbody>'
        '<tr><td>Apr 24</td><td>ANCHOR PRE</td><td></td><td>0.00</td>'
        '<td>527,271.88</td></tr>'
        '<tr><td>Apr 24</td><td>HANNA</td><td>PAYABLES 1452496195</td><td></td>'
        '<td>10,421.06</td></tr>'
        '<tr><td>Apr 24</td><td></td><td>PAYABLES 1452496195</td><td></td>'
        '<td>20,201.15</td></tr>'
        '<tr><td>Apr 24</td><td>ANCHOR POST</td><td></td><td>39,381.32</td>'
        '<td>457,268.35</td></tr>'
        "</tbody></table>"
    )
    page = Page(number=1, text=page_text, words=[], source="ocr", confidence=0.85)
    span = StatementSpan(pages=[page], period_start=date(2025, 4, 1),
                         period_end=date(2025, 4, 30))
    txs = extract_transactions_from_html(span)
    assert txs is not None
    assert len(txs) == 4
    # Recovered withdrawals
    recovered = [t for t in txs if "PAYABLES" in t.description]
    assert len(recovered) == 2
    assert recovered[0].withdrawal == Decimal("10421.06")
    assert recovered[1].withdrawal == Decimal("20201.15")
    # Balance arithmetic must close
    total_wd = sum(t.withdrawal or Decimal(0) for t in txs)
    assert (Decimal("527271.88") - total_wd) == Decimal("457268.35")


def test_extract_transactions_from_html_attaches_bbox_when_region_present():
    """When the page came from GLM-OCR, its <table> region is in page.words.
    Every parsed Transaction should carry a source_bbox derived from the
    region (converted to PDF points) and split per-row by uniform height.
    """
    from bse.extract_engine import extract_transactions_from_html

    table_html = (
        '<table><tr><th>Date</th><th>Description</th>'
        '<th>Deposits</th><th>Withdrawals</th><th>Balance</th></tr>'
        '<tr><td>Apr 01</td><td>PAY</td><td>100.00</td><td></td><td>600.00</td></tr>'
        '<tr><td>Apr 02</td><td>FEE</td><td></td><td>40.00</td><td>560.00</td></tr>'
        "</table>"
    )
    # GLM-OCR layout: one WordBBox per region. Coordinates in PNG pixels at
    # 200 DPI. Table region: 200..1400 px wide, 300..500 px tall (200 px tall).
    region = WordBBox(text=table_html, page=3, x=200, y=300, w=1200, h=200)
    page = Page(
        number=3, text=table_html, words=[region],
        source="ocr", confidence=0.85,
    )
    span = StatementSpan(pages=[page],
                         period_start=date(2025, 4, 1), period_end=date(2025, 4, 30))
    txs = extract_transactions_from_html(span)

    assert txs is not None and len(txs) == 2
    # Both rows should have a bbox now.
    assert all(t.source_bbox is not None for t in txs)
    # Page propagated.
    assert {t.source_bbox.page for t in txs} == {3}
    # X / W converted to PDF points: 200 px * 72 / 200 = 72 pt; 1200 -> 432 pt.
    for t in txs:
        assert abs(t.source_bbox.x - 72.0) < 0.01
        assert abs(t.source_bbox.w - 432.0) < 0.01
    # Row height: total 200 px / 2 rows = 100 px = 36 pt. Rows stack
    # at y0=300/0 (108 pt) and y1=400 px (144 pt).
    sorted_txs = sorted(txs, key=lambda t: t.date)
    assert abs(sorted_txs[0].source_bbox.y - 108.0) < 0.01
    assert abs(sorted_txs[1].source_bbox.y - 144.0) < 0.01
    assert all(abs(t.source_bbox.h - 36.0) < 0.01 for t in txs)


def test_extract_transactions_from_html_leaves_bbox_none_when_no_region():
    """PyMuPDF text-layer pages have no per-region words — every WordBBox
    is a single token, none of them carry the <table> wrapper. The parser
    must still extract transactions, just without bbox attachment."""
    from bse.extract_engine import extract_transactions_from_html

    table_html = (
        '<table><tr><th>Date</th><th>Description</th>'
        '<th>Deposits</th><th>Withdrawals</th><th>Balance</th></tr>'
        '<tr><td>Apr 01</td><td>PAY</td><td>100.00</td><td></td><td>600.00</td></tr>'
        "</table>"
    )
    page = Page(
        number=1, text=table_html, words=[],
        source="text_layer", confidence=1.0,
    )
    span = StatementSpan(pages=[page],
                         period_start=date(2025, 4, 1), period_end=date(2025, 4, 30))
    txs = extract_transactions_from_html(span)

    assert txs is not None and len(txs) == 1
    assert txs[0].source_bbox is None


def test_extract_summary_from_html_parses_balance_summary_table():
    """The Balance Summary block in OCR HTML carries every summary field
    we need: beginning / ending balance and deposit / withdrawal totals
    with their counts. Parse it deterministically — the LLM is only a
    fallback when this regex pass fails."""
    from bse.extract_engine import extract_summary_from_html
    page_text = (
        "## Balance Summary\n\n"
        '<table border="1">'
        '<tr><td>Beginning Balance as of 04/01/2025</td><td>$597,068.70</td></tr>'
        '<tr><td>+ Deposits and Credits(81)</td><td>$1,214,254.05</td></tr>'
        '<tr><td>- Withdrawals and Debits(111)</td><td>$1,302,201.16</td></tr>'
        '<tr><td>Ending Balance as of 04/30/2025</td><td>$509,121.59</td></tr>'
        '</table>'
    )
    page = Page(number=1, text=page_text, words=[], source="ocr", confidence=0.85)
    span = StatementSpan(pages=[page])
    s = extract_summary_from_html(span)
    assert s is not None
    assert s.beginning_balance == Decimal("597068.70")
    assert s.ending_balance == Decimal("509121.59")
    assert s.deposits_total == Decimal("1214254.05")
    assert s.deposits_count == 81
    assert s.withdrawals_total == Decimal("1302201.16")
    assert s.withdrawals_count == 111


def test_extract_summary_from_html_handles_space_before_count():
    """OCR sometimes adds a space: 'Deposits and Credits (81)' instead of '(81)'."""
    from bse.extract_engine import extract_summary_from_html
    page_text = (
        '<table>'
        '<tr><td>Beginning Balance as of 08/01/2024</td><td>$279,107.10</td></tr>'
        '<tr><td>+ Deposits and Credits (83)</td><td>$1,178,227.39</td></tr>'
        '<tr><td>- Withdrawals and Debits (88)</td><td>$939,801.97</td></tr>'
        '<tr><td>Ending Balance as of 08/31/2024</td><td>$517,532.52</td></tr>'
        '</table>'
    )
    page = Page(number=1, text=page_text, words=[], source="ocr", confidence=0.85)
    span = StatementSpan(pages=[page])
    s = extract_summary_from_html(span)
    assert s is not None
    assert s.deposits_count == 83
    assert s.withdrawals_count == 88


def test_extract_summary_from_html_returns_none_without_table():
    from bse.extract_engine import extract_summary_from_html
    page = Page(number=1, text="no summary table here", words=[],
                source="ocr", confidence=0.85)
    span = StatementSpan(pages=[page])
    assert extract_summary_from_html(span) is None


@pytest.mark.asyncio
async def test_disable_html_fastpath_env_skips_summary_shortcut(monkeypatch):
    """When BSE_DISABLE_HTML_FASTPATH=1, extract_statement should NOT
    return the HTML-derived summary even if extract_summary_from_html
    returns a non-None value; it should fall through to header_llm."""
    from bse import extract_engine as ee

    fake_summary = Summary(
        beginning_balance=Decimal(100), ending_balance=Decimal(100),
        deposits_total=Decimal(0), deposits_count=0,
        withdrawals_total=Decimal(0), withdrawals_count=0,
    )

    monkeypatch.setenv("BSE_DISABLE_HTML_FASTPATH", "1")
    monkeypatch.setattr(ee, "extract_summary_from_html", lambda span: fake_summary)
    monkeypatch.setattr(ee, "extract_transactions_from_html", lambda span: [])

    called = {"header_llm": 0}

    async def fake_header_llm(prompt):
        called["header_llm"] += 1
        return (
            Account(
                bank="X", account_last4="1",
                period=Period(start=date(2026, 1, 1), end=date(2026, 1, 31)),
            ),
            fake_summary,
        )

    span = StatementSpan(
        pages=[Page(number=1, text="x", words=[], source="ocr", confidence=1.0)],
        bank_name="X", account_last4="1",
    )

    async def window_llm(_p):
        return []

    await ee.extract_statement(
        span, bank_config=None,
        header_llm=fake_header_llm, window_llm=window_llm,
    )
    assert called["header_llm"] == 1


def test_extract_transactions_from_html_skips_recovery_when_ambiguous():
    """If we can't find a balance anchor after the broken row, leave the
    row with no inferred amount (will surface via reconciliation.ok=False).
    """
    page_text = (
        '<table><thead><tr><th>Date</th><th>Description</th><th>Deposits</th>'
        '<th>Withdrawals</th><th>Balance</th></tr></thead><tbody>'
        '<tr><td>Apr 24</td><td>ANCHOR PRE</td><td></td><td>0.00</td>'
        '<td>1,000.00</td></tr>'
        # broken row with no post-anchor: arithmetic is undefined
        '<tr><td>Apr 24</td><td>BROKEN</td><td></td><td></td>'
        '<td>100.00</td></tr>'
        "</tbody></table>"
    )
    page = Page(number=1, text=page_text, words=[], source="ocr", confidence=0.85)
    span = StatementSpan(pages=[page], period_start=date(2025, 4, 1),
                         period_end=date(2025, 4, 30))
    txs = extract_transactions_from_html(span)
    # broken row should NOT be silently emitted with a wrong direction;
    # either omitted, or emitted with deposit=withdrawal=None.
    assert txs is not None
    broken = [t for t in txs if t.description == "BROKEN"]
    if broken:
        assert broken[0].deposit is None and broken[0].withdrawal is None


@pytest.mark.asyncio
async def test_extract_statement_preserves_partial_on_unexpected_retry_exception():
    """Если retry loop бросает неожиданное исключение (тип НЕ в narrow except),
    extract_statement должен вернуть Statement.unvalidated с уже собранным
    summary и txs из HTML fast-path, а не пробросить наружу. Иначе orchestrator
    sentinel перезаписал бы partial result нулями.

    Регрессия от mai 2026: один live run sid=2 потерял summary=509121.59 ->
    summary=0 потому что timeout/unexpected exception в retry loop пробрасывался
    наружу и хватался orchestrator-sentinel'ом.
    """
    from bse.extract_engine import extract_statement

    summary_html = (
        '<table>'
        '<tr><td>Beginning Balance</td><td></td><td>1000.00</td></tr>'
        '<tr><td>Deposits and Credits (2)</td><td></td><td>500.00</td></tr>'
        '<tr><td>Withdrawals and Debits (1)</td><td></td><td>200.00</td></tr>'
        '<tr><td>Ending Balance</td><td></td><td>1299.00</td></tr>'
        '</table>'
    )
    tx_html = (
        '<table>'
        '<tr><th>Date</th><th>Description</th><th>Deposits</th><th>Withdrawals</th><th>Balance</th></tr>'
        '<tr><td>Apr 01</td><td>DEPOSIT 1</td><td>300.00</td><td></td><td>1300.00</td></tr>'
        '<tr><td>Apr 02</td><td>WD 1</td><td></td><td>200.00</td><td>1100.00</td></tr>'
        '<tr><td>Apr 03</td><td>DEPOSIT 2</td><td>200.00</td><td></td><td>1299.00</td></tr>'
        '</table>'
    )
    page = Page(
        number=1,
        text=summary_html + "\n" + tx_html,
        words=[],
        source="ocr",
        confidence=0.9,
    )
    span = StatementSpan(
        pages=[page],
        account_last4="0001",
        period_start=date(2025, 4, 1),
        period_end=date(2025, 4, 30),
        bank_name="TestBank",
    )

    async def vision_repair_raises_unexpected(span, txs, opening):
        # RuntimeError -- НЕ в narrow except tuple на extract_engine.py:865.
        # Реальные production trigger'ы: asyncio.TimeoutError (Py 3.11+
        # является TimeoutError), необработанные баги в vision callback.
        raise RuntimeError("unexpected vision repair failure")

    async def window_raises_unexpected(_prompt):
        raise RuntimeError("unexpected SLIDE failure")

    async def header_unused(_prompt):
        raise AssertionError("header_llm should not be called when HTML summary present")

    stmt = await extract_statement(
        span,
        bank_config=None,
        header_llm=header_unused,
        window_llm=window_raises_unexpected,
        vision_repair_fn=vision_repair_raises_unexpected,
    )

    # Critical: honest summary preserved (NOT zeroed by sentinel)
    assert stmt.summary.beginning_balance == Decimal("1000.00")
    assert stmt.summary.ending_balance == Decimal("1299.00")
    assert stmt.summary.deposits_total == Decimal("500.00")
    assert stmt.summary.deposits_count == 2
    # Transactions preserved
    assert len(stmt.transactions) == 3
    # Reconciliation flags the failure
    assert stmt.reconciliation.ok is False
    # Account fields propagated from span
    assert stmt.account.account_last4 == "0001"
    assert stmt.account.bank == "TestBank"


@pytest.mark.asyncio
async def test_reprocess_transaction_crops_bbox_and_returns_validated_tx(
    tmp_path: Path, monkeypatch,
):
    """reprocess_transaction:
    1. opens the PDF at the right page,
    2. calls structured_vision_complete with a vision message,
    3. returns the validated Transaction; falls back to attaching bbox if absent.
    """
    import json as _json

    from reportlab.pdfgen import canvas

    from bse import extract_engine as ee
    from bse.schemas import Transaction

    p = tmp_path / "row.pdf"
    c = canvas.Canvas(str(p))
    c.drawString(72, 720, "Apr 01 PAY 100.00 600.00")
    c.showPage()
    c.save()

    captured: dict = {}

    class _StubUsage:
        pass

    async def fake_vision(
        zai_client, *, response_model, messages, model, timeout_s,
    ):
        captured["model"] = model
        captured["timeout_s"] = timeout_s
        captured["messages"] = messages
        payload = {"transaction": {
            "date": "2025-04-01",
            "description": "PAY",
            "deposit": "100.00",
            "withdrawal": None,
            "running_balance": "600.00",
        }}
        return (
            response_model.model_validate(_json.loads(_json.dumps(payload))),
            _StubUsage(),
        )

    monkeypatch.setattr(ee, "structured_vision_complete", fake_vision)

    class _StubLLM:
        vision_model = "glm-4.6v-flashx"

        def zai_vision(self):
            return object()

    bbox = {"page": 1, "x": 70.0, "y": 710.0, "w": 200.0, "h": 16.0}
    out = await ee.reprocess_transaction(pdf_path=p, bbox=bbox, llm=_StubLLM())

    assert isinstance(out, Transaction)
    assert out.deposit == Decimal("100.00")
    assert out.running_balance == Decimal("600.00")
    assert out.source_bbox is not None
    assert out.source_bbox.page == 1

    assert captured["model"] == "glm-4.6v-flashx"
    parts = captured["messages"][0]["content"]
    assert any(p.get("type") == "image_url" for p in parts)
    assert any(p.get("type") == "text" for p in parts)

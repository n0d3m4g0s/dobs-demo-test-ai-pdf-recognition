from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from bse.extract_engine import extract_header
from bse.schemas import Account, Page, Period, StatementSpan, Summary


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


from bse.extract_engine import slide_windows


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
    import pytest
    with pytest.raises(ValueError):
        slide_windows(["a", "b"], window=5, overlap=5)

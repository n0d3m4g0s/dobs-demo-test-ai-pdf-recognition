from datetime import date
from decimal import Decimal

from bse.eval import compare_summary, summary_match_score
from bse.schemas import Summary


def _s(b: str, e: str, dt: str, dc: int, wt: str, wc: int) -> Summary:
    return Summary(
        beginning_balance=Decimal(b), ending_balance=Decimal(e),
        deposits_total=Decimal(dt), deposits_count=dc,
        withdrawals_total=Decimal(wt), withdrawals_count=wc,
    )


def test_compare_summary_exact_match():
    s = _s("500", "560", "100", 1, "40", 1)
    g = {"beginning_balance": 500.0, "ending_balance": 560.0,
         "deposits_total": 100.0, "deposits_count": 1,
         "withdrawals_total": 40.0, "withdrawals_count": 1}
    diff = compare_summary(s, g)
    assert all(d["match"] for d in diff)


def test_compare_summary_diff_when_off_by_cent():
    s = _s("500", "560.01", "100", 1, "40", 1)
    g = {"beginning_balance": 500.0, "ending_balance": 560.0,
         "deposits_total": 100.0, "deposits_count": 1,
         "withdrawals_total": 40.0, "withdrawals_count": 1}
    diff = compare_summary(s, g)
    by_field = {d["field"]: d for d in diff}
    assert by_field["ending_balance"]["match"] is False


def test_summary_match_score():
    diff = [{"match": True}, {"match": False}, {"match": True}]
    assert summary_match_score(diff) == 2 / 3

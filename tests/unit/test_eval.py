from decimal import Decimal

from bse.eval import compare_summary, run_eval, summary_match_score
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


def test_compare_summary_treats_exact_cent_as_match():
    """A 0.01 delta is within tolerance — matches reconciliation validator semantics."""
    s = _s("500", "560.01", "100", 1, "40", 1)
    g = {"beginning_balance": 500.0, "ending_balance": 560.0,
         "deposits_total": 100.0, "deposits_count": 1,
         "withdrawals_total": 40.0, "withdrawals_count": 1}
    diff = compare_summary(s, g)
    by_field = {d["field"]: d for d in diff}
    assert by_field["ending_balance"]["match"] is True


def test_compare_summary_diff_when_off_by_more_than_a_cent():
    s = _s("500", "560.02", "100", 1, "40", 1)
    g = {"beginning_balance": 500.0, "ending_balance": 560.0,
         "deposits_total": 100.0, "deposits_count": 1,
         "withdrawals_total": 40.0, "withdrawals_count": 1}
    diff = compare_summary(s, g)
    by_field = {d["field"]: d for d in diff}
    assert by_field["ending_balance"]["match"] is False


def test_summary_match_score():
    diff = [{"match": True}, {"match": False}, {"match": True}]
    assert summary_match_score(diff) == 2 / 3


def test_run_eval_against_fixture_yaml(tmp_path, monkeypatch):
    etalon = tmp_path / "et.yaml"
    etalon.write_text("""
- statement_id: 1
  pdf: dummy.pdf
  period_start: 2025-01-01
  period_end: 2025-01-31
  account_last4: "0001"
  bank: Demo
  summary:
    beginning_balance: 500.0
    ending_balance: 560.0
    deposits_total: 100.0
    deposits_count: 1
    withdrawals_total: 40.0
    withdrawals_count: 1
  total_transactions: 2
""")

    def fake_extract(pdf_path: str):
        return {
            "account": {
                "bank": "Demo", "account_last4": "0001",
                "period": {"start": "2025-01-01", "end": "2025-01-31"},
            },
            "summary": {
                "beginning_balance": 500.0, "ending_balance": 560.0,
                "deposits_total": 100.0, "deposits_count": 1,
                "withdrawals_total": 40.0, "withdrawals_count": 1,
            },
            "transactions": [], "reconciliation": {"ok": True, "delta": 0.0, "iterations": 0},
            "confidence": 1.0,
        }

    monkeypatch.setattr("bse.eval._extract_fn", fake_extract)
    report = run_eval(etalon)
    assert report["aggregate"]["balance_pass_rate"] == 1.0
    assert report["aggregate"]["summary_match_score"] == 1.0


def test_run_eval_marks_missing_statement_as_unfound(tmp_path, monkeypatch):
    """When extracted output doesn't contain the etalon-listed statement
    (account_last4 mismatch), the row is reported as found=False, balance_pass=False."""
    etalon = tmp_path / "et.yaml"
    etalon.write_text("""
- statement_id: 1
  pdf: dummy.pdf
  period_start: 2025-01-01
  period_end: 2025-01-31
  account_last4: "9999"
  bank: Demo
  summary:
    beginning_balance: 500.0
    ending_balance: 560.0
    deposits_total: 100.0
    deposits_count: 1
    withdrawals_total: 40.0
    withdrawals_count: 1
""")

    def fake_extract(pdf_path: str):
        return {
            "account": {
                "bank": "Demo", "account_last4": "0001",
                "period": {"start": "2025-01-01", "end": "2025-01-31"},
            },
            "summary": {
                "beginning_balance": 500.0, "ending_balance": 560.0,
                "deposits_total": 100.0, "deposits_count": 1,
                "withdrawals_total": 40.0, "withdrawals_count": 1,
            },
            "transactions": [], "reconciliation": {"ok": True, "delta": 0.0, "iterations": 0},
            "confidence": 1.0,
        }

    monkeypatch.setattr("bse.eval._extract_fn", fake_extract)
    report = run_eval(etalon)
    assert report["aggregate"]["balance_pass_rate"] == 0.0
    assert report["statements"][0]["found"] is False

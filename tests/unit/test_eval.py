import asyncio
import os
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

import pytest

from bse.eval import (
    _build_header_jobs, compare_summary, run_eval, run_eval_via_batch,
    summary_match_score,
)
from bse.schemas import Summary


@dataclass
class _FakeSpan:
    """Minimal StatementSpan stub. extract_summary_from_html is monkeypatched
    so the actual attributes don't matter much; we just need an object
    that has account_last4 and period_start for header_span_signature."""
    account_last4: str | None = "1234"
    period_start: object = field(default_factory=lambda: date(2026, 1, 1))
    period_end: object = field(default_factory=lambda: date(2026, 1, 31))
    bank_name: str | None = "X"
    pages: list = field(default_factory=list)


def test_build_header_jobs_skips_html_spans_by_default(monkeypatch):
    """Default behaviour (matches existing): spans with HTML summary are
    skipped."""
    monkeypatch.setattr(
        "bse.extract_engine.extract_summary_from_html",
        lambda span: object(),  # non-None means "HTML fast-path wins"
    )
    monkeypatch.setattr(
        "bse.extract_engine._build_header_prompt",
        lambda span, bank_config=None: "fake-prompt",
    )
    spans_by_pdf = {"f.pdf": [_FakeSpan()]}
    jobs, sig = _build_header_jobs(spans_by_pdf, text_model="glm-4.6")
    assert jobs == []
    assert sig == {}


def test_build_header_jobs_includes_html_spans_when_disabled(monkeypatch):
    """disable_html_fastpath=True forces a job even when HTML summary
    would have short-circuited the header_llm call."""
    monkeypatch.setattr(
        "bse.extract_engine.extract_summary_from_html",
        lambda span: object(),
    )
    monkeypatch.setattr(
        "bse.extract_engine._build_header_prompt",
        lambda span, bank_config=None: "fake-prompt",
    )
    spans_by_pdf = {"f.pdf": [_FakeSpan()]}
    jobs, sig = _build_header_jobs(
        spans_by_pdf, text_model="glm-4.6", disable_html_fastpath=True,
    )
    assert len(jobs) == 1
    assert len(sig) == 1


def test_build_header_jobs_uses_batch_model_env(monkeypatch):
    """ZAI_BATCH_MODEL overrides the model used in batch job bodies."""
    monkeypatch.setattr(
        "bse.extract_engine.extract_summary_from_html", lambda span: None,
    )
    monkeypatch.setattr(
        "bse.extract_engine._build_header_prompt",
        lambda span, bank_config=None: "fake-prompt",
    )
    monkeypatch.setenv("ZAI_BATCH_MODEL", "glm-4-plus")
    spans_by_pdf = {"f.pdf": [_FakeSpan()]}
    jobs, _ = _build_header_jobs(spans_by_pdf, text_model="glm-4.6")
    assert len(jobs) == 1
    assert jobs[0].body["model"] == "glm-4-plus"


def test_build_header_jobs_falls_back_to_text_model(monkeypatch):
    """Absent ZAI_BATCH_MODEL, body.model is the client's text_model."""
    monkeypatch.setattr(
        "bse.extract_engine.extract_summary_from_html", lambda span: None,
    )
    monkeypatch.setattr(
        "bse.extract_engine._build_header_prompt",
        lambda span, bank_config=None: "fake-prompt",
    )
    monkeypatch.delenv("ZAI_BATCH_MODEL", raising=False)
    spans_by_pdf = {"f.pdf": [_FakeSpan()]}
    jobs, _ = _build_header_jobs(spans_by_pdf, text_model="glm-4.6")
    assert len(jobs) == 1
    assert jobs[0].body["model"] == "glm-4.6"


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


def test_run_eval_via_batch_does_not_leak_env_var_on_raise(
    tmp_path, monkeypatch,
):
    """BSE_DISABLE_HTML_FASTPATH must be popped even when the batch path
    raises mid-flight. Spec invariant: 'try/finally so it doesn't leak
    between runs'."""
    etalon = tmp_path / "et.yaml"
    etalon.write_text("- statement_id: 1\n  pdf: dummy.pdf\n")

    class _Boom(RuntimeError):
        pass

    def fake_ingest(*a, **kw):
        raise _Boom("simulated ingest crash")

    monkeypatch.setattr("bse.ingest.ingest_document", fake_ingest)
    monkeypatch.delenv("BSE_DISABLE_HTML_FASTPATH", raising=False)

    with pytest.raises(_Boom):
        asyncio.run(run_eval_via_batch(etalon, disable_html_fastpath=True))

    assert "BSE_DISABLE_HTML_FASTPATH" not in os.environ

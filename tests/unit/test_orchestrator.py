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


def test_extract_returns_dict_for_single_statement(text_pdf_path: Path, monkeypatch):
    import bse
    # Inject the test agent factory: stub extraction returns one statement.
    monkeypatch.setattr(
        "bse._make_agent",
        lambda: StatementExtractionAgent.for_test(per_statement=_stub_extract),
    )
    out = bse.extract(text_pdf_path)
    assert isinstance(out, dict)
    assert "account" in out
    assert out["account"]["account_last4"] == "0000"


def test_extract_returns_list_for_bundle(text_pdf_path: Path, monkeypatch):
    """When the orchestrator surfaces multiple statements, extract() returns a list."""
    import bse

    captured_spans: list[StatementSpan] = []

    def per_statement_capturing(span: StatementSpan) -> Statement:
        captured_spans.append(span)
        return _stub_extract(span)

    # Force bundle: use an agent that produces two spans by stubbing segment.
    # The simplest test path: override segment_bundle to return 2 spans.
    from bse import orchestrator

    async def fake_segment(doc, llm_fallback=None):
        # Two synthetic spans pointing at the same pages.
        return [
            StatementSpan(pages=doc.pages, detection_method="anchor"),
            StatementSpan(pages=doc.pages, detection_method="anchor"),
        ]

    monkeypatch.setattr("bse.orchestrator.segment_bundle", fake_segment)
    monkeypatch.setattr(
        "bse._make_agent",
        lambda: StatementExtractionAgent.for_test(per_statement=per_statement_capturing),
    )
    out = bse.extract(text_pdf_path)
    assert isinstance(out, list)
    assert len(out) == 2


@pytest.mark.asyncio
async def test_orchestrator_unreadable_via_empty_segments(
    text_pdf_path: Path, monkeypatch,
):
    """An empty segmentation result yields a single sentinel unreadable Statement."""
    from bse import orchestrator

    async def empty_segment(doc, llm_fallback=None):
        return []

    monkeypatch.setattr("bse.orchestrator.segment_bundle", empty_segment)
    agent = StatementExtractionAgent.for_test(per_statement=_stub_extract)
    result = await agent.run(text_pdf_path)
    assert len(result.statements) == 1
    assert result.bundle is False
    assert result.statements[0].reconciliation.ok is False
    assert result.statements[0].reconciliation.reason == "document unreadable"


def test_extract_returns_sentinel_dict_for_unreadable_document(
    text_pdf_path: Path, monkeypatch,
):
    """The public extract() returns a dict with reconciliation.ok=False."""
    import bse
    from bse import orchestrator

    async def empty_segment(doc, llm_fallback=None):
        return []

    monkeypatch.setattr("bse.orchestrator.segment_bundle", empty_segment)
    monkeypatch.setattr(
        "bse._make_agent",
        lambda: StatementExtractionAgent.for_test(per_statement=_stub_extract),
    )
    out = bse.extract(text_pdf_path)
    assert isinstance(out, dict)
    assert out["reconciliation"]["ok"] is False
    assert out["reconciliation"]["reason"] == "document unreadable"


@pytest.mark.asyncio
async def test_bundle_survives_one_failing_statement(tmp_path):
    """Один statement, у которого extract_fn кидает исключение, должен
    превратиться в sentinel; остальные доходят нормально.
    """
    from unittest.mock import patch

    import bse.orchestrator as orch

    call_count = {"n": 0}

    async def flaky_extract(span: StatementSpan) -> Statement:
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise RuntimeError("simulated extraction failure")
        return Statement(
            account=Account(
                bank=None, account_last4="0001",
                period=Period(start=date(2025, 1, 1), end=date(2025, 1, 31)),
            ),
            summary=Summary(
                beginning_balance=Decimal(0), ending_balance=Decimal(0),
                deposits_total=Decimal(0), deposits_count=0,
                withdrawals_total=Decimal(0), withdrawals_count=0,
            ),
            transactions=[],
            reconciliation=Reconciliation(ok=True, delta=Decimal(0), iterations=0),
        )

    fake_doc = Document(
        pages=[Page(number=1, text="x", words=[], source="text_layer", confidence=1.0)],
        md5="deadbeef",
    )
    span1 = StatementSpan(pages=fake_doc.pages, account_last4="0001")
    span2 = StatementSpan(pages=fake_doc.pages, account_last4="0002")

    async def fake_segment(doc, llm_fallback=None):
        return [span1, span2]

    with patch.object(orch, "ingest_document", lambda *a, **k: fake_doc), \
         patch.object(orch, "segment_bundle", fake_segment), \
         patch.object(orch, "load_bank_configs", lambda d: []):
        agent = StatementExtractionAgent(extract_fn=flaky_extract)
        result = await agent.run(tmp_path / "fake.pdf")

    assert len(result.statements) == 2
    # First statement: sentinel for failure
    s1 = result.statements[0]
    assert s1.reconciliation.ok is False
    assert "extraction failed" in (s1.reconciliation.reason or "")
    assert s1.confidence == 0.0
    # Second statement: normal
    s2 = result.statements[1]
    assert s2.reconciliation.ok is True
    assert s2.account.account_last4 == "0001"  # from the stub


@pytest.mark.asyncio
async def test_per_statement_timeout_becomes_sentinel(tmp_path, monkeypatch):
    """Если extract_fn висит дольше BSE_STATEMENT_TIMEOUT_S — sentinel."""
    import asyncio as _asyncio
    from unittest.mock import patch

    import bse.orchestrator as orch

    monkeypatch.setenv("BSE_STATEMENT_TIMEOUT_S", "0.1")  # 100ms

    fake_doc = Document(
        pages=[Page(number=1, text="x", words=[], source="text_layer", confidence=1.0)],
        md5="deadbeef",
    )
    span = StatementSpan(pages=fake_doc.pages, account_last4="0001")

    async def slow_extract(span):
        await _asyncio.sleep(5.0)  # дольше timeout
        raise AssertionError("should have been cancelled")

    async def fake_segment(doc, llm_fallback=None):
        return [span]

    with patch.object(orch, "ingest_document", lambda *a, **k: fake_doc), \
         patch.object(orch, "segment_bundle", fake_segment), \
         patch.object(orch, "load_bank_configs", lambda d: []):
        agent = StatementExtractionAgent(extract_fn=slow_extract)
        result = await agent.run(tmp_path / "fake.pdf")

    assert len(result.statements) == 1
    s = result.statements[0]
    assert s.reconciliation.ok is False
    assert "TimeoutError" in (s.reconciliation.reason or "")


@pytest.mark.asyncio
async def test_cancellederror_propagates_does_not_become_sentinel(tmp_path):
    """Если parent отменяет agent.run() - CancelledError должен пробрасываться,
    а не превращаться в sentinel "extraction failed: CancelledError"."""
    import asyncio as _asyncio
    from unittest.mock import patch

    import bse.orchestrator as orch

    fake_doc = Document(
        pages=[Page(number=1, text="x", words=[], source="text_layer", confidence=1.0)],
        md5="deadbeef",
    )
    span = StatementSpan(pages=fake_doc.pages, account_last4="0001")

    async def cancelled_extract(span):
        raise _asyncio.CancelledError()

    async def fake_segment(doc, llm_fallback=None):
        return [span]

    with patch.object(orch, "ingest_document", lambda *a, **k: fake_doc), \
         patch.object(orch, "segment_bundle", fake_segment), \
         patch.object(orch, "load_bank_configs", lambda d: []):
        agent = StatementExtractionAgent(extract_fn=cancelled_extract)
        with pytest.raises(_asyncio.CancelledError):
            await agent.run(tmp_path / "fake.pdf")


def test_window_llm_uses_window_timeout():
    """orchestrator.window_llm must pass WINDOW_TIMEOUT_S (not the default
    LLM_CALL_TIMEOUT_S) to structured_complete.

    window_llm is a closure inside make_live_agent and cannot be extracted
    in isolation. We isolate the window_llm function body via source
    introspection and assert on that slice -- this catches the realistic
    regression of wiring timeout_s into the wrong closure (e.g. header_llm).
    """
    import inspect
    import re

    import bse.orchestrator as orch_mod

    factory_src = inspect.getsource(orch_mod.make_live_agent)
    assert "WINDOW_TIMEOUT_S" in factory_src, \
        "make_live_agent must reference WINDOW_TIMEOUT_S"

    # Slice out just the window_llm closure body. It runs from `async def
    # window_llm` up to the next `async def` (or end of factory). Match
    # only the window_llm chunk to guard against the kwarg being wired
    # into a sibling closure instead.
    match = re.search(
        r"async def window_llm\b.*?(?=\n    async def |\Z)",
        factory_src, flags=re.DOTALL,
    )
    assert match is not None, "could not locate window_llm closure"
    window_src = match.group(0)
    assert "timeout_s=WINDOW_TIMEOUT_S" in window_src, \
        "window_llm must pass timeout_s=WINDOW_TIMEOUT_S to structured_complete"

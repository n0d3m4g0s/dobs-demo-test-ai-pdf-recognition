"""L5: Orchestrator. Glues L1-L4 and produces ExtractionResult.

Public surface
--------------
StatementExtractionAgent  -- dataclass, injectable extract_fn for tests
make_live_agent()         -- production factory backed by Z.ai LLM client
ExtractFn                 -- type alias for the per-statement callback
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel

from bse.bank_config import autodiscover_bank, detect_bank, load_bank_configs
from bse.extract_engine import extract_statement
from bse.ingest import ingest_document
from bse.ingest import OCRFn, VisionFn
from bse.llm import (
    LLMClient, WINDOW_TIMEOUT_S, ocr_page_sync, structured_complete,
    structured_vision_complete, vision_page_sync,
)
from bse.schemas import (
    Account, BankConfig, BankConfigCandidate, Document, ExtractionResult,
    Page, Period, Reconciliation, SegmentationResult, Statement, StatementSpan,
    Summary, Transaction,
)
from bse.segment import segment_bundle

logger = logging.getLogger(__name__)

ExtractFn = Callable[[StatementSpan], Awaitable[Statement]]


class _HeaderResponse(BaseModel):
    account: Account
    summary: Summary


class _WindowResponse(BaseModel):
    transactions: list[Transaction]


@dataclass
class StatementExtractionAgent:
    extract_fn: ExtractFn
    cache_dir: Path | None = None
    bank_config_dir: Path = field(default_factory=lambda: Path("configs/banks"))
    llm_segmenter: Callable | None = None
    llm_autodiscover: Callable | None = None
    ocr_fn: OCRFn | None = None
    vision_fn: VisionFn | None = None
    # Per-run structured trace. Streamlit "Trace" tab and post-mortem
    # debugging both read from here. Set to None to disable.
    runs_dir: Path | None = field(default_factory=lambda: Path(".cache/runs"))

    @classmethod
    def for_test(
        cls,
        *,
        per_statement: Callable[[StatementSpan], Statement],
    ) -> "StatementExtractionAgent":
        async def afn(span: StatementSpan) -> Statement:
            return per_statement(span)
        return cls(extract_fn=afn, cache_dir=None,
                   bank_config_dir=Path("configs/banks"))

    async def run(
        self, pdf_path: Path | str, txt_path: Path | str | None = None,
    ) -> ExtractionResult:
        pdf_path = Path(pdf_path)
        # txt_path: reserved for the optional external OCR text from the assignment.
        # Currently ingest_document re-runs PyMuPDF; wiring txt_path through is
        # deferred to a future iteration since the cascade handles OCR internally.
        started = time.monotonic()
        doc = ingest_document(
            pdf_path,
            ocr_fn=self.ocr_fn,
            vision_fn=self.vision_fn,
            cache_dir=self.cache_dir,
            txt_path=txt_path,
        )
        trace = _make_trace_logger(self.runs_dir, doc.md5)
        trace.info(
            "ingest_done", pages=len(doc.pages),
            sources={src: sum(1 for p in doc.pages if p.source == src)
                     for src in {p.source for p in doc.pages}},
        )
        configs = load_bank_configs(self.bank_config_dir)
        bank_cfg: BankConfig | None = None
        if doc.pages:
            bank_cfg = detect_bank(doc.pages[0], configs)
            if bank_cfg is None and self.llm_autodiscover is not None:
                bank_cfg = await autodiscover_bank(
                    doc.pages, llm_call=self.llm_autodiscover,
                    out_dir=self.bank_config_dir / "_autodiscovered",
                )
        trace.info(
            "bank_config_resolved",
            bank=getattr(bank_cfg, "name", None),
        )
        # TODO(Phase 8+): thread bank_cfg through to extract_fn so per-statement
        # extraction can use bank-specific prompt hints. Currently the auto-discovered
        # config is loaded for future use but extract_statement is called with bank_config=None.
        spans = await segment_bundle(doc, llm_fallback=self.llm_segmenter)
        trace.info(
            "segment_done", spans=len(spans),
            methods=[s.detection_method for s in spans],
        )
        if not spans:
            # Fully unreadable input: surface a sentinel "unreadable" statement
            # instead of returning an empty result. Caller can check
            # reconciliation.ok and reason to react.
            sentinel = Statement.unvalidated(
                account=Account(
                    bank=None, account_last4=None,
                    period=Period(start=date.today(), end=date.today()),
                ),
                summary=Summary(
                    beginning_balance=Decimal(0), ending_balance=Decimal(0),
                    deposits_total=Decimal(0), deposits_count=0,
                    withdrawals_total=Decimal(0), withdrawals_count=0,
                ),
                transactions=[],
                reconciliation=Reconciliation(
                    ok=False, delta=Decimal(0), iterations=0,
                    reason="document unreadable",
                ),
                confidence=0.0,
            )
            trace.warning(
                "extract_done",
                statements=1, balanced=0, total_transactions=0,
                reason="document unreadable",
                seconds=round(time.monotonic() - started, 2),
            )
            return ExtractionResult(
                statements=[sentinel],
                bundle=False,
                document_md5=doc.md5,
                total_pages=len(doc.pages),
                total_extraction_seconds=time.monotonic() - started,
                total_cost_usd=0.0,
            )
        # Throttle parallel statement extraction. Each statement triggers
        # at least a header_llm call; 10 parallel headers blow past Z.ai
        # free-tier rate limits and trigger long 429-backoff cascades.
        # The semaphore here is process-scoped and small enough that the
        # underlying structured_complete semaphore (BSE_LLM_MAX_CONCURRENCY)
        # stays the binding limit on requests-in-flight.
        max_par = int(os.environ.get("BSE_STATEMENT_CONCURRENCY", "2"))
        sem = asyncio.Semaphore(max_par)

        # extract_statement is self-bounded: per-call timeouts
        # (LLM_CALL_TIMEOUT_S, WINDOW_TIMEOUT_S), max_retries=2, and an
        # internal catch-all that returns a partial Statement.unvalidated on
        # unexpected errors. No need for an additional asyncio.wait_for
        # wrapper here -- it would only convert an in-progress extraction
        # into a sentinel that throws away the honest summary already
        # gathered (see sid=2 regression, May 2026). Outer BSE_EXTRACT_TIMEOUT_S
        # still guards the whole bundle.
        async def _run_one(span):
            async with sem:
                return await self.extract_fn(span)

        raw_results = await asyncio.gather(
            *(_run_one(s) for s in spans), return_exceptions=True,
        )
        statements: list[Statement] = []
        for span, result in zip(spans, raw_results):
            if isinstance(result, asyncio.CancelledError):
                # Honor parent cancellation: re-raise instead of turning a SIGINT /
                # web abort into a misleading "extraction failed" sentinel.
                raise result
            if isinstance(result, Exception):
                logger.error(
                    "statement_extraction_failed span=%s..%s last4=%s err=%s: %s",
                    span.period_start, span.period_end, span.account_last4,
                    type(result).__name__, str(result)[:200],
                )
                trace.error(
                    "statement_failed",
                    period_start=span.period_start,
                    period_end=span.period_end,
                    last4=span.account_last4,
                    err=type(result).__name__,
                    msg=str(result)[:200],
                )
                statements.append(_failure_sentinel(span, result))
            else:
                statements.append(result)
        trace.info(
            "extract_done",
            statements=len(statements),
            balanced=sum(1 for s in statements if s.reconciliation.ok),
            total_transactions=sum(len(s.transactions) for s in statements),
            seconds=round(time.monotonic() - started, 2),
        )
        return ExtractionResult(
            statements=statements,
            bundle=len(statements) > 1,
            document_md5=doc.md5,
            total_pages=len(doc.pages),
            total_extraction_seconds=time.monotonic() - started,
            total_cost_usd=0.0,
        )


class _NullTrace:
    """No-op structlog-compatible stand-in used when runs_dir is None."""

    def info(self, *_a, **_k): ...
    def warning(self, *_a, **_k): ...
    def error(self, *_a, **_k): ...
    def debug(self, *_a, **_k): ...


def _make_trace_logger(runs_dir: Path | None, md5: str):
    if runs_dir is None:
        return _NullTrace()
    from bse.logging_setup import make_run_logger
    return make_run_logger(runs_dir, md5)


def _failure_sentinel(span: StatementSpan, error: BaseException) -> Statement:
    """Build a Statement that surfaces a per-span extraction failure.

    Used when extract_fn raises (timeout, unhandled API error, etc.) so the
    failing span becomes one slot in the bundle output instead of killing
    every sibling statement. reconciliation.ok=False signals downstream
    consumers (CLI/web/eval) to flag this for human review.
    """
    return Statement.unvalidated(
        account=Account(
            bank=span.bank_name,
            account_last4=span.account_last4,
            period=Period(
                start=span.period_start or date.today(),
                end=span.period_end or date.today(),
            ),
        ),
        summary=Summary(
            beginning_balance=Decimal(0), ending_balance=Decimal(0),
            deposits_total=Decimal(0), deposits_count=0,
            withdrawals_total=Decimal(0), withdrawals_count=0,
        ),
        transactions=[],
        reconciliation=Reconciliation(
            ok=False, delta=Decimal(0), iterations=0,
            reason=f"extraction failed: {type(error).__name__}: {str(error)[:200]}",
        ),
        confidence=0.0,
    )


def make_live_agent(cache_dir: Path | None = None) -> StatementExtractionAgent:
    """Build the production agent backed by Z.ai LLM client."""
    import base64

    from bse.vision_repair import _VisionPageResult, vision_repair_span
    client = LLMClient.from_env()
    wrapper = client.wrapper()

    async def header_llm(prompt: str) -> tuple[Account, Summary]:
        h, _ = await structured_complete(
            wrapper, response_model=_HeaderResponse,
            messages=[{"role": "user", "content": prompt}],
            model=client.text_model,
        )
        return h.account, h.summary

    async def window_llm(prompt: str) -> list[Transaction]:
        w, _ = await structured_complete(
            wrapper, response_model=_WindowResponse,
            messages=[{"role": "user", "content": prompt}],
            model=client.text_model,
            timeout_s=WINDOW_TIMEOUT_S,
        )
        return w.transactions

    async def _vision_page_call(png: bytes, prompt: str) -> _VisionPageResult:
        # Vision models must go through the SYNC endpoint
        # (client.chat.completions.create) because Z.ai's /async/chat/completions
        # returns 500 for vision -- see structured_vision_complete docstring.
        data_url = f"data:image/png;base64,{base64.b64encode(png).decode()}"
        messages = [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": prompt},
            ]},
        ]
        result, _ = await structured_vision_complete(
            client.zai_vision(), response_model=_VisionPageResult,
            messages=messages, model=client.vision_model,
            # Vision generation on full PDF pages is slower than text:
            # observed ~14s alone, but in-bundle (parallel text load) can
            # spike well past 90s default. 180s matches WINDOW_TIMEOUT_S
            # which is also a longer-output path.
            timeout_s=WINDOW_TIMEOUT_S,
        )
        return result

    async def seg_llm(pages: list[Page]) -> SegmentationResult:
        joined = "\n\n".join(f"--- page {p.number} ---\n{p.text}" for p in pages)
        prompt = (
            "Identify each bank statement within this document fragment. "
            "Return start/end page (1-indexed within the fragment), "
            "account_last4, and period start/end. Return strict JSON.\n\n"
            + joined
        )
        result, _ = await structured_complete(
            wrapper, response_model=SegmentationResult,
            messages=[{"role": "user", "content": prompt}],
            model=client.text_model,
        )
        return result

    async def auto_llm(pages: list[Page]) -> BankConfigCandidate:
        joined = "\n\n".join(f"--- page {p.number} ---\n{p.text[:1500]}" for p in pages)
        prompt = (
            "Analyze the first pages of a bank statement and propose a layout "
            "config. Identify bank name, period anchors (the exact phrase preceding "
            "the period start/end dates), date format, section anchors "
            "(phrase preceding the transactions table), column header names, "
            "currency symbol. Provide a per-field confidence score (0-1).\n\n"
            + joined
        )
        result, _ = await structured_complete(
            wrapper, response_model=BankConfigCandidate,
            messages=[{"role": "user", "content": prompt}],
            model=client.text_model,
        )
        return result

    # PDF path is captured per agent.run() via a closure over the field below.
    pdf_path_holder: dict[str, Path] = {}

    async def _vision_repair_for_span(
        span: StatementSpan, txs: list[Transaction], opening_balance,
    ) -> list[Transaction]:
        pdf = pdf_path_holder.get("path")
        if pdf is None:
            return txs
        return await vision_repair_span(
            span, pdf_path=pdf, extracted=txs,
            opening_balance=opening_balance, vision_call=_vision_page_call,
        )

    async def per_statement(span: StatementSpan) -> Statement:
        return await extract_statement(
            span, bank_config=None,
            header_llm=header_llm, window_llm=window_llm,
            vision_repair_fn=_vision_repair_for_span,
        )

    # Sync OCR / vision callbacks for L1 ingest cascade. These are sync because
    # ingest_document iterates pages synchronously; the underlying zai-sdk and
    # OpenAI clients used here are both sync clients.
    def _ocr(pdf_path: Path, page_number: int):
        return ocr_page_sync(client, pdf_path, page_number)

    def _vision(pdf_path: Path, page_number: int):
        return vision_page_sync(client, pdf_path, page_number)

    agent = StatementExtractionAgent(
        extract_fn=per_statement,
        cache_dir=cache_dir,
        bank_config_dir=Path("configs/banks"),
        llm_segmenter=seg_llm,
        llm_autodiscover=auto_llm,
        ocr_fn=_ocr,
        vision_fn=_vision,
    )

    # Wrap agent.run so that vision_repair_fn knows the PDF path.
    original_run = agent.run

    async def run_wrapper(pdf_path, txt_path=None):
        pdf_path_holder["path"] = Path(pdf_path)
        return await original_run(pdf_path, txt_path)

    agent.run = run_wrapper  # type: ignore[assignment]
    return agent


__all__ = ["StatementExtractionAgent", "make_live_agent", "ExtractFn"]

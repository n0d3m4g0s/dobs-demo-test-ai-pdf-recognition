"""L5: Orchestrator. Glues L1-L4 and produces ExtractionResult.

Public surface
--------------
StatementExtractionAgent  -- dataclass, injectable extract_fn for tests
make_live_agent()         -- production factory backed by Z.ai LLM client
ExtractFn                 -- type alias for the per-statement callback
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel

from bse.bank_config import autodiscover_bank, detect_bank, load_bank_configs
from bse.extract_engine import extract_statement
from bse.ingest import ingest_document
from bse.llm import LLMClient, chat_structured
from bse.schemas import (
    Account, BankConfig, BankConfigCandidate, Document, ExtractionResult,
    Page, SegmentationResult, Statement, StatementSpan, Summary, Transaction,
)
from bse.segment import segment_bundle

ExtractFn = Callable[[StatementSpan], Awaitable[Statement]]


@dataclass
class StatementExtractionAgent:
    extract_fn: ExtractFn
    cache_dir: Path | None = None
    bank_config_dir: Path = field(default_factory=lambda: Path("configs/banks"))
    llm_segmenter: Callable | None = None
    llm_autodiscover: Callable | None = None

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
        started = time.monotonic()
        doc = ingest_document(pdf_path, cache_dir=self.cache_dir)
        configs = load_bank_configs(self.bank_config_dir)
        bank_cfg: BankConfig | None = None
        if doc.pages:
            bank_cfg = detect_bank(doc.pages[0], configs)
            if bank_cfg is None and self.llm_autodiscover is not None:
                bank_cfg = await autodiscover_bank(
                    doc.pages, llm_call=self.llm_autodiscover,
                    out_dir=self.bank_config_dir / "_autodiscovered",
                )
        spans = await segment_bundle(doc, llm_fallback=self.llm_segmenter)
        statements = await asyncio.gather(*(self.extract_fn(s) for s in spans))
        return ExtractionResult(
            statements=list(statements),
            bundle=len(statements) > 1,
            document_md5=doc.md5,
            total_pages=len(doc.pages),
            total_extraction_seconds=time.monotonic() - started,
            total_cost_usd=0.0,
        )


def make_live_agent(cache_dir: Path | None = None) -> StatementExtractionAgent:
    """Build the production agent backed by Z.ai LLM client."""
    client = LLMClient.from_env()

    async def header_llm(prompt: str) -> tuple[Account, Summary]:
        class _H(BaseModel):
            account: Account
            summary: Summary

        h, _ = await chat_structured(
            client, response_model=_H,
            messages=[{"role": "user", "content": prompt}],
        )
        return h.account, h.summary

    async def window_llm(prompt: str) -> list[Transaction]:
        class _W(BaseModel):
            transactions: list[Transaction]

        w, _ = await chat_structured(
            client, response_model=_W,
            messages=[{"role": "user", "content": prompt}],
        )
        return w.transactions

    async def seg_llm(pages: list[Page]) -> SegmentationResult:
        joined = "\n\n".join(f"--- page {p.number} ---\n{p.text}" for p in pages)
        prompt = (
            "Identify each bank statement within this document fragment. "
            "Return start/end page (1-indexed within the fragment), "
            "account_last4, and period start/end. Return strict JSON.\n\n"
            + joined
        )
        result, _ = await chat_structured(
            client, response_model=SegmentationResult,
            messages=[{"role": "user", "content": prompt}],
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
        result, _ = await chat_structured(
            client, response_model=BankConfigCandidate,
            messages=[{"role": "user", "content": prompt}],
        )
        return result

    async def per_statement(span: StatementSpan) -> Statement:
        return await extract_statement(
            span, bank_config=None, header_llm=header_llm, window_llm=window_llm,
        )

    return StatementExtractionAgent(
        extract_fn=per_statement,
        cache_dir=cache_dir,
        bank_config_dir=Path("configs/banks"),
        llm_segmenter=seg_llm,
        llm_autodiscover=auto_llm,
    )


__all__ = ["StatementExtractionAgent", "make_live_agent", "ExtractFn"]

"""Pydantic schemas for the bank-statement extraction pipeline.

Models are split into:
- IR (intermediate representation): WordBBox, Page, Document
- Domain: Period, Account, Summary, BBox, Transaction, Reconciliation, Statement
- Segmentation: StatementSpan, DetectedSpan, SegmentationResult
- Bank config: BankConfig, BankConfigCandidate
- Top-level result: ExtractionResult
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator


# --- IR ----------------------------------------------------------------------

class WordBBox(BaseModel):
    text: str
    page: int
    x: float
    y: float
    w: float
    h: float


class Page(BaseModel):
    number: int
    text: str
    words: list[WordBBox] = Field(default_factory=list)
    source: Literal["text_layer", "ocr", "vision"]
    confidence: float


class Document(BaseModel):
    pages: list[Page]
    md5: str


# --- Domain ------------------------------------------------------------------

class Period(BaseModel):
    start: date
    end: date


class Account(BaseModel):
    bank: str | None = None
    account_last4: str | None = None
    period: Period


class Summary(BaseModel):
    beginning_balance: Decimal
    ending_balance: Decimal
    deposits_total: Decimal
    deposits_count: int
    withdrawals_total: Decimal
    withdrawals_count: int


class BBox(BaseModel):
    page: int
    x: float
    y: float
    w: float
    h: float


class Transaction(BaseModel):
    date: date
    description: str
    deposit: Decimal | None = None
    withdrawal: Decimal | None = None
    running_balance: Decimal | None = None
    source_bbox: BBox | None = None
    redacted: bool = False


class Reconciliation(BaseModel):
    ok: bool
    delta: Decimal
    iterations: int
    reason: str | None = None


class Statement(BaseModel):
    account: Account
    summary: Summary
    transactions: list[Transaction]
    reconciliation: Reconciliation
    confidence: float = 1.0

    @model_validator(mode="after")
    def _reconcile(self) -> Self:
        # If the caller has already acknowledged a reconciliation failure
        # (reconciliation.ok=False after exhausted retries), don't re-raise on
        # re-validation. The Statement is intentionally surfaced with the
        # mismatch flagged in its reconciliation field.
        if not self.reconciliation.ok:
            return self
        deposits = sum(
            (t.deposit for t in self.transactions if t.deposit is not None),
            Decimal(0),
        )
        withdrawals = sum(
            (t.withdrawal for t in self.transactions if t.withdrawal is not None),
            Decimal(0),
        )
        expected = self.summary.beginning_balance + deposits - withdrawals
        delta = self.summary.ending_balance - expected
        if abs(delta) > Decimal("0.01"):
            raise ValueError(
                f"Balance equation off by {delta}; "
                f"expected ending {expected}, got {self.summary.ending_balance}"
            )
        return self

    @classmethod
    def unvalidated(cls, **fields) -> "Statement":
        """Construct a Statement without running the reconciliation validator.

        Used when we have already exhausted retries and need to surface the
        imbalanced result with reconciliation.ok=False instead of raising.

        WARNING: model_construct skips ALL Pydantic validation, including type
        coercion and required-field checks. The caller must supply every field
        on Statement (account, summary, transactions, reconciliation,
        confidence) and pass them with the correct types; otherwise access
        will raise AttributeError or downstream serialization will fail.
        """
        return cls.model_construct(**fields)


# --- Segmentation ------------------------------------------------------------

class StatementSpan(BaseModel):
    pages: list[Page]
    account_last4: str | None = None
    period_start: date | None = None
    period_end: date | None = None
    bank_name: str | None = None
    detection_method: Literal["anchor", "llm_fallback"] = "anchor"


class DetectedSpan(BaseModel):
    page_start: int
    page_end: int | None = None
    account_last4: str | None = None
    period_start: date | None = None
    period_end: date | None = None


class SegmentationResult(BaseModel):
    spans: list[DetectedSpan]
    confidence: float
    reasoning: str | None = None


# --- Bank config -------------------------------------------------------------

class _Detection(BaseModel):
    required_tokens: list[str]
    account_format: str | None = None


class _PeriodCfg(BaseModel):
    date_format: str
    period_anchors: dict[str, str]


class _Columns(BaseModel):
    date: list[str]
    description: list[str]
    deposit: list[str]
    withdrawal: list[str]
    balance: list[str] = Field(default_factory=list)


class _TableCfg(BaseModel):
    section_anchors: dict[str, list[str]]
    columns: _Columns
    date_in_description: bool = False


class _CurrencyCfg(BaseModel):
    default: str = "USD"
    symbol: str = "$"


class _QuirksCfg(BaseModel):
    redaction_token: str | None = None
    trailing_total_line: bool = False


class BankConfig(BaseModel):
    name: str
    aliases: list[str] = Field(default_factory=list)
    detection: _Detection
    period: _PeriodCfg
    table: _TableCfg
    currency: _CurrencyCfg = Field(default_factory=_CurrencyCfg)
    quirks: _QuirksCfg = Field(default_factory=_QuirksCfg)
    auto_discovered: bool = False
    generated_at: str | None = None


class BankConfigCandidate(BaseModel):
    name: str
    aliases: list[str] = Field(default_factory=list)
    period_anchors: dict[str, str]
    date_format: str
    section_anchors: dict[str, list[str]]
    columns: dict[str, list[str]]
    currency_symbol: str = "$"
    confidence: dict[str, float] = Field(default_factory=dict)


# --- Top-level result --------------------------------------------------------

class ExtractionResult(BaseModel):
    statements: list[Statement]
    bundle: bool
    document_md5: str
    total_pages: int
    total_extraction_seconds: float
    total_cost_usd: float = 0.0

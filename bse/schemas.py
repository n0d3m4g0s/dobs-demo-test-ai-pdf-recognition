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
        """
        return cls.model_construct(**fields)

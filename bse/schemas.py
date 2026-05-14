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

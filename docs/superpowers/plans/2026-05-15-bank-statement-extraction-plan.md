# Bank Statement Extraction Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `extract(pdf_path, txt_path=None) -> dict | list[dict]` that turns a bank-statement PDF (single or bundle of 10+) into validated structured JSON with reconciliation self-check, plus a Streamlit demo and an evaluation harness against the 10-row etalon from the assignment.

**Architecture:** 7 layers (Ingest → Segment → Extract → BankConfig → Orchestrator → API → UI). Strict layering, single internal representation (IR) between L1 and the rest. Reconciliation is a first-class invariant enforced through a Pydantic `model_validator`, with Instructor retry on validation failure; selective re-extract when `running_balance` is available.

**Tech Stack:** Python 3.11+, PyMuPDF, OpenAI SDK (against Z.ai OpenAI-compatible endpoint), Instructor + Pydantic, asyncio, Streamlit + streamlit-pdf-viewer + pandas, PyYAML, structlog, pytest + pytest-asyncio, reportlab (for synthetic fixtures only).

**Spec:** [docs/superpowers/specs/2026-05-15-bank-statement-extraction-design.md](../specs/2026-05-15-bank-statement-extraction-design.md) — read this before starting.

---

## File map (target tree)

| Path | Responsibility |
|---|---|
| `pyproject.toml` | Project metadata, dependencies, pytest config, ruff/black config. |
| `bse/__init__.py` | Public API: re-export `extract`. |
| `bse/schemas.py` | All Pydantic models: `WordBBox`, `Page`, `Document`, `Period`, `Account`, `Summary`, `BBox`, `Transaction`, `Reconciliation`, `Statement`, `StatementSpan`, `BankConfig`, `BankConfigCandidate`, `DetectedSpan`, `SegmentationResult`, `ExtractionResult`. Plus the `Statement._reconcile` validator. |
| `bse/ingest.py` | L1. PyMuPDF text-layer extraction, reading-order entropy detection, OCR fallback through Z.ai GLM-OCR, vision fallback through GLM-4.6V. Cache by `(md5, page)`. |
| `bse/segment.py` | L2. Anchor-based bundle segmentation + LLM fallback. Returns `list[StatementSpan]`. |
| `bse/extract_engine.py` | L3. Header extraction, SLIDE map-reduce on transactions, deduplication, bbox attachment, reconciliation retry loop with selective re-extract. |
| `bse/bank_config.py` | L4. YAML loader, `detect_bank()` by required tokens, `autodiscover_bank()` agent. |
| `bse/orchestrator.py` | L5. `StatementExtractionAgent` glue across L1-L4 with asyncio, structured logging into `.cache/runs/`. |
| `bse/llm.py` | Instructor wrapper around OpenAI SDK pointed at Z.ai; one shared client; helpers `chat_structured()` and `vision_structured()`. |
| `bse/eval.py` | Evaluation harness against `data/<bank>_etalon.yaml`. |
| `bse/cli.py` | `python -m bse` entry point with `extract` and `eval` subcommands. |
| `app.py` | Streamlit demo: drag&drop, top metrics, two-column PDF preview + tabs (JSON / Transactions / Eval / Trace), reprocess-handle. |
| `configs/banks/ixonia.yaml` | Seed config for the sample bank. |
| `data/ixonia_etalon.yaml` | 10-row ground truth taken from the assignment etalon table. |
| `data/Binder2_Redacted.pdf` | Sample PDF (symlink or copy from project root). |
| `data/ixonia_binder2_ocr.txt` | Sample OCR text (symlink or copy). |
| `tests/conftest.py` | Shared fixtures: synthetic PDF generator (reportlab), LLM mock factory, sample IR fixtures. |
| `tests/unit/test_schemas.py` | Pydantic validators and field constraints. |
| `tests/unit/test_ingest.py` | Cascade decision logic, entropy detection, cache, with PyMuPDF and LLM mocked. |
| `tests/unit/test_segment.py` | Anchor regexes, grouping rules, LLM-fallback trigger. |
| `tests/unit/test_extract_engine.py` | SLIDE windowing, dedup, reconciliation behavior, retry trigger, selective re-extract decision. |
| `tests/unit/test_bank_config.py` | YAML loading, detection by required tokens, auto-discovery JSON parsing. |
| `tests/unit/test_orchestrator.py` | Glue logic, error handling, hybrid return type. |
| `tests/unit/test_eval.py` | Metric calculations against fixture statements. |
| `tests/integration/test_synthetic_e2e.py` | End-to-end on a 3-page reportlab-generated PDF with a fake LLM that returns a scripted response. |
| `tests/etalon/test_ixonia_live.py` | `@pytest.mark.live` real-API test against the 10-row etalon. |

Files NOT covered above are out of scope for MVP (no auth module, no DB, no observability stack).

---

## Phase 0 — Project skeleton and dependencies

### Task 0.1: Create `pyproject.toml` with full dependency set

**Files:**
- Create: `pyproject.toml`

- [ ] **Step 1: Write `pyproject.toml`**

```toml
[project]
name = "bse"
version = "0.1.0"
description = "Bank Statement Extraction Agent (dobs.ai test task)"
requires-python = ">=3.11"
dependencies = [
  "pymupdf>=1.24",
  "pillow>=10.0",
  "openai>=1.40",
  "instructor>=1.7",
  "pydantic>=2.7",
  "pyyaml>=6.0",
  "structlog>=24.1",
  "tenacity>=8.2",
  "pandas>=2.2",
  "streamlit>=1.36",
  "streamlit-pdf-viewer>=0.0.19",
]

[project.optional-dependencies]
dev = [
  "pytest>=8.0",
  "pytest-asyncio>=0.23",
  "reportlab>=4.1",
  "ruff>=0.5",
]

[project.scripts]
bse = "bse.cli:main"

[tool.pytest.ini_options]
asyncio_mode = "auto"
markers = [
  "live: real LLM API calls (run with --run-live)",
]
addopts = "-q"
testpaths = ["tests"]

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B"]
```

- [ ] **Step 2: Verify Python is 3.11+**

Run: `python3 --version`
Expected: `Python 3.11.x` or higher. If lower — abort and ask user to install 3.11.

- [ ] **Step 3: Create venv and install**

Run:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```
Expected: installation completes without errors.

- [ ] **Step 4: Verify import works**

Run: `python -c "import pymupdf, instructor, pydantic, streamlit; print('ok')"`
Expected: `ok`.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml
git commit -m "Add pyproject with full dependency set for bse package"
```

### Task 0.2: Create package skeleton and CI-ready test scaffold

**Files:**
- Create: `bse/__init__.py`
- Create: `bse/cli.py` (stub)
- Create: `tests/__init__.py`
- Create: `tests/conftest.py` (empty for now)
- Create: `tests/unit/__init__.py`
- Create: `tests/integration/__init__.py`
- Create: `tests/etalon/__init__.py`

- [ ] **Step 1: Create `bse/__init__.py`**

```python
"""Bank Statement Extraction Agent."""

__version__ = "0.1.0"
```

- [ ] **Step 2: Create `bse/cli.py` stub**

```python
"""CLI entry point. Subcommands added in later phases."""
from __future__ import annotations

import sys


def main() -> int:
    print("bse CLI not implemented yet", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 3: Create empty test scaffolding files**

For each of `tests/__init__.py`, `tests/unit/__init__.py`, `tests/integration/__init__.py`, `tests/etalon/__init__.py`, `tests/conftest.py` — write an empty file (single newline is fine).

- [ ] **Step 4: Verify pytest discovers 0 tests cleanly**

Run: `pytest`
Expected: `no tests ran` (exit code 5) or `0 passed`. No collection errors.

- [ ] **Step 5: Commit**

```bash
git add bse/ tests/
git commit -m "Add bse package skeleton and empty pytest scaffold"
```

### Task 0.3: Materialize sample data under `data/`

**Files:**
- Create: `data/Binder2_Redacted.pdf` (copy from repo root)
- Create: `data/ixonia_binder2_ocr.txt` (copy from repo root)
- Modify: `.gitignore` — add `data/*.pdf` and `data/*.txt` since the sample PDF is 53MB

- [ ] **Step 1: Copy sample files into `data/`**

Run:
```bash
mkdir -p data
cp Binder2_Redacted.pdf data/
cp ixonia_binder2_ocr.txt data/
```

- [ ] **Step 2: Add a `data/.gitkeep` so the directory exists in git**

Run: `touch data/.gitkeep`

- [ ] **Step 3: Append size-based ignores to `.gitignore`**

Append to `.gitignore`:
```
# Sample data (kept local, too large for git)
data/*.pdf
data/*.txt
!data/.gitkeep
```

- [ ] **Step 4: Verify `git status` does not list the sample files**

Run: `git status`
Expected: only `.gitignore` and `data/.gitkeep` are unstaged; the PDF and TXT do not appear.

- [ ] **Step 5: Commit**

```bash
git add .gitignore data/.gitkeep
git commit -m "Reserve data/ for local sample files (ignored in git)"
```

### Task 0.4: Build ground-truth etalon YAML from the assignment table

**Files:**
- Create: `data/ixonia_etalon.yaml`

- [ ] **Step 1: Write `data/ixonia_etalon.yaml` with all 10 rows from the assignment etalon table**

Note: The `total_transactions` field is `deposits_count + withdrawals_count`. For rows where `account_last4` ends with `*` in the assignment, drop the asterisk (it is an OCR artifact, the real value is the 4 digits). Rows 1, 2, 9 in the assignment all read "1664" in the redacted PDF but the etalon table lists "1664" / "1664*" / "4664" — keep the value exactly as printed in the table. Use the assignment-listed value.

```yaml
- statement_id: 1
  pdf: data/Binder2_Redacted.pdf
  period_start: 2025-04-01
  period_end: 2025-04-30
  account_last4: "1664"
  bank: "Ixonia Bank"
  summary:
    beginning_balance: 597068.70
    ending_balance: 509121.59
    deposits_total: 1214254.05
    deposits_count: 81
    withdrawals_total: 1302201.16
    withdrawals_count: 111
  total_transactions: 192

- statement_id: 2
  pdf: data/Binder2_Redacted.pdf
  period_start: 2025-05-01
  period_end: 2025-05-31
  account_last4: "1664"
  bank: "Ixonia Bank"
  summary:
    beginning_balance: 509121.59
    ending_balance: 164340.35
    deposits_total: 926416.11
    deposits_count: 95
    withdrawals_total: 1271197.35
    withdrawals_count: 142
  total_transactions: 237

- statement_id: 3
  pdf: data/Binder2_Redacted.pdf
  period_start: 2024-06-01
  period_end: 2024-06-30
  account_last4: "1664"
  bank: "Ixonia Bank"
  summary:
    deposits_total: 1050851.95
    deposits_count: 63
    withdrawals_total: 1158172.87
    withdrawals_count: 99
  total_transactions: 162

- statement_id: 4
  pdf: data/Binder2_Redacted.pdf
  period_start: 2024-07-01
  period_end: 2024-07-31
  account_last4: "4664"
  bank: "Ixonia Bank"
  summary:
    deposits_total: 848578.92
    deposits_count: 84
    withdrawals_total: 901281.55
    withdrawals_count: 82
  total_transactions: 166

- statement_id: 5
  pdf: data/Binder2_Redacted.pdf
  period_start: 2024-08-01
  period_end: 2024-08-31
  account_last4: "4664"
  bank: "Ixonia Bank"
  summary:
    deposits_total: 1178227.39
    deposits_count: 83
    withdrawals_total: 939801.97
    withdrawals_count: 88
  total_transactions: 171

- statement_id: 6
  pdf: data/Binder2_Redacted.pdf
  period_start: 2024-09-01
  period_end: 2024-09-30
  account_last4: "4664"
  bank: "Ixonia Bank"
  summary:
    deposits_total: 1085703.81
    deposits_count: 71
    withdrawals_total: 1143851.49
    withdrawals_count: 118
  total_transactions: 189

- statement_id: 7
  pdf: data/Binder2_Redacted.pdf
  period_start: 2024-09-01
  period_end: 2024-09-30
  account_last4: "4623"
  bank: "Ixonia Bank"
  summary:
    deposits_total: 336565.07
    deposits_count: 13
    withdrawals_total: 336565.07
    withdrawals_count: 35
  total_transactions: 48

- statement_id: 8
  pdf: data/Binder2_Redacted.pdf
  period_start: 2024-10-01
  period_end: 2024-10-31
  account_last4: "4664"
  bank: "Ixonia Bank"
  summary:
    deposits_total: 1187061.65
    deposits_count: 83
    withdrawals_total: 1168104.30
    withdrawals_count: 96
  total_transactions: 179

- statement_id: 9
  pdf: data/Binder2_Redacted.pdf
  period_start: 2024-11-01
  period_end: 2024-11-30
  account_last4: "4664"
  bank: "Ixonia Bank"
  summary:
    deposits_total: 847969.53
    deposits_count: 75
    withdrawals_total: 1137901.02
    withdrawals_count: 120
  total_transactions: 195

- statement_id: 10
  pdf: data/Binder2_Redacted.pdf
  period_start: 2024-12-01
  period_end: 2024-12-31
  account_last4: "4664"
  bank: "Ixonia Bank"
  summary:
    deposits_total: 1223865.12
    deposits_count: 67
    withdrawals_total: 835110.45
    withdrawals_count: 65
  total_transactions: 132
```

Note: rows 3–10 do not have `beginning_balance` and `ending_balance` because the etalon table only lists deposits/withdrawals/counts for those. The reconciliation metric on those rows uses only the internal-consistency variant (does the model's own beginning + Σ − Σ match the model's own ending?), not against ground truth.

- [ ] **Step 2: Validate the YAML loads**

Run:
```bash
python -c "import yaml, pathlib; data = yaml.safe_load(pathlib.Path('data/ixonia_etalon.yaml').read_text()); assert len(data) == 10; print('ok,', len(data), 'rows')"
```
Expected: `ok, 10 rows`.

- [ ] **Step 3: Commit**

```bash
git add data/ixonia_etalon.yaml
git commit -m "Add Ixonia 10-row etalon ground truth from assignment table"
```

---

## Phase 1 — Schemas (foundation)

### Task 1.1: Define IR schemas

**Files:**
- Create: `bse/schemas.py`
- Create: `tests/unit/test_schemas.py`

- [ ] **Step 1: Write the failing test for IR**

Add to `tests/unit/test_schemas.py`:

```python
from bse.schemas import Document, Page, WordBBox


def test_page_round_trip():
    p = Page(
        number=1,
        text="hello world",
        words=[WordBBox(text="hello", page=1, x=0.0, y=0.0, w=10.0, h=2.0)],
        source="text_layer",
        confidence=1.0,
    )
    assert p.model_dump()["source"] == "text_layer"


def test_document_holds_pages():
    p = Page(number=1, text="", words=[], source="ocr", confidence=0.8)
    d = Document(pages=[p], md5="abc")
    assert d.md5 == "abc"
    assert d.pages[0].number == 1
```

- [ ] **Step 2: Run, expect ImportError**

Run: `pytest tests/unit/test_schemas.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'bse.schemas'`.

- [ ] **Step 3: Implement IR in `bse/schemas.py`**

```python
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
```

- [ ] **Step 4: Verify tests pass**

Run: `pytest tests/unit/test_schemas.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/schemas.py tests/unit/test_schemas.py
git commit -m "Add IR Pydantic schemas (WordBBox, Page, Document)"
```

### Task 1.2: Domain schemas (Account, Summary, Transaction, Reconciliation, Statement)

**Files:**
- Modify: `bse/schemas.py`
- Modify: `tests/unit/test_schemas.py`

- [ ] **Step 1: Add tests for domain schemas and the reconciliation validator**

Append to `tests/unit/test_schemas.py`:

```python
from decimal import Decimal
from datetime import date

from bse.schemas import (
    Account, BBox, Period, Reconciliation, Statement, Summary, Transaction,
)
import pytest


def _make_summary(b: str, e: str, dt: str, dc: int, wt: str, wc: int) -> Summary:
    return Summary(
        beginning_balance=Decimal(b),
        ending_balance=Decimal(e),
        deposits_total=Decimal(dt),
        deposits_count=dc,
        withdrawals_total=Decimal(wt),
        withdrawals_count=wc,
    )


def _t(d: str, dep: str | None, wd: str | None) -> Transaction:
    return Transaction(
        date=date.fromisoformat(d),
        description="x",
        deposit=Decimal(dep) if dep else None,
        withdrawal=Decimal(wd) if wd else None,
    )


def _stmt(txs: list[Transaction], summary: Summary) -> Statement:
    return Statement(
        account=Account(
            bank="X Bank",
            account_last4="0001",
            period=Period(start=date(2025, 1, 1), end=date(2025, 1, 31)),
        ),
        summary=summary,
        transactions=txs,
        reconciliation=Reconciliation(ok=True, delta=Decimal("0"), iterations=0, reason=None),
        confidence=1.0,
    )


def test_reconcile_passes_when_balanced():
    s = _stmt(
        [_t("2025-01-01", "100", None), _t("2025-01-02", None, "40")],
        _make_summary("500", "560", "100", 1, "40", 1),
    )
    assert s.reconciliation.ok is True


def test_reconcile_fails_on_imbalance():
    with pytest.raises(ValueError, match="Balance equation off"):
        _stmt(
            [_t("2025-01-01", "100", None)],
            _make_summary("500", "999", "100", 1, "0", 0),
        )


def test_transaction_allows_optional_bbox_and_running_balance():
    t = Transaction(
        date=date(2025, 1, 1),
        description="x",
        deposit=Decimal("10"),
        withdrawal=None,
        running_balance=Decimal("510"),
        source_bbox=BBox(page=1, x=1, y=1, w=1, h=1),
        redacted=False,
    )
    assert t.source_bbox.page == 1
```

- [ ] **Step 2: Run, expect failures**

Run: `pytest tests/unit/test_schemas.py -v`
Expected: 3 new tests fail with `ImportError` (Account/Summary/etc not yet defined).

- [ ] **Step 3: Add domain schemas to `bse/schemas.py`**

Append to `bse/schemas.py`:

```python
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
```

- [ ] **Step 4: Verify all tests pass**

Run: `pytest tests/unit/test_schemas.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/schemas.py tests/unit/test_schemas.py
git commit -m "Add domain schemas with reconciliation validator on Statement"
```

### Task 1.3: Add `Statement.unvalidated()` helper for exhausted-retry path

**Files:**
- Modify: `bse/schemas.py`
- Modify: `tests/unit/test_schemas.py`

- [ ] **Step 1: Add test**

Append to `tests/unit/test_schemas.py`:

```python
def test_statement_unvalidated_skips_reconcile_check():
    # An imbalanced Statement should be constructable when we want to surface
    # reconciliation.ok=False without throwing.
    s = Statement.unvalidated(
        account=Account(
            bank="X", account_last4="0001",
            period=Period(start=date(2025, 1, 1), end=date(2025, 1, 31)),
        ),
        summary=_make_summary("500", "999", "0", 0, "0", 0),
        transactions=[],
        reconciliation=Reconciliation(
            ok=False, delta=Decimal("-499"), iterations=2, reason="exhausted retries"
        ),
        confidence=0.3,
    )
    assert s.reconciliation.ok is False
    assert s.summary.ending_balance == Decimal("999")
```

- [ ] **Step 2: Run, expect failure**

Run: `pytest tests/unit/test_schemas.py::test_statement_unvalidated_skips_reconcile_check -v`
Expected: FAIL — `AttributeError: type object 'Statement' has no attribute 'unvalidated'`.

- [ ] **Step 3: Add `unvalidated` classmethod to `Statement`**

In `bse/schemas.py`, inside `class Statement(BaseModel)`:

```python
    @classmethod
    def unvalidated(cls, **fields) -> "Statement":
        """Construct a Statement without running the reconciliation validator.

        Used when we have already exhausted retries and need to surface the
        imbalanced result with reconciliation.ok=False instead of raising.
        """
        return cls.model_construct(**fields)
```

- [ ] **Step 4: Verify passes**

Run: `pytest tests/unit/test_schemas.py -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/schemas.py tests/unit/test_schemas.py
git commit -m "Add Statement.unvalidated() escape hatch for exhausted retries"
```

### Task 1.4: Segmentation, bank-config, and result schemas

**Files:**
- Modify: `bse/schemas.py`
- Modify: `tests/unit/test_schemas.py`

- [ ] **Step 1: Add test for each schema**

Append to `tests/unit/test_schemas.py`:

```python
from bse.schemas import (
    BankConfig, BankConfigCandidate, DetectedSpan, ExtractionResult,
    SegmentationResult, StatementSpan,
)


def test_statement_span_minimal():
    page = Page(number=1, text="", words=[], source="text_layer", confidence=1.0)
    span = StatementSpan(
        pages=[page],
        account_last4="4664",
        period_start=date(2025, 4, 1),
        period_end=date(2025, 4, 30),
        bank_name="Ixonia Bank",
        detection_method="anchor",
    )
    assert span.detection_method == "anchor"


def test_bank_config_loads_from_dict():
    cfg = BankConfig.model_validate({
        "name": "Ixonia Bank",
        "aliases": ["Ixonia"],
        "detection": {"required_tokens": ["Ixonia Bank"], "account_format": "XXXXXX####"},
        "period": {"date_format": "%m/%d/%Y",
                   "period_anchors": {"start": "Beginning Balance as of",
                                      "end": "Ending Balance as of"}},
        "table": {
            "section_anchors": {"transactions": ["MISCELLANEOUS DEBITS & CREDITS"]},
            "columns": {"date": ["Date"], "description": ["Description"],
                        "deposit": ["Deposits"], "withdrawal": ["Withdrawals"],
                        "balance": ["Balance"]},
            "date_in_description": False,
        },
        "currency": {"default": "USD", "symbol": "$"},
    })
    assert cfg.name == "Ixonia Bank"


def test_extraction_result_round_trip():
    page = Page(number=1, text="", words=[], source="text_layer", confidence=1.0)
    stmt = _stmt(
        [_t("2025-01-01", "100", None), _t("2025-01-02", None, "40")],
        _make_summary("500", "560", "100", 1, "40", 1),
    )
    er = ExtractionResult(
        statements=[stmt],
        bundle=False,
        document_md5="abc",
        total_pages=1,
        total_extraction_seconds=1.0,
        total_cost_usd=0.01,
    )
    assert er.bundle is False
```

- [ ] **Step 2: Run, expect failures**

Run: `pytest tests/unit/test_schemas.py -v`
Expected: 3 new tests fail with `ImportError`.

- [ ] **Step 3: Add segmentation, bank-config, and result schemas**

Append to `bse/schemas.py`:

```python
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
```

- [ ] **Step 4: Verify passes**

Run: `pytest tests/unit/test_schemas.py -v`
Expected: 9 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/schemas.py tests/unit/test_schemas.py
git commit -m "Add segmentation, bank-config, and ExtractionResult schemas"
```

---

## Phase 2 — Ingest (L1)

### Task 2.1: PyMuPDF text-layer extractor with bbox

**Files:**
- Create: `bse/ingest.py`
- Create: `tests/conftest.py` (replace empty)
- Create: `tests/unit/test_ingest.py`

- [ ] **Step 1: Add a reportlab-based synthetic PDF fixture in `conftest.py`**

Replace `tests/conftest.py` with:

```python
"""Shared test fixtures."""
from __future__ import annotations

from pathlib import Path

import pytest
from reportlab.pdfgen import canvas


@pytest.fixture()
def text_pdf_path(tmp_path: Path) -> Path:
    """A 2-page PDF with selectable text — exercises the text-layer path."""
    p = tmp_path / "text.pdf"
    c = canvas.Canvas(str(p))
    c.setFont("Helvetica", 12)
    c.drawString(72, 720, "Beginning Balance as of 04/01/2025")
    c.drawString(72, 700, "Apr 01 PAYMENT 1809.28")
    c.drawString(72, 680, "Apr 02 DEPOSIT 7075.60")
    c.showPage()
    c.drawString(72, 720, "Ending Balance as of 04/30/2025")
    c.drawString(72, 700, "Apr 30 FEE 12.50")
    c.showPage()
    c.save()
    return p


@pytest.fixture()
def empty_pdf_path(tmp_path: Path) -> Path:
    """A blank PDF — text-layer returns nothing, exercises the OCR fallback."""
    p = tmp_path / "empty.pdf"
    c = canvas.Canvas(str(p))
    c.showPage()
    c.save()
    return p
```

- [ ] **Step 2: Add failing test**

Create `tests/unit/test_ingest.py`:

```python
from pathlib import Path

from bse.ingest import extract_text_layer
from bse.schemas import Page


def test_text_layer_extracts_words_and_bboxes(text_pdf_path: Path):
    pages = extract_text_layer(text_pdf_path)
    assert len(pages) == 2
    assert isinstance(pages[0], Page)
    assert pages[0].source == "text_layer"
    assert any("Beginning" in w.text for w in pages[0].words)
    # Sanity: bboxes are non-zero.
    assert all(w.w > 0 and w.h > 0 for w in pages[0].words)


def test_text_layer_returns_empty_pages_for_blank_pdf(empty_pdf_path: Path):
    pages = extract_text_layer(empty_pdf_path)
    assert len(pages) == 1
    assert pages[0].words == []
    assert pages[0].text == ""
```

- [ ] **Step 3: Run, expect ImportError**

Run: `pytest tests/unit/test_ingest.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'bse.ingest'`.

- [ ] **Step 4: Implement `extract_text_layer`**

Create `bse/ingest.py`:

```python
"""L1: Ingest and OCR cascade.

extract_text_layer  — PyMuPDF, primary path.
"""
from __future__ import annotations

from pathlib import Path

import pymupdf

from bse.schemas import Page, WordBBox


def extract_text_layer(pdf_path: Path | str) -> list[Page]:
    """Extract text + word bboxes per page via PyMuPDF.

    Returns a list of Page objects with source="text_layer" and
    confidence=1.0. Pages with no extractable text return empty words and
    empty text — the caller decides whether to fall back to OCR.
    """
    pdf_path = Path(pdf_path)
    doc = pymupdf.open(str(pdf_path))
    pages: list[Page] = []
    try:
        for i, page in enumerate(doc, start=1):
            words_raw = page.get_text("words")  # list of (x0, y0, x1, y1, text, ...)
            words: list[WordBBox] = []
            text_parts: list[str] = []
            for w in words_raw:
                x0, y0, x1, y1, text, *_ = w
                words.append(WordBBox(
                    text=text,
                    page=i,
                    x=float(x0),
                    y=float(y0),
                    w=float(x1 - x0),
                    h=float(y1 - y0),
                ))
                text_parts.append(text)
            pages.append(Page(
                number=i,
                text=" ".join(text_parts),
                words=words,
                source="text_layer",
                confidence=1.0,
            ))
    finally:
        doc.close()
    return pages
```

- [ ] **Step 5: Verify passes**

Run: `pytest tests/unit/test_ingest.py -v`
Expected: 2 passed.

- [ ] **Step 6: Commit**

```bash
git add bse/ingest.py tests/conftest.py tests/unit/test_ingest.py
git commit -m "Add PyMuPDF text-layer extractor with per-word bboxes"
```

### Task 2.2: Reading-order entropy detection

**Files:**
- Modify: `bse/ingest.py`
- Modify: `tests/unit/test_ingest.py`

- [ ] **Step 1: Add failing tests**

Append to `tests/unit/test_ingest.py`:

```python
from bse.ingest import reading_order_entropy
from bse.schemas import WordBBox


def _w(text: str, y: float) -> WordBBox:
    return WordBBox(text=text, page=1, x=0.0, y=y, w=10.0, h=2.0)


def test_entropy_zero_for_monotonic_words():
    words = [_w("a", 0), _w("b", 10), _w("c", 20), _w("d", 30)]
    assert reading_order_entropy(words) == 0.0


def test_entropy_high_for_shuffled_words():
    words = [_w("a", 0), _w("b", 30), _w("c", 10), _w("d", 40), _w("e", 5)]
    # 2 back-jumps (b->c and d->e) out of 4 transitions = 0.5
    assert reading_order_entropy(words) == 0.5


def test_entropy_empty_words_returns_zero():
    assert reading_order_entropy([]) == 0.0
```

- [ ] **Step 2: Run, expect ImportError**

Run: `pytest tests/unit/test_ingest.py::test_entropy_zero_for_monotonic_words -v`
Expected: FAIL — `ImportError: cannot import name 'reading_order_entropy'`.

- [ ] **Step 3: Implement**

Append to `bse/ingest.py`:

```python
def reading_order_entropy(words: list[WordBBox]) -> float:
    """Fraction of y-coordinate back-jumps between consecutive words.

    A page where PyMuPDF returns words in proper reading order has a low
    score (close to 0). A multi-column layout where columns are interleaved
    produces many back-jumps and a high score.
    """
    if len(words) < 2:
        return 0.0
    back_jumps = 0
    for prev, curr in zip(words, words[1:]):
        if curr.y < prev.y:
            back_jumps += 1
    return back_jumps / (len(words) - 1)
```

- [ ] **Step 4: Verify passes**

Run: `pytest tests/unit/test_ingest.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/ingest.py tests/unit/test_ingest.py
git commit -m "Add reading-order entropy heuristic for text-layer quality"
```

### Task 2.3: Page-level cascade decision (no OCR/vision yet — mocked)

**Files:**
- Modify: `bse/ingest.py`
- Modify: `tests/unit/test_ingest.py`

- [ ] **Step 1: Add failing tests for `ingest_document`**

Append to `tests/unit/test_ingest.py`:

```python
import hashlib

from bse.ingest import ingest_document
from bse.schemas import Document


def test_ingest_uses_text_layer_when_quality_is_good(text_pdf_path: Path):
    doc = ingest_document(text_pdf_path, ocr_fn=None, vision_fn=None)
    assert isinstance(doc, Document)
    assert all(p.source == "text_layer" for p in doc.pages)
    assert doc.md5 == hashlib.md5(text_pdf_path.read_bytes()).hexdigest()


def test_ingest_falls_back_to_ocr_when_text_layer_empty(empty_pdf_path: Path):
    calls: list[int] = []

    def fake_ocr(pdf_path: Path, page_number: int) -> tuple[str, list]:
        calls.append(page_number)
        return ("OCR-derived text", [])

    doc = ingest_document(empty_pdf_path, ocr_fn=fake_ocr, vision_fn=None)
    assert calls == [1]
    assert doc.pages[0].source == "ocr"
    assert doc.pages[0].text == "OCR-derived text"


def test_ingest_falls_back_to_vision_when_ocr_returns_empty(empty_pdf_path: Path):
    def empty_ocr(pdf_path: Path, page_number: int) -> tuple[str, list]:
        return ("", [])

    vision_calls: list[int] = []

    def fake_vision(pdf_path: Path, page_number: int) -> tuple[str, list]:
        vision_calls.append(page_number)
        return ("vision text", [])

    doc = ingest_document(empty_pdf_path, ocr_fn=empty_ocr, vision_fn=fake_vision)
    assert vision_calls == [1]
    assert doc.pages[0].source == "vision"
```

- [ ] **Step 2: Run, expect ImportError**

Run: `pytest tests/unit/test_ingest.py::test_ingest_uses_text_layer_when_quality_is_good -v`
Expected: FAIL — `ImportError`.

- [ ] **Step 3: Implement `ingest_document` with the cascade**

Append to `bse/ingest.py`:

```python
import hashlib
from collections.abc import Callable

from bse.schemas import Document

OCRFn = Callable[[Path, int], tuple[str, list[WordBBox]]]
VisionFn = Callable[[Path, int], tuple[str, list[WordBBox]]]


def _text_layer_is_good(page: Page) -> bool:
    return len(page.words) >= 30 and reading_order_entropy(page.words) < 0.3


def ingest_document(
    pdf_path: Path | str,
    ocr_fn: OCRFn | None = None,
    vision_fn: VisionFn | None = None,
) -> Document:
    """Run the L1 cascade on a PDF, producing a unified IR.

    For each page:
      1. Try PyMuPDF text layer; accept if >=30 words and entropy < 0.3.
      2. Else call ocr_fn(pdf, page); accept if non-empty.
      3. Else call vision_fn(pdf, page) as last resort.

    The callbacks are passed in (rather than imported) so the orchestrator
    decides which OCR/vision client to use and tests can mock them cheaply.
    """
    pdf_path = Path(pdf_path)
    md5 = hashlib.md5(pdf_path.read_bytes()).hexdigest()
    text_pages = extract_text_layer(pdf_path)
    result: list[Page] = []
    for page in text_pages:
        if _text_layer_is_good(page):
            result.append(page)
            continue
        if ocr_fn is not None:
            text, words = ocr_fn(pdf_path, page.number)
            if text.strip():
                result.append(Page(
                    number=page.number, text=text, words=words,
                    source="ocr", confidence=0.85,
                ))
                continue
        if vision_fn is not None:
            text, words = vision_fn(pdf_path, page.number)
            result.append(Page(
                number=page.number, text=text, words=words,
                source="vision", confidence=0.70,
            ))
            continue
        # No fallback wired and text layer is bad: keep the empty page.
        result.append(page)
    return Document(pages=result, md5=md5)
```

- [ ] **Step 4: Verify**

Run: `pytest tests/unit/test_ingest.py -v`
Expected: 8 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/ingest.py tests/unit/test_ingest.py
git commit -m "Add ingest_document cascade with text-layer / OCR / vision fallbacks"
```

### Task 2.4: IR cache by `(md5, page)`

**Files:**
- Modify: `bse/ingest.py`
- Modify: `tests/unit/test_ingest.py`

- [ ] **Step 1: Add failing test**

Append to `tests/unit/test_ingest.py`:

```python
def test_ingest_uses_cache_on_second_call(text_pdf_path: Path, tmp_path: Path):
    cache_dir = tmp_path / "cache"
    doc1 = ingest_document(text_pdf_path, ocr_fn=None, vision_fn=None,
                           cache_dir=cache_dir)
    # Mutate the underlying file? No — we just want a second call to be a hit.
    doc2 = ingest_document(text_pdf_path, ocr_fn=None, vision_fn=None,
                           cache_dir=cache_dir)
    assert doc1.model_dump() == doc2.model_dump()
    # Cache file should exist.
    assert (cache_dir / f"{doc1.md5}.json").exists()
```

- [ ] **Step 2: Run, expect failure**

Run: `pytest tests/unit/test_ingest.py::test_ingest_uses_cache_on_second_call -v`
Expected: FAIL — `TypeError: ingest_document() got an unexpected keyword argument 'cache_dir'`.

- [ ] **Step 3: Add `cache_dir` parameter and on-disk caching**

Modify `ingest_document` signature and body in `bse/ingest.py`:

```python
import json


def ingest_document(
    pdf_path: Path | str,
    ocr_fn: OCRFn | None = None,
    vision_fn: VisionFn | None = None,
    cache_dir: Path | None = None,
) -> Document:
    pdf_path = Path(pdf_path)
    md5 = hashlib.md5(pdf_path.read_bytes()).hexdigest()
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"{md5}.json"
        if cache_file.exists():
            return Document.model_validate_json(cache_file.read_text())
    # ... existing cascade body unchanged ...
    doc = Document(pages=result, md5=md5)
    if cache_dir is not None:
        cache_file.write_text(doc.model_dump_json())
    return doc
```

(Re-insert the existing cascade body inside this signature; do not duplicate the function.)

- [ ] **Step 4: Verify**

Run: `pytest tests/unit/test_ingest.py -v`
Expected: 9 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/ingest.py tests/unit/test_ingest.py
git commit -m "Cache Document IR on disk by md5"
```

### Task 2.5: Manual smoke check on Ixonia sample

**Files:**
- None to modify; this is a calibration step that may produce notes for `notes.txt`.

- [ ] **Step 1: Run ingest on the Ixonia sample in a Python shell**

Run:
```bash
python -c "
from bse.ingest import ingest_document, reading_order_entropy
doc = ingest_document('data/Binder2_Redacted.pdf')
print(f'pages: {len(doc.pages)}')
src = [p.source for p in doc.pages]
print(f'sources: text_layer={src.count(\"text_layer\")}, ocr={src.count(\"ocr\")}, vision={src.count(\"vision\")}')
worst = max(doc.pages, key=lambda p: reading_order_entropy(p.words))
print(f'worst page entropy: page {worst.number}, entropy={reading_order_entropy(worst.words):.3f}, words={len(worst.words)}')
"
```
Expected: all 99 pages classified, mostly `text_layer`. Worst-entropy page is logged for review.

- [ ] **Step 2: Note observations in `notes.txt`**

Append a short paragraph describing how many pages took each path and whether the 0.3 entropy threshold looks right for this sample. If many pages went to OCR despite obvious text — drop the threshold to 0.5 and rerun. Record the final value.

- [ ] **Step 3: Commit calibration note**

```bash
git add notes.txt
git commit -m "Calibrate ingest entropy threshold on Ixonia sample"
```

---

## Phase 3 — LLM client (shared by L2/L3/L4)

### Task 3.1: Instructor wrapper around OpenAI SDK pointed at Z.ai

**Files:**
- Create: `bse/llm.py`
- Create: `tests/unit/test_llm.py`

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_llm.py`:

```python
from bse.llm import LLMClient


def test_llm_client_reads_env(monkeypatch):
    monkeypatch.setenv("ZAI_API_KEY", "test-key-123")
    monkeypatch.setenv("ZAI_BASE_URL", "https://api.z.ai/api/paas/v4")
    c = LLMClient.from_env()
    assert c.text_model == "glm-4.6"
    assert c.api_key == "test-key-123"


def test_llm_client_raises_when_no_key(monkeypatch):
    monkeypatch.delenv("ZAI_API_KEY", raising=False)
    import pytest
    with pytest.raises(RuntimeError, match="ZAI_API_KEY"):
        LLMClient.from_env()
```

- [ ] **Step 2: Run, expect ImportError**

Run: `pytest tests/unit/test_llm.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'bse.llm'`.

- [ ] **Step 3: Implement `LLMClient`**

Create `bse/llm.py`:

```python
"""LLM client abstraction.

Wraps the OpenAI SDK pointed at the Z.ai OpenAI-compatible endpoint and
adapts it through Instructor for structured outputs. One shared client is
constructed by the orchestrator and passed to L2/L3/L4 helpers.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TypeVar

import instructor
from openai import AsyncOpenAI
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


@dataclass
class LLMClient:
    api_key: str
    base_url: str
    text_model: str = "glm-4.6"
    vision_model: str = "glm-4.6v"
    ocr_model: str = "glm-ocr"

    @classmethod
    def from_env(cls) -> "LLMClient":
        api_key = os.environ.get("ZAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ZAI_API_KEY environment variable is required. "
                "Set it to your Z.ai API key."
            )
        base_url = os.environ.get("ZAI_BASE_URL", "https://api.z.ai/api/paas/v4")
        return cls(api_key=api_key, base_url=base_url)

    def _raw(self) -> AsyncOpenAI:
        return AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)

    def structured(self) -> instructor.AsyncInstructor:
        """Async Instructor client in tool-calling mode (most reliable on GLM)."""
        return instructor.from_openai(self._raw(), mode=instructor.Mode.TOOLS)
```

- [ ] **Step 4: Verify**

Run: `pytest tests/unit/test_llm.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/llm.py tests/unit/test_llm.py
git commit -m "Add LLMClient (Instructor over Z.ai OpenAI-compatible endpoint)"
```

### Task 3.2: `chat_structured()` helper with cost tracking

**Files:**
- Modify: `bse/llm.py`
- Modify: `tests/unit/test_llm.py`

- [ ] **Step 1: Add failing test using a fake instructor client**

Append to `tests/unit/test_llm.py`:

```python
import pytest
from pydantic import BaseModel

from bse.llm import LLMClient, chat_structured


class _Demo(BaseModel):
    value: int


class _FakeChoice:
    def __init__(self, msg): self.message = msg


class _FakeUsage:
    prompt_tokens = 10
    completion_tokens = 5


class _FakeResp:
    usage = _FakeUsage()
    choices = [_FakeChoice(type("M", (), {"content": '{"value": 42}'})())]


class _FakeInstructor:
    async def create_with_completion(self, **kw):
        return _Demo(value=42), _FakeResp()


@pytest.mark.asyncio
async def test_chat_structured_returns_model_and_usage():
    client = LLMClient(api_key="x", base_url="x")
    client._instructor = _FakeInstructor()  # type: ignore[attr-defined]
    result, usage = await chat_structured(
        client,
        response_model=_Demo,
        messages=[{"role": "user", "content": "hi"}],
    )
    assert result.value == 42
    assert usage.input_tokens == 10
    assert usage.output_tokens == 5
```

- [ ] **Step 2: Run, expect failure**

Run: `pytest tests/unit/test_llm.py::test_chat_structured_returns_model_and_usage -v`
Expected: FAIL — `ImportError: cannot import name 'chat_structured'`.

- [ ] **Step 3: Add `chat_structured` helper**

Append to `bse/llm.py`:

```python
@dataclass
class Usage:
    input_tokens: int
    output_tokens: int
    cost_usd: float

    @classmethod
    def from_response(cls, resp, input_price_per_1m: float, output_price_per_1m: float) -> "Usage":
        u = resp.usage
        inp = getattr(u, "prompt_tokens", 0) or 0
        out = getattr(u, "completion_tokens", 0) or 0
        cost = (inp * input_price_per_1m + out * output_price_per_1m) / 1_000_000
        return cls(input_tokens=inp, output_tokens=out, cost_usd=cost)


# GLM-4.6 published pricing (USD per 1M tokens): adjust if z.ai changes them.
GLM_4_6_INPUT_USD = 0.30
GLM_4_6_OUTPUT_USD = 0.90


async def chat_structured(
    client: LLMClient,
    *,
    response_model: type[T],
    messages: list[dict],
    model: str | None = None,
    max_retries: int = 2,
    extra: dict | None = None,
) -> tuple[T, Usage]:
    """Single structured chat completion with tool-calling JSON enforcement.

    Returns (parsed_response, usage). Cost is computed from token counts.
    """
    inst = getattr(client, "_instructor", None) or client.structured()
    obj, raw = await inst.create_with_completion(
        model=model or client.text_model,
        messages=messages,
        response_model=response_model,
        max_retries=max_retries,
        **(extra or {}),
    )
    return obj, Usage.from_response(raw, GLM_4_6_INPUT_USD, GLM_4_6_OUTPUT_USD)
```

- [ ] **Step 4: Verify**

Run: `pytest tests/unit/test_llm.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/llm.py tests/unit/test_llm.py
git commit -m "Add chat_structured helper with token-based cost tracking"
```

### Task 3.3: `ocr_page()` and `vision_page()` callbacks for L1

**Files:**
- Modify: `bse/llm.py`
- Modify: `tests/unit/test_llm.py`

- [ ] **Step 1: Write failing tests**

Append to `tests/unit/test_llm.py`:

```python
import io
from pathlib import Path

from bse.llm import LLMClient, ocr_page_via_api, render_page_png


def test_render_page_png_returns_png_bytes(text_pdf_path: Path):
    png = render_page_png(text_pdf_path, 1)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.asyncio
async def test_ocr_page_via_api_parses_response(text_pdf_path: Path, monkeypatch):
    client = LLMClient(api_key="x", base_url="x")

    class _R:
        usage = _FakeUsage()
        choices = [_FakeChoice(type("M", (), {
            "content": "<|begin_of_box|>(10,20,50,30)Hello<|end_of_box|> world"
        })())]

    class _RawClient:
        class chat:
            class completions:
                @staticmethod
                async def create(**kw):
                    return _R()

    monkeypatch.setattr(client, "_raw", lambda: _RawClient())
    text, words = await ocr_page_via_api(client, text_pdf_path, 1)
    assert "Hello" in text
    assert any(w.text == "Hello" and w.x == 10.0 for w in words)
```

- [ ] **Step 2: Run, expect failure**

Run: `pytest tests/unit/test_llm.py -v`
Expected: FAIL — `ImportError`.

- [ ] **Step 3: Implement helpers**

Append to `bse/llm.py`:

```python
import base64
import re
from pathlib import Path

import pymupdf

from bse.schemas import WordBBox


def render_page_png(pdf_path: Path, page_number: int, dpi: int = 200) -> bytes:
    """Render a single PDF page as PNG bytes."""
    doc = pymupdf.open(str(pdf_path))
    try:
        page = doc[page_number - 1]
        pix = page.get_pixmap(dpi=dpi)
        return pix.tobytes("png")
    finally:
        doc.close()


_BBOX_RE = re.compile(
    r"<\|begin_of_box\|>\((\d+),(\d+),(\d+),(\d+)\)([^<]*)<\|end_of_box\|>"
)


def _parse_glm_ocr_output(content: str, page_number: int) -> tuple[str, list[WordBBox]]:
    words: list[WordBBox] = []
    plain_parts: list[str] = []
    cursor = 0
    for m in _BBOX_RE.finditer(content):
        plain_parts.append(content[cursor:m.start()])
        x, y, x1, y1 = (float(v) for v in m.group(1, 2, 3, 4))
        text = m.group(5).strip()
        if text:
            words.append(WordBBox(text=text, page=page_number,
                                  x=x, y=y, w=x1 - x, h=y1 - y))
            plain_parts.append(text + " ")
        cursor = m.end()
    plain_parts.append(content[cursor:])
    return ("".join(plain_parts).strip(), words)


async def ocr_page_via_api(
    client: LLMClient, pdf_path: Path, page_number: int
) -> tuple[str, list[WordBBox]]:
    """OCR a single page using Z.ai GLM-OCR via vision API."""
    png = render_page_png(pdf_path, page_number)
    data_url = f"data:image/png;base64,{base64.b64encode(png).decode()}"
    raw = client._raw()
    resp = await raw.chat.completions.create(
        model=client.ocr_model,
        messages=[
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text",
                 "text": "Transcribe this page using GLM-OCR bbox markup."},
            ]},
        ],
    )
    content = resp.choices[0].message.content or ""
    return _parse_glm_ocr_output(content, page_number)


async def vision_page_via_api(
    client: LLMClient, pdf_path: Path, page_number: int
) -> tuple[str, list[WordBBox]]:
    """Last-resort vision-LLM transcription. Returns text only, no bboxes."""
    png = render_page_png(pdf_path, page_number)
    data_url = f"data:image/png;base64,{base64.b64encode(png).decode()}"
    raw = client._raw()
    resp = await raw.chat.completions.create(
        model=client.vision_model,
        messages=[
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text",
                 "text": "Transcribe the page verbatim, preserving column order."},
            ]},
        ],
    )
    return (resp.choices[0].message.content or "", [])
```

- [ ] **Step 4: Verify**

Run: `pytest tests/unit/test_llm.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/llm.py tests/unit/test_llm.py
git commit -m "Add OCR and vision page-level callbacks via Z.ai API"
```

---

## Phase 4 — Segmentation (L2)

### Task 4.1: Anchor regexes

**Files:**
- Create: `bse/segment.py`
- Create: `tests/unit/test_segment.py`

- [ ] **Step 1: Write failing tests for anchor detection**

Create `tests/unit/test_segment.py`:

```python
from bse.segment import (
    find_beginning_balance, find_ending_balance, find_account_last4, find_page_marker,
)


def test_find_beginning_balance_matches_ixonia():
    m = find_beginning_balance("Beginning Balance as of 04/01/2025 $597,068.70")
    assert m == "04/01/2025"


def test_find_ending_balance_case_insensitive():
    m = find_ending_balance("ending balance as of 04/30/2025")
    assert m == "04/30/2025"


def test_find_account_last4_handles_masking():
    assert find_account_last4("Account Number: XXXXXX4664") == "4664"
    assert find_account_last4("Account Number 4664") == "4664"
    assert find_account_last4("no number here") is None


def test_find_page_marker_returns_index_when_present():
    assert find_page_marker("Page 1 of 9") == (1, 9)
    assert find_page_marker("Page 7") == (7, None)
    assert find_page_marker("no page") is None
```

- [ ] **Step 2: Run, expect ImportError**

Run: `pytest tests/unit/test_segment.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement anchor helpers**

Create `bse/segment.py`:

```python
"""L2: Bundle segmentation. Anchor-based detector + LLM fallback."""
from __future__ import annotations

import re
from datetime import date, datetime

from bse.schemas import Page

_BEGIN_RE = re.compile(r"beginning balance as of\s+(\d{1,2}/\d{1,2}/\d{4})", re.IGNORECASE)
_END_RE = re.compile(r"ending balance as of\s+(\d{1,2}/\d{1,2}/\d{4})", re.IGNORECASE)
_ACCT_RE = re.compile(r"account number[:\s]*[*X]*(\d{3,4})", re.IGNORECASE)
_PAGE_OF_RE = re.compile(r"page\s+(\d+)\s+of\s+(\d+)", re.IGNORECASE)
_PAGE_RE = re.compile(r"\bpage\s+(\d+)\b", re.IGNORECASE)


def find_beginning_balance(text: str) -> str | None:
    m = _BEGIN_RE.search(text)
    return m.group(1) if m else None


def find_ending_balance(text: str) -> str | None:
    m = _END_RE.search(text)
    return m.group(1) if m else None


def find_account_last4(text: str) -> str | None:
    m = _ACCT_RE.search(text)
    return m.group(1) if m else None


def find_page_marker(text: str) -> tuple[int, int | None] | None:
    m = _PAGE_OF_RE.search(text)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = _PAGE_RE.search(text)
    if m:
        return int(m.group(1)), None
    return None
```

- [ ] **Step 4: Verify**

Run: `pytest tests/unit/test_segment.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/segment.py tests/unit/test_segment.py
git commit -m "Add anchor regexes for bundle segmentation"
```

### Task 4.2: Page-level anchor scan

**Files:**
- Modify: `bse/segment.py`
- Modify: `tests/unit/test_segment.py`

- [ ] **Step 1: Add failing test**

Append to `tests/unit/test_segment.py`:

```python
from datetime import date

from bse.schemas import Page
from bse.segment import PageAnchors, scan_page


def _page(num: int, text: str) -> Page:
    return Page(number=num, text=text, words=[], source="text_layer", confidence=1.0)


def test_scan_page_finds_full_anchors():
    p = _page(1, "Beginning Balance as of 04/01/2025\nAccount Number XXXXXX4664\nPage 1 of 9")
    a = scan_page(p)
    assert a.beginning_balance_date == date(2025, 4, 1)
    assert a.account_last4 == "4664"
    assert a.page_index == 1
    assert a.is_first_page is True


def test_scan_page_partial():
    p = _page(3, "Apr 03 PAYMENT 1611.95")
    a = scan_page(p)
    assert a.beginning_balance_date is None
    assert a.is_first_page is False
```

- [ ] **Step 2: Run, expect failure**

Run: `pytest tests/unit/test_segment.py -v`
Expected: FAIL — `ImportError`.

- [ ] **Step 3: Implement `scan_page`**

Append to `bse/segment.py`:

```python
from dataclasses import dataclass


@dataclass
class PageAnchors:
    page_number: int
    beginning_balance_date: date | None = None
    ending_balance_date: date | None = None
    account_last4: str | None = None
    page_index: int | None = None         # the "X" in "Page X of N", 1-indexed
    page_total: int | None = None          # the "N" in "Page X of N"

    @property
    def is_first_page(self) -> bool:
        return (self.beginning_balance_date is not None) or (self.page_index == 1)


def _parse_us_date(s: str) -> date:
    return datetime.strptime(s, "%m/%d/%Y").date()


def scan_page(page: Page) -> PageAnchors:
    pa = PageAnchors(page_number=page.number)
    if (bb := find_beginning_balance(page.text)):
        pa.beginning_balance_date = _parse_us_date(bb)
    if (eb := find_ending_balance(page.text)):
        pa.ending_balance_date = _parse_us_date(eb)
    if (acct := find_account_last4(page.text)):
        pa.account_last4 = acct
    if (mark := find_page_marker(page.text)):
        pa.page_index, pa.page_total = mark
    return pa
```

- [ ] **Step 4: Verify**

Run: `pytest tests/unit/test_segment.py -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/segment.py tests/unit/test_segment.py
git commit -m "Add page-level anchor scan returning PageAnchors"
```

### Task 4.3: Grouping rule that produces `StatementSpan` list

**Files:**
- Modify: `bse/segment.py`
- Modify: `tests/unit/test_segment.py`

- [ ] **Step 1: Add failing tests**

Append to `tests/unit/test_segment.py`:

```python
from bse.schemas import Document
from bse.segment import segment_by_anchors


def _doc(pages: list[Page]) -> Document:
    return Document(pages=pages, md5="x")


def test_segment_single_statement():
    doc = _doc([
        _page(1, "Beginning Balance as of 04/01/2025 Account Number 4664 Page 1 of 2"),
        _page(2, "Ending Balance as of 04/30/2025 Page 2 of 2"),
    ])
    spans = segment_by_anchors(doc)
    assert len(spans) == 1
    assert spans[0].account_last4 == "4664"
    assert spans[0].period_start == date(2025, 4, 1)
    assert spans[0].period_end == date(2025, 4, 30)
    assert [p.number for p in spans[0].pages] == [1, 2]


def test_segment_bundle_two_statements():
    doc = _doc([
        _page(1, "Beginning Balance as of 04/01/2025 Account 4664 Page 1 of 2"),
        _page(2, "Ending Balance as of 04/30/2025 Page 2 of 2"),
        _page(3, "Beginning Balance as of 05/01/2025 Account 4664 Page 1 of 2"),
        _page(4, "Ending Balance as of 05/31/2025 Page 2 of 2"),
    ])
    spans = segment_by_anchors(doc)
    assert len(spans) == 2
    assert spans[0].period_start == date(2025, 4, 1)
    assert spans[1].period_start == date(2025, 5, 1)


def test_segment_two_accounts_in_same_month():
    doc = _doc([
        _page(1, "Beginning Balance as of 09/01/2024 Account 4664 Page 1 of 1"),
        _page(2, "Beginning Balance as of 09/01/2024 Account 4623 Page 1 of 1"),
    ])
    spans = segment_by_anchors(doc)
    assert len(spans) == 2
    accounts = sorted(s.account_last4 for s in spans)
    assert accounts == ["4623", "4664"]
```

- [ ] **Step 2: Run, expect failure**

Run: `pytest tests/unit/test_segment.py -v`
Expected: FAIL — `ImportError`.

- [ ] **Step 3: Implement `segment_by_anchors`**

Append to `bse/segment.py`:

```python
from bse.schemas import Document, StatementSpan


def segment_by_anchors(doc: Document) -> list[StatementSpan]:
    """Group document pages into StatementSpans using anchor heuristics.

    A new span opens when a page contains either:
      * "Beginning Balance as of <date>", or
      * "Page 1 of N" without a Beginning Balance for the current span.

    All pages until the next opener (exclusive) belong to the current span.
    """
    if not doc.pages:
        return []

    anchors = [scan_page(p) for p in doc.pages]
    spans: list[StatementSpan] = []
    current_pages: list[Page] = []
    current_account: str | None = None
    current_start: date | None = None
    current_end: date | None = None

    def _flush() -> None:
        nonlocal current_pages, current_account, current_start, current_end
        if not current_pages:
            return
        spans.append(StatementSpan(
            pages=current_pages,
            account_last4=current_account,
            period_start=current_start,
            period_end=current_end,
            detection_method="anchor",
        ))
        current_pages = []
        current_account = None
        current_start = None
        current_end = None

    for page, anc in zip(doc.pages, anchors):
        opens_new = (
            anc.beginning_balance_date is not None
            or (anc.page_index == 1 and current_pages)
        )
        if opens_new:
            _flush()
            current_start = anc.beginning_balance_date
        if anc.account_last4 and (
            current_account is None or len(anc.account_last4) > len(current_account)
        ):
            current_account = anc.account_last4
        if anc.ending_balance_date:
            current_end = anc.ending_balance_date
        current_pages.append(page)
    _flush()
    return spans
```

- [ ] **Step 4: Verify**

Run: `pytest tests/unit/test_segment.py -v`
Expected: 9 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/segment.py tests/unit/test_segment.py
git commit -m "Add anchor-based bundle segmentation producing StatementSpans"
```

### Task 4.4: LLM fallback when anchors fail

**Files:**
- Modify: `bse/segment.py`
- Modify: `tests/unit/test_segment.py`

- [ ] **Step 1: Add failing tests**

Append to `tests/unit/test_segment.py`:

```python
import pytest


@pytest.mark.asyncio
async def test_segment_falls_back_to_llm_when_no_anchors():
    doc = _doc([_page(1, "some random text with no markers")])
    from bse.schemas import DetectedSpan, SegmentationResult

    async def fake_llm(pages: list[Page]) -> SegmentationResult:
        return SegmentationResult(
            spans=[DetectedSpan(
                page_start=1, page_end=1, account_last4="0000",
                period_start=date(2025, 1, 1), period_end=date(2025, 1, 31),
            )],
            confidence=0.9,
        )

    from bse.segment import segment_bundle
    spans = await segment_bundle(doc, llm_fallback=fake_llm)
    assert len(spans) == 1
    assert spans[0].detection_method == "llm_fallback"
    assert spans[0].account_last4 == "0000"


@pytest.mark.asyncio
async def test_segment_skips_llm_when_anchors_succeed():
    doc = _doc([_page(1, "Beginning Balance as of 04/01/2025 Account 4664 Page 1 of 1")])
    called = []

    async def fake_llm(pages):
        called.append(True)
        raise AssertionError("should not be called")

    from bse.segment import segment_bundle
    spans = await segment_bundle(doc, llm_fallback=fake_llm)
    assert called == []
    assert spans[0].detection_method == "anchor"
```

- [ ] **Step 2: Run, expect failure**

Run: `pytest tests/unit/test_segment.py -v`
Expected: FAIL — `ImportError: cannot import name 'segment_bundle'`.

- [ ] **Step 3: Implement `segment_bundle`**

Append to `bse/segment.py`:

```python
from collections.abc import Awaitable, Callable

from bse.schemas import DetectedSpan, SegmentationResult

LLMSegFn = Callable[[list[Page]], Awaitable[SegmentationResult]]


def _anchor_segmentation_is_suspect(doc: Document, spans: list[StatementSpan]) -> bool:
    if not spans:
        return True
    # Anchor heuristics failed if no page contains any of our anchors at all.
    has_any_anchor = any(
        scan_page(p).beginning_balance_date or scan_page(p).page_index
        for p in doc.pages
    )
    return not has_any_anchor


async def segment_bundle(
    doc: Document,
    llm_fallback: LLMSegFn | None = None,
) -> list[StatementSpan]:
    """Public segmentation entry point. Anchor-first with optional LLM fallback."""
    spans = segment_by_anchors(doc)
    if spans and not _anchor_segmentation_is_suspect(doc, spans):
        return spans
    if llm_fallback is None:
        # No fallback wired — return whatever we have, even if it's one big span.
        if not spans:
            return [StatementSpan(pages=doc.pages, detection_method="anchor")]
        return spans
    result = await llm_fallback(doc.pages[:2])
    out: list[StatementSpan] = []
    for ds in result.spans:
        page_slice = doc.pages[ds.page_start - 1: (ds.page_end or len(doc.pages))]
        out.append(StatementSpan(
            pages=page_slice,
            account_last4=ds.account_last4,
            period_start=ds.period_start,
            period_end=ds.period_end,
            detection_method="llm_fallback",
        ))
    return out
```

- [ ] **Step 4: Verify**

Run: `pytest tests/unit/test_segment.py -v`
Expected: 11 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/segment.py tests/unit/test_segment.py
git commit -m "Add segment_bundle with anchor-first / LLM-fallback strategy"
```

### Task 4.5: Calibration check on Ixonia

- [ ] **Step 1: Run segmentation on the live Ixonia document**

Run:
```bash
python -c "
import asyncio
from bse.ingest import ingest_document
from bse.segment import segment_bundle

async def main():
    doc = ingest_document('data/Binder2_Redacted.pdf')
    spans = await segment_bundle(doc, llm_fallback=None)
    for i, s in enumerate(spans, 1):
        first = s.pages[0].number if s.pages else '-'
        last = s.pages[-1].number if s.pages else '-'
        print(f'{i:>2}: pages {first}-{last}, acct={s.account_last4}, period={s.period_start} -> {s.period_end}, method={s.detection_method}')
asyncio.run(main())
"
```
Expected: 10 spans, accounts match the etalon, periods match (apr/may 2025, jun-dec 2024, plus the dual sep-2024 4664+4623 split). If the count is off, add observations to `notes.txt` and tune the grouping rule before moving on.

- [ ] **Step 2: Record findings**

Append to `notes.txt` the actual count, any mismatches, and the chosen fix (if any).

- [ ] **Step 3: Commit**

```bash
git add notes.txt
git commit -m "Calibrate segmentation against Ixonia 10-statement bundle"
```

---

## Phase 5 — Extraction Engine (L3)

### Task 5.1: Header extraction

**Files:**
- Create: `bse/extract_engine.py`
- Create: `tests/unit/test_extract_engine.py`

- [ ] **Step 1: Failing test using a fake LLM**

Create `tests/unit/test_extract_engine.py`:

```python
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
```

- [ ] **Step 2: Run, expect ImportError**

Run: `pytest tests/unit/test_extract_engine.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `extract_header`**

Create `bse/extract_engine.py`:

```python
"""L3: Extraction engine — header, SLIDE map-reduce, reconciliation loop."""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol

from bse.schemas import Account, BankConfig, StatementSpan, Summary


@dataclass
class HeaderResult:
    account: Account
    summary: Summary


class HeaderLLMCall(Protocol):
    async def __call__(self, prompt: str) -> tuple[Account, Summary]: ...


def _build_header_prompt(span: StatementSpan, bank_config: BankConfig | None) -> str:
    bank_hint = f"Bank: {bank_config.name}\n" if bank_config else ""
    page_text = span.pages[0].text if span.pages else ""
    return (
        f"{bank_hint}"
        "Extract the account header and balance summary from this bank-statement page.\n"
        "Return strict structured output via the tool call.\n\n"
        f"=== PAGE TEXT ===\n{page_text}"
    )


async def extract_header(
    span: StatementSpan,
    *,
    bank_config: BankConfig | None,
    llm_call: HeaderLLMCall,
) -> HeaderResult:
    prompt = _build_header_prompt(span, bank_config)
    account, summary = await llm_call(prompt)
    return HeaderResult(account=account, summary=summary)
```

- [ ] **Step 4: Verify**

Run: `pytest tests/unit/test_extract_engine.py -v`
Expected: 1 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/extract_engine.py tests/unit/test_extract_engine.py
git commit -m "Add header extraction with bank-config-aware prompt"
```

### Task 5.2: SLIDE windowing utility

**Files:**
- Modify: `bse/extract_engine.py`
- Modify: `tests/unit/test_extract_engine.py`

- [ ] **Step 1: Failing tests**

Append to `tests/unit/test_extract_engine.py`:

```python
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
```

- [ ] **Step 2: Run, expect failure**

Run: `pytest tests/unit/test_extract_engine.py::test_slide_windows_basic -v`
Expected: FAIL.

- [ ] **Step 3: Implement `slide_windows`**

Append to `bse/extract_engine.py`:

```python
def slide_windows(lines: list[str], *, window: int, overlap: int) -> list[list[str]]:
    """Split a list of lines into overlapping windows.

    Each window has `window` lines; consecutive windows share `overlap` lines
    at the boundary. The last window is truncated and contains the document
    tail.
    """
    if overlap >= window:
        raise ValueError("overlap must be smaller than window")
    if not lines:
        return []
    if len(lines) <= window:
        return [list(lines)]
    step = window - overlap
    windows: list[list[str]] = []
    for start in range(0, len(lines), step):
        chunk = lines[start: start + window]
        if not chunk:
            break
        windows.append(list(chunk))
        if start + window >= len(lines):
            break
    return windows
```

- [ ] **Step 4: Verify**

Run: `pytest tests/unit/test_extract_engine.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/extract_engine.py tests/unit/test_extract_engine.py
git commit -m "Add SLIDE windowing utility"
```

### Task 5.3: Transactions table detection and map-reduce extraction

**Files:**
- Modify: `bse/extract_engine.py`
- Modify: `tests/unit/test_extract_engine.py`

- [ ] **Step 1: Failing test**

Append to `tests/unit/test_extract_engine.py`:

```python
from decimal import Decimal

from bse.extract_engine import extract_transactions
from bse.schemas import Transaction


@pytest.mark.asyncio
async def test_extract_transactions_calls_window_llm_and_merges():
    span = _span(
        "MISCELLANEOUS DEBITS & CREDITS\n"
        "Date Description Deposits Withdrawals Balance\n"
        "Apr 01 PAYMENT 1809.28 598877.98\n"
        "Apr 02 DEPOSIT 7075.60 605953.58\n"
    )
    call_count = 0

    async def fake_window_llm(prompt: str):
        nonlocal call_count
        call_count += 1
        return [
            Transaction(
                date=date(2025, 4, 1), description="PAYMENT",
                deposit=Decimal("1809.28"), withdrawal=None,
            ),
            Transaction(
                date=date(2025, 4, 2), description="DEPOSIT",
                deposit=Decimal("7075.60"), withdrawal=None,
            ),
        ]

    txs = await extract_transactions(
        span, bank_config=None, window_llm=fake_window_llm,
        window=30, overlap=4,
    )
    assert call_count >= 1
    assert [t.description for t in txs] == ["PAYMENT", "DEPOSIT"]
```

- [ ] **Step 2: Run, expect failure**

Run: `pytest tests/unit/test_extract_engine.py::test_extract_transactions_calls_window_llm_and_merges -v`
Expected: FAIL — `ImportError`.

- [ ] **Step 3: Implement table detection and `extract_transactions`**

Append to `bse/extract_engine.py`:

```python
import hashlib

from bse.schemas import Page, Transaction


def _span_text_lines(span: StatementSpan) -> list[str]:
    out: list[str] = []
    for p in span.pages:
        out.extend(p.text.splitlines())
    return out


def _table_slice(lines: list[str], bank_config: BankConfig | None) -> list[str]:
    """Trim lines to the transaction table region, using bank_config anchors."""
    if bank_config is None:
        return lines
    starts = bank_config.table.section_anchors.get("transactions", [])
    start_idx = 0
    for i, line in enumerate(lines):
        if any(s.lower() in line.lower() for s in starts):
            start_idx = i + 1
            break
    return lines[start_idx:]


def _txn_signature(t: Transaction) -> str:
    desc_hash = hashlib.md5(t.description.encode()).hexdigest()[:8]
    amt = t.deposit if t.deposit is not None else (t.withdrawal or 0)
    return f"{t.date.isoformat()}|{amt}|{desc_hash}"


WindowLLMCall = Callable[[str], Awaitable[list[Transaction]]]


async def extract_transactions(
    span: StatementSpan,
    *,
    bank_config: BankConfig | None,
    window_llm: WindowLLMCall,
    window: int = 30,
    overlap: int = 4,
) -> list[Transaction]:
    """SLIDE map-reduce: window the table region, extract per window, merge."""
    lines = _table_slice(_span_text_lines(span), bank_config)
    windows = slide_windows(lines, window=window, overlap=overlap)
    if not windows:
        return []
    header_hint = ""
    if bank_config and bank_config.table.columns:
        cols = bank_config.table.columns
        header_hint = (
            f"Columns: date={cols.date}, description={cols.description}, "
            f"deposit={cols.deposit}, withdrawal={cols.withdrawal}, "
            f"balance={cols.balance}\n"
        )
    bank_hint = f"Bank: {bank_config.name}\n" if bank_config else ""

    async def _one(window_lines: list[str]) -> list[Transaction]:
        prompt = (
            f"{bank_hint}{header_hint}"
            "Extract all transactions from the table fragment below. "
            "Return one row per transaction via the tool call. "
            "Use null for the column that does not apply.\n\n"
            "=== TABLE FRAGMENT ===\n" + "\n".join(window_lines)
        )
        return await window_llm(prompt)

    import asyncio
    results = await asyncio.gather(*(_one(w) for w in windows))

    seen: set[str] = set()
    merged: list[Transaction] = []
    for batch in results:
        for t in batch:
            sig = _txn_signature(t)
            if sig in seen:
                continue
            seen.add(sig)
            merged.append(t)
    merged.sort(key=lambda t: (t.date, t.running_balance or 0))
    return merged
```

- [ ] **Step 4: Verify**

Run: `pytest tests/unit/test_extract_engine.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/extract_engine.py tests/unit/test_extract_engine.py
git commit -m "Add SLIDE map-reduce transaction extraction with dedup"
```

### Task 5.4: bbox attachment to extracted transactions

**Files:**
- Modify: `bse/extract_engine.py`
- Modify: `tests/unit/test_extract_engine.py`

- [ ] **Step 1: Failing test**

Append to `tests/unit/test_extract_engine.py`:

```python
from bse.extract_engine import attach_bboxes
from bse.schemas import BBox, WordBBox


def test_attach_bboxes_finds_matching_word_line():
    page = Page(
        number=2,
        text="Apr 01 PAYMENT 1809.28",
        words=[
            WordBBox(text="Apr", page=2, x=10, y=100, w=20, h=10),
            WordBBox(text="01", page=2, x=35, y=100, w=15, h=10),
            WordBBox(text="PAYMENT", page=2, x=55, y=100, w=70, h=10),
            WordBBox(text="1809.28", page=2, x=200, y=100, w=50, h=10),
        ],
        source="text_layer", confidence=1.0,
    )
    span = StatementSpan(pages=[page])
    tx = Transaction(date=date(2025, 4, 1), description="PAYMENT",
                     deposit=Decimal("1809.28"), withdrawal=None)
    result = attach_bboxes([tx], span)
    assert result[0].source_bbox is not None
    assert result[0].source_bbox.page == 2
```

- [ ] **Step 2: Run, expect failure**

Run: `pytest tests/unit/test_extract_engine.py::test_attach_bboxes_finds_matching_word_line -v`
Expected: FAIL.

- [ ] **Step 3: Implement `attach_bboxes`**

Append to `bse/extract_engine.py`:

```python
def _txn_match_key(t: Transaction) -> tuple[str, str]:
    """Return (description-token, amount-token) used to find the bbox on a page."""
    amt = t.deposit if t.deposit is not None else t.withdrawal
    return (t.description.split()[0] if t.description else "",
            f"{amt:.2f}" if amt is not None else "")


def attach_bboxes(transactions: list[Transaction], span: StatementSpan) -> list[Transaction]:
    """For each transaction, find a row on a page where description-token and
    amount-token co-occur on similar y. Attach a single source_bbox covering
    that row."""
    rows: list[tuple[int, float, list[WordBBox]]] = []  # (page, y, words)
    for page in span.pages:
        by_y: dict[int, list[WordBBox]] = {}
        for w in page.words:
            key = round(w.y / 4) * 4  # 4-pt rounding to cluster a row
            by_y.setdefault(key, []).append(w)
        for y_key, ws in by_y.items():
            rows.append((page.number, float(y_key), ws))

    enriched: list[Transaction] = []
    for tx in transactions:
        desc, amt = _txn_match_key(tx)
        best: tuple[int, float, list[WordBBox]] | None = None
        for page_num, y, ws in rows:
            texts = {w.text for w in ws}
            if desc and amt and desc in texts and amt in texts:
                best = (page_num, y, ws)
                break
        if best is None:
            enriched.append(tx)
            continue
        page_num, y, ws = best
        x0 = min(w.x for w in ws)
        y0 = min(w.y for w in ws)
        x1 = max(w.x + w.w for w in ws)
        y1 = max(w.y + w.h for w in ws)
        bbox = BBox(page=page_num, x=x0, y=y0, w=x1 - x0, h=y1 - y0)
        enriched.append(tx.model_copy(update={"source_bbox": bbox}))
    return enriched
```

- [ ] **Step 4: Verify**

Run: `pytest tests/unit/test_extract_engine.py -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/extract_engine.py tests/unit/test_extract_engine.py
git commit -m "Attach source bboxes to transactions via word-row matching"
```

### Task 5.5: Reconciliation retry orchestrator

**Files:**
- Modify: `bse/extract_engine.py`
- Modify: `tests/unit/test_extract_engine.py`

- [ ] **Step 1: Failing tests**

Append to `tests/unit/test_extract_engine.py`:

```python
@pytest.mark.asyncio
async def test_extract_statement_succeeds_first_try():
    span = _span("...")

    async def header_llm(prompt):
        return Account(
            bank="X", account_last4="0001",
            period=Period(start=date(2025, 1, 1), end=date(2025, 1, 31)),
        ), Summary(
            beginning_balance=Decimal("500"), ending_balance=Decimal("560"),
            deposits_total=Decimal("100"), deposits_count=1,
            withdrawals_total=Decimal("40"), withdrawals_count=1,
        )

    async def window_llm(prompt):
        return [
            Transaction(date=date(2025, 1, 1), description="A",
                        deposit=Decimal("100"), withdrawal=None),
            Transaction(date=date(2025, 1, 2), description="B",
                        deposit=None, withdrawal=Decimal("40")),
        ]

    from bse.extract_engine import extract_statement
    stmt = await extract_statement(span, bank_config=None,
                                   header_llm=header_llm, window_llm=window_llm)
    assert stmt.reconciliation.ok is True
    assert stmt.reconciliation.iterations == 0


@pytest.mark.asyncio
async def test_extract_statement_marks_unreconciled_after_retries():
    span = _span("...")
    bad_summary = Summary(
        beginning_balance=Decimal("500"), ending_balance=Decimal("999"),
        deposits_total=Decimal("100"), deposits_count=1,
        withdrawals_total=Decimal("40"), withdrawals_count=1,
    )

    async def header_llm(prompt):
        return Account(
            bank="X", account_last4="0001",
            period=Period(start=date(2025, 1, 1), end=date(2025, 1, 31)),
        ), bad_summary

    calls = 0

    async def window_llm(prompt):
        nonlocal calls
        calls += 1
        return [Transaction(date=date(2025, 1, 1), description="A",
                            deposit=Decimal("100"), withdrawal=None)]

    from bse.extract_engine import extract_statement
    stmt = await extract_statement(span, bank_config=None,
                                   header_llm=header_llm, window_llm=window_llm,
                                   max_retries=2)
    assert stmt.reconciliation.ok is False
    assert stmt.reconciliation.iterations == 2
    # window_llm called once initially + 2 retries = 3 times
    assert calls == 3
```

- [ ] **Step 2: Run, expect failure**

Run: `pytest tests/unit/test_extract_engine.py -v`
Expected: FAIL — `ImportError`.

- [ ] **Step 3: Implement `extract_statement`**

Append to `bse/extract_engine.py`:

```python
from decimal import Decimal

from bse.schemas import Reconciliation, Statement


def _compute_reconciliation(summary: Summary, txs: list[Transaction]) -> Reconciliation:
    deposits = sum((t.deposit for t in txs if t.deposit is not None), Decimal(0))
    withdrawals = sum((t.withdrawal for t in txs if t.withdrawal is not None), Decimal(0))
    expected = summary.beginning_balance + deposits - withdrawals
    delta = summary.ending_balance - expected
    ok = abs(delta) <= Decimal("0.01")
    return Reconciliation(
        ok=ok, delta=delta, iterations=0,
        reason=None if ok else f"Balance equation off by {delta}",
    )


async def extract_statement(
    span: StatementSpan,
    *,
    bank_config: BankConfig | None,
    header_llm: HeaderLLMCall,
    window_llm: WindowLLMCall,
    window: int = 30,
    overlap: int = 4,
    max_retries: int = 2,
) -> Statement:
    header = await extract_header(span, bank_config=bank_config, llm_call=header_llm)
    txs = await extract_transactions(
        span, bank_config=bank_config, window_llm=window_llm,
        window=window, overlap=overlap,
    )
    txs = attach_bboxes(txs, span)
    recon = _compute_reconciliation(header.summary, txs)
    iteration = 0
    while not recon.ok and iteration < max_retries:
        iteration += 1
        # Full reparse with delta hint injected via window_llm wrapper.
        delta = recon.delta

        async def hinted_llm(prompt: str) -> list[Transaction]:
            hinted = (
                "PREVIOUS ATTEMPT FAILED. Balance equation off by "
                f"{delta}. Common causes: digit-flip, swapped deposit/"
                "withdrawal column, missed transaction, parenthesis-negative "
                "not parsed. Re-examine carefully and return corrected rows."
                "\n\n" + prompt
            )
            return await window_llm(hinted)

        txs = await extract_transactions(
            span, bank_config=bank_config, window_llm=hinted_llm,
            window=window, overlap=overlap,
        )
        txs = attach_bboxes(txs, span)
        recon = _compute_reconciliation(header.summary, txs)
    recon = recon.model_copy(update={"iterations": iteration})
    if recon.ok:
        return Statement(
            account=header.account, summary=header.summary,
            transactions=txs, reconciliation=recon, confidence=1.0,
        )
    return Statement.unvalidated(
        account=header.account, summary=header.summary,
        transactions=txs, reconciliation=recon, confidence=0.5,
    )
```

- [ ] **Step 4: Verify**

Run: `pytest tests/unit/test_extract_engine.py -v`
Expected: 8 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/extract_engine.py tests/unit/test_extract_engine.py
git commit -m "Add extract_statement with reconciliation retry loop"
```

### Task 5.6: Selective re-extract when running balance is available

**Files:**
- Modify: `bse/extract_engine.py`
- Modify: `tests/unit/test_extract_engine.py`

- [ ] **Step 1: Failing test**

Append to `tests/unit/test_extract_engine.py`:

```python
from bse.extract_engine import find_first_balance_break


def test_find_first_balance_break_returns_none_when_consistent():
    txs = [
        Transaction(date=date(2025, 1, 1), description="A",
                    deposit=Decimal("100"), withdrawal=None,
                    running_balance=Decimal("600")),
        Transaction(date=date(2025, 1, 2), description="B",
                    deposit=None, withdrawal=Decimal("40"),
                    running_balance=Decimal("560")),
    ]
    assert find_first_balance_break(txs, opening=Decimal("500")) is None


def test_find_first_balance_break_locates_break():
    txs = [
        Transaction(date=date(2025, 1, 1), description="A",
                    deposit=Decimal("100"), withdrawal=None,
                    running_balance=Decimal("600")),
        Transaction(date=date(2025, 1, 2), description="B",
                    deposit=Decimal("50"), withdrawal=None,
                    running_balance=Decimal("700")),  # should be 650
    ]
    idx = find_first_balance_break(txs, opening=Decimal("500"))
    assert idx == 1
```

- [ ] **Step 2: Run, expect failure**

Run: `pytest tests/unit/test_extract_engine.py::test_find_first_balance_break_returns_none_when_consistent -v`
Expected: FAIL.

- [ ] **Step 3: Implement helper**

Append to `bse/extract_engine.py`:

```python
def find_first_balance_break(
    txs: list[Transaction], opening: Decimal
) -> int | None:
    """Return the index of the first transaction whose running balance does
    not match the previous running balance plus/minus this row's amount."""
    if not txs or any(t.running_balance is None for t in txs):
        return None
    prev = opening
    for i, t in enumerate(txs):
        delta = (t.deposit or Decimal(0)) - (t.withdrawal or Decimal(0))
        expected = prev + delta
        if abs(t.running_balance - expected) > Decimal("0.01"):
            return i
        prev = t.running_balance
    return None
```

- [ ] **Step 4: Verify**

Run: `pytest tests/unit/test_extract_engine.py -v`
Expected: 10 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/extract_engine.py tests/unit/test_extract_engine.py
git commit -m "Add running-balance break locator for selective re-extract"
```

Note: Wiring `find_first_balance_break` into the retry path is a follow-up improvement we leave for the live-eval calibration phase (Task 9.3) — we want measurements first to know whether running balance is reliably populated by the model. The hook point in `extract_statement`'s retry block is the natural place.

---

## Phase 6 — Bank Config & Auto-Discovery (L4)

### Task 6.1: YAML loader

**Files:**
- Create: `bse/bank_config.py`
- Create: `configs/banks/ixonia.yaml`
- Create: `tests/unit/test_bank_config.py`

- [ ] **Step 1: Write Ixonia YAML**

Create `configs/banks/ixonia.yaml`:

```yaml
name: Ixonia Bank
aliases: ["Ixonia", "Ixonia Bank, WI"]
detection:
  required_tokens: ["Ixonia Bank"]
  account_format: "XXXXXX####"

period:
  date_format: "%m/%d/%Y"
  period_anchors:
    start: "Beginning Balance as of"
    end: "Ending Balance as of"

table:
  section_anchors:
    transactions: ["MISCELLANEOUS DEBITS & CREDITS"]
    checks: ["CHECKS PAID"]
    fees: ["SERVICE CHARGES"]
  columns:
    date: ["Date"]
    description: ["Description"]
    deposit: ["Deposits"]
    withdrawal: ["Withdrawals"]
    balance: ["Balance"]
  date_in_description: false

currency:
  default: USD
  symbol: "$"

quirks:
  trailing_total_line: false
```

- [ ] **Step 2: Write failing test**

Create `tests/unit/test_bank_config.py`:

```python
from pathlib import Path

from bse.bank_config import load_bank_configs


def test_load_bank_configs_returns_list(tmp_path: Path):
    cfg_dir = tmp_path / "banks"
    cfg_dir.mkdir()
    (cfg_dir / "demo.yaml").write_text("""
name: Demo Bank
aliases: []
detection:
  required_tokens: ["Demo"]
period:
  date_format: "%m/%d/%Y"
  period_anchors: {start: "Begin", end: "End"}
table:
  section_anchors: {transactions: ["T"]}
  columns:
    date: ["Date"]
    description: ["Description"]
    deposit: ["Dep"]
    withdrawal: ["Wd"]
    balance: []
  date_in_description: false
""")
    cfgs = load_bank_configs(cfg_dir)
    assert len(cfgs) == 1
    assert cfgs[0].name == "Demo Bank"


def test_load_real_ixonia_config():
    cfgs = load_bank_configs(Path("configs/banks"))
    names = [c.name for c in cfgs]
    assert "Ixonia Bank" in names
```

- [ ] **Step 3: Run, expect ImportError**

Run: `pytest tests/unit/test_bank_config.py -v`
Expected: FAIL.

- [ ] **Step 4: Implement `load_bank_configs`**

Create `bse/bank_config.py`:

```python
"""L4: Bank-specific config loading and auto-discovery."""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from pathlib import Path

import yaml

from bse.schemas import BankConfig, BankConfigCandidate, Page


def load_bank_configs(dir_path: Path) -> list[BankConfig]:
    if not dir_path.exists():
        return []
    out: list[BankConfig] = []
    for fp in sorted(dir_path.glob("*.yaml")):
        if fp.name.startswith("_"):
            continue
        data = yaml.safe_load(fp.read_text())
        out.append(BankConfig.model_validate(data))
    # Also pick up auto-discovered configs.
    auto = dir_path / "_autodiscovered"
    if auto.exists():
        for fp in sorted(auto.glob("*.yaml")):
            data = yaml.safe_load(fp.read_text())
            out.append(BankConfig.model_validate(data))
    return out
```

- [ ] **Step 5: Verify**

Run: `pytest tests/unit/test_bank_config.py -v`
Expected: 2 passed.

- [ ] **Step 6: Commit**

```bash
git add bse/bank_config.py configs/banks/ixonia.yaml tests/unit/test_bank_config.py
git commit -m "Add YAML bank-config loader + Ixonia seed config"
```

### Task 6.2: Token-based bank detection

**Files:**
- Modify: `bse/bank_config.py`
- Modify: `tests/unit/test_bank_config.py`

- [ ] **Step 1: Failing test**

Append to `tests/unit/test_bank_config.py`:

```python
from bse.bank_config import detect_bank
from bse.schemas import Page


def _page(text: str) -> Page:
    return Page(number=1, text=text, words=[], source="text_layer", confidence=1.0)


def test_detect_bank_matches_required_tokens():
    cfgs = load_bank_configs(Path("configs/banks"))
    p = _page("Ixonia Bank W1046 Marietta Ave.")
    assert detect_bank(p, cfgs).name == "Ixonia Bank"


def test_detect_bank_returns_none_when_no_match():
    cfgs = load_bank_configs(Path("configs/banks"))
    p = _page("Random Federal Credit Union Anytown")
    assert detect_bank(p, cfgs) is None
```

- [ ] **Step 2: Run, expect failure**

Run: `pytest tests/unit/test_bank_config.py -v`
Expected: FAIL — `ImportError`.

- [ ] **Step 3: Implement**

Append to `bse/bank_config.py`:

```python
def detect_bank(page: Page, configs: list[BankConfig]) -> BankConfig | None:
    text = page.text
    for cfg in configs:
        if all(tok in text for tok in cfg.detection.required_tokens):
            return cfg
    return None
```

- [ ] **Step 4: Verify**

Run: `pytest tests/unit/test_bank_config.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/bank_config.py tests/unit/test_bank_config.py
git commit -m "Add token-based bank detection"
```

### Task 6.3: Auto-discovery agent + YAML persistence

**Files:**
- Modify: `bse/bank_config.py`
- Modify: `tests/unit/test_bank_config.py`

- [ ] **Step 1: Failing test**

Append to `tests/unit/test_bank_config.py`:

```python
import pytest

from bse.bank_config import autodiscover_bank


@pytest.mark.asyncio
async def test_autodiscover_persists_candidate(tmp_path: Path):
    out_dir = tmp_path / "banks" / "_autodiscovered"

    async def fake_llm(pages):
        from bse.schemas import BankConfigCandidate
        return BankConfigCandidate(
            name="Acme Federal",
            aliases=["Acme"],
            period_anchors={"start": "Opening", "end": "Closing"},
            date_format="%Y-%m-%d",
            section_anchors={"transactions": ["TRANSACTIONS"]},
            columns={"date": ["Date"], "description": ["Memo"],
                     "deposit": ["Credit"], "withdrawal": ["Debit"], "balance": []},
            currency_symbol="$",
            confidence={"name": 0.95, "period_anchors": 0.9,
                        "section_anchors": 0.85, "columns": 0.8},
        )

    cfg = await autodiscover_bank([_page("...")], llm_call=fake_llm, out_dir=out_dir)
    assert cfg is not None
    assert cfg.name == "Acme Federal"
    assert (out_dir / "acme-federal.yaml").exists()


@pytest.mark.asyncio
async def test_autodiscover_returns_none_on_low_confidence(tmp_path: Path):
    out_dir = tmp_path / "banks" / "_autodiscovered"

    async def fake_llm(pages):
        from bse.schemas import BankConfigCandidate
        return BankConfigCandidate(
            name="Mystery Bank",
            period_anchors={"start": "?", "end": "?"},
            date_format="?",
            section_anchors={"transactions": []},
            columns={"date": [], "description": [], "deposit": [], "withdrawal": [], "balance": []},
            confidence={"name": 0.3},
        )
    cfg = await autodiscover_bank([_page("...")], llm_call=fake_llm, out_dir=out_dir)
    assert cfg is None
```

- [ ] **Step 2: Run, expect failure**

Run: `pytest tests/unit/test_bank_config.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `autodiscover_bank`**

Append to `bse/bank_config.py`:

```python
import re

AutoLLM = Callable[[list[Page]], Awaitable[BankConfigCandidate]]


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _candidate_to_config(c: BankConfigCandidate) -> BankConfig:
    return BankConfig.model_validate({
        "name": c.name,
        "aliases": c.aliases,
        "detection": {"required_tokens": [c.name] + c.aliases},
        "period": {
            "date_format": c.date_format,
            "period_anchors": c.period_anchors,
        },
        "table": {
            "section_anchors": c.section_anchors,
            "columns": c.columns,
            "date_in_description": False,
        },
        "currency": {"default": "USD", "symbol": c.currency_symbol},
        "auto_discovered": True,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    })


async def autodiscover_bank(
    pages: list[Page],
    *,
    llm_call: AutoLLM,
    out_dir: Path,
    min_confidence: float = 0.7,
) -> BankConfig | None:
    """Run the auto-discovery agent. On adequate confidence, persist a YAML
    config and return the loaded BankConfig. Otherwise return None."""
    try:
        candidate = await llm_call(pages[:2])
    except Exception:
        return None
    if not candidate.confidence:
        return None
    if min(candidate.confidence.values()) < min_confidence:
        return None
    cfg = _candidate_to_config(candidate)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{_slugify(cfg.name)}.yaml"
    target.write_text(yaml.safe_dump(cfg.model_dump(), sort_keys=False))
    return cfg
```

- [ ] **Step 4: Verify**

Run: `pytest tests/unit/test_bank_config.py -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/bank_config.py tests/unit/test_bank_config.py
git commit -m "Add auto-discovery agent that persists per-bank YAML"
```

---

## Phase 7 — Orchestrator (L5) and Public API (L6)

### Task 7.1: Orchestrator glue

**Files:**
- Create: `bse/orchestrator.py`
- Create: `tests/unit/test_orchestrator.py`

- [ ] **Step 1: Failing test**

Create `tests/unit/test_orchestrator.py`:

```python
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
```

- [ ] **Step 2: Run, expect ImportError**

Run: `pytest tests/unit/test_orchestrator.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement orchestrator**

Create `bse/orchestrator.py`:

```python
"""L5: Orchestrator. Glues L1–L4 and produces ExtractionResult."""
from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from bse.bank_config import autodiscover_bank, detect_bank, load_bank_configs
from bse.ingest import ingest_document
from bse.schemas import (
    BankConfig, Document, ExtractionResult, Page, Statement, StatementSpan,
)
from bse.segment import segment_bundle

ExtractFn = Callable[[StatementSpan], Awaitable[Statement]]


@dataclass
class StatementExtractionAgent:
    extract_fn: ExtractFn
    cache_dir: Path | None = None
    bank_config_dir: Path = Path("configs/banks")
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
        return cls(extract_fn=afn, cache_dir=None, bank_config_dir=Path("configs/banks"))

    async def run(self, pdf_path: Path | str, txt_path: Path | str | None = None
                  ) -> ExtractionResult:
        pdf_path = Path(pdf_path)
        started = time.monotonic()
        doc = ingest_document(pdf_path, cache_dir=self.cache_dir)
        configs = load_bank_configs(self.bank_config_dir)
        bank_cfg = detect_bank(doc.pages[0], configs) if doc.pages else None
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
```

- [ ] **Step 4: Verify**

Run: `pytest tests/unit/test_orchestrator.py -v`
Expected: 1 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/orchestrator.py tests/unit/test_orchestrator.py
git commit -m "Add StatementExtractionAgent orchestrator (L5)"
```

### Task 7.2: Public `extract()` with hybrid return type

**Files:**
- Modify: `bse/__init__.py`
- Modify: `tests/unit/test_orchestrator.py`

- [ ] **Step 1: Failing tests**

Append to `tests/unit/test_orchestrator.py`:

```python
def test_extract_returns_dict_for_single_statement(text_pdf_path: Path, monkeypatch):
    from bse import extract
    monkeypatch.setattr("bse.orchestrator.StatementExtractionAgent",
                        type("S", (), {
                            "__init__": lambda self, **kw: None,
                            "run": lambda self, p, t=None: (_ for _ in ()).throw(NotImplementedError()),
                            "for_test": classmethod(lambda cls, per_statement: StatementExtractionAgent.for_test(per_statement=per_statement)),
                        }))
    # The above stub is awkward; the real check is structural. Use the real
    # agent with a stub fn:
    monkeypatch.setattr("bse.__init__._make_agent",
                        lambda: StatementExtractionAgent.for_test(per_statement=_stub_extract))
    out = extract(text_pdf_path)
    assert isinstance(out, dict)
    assert "account" in out
```

(Note: this test exercises the wiring; the next step adds an injectable factory hook.)

- [ ] **Step 2: Run, expect failure**

Run: `pytest tests/unit/test_orchestrator.py::test_extract_returns_dict_for_single_statement -v`
Expected: FAIL.

- [ ] **Step 3: Implement `extract` with injectable factory**

Replace `bse/__init__.py`:

```python
"""Bank Statement Extraction Agent — public API."""
from __future__ import annotations

import asyncio
from pathlib import Path

from bse.orchestrator import StatementExtractionAgent

__version__ = "0.1.0"


def _make_agent() -> StatementExtractionAgent:
    """Construct the default agent (override in tests via monkeypatch).

    Live wiring (LLM-backed callbacks) is added in Phase 8 once the LLM
    callbacks are ready. For now this returns a stub-only agent that requires
    an injected extract_fn.
    """
    raise RuntimeError(
        "Default agent factory is not wired yet. "
        "Inject one in tests via monkeypatch('bse._make_agent')."
    )


def extract(pdf_path: str | Path, txt_path: str | Path | None = None
            ) -> dict | list[dict]:
    """Entry point: return a single dict for a single-statement PDF or a
    list of dicts for a bundle."""
    agent = _make_agent()
    result = asyncio.run(agent.run(pdf_path, txt_path))
    dicts = [s.model_dump(mode="json") for s in result.statements]
    return dicts if result.bundle else dicts[0]


__all__ = ["extract", "__version__"]
```

- [ ] **Step 4: Verify the new test passes**

Run: `pytest tests/unit/test_orchestrator.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/__init__.py tests/unit/test_orchestrator.py
git commit -m "Add hybrid-typed public extract() entry point"
```

### Task 7.3: Wire live LLM-backed agent factory

**Files:**
- Modify: `bse/__init__.py`
- Modify: `bse/orchestrator.py`

- [ ] **Step 1: Add live factory `make_live_agent()`**

Append to `bse/orchestrator.py`:

```python
def make_live_agent(cache_dir: Path | None = None) -> StatementExtractionAgent:
    """Build the production agent backed by Z.ai LLM client."""
    from bse.extract_engine import extract_statement
    from bse.llm import LLMClient, chat_structured, ocr_page_via_api, vision_page_via_api
    from bse.schemas import (
        Account, BankConfigCandidate, SegmentationResult, Summary, Transaction,
    )

    client = LLMClient.from_env()

    async def header_llm(prompt: str) -> tuple[Account, Summary]:
        from pydantic import BaseModel

        class _H(BaseModel):
            account: Account
            summary: Summary

        h, _ = await chat_structured(
            client, response_model=_H,
            messages=[{"role": "user", "content": prompt}],
        )
        return h.account, h.summary

    async def window_llm(prompt: str) -> list[Transaction]:
        from pydantic import BaseModel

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
            "currency symbol. Provide a per-field confidence score (0–1).\n\n"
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
```

- [ ] **Step 2: Wire `_make_agent`**

Replace `_make_agent` in `bse/__init__.py`:

```python
def _make_agent() -> StatementExtractionAgent:
    from bse.orchestrator import make_live_agent
    return make_live_agent(cache_dir=Path(".cache/ir"))
```

- [ ] **Step 3: Sanity-import**

Run: `python -c "import bse; print(bse.__version__)"`
Expected: `0.1.0`, no errors.

- [ ] **Step 4: Commit**

```bash
git add bse/__init__.py bse/orchestrator.py
git commit -m "Wire live LLM-backed agent factory"
```

---

## Phase 8 — CLI

### Task 8.1: `python -m bse extract` and `eval`

**Files:**
- Modify: `bse/cli.py`
- Create: `bse/__main__.py`
- Create: `tests/unit/test_cli.py`

- [ ] **Step 1: Add `__main__.py`**

Create `bse/__main__.py`:

```python
from bse.cli import main
raise SystemExit(main())
```

- [ ] **Step 2: Failing test**

Create `tests/unit/test_cli.py`:

```python
from bse.cli import parse_args


def test_parse_extract_args():
    ns = parse_args(["extract", "foo.pdf"])
    assert ns.cmd == "extract"
    assert ns.pdf == "foo.pdf"
    assert ns.txt is None


def test_parse_extract_with_txt():
    ns = parse_args(["extract", "foo.pdf", "--txt", "bar.txt"])
    assert ns.txt == "bar.txt"


def test_parse_eval_args():
    ns = parse_args(["eval", "data/etalon.yaml"])
    assert ns.cmd == "eval"
    assert ns.etalon == "data/etalon.yaml"
```

- [ ] **Step 3: Run, expect failure**

Run: `pytest tests/unit/test_cli.py -v`
Expected: FAIL — `cannot import name 'parse_args'`.

- [ ] **Step 4: Implement CLI**

Replace `bse/cli.py`:

```python
"""CLI: python -m bse <cmd> ..."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="bse")
    sub = parser.add_subparsers(dest="cmd", required=True)

    ex = sub.add_parser("extract", help="Extract structured data from a PDF.")
    ex.add_argument("pdf", help="Path to PDF.")
    ex.add_argument("--txt", default=None, help="Optional path to OCR text.")

    ev = sub.add_parser("eval", help="Run evaluation against an etalon YAML.")
    ev.add_argument("etalon", help="Path to etalon YAML.")

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(argv if argv is not None else sys.argv[1:])
    if ns.cmd == "extract":
        from bse import extract
        out = extract(ns.pdf, ns.txt)
        print(json.dumps(out, indent=2, default=str))
        return 0
    if ns.cmd == "eval":
        from bse.eval import run_eval
        report = run_eval(Path(ns.etalon))
        print(json.dumps(report, indent=2, default=str))
        return 0
    return 1
```

- [ ] **Step 5: Verify**

Run: `pytest tests/unit/test_cli.py -v`
Expected: 3 passed.

- [ ] **Step 6: Commit**

```bash
git add bse/cli.py bse/__main__.py tests/unit/test_cli.py
git commit -m "Add CLI with extract and eval subcommands"
```

---

## Phase 9 — Evaluation Harness

### Task 9.1: Per-row metric functions

**Files:**
- Create: `bse/eval.py`
- Create: `tests/unit/test_eval.py`

- [ ] **Step 1: Failing tests**

Create `tests/unit/test_eval.py`:

```python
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
```

- [ ] **Step 2: Run, expect ImportError**

Run: `pytest tests/unit/test_eval.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement metric helpers**

Create `bse/eval.py`:

```python
"""Evaluation harness."""
from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import yaml

from bse.schemas import Statement, Summary


_TOL = Decimal("0.01")


def compare_summary(predicted: Summary, ground: dict) -> list[dict]:
    """Field-by-field comparison. ground may omit fields (e.g. beginning_balance)."""
    fields = [
        "beginning_balance", "ending_balance",
        "deposits_total", "deposits_count",
        "withdrawals_total", "withdrawals_count",
    ]
    out: list[dict] = []
    for f in fields:
        if f not in ground:
            out.append({"field": f, "match": None, "predicted": getattr(predicted, f),
                        "ground": None})
            continue
        p = getattr(predicted, f)
        g = ground[f]
        if isinstance(p, Decimal):
            match = abs(p - Decimal(str(g))) <= _TOL
        else:
            match = int(p) == int(g)
        out.append({"field": f, "match": match, "predicted": p, "ground": g})
    return out


def summary_match_score(diff: list[dict]) -> float:
    scored = [d for d in diff if d["match"] is not None]
    if not scored:
        return 0.0
    return sum(1 for d in scored if d["match"]) / len(scored)
```

- [ ] **Step 4: Verify**

Run: `pytest tests/unit/test_eval.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/eval.py tests/unit/test_eval.py
git commit -m "Add summary comparison and per-field match score"
```

### Task 9.2: Top-level `run_eval`

**Files:**
- Modify: `bse/eval.py`
- Modify: `tests/unit/test_eval.py`

- [ ] **Step 1: Failing test**

Append to `tests/unit/test_eval.py`:

```python
def test_run_eval_against_fixture_yaml(tmp_path: Path, monkeypatch):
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
    from bse.eval import run_eval
    report = run_eval(etalon)
    assert report["aggregate"]["balance_pass_rate"] == 1.0
    assert report["aggregate"]["summary_match_score"] == 1.0
```

- [ ] **Step 2: Run, expect failure**

Run: `pytest tests/unit/test_eval.py::test_run_eval_against_fixture_yaml -v`
Expected: FAIL.

- [ ] **Step 3: Implement `run_eval`**

Append to `bse/eval.py`:

```python
def _extract_fn(pdf_path: str) -> dict | list[dict]:
    """Indirection point so tests can stub extraction without invoking LLMs."""
    from bse import extract
    return extract(pdf_path)


def _find_target(extracted, account_last4: str, period_start: str) -> dict | None:
    if isinstance(extracted, dict):
        candidates = [extracted]
    else:
        candidates = extracted
    for s in candidates:
        if (str(s["account"].get("account_last4")) == account_last4
                and str(s["account"]["period"]["start"]) == period_start):
            return s
    return None


def run_eval(etalon_path: Path) -> dict:
    rows = yaml.safe_load(etalon_path.read_text())
    by_pdf: dict[str, list[dict]] = {}
    for r in rows:
        by_pdf.setdefault(r["pdf"], []).append(r)

    statement_reports: list[dict] = []
    for pdf, entries in by_pdf.items():
        extracted = _extract_fn(pdf)
        for entry in entries:
            target = _find_target(
                extracted,
                account_last4=str(entry["account_last4"]),
                period_start=str(entry["period_start"]),
            )
            statement_reports.append(_score_one(entry, target))

    # Aggregate.
    total = len(statement_reports)
    balance_ok = sum(1 for r in statement_reports if r["balance_pass"])
    field_diffs = [d for r in statement_reports for d in r["summary_diff"]
                   if d["match"] is not None]
    summary_score = (sum(1 for d in field_diffs if d["match"]) / len(field_diffs)
                     if field_diffs else 0.0)
    return {
        "statements": statement_reports,
        "aggregate": {
            "balance_pass_rate": balance_ok / total if total else 0.0,
            "summary_match_score": summary_score,
            "n_statements": total,
        },
    }


def _score_one(entry: dict, target: dict | None) -> dict:
    if target is None:
        return {
            "statement_id": entry["statement_id"],
            "found": False,
            "balance_pass": False,
            "summary_diff": [],
        }
    summary_diff: list[dict] = []
    # Convert target['summary'] floats back to Decimals via Summary parsing:
    pred_summary = Summary.model_validate(target["summary"])
    summary_diff = compare_summary(pred_summary, entry["summary"])
    balance_pass = target["reconciliation"]["ok"]
    return {
        "statement_id": entry["statement_id"],
        "found": True,
        "balance_pass": balance_pass,
        "summary_diff": summary_diff,
    }
```

- [ ] **Step 4: Verify**

Run: `pytest tests/unit/test_eval.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/eval.py tests/unit/test_eval.py
git commit -m "Add run_eval producing per-statement diff and aggregate metrics"
```

### Task 9.3: First live calibration run on Ixonia etalon

**Note:** This task makes real Z.ai API calls and assumes `ZAI_API_KEY` is set in your environment. Expect cost on the order of $0.10–$0.30.

**Files:**
- Modify: `notes.txt`

- [ ] **Step 1: Run the harness**

Run:
```bash
export ZAI_API_KEY=...   # user supplies
python -m bse eval data/ixonia_etalon.yaml | tee eval_reports/$(date +%Y%m%d_%H%M%S).json
```

- [ ] **Step 2: Inspect `aggregate`**

Read the printed JSON. Record the actual `balance_pass_rate` and `summary_match_score`.

- [ ] **Step 3: Decide remediation**

For statements where reconciliation failed:
- Inspect `summary_diff` — was the header summary wrong, or were transactions miscounted?
- If header summary wrong: tune the header prompt in `bse/extract_engine.py::_build_header_prompt`.
- If transaction counts wrong: inspect window outputs (the `.cache/runs/<md5>.jsonl` once Phase 10 lands; for now drop a `print` in `extract_transactions` to dump batches).
- If reading-order entropy classifies real text-layer pages as OCR-needed: revisit threshold in `bse/ingest.py::_text_layer_is_good`.

- [ ] **Step 4: Update notes**

Append to `notes.txt` the raw metrics, observed failure modes, and the changes you made. Re-run until you're satisfied.

- [ ] **Step 5: Commit calibration**

```bash
git add bse/ notes.txt
git commit -m "Calibrate header prompt and entropy threshold on live Ixonia run"
```

---

## Phase 10 — Logging trace and Streamlit UI

### Task 10.1: structlog wiring into `.cache/runs/`

**Files:**
- Modify: `bse/orchestrator.py`
- Create: `bse/logging_setup.py`
- Modify: `tests/unit/test_orchestrator.py`

- [ ] **Step 1: Failing test**

Append to `tests/unit/test_orchestrator.py`:

```python
@pytest.mark.asyncio
async def test_orchestrator_emits_trace_events(text_pdf_path: Path, tmp_path: Path):
    runs_dir = tmp_path / "runs"
    agent = StatementExtractionAgent.for_test(per_statement=_stub_extract)
    agent.runs_dir = runs_dir
    result = await agent.run(text_pdf_path)
    trace_file = runs_dir / f"{result.document_md5}.jsonl"
    assert trace_file.exists()
    events = [json.loads(line) for line in trace_file.read_text().splitlines() if line]
    event_names = {e["event"] for e in events}
    assert {"ingest_done", "segment_done", "extract_done"} <= event_names
```

- [ ] **Step 2: Run, expect failure**

Run: `pytest tests/unit/test_orchestrator.py::test_orchestrator_emits_trace_events -v`
Expected: FAIL.

- [ ] **Step 3: Implement logging**

Create `bse/logging_setup.py`:

```python
"""Structlog setup for per-run traces."""
from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import structlog


def make_run_logger(runs_dir: Path, md5: str) -> structlog.stdlib.BoundLogger:
    runs_dir.mkdir(parents=True, exist_ok=True)
    target = runs_dir / f"{md5}.jsonl"

    def _writer(_logger, _name, event_dict):
        with target.open("a") as f:
            f.write(json.dumps(event_dict, default=str) + "\n")
        return event_dict

    structlog.configure(
        processors=[
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.add_log_level,
            _writer,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.PrintLoggerFactory(file=open("/dev/null", "w")),
    )
    return structlog.get_logger().bind(md5=md5)
```

Modify `bse/orchestrator.py`: add `runs_dir` field, log around each pipeline step.

```python
# in StatementExtractionAgent: add
    runs_dir: Path = Path(".cache/runs")

# in run(): wrap pipeline calls with logging
    from bse.logging_setup import make_run_logger
    log = make_run_logger(self.runs_dir, doc.md5)
    log.info("ingest_done", pages=len(doc.pages))
    # ... segment ...
    log.info("segment_done", spans=len(spans))
    # ... extract ...
    log.info("extract_done", statements=len(statements))
```

- [ ] **Step 4: Verify**

Run: `pytest tests/unit/test_orchestrator.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add bse/logging_setup.py bse/orchestrator.py tests/unit/test_orchestrator.py
git commit -m "Emit structured trace events to .cache/runs/<md5>.jsonl"
```

### Task 10.2: Streamlit app — minimal layout

**Files:**
- Create: `app.py`

- [ ] **Step 1: Write Streamlit MVP**

Create `app.py`:

```python
"""Streamlit demo for the bank-statement extraction agent."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from bse import extract
from bse.eval import run_eval


st.set_page_config(page_title="Bank Statement Extractor", layout="wide")
st.title("Bank Statement Extractor")

uploaded = st.file_uploader("Drop a PDF", type=["pdf"])

if uploaded is not None:
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(uploaded.read())
        pdf_path = Path(tmp.name)

    if st.button("Run extraction"):
        with st.spinner("Extracting..."):
            result = extract(pdf_path)
        statements = result if isinstance(result, list) else [result]

        for i, stmt in enumerate(statements, 1):
            with st.expander(
                f"Statement {i}: account {stmt['account']['account_last4']} — "
                f"{stmt['account']['period']['start']} → {stmt['account']['period']['end']}",
                expanded=True,
            ):
                col_a, col_b = st.columns([1, 1])
                with col_a:
                    recon = stmt["reconciliation"]
                    badge = "✓ Balanced" if recon["ok"] else f"✗ Off by {recon['delta']}"
                    st.metric("Reconciliation", badge)
                with col_b:
                    st.metric("Transactions", len(stmt["transactions"]))

                tab_json, tab_tx = st.tabs(["JSON", "Transactions"])
                with tab_json:
                    st.code(json.dumps(stmt, indent=2, default=str), language="json")
                with tab_tx:
                    df = pd.DataFrame(stmt["transactions"])
                    st.dataframe(df, use_container_width=True)

st.divider()
st.subheader("Evaluation")
etalon_path = st.text_input("Etalon YAML path", "data/ixonia_etalon.yaml")
if st.button("Run eval"):
    report = run_eval(Path(etalon_path))
    st.metric("Balance pass rate", f"{report['aggregate']['balance_pass_rate']:.0%}")
    st.metric("Summary match", f"{report['aggregate']['summary_match_score']:.0%}")
    st.dataframe(pd.DataFrame(report["statements"]))
```

- [ ] **Step 2: Sanity-launch the app**

Run: `streamlit run app.py`
Expected: the UI loads on `http://localhost:8501`. Confirm the upload widget appears and Run Eval works against the etalon.

- [ ] **Step 3: Commit**

```bash
git add app.py
git commit -m "Add Streamlit demo with reconciliation badge and eval table"
```

### Task 10.3: PDF preview with bbox highlights

**Files:**
- Modify: `app.py`

- [ ] **Step 1: Add the PDF preview tab**

Modify the per-statement block in `app.py`. After computing `df = pd.DataFrame(stmt["transactions"])`, add:

```python
# Inside the per-statement expander, replace the two-column layout with:
left, right = st.columns([1, 1])
with left:
    from streamlit_pdf_viewer import pdf_viewer
    bboxes = [t["source_bbox"] for t in stmt["transactions"] if t.get("source_bbox")]
    annotations = [
        {"page": b["page"], "x": b["x"], "y": b["y"],
         "width": b["w"], "height": b["h"], "color": "red"}
        for b in bboxes
    ]
    pdf_viewer(input=str(pdf_path), annotations=annotations, height=800)
with right:
    recon = stmt["reconciliation"]
    badge = "✓ Balanced" if recon["ok"] else f"✗ Off by {recon['delta']}"
    st.metric("Reconciliation", badge)
    st.metric("Transactions", len(stmt["transactions"]))
    tab_json, tab_tx, tab_trace = st.tabs(["JSON", "Transactions", "Trace"])
    with tab_json:
        st.code(json.dumps(stmt, indent=2, default=str), language="json")
    with tab_tx:
        st.dataframe(df, use_container_width=True)
    with tab_trace:
        runs_dir = Path(".cache/runs")
        if uploaded:
            trace_file = runs_dir / f"{result['document_md5'] if isinstance(result, dict) else result[0]['document_md5']}.jsonl"
            if trace_file.exists():
                for line in trace_file.read_text().splitlines():
                    if line.strip():
                        st.code(line, language="json")
            else:
                st.info("No trace file yet.")
```

- [ ] **Step 2: Sanity-launch**

Run: `streamlit run app.py`
Expected: Uploading the Ixonia PDF shows the PDF with red boxes over transaction rows on the right side panel.

- [ ] **Step 3: Commit**

```bash
git add app.py
git commit -m "Add side-by-side PDF preview with transaction bbox highlights"
```

### Task 10.4: Reprocess-row button

**Files:**
- Modify: `app.py`
- Modify: `bse/extract_engine.py`

- [ ] **Step 1: Add a helper for single-row vision re-extract**

Append to `bse/extract_engine.py`:

```python
async def reprocess_transaction(
    pdf_path: Path,
    bbox: dict,
    *,
    llm,  # LLMClient
) -> Transaction:
    """Re-extract a single transaction by cropping its bbox and asking the
    vision LLM for a structured Transaction."""
    import base64

    import pymupdf

    doc = pymupdf.open(str(pdf_path))
    try:
        page = doc[bbox["page"] - 1]
        # Add a small margin so the row's full width is captured.
        rect = pymupdf.Rect(
            bbox["x"] - 5, bbox["y"] - 5,
            bbox["x"] + bbox["w"] + 5, bbox["y"] + bbox["h"] + 5,
        )
        pix = page.get_pixmap(dpi=200, clip=rect)
        png = pix.tobytes("png")
    finally:
        doc.close()
    data_url = f"data:image/png;base64,{base64.b64encode(png).decode()}"

    raw = llm._raw()
    resp = await raw.chat.completions.create(
        model=llm.vision_model,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text",
                 "text": "Return a single transaction row as JSON: "
                         "{date, description, deposit, withdrawal, running_balance}."},
            ],
        }],
    )
    text = resp.choices[0].message.content or "{}"
    import json
    return Transaction.model_validate_json(text.strip("`json\n "))
```

- [ ] **Step 2: Wire the button in Streamlit**

Inside the per-statement Transactions tab, replace `st.dataframe(df, ...)` with `st.data_editor(...)` and add a per-row button:

```python
with tab_tx:
    edited = st.data_editor(df, use_container_width=True, key=f"tx_{i}")
    for j, tx in enumerate(stmt["transactions"]):
        if not tx.get("source_bbox"):
            continue
        if st.button(f"Re-extract row {j+1}", key=f"reproc_{i}_{j}"):
            import asyncio
            from bse.extract_engine import reprocess_transaction
            from bse.llm import LLMClient
            new_tx = asyncio.run(reprocess_transaction(
                pdf_path, tx["source_bbox"], llm=LLMClient.from_env(),
            ))
            stmt["transactions"][j] = new_tx.model_dump(mode="json")
            st.experimental_rerun()
```

- [ ] **Step 3: Sanity-launch**

Run: `streamlit run app.py`
Expected: Re-extract buttons appear; clicking one replaces the row JSON and refreshes the dataframe.

- [ ] **Step 4: Commit**

```bash
git add bse/extract_engine.py app.py
git commit -m "Add per-row reprocess via vision LLM and editable transactions table"
```

---

## Phase 11 — Generalization checkpoint

### Task 11.1: Acquire an unseen statement from another bank

**Files:**
- Create: `data/<bank>_etalon.yaml`
- Create: `data/<bank>_sample.pdf` (local only)

- [ ] **Step 1: Download a sample bank statement from a different bank**

Suggested sources (US public sample documents): Chase, Bank of America, Wells Fargo, or any community bank that publishes a fillable sample. Save as `data/<bank>_sample.pdf`.

- [ ] **Step 2: Build a minimal etalon for it**

Manually read the cover page and create `data/<bank>_etalon.yaml` with at least one entry containing `period_start`, `period_end`, `account_last4` (the printed value), and the `summary` totals visible on the statement. Format identical to `data/ixonia_etalon.yaml`.

- [ ] **Step 3: Run extraction without any code changes**

Run:
```bash
python -m bse extract data/<bank>_sample.pdf > /tmp/unseen.json
python -m bse eval data/<bank>_etalon.yaml
```
Expected: reconciliation passes (or fails with an explainable delta), summary fields match within tolerance.

- [ ] **Step 4: Inspect auto-discovery output**

Check `configs/banks/_autodiscovered/`. A new YAML should appear if the bank wasn't recognized by token match. Inspect for sanity.

- [ ] **Step 5: Record results in `notes.txt`**

Append: the bank used, accuracy on its etalon row, and observations on auto-discovery output quality.

- [ ] **Step 6: Commit notes and etalon (not the PDF)**

```bash
git add notes.txt data/<bank>_etalon.yaml
git commit -m "Add unseen-bank etalon and generalization checkpoint notes"
```

---

## Phase 12 — Integration test, README, polish

### Task 12.1: End-to-end synthetic integration test

**Files:**
- Create: `tests/integration/test_synthetic_e2e.py`

- [ ] **Step 1: Implement the test**

Create `tests/integration/test_synthetic_e2e.py`:

```python
"""End-to-end test on a reportlab-generated synthetic PDF with stub LLM."""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from reportlab.pdfgen import canvas

from bse.extract_engine import extract_statement
from bse.ingest import ingest_document
from bse.schemas import Account, Period, Summary, Transaction
from bse.segment import segment_bundle


@pytest.fixture()
def synthetic_pdf(tmp_path: Path) -> Path:
    p = tmp_path / "synth.pdf"
    c = canvas.Canvas(str(p))
    c.setFont("Helvetica", 12)
    c.drawString(72, 740, "Demo Bank")
    c.drawString(72, 720, "Beginning Balance as of 01/01/2025 500.00")
    c.drawString(72, 700, "MISCELLANEOUS DEBITS & CREDITS")
    c.drawString(72, 680, "Date Description Deposits Withdrawals Balance")
    c.drawString(72, 660, "Jan 01 PAY 100.00 600.00")
    c.drawString(72, 640, "Jan 02 FEE 40.00 560.00")
    c.drawString(72, 620, "Ending Balance as of 01/31/2025 560.00")
    c.showPage()
    c.save()
    return p


@pytest.mark.asyncio
async def test_synthetic_e2e_reconciles(synthetic_pdf: Path):
    doc = ingest_document(synthetic_pdf)
    spans = await segment_bundle(doc, llm_fallback=None)
    assert len(spans) == 1

    async def header_llm(prompt):
        return Account(
            bank="Demo Bank", account_last4="0001",
            period=Period(start=date(2025, 1, 1), end=date(2025, 1, 31)),
        ), Summary(
            beginning_balance=Decimal("500"), ending_balance=Decimal("560"),
            deposits_total=Decimal("100"), deposits_count=1,
            withdrawals_total=Decimal("40"), withdrawals_count=1,
        )

    async def window_llm(prompt):
        return [
            Transaction(date=date(2025, 1, 1), description="PAY",
                        deposit=Decimal("100"), withdrawal=None),
            Transaction(date=date(2025, 1, 2), description="FEE",
                        deposit=None, withdrawal=Decimal("40")),
        ]

    stmt = await extract_statement(
        spans[0], bank_config=None, header_llm=header_llm, window_llm=window_llm,
    )
    assert stmt.reconciliation.ok is True
    assert len(stmt.transactions) == 2
```

- [ ] **Step 2: Run**

Run: `pytest tests/integration/ -v`
Expected: 1 passed.

- [ ] **Step 3: Commit**

```bash
git add tests/integration/test_synthetic_e2e.py
git commit -m "Add reportlab-based synthetic end-to-end integration test"
```

### Task 12.2: README

**Files:**
- Create: `README.md`

- [ ] **Step 1: Write README**

Create `README.md`:

```markdown
# Bank Statement Extraction Agent

Implementation of dobs.ai test task "Option 4: Bank Statement Extraction Agent".

`extract(pdf_path, txt_path=None)` returns a single `dict` for a one-statement PDF
or a `list[dict]` for a bundle. Each result is validated through a reconciliation
invariant (`beginning + Σdeposits − Σwithdrawals = ending`). Failures are surfaced,
never hidden.

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
export ZAI_API_KEY=...        # Z.ai API key
python -m bse extract data/Binder2_Redacted.pdf > out.json
python -m bse eval data/ixonia_etalon.yaml
streamlit run app.py
```

## Architecture

7 layers:

1. **Ingest (L1)** — PyMuPDF text-layer first; fall back to GLM-OCR via Z.ai; last resort GLM-4.6V vision.
2. **Segment (L2)** — anchor-based bundle splitter (`Beginning Balance`, `Page 1 of N`, account_last4); LLM fallback for unknown layouts.
3. **Extract (L3)** — header extraction + SLIDE map-reduce on the transactions table (window 30, overlap 4, sticky header) + reconciliation retry loop.
4. **Bank config (L4)** — YAML hints per bank + auto-discovery agent for unknown banks (writes a candidate YAML).
5. **Orchestrator (L5)** — glues L1–L4, async pipeline per statement.
6. **Public API (L6)** — hybrid `dict | list[dict]` return type.
7. **Streamlit demo (L7)** — drag-drop, reconciliation badge, side-by-side PDF preview with bbox highlights, eval table, agent trace, per-row reprocess.

See `docs/superpowers/specs/2026-05-15-bank-statement-extraction-design.md` for the
full design and `docs/superpowers/plans/2026-05-15-bank-statement-extraction-plan.md`
for the implementation plan.

## Self-reported accuracy (N=10 Ixonia etalon)

Run `python -m bse eval data/ixonia_etalon.yaml` after configuring `ZAI_API_KEY`.
Latest measurement is recorded in `notes.txt`.

## Known weaknesses

- Z.ai cloud API has no strict JSON schema; we rely on tool-calling + Pydantic
  validation + Instructor retry. Occasional `object` parameter mishaps are
  documented in the spec's risk table.
- N=10 etalon is small; metrics are noisy. The harness scales to any
  `data/<bank>_etalon.yaml`.
- Reconciliation failures are surfaced, not blocked. Human review may be needed
  on adversarial layouts.

## Repository

```
bse/             package source
configs/banks/   per-bank YAML hints (incl. auto-discovered)
data/            sample PDFs and etalon ground truth (ignored from git for size)
docs/            specs and plans
tests/           unit / integration / etalon (live)
```
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "Add README with quick start, architecture, and known weaknesses"
```

### Task 12.3: Final pass — pytest + ruff + manual eval

- [ ] **Step 1: Run the full unit and integration suite**

Run: `pytest tests/unit tests/integration -v`
Expected: all green.

- [ ] **Step 2: Lint**

Run: `ruff check bse/ tests/ app.py`
Expected: 0 errors. Fix anything ruff complains about, commit fixes as `chore: ruff cleanup`.

- [ ] **Step 3: Final live eval**

Run: `python -m bse eval data/ixonia_etalon.yaml`
Verify against the targets in your latest `notes.txt` calibration row.

- [ ] **Step 4: Commit any final adjustments**

```bash
git add -A
git commit -m "Final polish before demo"
```

---

## Self-review checklist

- [ ] Every section in the spec maps to at least one task (Phase 1: schemas; Phase 2: L1; Phase 4: L2; Phase 5: L3; Phase 6: L4; Phase 7: L5/L6; Phase 8: CLI; Phase 9: eval; Phase 10: Streamlit/UI/logging; Phase 11: generalization; Phase 12: integration test/README).
- [ ] No "TBD" / "TODO" / "implement appropriate error handling" placeholders remain.
- [ ] Method and property names referenced in later tasks match the earlier definitions (`extract_statement`, `extract_transactions`, `extract_header`, `attach_bboxes`, `slide_windows`, `find_first_balance_break`, `compare_summary`, `run_eval`).
- [ ] Each step has either a code block (when it's a code change) or an exact command (when it's a verification).
- [ ] The plan creates working software incrementally: after Phase 5 the engine works with stubbed LLMs; after Phase 7 `extract()` runs against a live agent; after Phase 9 the eval harness produces a printable accuracy report; Phase 10–12 layer UX, generalization, and polish on top.

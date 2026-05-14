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

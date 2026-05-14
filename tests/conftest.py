"""Shared test fixtures."""
from __future__ import annotations

from pathlib import Path

import pytest
from reportlab.pdfgen import canvas


@pytest.fixture()
def text_pdf_path(tmp_path: Path) -> Path:
    """A 2-page PDF with selectable text — exercises the text-layer path.

    Each page extracts ~36 words (well above the 30-word threshold in
    bse.ingest._text_layer_is_good) so the cascade keeps text_layer.
    """
    p = tmp_path / "text.pdf"
    c = canvas.Canvas(str(p))
    c.setFont("Helvetica", 12)
    # Page 1 — enough words to pass the >=30 threshold
    c.drawString(72, 720, "Beginning Balance as of 04/01/2025")
    c.drawString(72, 700, "Apr 01 PAYMENT 1809.28")
    c.drawString(72, 680, "Apr 02 DEPOSIT 7075.60")
    c.drawString(72, 660, "Apr 03 CHECK 100.00")
    c.drawString(72, 640, "Apr 04 TRANSFER 500.00")
    c.drawString(72, 620, "Apr 05 ATM WITHDRAWAL 200.00")
    c.drawString(72, 600, "Apr 06 DIRECT DEPOSIT 3000.00")
    c.drawString(72, 580, "Apr 07 ONLINE PAYMENT 150.00")
    c.showPage()
    # Page 2 — enough words to pass the >=30 threshold
    c.drawString(72, 720, "Ending Balance as of 04/30/2025")
    c.drawString(72, 700, "Apr 30 FEE 12.50")
    c.drawString(72, 680, "Apr 28 CHECK 250.00")
    c.drawString(72, 660, "Apr 27 TRANSFER OUT 800.00")
    c.drawString(72, 640, "Apr 26 DIRECT DEPOSIT 3000.00")
    c.drawString(72, 620, "Apr 25 ATM WITHDRAWAL 100.00")
    c.drawString(72, 600, "Apr 24 ONLINE PAYMENT 75.00")
    c.drawString(72, 580, "Apr 23 PURCHASE 45.00")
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

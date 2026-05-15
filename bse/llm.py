"""LLM client abstraction.

Wraps the OpenAI SDK pointed at the Z.ai OpenAI-compatible endpoint and
adapts it through Instructor for structured outputs. One shared client is
constructed by the orchestrator and passed to L2/L3/L4 helpers.
"""
from __future__ import annotations

import base64
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

import instructor
import pymupdf
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel

from bse.schemas import WordBBox

T = TypeVar("T", bound=BaseModel)


@dataclass
class LLMClient:
    api_key: str
    base_url: str
    text_model: str = "glm-4.6"
    vision_model: str = "glm-4.6v"
    ocr_model: str = "glm-ocr"
    # Escape hatch for tests: inject a fake Instructor client without going
    # through the real network factory. Production code leaves this None and
    # lets `chat_structured` call `structured()` lazily.
    _instructor: instructor.AsyncInstructor | None = field(default=None, repr=False)

    @classmethod
    def from_env(cls) -> "LLMClient":
        # Pull .env from CWD or any parent dir; existing process env wins.
        load_dotenv(override=False)
        api_key = os.environ.get("ZAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ZAI_API_KEY environment variable is required. "
                "Set it to your Z.ai API key (in .env at repo root or in your shell)."
            )
        base_url = os.environ.get("ZAI_BASE_URL", "https://api.z.ai/api/paas/v4")
        return cls(api_key=api_key, base_url=base_url)

    def _raw(self) -> AsyncOpenAI:
        """Construct a fresh AsyncOpenAI client.

        Creates a new HTTP client (and underlying httpx pool) per call. For
        high-concurrency paths consider sharing a single AsyncOpenAI instance
        instead — the orchestrator can hold it as a field.
        """
        return AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)

    def structured(self) -> instructor.AsyncInstructor:
        """Async Instructor client in tool-calling mode (most reliable on GLM)."""
        return instructor.from_openai(self._raw(), mode=instructor.Mode.TOOLS)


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


# Pricing per 1M tokens (USD). GLM-4.6 values are the text-model rates from
# z.ai's published prices; vision/ocr rates land here in Phase 9 once verified
# against the live API. For now `chat_structured` is text-only and uses these.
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
    inst = client._instructor if client._instructor is not None else client.structured()
    obj, raw = await inst.create_with_completion(
        model=model or client.text_model,
        messages=messages,
        response_model=response_model,
        max_retries=max_retries,
        **(extra or {}),
    )
    return obj, Usage.from_response(raw, GLM_4_6_INPUT_USD, GLM_4_6_OUTPUT_USD)


def render_page_png(pdf_path: Path, page_number: int, dpi: int = 200) -> bytes:
    """Render a single PDF page as PNG bytes.

    ``dpi`` defaults to 200, which is enough for full-page OCR. Pass a higher
    value (e.g. 300) when cropping to a single transaction row for vision
    reprocess — fine detail matters more there.
    """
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
    """Split GLM-OCR markup into plain text and WordBBox list.

    Inter-marker characters (whatever GLM emits between boxes — spaces,
    punctuation, occasional unboxed tokens) are kept in the plain-text string
    intentionally so callers don't lose unstructured context. Only the
    boxed-and-non-empty fragments become WordBBox entries.
    """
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

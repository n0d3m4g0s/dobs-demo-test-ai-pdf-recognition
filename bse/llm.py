"""LLM client abstraction.

Wraps the OpenAI SDK pointed at the Z.ai OpenAI-compatible endpoint and
adapts it through Instructor for structured outputs. One shared client is
constructed by the orchestrator and passed to L2/L3/L4 helpers.
"""
from __future__ import annotations

import asyncio
import base64
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

import instructor
import pymupdf
from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAI
from pydantic import BaseModel
from zai import ZaiClient

from bse.schemas import WordBBox

logger = logging.getLogger(__name__)

# Per-call timeout for any LLM API request. 90s is generous enough for slow
# server-side generation but bounds total wait so a stuck call cannot hang the
# whole pipeline. Adjust via env if needed.
LLM_CALL_TIMEOUT_S = float(os.environ.get("BSE_LLM_TIMEOUT_S", "90"))

# Per-model concurrency caps from Z.ai's rate-limit dashboard (May 2026):
#   GLM-4.6        : 3 concurrent
#   GLM-4.6V       : 10 concurrent
#   GLM-OCR        : 2 concurrent
# Free trial throttles requests with >8K context to 1% of the cap, so the
# vision path (PNG image easily exceeds 8K of token-equivalent content)
# is still effectively serial on free tier even though the documented cap
# is 10. The defaults here match the documented caps; env overrides let
# us dial back to 1 if a particular trial account hits the 8K throttle.
_TEXT_CONCURRENCY = int(os.environ.get("BSE_LLM_MAX_CONCURRENCY", "3"))
_VISION_CONCURRENCY = int(os.environ.get("BSE_VISION_MAX_CONCURRENCY", "10"))

_text_semaphore: asyncio.Semaphore | None = None
_vision_semaphore: asyncio.Semaphore | None = None


def _get_text_semaphore() -> asyncio.Semaphore:
    """Lazy-init the GLM-4.6 (text) semaphore."""
    global _text_semaphore
    if _text_semaphore is None:
        _text_semaphore = asyncio.Semaphore(_TEXT_CONCURRENCY)
    return _text_semaphore


def _get_vision_semaphore() -> asyncio.Semaphore:
    """Lazy-init the GLM-4.6V (vision) semaphore."""
    global _vision_semaphore
    if _vision_semaphore is None:
        _vision_semaphore = asyncio.Semaphore(_VISION_CONCURRENCY)
    return _vision_semaphore


# Backwards-compatible alias for callers that don't care which model.
def _get_llm_semaphore() -> asyncio.Semaphore:
    return _get_text_semaphore()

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
        """Async Instructor client in JSON mode.

        Z.ai's chat/completions endpoint rejects OpenAI-style
        `tool_choice: {type: function, function: {name: ...}}` (error 1210),
        which Instructor's Mode.TOOLS uses to force a named tool. Mode.JSON
        instead injects the schema into the system prompt and validates the
        returned content on the client side. The model itself returns JSON
        in the message content; Instructor's retry-on-ValidationError still
        works for self-correction.
        """
        return instructor.from_openai(self._raw(), mode=instructor.Mode.JSON)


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
    timeout_s: float | None = None,
) -> tuple[T, Usage]:
    """Single structured chat completion with JSON-mode enforcement.

    Returns (parsed_response, usage). Cost is computed from token counts.

    Wraps the underlying Instructor call in `asyncio.wait_for` so a stuck
    LLM request times out instead of blocking forever. Each call logs
    entry / exit with model + prompt size + elapsed wall-time so the
    orchestrator pipeline never appears silently frozen.
    """
    inst = client._instructor if client._instructor is not None else client.structured()
    actual_model = model or client.text_model
    prompt_chars = sum(len(m.get("content", "")) for m in messages if isinstance(m.get("content"), str))
    schema_name = getattr(response_model, "__name__", str(response_model))
    deadline = timeout_s if timeout_s is not None else LLM_CALL_TIMEOUT_S
    started = time.monotonic()
    logger.info(
        "chat_structured.start model=%s schema=%s prompt_chars=%d max_retries=%d timeout_s=%.1f",
        actual_model, schema_name, prompt_chars, max_retries, deadline,
    )
    # Pick the right semaphore by model class. Vision models (4.6V) have a
    # 10-concurrent cap; text models (4.6) have a 3-concurrent cap. Mixing
    # them under a single semaphore wastes capacity on the larger one and
    # starves the smaller.
    model_lower = actual_model.lower()
    if "v" in model_lower.split("-")[-1] or "vision" in model_lower:
        sem = _get_vision_semaphore()
    else:
        sem = _get_text_semaphore()
    try:
        async with sem:
            obj, raw = await asyncio.wait_for(
                inst.create_with_completion(
                    model=actual_model,
                    messages=messages,
                    response_model=response_model,
                    max_retries=max_retries,
                    **(extra or {}),
                ),
                timeout=deadline,
            )
    except asyncio.TimeoutError:
        elapsed = time.monotonic() - started
        logger.error(
            "chat_structured.timeout model=%s schema=%s elapsed=%.1fs prompt_chars=%d",
            actual_model, schema_name, elapsed, prompt_chars,
        )
        raise
    except Exception as e:
        elapsed = time.monotonic() - started
        logger.error(
            "chat_structured.error model=%s schema=%s elapsed=%.1fs err=%s: %s",
            actual_model, schema_name, elapsed, type(e).__name__, str(e)[:200],
        )
        raise
    usage = Usage.from_response(raw, GLM_4_6_INPUT_USD, GLM_4_6_OUTPUT_USD)
    logger.info(
        "chat_structured.ok model=%s schema=%s elapsed=%.1fs in_tok=%d out_tok=%d cost=$%.4f",
        actual_model, schema_name, time.monotonic() - started,
        usage.input_tokens, usage.output_tokens, usage.cost_usd,
    )
    return obj, usage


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


def _layout_to_word_bboxes(
    layout_details, page_number: int, page_width: int | None = None,
    page_height: int | None = None,
) -> tuple[str, list[WordBBox]]:
    """Convert GLM-OCR LayoutDetail regions into IR text + WordBBox list.

    Each region becomes ONE WordBBox covering the whole region (its
    bbox_2d) with the region's text content. Tables keep their HTML content
    intact — downstream parsers can detect "<table" and split rows. Image-
    only regions are skipped (no useful text).

    The bbox coordinates from GLM-OCR are absolute pixels relative to the
    rendered page image. page_width / page_height are accepted for callers
    that want to denormalize or pass through; we don't transform here.
    """
    words: list[WordBBox] = []
    text_parts: list[str] = []
    for region in layout_details or []:
        content = (region.content or "").strip()
        if not content:
            continue
        text_parts.append(content)
        bbox = region.bbox_2d or [0.0, 0.0, 0.0, 0.0]
        x0, y0, x1, y1 = bbox
        words.append(WordBBox(
            text=content, page=page_number,
            x=float(x0), y=float(y0),
            w=float(x1 - x0), h=float(y1 - y0),
        ))
    return ("\n\n".join(text_parts), words)


def ocr_page_sync(
    client: LLMClient, pdf_path: Path, page_number: int
) -> tuple[str, list[WordBBox]]:
    """Sync OCR (Z.ai GLM-OCR layout_parsing) for a single PDF page.

    Used by the L1 ingest cascade, whose existing callback contract is sync
    (Callable[[Path, int], tuple[str, list[WordBBox]]]). The zai-sdk is also
    sync, so no thread juggling here.
    """
    png = render_page_png(pdf_path, page_number)
    data_url = f"data:image/png;base64,{base64.b64encode(png).decode()}"
    zai = ZaiClient(api_key=client.api_key, base_url=client.base_url)
    resp = zai.layout_parsing.create(model=client.ocr_model, file=data_url)
    layout = resp.layout_details[0] if resp.layout_details else []
    page_w = page_h = None
    if resp.data_info and resp.data_info.pages:
        page_w = resp.data_info.pages[0].width
        page_h = resp.data_info.pages[0].height
    return _layout_to_word_bboxes(layout, page_number, page_w, page_h)


async def ocr_page_via_api(
    client: LLMClient, pdf_path: Path, page_number: int
) -> tuple[str, list[WordBBox]]:
    """Async wrapper around ocr_page_sync. Use this when the caller is async."""
    return await asyncio.to_thread(ocr_page_sync, client, pdf_path, page_number)


def vision_page_sync(
    client: LLMClient, pdf_path: Path, page_number: int
) -> tuple[str, list[WordBBox]]:
    """Sync vision-LLM fallback. Returns text only (no bboxes)."""
    png = render_page_png(pdf_path, page_number)
    data_url = f"data:image/png;base64,{base64.b64encode(png).decode()}"
    sync_openai = OpenAI(api_key=client.api_key, base_url=client.base_url)
    resp = sync_openai.chat.completions.create(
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


async def vision_page_via_api(
    client: LLMClient, pdf_path: Path, page_number: int
) -> tuple[str, list[WordBBox]]:
    """Async wrapper for vision_page_sync. Returns text only (no bboxes)."""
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

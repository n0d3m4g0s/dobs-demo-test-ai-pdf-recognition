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

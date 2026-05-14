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

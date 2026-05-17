"""LLM client abstraction (native zai-sdk).

Wraps the Z.ai SDK directly. Async chat goes through
`client.chat.asyncCompletions.create()` + polling
`retrieve_completion_result(task_id)`. Structured outputs are validated
client-side via Pydantic with a retry loop -- no instructor, no openai SDK.

OCR uses `client.layout_parsing` (GLM-OCR), vision uses
`client.chat.completions.create()` (GLM-4.6V); both accept OpenAI-style
`image_url` content blocks natively.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

import pymupdf
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError
from zai import ZaiClient
from zai.core._errors import (
    APIInternalError,
    APIReachLimitError,
    APIServerFlowExceedError,
    APITimeoutError,
    ZaiError,
)
from zai.types.chat.async_chat_completion import AsyncCompletion, AsyncTaskStatus

from bse.schemas import WordBBox

logger = logging.getLogger(__name__)

# Per-call timeout for any LLM API request. 90s is generous enough for slow
# server-side generation but bounds total wait so a stuck call cannot hang the
# whole pipeline. Adjust via env if needed.
LLM_CALL_TIMEOUT_S = float(os.environ.get("BSE_LLM_TIMEOUT_S", "90"))

# Window-extract (SLIDE map-reduce over a transaction window) issues
# structured_complete on _WindowResponse, whose output payload (list of
# Transaction) is longer to generate than other text calls. Live runs
# regularly hit the 90s ceiling and lose transactions. Override with
# BSE_WINDOW_TIMEOUT_S.
WINDOW_TIMEOUT_S = float(os.environ.get("BSE_WINDOW_TIMEOUT_S", "300"))

# Per-model concurrency caps from Z.ai's rate-limit dashboard (May 2026):
#   GLM-4.6        : 3 concurrent
#   GLM-4.6V       : 10 concurrent
#   GLM-OCR        : 2 concurrent
# Free trial throttles requests with >8K context to 1% of the cap, so the
# vision path (PNG image easily exceeds 8K of token-equivalent content)
# is still effectively serial on free tier even though the documented cap
# is 10. Env overrides let us dial back to 1 if a trial account hits the
# 8K throttle. BSE_TEXT_MAX_CONCURRENCY is an alias for the older
# BSE_LLM_MAX_CONCURRENCY -- the more specific name wins when both set.
_TEXT_CONCURRENCY = int(
    os.environ.get("BSE_TEXT_MAX_CONCURRENCY")
    or os.environ.get("BSE_LLM_MAX_CONCURRENCY", "3")
)
_VISION_CONCURRENCY = int(os.environ.get("BSE_VISION_MAX_CONCURRENCY", "3"))

# 5xx / network errors from Z.ai are transient; exponential-backoff retry
# them before giving up. Distinct from rate-limit retries (different cause,
# different backoff) and validation retries (different recovery -- re-prompt).
_ZAI_5XX_RETRIES = int(os.environ.get("BSE_ZAI_5XX_RETRIES", "5"))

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


def _pick_semaphore(model: str) -> asyncio.Semaphore:
    """Pick text/vision semaphore by model name."""
    m = model.lower()
    last_seg = m.split("-")[-1]
    if "v" in last_seg or "vision" in m:
        return _get_vision_semaphore()
    return _get_text_semaphore()


T = TypeVar("T", bound=BaseModel)


@dataclass
class LLMClient:
    api_key: str
    base_url: str
    # glm-4.7-flashx: text-only, 128K context, function calling, response_format
    # json_object. ~8.6x cheaper input / 5.5x cheaper output than glm-4.6
    # ($0.07/$0.40 vs $0.60/$2.20 per 1M tokens). Concurrency limit 3.
    # Override via BSE_TEXT_MODEL=glm-4.6 if metrics drop on edge cases.
    text_model: str = "glm-4.7-flashx"
    # glm-4.6v-flashx: same 4.6V family (128K context, native tool calling),
    # 7.5x cheaper input / 2.25x cheaper output than glm-4.6v. Concurrency
    # limit 3 is enough for our use case (vision_repair runs at most once per
    # problematic statement). Override via BSE_VISION_MODEL when needed.
    vision_model: str = "glm-4.6v-flashx"
    ocr_model: str = "glm-ocr"
    _zai: ZaiClient | None = field(default=None, repr=False)
    # Separate sync client for vision calls. Avoids contention with the main
    # client's connection pool, which is busy with async-completion polling
    # (multiple concurrent text statements polling /async-result every ~1-4s).
    # Without isolation, a sync vision POST queued behind those polls can
    # block indefinitely. Both clients share api_key/base_url; only the
    # underlying httpx connection pool is independent.
    _zai_vision: ZaiClient | None = field(default=None, repr=False)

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
        kwargs: dict = {"api_key": api_key, "base_url": base_url}
        if (m := os.environ.get("BSE_VISION_MODEL")):
            kwargs["vision_model"] = m
        if (m := os.environ.get("BSE_TEXT_MODEL")):
            kwargs["text_model"] = m
        return cls(**kwargs)

    def zai(self) -> ZaiClient:
        """Lazy, cached sync ZaiClient. httpx-level retries on 5xx live here."""
        if self._zai is None:
            self._zai = ZaiClient(
                api_key=self.api_key, base_url=self.base_url,
                max_retries=int(os.environ.get("BSE_ZAI_MAX_RETRIES", "3")),
            )
        return self._zai

    def zai_vision(self) -> ZaiClient:
        """Lazy, cached ZaiClient dedicated to vision calls.

        Vision goes through sync chat.completions.create (the async endpoint
        rejects vision models). When the main client is busy polling text
        async-completion results, a sync vision POST sharing its connection
        pool can stall for the full request timeout. Isolating vision in its
        own client keeps the path independent.
        """
        if self._zai_vision is None:
            self._zai_vision = ZaiClient(
                api_key=self.api_key, base_url=self.base_url,
                max_retries=int(os.environ.get("BSE_ZAI_MAX_RETRIES", "3")),
            )
        return self._zai_vision

    def wrapper(self) -> "ZaiAsyncWrapper":
        return ZaiAsyncWrapper(client=self.zai())


@dataclass
class Usage:
    input_tokens: int
    output_tokens: int
    cost_usd: float

    @classmethod
    def from_response(cls, resp, input_price_per_1m: float, output_price_per_1m: float) -> "Usage":
        u = getattr(resp, "usage", None)
        inp = getattr(u, "prompt_tokens", 0) or 0 if u else 0
        out = getattr(u, "completion_tokens", 0) or 0 if u else 0
        cost = (inp * input_price_per_1m + out * output_price_per_1m) / 1_000_000
        return cls(input_tokens=inp, output_tokens=out, cost_usd=cost)

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
        )


# Pricing per 1M tokens (USD). GLM-4.6 values are the text-model rates from
# z.ai's published prices; vision/ocr rates land here once verified against
# the live API.
GLM_4_6_INPUT_USD = 0.30
GLM_4_6_OUTPUT_USD = 0.90


# -- Async polling wrapper ---------------------------------------------------
#
# `client.chat.async_completions.create()` returns a task ID; the actual
# completion is then polled via `retrieve_completion_result(task_id)`. We
# wrap that pair in an asyncio-friendly interface so other coroutines can
# run while we wait.

# Terminal task statuses. Anything else (including future enum values like
# QUEUED/RUNNING) means "keep polling".
_TASK_STATUS_SUCCESS = {"SUCCESS"}
_TASK_STATUS_FAIL = {"FAIL"}


@dataclass
class ZaiAsyncWrapper:
    client: ZaiClient
    poll_initial_s: float = 1.0
    poll_cap_s: float = 4.0
    poll_multiplier: float = 1.5

    async def complete(
        self, *,
        model: str,
        messages: list[dict],
        response_format: object | None = None,
        timeout_s: float = LLM_CALL_TIMEOUT_S,
        extra: dict | None = None,
    ) -> AsyncCompletion:
        """Submit an async chat task and poll until SUCCESS / FAIL / timeout.

        Returns the resolved `AsyncCompletion` (has `choices` + `usage`).
        Raises `APITimeoutError` if `timeout_s` elapses before terminal
        status; raises `ZaiError` if server reports FAIL.
        """
        extra = dict(extra or {})
        task: AsyncTaskStatus = await asyncio.to_thread(
            self.client.chat.asyncCompletions.create,
            model=model, messages=messages,
            response_format=response_format,
            **extra,
        )
        task_id = task.id
        if not task_id:
            raise ZaiError(
                f"async_completions.create returned no task id (status={task.task_status!r})"
            )

        started = time.monotonic()
        wait = self.poll_initial_s
        while True:
            if time.monotonic() - started > timeout_s:
                # Construct a synthetic APITimeoutError without an httpx.Request:
                # callers only inspect the class, not the request body. Falling
                # back to ZaiError keeps the call site simple.
                raise ZaiError(
                    f"async chat task {task_id} did not complete within {timeout_s:.1f}s"
                )
            try:
                result = await asyncio.to_thread(
                    self.client.chat.asyncCompletions.retrieve_completion_result,
                    task_id,
                )
            except APIReachLimitError:
                # Polling endpoint is also rate-limited. Back off harder; the
                # task itself is already enqueued server-side so we just wait.
                wait = min(wait * 2, self.poll_cap_s * 2)
                await asyncio.sleep(wait)
                continue
            status = getattr(result, "task_status", None)
            if status in _TASK_STATUS_SUCCESS:
                # SUCCESS implies AsyncCompletion shape (has choices/usage).
                return result  # type: ignore[return-value]
            if status in _TASK_STATUS_FAIL:
                raise ZaiError(f"async chat task {task_id} failed (status={status})")
            await asyncio.sleep(wait)
            wait = min(wait * self.poll_multiplier, self.poll_cap_s)


# -- Structured completion: validate + retry --------------------------------


def _schema_hint(model: type[BaseModel]) -> str:
    schema = model.model_json_schema()
    return (
        "Reply with a single JSON object that matches this schema exactly. "
        "No prose, no markdown fences, no commentary -- just the JSON object.\n"
        f"Schema: {json.dumps(schema)}"
    )


def _strip_fences(s: str) -> str:
    """Extract a JSON object or array from a model reply that may have wrappers.

    Patterns seen in the wild:
    1. Markdown fences: ```json ... ``` (any model)
    2. GLM special tokens: <|begin_of_box|> ... <|end_of_box|> (4.5V / 4.6V
       vision models, even when asked to return raw JSON)
    3. Prose around the JSON: "Here is the result: {...}. Done." (any model
       that lacks response_format=json_object enforcement -- e.g. vision
       endpoints where response_format is unsupported)

    Strategy: drop fence/token wrappers first, then find the first '{' or
    '[' and trim to the matching last '}' or ']'. Plain-JSON inputs pass
    through untouched.
    """
    s = s.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s[3:]
        if s.endswith("```"):
            s = s[:-3]
        s = s.strip()
    # GLM-V models wrap output in <|begin_of_box|>...<|end_of_box|> tokens.
    s = s.replace("<|begin_of_box|>", "").replace("<|end_of_box|>", "").strip()
    # Locate the JSON payload inside arbitrary surrounding prose. Pick whichever
    # of { or [ appears first.
    starts = [i for i in (s.find("{"), s.find("[")) if i >= 0]
    if starts and (start := min(starts)) > 0:
        s = s[start:]
    if s.startswith("{") and not s.endswith("}"):
        end = s.rfind("}")
        if end >= 0:
            s = s[: end + 1]
    elif s.startswith("[") and not s.endswith("]"):
        end = s.rfind("]")
        if end >= 0:
            s = s[: end + 1]
    return s.strip()


def _coerce_array_to_schema(content: str, response_model: type[BaseModel]) -> str:
    """If content is a bare JSON array but schema expects a single-required-list
    object, wrap the array as that field's value. Mitigates vision models
    that ignore the "return an object" instruction and emit bare arrays.

    Returns unchanged content when no wrapping is needed (no array, schema
    doesn't fit, etc).
    """
    s = content.lstrip()
    if not s.startswith("["):
        return content
    schema = response_model.model_json_schema()
    props = schema.get("properties", {}) or {}
    required = schema.get("required", []) or list(props)
    if len(required) != 1:
        return content
    only_field = required[0]
    field_schema = props.get(only_field, {})
    if field_schema.get("type") != "array":
        return content
    return json.dumps({only_field: json.loads(content)})


# Z.ai vision endpoints reject response_format=json_object (documented only
# for ChatCompletionTextRequest; ChatCompletionVisionRequest has no such
# field). Passing it returns 500 Internal Server Error from /async/chat/
# completions. Detect vision models by name so we don't poison the call.
_VISION_MARKERS = ("v", "vision")


def _is_vision_model(model: str) -> bool:
    """True for vision-capable GLM models like glm-4.6v, glm-4.6v-flashx,
    glm-4.6v-flash, glm-4.5v, glm-5v-turbo. Matches any GLM model whose
    version segment ends with 'v' (e.g. '4.6v', '5v') or contains 'vision'.
    """
    m = model.lower()
    if "vision" in m:
        return True
    # glm-X.Yv[-suffix]: split by '-', look at the version segment for trailing v
    parts = m.split("-")
    for p in parts:
        # version segment: contains digits and ends with 'v'
        if any(c.isdigit() for c in p) and p.endswith("v"):
            return True
    return False


async def structured_complete(
    wrapper: ZaiAsyncWrapper, *,
    response_model: type[T],
    messages: list[dict],
    model: str,
    max_retries: int = 2,
    timeout_s: float = LLM_CALL_TIMEOUT_S,
    extra: dict | None = None,
) -> tuple[T, Usage]:
    """Single structured chat completion with client-side JSON validation.

    Returns (parsed_response, usage). Cost is computed from token counts and
    accumulated across retry attempts.

    Three independent retry budgets:
    - On ValidationError: append the error to the conversation and retry, up
      to `max_retries` times.
    - On rate-limit (APIReachLimitError / APIServerFlowExceedError): linear
      backoff (2s, 4s, 6s ... cap 8s), tracked separately from `max_retries`.
    - On 5xx / network timeout (APIInternalError / APITimeoutError): exponential
      backoff (1/2/4/8/16s) up to BSE_ZAI_5XX_RETRIES (default 5), also
      separate from `max_retries`. Our own polling-timeout ZaiError ("did not
      complete within Xs") is NOT retried here: it would create an infinite
      poll.
    """
    schema_name = getattr(response_model, "__name__", str(response_model))
    convo = list(messages)
    # Inject the schema as a system message so the model knows the contract.
    # Insert it at the head so user messages still appear last (better steering).
    convo = [{"role": "system", "content": _schema_hint(response_model)}, *convo]

    prompt_chars = sum(
        len(m.get("content", "")) if isinstance(m.get("content"), str) else 0
        for m in convo
    )
    sem = _pick_semaphore(model)
    started = time.monotonic()
    logger.info(
        "structured_complete.start model=%s schema=%s prompt_chars=%d max_retries=%d timeout_s=%.1f",
        model, schema_name, prompt_chars, max_retries, timeout_s,
    )

    total_usage = Usage(input_tokens=0, output_tokens=0, cost_usd=0.0)
    last_validation_error: ValidationError | None = None
    attempt = 0
    rate_limit_attempt = 0
    server_error_attempt = 0
    # Vision endpoints reject response_format=json_object (see _is_vision_model
    # docstring). Send None for vision; _strip_fences + ValidationError retry
    # handle non-JSON wrapping.
    _response_format = None if _is_vision_model(model) else {"type": "json_object"}
    while attempt <= max_retries:
        try:
            async with sem:
                completion = await asyncio.wait_for(
                    wrapper.complete(
                        model=model, messages=convo,
                        response_format=_response_format,
                        timeout_s=timeout_s, extra=extra,
                    ),
                    timeout=timeout_s + 5.0,
                )
        except (APIReachLimitError, APIServerFlowExceedError) as e:
            rate_limit_attempt += 1
            backoff = min(2.0 * rate_limit_attempt, 8.0)
            logger.warning(
                "structured_complete.rate_limited model=%s schema=%s attempt=%d backoff=%.1fs err=%s",
                model, schema_name, rate_limit_attempt, backoff, type(e).__name__,
            )
            await asyncio.sleep(backoff)
            continue
        except asyncio.TimeoutError:
            elapsed = time.monotonic() - started
            logger.error(
                "structured_complete.timeout model=%s schema=%s elapsed=%.1fs",
                model, schema_name, elapsed,
            )
            raise
        # Server-side 5xx and network timeouts: retry separately from rate-limit
        # and validation budgets. Our own polling ZaiError is intentionally absent
        # from this tuple: retrying it would just re-poll the same stuck task.
        except (APIInternalError, APITimeoutError) as e:
            server_error_attempt += 1
            if server_error_attempt > _ZAI_5XX_RETRIES:
                logger.error(
                    "structured_complete.5xx_exhausted model=%s schema=%s "
                    "attempts=%d err=%s",
                    model, schema_name, server_error_attempt, type(e).__name__,
                )
                raise
            backoff = min(2.0 ** (server_error_attempt - 1), 16.0)  # 1, 2, 4, 8, 16
            logger.warning(
                "structured_complete.5xx_retry model=%s schema=%s attempt=%d "
                "backoff=%.1fs err=%s",
                model, schema_name, server_error_attempt, backoff, type(e).__name__,
            )
            await asyncio.sleep(backoff)
            continue
        except Exception as e:
            elapsed = time.monotonic() - started
            logger.error(
                "structured_complete.error model=%s schema=%s elapsed=%.1fs err=%s: %s",
                model, schema_name, elapsed, type(e).__name__, str(e)[:200],
            )
            raise

        total_usage = total_usage + Usage.from_response(
            completion, GLM_4_6_INPUT_USD, GLM_4_6_OUTPUT_USD,
        )
        content = ""
        if completion.choices:
            content = completion.choices[0].message.content or ""
        content = _strip_fences(content)
        try:
            obj = response_model.model_validate_json(content)
        except ValidationError as ve:
            last_validation_error = ve
            attempt += 1
            if attempt > max_retries:
                logger.error(
                    "structured_complete.validation_exhausted model=%s schema=%s attempts=%d err=%s",
                    model, schema_name, attempt, str(ve)[:300],
                )
                raise
            logger.warning(
                "structured_complete.validation_retry model=%s schema=%s attempt=%d err=%s",
                model, schema_name, attempt, str(ve)[:200],
            )
            # Add the model's bad reply + our complaint to the conversation
            # so it can self-correct on the next pass.
            convo = [
                *convo,
                {"role": "assistant", "content": content},
                {"role": "user", "content": (
                    "Your last reply did not match the required schema. "
                    f"Validation errors: {ve.errors()}\n"
                    "Re-emit a single JSON object that matches the schema, with no prose."
                )},
            ]
            continue
        logger.info(
            "structured_complete.ok model=%s schema=%s elapsed=%.1fs in_tok=%d out_tok=%d cost=$%.4f",
            model, schema_name, time.monotonic() - started,
            total_usage.input_tokens, total_usage.output_tokens, total_usage.cost_usd,
        )
        return obj, total_usage

    # Shouldn't reach here -- loop either returns or raises.
    assert last_validation_error is not None
    raise last_validation_error


async def structured_vision_complete(
    zai_client, *,
    response_model: type[T],
    messages: list[dict],
    model: str,
    max_retries: int = 2,
    timeout_s: float = LLM_CALL_TIMEOUT_S,
) -> tuple[T, Usage]:
    """Structured chat completion for vision models via the sync endpoint.

    Z.ai vision models (glm-4.6v, glm-4.6v-flashx, glm-4.6v-flash, glm-4.5v,
    glm-5v-turbo) return 500 Internal Server Error on the async chat endpoint
    (/async/chat/completions used by structured_complete via
    client.chat.asyncCompletions.create). The supported route is the sync
    /chat/completions endpoint via client.chat.completions.create. This
    function wraps that sync call with the same retry policies as
    structured_complete (validation, rate-limit, 5xx), runs it on a thread to
    avoid blocking the event loop, and uses the same _strip_fences defensive
    JSON extraction.

    response_format is never passed: vision endpoints don't accept it (see
    docs.z.ai/api-reference/llm/chat-completion, ChatCompletionVisionRequest
    has no response_format field).
    """
    schema_name = getattr(response_model, "__name__", str(response_model))
    convo = list(messages)
    # Prepend schema hint so the model knows the contract even without
    # response_format enforcement.
    convo = [{"role": "system", "content": _schema_hint(response_model)}, *convo]

    sem = _pick_semaphore(model)
    started = time.monotonic()
    logger.info(
        "structured_vision_complete.start model=%s schema=%s max_retries=%d timeout_s=%.1f",
        model, schema_name, max_retries, timeout_s,
    )

    total_usage = Usage(input_tokens=0, output_tokens=0, cost_usd=0.0)
    last_validation_error: ValidationError | None = None
    attempt = 0
    rate_limit_attempt = 0
    server_error_attempt = 0
    while attempt <= max_retries:
        try:
            async with sem:
                completion = await asyncio.wait_for(
                    asyncio.to_thread(
                        zai_client.chat.completions.create,
                        model=model, messages=convo,
                    ),
                    timeout=timeout_s + 5.0,
                )
        except (APIReachLimitError, APIServerFlowExceedError) as e:
            rate_limit_attempt += 1
            backoff = min(2.0 * rate_limit_attempt, 8.0)
            logger.warning(
                "structured_vision_complete.rate_limited model=%s schema=%s attempt=%d backoff=%.1fs err=%s",
                model, schema_name, rate_limit_attempt, backoff, type(e).__name__,
            )
            await asyncio.sleep(backoff)
            continue
        except asyncio.TimeoutError:
            elapsed = time.monotonic() - started
            logger.error(
                "structured_vision_complete.timeout model=%s schema=%s elapsed=%.1fs",
                model, schema_name, elapsed,
            )
            raise
        except (APIInternalError, APITimeoutError) as e:
            server_error_attempt += 1
            if server_error_attempt > _ZAI_5XX_RETRIES:
                logger.error(
                    "structured_vision_complete.5xx_exhausted model=%s schema=%s "
                    "attempts=%d err=%s",
                    model, schema_name, server_error_attempt, type(e).__name__,
                )
                raise
            backoff = min(2.0 ** (server_error_attempt - 1), 16.0)
            logger.warning(
                "structured_vision_complete.5xx_retry model=%s schema=%s attempt=%d "
                "backoff=%.1fs err=%s",
                model, schema_name, server_error_attempt, backoff, type(e).__name__,
            )
            await asyncio.sleep(backoff)
            continue
        except Exception as e:
            elapsed = time.monotonic() - started
            logger.error(
                "structured_vision_complete.error model=%s schema=%s elapsed=%.1fs err=%s: %s",
                model, schema_name, elapsed, type(e).__name__, str(e)[:200],
            )
            raise

        total_usage = total_usage + Usage.from_response(
            completion, GLM_4_6_INPUT_USD, GLM_4_6_OUTPUT_USD,
        )
        content = ""
        if completion.choices:
            content = completion.choices[0].message.content or ""
        content = _strip_fences(content)
        # Vision models sometimes return a bare JSON array even when asked
        # for an object with a single list field. Wrap to match schema.
        content = _coerce_array_to_schema(content, response_model)
        try:
            obj = response_model.model_validate_json(content)
        except ValidationError as ve:
            last_validation_error = ve
            attempt += 1
            # Log a snippet of the raw content so we can diagnose what
            # exactly the vision model returned (sometimes wrapped formats
            # or schema drift). Truncate to keep log readable.
            content_snippet = content[:600].replace("\n", "\\n")
            if attempt > max_retries:
                logger.error(
                    "structured_vision_complete.validation_exhausted model=%s schema=%s "
                    "attempts=%d err=%s content_head=%r",
                    model, schema_name, attempt, str(ve)[:300], content_snippet,
                )
                raise
            logger.warning(
                "structured_vision_complete.validation_retry model=%s schema=%s "
                "attempt=%d err=%s content_head=%r",
                model, schema_name, attempt, str(ve)[:200], content_snippet,
            )
            convo = [
                *convo,
                {"role": "assistant", "content": content},
                {"role": "user", "content": (
                    "Your last reply did not match the required schema. "
                    f"Validation errors: {ve.errors()}\n"
                    "Re-emit a single JSON object that matches the schema, with no prose."
                )},
            ]
            continue
        logger.info(
            "structured_vision_complete.ok model=%s schema=%s elapsed=%.1fs in_tok=%d out_tok=%d cost=$%.4f",
            model, schema_name, time.monotonic() - started,
            total_usage.input_tokens, total_usage.output_tokens, total_usage.cost_usd,
        )
        return obj, total_usage

    assert last_validation_error is not None
    raise last_validation_error


def render_page_png(pdf_path: Path, page_number: int, dpi: int = 200) -> bytes:
    """Render a single PDF page as PNG bytes.

    ``dpi`` defaults to 200, which is enough for full-page OCR. Pass a higher
    value (e.g. 300) when cropping to a single transaction row for vision
    reprocess -- fine detail matters more there.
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
    intact -- downstream parsers can detect "<table" and split rows. Image-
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
    (Callable[[Path, int], tuple[str, list[WordBBox]]]). Uses the shared,
    cached ZaiClient so we don't tear down/rebuild httpx pools per page.
    """
    png = render_page_png(pdf_path, page_number)
    data_url = f"data:image/png;base64,{base64.b64encode(png).decode()}"
    resp = client.zai().layout_parsing.create(model=client.ocr_model, file=data_url)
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
    """Sync vision-LLM fallback. Returns text only (no bboxes).

    Uses ZaiClient's sync chat.completions.create with an OpenAI-style
    image_url content block (zai-sdk's drop_prefix_image_data strips the
    data: prefix before sending, so we send a normal data URL).
    """
    png = render_page_png(pdf_path, page_number)
    data_url = f"data:image/png;base64,{base64.b64encode(png).decode()}"
    resp = client.zai().chat.completions.create(
        model=client.vision_model,
        messages=[
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text",
                 "text": "Transcribe the page verbatim, preserving column order."},
            ]},
        ],
    )
    content = ""
    if resp.choices:
        content = resp.choices[0].message.content or ""
    return (content, [])

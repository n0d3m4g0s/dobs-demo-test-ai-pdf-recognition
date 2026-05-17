"""Optional batch endpoint for header LLM calls.

Z.ai exposes an OpenAI-style batch API (`client.batches.create` against
`/v1/chat/completions` jobs in a JSONL file). The batch tier is billed at
a discount but has a multi-hour SLA, so it's useful for offline eval runs
on a bundle of PDFs but not for interactive `bse extract`.

KNOWN ISSUE (2026-05-17): this whole module is currently unreachable from
the CLI. `bse eval --batch` no-ops with a warning and falls back to the
live path because Z.ai server-side rejects every chat model (glm-4.6,
glm-4-plus, glm-4) on `/v1/chat/completions` (the only URL zai-sdk 0.2.2
allows in `batches.create()` Literal). Real chat endpoint is
`/paas/v4/chat/completions`. Code stays in tree so the fix is one line in
bse/cli.py when either upstream ships a workaround. Details and possible
unblocks: docs/superpowers/specs/2026-05-16-bse-three-tails-design.md
section "Commit 2b".

Public surface:

    BatchJob -- one chat-completion job tagged with a custom_id.
    submit_batch(client, jobs, ...) -> batch_id
    poll_batch(client, batch_id, ...) -> Batch
    fetch_results(client, batch) -> dict[custom_id, content_str]

Callers are responsible for constructing the request body (model,
messages, response_format) and for parsing the returned content string
(JSON validation, Pydantic, etc.).
"""
from __future__ import annotations

import io
import json
import logging
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from zai import ZaiClient
from zai.types.batch import Batch

logger = logging.getLogger(__name__)

# Status set considered terminal by poll_batch. `completed` is the only
# success state; the others all mean "stop waiting and inspect the batch
# object for error_file_id / errors".
_TERMINAL = {"completed", "failed", "expired", "cancelled"}


@dataclass
class BatchJob:
    """One chat-completion job intended for the batch endpoint.

    `custom_id` is what we use to correlate the response back to whatever
    span / window / config the caller cared about. Must be unique within
    a batch.
    """

    custom_id: str
    body: dict
    method: str = "POST"
    url: str = "/v1/chat/completions"

    def to_jsonl_line(self) -> str:
        return json.dumps(
            {
                "custom_id": self.custom_id,
                "method": self.method,
                "url": self.url,
                "body": self.body,
            },
            ensure_ascii=False,
        )


@dataclass
class BatchResult:
    """Parsed result for one custom_id."""

    custom_id: str
    content: str | None
    error: dict | None = None
    raw: dict = field(default_factory=dict)


def jobs_to_jsonl(jobs: list[BatchJob]) -> bytes:
    return ("\n".join(j.to_jsonl_line() for j in jobs) + "\n").encode("utf-8")


def submit_batch(
    client: ZaiClient, jobs: list[BatchJob], *,
    completion_window: str = "24h",
    metadata: dict[str, str] | None = None,
) -> str:
    """Upload JSONL + create the batch. Returns batch_id."""
    if not jobs:
        raise ValueError("submit_batch called with no jobs")
    payload = jobs_to_jsonl(jobs)
    with tempfile.NamedTemporaryFile(
        mode="wb", suffix=".jsonl", delete=False,
    ) as f:
        f.write(payload)
        f.flush()
        path = Path(f.name)
    try:
        with path.open("rb") as fh:
            uploaded = client.files.create(file=fh, purpose="batch")
    finally:
        path.unlink(missing_ok=True)
    file_id = getattr(uploaded, "id", None)
    if not file_id:
        raise RuntimeError(
            f"files.create returned no file id; got {uploaded!r}"
        )
    batch = client.batches.create(
        endpoint="/v1/chat/completions",
        input_file_id=file_id,
        completion_window=completion_window,
        metadata=metadata or {},
    )
    logger.info(
        "batch.submit jobs=%d batch_id=%s input_file=%s window=%s",
        len(jobs), batch.id, file_id, completion_window,
    )
    return batch.id


def poll_batch(
    client: ZaiClient, batch_id: str, *,
    timeout_s: float = 3600.0, poll_s: float = 15.0,
) -> Batch:
    """Block on the batch until it reaches a terminal status. Raises
    TimeoutError if `timeout_s` elapses first."""
    started = time.monotonic()
    while True:
        batch = client.batches.retrieve(batch_id)
        if batch.status in _TERMINAL:
            logger.info(
                "batch.poll terminal batch_id=%s status=%s elapsed=%.1fs",
                batch_id, batch.status, time.monotonic() - started,
            )
            return batch
        elapsed = time.monotonic() - started
        if elapsed > timeout_s:
            raise TimeoutError(
                f"batch {batch_id} not terminal after {timeout_s:.0f}s "
                f"(last status={batch.status})"
            )
        logger.info(
            "batch.poll batch_id=%s status=%s elapsed=%.1fs",
            batch_id, batch.status, elapsed,
        )
        time.sleep(poll_s)


def _parse_jsonl(payload: bytes) -> list[dict]:
    return [
        json.loads(line)
        for line in io.BytesIO(payload).read().decode("utf-8").splitlines()
        if line.strip()
    ]


def fetch_results(client: ZaiClient, batch: Batch) -> dict[str, BatchResult]:
    """Download the batch output file and map custom_id to BatchResult."""
    if not batch.output_file_id:
        raise RuntimeError(
            f"batch {batch.id} has no output_file_id (status={batch.status})"
        )
    binary = client.files.content(batch.output_file_id)
    payload: bytes = binary.read() if hasattr(binary, "read") else bytes(binary)
    lines = _parse_jsonl(payload)
    out: dict[str, BatchResult] = {}
    for entry in lines:
        cid = entry.get("custom_id")
        if not cid:
            continue
        response = entry.get("response") or {}
        body = response.get("body") or {}
        choices = body.get("choices") or []
        content = None
        if choices:
            message = choices[0].get("message") or {}
            content = message.get("content")
        err = entry.get("error")
        out[cid] = BatchResult(custom_id=cid, content=content, error=err, raw=entry)
    logger.info(
        "batch.fetch batch_id=%s results=%d output_file=%s",
        batch.id, len(out), batch.output_file_id,
    )
    return out


def submit_and_wait(
    client: ZaiClient, jobs: list[BatchJob], *,
    completion_window: str = "24h",
    timeout_s: float = 3600.0,
    poll_s: float = 15.0,
    metadata: dict[str, str] | None = None,
) -> dict[str, BatchResult]:
    """End-to-end helper: submit, poll, fetch. Returns custom_id -> result."""
    batch_id = submit_batch(
        client, jobs, completion_window=completion_window, metadata=metadata,
    )
    batch = poll_batch(client, batch_id, timeout_s=timeout_s, poll_s=poll_s)
    if batch.status != "completed":
        raise RuntimeError(
            f"batch {batch_id} terminal with status={batch.status}; "
            f"error_file_id={batch.error_file_id}"
        )
    return fetch_results(client, batch)


# -- High-level helper: header_llm cache --------------------------------------
#
# For `run_eval --batch` we pre-compute every header_llm call (one per
# StatementSpan that lacks an HTML Balance Summary) via the batch endpoint,
# then run the rest of the pipeline normally. The cache below is what the
# wrapped header_llm closure consults before falling through to a live call.

def header_span_signature(pdf: str, account_last4: str | None, period_start: Any) -> str:
    """Stable key for a span's header request. Used as custom_id and as the
    cache key on the wrapper side."""
    return f"{Path(pdf).name}|{account_last4 or '-'}|{period_start or '-'}"


__all__ = [
    "BatchJob", "BatchResult",
    "jobs_to_jsonl", "submit_batch", "poll_batch",
    "fetch_results", "submit_and_wait", "header_span_signature",
]

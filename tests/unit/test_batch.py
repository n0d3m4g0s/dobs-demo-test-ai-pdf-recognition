"""Unit tests for bse.batch -- JSONL framing, submit, poll, fetch."""
from __future__ import annotations

import json

import pytest

from bse.batch import (
    BatchJob,
    fetch_results,
    jobs_to_jsonl,
    poll_batch,
    submit_and_wait,
    submit_batch,
)


def test_batchjob_to_jsonl_line_round_trips():
    job = BatchJob(custom_id="x1", body={"model": "glm-4.6", "messages": []})
    obj = json.loads(job.to_jsonl_line())
    assert obj["custom_id"] == "x1"
    assert obj["method"] == "POST"
    assert obj["url"] == "/v1/chat/completions"
    assert obj["body"]["model"] == "glm-4.6"


def test_jobs_to_jsonl_emits_newline_separated_bytes():
    jobs = [
        BatchJob(custom_id="a", body={"k": 1}),
        BatchJob(custom_id="b", body={"k": 2}),
    ]
    payload = jobs_to_jsonl(jobs)
    text = payload.decode("utf-8")
    lines = [json.loads(line) for line in text.splitlines() if line.strip()]
    assert [r["custom_id"] for r in lines] == ["a", "b"]


# -- Fakes for ZaiClient.files + batches ------------------------------------


class _FakeUploaded:
    def __init__(self, file_id: str):
        self.id = file_id


class _FakeBatchObj:
    def __init__(self, batch_id: str, status: str, output_file_id: str | None = None):
        self.id = batch_id
        self.status = status
        self.output_file_id = output_file_id
        self.error_file_id = None
        self.errors = None


class _FakeBinary:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self) -> bytes:
        return self._payload


class _FakeFiles:
    def __init__(self):
        self.created: list[tuple[str, str]] = []

    def create(self, *, file, purpose: str):
        # `file` is an open binary handle; record purpose for assertion.
        data = file.read() if hasattr(file, "read") else bytes(file)
        self.created.append((purpose, data.decode("utf-8")))
        return _FakeUploaded(file_id="file-fake-1")

    def content(self, file_id: str):
        # Default content: one JSONL line per pending result. Tests can
        # override by replacing this method via monkeypatch.
        return _FakeBinary(b"")


class _FakeBatches:
    def __init__(self, statuses: list[str], output_file_id: str = "out-fake-1"):
        self._statuses = list(statuses)
        self._idx = 0
        self.output_file_id = output_file_id
        self.created_calls: list[dict] = []

    def create(self, **kw):
        self.created_calls.append(kw)
        return _FakeBatchObj(batch_id="batch-1", status=self._statuses[0])

    def retrieve(self, batch_id: str):
        status = self._statuses[min(self._idx, len(self._statuses) - 1)]
        self._idx += 1
        out = self.output_file_id if status == "completed" else None
        return _FakeBatchObj(batch_id=batch_id, status=status, output_file_id=out)


class _FakeZai:
    def __init__(self, statuses=("completed",), files=None, batches=None):
        self.files = files or _FakeFiles()
        self.batches = batches or _FakeBatches(list(statuses))


def test_submit_batch_uploads_jsonl_and_creates_batch():
    fake = _FakeZai()
    jobs = [BatchJob(custom_id="cid-1", body={"model": "glm-4.6"})]
    batch_id = submit_batch(fake, jobs, completion_window="24h")
    assert batch_id == "batch-1"
    purpose, payload = fake.files.created[0]
    assert purpose == "batch"
    assert json.loads(payload.splitlines()[0])["custom_id"] == "cid-1"
    call = fake.batches.created_calls[0]
    assert call["endpoint"] == "/v1/chat/completions"
    assert call["input_file_id"] == "file-fake-1"


def test_poll_batch_returns_on_terminal_status(monkeypatch):
    fake = _FakeZai(statuses=("in_progress", "in_progress", "completed"))
    monkeypatch.setattr("bse.batch.time.sleep", lambda *_a, **_kw: None)
    batch = poll_batch(fake, "batch-1", timeout_s=10.0, poll_s=0.0)
    assert batch.status == "completed"


def test_poll_batch_raises_timeout(monkeypatch):
    fake = _FakeZai(statuses=("in_progress",) * 10)
    monkeypatch.setattr("bse.batch.time.sleep", lambda *_a, **_kw: None)
    # Force elapsed to exceed timeout on the second iteration.
    times = iter([0.0, 0.0, 1000.0, 1000.0])
    monkeypatch.setattr("bse.batch.time.monotonic", lambda: next(times))
    with pytest.raises(TimeoutError):
        poll_batch(fake, "batch-1", timeout_s=10.0, poll_s=0.0)


def test_fetch_results_parses_jsonl():
    output_jsonl = (
        b'{"custom_id":"a","response":{"body":{"choices":[{"message":{"content":"hello"}}]}}}\n'
        b'{"custom_id":"b","response":{"body":{"choices":[{"message":{"content":"world"}}]}}}\n'
    )
    fake_files = _FakeFiles()
    fake_files.content = lambda fid: _FakeBinary(output_jsonl)  # type: ignore[method-assign]
    fake = _FakeZai(files=fake_files)
    batch = _FakeBatchObj(batch_id="b", status="completed", output_file_id="out-1")
    results = fetch_results(fake, batch)
    assert results["a"].content == "hello"
    assert results["b"].content == "world"


def test_submit_and_wait_end_to_end(monkeypatch):
    output_jsonl = (
        b'{"custom_id":"cid-1","response":{"body":{"choices":[{"message":{"content":"ok"}}]}}}\n'
    )
    fake_files = _FakeFiles()
    fake_files.content = lambda fid: _FakeBinary(output_jsonl)  # type: ignore[method-assign]
    fake_batches = _FakeBatches(["completed"], output_file_id="out-1")
    fake = _FakeZai(files=fake_files, batches=fake_batches)
    monkeypatch.setattr("bse.batch.time.sleep", lambda *_a, **_kw: None)
    jobs = [BatchJob(custom_id="cid-1", body={"model": "glm-4.6"})]
    results = submit_and_wait(fake, jobs, timeout_s=10.0, poll_s=0.0)
    assert results["cid-1"].content == "ok"

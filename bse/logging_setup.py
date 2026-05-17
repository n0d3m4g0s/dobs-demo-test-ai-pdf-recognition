"""Per-run structured trace logging.

Each `agent.run()` writes a stream of JSON lines to
``<runs_dir>/<document_md5>.jsonl``. The trace is meant for the Streamlit UI
(Phase 10.3 "Trace" tab) and for post-mortem debugging of eval runs.

Why a local logger instead of ``structlog.configure()``: a global config
would couple every concurrent ``agent.run()`` to the same output file and
also leak into pytest / Streamlit which set up their own handlers. The
factory below builds a self-contained ``BoundLogger`` whose only side
effect is appending to the trace file.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import structlog


def _ensure_event(
    _logger: Any, _method_name: str, event_dict: dict[str, Any],
) -> dict[str, Any]:
    # structlog usually injects the positional event into event_dict["event"].
    # Defensive: when the logger is called positionally, keep that name stable
    # so downstream filters can rely on it.
    if "event" not in event_dict and "_event" in event_dict:
        event_dict["event"] = event_dict.pop("_event")
    return event_dict


def make_run_logger(runs_dir: Path, md5: str) -> structlog.stdlib.BoundLogger:
    """Return a structlog BoundLogger that appends one JSON line per call.

    The file lives at ``runs_dir / f"{md5}.jsonl"``. Caller is responsible
    for deciding whether to clear it between runs. Concurrent writes from
    multiple processes are not synchronized (treat as best-effort).
    """
    runs_dir.mkdir(parents=True, exist_ok=True)
    target = runs_dir / f"{md5}.jsonl"

    def _writer(_logger, _name, event_dict):
        # Append-only; structlog calls this once per .info/.debug/etc invocation.
        with target.open("a") as f:
            f.write(json.dumps(event_dict, default=str) + "\n")
        return event_dict

    processors = [
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        _ensure_event,
        _writer,
        structlog.processors.JSONRenderer(),
    ]

    # Discard the rendered string: writer already persisted the dict.
    # PrintLogger writes to /dev/null so we don't double-emit to stdout.
    logger = structlog.wrap_logger(
        structlog.PrintLogger(file=open("/dev/null", "w")),
        processors=processors,
        wrapper_class=structlog.stdlib.BoundLogger,
    )
    return logger.bind(md5=md5)


__all__ = ["make_run_logger"]

"""Background-thread async runner used by the Streamlit UI.

Streamlit's script execution model is synchronous: a long-running async
extraction would block re-renders, and there's no built-in way to cancel
mid-flight. We work around that by running the coroutine on a daemon
thread with its own event loop, exposing a polling API and a thread-safe
`cancel()` that injects an asyncio.CancelledError into the coroutine.

The orchestrator already re-raises CancelledError (no sentinel-wrapping),
so user cancellation produces a clean exception instead of a half-baked
ExtractionResult.

Log streaming: `LogCollector` attaches a logging handler to the `bse`
logger tree for the duration of the run and stores records in a bounded
deque. UI consumers tail it on each re-render.
"""
from __future__ import annotations

import asyncio
import collections
import logging
import threading
from collections.abc import Coroutine
from typing import Any


class StreamingRun:
    """Run an awaitable on a background thread; supports cancel + polling."""

    def __init__(self, coro: Coroutine):
        self._coro = coro
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task | None = None
        self._thread: threading.Thread | None = None
        self.result: Any = None
        self.exception: BaseException | None = None
        self.cancelled = False
        self.done = False
        self._start_event = threading.Event()
        self._start()

    def _start(self) -> None:
        def runner() -> None:
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            self._task = self._loop.create_task(self._coro)
            self._start_event.set()
            try:
                self.result = self._loop.run_until_complete(self._task)
            except asyncio.CancelledError:
                self.cancelled = True
            except BaseException as e:  # noqa: BLE001
                self.exception = e
            finally:
                self.done = True
                try:
                    self._loop.close()
                except Exception:
                    pass

        self._thread = threading.Thread(target=runner, daemon=True)
        self._thread.start()
        # Wait until the task is constructed so cancel() always has a target.
        self._start_event.wait(timeout=5.0)

    def cancel(self) -> bool:
        """Best-effort cancellation. Returns True if a cancel was scheduled."""
        if self.done or self._loop is None or self._task is None:
            return False
        try:
            self._loop.call_soon_threadsafe(self._task.cancel)
            return True
        except RuntimeError:
            # Loop already closed.
            return False


class LogCollector(logging.Handler):
    """In-memory ring buffer for log records on the `bse` logger tree.

    Streamlit re-renders pull the latest `maxlen` records via `records()`.
    The handler is reusable across runs: each new run can call clear()
    before kicking off a StreamingRun.
    """

    def __init__(self, maxlen: int = 500, level: int = logging.INFO):
        super().__init__(level=level)
        self._buf: collections.deque[str] = collections.deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)-5s %(name)s %(message)s",
            datefmt="%H:%M:%S",
        ))

    def emit(self, record: logging.LogRecord) -> None:  # noqa: D401
        try:
            line = self.format(record)
        except Exception:
            line = record.getMessage()
        with self._lock:
            self._buf.append(line)

    def records(self) -> list[str]:
        with self._lock:
            return list(self._buf)

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()

    def attach(self, logger_name: str = "bse") -> None:
        logger = logging.getLogger(logger_name)
        if self not in logger.handlers:
            logger.addHandler(self)
        # Ensure propagation level is at least as low as ours.
        if logger.level > self.level or logger.level == logging.NOTSET:
            logger.setLevel(self.level)

    def detach(self, logger_name: str = "bse") -> None:
        logger = logging.getLogger(logger_name)
        if self in logger.handlers:
            logger.removeHandler(self)


__all__ = ["StreamingRun", "LogCollector"]

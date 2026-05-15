"""Bank Statement Extraction Agent -- public API."""
from __future__ import annotations

import asyncio
from pathlib import Path

from bse.orchestrator import StatementExtractionAgent

__version__ = "0.1.0"


def _make_agent() -> StatementExtractionAgent:
    """Construct the default agent for production use.

    Tests can monkeypatch `bse._make_agent` to inject a stub agent without
    needing real LLM credentials. Live wiring (LLM-backed callbacks) is
    finalized in Phase 7 task 7.3 via `bse.orchestrator.make_live_agent`.
    """
    from bse.orchestrator import make_live_agent
    return make_live_agent(cache_dir=Path(".cache/ir"))


def extract(pdf_path: str | Path, txt_path: str | Path | None = None
            ) -> dict | list[dict]:
    """Extract structured data from a bank-statement PDF.

    Returns a single ``dict`` (matching the assignment's schema) for a
    single-statement PDF, or a ``list[dict]`` of such objects for a bundle
    that segmentation split into multiple statements.
    """
    agent = _make_agent()
    result = asyncio.run(agent.run(pdf_path, txt_path))
    dicts = [s.model_dump(mode="json") for s in result.statements]
    return dicts if result.bundle else dicts[0]


__all__ = ["extract", "__version__"]

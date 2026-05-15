"""L4: Bank-specific config loading and auto-discovery."""
from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from pathlib import Path

import yaml

from bse.schemas import BankConfig, BankConfigCandidate, Page


def load_bank_configs(dir_path: Path) -> list[BankConfig]:
    if not dir_path.exists():
        return []
    out: list[BankConfig] = []
    for fp in sorted(dir_path.glob("*.yaml")):
        if fp.name.startswith("_"):
            continue
        data = yaml.safe_load(fp.read_text())
        out.append(BankConfig.model_validate(data))
    # Also pick up auto-discovered configs.
    auto = dir_path / "_autodiscovered"
    if auto.exists():
        for fp in sorted(auto.glob("*.yaml")):
            data = yaml.safe_load(fp.read_text())
            out.append(BankConfig.model_validate(data))
    return out


def detect_bank(page: Page, configs: list[BankConfig]) -> BankConfig | None:
    text = page.text
    for cfg in configs:
        if all(tok in text for tok in cfg.detection.required_tokens):
            return cfg
    return None


AutoLLM = Callable[[list[Page]], Awaitable[BankConfigCandidate]]


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _candidate_to_config(c: BankConfigCandidate) -> BankConfig:
    return BankConfig.model_validate({
        "name": c.name,
        "aliases": c.aliases,
        "detection": {"required_tokens": [c.name] + c.aliases},
        "period": {
            "date_format": c.date_format,
            "period_anchors": c.period_anchors,
        },
        "table": {
            "section_anchors": c.section_anchors,
            "columns": c.columns,
            "date_in_description": False,
        },
        "currency": {"default": "USD", "symbol": c.currency_symbol},
        "auto_discovered": True,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    })


async def autodiscover_bank(
    pages: list[Page],
    *,
    llm_call: AutoLLM,
    out_dir: Path,
    min_confidence: float = 0.7,
) -> BankConfig | None:
    """Run the auto-discovery agent. On adequate confidence, persist a YAML
    config and return the loaded BankConfig. Otherwise return None."""
    try:
        candidate = await llm_call(pages[:2])
        if not candidate.confidence:
            return None
        if min(candidate.confidence.values()) <= min_confidence:  # I3: strict >, accept only when min > threshold
            return None
        cfg = _candidate_to_config(candidate)
    except Exception:
        return None

    slug = _slugify(cfg.name)
    if not slug:
        # Bank name produced an empty slug (e.g. all-non-ASCII). Don't persist
        # an unnameable file; return the config in-memory but skip the disk write.
        return cfg
    target = out_dir / f"{slug}.yaml"
    if target.exists():
        # I4: don't overwrite a previously-discovered config. Subsequent runs
        # should reuse the existing file (the orchestrator will load it via
        # load_bank_configs the next time).
        return cfg
    out_dir.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(cfg.model_dump(), sort_keys=False))
    return cfg

from pathlib import Path

import pytest

from bse.bank_config import autodiscover_bank, detect_bank, load_bank_configs
from bse.schemas import Page


def _page(text: str) -> Page:
    return Page(number=1, text=text, words=[], source="text_layer", confidence=1.0)


def test_load_bank_configs_returns_list(tmp_path: Path):
    cfg_dir = tmp_path / "banks"
    cfg_dir.mkdir()
    (cfg_dir / "demo.yaml").write_text("""
name: Demo Bank
aliases: []
detection:
  required_tokens: ["Demo"]
period:
  date_format: "%m/%d/%Y"
  period_anchors: {start: "Begin", end: "End"}
table:
  section_anchors: {transactions: ["T"]}
  columns:
    date: ["Date"]
    description: ["Description"]
    deposit: ["Dep"]
    withdrawal: ["Wd"]
    balance: []
  date_in_description: false
""")
    cfgs = load_bank_configs(cfg_dir)
    assert len(cfgs) == 1
    assert cfgs[0].name == "Demo Bank"


def test_load_real_ixonia_config():
    cfgs = load_bank_configs(Path("configs/banks"))
    names = [c.name for c in cfgs]
    assert "Ixonia Bank" in names


def test_detect_bank_matches_required_tokens():
    cfgs = load_bank_configs(Path("configs/banks"))
    p = _page("Ixonia Bank W1046 Marietta Ave. ixoniabank.com")
    assert detect_bank(p, cfgs).name == "Ixonia Bank"


def test_detect_bank_returns_none_when_no_match():
    cfgs = load_bank_configs(Path("configs/banks"))
    p = _page("Random Federal Credit Union Anytown")
    assert detect_bank(p, cfgs) is None


@pytest.mark.asyncio
async def test_autodiscover_persists_candidate(tmp_path: Path):
    out_dir = tmp_path / "banks" / "_autodiscovered"

    async def fake_llm(pages):
        from bse.schemas import BankConfigCandidate
        return BankConfigCandidate(
            name="Acme Federal",
            aliases=["Acme"],
            period_anchors={"start": "Opening", "end": "Closing"},
            date_format="%Y-%m-%d",
            section_anchors={"transactions": ["TRANSACTIONS"]},
            columns={"date": ["Date"], "description": ["Memo"],
                     "deposit": ["Credit"], "withdrawal": ["Debit"], "balance": []},
            currency_symbol="$",
            confidence={"name": 0.95, "period_anchors": 0.9,
                        "section_anchors": 0.85, "columns": 0.8},
        )

    cfg = await autodiscover_bank([_page("...")], llm_call=fake_llm, out_dir=out_dir)
    assert cfg is not None
    assert cfg.name == "Acme Federal"
    assert (out_dir / "acme-federal.yaml").exists()


@pytest.mark.asyncio
async def test_autodiscover_returns_none_on_low_confidence(tmp_path: Path):
    out_dir = tmp_path / "banks" / "_autodiscovered"

    async def fake_llm(pages):
        from bse.schemas import BankConfigCandidate
        return BankConfigCandidate(
            name="Mystery Bank",
            period_anchors={"start": "?", "end": "?"},
            date_format="?",
            section_anchors={"transactions": []},
            columns={"date": [], "description": [], "deposit": [], "withdrawal": [], "balance": []},
            confidence={"name": 0.3},
        )
    cfg = await autodiscover_bank([_page("...")], llm_call=fake_llm, out_dir=out_dir)
    assert cfg is None


@pytest.mark.asyncio
async def test_autodiscover_returns_none_on_llm_exception(tmp_path: Path):
    out_dir = tmp_path / "banks" / "_autodiscovered"

    async def raises(pages):
        raise RuntimeError("LLM unavailable")

    cfg = await autodiscover_bank([_page("...")], llm_call=raises, out_dir=out_dir)
    assert cfg is None


@pytest.mark.asyncio
async def test_autodiscover_returns_none_on_empty_confidence(tmp_path: Path):
    out_dir = tmp_path / "banks" / "_autodiscovered"

    async def empty_conf(pages):
        from bse.schemas import BankConfigCandidate
        return BankConfigCandidate(
            name="Mystery",
            period_anchors={"start": "?", "end": "?"},
            date_format="?",
            section_anchors={"transactions": []},
            columns={"date": [], "description": [], "deposit": [], "withdrawal": [], "balance": []},
            confidence={},  # explicitly empty
        )

    cfg = await autodiscover_bank([_page("...")], llm_call=empty_conf, out_dir=out_dir)
    assert cfg is None

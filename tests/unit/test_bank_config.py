from pathlib import Path

from bse.bank_config import load_bank_configs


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


from bse.bank_config import detect_bank
from bse.schemas import Page


def _page(text: str) -> Page:
    return Page(number=1, text=text, words=[], source="text_layer", confidence=1.0)


def test_detect_bank_matches_required_tokens():
    cfgs = load_bank_configs(Path("configs/banks"))
    p = _page("Ixonia Bank W1046 Marietta Ave.")
    assert detect_bank(p, cfgs).name == "Ixonia Bank"


def test_detect_bank_returns_none_when_no_match():
    cfgs = load_bank_configs(Path("configs/banks"))
    p = _page("Random Federal Credit Union Anytown")
    assert detect_bank(p, cfgs) is None

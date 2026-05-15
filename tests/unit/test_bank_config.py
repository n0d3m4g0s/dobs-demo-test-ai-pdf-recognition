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

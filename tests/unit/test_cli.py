from bse.cli import parse_args


def test_parse_extract_args():
    ns = parse_args(["extract", "foo.pdf"])
    assert ns.cmd == "extract"
    assert ns.pdf == "foo.pdf"
    assert ns.txt is None


def test_parse_extract_with_txt():
    ns = parse_args(["extract", "foo.pdf", "--txt", "bar.txt"])
    assert ns.txt == "bar.txt"


def test_parse_eval_args():
    ns = parse_args(["eval", "data/etalon.yaml"])
    assert ns.cmd == "eval"
    assert ns.etalon == "data/etalon.yaml"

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


def test_eval_default_no_html_fastpath_off():
    ns = parse_args(["eval", "x.yaml"])
    assert ns.no_html_fastpath is False


def test_eval_no_html_fastpath_flag():
    ns = parse_args(["eval", "x.yaml", "--no-html-fastpath"])
    assert ns.no_html_fastpath is True


def test_eval_no_html_fastpath_compat_batch():
    ns = parse_args(["eval", "x.yaml", "--batch", "--no-html-fastpath"])
    assert ns.batch is True
    assert ns.no_html_fastpath is True


def test_eval_cli_passes_no_html_fastpath_to_run_eval(monkeypatch):
    captured = {}

    def fake_run_eval(path, *, disable_html_fastpath=False):
        captured["disable_html_fastpath"] = disable_html_fastpath
        return {"aggregate": {}}

    monkeypatch.setattr("bse.eval.run_eval", fake_run_eval)
    from bse.cli import main
    main(["eval", "x.yaml", "--no-html-fastpath"])
    assert captured["disable_html_fastpath"] is True

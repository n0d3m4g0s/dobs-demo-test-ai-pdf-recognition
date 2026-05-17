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


def test_eval_batch_flag_warns_and_falls_back_to_live(monkeypatch, capsys):
    """--batch currently no-ops: warning on stderr, then live run_eval.

    Z.ai batch endpoint is server-side broken for chat models; until
    that's fixed we fall back to the live path rather than crashing.
    """
    called = {"run_eval": 0, "run_eval_via_batch": 0}

    def fake_run_eval(path, *, disable_html_fastpath=False):
        called["run_eval"] += 1
        return {"aggregate": {}}

    def fake_run_eval_via_batch(*a, **kw):
        called["run_eval_via_batch"] += 1
        return {"aggregate": {}}

    monkeypatch.setattr("bse.eval.run_eval", fake_run_eval)
    monkeypatch.setattr("bse.eval.run_eval_via_batch", fake_run_eval_via_batch)
    from bse.cli import main
    rc = main(["eval", "x.yaml", "--batch"])
    captured = capsys.readouterr()
    assert rc == 0
    assert called["run_eval"] == 1
    assert called["run_eval_via_batch"] == 0
    assert "--batch is currently a no-op" in captured.err

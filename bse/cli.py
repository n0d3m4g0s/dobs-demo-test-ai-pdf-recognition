"""CLI: python -m bse <cmd> ..."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="bse")
    sub = parser.add_subparsers(dest="cmd", required=True)

    ex = sub.add_parser("extract", help="Extract structured data from a PDF.")
    ex.add_argument("pdf", help="Path to PDF.")
    ex.add_argument("--txt", default=None, help="Optional path to OCR text.")

    ev = sub.add_parser("eval", help="Run evaluation against an etalon YAML.")
    ev.add_argument("etalon", help="Path to etalon YAML.")
    ev.add_argument(
        "--batch", action="store_true",
        help="Route header LLM calls through the Z.ai batch endpoint. "
             "Slower wall-clock (24h SLA) but cheaper for large bundles. "
             "Currently a no-op: Z.ai batch endpoint rejects all chat "
             "models on the SDK-required URL; falls back to the live "
             "path with a warning. See README known issues.",
    )
    ev.add_argument(
        "--no-html-fastpath", action="store_true",
        help="Disable HTML Balance Summary fast-path so header_llm runs "
             "through the LLM (and the batch endpoint, if --batch is set). "
             "Lowers metrics but exercises the full LLM path for verification.",
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(argv if argv is not None else sys.argv[1:])
    if ns.cmd == "extract":
        from bse import extract
        out = extract(ns.pdf, ns.txt)
        print(json.dumps(out, indent=2, default=str))
        return 0
    if ns.cmd == "eval":
        kw = {"disable_html_fastpath": ns.no_html_fastpath}
        if ns.batch:
            # KNOWN ISSUE: bse.batch and bse.eval.run_eval_via_batch are
            # in tree and unit-tested, but Z.ai server-side rejects every
            # chat model on /v1/chat/completions (the only URL zai-sdk
            # 0.2.2 allows). Flip the branch back when upstream ships a
            # fix; details in bse/batch.py docstring + spec Commit 2b.
            print(
                "warning: --batch is currently a no-op (Z.ai batch endpoint "
                "rejects all chat models on the SDK-required URL); falling "
                "back to the live path. See README known issues.",
                file=sys.stderr,
            )
        from bse.eval import run_eval
        report = run_eval(Path(ns.etalon), **kw)
        print(json.dumps(report, indent=2, default=str))
        return 0
    return 1

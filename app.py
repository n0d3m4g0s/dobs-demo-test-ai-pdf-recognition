"""Streamlit demo for the bank-statement extraction agent.

UI surfaces:
* Drop-zone for a PDF -> extract() -> reconciliation badge, transactions,
  per-statement JSON.
* Per-statement "Sum-of-transactions vs Summary" sanity table:
  shows whether deposits_total / withdrawals_total / counts in the
  parsed summary agree with the actual sum / count of extracted
  transactions. Reconciliation already enforces the balance equation,
  but this extra view catches mismatches between the bank's printed
  totals and the LLM-extracted transaction rows.
* PDF preview with bbox highlights (Phase 10.3).
* Trace tab driven by the structlog .jsonl file from .cache/runs/.
* Per-row "Re-extract" button hitting the vision LLM (Phase 10.4).
* Eval section -- runs bse.eval.run_eval against a chosen etalon YAML.
"""
from __future__ import annotations

import asyncio
import json
import tempfile
from decimal import Decimal
from pathlib import Path

import pandas as pd
import streamlit as st

from bse.eval import run_eval
from bse.orchestrator import make_live_agent

RUNS_DIR = Path(".cache/runs")


st.set_page_config(page_title="Bank Statement Extractor", layout="wide")
st.title("Bank Statement Extractor")

uploaded = st.file_uploader("Drop a PDF", type=["pdf"])


def _fmt_money(x) -> str:
    if x is None:
        return "-"
    try:
        return f"${Decimal(str(x)):,.2f}"
    except Exception:
        return str(x)


def _totals_check_df(stmt: dict) -> pd.DataFrame:
    """Build the deposits/withdrawals sanity table.

    Compares the summary's printed totals against the sum of extracted
    transactions, plus the deposits/withdrawals counts. Useful when the
    bank's summary block matched but transactions are missing a few rows
    (or vice versa), even though reconciliation passes.
    """
    txs = stmt.get("transactions") or []
    summary = stmt.get("summary") or {}

    def _dec(v) -> Decimal:
        if v in (None, ""):
            return Decimal(0)
        return Decimal(str(v))

    sum_dep = sum((_dec(t.get("deposit")) for t in txs), Decimal(0))
    sum_wdr = sum((_dec(t.get("withdrawal")) for t in txs), Decimal(0))
    n_dep = sum(1 for t in txs if t.get("deposit") not in (None, ""))
    n_wdr = sum(1 for t in txs if t.get("withdrawal") not in (None, ""))

    summary_dep = _dec(summary.get("deposits_total"))
    summary_wdr = _dec(summary.get("withdrawals_total"))
    summary_dep_n = int(summary.get("deposits_count") or 0)
    summary_wdr_n = int(summary.get("withdrawals_count") or 0)

    def _badge(delta: Decimal) -> str:
        if abs(delta) <= Decimal("0.01"):
            return f"{delta:,.2f} ✓"
        return f"{delta:,.2f} ⚠"

    def _int_badge(delta: int) -> str:
        return f"{delta:+d} {'✓' if delta == 0 else '⚠'}"

    return pd.DataFrame(
        [
            {
                "Metric": "Deposits ($)",
                "Summary": _fmt_money(summary_dep),
                "Σ transactions": _fmt_money(sum_dep),
                "Delta": _badge(sum_dep - summary_dep),
            },
            {
                "Metric": "Withdrawals ($)",
                "Summary": _fmt_money(summary_wdr),
                "Σ transactions": _fmt_money(sum_wdr),
                "Delta": _badge(sum_wdr - summary_wdr),
            },
            {
                "Metric": "# Deposits",
                "Summary": summary_dep_n,
                "Σ transactions": n_dep,
                "Delta": _int_badge(n_dep - summary_dep_n),
            },
            {
                "Metric": "# Withdrawals",
                "Summary": summary_wdr_n,
                "Σ transactions": n_wdr,
                "Delta": _int_badge(n_wdr - summary_wdr_n),
            },
        ]
    )


def _render_trace(md5: str) -> None:
    target = RUNS_DIR / f"{md5}.jsonl"
    if not target.exists():
        st.info(f"No trace yet at `{target}`.")
        return
    lines = [line for line in target.read_text().splitlines() if line.strip()]
    if not lines:
        st.info("Trace file is empty.")
        return
    rows = []
    for line in lines:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True)


def _render_pdf_preview(pdf_path: Path, stmt: dict, key: str) -> None:
    """Render the PDF on the left with annotation rectangles over each
    transaction whose source_bbox is known. Annotation API mirrors
    streamlit-pdf-viewer's signature."""
    try:
        from streamlit_pdf_viewer import pdf_viewer
    except Exception:  # pragma: no cover - optional dep at runtime
        st.warning("streamlit-pdf-viewer is not installed.")
        return
    annotations = []
    for tx in stmt.get("transactions") or []:
        bbox = tx.get("source_bbox")
        if not bbox:
            continue
        annotations.append({
            "page": int(bbox["page"]),
            "x": float(bbox["x"]),
            "y": float(bbox["y"]),
            "width": float(bbox["w"]),
            "height": float(bbox["h"]),
            "color": "red",
        })
    pdf_viewer(
        input=str(pdf_path), annotations=annotations,
        height=800, key=f"pdf_{key}",
    )


def _reprocess_row(pdf_path: Path, bbox: dict) -> dict | None:
    """Call into bse.extract_engine.reprocess_transaction synchronously."""
    from bse.extract_engine import reprocess_transaction
    from bse.llm import LLMClient
    try:
        client = LLMClient.from_env()
    except Exception as exc:  # missing API key, etc.
        st.error(f"Cannot build LLM client: {exc}")
        return None
    try:
        new_tx = asyncio.run(reprocess_transaction(
            pdf_path=pdf_path, bbox=bbox, llm=client,
        ))
    except Exception as exc:
        st.error(f"Reprocess failed: {exc}")
        return None
    return new_tx.model_dump(mode="json")


if uploaded is not None:
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(uploaded.read())
        pdf_path = Path(tmp.name)

    if st.button("Run extraction", type="primary"):
        with st.spinner("Extracting…"):
            agent = make_live_agent(cache_dir=Path(".cache/ir"))
            result = asyncio.run(agent.run(pdf_path))
        st.session_state["statements"] = [
            s.model_dump(mode="json") for s in result.statements
        ]
        st.session_state["document_md5"] = result.document_md5
        st.session_state["pdf_path"] = str(pdf_path)

    statements = st.session_state.get("statements")
    pdf_path_str = st.session_state.get("pdf_path")
    doc_md5 = st.session_state.get("document_md5")
    if statements and pdf_path_str:
        pdf_path = Path(pdf_path_str)

        for i, stmt in enumerate(statements, 1):
            account = stmt.get("account", {})
            period = account.get("period", {})
            recon = stmt.get("reconciliation", {})

            with st.expander(
                f"Statement {i}: account {account.get('account_last4') or '?'} • "
                f"{period.get('start')} → {period.get('end')}",
                expanded=(i == 1),
            ):
                left, right = st.columns([1, 1])
                with left:
                    _render_pdf_preview(pdf_path, stmt, key=f"s{i}")
                with right:
                    badge = (
                        "✓ Balanced"
                        if recon.get("ok")
                        else f"✗ Off by {recon.get('delta')}"
                    )
                    m1, m2 = st.columns(2)
                    m1.metric("Reconciliation", badge)
                    m2.metric("Transactions", len(stmt.get("transactions") or []))

                    st.subheader("Sum-of-transactions vs Summary")
                    st.dataframe(
                        _totals_check_df(stmt),
                        hide_index=True, use_container_width=True,
                    )

                    tab_tx, tab_json, tab_trace = st.tabs(
                        ["Transactions", "JSON", "Trace"],
                    )
                    with tab_tx:
                        df = pd.DataFrame(stmt.get("transactions") or [])
                        st.dataframe(df, use_container_width=True)
                        st.markdown("**Re-extract a row via vision LLM**")
                        for j, tx in enumerate(stmt.get("transactions") or []):
                            bbox = tx.get("source_bbox")
                            if not bbox:
                                continue
                            label = (
                                f"Row {j + 1}: {tx.get('date')} "
                                f"{tx.get('description', '')[:40]}"
                            )
                            if st.button(label, key=f"reproc_{i}_{j}"):
                                new = _reprocess_row(pdf_path, bbox)
                                if new is not None:
                                    stmt["transactions"][j] = new
                                    st.session_state["statements"] = statements
                                    st.rerun()
                    with tab_json:
                        st.code(
                            json.dumps(stmt, indent=2, default=str),
                            language="json",
                        )
                    with tab_trace:
                        if doc_md5:
                            _render_trace(doc_md5)
                        else:
                            st.info("No document md5 on the result -- trace unavailable.")

st.divider()
st.subheader("Evaluation")
etalon_path = st.text_input("Etalon YAML path", "data/ixonia_etalon.yaml")
disable_html = st.checkbox(
    "Disable HTML fast-path (force full LLM extraction)",
    value=False,
)
if st.button("Run eval"):
    p = Path(etalon_path)
    if not p.exists():
        st.error(f"Etalon not found: {p}")
    else:
        with st.spinner("Running eval…"):
            report = run_eval(p, disable_html_fastpath=disable_html)
        agg = report["aggregate"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Balance pass rate", f"{agg['balance_pass_rate']:.0%}")
        c2.metric("Summary match", f"{agg['summary_match_score']:.0%}")
        c3.metric("Tx count match", f"{agg['tx_count_match_rate']:.0%}")
        st.dataframe(
            pd.DataFrame(report["statements"]),
            use_container_width=True,
        )

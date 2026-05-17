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
import logging
import tempfile
import time
from decimal import Decimal
from pathlib import Path

import pandas as pd
import streamlit as st

from bse._streaming import LogCollector, StreamingRun
from bse.eval import run_eval
from bse.orchestrator import make_live_agent

RUNS_DIR = Path(".cache/runs")

# Single process-wide log collector attached to the bse logger tree.
# Keeps the last N records so UI re-renders can show recent activity.
if "log_collector" not in st.session_state:
    lc = LogCollector(maxlen=500, level=logging.INFO)
    lc.attach("bse")
    st.session_state["log_collector"] = lc
LOG: LogCollector = st.session_state["log_collector"]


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
                # All values stringified so Arrow doesn't see a mixed int/str
                # column ("Expected bytes, got int" otherwise).
                "Metric": "# Deposits",
                "Summary": str(summary_dep_n),
                "Σ transactions": str(n_dep),
                "Delta": _int_badge(n_dep - summary_dep_n),
            },
            {
                "Metric": "# Withdrawals",
                "Summary": str(summary_wdr_n),
                "Σ transactions": str(n_wdr),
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


def _render_live_logs(container, run_key: str) -> None:
    """Render the tail of LogCollector inside `container` (overwrites)."""
    records = LOG.records()
    tail = records[-50:] if len(records) > 50 else records
    container.code(
        "\n".join(tail) if tail else "(no logs yet)",
        language="log",
    )


def _stream_run(
    key: str, label: str, coro_factory,
):
    """Manage a StreamingRun under a session-state key.

    First click on the trigger button stores a fresh StreamingRun. While
    it's in flight, the page rerenders every ~1s with live logs and a Stop
    button. After it finishes the result/exception is kept in session
    state so subsequent renders can read it.
    """
    run: StreamingRun | None = st.session_state.get(key)
    placeholder_logs = st.empty()

    if run is None:
        if st.button(label, type="primary", key=f"start_{key}"):
            LOG.clear()
            st.session_state[key] = StreamingRun(coro_factory())
            st.rerun()
        return None

    if not run.done:
        col_a, col_b = st.columns([3, 1])
        col_a.info(f"⏳ {label.lower()} in progress…")
        if col_b.button("Stop", type="secondary", key=f"stop_{key}"):
            run.cancel()
            st.toast("Cancellation requested")
        with st.expander("Live logs", expanded=True):
            _render_live_logs(placeholder_logs, key)
        # Auto-refresh so logs catch up without manual reload.
        time.sleep(1.0)
        st.rerun()
        return None

    # Finished: surface result or error and let caller read state.
    if run.cancelled:
        st.warning(f"{label} cancelled.")
    elif run.exception is not None:
        st.error(f"{label} failed: {type(run.exception).__name__}: {run.exception}")
    with st.expander("Run logs", expanded=False):
        _render_live_logs(placeholder_logs, key)
    return run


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

    # Optional: pre-OCR'd text dump that skips the live GLM-OCR cascade.
    # Format like Azure prebuilt-document export; see _parse_ocr_txt_pages
    # in bse.ingest. No bbox coords on this path — Re-extract / PDF
    # highlights will be inactive for those statements.
    txt_uploaded = st.file_uploader(
        "Optional: prepared OCR text file (.txt)",
        type=["txt"],
        key="ocr_txt_uploader",
        help=(
            "Если у вас уже есть готовый OCR-дамп выписки (например от "
            "Azure prebuilt-document), приложите его сюда — pipeline "
            "пропустит live GLM-OCR. Bbox координат на этом пути нет, так "
            "что Re-extract row и подсветка в PDF недоступны."
        ),
    )
    txt_path: Path | None = None
    if txt_uploaded is not None:
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp_txt:
            tmp_txt.write(txt_uploaded.read())
            txt_path = Path(tmp_txt.name)

    def _extract_coro():
        agent = make_live_agent(cache_dir=Path(".cache/ir"))
        return agent.run(pdf_path, txt_path=txt_path)

    run = _stream_run("extract_run", "Run extraction", _extract_coro)
    if run is not None and run.done and run.result is not None:
        # Persist normalized results into session_state and drop the
        # StreamingRun so a click of "Run extraction" again starts fresh.
        result = run.result
        st.session_state["statements"] = [
            s.model_dump(mode="json") for s in result.statements
        ]
        st.session_state["document_md5"] = result.document_md5
        st.session_state["pdf_path"] = str(pdf_path)
        del st.session_state["extract_run"]
        st.rerun()

    statements = st.session_state.get("statements")
    pdf_path_str = st.session_state.get("pdf_path")
    doc_md5 = st.session_state.get("document_md5")
    if statements and pdf_path_str:
        pdf_path = Path(pdf_path_str)

        for i, stmt in enumerate(statements, 1):
            account = stmt.get("account", {})
            period = account.get("period", {})
            recon = stmt.get("reconciliation", {})

            # Все expanders по умолчанию свёрнуты: с 10 statement'ами в bundle
                # одновременный рендер 10 pdf_viewer + 10 transactions tables
                # (1600+ строк суммарно) кладёт WebSocket (keepalive ping
                # timeout, AssertionError в websockets.drain). Открываются
                # по клику пользователя — только тогда грузится тяжёлый
                # контент.
            recon_status = "✓" if recon.get("ok") else "✗"
            with st.expander(
                f"{recon_status} Statement {i}: "
                f"account {account.get('account_last4') or '?'} • "
                f"{period.get('start')} → {period.get('end')} • "
                f"{len(stmt.get('transactions') or [])} txs",
                expanded=False,
            ):
                badge = (
                    "✓ Balanced"
                    if recon.get("ok")
                    else f"✗ Off by {recon.get('delta')}"
                )
                m1, m2, m3 = st.columns(3)
                m1.metric("Reconciliation", badge)
                m2.metric("Transactions", len(stmt.get("transactions") or []))
                # На сколько bbox удалось привязать (для понимания доступности
                # Re-extract / подсветки).
                rows_with_bbox = sum(
                    1 for t in (stmt.get("transactions") or [])
                    if t.get("source_bbox")
                )
                total_txs = len(stmt.get("transactions") or [])
                m3.metric(
                    "Rows with bbox",
                    f"{rows_with_bbox}/{total_txs}" if total_txs else "0/0",
                )

                st.markdown("**Sum-of-transactions vs Summary**")
                st.dataframe(
                    _totals_check_df(stmt),
                    hide_index=True, use_container_width=True,
                )

                tab_tx, tab_pdf, tab_json, tab_trace = st.tabs(
                    ["Transactions", "PDF preview", "JSON", "Trace"],
                )
                with tab_tx:
                    txs_list = stmt.get("transactions") or []
                    df = pd.DataFrame(txs_list)
                    # Конвертация всех Decimal-полей в строки —
                    # Arrow не умеет переваривать смешанные типы.
                    for col in df.columns:
                        if df[col].dtype == object:
                            df[col] = df[col].astype(str)
                    st.dataframe(df, use_container_width=True)

                    if not txs_list:
                        pass
                    elif rows_with_bbox == 0:
                        st.caption(
                            "Re-extract row via vision LLM is unavailable "
                            "for this statement — source bbox coordinates "
                            "were not attached to any transaction "
                            "(text-layer PDF without word coordinates "
                            "or OCR region pairing failed)."
                        )
                    else:
                        st.markdown(
                            f"**Re-extract a row via vision LLM** "
                            f"({rows_with_bbox}/{total_txs} rows have "
                            f"bbox coordinates)"
                        )
                        for j, tx in enumerate(txs_list):
                            bbox = tx.get("source_bbox")
                            if not bbox:
                                continue
                            label = (
                                f"🔄 Row {j + 1}: {tx.get('date')} "
                                f"{(tx.get('description') or '')[:40]}"
                            )
                            if st.button(
                                label, key=f"reproc_{i}_{j}",
                                type="secondary",
                            ):
                                with st.spinner(
                                    f"Re-extracting row {j + 1}…",
                                ):
                                    new = _reprocess_row(pdf_path, bbox)
                                if new is not None:
                                    stmt["transactions"][j] = new
                                    st.session_state["statements"] = statements
                                    st.rerun()
                with tab_pdf:
                    # PDF preview грузит весь PDF в base64 в DOM —
                    # рендерим только по явному запросу. Иначе bundle
                    # из 10 statement'ов = 10× ~75 MB через WebSocket
                    # = keepalive ping fail.
                    show_key = f"show_pdf_{i}"
                    if not st.session_state.get(show_key):
                        st.caption(
                            "PDF preview не показан автоматически "
                            "(весь файл загружается в DOM). Нажмите "
                            "кнопку чтобы показать."
                        )
                        if st.button(
                            "Show PDF preview",
                            key=f"btn_show_pdf_{i}",
                        ):
                            st.session_state[show_key] = True
                            st.rerun()
                    else:
                        _render_pdf_preview(pdf_path, stmt, key=f"s{i}")
                        if st.button(
                            "Hide PDF preview",
                            key=f"btn_hide_pdf_{i}",
                        ):
                            st.session_state[show_key] = False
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
                        st.info(
                            "No document md5 on the result — "
                            "trace unavailable."
                        )

st.divider()
st.subheader("Evaluation")
st.caption(
    "Загрузите свой etalon YAML или укажите путь к серверному файлу. "
    "Etalon — это список statement'ов с эталонными значениями account_last4, "
    "period, summary; eval сверяет с ним результат экстракции."
)

etalon_tab_upload, etalon_tab_path = st.tabs(["Upload YAML", "Server path"])
etalon_source: Path | None = None
with etalon_tab_upload:
    etalon_upload = st.file_uploader(
        "Drop a *.yaml file",
        type=["yaml", "yml"],
        key="etalon_uploader",
    )
    if etalon_upload is not None:
        # Persist uploaded YAML to a temp file so run_eval (which reads from
        # disk) can consume it. Stored in session_state so a rerun without
        # re-uploading still finds the file.
        tmp_path = Path(tempfile.gettempdir()) / f"etalon_{etalon_upload.name}"
        tmp_path.write_bytes(etalon_upload.read())
        st.session_state["etalon_upload_path"] = str(tmp_path)
    if "etalon_upload_path" in st.session_state:
        etalon_source = Path(st.session_state["etalon_upload_path"])
        st.caption(f"Using uploaded file: `{etalon_source}`")

with etalon_tab_path:
    etalon_path_str = st.text_input(
        "Server-side path",
        "data/ixonia_etalon.yaml",
        key="etalon_path",
    )
    if etalon_path_str and not etalon_source:
        etalon_source = Path(etalon_path_str)

if etalon_source and etalon_source.exists():
    try:
        import yaml as _yaml
        rows = _yaml.safe_load(etalon_source.read_text()) or []
        if rows:
            st.markdown(f"**Etalon preview** ({len(rows)} statement(s))")
            # Flatten {summary: {...}} into top-level columns for readability.
            flat_rows = []
            for r in rows:
                flat = {k: v for k, v in r.items() if k != "summary"}
                if isinstance(r.get("summary"), dict):
                    flat.update({f"summary.{k}": v for k, v in r["summary"].items()})
                flat_rows.append(flat)
            st.dataframe(
                pd.DataFrame(flat_rows),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.warning("Etalon file is empty.")
    except Exception as exc:
        st.error(f"Failed to parse etalon YAML: {exc}")
elif etalon_source:
    st.error(f"Etalon not found at: `{etalon_source}`")

disable_html = st.checkbox(
    "Disable HTML fast-path (force full LLM extraction)",
    value=False,
)

if etalon_source and etalon_source.exists():
    async def _eval_coro():
        # run_eval is sync but spawns its own subprocesses for extract();
        # wrap in a thread so cancel() works.
        return await asyncio.to_thread(
            run_eval, etalon_source, disable_html_fastpath=disable_html,
        )

    eval_run = _stream_run("eval_run", "Run eval", _eval_coro)
    if eval_run is not None and eval_run.done and eval_run.result is not None:
        report = eval_run.result
        agg = report["aggregate"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Balance pass rate", f"{agg['balance_pass_rate']:.0%}")
        c2.metric("Summary match", f"{agg['summary_match_score']:.0%}")
        c3.metric("Tx count match", f"{agg['tx_count_match_rate']:.0%}")
        st.dataframe(
            pd.DataFrame(report["statements"]),
            use_container_width=True,
        )
        if st.button("Clear eval result", key="clear_eval"):
            del st.session_state["eval_run"]
            st.rerun()

"""Evaluation harness."""
from __future__ import annotations

import contextlib
import json
import logging
import os
from decimal import Decimal
from pathlib import Path

import yaml

from bse.schemas import Summary


@contextlib.contextmanager
def _html_fastpath_env(disabled: bool):
    """Toggle BSE_DISABLE_HTML_FASTPATH for the duration of the block.

    The env var is read by extract_engine's fast-path checks; we set it
    here rather than re-threading the flag through every closure. The
    finally clause guarantees it's popped even on exception, so test
    runs and back-to-back CLI invocations don't see leaked state.

    Assumes a single eval invocation per process. Concurrent calls (e.g.
    asyncio.gather of two run_eval_via_batch's with different values)
    would race on the env var; we don't support that today.
    """
    if not disabled:
        yield
        return
    os.environ["BSE_DISABLE_HTML_FASTPATH"] = "1"
    try:
        yield
    finally:
        os.environ.pop("BSE_DISABLE_HTML_FASTPATH", None)

logger = logging.getLogger(__name__)

# Tolerance for Decimal-field comparison against ground truth. Mirrors the
# Statement._reconcile validator (schemas.py): both treat differences up to
# and including 0.01 as a match, so a statement that passes reconciliation
# is also reported as matching its etalon row when the only delta is
# rounding-level.
_TOL = Decimal("0.01")


def compare_summary(predicted: Summary, ground: dict) -> list[dict]:
    """Field-by-field comparison. ground may omit fields (e.g. beginning_balance)."""
    fields = [
        "beginning_balance", "ending_balance",
        "deposits_total", "deposits_count",
        "withdrawals_total", "withdrawals_count",
    ]
    out: list[dict] = []
    for f in fields:
        if f not in ground:
            out.append({"field": f, "match": None, "predicted": getattr(predicted, f),
                        "ground": None})
            continue
        p = getattr(predicted, f)
        g = ground[f]
        if isinstance(p, Decimal):
            match = abs(p - Decimal(str(g))) <= _TOL
        else:
            match = int(p) == int(g)
        out.append({"field": f, "match": match, "predicted": p, "ground": g})
    return out


def summary_match_score(diff: list[dict]) -> float:
    scored = [d for d in diff if d["match"] is not None]
    if not scored:
        return 0.0
    return sum(1 for d in scored if d["match"]) / len(scored)


def _extract_fn(pdf_path: str) -> dict | list[dict]:
    """Indirection point so tests can stub extraction without invoking LLMs."""
    from bse import extract
    return extract(pdf_path)


def _find_target(extracted, account_last4: str, period_start: str) -> dict | None:
    """Locate the extracted statement that matches the etalon entry.

    First tries exact (last4, period_start) match. If none found, falls
    back to a period-only match when extracted's last4 is missing (None)
    AND there is exactly one extracted statement with that period — this
    handles cases where OCR redacted the account number entirely and our
    segmentation left last4=None. We do NOT match across two known but
    different last4 values: mismatched accounts stay unfound.
    """
    if isinstance(extracted, dict):
        candidates = [extracted]
    else:
        candidates = extracted
    for s in candidates:
        if (str(s["account"].get("account_last4")) == account_last4
                and str(s["account"]["period"]["start"]) == period_start):
            return s
    same_period_blank_last4 = [
        s for s in candidates
        if str(s["account"]["period"]["start"]) == period_start
        and s["account"].get("account_last4") in (None, "")
    ]
    if len(same_period_blank_last4) == 1:
        return same_period_blank_last4[0]
    return None


def _score_one(entry: dict, target: dict | None) -> dict:
    if target is None:
        return {
            "statement_id": entry["statement_id"],
            "found": False,
            "balance_pass": False,
            "summary_diff": [],
            "tx_count_predicted": None,
            "tx_count_etalon": entry.get("total_transactions"),
            "tx_count_match": False,
        }
    pred_summary = Summary.model_validate(target["summary"])
    summary_diff = compare_summary(pred_summary, entry["summary"])
    balance_pass = target["reconciliation"]["ok"]
    tx_count_predicted = len(target.get("transactions", []))
    tx_count_etalon = entry.get("total_transactions")
    tx_count_match = (
        tx_count_etalon is not None and tx_count_predicted == int(tx_count_etalon)
    )
    return {
        "statement_id": entry["statement_id"],
        "found": True,
        "balance_pass": balance_pass,
        "summary_diff": summary_diff,
        "tx_count_predicted": tx_count_predicted,
        "tx_count_etalon": tx_count_etalon,
        "tx_count_match": tx_count_match,
        "reconciliation_delta": target["reconciliation"].get("delta"),
    }


def run_eval(etalon_path: Path, *, disable_html_fastpath: bool = False) -> dict:
    with _html_fastpath_env(disable_html_fastpath):
        rows = yaml.safe_load(etalon_path.read_text())
        by_pdf: dict[str, list[dict]] = {}
        for r in rows:
            by_pdf.setdefault(r["pdf"], []).append(r)

        statement_reports: list[dict] = []
        for pdf, entries in by_pdf.items():
            extracted = _extract_fn(pdf)
            for entry in entries:
                target = _find_target(
                    extracted,
                    account_last4=str(entry["account_last4"]),
                    period_start=str(entry["period_start"]),
                )
                statement_reports.append(_score_one(entry, target))

        total = len(statement_reports)
        balance_ok = sum(1 for r in statement_reports if r["balance_pass"])
        field_diffs = [d for r in statement_reports for d in r["summary_diff"]
                       if d["match"] is not None]
        summary_score = (sum(1 for d in field_diffs if d["match"]) / len(field_diffs)
                         if field_diffs else 0.0)
        tx_count_match = sum(1 for r in statement_reports if r.get("tx_count_match"))
        return {
            "statements": statement_reports,
            "aggregate": {
                "balance_pass_rate": balance_ok / total if total else 0.0,
                "summary_match_score": summary_score,
                "tx_count_match_rate": tx_count_match / total if total else 0.0,
                "n_statements": total,
            },
        }


# -- Batch path --------------------------------------------------------------
#
# `run_eval_via_batch` precomputes one header LLM call per
# StatementSpan that lacks an HTML Balance Summary, via the Z.ai batch
# endpoint. The remaining pipeline (ingest, segmentation, transaction
# extraction, reconciliation) is unchanged -- the wrapped header_llm
# closure consults the precomputed cache before hitting the live API.
#
# Note: this path is meant for offline eval runs (single bundle, many
# headers); batch SLA is up to 24h, so it's not appropriate for
# interactive `bse extract`.


def _build_header_jobs(
    spans_by_pdf: dict[str, list], text_model: str,
    *,
    disable_html_fastpath: bool = False,
) -> tuple[list, dict[str, str]]:
    """For each span that has no HTML Balance Summary, build a BatchJob.

    Returns (jobs, signature_by_custom_id) where signature_by_custom_id
    maps each batch job's custom_id to a stable span signature used by
    the wrapped header_llm to look up the response.

    When ``disable_html_fastpath`` is True the HTML Balance Summary skip
    is bypassed: every span produces a job, exercising the live LLM (or
    batch endpoint) even on bundles where the deterministic HTML
    extractor would have answered first.
    """
    from bse.batch import BatchJob, header_span_signature
    from bse.extract_engine import _build_header_prompt, extract_summary_from_html
    from bse.orchestrator import _HeaderResponse

    # ZAI_BATCH_MODEL overrides the batch-job body model when the live
    # Z.ai batch endpoint hasn't whitelisted text_model yet. Default
    # falls through to the live-call model.
    batch_model = os.environ.get("ZAI_BATCH_MODEL") or text_model

    schema = _HeaderResponse.model_json_schema()
    system_hint = (
        "Reply with a single JSON object that matches this schema exactly. "
        "No prose, no markdown fences, no commentary -- just the JSON object.\n"
        f"Schema: {json.dumps(schema)}"
    )
    jobs: list = []
    signature_by_custom_id: dict[str, str] = {}
    seen_signatures: set[str] = set()
    for pdf, spans in spans_by_pdf.items():
        for idx, span in enumerate(spans):
            if not disable_html_fastpath and extract_summary_from_html(span) is not None:
                continue
            sig = header_span_signature(pdf, span.account_last4, span.period_start)
            if sig in seen_signatures:
                continue
            seen_signatures.add(sig)
            custom_id = f"hdr-{idx}-{abs(hash(sig)) & 0xFFFFFFFF:08x}"
            prompt = _build_header_prompt(span, bank_config=None)
            jobs.append(BatchJob(
                custom_id=custom_id,
                body={
                    "model": batch_model,
                    "messages": [
                        {"role": "system", "content": system_hint},
                        {"role": "user", "content": prompt},
                    ],
                    "response_format": {"type": "json_object"},
                },
            ))
            signature_by_custom_id[custom_id] = sig
    return jobs, signature_by_custom_id


async def run_eval_via_batch(
    etalon_path: Path, *, disable_html_fastpath: bool = False,
) -> dict:
    """Same metrics as `run_eval` but routes header LLM calls through the
    Z.ai batch endpoint instead of live async polling.

    KNOWN ISSUE (2026-05-17): currently unreachable from CLI. `bse eval
    --batch` falls back to `run_eval` with a warning because Z.ai
    server-side rejects chat models on the SDK-required URL. See module
    `bse.batch` docstring for details. Code stays so the fix is one line
    in `bse/cli.py` when upstream ships a workaround.

    Useful for evaluating large bundles when the batch discount and
    relaxed rate limits matter more than wall-time latency. Falls back to
    the live path for spans whose deterministic HTML summary already
    works (no batch job needed).

    When ``disable_html_fastpath`` is True, the HTML Balance Summary /
    transactions short-circuits are bypassed throughout the pipeline
    (eval + extract_engine). This is the only way to exercise the real
    Z.ai batch endpoint on bundles where every span has an HTML summary
    (which would otherwise produce zero header_jobs).
    """
    from bse.batch import header_span_signature, submit_and_wait
    from bse.ingest import ingest_document
    from bse.llm import LLMClient
    from bse.orchestrator import _HeaderResponse, make_live_agent
    from bse.segment import segment_bundle

    with _html_fastpath_env(disable_html_fastpath):
        rows = yaml.safe_load(etalon_path.read_text())
        pdfs = sorted({r["pdf"] for r in rows})

        client = LLMClient.from_env()

        # Pre-ingest + segment every PDF so we know which spans need header
        # batching. ingest_document is sync and cached on disk; segment_bundle
        # is async-pure (deterministic anchors) when llm_fallback is None.
        spans_by_pdf: dict[str, list] = {}
        for pdf in pdfs:
            doc = ingest_document(Path(pdf), cache_dir=Path(".cache/ir"))
            spans = await segment_bundle(doc, llm_fallback=None)
            spans_by_pdf[pdf] = spans

        jobs, sig_by_id = _build_header_jobs(
            spans_by_pdf, text_model=client.text_model,
            disable_html_fastpath=disable_html_fastpath,
        )
        logger.info(
            "run_eval_via_batch ingested pdfs=%d spans=%d header_jobs=%d",
            len(pdfs), sum(len(s) for s in spans_by_pdf.values()), len(jobs),
        )

        header_cache: dict[str, _HeaderResponse] = {}
        if jobs:
            results = submit_and_wait(client.zai(), jobs, completion_window="24h")
            for custom_id, sig in sig_by_id.items():
                res = results.get(custom_id)
                if res is None or res.content is None:
                    logger.warning(
                        "run_eval_via_batch missing batch result custom_id=%s sig=%s",
                        custom_id, sig,
                    )
                    continue
                try:
                    header_cache[sig] = _HeaderResponse.model_validate_json(res.content)
                except Exception as ve:
                    logger.warning(
                        "run_eval_via_batch invalid batch reply custom_id=%s err=%s",
                        custom_id, ve,
                    )

        # Build a live agent and wrap its header_llm with a cache lookup. If
        # the cache has a hit, the wrapper short-circuits the live call; on
        # miss it falls through.
        agent = make_live_agent(cache_dir=Path(".cache/ir"))

        # Stash the cache on the agent so the per-statement closure can see
        # it. We can't easily re-thread header_llm; instead we wrap
        # `extract_fn` to inject a cached header when one matches.
        from bse.extract_engine import extract_statement
        from bse.schemas import Statement

        original_extract_fn = agent.extract_fn

        async def cached_extract_fn(span) -> Statement:
            # Match the span to a cached header by signature; iterate over
            # all known signatures since the span's pdf isn't on the span
            # object. Match on (account_last4, period_start).
            for pdf, spans in spans_by_pdf.items():
                for s in spans:
                    if s is span or (
                        s.account_last4 == span.account_last4
                        and s.period_start == span.period_start
                        and len(s.pages) == len(span.pages)
                    ):
                        sig = header_span_signature(pdf, span.account_last4, span.period_start)
                        cached = header_cache.get(sig)
                        if cached is not None:
                            async def header_from_cache(_prompt: str):
                                return cached.account, cached.summary
                            # extract_summary_from_html still wins inside
                            # extract_statement when it returns non-None,
                            # which is the common case. The cached header is
                            # only consulted for spans we batched.
                            return await extract_statement(
                                span, bank_config=None,
                                header_llm=header_from_cache,
                                window_llm=_unused_window_llm,
                                vision_repair_fn=None,
                            )
            return await original_extract_fn(span)

        async def _unused_window_llm(_prompt: str):
            # The HTML fast-path almost always supplies transactions; if it
            # doesn't, return [] so reconciliation logs a delta rather than
            # silently invoking a live LLM during a "batch" run.
            return []

        agent.extract_fn = cached_extract_fn  # type: ignore[assignment]

        # Run extraction sequentially per PDF (sync over async via the same
        # entry point that `bse extract` uses).
        by_pdf_results: dict[str, list[dict]] = {}
        for pdf in pdfs:
            result = await agent.run(pdf)
            by_pdf_results[pdf] = [s.model_dump(mode="json") for s in result.statements]

        # Score against the etalon using the same logic as `run_eval`.
        by_pdf_entries: dict[str, list[dict]] = {}
        for r in rows:
            by_pdf_entries.setdefault(r["pdf"], []).append(r)

        statement_reports: list[dict] = []
        for pdf, entries in by_pdf_entries.items():
            extracted = by_pdf_results.get(pdf, [])
            for entry in entries:
                target = _find_target(
                    extracted,
                    account_last4=str(entry["account_last4"]),
                    period_start=str(entry["period_start"]),
                )
                statement_reports.append(_score_one(entry, target))

        total = len(statement_reports)
        balance_ok = sum(1 for r in statement_reports if r["balance_pass"])
        field_diffs = [d for r in statement_reports for d in r["summary_diff"]
                       if d["match"] is not None]
        summary_score = (sum(1 for d in field_diffs if d["match"]) / len(field_diffs)
                         if field_diffs else 0.0)
        tx_count_match = sum(1 for r in statement_reports if r.get("tx_count_match"))

        return {
            "statements": statement_reports,
            "aggregate": {
                "balance_pass_rate": balance_ok / total if total else 0.0,
                "summary_match_score": summary_score,
                "tx_count_match_rate": tx_count_match / total if total else 0.0,
                "n_statements": total,
                "batch": True,
            },
        }

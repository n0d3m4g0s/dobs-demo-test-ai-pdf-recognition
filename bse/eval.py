"""Evaluation harness."""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import yaml

from bse.schemas import Summary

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


def run_eval(etalon_path: Path) -> dict:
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

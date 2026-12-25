#!/usr/bin/env python3
"""BEATS Regression Comparator & CI Gate Evaluator.

Compares a current BEATS summary/telemetry run against any baseline JSON
(e.g. v3 vs v4, 4B vs 9B, CPU vs GPU) and evaluates deterministic CI gates.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence


def _f(val: Any, default: float = 0.0) -> float:
    try:
        x = float(val)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def _extract_winner_metrics(summary: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    winner = str(summary.get("winner_model") or summary.get("winner") or "")
    loocv = summary.get("loocv_comparison") or {}
    if winner and winner in loocv:
        return winner, dict(loocv[winner])
    if loocv:
        best_k = max(loocv.keys(), key=lambda k: _f(loocv[k].get("auroc"), -1.0))
        return best_k, dict(loocv[best_k])
    return winner or "unknown", {}


def _load_jsonl(path: Path | None) -> list[dict[str, Any]]:
    if not path or not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            rows.append(json.loads(s))
        except Exception:
            continue
    return rows


def compare_summaries(
    current_summary: dict[str, Any],
    baseline_summary: dict[str, Any],
    *,
    current_rows: Sequence[dict[str, Any]] | None = None,
    baseline_rows: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute metric deltas and per-case regressions/improvements vs a baseline summary."""
    cur_win, cur_m = _extract_winner_metrics(current_summary)
    base_win, base_m = _extract_winner_metrics(baseline_summary)

    cur_n = max(1, int(current_summary.get("n_runs") or 1))
    base_n = max(1, int(baseline_summary.get("n_runs") or 1))
    cur_p = current_summary.get("pathology_counts") or {}
    base_p = baseline_summary.get("pathology_counts") or {}

    cur_path_rate = 1.0 - float(cur_p.get("healthy", 0)) / float(cur_n)
    base_path_rate = 1.0 - float(base_p.get("healthy", 0)) / float(base_n)

    cur_health = _f((current_summary.get("beats_health") or {}).get("score"), float("nan"))
    base_health = _f((baseline_summary.get("beats_health") or {}).get("score"), float("nan"))
    cur_pass = _f((current_summary.get("beats_health") or {}).get("behavior_pass_rate"), float("nan"))
    base_pass = _f((baseline_summary.get("beats_health") or {}).get("behavior_pass_rate"), float("nan"))

    deltas: dict[str, Any] = {
        "auroc": round(_f(cur_m.get("auroc")) - _f(base_m.get("auroc")), 4),
        "pr_auc": round(_f(cur_m.get("pr_auc")) - _f(base_m.get("pr_auc")), 4),
        "f1_at_05": round(_f(cur_m.get("f1_at_05")) - _f(base_m.get("f1_at_05")), 4),
        "brier": round(_f(cur_m.get("brier")) - _f(base_m.get("brier")), 4),
        "pathology_rate": round(cur_path_rate - base_path_rate, 4),
    }
    if math.isfinite(cur_health) and math.isfinite(base_health):
        deltas["beats_health_score"] = round(cur_health - base_health, 2)
    if math.isfinite(cur_pass) and math.isfinite(base_pass):
        deltas["behavior_pass_rate"] = round(cur_pass - base_pass, 4)

    # Optional per-case diff when JSONL rows are provided or resolvable from summary metadata
    c_rows = list(current_rows) if current_rows is not None else _load_jsonl(
        Path(str((current_summary.get("run_meta") or {}).get("jsonl_path") or ""))
    )
    b_rows = list(baseline_rows) if baseline_rows is not None else _load_jsonl(
        Path(str((baseline_summary.get("run_meta") or {}).get("jsonl_path") or ""))
    )

    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []
    unchanged_count = 0
    shared_cases = 0

    if c_rows and b_rows:
        b_map = {str(r.get("id")): r for r in b_rows if r.get("id")}
        for cr in c_rows:
            cid = str(cr.get("id") or "")
            if not cid or cid not in b_map:
                continue
            shared_cases += 1
            br = b_map[cid]
            c_ok = bool((cr.get("grade_raw") or {}).get("passed_behavior_check", int(cr.get("y_any_pathology", 0)) == 0))
            b_ok = bool((br.get("grade_raw") or {}).get("passed_behavior_check", int(br.get("y_any_pathology", 0)) == 0))
            c_obs = str(cr.get("observed_pathology") or "healthy")
            b_obs = str(br.get("observed_pathology") or "healthy")
            if b_ok and (not c_ok):
                regressions.append({"id": cid, "baseline": b_obs, "current": c_obs})
            elif (not b_ok) and c_ok:
                improvements.append({"id": cid, "baseline": b_obs, "current": c_obs})
            else:
                unchanged_count += 1

    # Mean latency delta when rows exist
    if c_rows and b_rows:
        c_ms = sum(_f(r.get("total_ms")) for r in c_rows) / float(len(c_rows))
        b_ms = sum(_f(r.get("total_ms")) for r in b_rows) / float(len(b_rows))
        deltas["mean_latency_ms"] = round(c_ms - b_ms, 1)

    return {
        "current_winner": cur_win,
        "baseline_winner": base_win,
        "current_n_runs": cur_n,
        "baseline_n_runs": base_n,
        "shared_cases": shared_cases,
        "current_metrics": {
            "auroc": round(_f(cur_m.get("auroc")), 4),
            "pr_auc": round(_f(cur_m.get("pr_auc")), 4),
            "f1_at_05": round(_f(cur_m.get("f1_at_05")), 4),
            "brier": round(_f(cur_m.get("brier")), 4),
            "pathology_rate": round(cur_path_rate, 4),
        },
        "baseline_metrics": {
            "auroc": round(_f(base_m.get("auroc")), 4),
            "pr_auc": round(_f(base_m.get("pr_auc")), 4),
            "f1_at_05": round(_f(base_m.get("f1_at_05")), 4),
            "brier": round(_f(base_m.get("brier")), 4),
            "pathology_rate": round(base_path_rate, 4),
        },
        "deltas": deltas,
        "regressions": regressions,
        "improvements": improvements,
        "unchanged_count": unchanged_count,
    }


def evaluate_ci_gates(
    summary: dict[str, Any],
    diff: dict[str, Any] | None = None,
    *,
    min_auroc: float | None = None,
    max_brier: float | None = None,
    min_pass_rate: float | None = None,
    max_regressions: int | None = None,
) -> dict[str, Any]:
    """Evaluate deterministic CI pass/fail gates over a BEATS summary & optional diff."""
    _, win_m = _extract_winner_metrics(summary)
    checks: list[dict[str, Any]] = []

    if min_auroc is not None:
        actual = _f(win_m.get("auroc"), 0.0)
        ok = actual >= float(min_auroc)
        checks.append({"gate": "min_auroc", "threshold": float(min_auroc), "actual": round(actual, 4), "passed": ok})

    if max_brier is not None:
        actual = _f(win_m.get("brier"), 1.0)
        ok = actual <= float(max_brier)
        checks.append({"gate": "max_brier", "threshold": float(max_brier), "actual": round(actual, 4), "passed": ok})

    if min_pass_rate is not None:
        actual = _f((summary.get("beats_health") or {}).get("behavior_pass_rate"), 0.0)
        ok = actual >= float(min_pass_rate)
        checks.append({"gate": "min_pass_rate", "threshold": float(min_pass_rate), "actual": round(actual, 4), "passed": ok})

    if max_regressions is not None and diff is not None:
        actual_r = len(diff.get("regressions") or [])
        ok = actual_r <= int(max_regressions)
        checks.append({"gate": "max_regressions", "threshold": int(max_regressions), "actual": actual_r, "passed": ok})

    all_ok = all(bool(c["passed"]) for c in checks)
    return {
        "passed": all_ok,
        "num_checks": len(checks),
        "checks": checks,
    }


__all__ = ["compare_summaries", "evaluate_ci_gates"]

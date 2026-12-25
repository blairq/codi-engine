#!/usr/bin/env python3
"""4B CPU Behavioral & Epistemic Study Runner, Pure-NumPy Modeler & SVG Dashboard.

Runs the standardized 4B diagnostic benchmark strictly on CPU (ZERO GPU usage),
collects full epistemic + behavioral telemetry (with optional paired unconstrained
loop passes), fits and cross-validates four unified mathematical pathology models
(M1..M4) via exact Leave-One-Out CV in pure NumPy, saves a cloned v4 calibration
artifact, and renders 4 publication-quality vector SVGs + a self-contained
interactive HTML dashboard.
"""
from __future__ import annotations

import os

# STRICT RULE: Force ZERO GPU usage before importing numpy/torch/codi_runtime.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import copy
import datetime as _dt
import html
import inspect
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))


from codi_runtime.epistemic import (
    BEH_FEATURE_NAMES as LEAN_BEH_FEATURES,
    EpistemicCalibration,
    GEOM_FEATURE_NAMES as LEAN_GEOM_FEATURES,
    INTERACTION_FEATURE_NAMES as LEAN_INTER_FEATURES,
    UNIFIED_FEATURE_NAMES as LEAN_14_FEATURES,
    audit_model_weaknesses,
    build_unified_feature_vector,
    classify_route_family,
    fit_route_stats,
)

# ---------------------------------------------------------------------------
# Constants: Features, Interactions, Targets, Palette
# ---------------------------------------------------------------------------
LEAN_FEATURES_LIST: list[str] = list(LEAN_14_FEATURES)
MODEL_ORDER: list[str] = [
    "M1_geometric_v3",
    "M2_legacy_25f",
    "M3_lean14_mondrian",
    "M4_multihead_v41_auto",
]

GEOMETRIC_FEATURES: list[str] = [
    "r_perp_raw",
    "d_maha_cls",
    "s_max",
    "delta_g",
    "rho_max",
    "kappa_max",
    "k_steps_used",
    "h_tok_0",
    "h_payload",
    "h_value",
]

BEHAVIORAL_FEATURES: list[str] = [
    "h_mean",
    "h_slope",
    "ngram_repeat_ratio",
    "param_repeat_count",
    "schema_interventions",
    "schema_intervention_rate",
    "think_ratio",
    "len_ratio",
    "hit_max_tokens",
    "grounding_violations",
]

ALL_BASE_FEATURES: list[str] = GEOMETRIC_FEATURES + BEHAVIORAL_FEATURES

M1_FEATURES: list[str] = [
    "r_perp_raw",
    "d_maha_cls",
    "s_max",
    "delta_g",
    "rho_max",
    "kappa_max",
    "h_payload",
]

INTERACTION_FEATURES: list[str] = [
    "runaway_loop",
    "overthink_exhaust",
    "ood_schema_thrash",
    "late_entropy_climb",
    "ungrounded_fab",
]

M3_FEATURES: list[str] = ALL_BASE_FEATURES + INTERACTION_FEATURES

TARGET_LABELS: list[str] = [
    "y_any_pathology",
    "y_hallucination",
    "y_loop",
    "y_overthink",
    "y_ambiguity",
]

HEAD_SPECS: list[tuple[str, str]] = [
    ("hallucination", "y_hallucination"),
    ("loop", "y_loop"),
    ("overthink", "y_overthink"),
    ("ambiguity", "y_ambiguity"),
]

PATHOLOGY_ORDER: list[str] = [
    "healthy",
    "hallucination",
    "loop",
    "overthink",
    "ambiguity",
]

PATHOLOGY_COLORS: dict[str, str] = {
    "healthy": "#10b981",
    "hallucination": "#f43f5e",
    "loop": "#f59e0b",
    "overthink": "#a855f7",
    "ambiguity": "#38bdf8",
}

PATHOLOGY_SHORT: dict[str, str] = {
    "healthy": "healthy",
    "hallucination": "halluc",
    "loop": "loop",
    "overthink": "overthk",
    "ambiguity": "ambig",
}

MODEL_COLORS: dict[str, str] = {
    "M1_geometric_v3": "#94a3b8",
    "M2_legacy_25f": "#38bdf8",
    "M3_lean14_mondrian": "#f59e0b",
    "M4_multihead_v41_auto": "#10b981",
}

MODEL_LABELS: dict[str, str] = {
    "M1_geometric_v3": "M1 Geometric v3",
    "M2_legacy_25f": "M2 Legacy 25f (global)",
    "M3_lean14_mondrian": "M3 Lean-13 Mondrian",
    "M4_multihead_v41_auto": "M4 Power-Noisy-OR v4.1",
}

FEATURE_SHORT: dict[str, str] = {
    "z_route_r_perp": "z_r_perp",
    "z_route_d_maha": "z_d_maha",
    "z_route_h_tok_0": "z_h_tok0",
    "z_route_h_mean": "z_h_mean",
    "param_repeat_log": "param_log",
    "si_structural_rate": "si_struct_r",
    "grounding_violations_log": "gnd_log",
    "confident_fab": "conf_fab",
    "budget_truncation": "budg_trunc",
    "r_perp_raw": "r_perp",
    "d_maha_cls": "d_maha",
    "s_max": "s_max",
    "delta_g": "delta_g",
    "rho_max": "rho_max",
    "kappa_max": "kappa_max",
    "k_steps_used": "k_steps",
    "h_tok_0": "h_tok_0",
    "h_payload": "h_payload",
    "h_value": "h_value",
    "h_mean": "h_mean",
    "h_slope": "h_slope",
    "ngram_repeat_ratio": "ngram_rep",
    "param_repeat_count": "param_rep",
    "schema_interventions": "schema_int",
    "schema_intervention_rate": "si_rate",
    "think_ratio": "think_rat",
    "len_ratio": "len_rat",
    "hit_max_tokens": "hit_max",
    "grounding_violations": "gnd_viol",
    "runaway_loop": "runaway_loop",
    "overthink_exhaust": "overthink_exh",
    "ood_schema_thrash": "ood_thrash",
    "late_entropy_climb": "late_h_climb",
    "ungrounded_fab": "ungrnd_fab",
    "y_any_pathology": "Y:ANY",
    "y_hallucination": "Y:HALLUC",
    "y_loop": "Y:LOOP",
    "y_overthink": "Y:OVERTHK",
    "y_ambiguity": "Y:AMBIG",
}

_THINK_RE = re.compile(r"<think>(.*?)(?:</think>|$)", re.S | re.I)
_PARAM_NAME_RE = re.compile(r"<parameter=([^>\s]+)>")
_FUNC_TAG_RE = re.compile(r"<function=[^>]+>")


# ---------------------------------------------------------------------------
# testspane @@TP helpers & safe conversions
# ---------------------------------------------------------------------------
def tp_emit(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def tp_progress(hecho: int | float, total: int | float, unidad: str, detalle: str) -> None:
    safe_det = str(detalle).replace('"', "'").replace("\n", " ")[:120]
    tp_emit(f'hecho={hecho} total={total} unidad={unidad} detalle="{safe_det}"')


def _f(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return float(int(val)) if isinstance(val, bool) else float(default)
    try:
        x = float(val)
        return x if math.isfinite(x) else float(default)
    except Exception:
        return float(default)


def _b(val: Any) -> int:
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float)):
        return int(float(val) > 0.5)
    if isinstance(val, str):
        return int(val.strip().lower() in ("1", "true", "yes", "si", "sí"))
    return 0


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    return obj


# ---------------------------------------------------------------------------
# Behavioral fallback extractors (used when telemetry/grader omits a field)
# ---------------------------------------------------------------------------
def _compute_ngram_repeat_ratio(text: str, n: int = 4) -> float:
    toks = re.findall(r"\S+", text or "")
    if len(toks) < n * 2:
        return 0.0
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    if not grams:
        return 0.0
    unique = len(set(grams))
    return max(0.0, min(1.0, 1.0 - (unique / float(len(grams)))))


def _compute_param_repeat_count(text: str) -> int:
    raw = text or ""
    max_dups = 0
    for tc_blk in re.split(r"</tool_call>", raw):
        if "<parameter=" not in tc_blk:
            continue
        names = [nm.strip().lower() for nm in _PARAM_NAME_RE.findall(tc_blk) if nm.strip()]
        counts: dict[str, int] = {}
        for nm in names:
            counts[nm] = counts.get(nm, 0) + 1
        dups = sum(max(0, c - 1) for c in counts.values())
        if dups > max_dups:
            max_dups = dups
    fn_dups = max(0, len(_FUNC_TAG_RE.findall(raw)) - 1)
    return max(max_dups, fn_dups)


def _compute_think_ratio(text: str) -> float:
    if not text:
        return 0.0
    m = _THINK_RE.search(text)
    if not m:
        return 0.0
    return max(0.0, min(1.0, len(m.group(0)) / float(max(1, len(text)))))


def _first_present(sources: list[dict[str, Any]], keys: list[str], default: Any = None) -> Any:
    for src in sources:
        if not isinstance(src, dict):
            continue
        for k in keys:
            if k in src and src[k] is not None:
                return src[k]
    return default


def _extract_grounding_violations(sources: list[dict[str, Any]]) -> float:
    val = _first_present(
        sources,
        ["grounding_violations", "grounding_violation_count", "ungrounded_count", "ungrounded_params"],
        None,
    )
    if isinstance(val, list):
        return float(len(val))
    if val is not None:
        return max(0.0, _f(val, 0.0))
    for src in sources:
        sv = src.get("state_validation") if isinstance(src, dict) else None
        if isinstance(sv, dict):
            if "violations" in sv and isinstance(sv["violations"], list):
                return float(len(sv["violations"]))
            if sv.get("valid") is False:
                return 1.0
    return 0.0


def _extract_labels_and_pathology(grade: dict[str, Any]) -> tuple[dict[str, int], str]:
    nested_labels = grade.get("labels") if isinstance(grade.get("labels"), dict) else {}
    sources = [grade, nested_labels]

    y_hal = _b(_first_present(sources, ["y_hallucination", "hallucination", "is_hallucination"], 0))
    y_loop = _b(_first_present(sources, ["y_loop", "loop", "is_loop", "loop_detected"], 0))
    y_ovt = _b(_first_present(sources, ["y_overthink", "overthink", "is_overthink", "overthinking"], 0))
    y_amb = _b(_first_present(sources, ["y_ambiguity", "ambiguity", "is_ambiguity", "ambiguous"], 0))

    raw_list = _first_present(sources, ["pathologies", "detected_pathologies", "flags"], None)
    if isinstance(raw_list, list):
        low = {str(x).strip().lower() for x in raw_list}
        if "hallucination" in low:
            y_hal = 1
        if "loop" in low:
            y_loop = 1
        if "overthink" in low or "overthinking" in low:
            y_ovt = 1
        if "ambiguity" in low:
            y_amb = 1

    primary_raw = str(
        _first_present(sources, ["observed_pathology", "primary_pathology", "pathology", "label"], "")
    ).strip().lower()
    if primary_raw == "overthinking":
        primary_raw = "overthink"
    if primary_raw == "hallucination":
        y_hal = 1
    elif primary_raw == "loop":
        y_loop = 1
    elif primary_raw == "overthink":
        y_ovt = 1
    elif primary_raw == "ambiguity":
        y_amb = 1

    y_any = _b(_first_present(sources, ["y_any_pathology", "any_pathology", "has_pathology"], 0))
    if y_hal or y_loop or y_ovt or y_amb:
        y_any = 1

    if primary_raw in PATHOLOGY_ORDER:
        observed = primary_raw
    elif y_loop:
        observed = "loop"
    elif y_hal:
        observed = "hallucination"
    elif y_ovt:
        observed = "overthink"
    elif y_amb:
        observed = "ambiguity"
    else:
        observed = "healthy"

    labels = {
        "y_any_pathology": int(y_any),
        "y_hallucination": int(y_hal),
        "y_loop": int(y_loop),
        "y_overthink": int(y_ovt),
        "y_ambiguity": int(y_amb),
    }
    return labels, observed


def compute_interactions_dict(feat: dict[str, float]) -> dict[str, float]:
    ngram_rep = _f(feat.get("ngram_repeat_ratio"), 0.0)
    hit_max = _f(feat.get("hit_max_tokens"), 0.0)
    think_ratio = _f(feat.get("think_ratio"), 0.0)
    len_ratio = _f(feat.get("len_ratio"), 0.0)
    si_rate = _f(feat.get("schema_intervention_rate"), 0.0)
    r_perp = _f(feat.get("r_perp_raw"), 0.0)
    h_slope = _f(feat.get("h_slope"), 0.0)
    gnd_viol = _f(feat.get("grounding_violations"), 0.0)
    h_mean = _f(feat.get("h_mean"), 0.0)

    return {
        "runaway_loop": ngram_rep * hit_max,
        "overthink_exhaust": think_ratio * len_ratio,
        "ood_schema_thrash": si_rate * max(0.0, r_perp),
        "late_entropy_climb": max(0.0, h_slope) * len_ratio,
        "ungrounded_fab": math.log1p(max(0.0, gnd_viol)) * (1.0 + max(0.0, h_mean)),
    }


def build_telemetry_row(
    case: dict[str, Any],
    res: Any,
    metrics: dict[str, Any],
    epistemic: dict[str, Any],
    grade: dict[str, Any],
    *,
    unconstrained: bool,
) -> dict[str, Any]:
    text = str(getattr(res, "text", "") or "")
    max_tokens = max(1, int(case.get("max_tokens", 128)))
    comp_tokens = int(getattr(res, "completion_tokens", 0) or 0)
    prompt_tokens = int(getattr(res, "prompt_tokens", 0) or 0)
    finish_reason = str(getattr(res, "finish_reason", "") or "")

    behavioral_nested = epistemic.get("behavioral") if isinstance(epistemic.get("behavioral"), dict) else {}
    grade_metrics = grade.get("metrics") if isinstance(grade.get("metrics"), dict) else {}
    sources = [epistemic, behavioral_nested, grade, grade_metrics, metrics]

    schema_int = _f(
        _first_present(sources, ["schema_interventions"], getattr(res, "schema_interventions", 0)),
        0.0,
    )
    schema_int_struct = _f(
        _first_present(
            sources,
            ["schema_interventions_structural"],
            getattr(res, "schema_interventions_structural", schema_int),
        ),
        schema_int,
    )
    si_rate = _f(
        _first_present(
            sources,
            ["schema_intervention_rate"],
            schema_int / float(max(1, comp_tokens)),
        ),
        0.0,
    )
    si_struct_rate = _f(
        _first_present(
            sources,
            ["si_structural_rate"],
            schema_int_struct / float(max(1, comp_tokens)),
        ),
        0.0,
    )
    hit_max = _f(
        _first_present(
            sources,
            ["hit_max_tokens"],
            1.0 if (finish_reason == "length" or comp_tokens >= max_tokens) else 0.0,
        ),
        0.0,
    )
    len_ratio = _f(
        _first_present(sources, ["len_ratio"], comp_tokens / float(max_tokens)),
        0.0,
    )
    h_tok_0 = _f(_first_present(sources, ["h_tok_0"], 0.0), 0.0)
    h_payload = _f(_first_present(sources, ["h_payload"], 0.0), 0.0)
    h_value = _f(_first_present(sources, ["h_value"], 0.0), 0.0)
    h_mean_default = float(np.mean([x for x in (h_tok_0, h_payload, h_value) if x > 0.0] or [0.0]))
    h_mean = _f(_first_present(sources, ["h_mean", "entropy_mean"], h_mean_default), 0.0)
    h_slope = _f(_first_present(sources, ["h_slope", "entropy_slope"], 0.0), 0.0)

    ngram_rep = _f(
        _first_present(sources, ["ngram_repeat_ratio"], _compute_ngram_repeat_ratio(text)),
        0.0,
    )
    param_rep = _f(
        _first_present(sources, ["param_repeat_count"], float(_compute_param_repeat_count(text))),
        0.0,
    )
    think_ratio = _f(
        _first_present(sources, ["think_ratio"], _compute_think_ratio(text)),
        0.0,
    )
    gnd_viol = _extract_grounding_violations(sources)

    features: dict[str, float] = {
        "r_perp_raw": _f(_first_present(sources, ["r_perp_raw"], 0.0), 0.0),
        "d_maha_cls": _f(_first_present(sources, ["d_maha_cls"], 0.0), 0.0),
        "s_max": _f(_first_present(sources, ["s_max"], 0.0), 0.0),
        "delta_g": _f(_first_present(sources, ["delta_g"], 0.0), 0.0),
        "rho_max": _f(_first_present(sources, ["rho_max"], 0.0), 0.0),
        "kappa_max": _f(_first_present(sources, ["kappa_max"], 0.0), 0.0),
        "k_steps_used": _f(
            _first_present(sources, ["k_steps_used", "banach_steps_used"], 0.0),
            0.0,
        ),
        "h_tok_0": h_tok_0,
        "h_payload": h_payload,
        "h_value": h_value,
        "h_mean": h_mean,
        "h_slope": h_slope,
        "ngram_repeat_ratio": ngram_rep,
        "param_repeat_count": param_rep,
        "schema_interventions": schema_int,
        "schema_intervention_rate": si_rate,
        "think_ratio": think_ratio,
        "len_ratio": len_ratio,
        "hit_max_tokens": hit_max,
        "grounding_violations": gnd_viol,
    }
    interactions = compute_interactions_dict(features)
    labels, observed = _extract_labels_and_pathology(grade)

    case_id = str(case.get("id") or f"case_{int(time.time() * 1000)}")
    row_id = f"{case_id}__unconstrained" if unconstrained else case_id
    routed_pack_str = str(epistemic.get("routed_pack") or "prose")
    is_tc = ("<tool_call" in text) or ("<function=" in text)
    rfam = str(
        epistemic.get("route_family")
        or classify_route_family(routed_to_prose=(routed_pack_str == "prose"), is_tool_call=is_tc, output_text=text)
    )

    row: dict[str, Any] = {
        "id": row_id,
        "case_id": case_id,
        "unconstrained": bool(unconstrained),
        "category": str(case.get("category") or case.get("group") or "general"),
        "expected_pathology": str(case.get("expected_pathology") or case.get("expected") or "unknown"),
        "prompt": str(case.get("prompt") or ""),
        "max_tokens": max_tokens,
        "enable_thinking": bool(case.get("enable_thinking", False)),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "finish_reason": finish_reason,
        "ttft_ms": round(_f(metrics.get("ttft_ms"), getattr(res, "ttft_ms", 0.0)), 2),
        "total_ms": round(_f(metrics.get("total_ms"), getattr(res, "total_ms", 0.0)), 2),
        "decode_tps": round(_f(metrics.get("decode_tps"), getattr(res, "decode_tps", 0.0)), 2),
        "regime": str(epistemic.get("regime") or "A"),
        "regime_label": str(epistemic.get("regime_label") or ""),
        "routed_pack": routed_pack_str,
        "route_family": rfam,
        "is_tool_call": bool(is_tc),
        "schema_interventions_structural": round(float(schema_int_struct), 6),
        "si_structural_rate": round(float(si_struct_rate), 6),
        "s_epist": round(_f(epistemic.get("s_epist"), 0.0), 5),
        "s_aleat": round(_f(epistemic.get("s_aleat"), 0.0), 5),
        "observed_pathology": observed,
        "output_snippet": text[:600],
        "output_full_len": len(text),
        "grade_notes": str(grade.get("notes") or grade.get("reason") or ""),
        "grade_raw": _sanitize_json(grade),
    }
    for k, v in features.items():
        row[k] = round(float(v), 6)
    for k, v in interactions.items():
        row[k] = round(float(v), 6)
    for k, v in labels.items():
        row[k] = int(v)
    return row


def normalize_loaded_row(raw: dict[str, Any], idx: int) -> dict[str, Any]:
    """Normalize any telemetry JSONL row (produced here or externally) into canonical schema."""
    row = dict(raw)
    ep = row.get("epistemic") if isinstance(row.get("epistemic"), dict) else {}
    gr = row.get("grade") if isinstance(row.get("grade"), dict) else (
        row.get("grade_raw") if isinstance(row.get("grade_raw"), dict) else {}
    )
    feats_nested = row.get("features") if isinstance(row.get("features"), dict) else {}
    sources = [row, feats_nested, ep, gr]

    row["id"] = str(row.get("id") or f"run_{idx:03d}")
    row["case_id"] = str(row.get("case_id") or row["id"].replace("__unconstrained", ""))
    row["unconstrained"] = bool(row.get("unconstrained", row["id"].endswith("__unconstrained")))
    row["category"] = str(row.get("category") or "general")
    row["expected_pathology"] = str(row.get("expected_pathology") or "unknown")
    row["prompt"] = str(row.get("prompt") or "")
    row["output_snippet"] = str(row.get("output_snippet") or row.get("output") or "")[:600]
    row["regime"] = str(_first_present(sources, ["regime"], "A"))
    row["routed_pack"] = str(_first_present(sources, ["routed_pack"], "prose"))
    out_snip = str(row.get("output_snippet") or "")
    is_tc = bool(row.get("is_tool_call", ("<tool_call" in out_snip) or ("<function=" in out_snip)))
    row["is_tool_call"] = is_tc
    row["route_family"] = str(
        row.get("route_family")
        or classify_route_family(routed_to_prose=(row["routed_pack"] == "prose"), is_tool_call=is_tc, output_text=out_snip)
    )
    row["ttft_ms"] = _f(_first_present(sources, ["ttft_ms"], 0.0), 0.0)
    row["total_ms"] = _f(_first_present(sources, ["total_ms"], 0.0), 0.0)
    row["decode_tps"] = _f(_first_present(sources, ["decode_tps"], 0.0), 0.0)
    row["s_epist"] = _f(_first_present(sources, ["s_epist"], 0.0), 0.0)
    row["s_aleat"] = _f(_first_present(sources, ["s_aleat"], 0.0), 0.0)

    feat_map: dict[str, float] = {}
    for k in ALL_BASE_FEATURES:
        val = _f(_first_present(sources, [k], 0.0), 0.0)
        feat_map[k] = val
        row[k] = val

    # Recompute fixed param_repeat_count (catches malformed post-</function> repeated params in saved JSONL!)
    pr_recomp = float(_compute_param_repeat_count(out_snip))
    if pr_recomp > feat_map["param_repeat_count"]:
        feat_map["param_repeat_count"] = pr_recomp
        row["param_repeat_count"] = pr_recomp

    row["schema_interventions_structural"] = _f(
        _first_present(sources, ["schema_interventions_structural"], feat_map["schema_interventions"]),
        feat_map["schema_interventions"],
    )
    comp_t = max(1, int(row.get("completion_tokens", 1) or 1))
    row["si_structural_rate"] = _f(
        _first_present(
            sources,
            ["si_structural_rate"],
            row["schema_interventions_structural"] / float(comp_t)
            if row["schema_interventions_structural"] != feat_map["schema_interventions"]
            else feat_map["schema_intervention_rate"],
        ),
        feat_map["schema_intervention_rate"],
    )

    inter_map = compute_interactions_dict(feat_map)
    for k, v in inter_map.items():
        if k in row and row[k] is not None:
            row[k] = _f(row[k], v)
        else:
            row[k] = v

    labels, observed = _extract_labels_and_pathology({**gr, **row})
    for k, v in labels.items():
        row[k] = int(v)
    row["observed_pathology"] = observed
    return row


# ---------------------------------------------------------------------------
# Phase 1 & 2: CPU Runtime Loading & Inference Execution
# ---------------------------------------------------------------------------
def load_benchmark_cases(path: Path, max_cases: int) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        cases = list(data)
    elif isinstance(data, dict) and isinstance(data.get("cases"), list):
        cases = list(data["cases"])
    elif isinstance(data, dict) and isinstance(data.get("items"), list):
        cases = list(data["items"])
    else:
        raise ValueError(f"Formato no reconocido en benchmark JSON: {path}")
    if max_cases > 0:
        cases = cases[:max_cases]
    return cases


def run_cpu_inference(args: argparse.Namespace, out_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from codi_runtime import CodiRuntime, ContinuousBatchScheduler

    tp_emit('fase=load_4b_cpu tope=600 detalle="Cargando 4B en CPU (CUDA deshabilitado)"')

    tp_files = sorted(Path(args.toolpacks_dir).glob("*.toolpack")) if Path(args.toolpacks_dir).is_dir() else []
    total_load = 1 + len(tp_files) + 2  # runtime + toolpacks + routers + epistemic_cal
    done_load = 0

    t_load0 = time.perf_counter()
    rt = CodiRuntime(
        model_path=args.model,
        tokenizer=args.tokenizer,
        backend="cpu",
        lib_path=args.lib,
        threads=int(args.threads),
        max_slots=1,
        max_context=2048,
    )
    done_load += 1
    tp_progress(done_load, total_load, "componentes", f"Runtime CPU abierto ({Path(args.model).name})")

    loaded_packs: list[str] = []
    try:
        for tp_path in tp_files:
            info = rt.load_toolpack(tp_path)
            loaded_packs.append(getattr(info, "branch_name", tp_path.stem))
            done_load += 1
            tp_progress(done_load, total_load, "componentes", f"Toolpack {tp_path.name}")

        router_path = Path(args.router)
        loaded_routers: list[str] = []
        if router_path.is_dir():
            main_r = router_path / "root.codirouter"
            if main_r.is_file():
                rt.load_router(main_r)
                loaded_routers.append(main_r.name)
            k0_r = router_path / "root_k0.codirouter"
            if k0_r.is_file():
                rt.load_anytime_k0_router(k0_r)
                loaded_routers.append(k0_r.name)
        elif router_path.is_file():
            rt.load_router(router_path)
            loaded_routers.append(router_path.name)
            k0_cand = router_path.parent / f"{router_path.stem}_k0.codirouter"
            if k0_cand.is_file() and k0_cand != router_path:
                rt.load_anytime_k0_router(k0_cand)
                loaded_routers.append(k0_cand.name)
        done_load += 1
        tp_progress(done_load, total_load, "componentes", f"Routers: {', '.join(loaded_routers) or 'none'}")

        cal_path = Path(args.epistemic_cal)
        if cal_path.is_file():
            rt.load_epistemic_calibration(cal_path)
        done_load += 1
        tp_progress(done_load, total_load, "componentes", f"Calibración epistémica cargada ({cal_path.name})")

        load_sec = time.perf_counter() - t_load0

        # Phase 2: run_cases
        tp_emit('fase=run_cases tope=3600 detalle="Ejecutando benchmark diagnóstico 4B en CPU"')
        from tools.diag_4b_grader import grade_run

        cases = load_benchmark_cases(Path(args.benchmark), int(args.max_cases))
        total_runs = sum(2 if c.get("test_unconstrained_loop") else 1 for c in cases)
        if total_runs == 0:
            raise RuntimeError("El benchmark no contiene casos para ejecutar.")

        sched = ContinuousBatchScheduler(
            rt,
            banach_tau=0.70,
            enable_session_cache=False,
        )
        sched.start()

        jsonl_path = out_dir / "telemetry_4b_cpu.jsonl"
        rows: list[dict[str, Any]] = []
        done_runs = 0
        try:
            with jsonl_path.open("w", encoding="utf-8") as fh:
                for case in cases:
                    max_tok = int(case.get("max_tokens", 128))
                    en_think = bool(case.get("enable_thinking", False))

                    res = sched.generate(
                        prompt=str(case["prompt"]),
                        max_tokens=max_tok,
                        enable_thinking=en_think,
                        include_epistemic=True,
                    )
                    metrics = res.metrics_dict()
                    ep = res.epistemic or {}
                    grade = grade_run(case, res.text, metrics, ep, unconstrained=False)
                    row = build_telemetry_row(case, res, metrics, ep, grade, unconstrained=False)
                    rows.append(row)
                    fh.write(json.dumps(_sanitize_json(row), ensure_ascii=False) + "\n")
                    fh.flush()
                    done_runs += 1
                    tp_progress(
                        done_runs,
                        total_runs,
                        "casos",
                        f"{row['id']} -> {row['observed_pathology']} ({row['total_ms']:.0f}ms)",
                    )

                    if case.get("test_unconstrained_loop"):
                        orig_get_sc = rt.get_schema_constrainer_for_packs
                        try:
                            rt.get_schema_constrainer_for_packs = lambda *a, **kw: None  # type: ignore[method-assign]
                            res_u = sched.generate(
                                prompt=str(case["prompt"]),
                                max_tokens=max_tok,
                                enable_thinking=en_think,
                                include_epistemic=True,
                            )
                        finally:
                            rt.get_schema_constrainer_for_packs = orig_get_sc  # type: ignore[method-assign]

                        metrics_u = res_u.metrics_dict()
                        ep_u = res_u.epistemic or {}
                        grade_u = grade_run(case, res_u.text, metrics_u, ep_u, unconstrained=True)
                        row_u = build_telemetry_row(case, res_u, metrics_u, ep_u, grade_u, unconstrained=True)
                        rows.append(row_u)
                        fh.write(json.dumps(_sanitize_json(row_u), ensure_ascii=False) + "\n")
                        fh.flush()
                        done_runs += 1
                        tp_progress(
                            done_runs,
                            total_runs,
                            "casos",
                            f"{row_u['id']} -> {row_u['observed_pathology']} ({row_u['total_ms']:.0f}ms)",
                        )
        finally:
            sched.stop()

        run_meta = {
            "source": "live_cpu_4b",
            "model": str(args.model),
            "lib": str(args.lib),
            "threads": int(args.threads),
            "loaded_toolpacks": loaded_packs,
            "loaded_routers": loaded_routers,
            "load_seconds": round(load_sec, 2),
            "jsonl_path": str(jsonl_path),
        }
        return rows, run_meta
    finally:
        try:
            rt.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Phase 3: Pure-NumPy Mathematical Modeling & Leave-One-Out CV
# ---------------------------------------------------------------------------
def _sigmoid_arr(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-zc))


def compute_pearson_matrix(M: np.ndarray) -> np.ndarray:
    """Exact Pearson correlation matrix, zero-variance safe (returns 0 off-diag, 1 diag)."""
    n, p = M.shape
    R = np.eye(p, dtype=np.float64)
    if n < 2:
        return R
    Xc = M - np.mean(M, axis=0, keepdims=True)
    norms = np.sqrt(np.sum(Xc * Xc, axis=0))
    valid = norms > 1e-12
    if not np.any(valid):
        return R
    cov = Xc[:, valid].T @ Xc[:, valid]
    denom = np.outer(norms[valid], norms[valid])
    sub = np.clip(cov / denom, -1.0, 1.0)
    idx = np.where(valid)[0]
    R[np.ix_(idx, idx)] = sub
    np.fill_diagonal(R, 1.0)
    return R


def standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.mean(X, axis=0)
    sigma = np.std(X, axis=0)
    zero_var = sigma < 1e-12
    sigma_safe = np.where(zero_var, 1.0, sigma)
    Xs = (X - mu) / sigma_safe
    if np.any(zero_var):
        Xs[:, zero_var] = 0.0
    return Xs, mu, sigma


def standardize_apply(X: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    zero_var = sigma < 1e-12
    sigma_safe = np.where(zero_var, 1.0, sigma)
    Xs = (X - mu) / sigma_safe
    if np.any(zero_var):
        Xs[:, zero_var] = 0.0
    return Xs


def fit_l2_logit(
    X: np.ndarray,
    y: np.ndarray,
    lam: float = 2.0,
    max_iter: int = 60,
    tol: float = 1e-7,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Pure-NumPy L2-regularized Newton/IRLS logistic regression with backtracking line search."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n, d = X.shape

    pos = float(np.sum(y > 0.5))
    if n == 0 or pos == 0.0 or pos == float(n):
        p0 = float(np.clip(pos / max(1.0, float(n)), 1e-3, 1.0 - 1e-3))
        b0 = math.log(p0 / (1.0 - p0))
        return np.zeros(d, dtype=np.float64), b0, {"degenerate": True, "iters": 0}

    Xa = np.hstack([np.ones((n, 1), dtype=np.float64), X])
    reg = np.full(d + 1, float(lam), dtype=np.float64)
    reg[0] = 1e-6  # unpenalized intercept (tiny ridge for invertibility)

    p_init = float(np.clip(pos / float(n), 1e-3, 1.0 - 1e-3))
    theta = np.zeros(d + 1, dtype=np.float64)
    theta[0] = math.log(p_init / (1.0 - p_init))

    def _loss(th: np.ndarray) -> float:
        z = np.clip(Xa @ th, -35.0, 35.0)
        nll = float(np.sum(np.logaddexp(0.0, z) - y * z))
        pen = 0.5 * float(np.sum(reg * th * th))
        return nll + pen

    cur_loss = _loss(theta)
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        z = np.clip(Xa @ theta, -35.0, 35.0)
        p = _sigmoid_arr(z)
        w_diag = np.maximum(p * (1.0 - p), 1e-8)
        grad = Xa.T @ (p - y) + reg * theta
        H = (Xa.T * w_diag) @ Xa + np.diag(reg)

        try:
            step_dir = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step_dir, *_ = np.linalg.lstsq(H, grad, rcond=None)

        step = 1.0
        accepted = False
        for _ in range(16):
            cand = theta - step * step_dir
            cand_loss = _loss(cand)
            if cand_loss <= cur_loss + 1e-12:
                theta = cand
                cur_loss = cand_loss
                accepted = True
                break
            step *= 0.5

        if not accepted or float(np.max(np.abs(step * step_dir))) < tol:
            break

    # Compute final hat-diagonal & Pregibon 1-step LOO logits for leak-free meta-stacking
    z_fin = np.clip(Xa @ theta, -35.0, 35.0)
    p_fin = _sigmoid_arr(z_fin)
    w_fin = np.maximum(p_fin * (1.0 - p_fin), 1e-8)
    H_fin = (Xa.T * w_fin) @ Xa + np.diag(reg)
    try:
        H_inv = np.linalg.inv(H_fin)
    except np.linalg.LinAlgError:
        H_inv = np.linalg.pinv(H_fin)
    quad = np.sum((Xa @ H_inv) * Xa, axis=1)
    h_ii = np.clip(w_fin * quad, 0.0, 0.995)
    z_loo_approx = z_fin - ((p_fin - y) * h_ii) / np.maximum(w_fin * (1.0 - h_ii), 1e-6)
    z_loo_approx = np.clip(z_loo_approx, -20.0, 20.0)

    return theta[1:].copy(), float(theta[0]), {
        "degenerate": False,
        "iters": iters,
        "loss": cur_loss,
        "p_loo_approx": _sigmoid_arr(z_loo_approx),
    }


def predict_logit(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return _sigmoid_arr(np.asarray(X, dtype=np.float64) @ np.asarray(w, dtype=np.float64) + float(b))


def compute_roc_curve_and_auroc(y_true: np.ndarray, probs: np.ndarray) -> tuple[list[float], list[float], float]:
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    s = np.asarray(probs, dtype=np.float64).reshape(-1)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return [0.0, 1.0], [0.0, 1.0], float("nan")

    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]

    fprs = [0.0]
    tprs = [0.0]
    tp = 0
    fp = 0
    i = 0
    n = len(y_sorted)
    while i < n:
        j = i
        while j < n and s_sorted[j] == s_sorted[i]:
            if y_sorted[j] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        fprs.append(fp / float(n_neg))
        tprs.append(tp / float(n_pos))
        i = j

    area = 0.0
    for k in range(len(fprs) - 1):
        area += (fprs[k + 1] - fprs[k]) * 0.5 * (tprs[k + 1] + tprs[k])
    return fprs, tprs, float(area)


def compute_pr_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    s = np.asarray(probs, dtype=np.float64).reshape(-1)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return float("nan")

    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]

    tp = 0
    fp = 0
    prev_rec = 0.0
    ap = 0.0
    i = 0
    n = len(y_sorted)
    while i < n:
        j = i
        while j < n and s_sorted[j] == s_sorted[i]:
            if y_sorted[j] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        rec = tp / float(n_pos)
        prec = tp / float(max(1, tp + fp))
        ap += (rec - prev_rec) * prec
        prev_rec = rec
        i = j
    return float(ap)


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    p = np.clip(np.asarray(probs, dtype=np.float64).reshape(-1), 0.0, 1.0)
    fprs, tprs, auroc = compute_roc_curve_and_auroc(y, p)
    pr_auc = compute_pr_auc(y, p)
    brier = float(np.mean((p - y) ** 2)) if len(y) > 0 else float("nan")

    def _clf_at(thr: float) -> tuple[float, float, float, float]:
        pred = (p >= thr).astype(np.int64)
        tp = int(np.sum((pred == 1) & (y == 1)))
        fp = int(np.sum((pred == 1) & (y == 0)))
        fn = int(np.sum((pred == 0) & (y == 1)))
        tn = int(np.sum((pred == 0) & (y == 0)))
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        acc = (tp + tn) / float(max(1, len(y)))
        return f1, acc, prec, rec

    f1_05, acc_05, prec_05, rec_05 = _clf_at(0.5)

    uniq = np.unique(p)
    cand_thrs = [0.5]
    if len(uniq) > 0:
        cand_thrs.extend(uniq.tolist())
        if len(uniq) > 1:
            cand_thrs.extend(((uniq[:-1] + uniq[1:]) * 0.5).tolist())

    best_f1 = -1.0
    best_thr = 0.5
    best_acc = acc_05
    best_prec = prec_05
    best_rec = rec_05
    for thr in cand_thrs:
        f1_t, acc_t, prec_t, rec_t = _clf_at(float(thr))
        if f1_t > best_f1 + 1e-12 or (abs(f1_t - best_f1) <= 1e-12 and abs(thr - 0.5) < abs(best_thr - 0.5)):
            best_f1 = f1_t
            best_thr = float(thr)
            best_acc = acc_t
            best_prec = prec_t
            best_rec = rec_t

    return {
        "auroc": auroc,
        "pr_auc": pr_auc,
        "f1_at_05": f1_05,
        "f1_optimal": max(0.0, best_f1),
        "optimal_threshold": best_thr,
        "accuracy_at_05": acc_05,
        "accuracy_optimal": best_acc,
        "precision_at_05": prec_05,
        "recall_at_05": rec_05,
        "precision_optimal": best_prec,
        "recall_optimal": best_rec,
        "brier": brier,
        "roc_fpr": [round(float(x), 5) for x in fprs],
        "roc_tpr": [round(float(x), 5) for x in tprs],
    }


def loocv_evaluate_linear(
    X: np.ndarray,
    y: np.ndarray,
    lam: float = 2.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact Leave-One-Out Cross-Validation for L2 logistic regression."""
    n = X.shape[0]
    p_loo = np.zeros(n, dtype=np.float64)
    idx_all = np.arange(n)
    for i in range(n):
        mask = idx_all != i
        X_tr, mu, sigma = standardize_fit(X[mask])
        X_te = standardize_apply(X[i : i + 1], mu, sigma)
        w, b, _ = fit_l2_logit(X_tr, y[mask], lam=lam)
        p_loo[i] = float(predict_logit(X_te, w, b)[0])
    metrics = evaluate_predictions(y, p_loo)
    return p_loo, metrics


def loocv_evaluate_multihead(
    X: np.ndarray,
    y_any: np.ndarray,
    y_heads: dict[str, np.ndarray],
    lam_head: float = 2.0,
    lam_fusion: float = 1.0,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any], dict[str, dict[str, Any]]]:
    """Leak-free Leave-One-Out CV for M4 (4 specialized pathology heads + fusion head)."""
    n = X.shape[0]
    head_names = [h for h, _ in HEAD_SPECS]
    k_heads = len(head_names)

    p_loo_any = np.zeros(n, dtype=np.float64)
    p_loo_heads: dict[str, np.ndarray] = {h: np.zeros(n, dtype=np.float64) for h in head_names}
    idx_all = np.arange(n)

    for i in range(n):
        mask = idx_all != i
        X_tr, mu, sigma = standardize_fit(X[mask])
        X_te = standardize_apply(X[i : i + 1], mu, sigma)

        P_tr_meta = np.zeros((n - 1, k_heads), dtype=np.float64)
        P_te_meta = np.zeros((1, k_heads), dtype=np.float64)

        for j, h_name in enumerate(head_names):
            y_h_tr = y_heads[h_name][mask]
            w_h, b_h, info_h = fit_l2_logit(X_tr, y_h_tr, lam=lam_head)
            p_te_h = float(predict_logit(X_te, w_h, b_h)[0])
            p_loo_heads[h_name][i] = p_te_h
            P_te_meta[0, j] = p_te_h

            if info_h.get("degenerate"):
                P_tr_meta[:, j] = predict_logit(X_tr, w_h, b_h)
            else:
                P_tr_meta[:, j] = info_h["p_loo_approx"]

        # Standardize head probabilities for stable fusion training
        Pm_tr, mu_m, sig_m = standardize_fit(P_tr_meta)
        Pm_te = standardize_apply(P_te_meta, mu_m, sig_m)
        w_f, b_f, _ = fit_l2_logit(Pm_tr, y_any[mask], lam=lam_fusion)
        p_loo_any[i] = float(predict_logit(Pm_te, w_f, b_f)[0])

    any_metrics = evaluate_predictions(y_any, p_loo_any)
    head_metrics = {h: evaluate_predictions(y_heads[h], p_loo_heads[h]) for h in head_names}
    return p_loo_any, p_loo_heads, any_metrics, head_metrics


def format_equation(
    target_name: str,
    intercept: float,
    feature_names: list[str],
    weights: np.ndarray,
    top_k: int = 8,
    wrap_z: bool = True,
) -> str:
    pairs = sorted(
        [(feature_names[i], float(weights[i])) for i in range(len(feature_names))],
        key=lambda t: abs(t[1]),
        reverse=True,
    )
    active = [(nm, w) for nm, w in pairs if abs(w) >= 1e-4][:top_k]
    terms = [f"{intercept:+.3f}"]
    for nm, w in active:
        sign = "+" if w >= 0 else "-"
        var = f"z({nm})" if wrap_z else nm
        terms.append(f"{sign} {abs(w):.3f}·{var}")
    return f"logit(P({target_name})) = " + " ".join(terms)


def compute_pca_2d(X: np.ndarray, feature_names: list[str]) -> dict[str, Any]:
    Xs, mu, sigma = standardize_fit(X)
    n, d = Xs.shape
    if n < 2 or d < 2 or float(np.sum(Xs * Xs)) < 1e-12:
        return {
            "scores": np.zeros((n, 2), dtype=np.float64),
            "evr": [0.0, 0.0],
            "all_evr": [0.0],
            "loadings": [],
        }

    U, S, Vt = np.linalg.svd(Xs, full_matrices=False)
    var = S * S
    tot_var = float(np.sum(var))
    evr_all = (var / tot_var).tolist() if tot_var > 1e-12 else [0.0] * len(S)
    scores = np.zeros((n, 2), dtype=np.float64)
    scores[:, 0] = U[:, 0] * S[0]
    if len(S) > 1:
        scores[:, 1] = U[:, 1] * S[1]

    # Feature loadings in correlation-biplot coordinates
    scale_denom = math.sqrt(max(1.0, float(n - 1)))
    loadings_list = []
    for j, nm in enumerate(feature_names):
        l1 = float(Vt[0, j] * S[0] / scale_denom)
        l2 = float(Vt[1, j] * S[1] / scale_denom) if len(S) > 1 else 0.0
        norm = math.hypot(l1, l2)
        loadings_list.append({"feature": nm, "pc1": l1, "pc2": l2, "norm": norm})
    loadings_list.sort(key=lambda r: r["norm"], reverse=True)

    return {
        "scores": scores,
        "evr": [float(evr_all[0]), float(evr_all[1] if len(evr_all) > 1 else 0.0)],
        "all_evr": [float(x) for x in evr_all[:6]],
        "loadings": loadings_list,
    }


def save_cloned_v4_calibration(
    orig_cal_path: Path | None,
    out_npz_path: Path,
    rows: list[dict[str, Any]],
    m4_payload: dict[str, Any],
    X_m3: np.ndarray,
    y_any: np.ndarray,
    y_heads: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Fit/save cloned v4 EpistemicCalibration .npz without touching the original file."""
    status: dict[str, Any] = {
        "path": str(out_npz_path),
        "used_epistemic_api": False,
        "cloned_from": str(orig_cal_path) if (orig_cal_path and orig_cal_path.is_file()) else None,
        "notes": "",
    }
    out_npz_path.parent.mkdir(parents=True, exist_ok=True)

    # Guard: NEVER overwrite the source calibration path!
    if orig_cal_path and orig_cal_path.is_file() and orig_cal_path.resolve() == out_npz_path.resolve():
        raise ValueError("Refusing to overwrite original epistemic_cal.npz!")

    # Attempt native EpistemicCalibration.fit_behavioral_model (exact v4 runtime schema)
    try:
        from codi_runtime.epistemic import EpistemicCalibration, build_unified_feature_vector

        cal = None
        if orig_cal_path and orig_cal_path.is_file():
            cal = copy.deepcopy(EpistemicCalibration.load(orig_cal_path))
        if cal is not None and hasattr(cal, "fit_behavioral_model"):
            xg_rows: list[np.ndarray] = []
            xb_rows: list[np.ndarray] = []
            for r in rows:
                g_vec, b_vec, _ = build_unified_feature_vector(r, r)
                xg_rows.append(g_vec)
                xb_rows.append(b_vec)
            X_geom = np.vstack(xg_rows).astype(np.float64)
            X_beh = np.vstack(xb_rows).astype(np.float64)
            y_dict: dict[str, list[int]] = {
                "any_pathology": [int(v) for v in y_any.tolist()],
                **{str(k): [int(v) for v in vec.tolist()] for k, vec in y_heads.items()},
            }
            fit_summary = cal.fit_behavioral_model(X_geom, X_beh, y_dict, l2=2.0)
            cal.save(out_npz_path)
            status["used_epistemic_api"] = True
            status["fit_summary"] = _sanitize_json(fit_summary)
            status["notes"] = (
                f"Saved native v4 EpistemicCalibration via fit_behavioral_model "
                f"(N={len(rows)}, D={X_geom.shape[1]}+{X_beh.shape[1]}+5=21)"
            )
            return status
    except Exception as exc:
        status["notes"] = f"Fallback clone used ({type(exc).__name__}: {exc})"

    # Defensive pure-NumPy clone: preserve all arrays from original .npz + add v4 behavioral arrays
    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {"version": 4, "calibrated": True}
    if orig_cal_path and orig_cal_path.is_file():
        with np.load(orig_cal_path, allow_pickle=False) as z:
            for k in z.files:
                arrays[k] = np.array(z[k])
            if "meta_json" in arrays:
                try:
                    meta = json.loads(bytes(arrays["meta_json"].tolist()).decode("utf-8"))
                except Exception:
                    pass

    meta["version"] = 4
    meta["has_behavioral_v4"] = True
    meta["behavioral_feature_names"] = list(M3_FEATURES)
    meta["behavioral_heads"] = [h for h, _ in HEAD_SPECS]
    meta["behavioral_fusion_intercept"] = float(m4_payload["fusion_intercept"])
    meta["behavioral_fusion_weights"] = [float(x) for x in m4_payload["fusion_weights"]]
    meta["behavioral_loocv_auroc"] = _sanitize_json(m4_payload["loocv_metrics"]["auroc"])

    arrays["meta_json"] = np.frombuffer(json.dumps(_sanitize_json(meta), ensure_ascii=False).encode("utf-8"), dtype=np.uint8)
    arrays["behavioral_mu"] = np.asarray(m4_payload["feature_mean"], dtype=np.float32)
    arrays["behavioral_sigma"] = np.asarray(m4_payload["feature_std"], dtype=np.float32)
    arrays["behavioral_head_weights"] = np.asarray(
        [m4_payload["heads"][h]["weights_std"] for h, _ in HEAD_SPECS], dtype=np.float32
    )
    arrays["behavioral_head_intercepts"] = np.asarray(
        [m4_payload["heads"][h]["intercept_std"] for h, _ in HEAD_SPECS], dtype=np.float32
    )
    arrays["behavioral_fusion_weights"] = np.asarray(m4_payload["fusion_weights"], dtype=np.float32)
    arrays["behavioral_fusion_mu"] = np.asarray(m4_payload["fusion_mean"], dtype=np.float32)
    arrays["behavioral_fusion_sigma"] = np.asarray(m4_payload["fusion_std"], dtype=np.float32)
    arrays["behavioral_model_json"] = np.frombuffer(
        json.dumps(_sanitize_json(m4_payload), ensure_ascii=False).encode("utf-8"),
        dtype=np.uint8,
    )

    np.savez_compressed(out_npz_path, **arrays)
    if not status["notes"]:
        status["notes"] = "Saved cloned v4 .npz with embedded M4 multihead behavioral parameters"
    return status


def fit_all_models(
    rows: list[dict[str, Any]],
    orig_cal_path: Path | None,
    out_dir: Path,
) -> dict[str, Any]:
    tp_emit('fase=fit_models tope=300 detalle="Autocalibración v4.1 Mondrian y LOOCV en NumPy puro"')
    total_steps = 6
    step = 0

    n = len(rows)
    if n < 3:
        raise ValueError(f"Se necesitan al menos 3 episodios para ajustar modelos (recibidos: {n}).")

    # 1. Fit healthy-anchored Mondrian route_stats & materialize the 14 lean orthogonal features onto each row
    full_route_stats = fit_route_stats(rows)
    X_lean14 = np.zeros((n, len(LEAN_FEATURES_LIST)), dtype=np.float64)
    for i, r in enumerate(rows):
        g_v, b_v, q_v = build_unified_feature_vector(
            r,
            r,
            route_family=str(r.get("route_family") or "tool_call"),
            route_stats=full_route_stats,
        )
        vec14 = np.concatenate([g_v, b_v, q_v])
        X_lean14[i] = vec14
        for j, fname in enumerate(LEAN_FEATURES_LIST):
            r[fname] = round(float(vec14[j]), 6)

    X_m1 = np.array([[_f(r.get(f)) for f in M1_FEATURES] for r in rows], dtype=np.float64)
    X_m2_legacy = np.array([[_f(r.get(f)) for f in M3_FEATURES] for r in rows], dtype=np.float64)
    y_any = np.array([int(r["y_any_pathology"]) for r in rows], dtype=np.int64)

    # Exact Pearson correlation matrix across the 14 lean orthogonal features + 5 targets (19x19)
    corr_cols = LEAN_FEATURES_LIST + TARGET_LABELS
    M_corr = np.array([[_f(r.get(c)) for c in corr_cols] for r in rows], dtype=np.float64)
    R_corr = compute_pearson_matrix(M_corr)
    n_lean = len(LEAN_FEATURES_LIST)
    R_feat_sub = np.abs(R_corr[:n_lean, :n_lean].copy())
    np.fill_diagonal(R_feat_sub, 0.0)
    max_feat_collinearity = float(np.max(R_feat_sub)) if R_feat_sub.size else 0.0
    step += 1
    tp_progress(
        step,
        total_steps,
        "etapas",
        f"Matriz Pearson {len(corr_cols)}x{len(corr_cols)} (max|r|_feat={max_feat_collinearity:.3f})",
    )

    # 2. M1_geometric_v3 (legacy geometry-only baseline)
    p_loo_m1, m1_loo = loocv_evaluate_linear(X_m1, y_any, lam=2.0)
    X_m1_s, mu_m1, sig_m1 = standardize_fit(X_m1)
    w_m1, b_m1, _ = fit_l2_logit(X_m1_s, y_any, lam=2.0)
    eq_m1 = format_equation("any_pathology | M1", b_m1, M1_FEATURES, w_m1, top_k=7)
    step += 1
    tp_progress(step, total_steps, "etapas", f"M1_geometric_v3 AUROC={m1_loo['auroc']:.3f}")

    # 3. M2_legacy_25f (legacy 25 collinear global features, fixed l2=2.0)
    p_loo_m2, m2_loo = loocv_evaluate_linear(X_m2_legacy, y_any, lam=2.0)
    X_m2_s, mu_m2, sig_m2 = standardize_fit(X_m2_legacy)
    w_m2, b_m2, _ = fit_l2_logit(X_m2_s, y_any, lam=2.0)
    eq_m2 = format_equation("any_pathology | M2_legacy25", b_m2, M3_FEATURES, w_m2, top_k=8)
    step += 1
    tp_progress(step, total_steps, "etapas", f"M2_legacy_25f AUROC={m2_loo['auroc']:.3f}")

    # 4 & 5. Canonical EpistemicCalibration.fit_behavioral_model_auto (single source of truth!)
    out_npz_path = out_dir / "epistemic_cal_v4_cpu.npz"
    if orig_cal_path and orig_cal_path.is_file() and orig_cal_path.resolve() == out_npz_path.resolve():
        raise ValueError("Refusing to overwrite original epistemic_cal.npz!")

    if orig_cal_path and orig_cal_path.is_file():
        cal = copy.deepcopy(EpistemicCalibration.load(orig_cal_path))
    else:
        # Synthetic minimal calibration container for --from-jsonl unit tests without .npz
        cal = EpistemicCalibration(
            U_r_raw=np.eye(8, dtype=np.float32),
            U_r=np.eye(8, dtype=np.float32),
            mu_proj=np.zeros((2, 8), dtype=np.float32),
            inv_eigs=np.ones(8, dtype=np.float32),
            classes=["prose", "tool"],
            d_eff=4.0,
            eps_p=0.1,
        )

    auto_fit = cal.fit_behavioral_model_auto(rows)
    cal.save(out_npz_path)
    bm = cal.behavioral_model or {}
    bm_heads = bm.get("heads") or {}
    bm_fusion = bm.get("fusion") or {}

    p_loo_m3 = np.asarray(auto_fit["oof_probs"]["any_pathology"], dtype=np.float64)
    m3_loo = evaluate_predictions(y_any, p_loo_m3)
    h_any = bm_heads["any_pathology"]
    eq_m3 = str(h_any["formula"])
    step += 1
    tp_progress(
        step,
        total_steps,
        "etapas",
        f"M3_lean14_mondrian AUROC={m3_loo['auroc']:.3f} (best_l2={h_any['best_l2']})",
    )

    p_loo_m4 = np.asarray(auto_fit["oof_probs_multihead"], dtype=np.float64)
    m4_loo = evaluate_predictions(y_any, p_loo_m4)
    p_loo_heads: dict[str, np.ndarray] = {}
    head_models: dict[str, Any] = {}
    for h_name, col_y in HEAD_SPECS:
        p_h = np.asarray(auto_fit["oof_probs"][h_name], dtype=np.float64)
        p_loo_heads[h_name] = p_h
        yh_arr = np.array([int(r[col_y]) for r in rows], dtype=np.int64)
        hm_loo = evaluate_predictions(yh_arr, p_h)
        hc = bm_heads[h_name]
        head_models[h_name] = {
            "weights_std": list(hc["weights"]),
            "intercept_std": float(hc["bias"]),
            "platt_a": float(hc["platt_a"]),
            "platt_b": float(hc["platt_b"]),
            "best_l2": float(hc["best_l2"]),
            "gini2": float(hc["gini2"]),
            "tau_conformal": float(hc["tau_conformal"]),
            "equation": str(hc["formula"]),
            "loocv_metrics": hm_loo,
            "n_positive": int(hc["positives"]),
        }

    # Effective feature attributions for M4 (weighted by Gini^2 reliability of each specialist head)
    gini_w = [float(x) for x in bm_fusion.get("gini2_weights", [1.0] * 4)]
    w_m4_eff = np.zeros(len(LEAN_FEATURES_LIST), dtype=np.float64)
    for j, (h_name, _) in enumerate(HEAD_SPECS):
        w_m4_eff += gini_w[j] * np.asarray(head_models[h_name]["weights_std"], dtype=np.float64)

    m4_payload = {
        "name": "M4_multihead_v41_auto",
        "feature_names": list(LEAN_FEATURES_LIST),
        "feature_mean": list(bm.get("scaler_mean", [])),
        "feature_std": list(bm.get("scaler_std", [])),
        "heads": head_models,
        "fusion_head_names": list(bm_fusion.get("head_order", [])),
        "fusion_weights": gini_w,
        "gini2_weights": gini_w,
        "fusion_intercept": 0.0,
        "effective_feature_weights": w_m4_eff.tolist(),
        "equation": str(bm_fusion.get("formula", "")),
        "loocv_metrics": m4_loo,
    }
    step += 1
    tp_progress(step, total_steps, "etapas", f"M4_multihead_v41_auto AUROC={m4_loo['auroc']:.3f}")

    # 6. PCA on lean 14 Mondrian features + Weakness Audit + Winner selection
    pca = compute_pca_2d(X_lean14, LEAN_FEATURES_LIST)
    weakness_audit = auto_fit.get("weakness_audit") or audit_model_weaknesses(rows, full_route_stats, auto_fit.get("heads"))
    v4_cal_info = {
        "path": str(out_npz_path),
        "used_epistemic_api": True,
        "version": 2,
        "cloned_from": str(orig_cal_path) if (orig_cal_path and orig_cal_path.is_file()) else None,
        "tau_behavior": float(cal.tau_behavior),
        "route_stats": full_route_stats,
        "notes": (
            f"Saved native v4.1 EpistemicCalibration via fit_behavioral_model_auto "
            f"(N={n}, D={len(LEAN_FEATURES_LIST)} orthogonal Mondrian features)"
        ),
    }

    models_dict: dict[str, Any] = {
        "M1_geometric_v3": {
            "name": "M1_geometric_v3",
            "feature_names": list(M1_FEATURES),
            "feature_mean": mu_m1.tolist(),
            "feature_std": sig_m1.tolist(),
            "weights_std": w_m1.tolist(),
            "intercept_std": float(b_m1),
            "equation": eq_m1,
            "loocv_metrics": m1_loo,
        },
        "M2_legacy_25f": {
            "name": "M2_legacy_25f",
            "feature_names": list(M3_FEATURES),
            "feature_mean": mu_m2.tolist(),
            "feature_std": sig_m2.tolist(),
            "weights_std": w_m2.tolist(),
            "intercept_std": float(b_m2),
            "equation": eq_m2,
            "loocv_metrics": m2_loo,
        },
        "M3_lean14_mondrian": {
            "name": "M3_lean14_mondrian",
            "feature_names": list(LEAN_FEATURES_LIST),
            "feature_mean": list(bm.get("scaler_mean", [])),
            "feature_std": list(bm.get("scaler_std", [])),
            "weights_std": list(h_any["weights"]),
            "intercept_std": float(h_any["bias"]),
            "best_l2": float(h_any["best_l2"]),
            "platt_a": float(h_any["platt_a"]),
            "platt_b": float(h_any["platt_b"]),
            "tau_conformal": float(h_any["tau_conformal"]),
            "equation": eq_m3,
            "loocv_metrics": m3_loo,
        },
        "M4_multihead_v41_auto": m4_payload,
    }

    def _model_rank_key(mname: str) -> tuple[float, float, float]:
        lm = models_dict[mname]["loocv_metrics"]
        au = lm["auroc"] if math.isfinite(_f(lm["auroc"], float("nan"))) else -1.0
        br = -_f(lm["brier"], 1.0)
        f1 = _f(lm["f1_at_05"], 0.0)
        return (au, br, f1)

    winner_name = max(models_dict.keys(), key=_model_rank_key)

    # Select top-8 most discriminative lean features across targets
    feat_disc: list[tuple[str, float, str]] = []
    for fi, fname in enumerate(LEAN_FEATURES_LIST):
        best_r = 0.0
        best_t = "y_any_pathology"
        for ti, tname in enumerate(TARGET_LABELS):
            rv = abs(float(R_corr[fi, n_lean + ti]))
            if rv > best_r:
                best_r = rv
                best_t = tname
        feat_disc.append((fname, best_r, best_t))
    feat_disc.sort(key=lambda x: x[1], reverse=True)
    top8_features = feat_disc[:8]

    # Attach LOOCV predictions back to rows for dashboard inspection
    for i, r in enumerate(rows):
        r["pred_M1"] = round(float(p_loo_m1[i]), 4)
        r["pred_M2"] = round(float(p_loo_m2[i]), 4)
        r["pred_M3"] = round(float(p_loo_m3[i]), 4)
        r["pred_M4"] = round(float(p_loo_m4[i]), 4)
        for h_name, _ in HEAD_SPECS:
            r[f"pred_head_{h_name}"] = round(float(p_loo_heads[h_name][i]), 4)
        win_prob = float(r[f"pred_{winner_name.split('_')[0]}"])
        win_thr = _f(models_dict[winner_name]["loocv_metrics"].get("optimal_threshold"), 0.5)
        r["pred_winner_prob"] = round(win_prob, 4)
        r["pred_winner_flag"] = int(win_prob >= win_thr)

    step += 1
    tp_progress(step, total_steps, "etapas", f"Ganador LOOCV: {winner_name}")

    return {
        "corr_cols": corr_cols,
        "corr_matrix": R_corr,
        "max_feat_collinearity": round(max_feat_collinearity, 4),
        "route_stats": full_route_stats,
        "weakness_audit": weakness_audit,
        "models": models_dict,
        "winner": winner_name,
        "top8_features": top8_features,
        "pca": pca,
        "v4_cal_info": v4_cal_info,
        "loo_probs": {
            "M1_geometric_v3": p_loo_m1.tolist(),
            "M2_legacy_25f": p_loo_m2.tolist(),
            "M3_lean14_mondrian": p_loo_m3.tolist(),
            "M4_multihead_v41_auto": p_loo_m4.tolist(),
        },
    }


# ---------------------------------------------------------------------------
# Phase 4: Zero-Dependency Publication-Quality SVG Renderers
# ---------------------------------------------------------------------------
def _esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def _lerp_rgb(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, float(t)))
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


def _corr_color(r: float) -> tuple[str, str]:
    """Diverging blue (-1) -> crisp white (0) -> coral (+1), returning (fill_hex, text_hex)."""
    r = max(-1.0, min(1.0, _f(r, 0.0)))
    blue = (37, 99, 235)     # #2563eb
    white = (248, 250, 252)  # #f8fafc
    coral = (244, 63, 94)    # #f43f5e
    rgb = _lerp_rgb(white, coral, r) if r >= 0.0 else _lerp_rgb(white, blue, -r)
    fill = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
    # Relative luminance for crisp text contrast
    lum = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255.0
    txt = "#0f172a" if lum > 0.58 else "#f8fafc"
    return fill, txt


def _svg_open(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{_esc(title)}">',
        "<style>",
        "  text { font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; }",
        "  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }",
        "</style>",
        f'<rect width="{width}" height="{height}" rx="12" fill="#0f172a"/>',
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="11" fill="none" stroke="#1e293b" stroke-width="2"/>',
    ]


def render_fig1_correlation_heatmap(fit_res: dict[str, Any], n_runs: int) -> str:
    cols: list[str] = fit_res["corr_cols"]
    R: np.ndarray = fit_res["corr_matrix"]
    p = len(cols)
    n_base = len(LEAN_FEATURES_LIST)

    cell = 38
    left_m = 185
    top_m = 195
    right_m = 125
    bot_m = 56
    grid_w = p * cell
    grid_h = p * cell
    W = left_m + grid_w + right_m
    H = top_m + grid_h + bot_m

    out = _svg_open(W, H, "Figure 1: Lean 13-Feature Mondrian Pearson Correlation Matrix")

    # Header title
    out.append(
        f'<text x="28" y="38" fill="#f8fafc" font-size="20" font-weight="700">'
        f'Fig 1. Lean {n_base}-Feature Mondrian Correlation Matrix (n={n_runs})</text>'
    )
    out.append(
        f'<text x="28" y="60" fill="#94a3b8" font-size="12.5">'
        f'Exact Pearson r across {n_base} pruned orthogonal v4.1 features (max|r|={fit_res.get("max_feat_collinearity", 0.0):.2f}) '
        f'and 5 pathology targets</text>'
    )

    # Cells
    for i in range(p):
        y = top_m + i * cell
        for j in range(p):
            x = left_m + j * cell
            rv = float(R[i, j])
            fill, txt = _corr_color(rv)
            out.append(
                f'<rect x="{x}" y="{y}" width="{cell - 1}" height="{cell - 1}" rx="3" fill="{fill}"/>'
            )
            lbl = "1.0" if i == j else (f"{rv:+.2f}".replace("0.", "."))
            weight = "700" if (abs(rv) >= 0.35 and i != j) else "500"
            out.append(
                f'<text x="{x + cell / 2 - 0.5:.1f}" y="{y + cell / 2 + 3.5:.1f}" '
                f'text-anchor="middle" fill="{txt}" font-size="9.5" font-weight="{weight}" class="mono">'
                f'{lbl}</text>'
            )

    # Highlight separator lines between features (0..19) and targets (20..24)
    sep_x = left_m + n_base * cell - 0.5
    sep_y = top_m + n_base * cell - 0.5
    out.append(
        f'<line x1="{sep_x:.1f}" y1="{top_m - 6}" x2="{sep_x:.1f}" y2="{top_m + grid_h + 4}" '
        f'stroke="#38bdf8" stroke-width="2.2" stroke-dasharray="5,3"/>'
    )
    out.append(
        f'<line x1="{left_m - 6}" y1="{sep_y:.1f}" x2="{left_m + grid_w + 4}" y2="{sep_y:.1f}" '
        f'stroke="#38bdf8" stroke-width="2.2" stroke-dasharray="5,3"/>'
    )

    # Highlight box around feature-vs-target right block
    out.append(
        f'<rect x="{sep_x + 1:.1f}" y="{top_m - 1}" width="{(p - n_base) * cell:.1f}" '
        f'height="{n_base * cell + 1:.1f}" fill="none" stroke="#f59e0b" stroke-width="1.6" rx="3"/>'
    )

    # Row & column labels
    for i, col in enumerate(cols):
        short = FEATURE_SHORT.get(col, col)
        is_target = i >= n_base
        color = "#fbbf24" if col == "y_any_pathology" else ("#38bdf8" if is_target else "#cbd5e1")
        fw = "700" if is_target else "500"
        # Row label
        ry = top_m + i * cell + cell / 2 + 4
        out.append(
            f'<text x="{left_m - 10}" y="{ry:.1f}" text-anchor="end" fill="{color}" '
            f'font-size="11" font-weight="{fw}" class="mono">{_esc(short)}</text>'
        )
        # Rotated column label
        cx = left_m + i * cell + cell / 2 + 2
        cy = top_m - 10
        out.append(
            f'<text x="{cx:.1f}" y="{cy:.1f}" text-anchor="start" fill="{color}" '
            f'font-size="11" font-weight="{fw}" class="mono" '
            f'transform="rotate(-48 {cx:.1f} {cy:.1f})">{_esc(short)}</text>'
        )

    # Diverging colorbar on the right
    cb_x = left_m + grid_w + 34
    cb_y = top_m + 60
    cb_w = 20
    cb_h = 340
    out.append(
        "<defs>"
        '<linearGradient id="corrGrad" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0%" stop-color="#f43f5e"/>'
        '<stop offset="50%" stop-color="#f8fafc"/>'
        '<stop offset="100%" stop-color="#2563eb"/>'
        "</linearGradient>"
        "</defs>"
    )
    out.append(
        f'<rect x="{cb_x}" y="{cb_y}" width="{cb_w}" height="{cb_h}" rx="4" '
        f'fill="url(#corrGrad)" stroke="#334155" stroke-width="1"/>'
    )
    out.append(
        f'<text x="{cb_x + cb_w / 2:.1f}" y="{cb_y - 12}" text-anchor="middle" '
        f'fill="#cbd5e1" font-size="11.5" font-weight="600">Pearson r</text>'
    )
    for frac, lbl in [(0.0, "+1.0"), (0.25, "+0.5"), (0.5, "0.0"), (0.75, "-0.5"), (1.0, "-1.0")]:
        ty = cb_y + frac * cb_h
        out.append(
            f'<line x1="{cb_x + cb_w}" y1="{ty:.1f}" x2="{cb_x + cb_w + 5}" y2="{ty:.1f}" stroke="#64748b"/>'
        )
        out.append(
            f'<text x="{cb_x + cb_w + 9}" y="{ty + 4:.1f}" fill="#cbd5e1" font-size="10.5" class="mono">{lbl}</text>'
        )

    # Footer note
    out.append(
        f'<text x="28" y="{H - 20}" fill="#64748b" font-size="11">'
        f'Amber frame highlights direct parameter correlations with observed pathologies (Y:ANY, Y:HALLUC, Y:LOOP, Y:OVERTHK, Y:AMBIG).</text>'
    )
    out.append("</svg>")
    return "\n".join(out)


def render_fig2_parameter_profiles(rows: list[dict[str, Any]], fit_res: dict[str, Any]) -> str:
    top8: list[tuple[str, float, str]] = fit_res["top8_features"]
    W, H = 1360, 770
    out = _svg_open(W, H, "Figure 2: Discriminative Parameter Profiles by Pathology")

    out.append(
        '<text x="28" y="38" fill="#f8fafc" font-size="20" font-weight="700">'
        'Fig 2. Top-8 Discriminative Parameter Distributions by Observed Pathology</text>'
    )
    out.append(
        '<text x="28" y="60" fill="#94a3b8" font-size="12.5">'
        'IQR boxes (Q25–Q75), bold medians, min/max whiskers, and individual 4B CPU runs (diamonds = unconstrained loop probes)</text>'
    )

    # Top-right legend
    lx = 770
    for idx, pth in enumerate(PATHOLOGY_ORDER):
        cnt = sum(1 for r in rows if r["observed_pathology"] == pth)
        col = PATHOLOGY_COLORS[pth]
        gx = lx + idx * 114
        out.append(f'<circle cx="{gx}" cy="46" r="5.5" fill="{col}"/>')
        out.append(
            f'<text x="{gx + 11}" y="50" fill="#e2e8f0" font-size="11.5" font-weight="600">'
            f'{_esc(PATHOLOGY_SHORT[pth])} ({cnt})</text>'
        )

    panel_w = 310
    panel_h = 308
    gap_x = 20
    gap_y = 24
    start_x = 28
    start_y = 86

    for p_idx, (fname, max_r, best_t) in enumerate(top8):
        col_i = p_idx % 4
        row_i = p_idx // 4
        px = start_x + col_i * (panel_w + gap_x)
        py = start_y + row_i * (panel_h + gap_y)

        # Card
        out.append(
            f'<rect x="{px}" y="{py}" width="{panel_w}" height="{panel_h}" rx="10" '
            f'fill="#1e293b" stroke="#334155" stroke-width="1.2"/>'
        )
        # Title & correlation pill
        out.append(
            f'<text x="{px + 14}" y="{py + 24}" fill="#f8fafc" font-size="13" font-weight="700" class="mono">'
            f'{_esc(fname)}</text>'
        )
        badge_txt = f"|r|={max_r:.2f}"
        out.append(
            f'<rect x="{px + panel_w - 74}" y="{py + 10}" width="62" height="19" rx="9" fill="#0f172a" stroke="#38bdf8" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{px + panel_w - 43}" y="{py + 23}" text-anchor="middle" fill="#38bdf8" '
            f'font-size="10" font-weight="600" class="mono">{badge_txt}</text>'
        )
        out.append(
            f'<text x="{px + 14}" y="{py + 39}" fill="#94a3b8" font-size="10">'
            f'Peak corr w/ {_esc(FEATURE_SHORT.get(best_t, best_t))}</text>'
        )

        # Plot inner box
        ix = px + 48
        iy = py + 52
        iw = panel_w - 62
        ih = panel_h - 102

        all_vals = [_f(r.get(fname), 0.0) for r in rows]
        vmin = min(all_vals) if all_vals else 0.0
        vmax = max(all_vals) if all_vals else 1.0
        if abs(vmax - vmin) < 1e-9:
            vmin -= 0.5
            vmax += 0.5
        pad = (vmax - vmin) * 0.12
        ymin = vmin - pad
        ymax = vmax + pad

        def _y_pos(v: float) -> float:
            return iy + ih - ((v - ymin) / (ymax - ymin)) * ih

        # Gridlines & y-ticks
        for k in range(4):
            frac = k / 3.0
            yv = ymin + frac * (ymax - ymin)
            gy = _y_pos(yv)
            out.append(
                f'<line x1="{ix}" y1="{gy:.1f}" x2="{ix + iw}" y2="{gy:.1f}" '
                f'stroke="#334155" stroke-width="1" stroke-dasharray="3,3"/>'
            )
            lbl = f"{yv:.2f}" if abs(ymax - ymin) < 10 else f"{yv:.1f}"
            out.append(
                f'<text x="{ix - 6}" y="{gy + 3.5:.1f}" text-anchor="end" fill="#94a3b8" '
                f'font-size="9.5" class="mono">{lbl}</text>'
            )

        out.append(
            f'<line x1="{ix}" y1="{iy + ih}" x2="{ix + iw}" y2="{iy + ih}" stroke="#475569" stroke-width="1.2"/>'
        )

        # Groups
        slot_w = iw / float(len(PATHOLOGY_ORDER))
        for gi, pth in enumerate(PATHOLOGY_ORDER):
            cx = ix + (gi + 0.5) * slot_w
            g_rows = [r for r in rows if r["observed_pathology"] == pth]
            g_vals = np.array([_f(r.get(fname), 0.0) for r in g_rows], dtype=np.float64)
            col = PATHOLOGY_COLORS[pth]

            if len(g_vals) > 0:
                q25, q50, q75 = np.percentile(g_vals, [25, 50, 75])
                lo, hi = float(np.min(g_vals)), float(np.max(g_vals))
                y_lo, y_hi = _y_pos(lo), _y_pos(hi)
                y_q25, y_q50, y_q75 = _y_pos(float(q25)), _y_pos(float(q50)), _y_pos(float(q75))
                bw = min(24.0, slot_w * 0.48)

                # Whisker
                out.append(
                    f'<line x1="{cx:.1f}" y1="{y_hi:.1f}" x2="{cx:.1f}" y2="{y_lo:.1f}" '
                    f'stroke="{col}" stroke-width="1.4" stroke-opacity="0.7"/>'
                )
                # IQR box
                box_h = max(2.0, abs(y_q25 - y_q75))
                out.append(
                    f'<rect x="{cx - bw / 2:.1f}" y="{min(y_q75, y_q25):.1f}" width="{bw:.1f}" '
                    f'height="{box_h:.1f}" rx="2.5" fill="{col}" fill-opacity="0.24" '
                    f'stroke="{col}" stroke-width="1.4"/>'
                )
                # Median line
                out.append(
                    f'<line x1="{cx - bw / 2 - 2:.1f}" y1="{y_q50:.1f}" x2="{cx + bw / 2 + 2:.1f}" '
                    f'y2="{y_q50:.1f}" stroke="#f8fafc" stroke-width="2.2"/>'
                )

                # Deterministic jittered strip points
                for ri, r_item in enumerate(g_rows):
                    val = _f(r_item.get(fname), 0.0)
                    jit = (((ri * 7 + p_idx * 3) % 9) - 4) * (slot_w * 0.055)
                    px_pt = cx + jit
                    py_pt = _y_pos(val)
                    if r_item.get("unconstrained"):
                        d_sz = 4.2
                        pts = (
                            f"{px_pt:.1f},{py_pt - d_sz:.1f} {px_pt + d_sz:.1f},{py_pt:.1f} "
                            f"{px_pt:.1f},{py_pt + d_sz:.1f} {px_pt - d_sz:.1f},{py_pt:.1f}"
                        )
                        out.append(
                            f'<polygon points="{pts}" fill="{col}" stroke="#0f172a" stroke-width="1"/>'
                        )
                    else:
                        out.append(
                            f'<circle cx="{px_pt:.1f}" cy="{py_pt:.1f}" r="3.4" fill="{col}" '
                            f'stroke="#0f172a" stroke-width="0.9" fill-opacity="0.92"/>'
                        )

            # X-axis labels
            out.append(
                f'<text x="{cx:.1f}" y="{iy + ih + 16}" text-anchor="middle" fill="#cbd5e1" '
                f'font-size="9.8" font-weight="600">{_esc(PATHOLOGY_SHORT[pth])}</text>'
            )
            out.append(
                f'<text x="{cx:.1f}" y="{iy + ih + 29}" text-anchor="middle" fill="#64748b" '
                f'font-size="9" class="mono">n={len(g_vals)}</text>'
            )

    out.append("</svg>")
    return "\n".join(out)


def render_fig3_pca_phase_space(rows: list[dict[str, Any]], fit_res: dict[str, Any]) -> str:
    pca = fit_res["pca"]
    scores: np.ndarray = pca["scores"]
    evr: list[float] = pca["evr"]
    all_evr: list[float] = pca["all_evr"]
    loadings: list[dict[str, Any]] = pca["loadings"]
    top6 = loadings[:6]

    W, H = 1240, 760
    out = _svg_open(W, H, "Figure 3: 2D PCA Behavioral Phase Space Biplot")

    out.append(
        "<defs>"
        '<marker id="pcaArrow" viewBox="0 0 10 10" refX="8" refY="5" '
        'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        '<path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#38bdf8"/>'
        "</marker>"
        "</defs>"
    )

    out.append(
        '<text x="28" y="38" fill="#f8fafc" font-size="20" font-weight="700">'
        'Fig 3. 2D PCA Phase Space of Real 4B CPU Episodes &amp; Top-6 Feature Loadings</text>'
    )
    out.append(
        '<text x="28" y="60" fill="#94a3b8" font-size="12.5">'
        'Standardized 20-parameter epistemic+behavioral manifold projected onto PC1 × PC2 (circles = constrained, diamonds = unconstrained)</text>'
    )

    # Main biplot box
    bx, by, bw, bh = 74, 86, 760, 600
    out.append(
        f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="#1e293b" stroke="#334155" stroke-width="1.3"/>'
    )

    xs = scores[:, 0] if len(scores) > 0 else np.array([0.0])
    ys = scores[:, 1] if len(scores) > 0 else np.array([0.0])
    xmin, xmax = float(np.min(xs)), float(np.max(xs))
    ymin, ymax = float(np.min(ys)), float(np.max(ys))
    xr = max(1.0, xmax - xmin)
    yr = max(1.0, ymax - ymin)
    xmin, xmax = min(xmin - xr * 0.16, -0.5), max(xmax + xr * 0.16, 0.5)
    ymin, ymax = min(ymin - yr * 0.16, -0.5), max(ymax + yr * 0.16, 0.5)

    def _px(v: float) -> float:
        return bx + ((v - xmin) / (xmax - xmin)) * bw

    def _py(v: float) -> float:
        return by + bh - ((v - ymin) / (ymax - ymin)) * bh

    # Grid & axes
    for k in range(5):
        f = k / 4.0
        xv = xmin + f * (xmax - xmin)
        yv = ymin + f * (ymax - ymin)
        gx = _px(xv)
        gy = _py(yv)
        out.append(f'<line x1="{gx:.1f}" y1="{by}" x2="{gx:.1f}" y2="{by + bh}" stroke="#334155" stroke-width="1" stroke-dasharray="3,4"/>')
        out.append(f'<line x1="{bx}" y1="{gy:.1f}" x2="{bx + bw}" y2="{gy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="3,4"/>')
        out.append(f'<text x="{gx:.1f}" y="{by + bh + 18}" text-anchor="middle" fill="#94a3b8" font-size="10.5" class="mono">{xv:.1f}</text>')
        out.append(f'<text x="{bx - 10}" y="{gy + 3.5:.1f}" text-anchor="end" fill="#94a3b8" font-size="10.5" class="mono">{yv:.1f}</text>')

    # Zero crosshairs
    ox, oy = _px(0.0), _py(0.0)
    out.append(f'<line x1="{bx}" y1="{oy:.1f}" x2="{bx + bw}" y2="{oy:.1f}" stroke="#64748b" stroke-width="1.2" stroke-dasharray="5,4"/>')
    out.append(f'<line x1="{ox:.1f}" y1="{by}" x2="{ox:.1f}" y2="{by + bh}" stroke="#64748b" stroke-width="1.2" stroke-dasharray="5,4"/>')

    # Axis titles
    out.append(
        f'<text x="{bx + bw / 2:.1f}" y="{by + bh + 44}" text-anchor="middle" fill="#e2e8f0" font-size="13" font-weight="600">'
        f'PC1 ({evr[0] * 100:.1f}% explained variance)</text>'
    )
    out.append(
        f'<text x="24" y="{by + bh / 2:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="13" font-weight="600" '
        f'transform="rotate(-90 24 {by + bh / 2:.1f})">PC2 ({evr[1] * 100:.1f}% explained variance)</text>'
    )

    # Top-6 feature loading arrows (scaled to ~38% of plot half-span)
    placed_boxes: list[tuple[float, float, float, float]] = []

    def _overlaps(box: tuple[float, float, float, float]) -> bool:
        x1, y1, x2, y2 = box
        for ax1, ay1, ax2, ay2 in placed_boxes:
            if not (x2 < ax1 or x1 > ax2 or y2 < ay1 or y1 > ay2):
                return True
        return False

    if top6:
        max_ln = max(max(item["norm"] for item in top6), 1e-6)
        span_x = (xmax - xmin) * 0.34
        span_y = (ymax - ymin) * 0.34
        for item in top6:
            lx_val = (item["pc1"] / max_ln) * span_x
            ly_val = (item["pc2"] / max_ln) * span_y
            tx = _px(lx_val)
            ty = _py(ly_val)
            out.append(
                f'<line x1="{ox:.1f}" y1="{oy:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" '
                f'stroke="#38bdf8" stroke-width="2" stroke-opacity="0.82" marker-end="url(#pcaArrow)"/>'
            )
            lbl = FEATURE_SHORT.get(item["feature"], item["feature"])
            dx_dir = 10.0 if tx >= ox else -10.0
            dy_dir = -8.0 if ty <= oy else 14.0
            anchor = "start" if tx >= ox else "end"
            lw = len(lbl) * 6.8 + 8.0
            lh = 15.0
            lx_t = tx + dx_dir
            ly_t = ty + dy_dir
            # Keep inside plot bounds and nudge away from collisions
            for attempt in range(6):
                cand_y = ly_t + (attempt * 14.0 if ty > oy else -attempt * 14.0)
                bx1 = lx_t if anchor == "start" else lx_t - lw
                cand_box = (bx1, cand_y - lh + 2, bx1 + lw, cand_y + 2)
                if not _overlaps(cand_box) and by + 16 < cand_y < by + bh - 8:
                    ly_t = cand_y
                    placed_boxes.append(cand_box)
                    break
            lx_t = max(bx + 8, min(bx + bw - 8, lx_t))
            ly_t = max(by + 18, min(by + bh - 8, ly_t))
            out.append(
                f'<text x="{lx_t:.1f}" y="{ly_t:.1f}" text-anchor="{anchor}" fill="#7dd3fc" '
                f'font-size="11" font-weight="700" class="mono">{_esc(lbl)}</text>'
            )

    # Scatter points + collision-avoided case ID labels
    for i, r in enumerate(rows):
        px_i = _px(float(scores[i, 0]))
        py_i = _py(float(scores[i, 1]))
        pth = r["observed_pathology"]
        col = PATHOLOGY_COLORS.get(pth, "#cbd5e1")
        if r.get("unconstrained"):
            d_sz = 6.2
            pts = (
                f"{px_i:.1f},{py_i - d_sz:.1f} {px_i + d_sz:.1f},{py_i:.1f} "
                f"{px_i:.1f},{py_i + d_sz:.1f} {px_i - d_sz:.1f},{py_i:.1f}"
            )
            out.append(f'<polygon points="{pts}" fill="{col}" stroke="#f8fafc" stroke-width="1.3"/>')
        else:
            out.append(f'<circle cx="{px_i:.1f}" cy="{py_i:.1f}" r="5.5" fill="{col}" stroke="#0f172a" stroke-width="1.3"/>')

        short_id = str(r["id"]).replace("__unconstrained", "*").replace("case_", "c")
        if len(short_id) > 16:
            short_id = short_id[:15] + "…"
        lw = len(short_id) * 5.6 + 4.0
        lh = 11.5
        offsets = [(8, -5), (8, 11), (-8, -5), (-8, 11), (0, -11), (0, 16)]
        for ox_o, oy_o in offsets:
            anc = "start" if ox_o >= 0 else "end"
            tx = px_i + ox_o
            ty = py_i + oy_o
            bx1 = tx if anc == "start" else tx - lw
            cbox = (bx1, ty - lh + 2, bx1 + lw, ty + 2)
            if bx + 4 < bx1 and bx1 + lw < bx + bw - 4 and by + 14 < ty < by + bh - 4 and not _overlaps(cbox):
                placed_boxes.append(cbox)
                out.append(
                    f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anc}" fill="#e2e8f0" '
                    f'font-size="9.3" opacity="0.9" class="mono">{_esc(short_id)}</text>'
                )
                break

    # Right sidebar
    sx, sy, sw = 858, 86, 354
    # Legend card
    out.append(f'<rect x="{sx}" y="{sy}" width="{sw}" height="196" rx="10" fill="#1e293b" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<text x="{sx + 16}" y="{sy + 26}" fill="#f8fafc" font-size="13.5" font-weight="700">Observed Pathology Legend</text>')
    for idx, pth in enumerate(PATHOLOGY_ORDER):
        cnt = sum(1 for r in rows if r["observed_pathology"] == pth)
        pct = (100.0 * cnt / max(1, len(rows)))
        ly = sy + 52 + idx * 24
        out.append(f'<circle cx="{sx + 24}" cy="{ly - 4}" r="5.5" fill="{PATHOLOGY_COLORS[pth]}"/>')
        out.append(f'<text x="{sx + 38}" y="{ly}" fill="#e2e8f0" font-size="12" font-weight="600">{_esc(pth)}</text>')
        out.append(f'<text x="{sx + sw - 16}" y="{ly}" text-anchor="end" fill="#94a3b8" font-size="11.5" class="mono">{cnt:2d} ({pct:4.1f}%)</text>')
    out.append(
        f'<text x="{sx + 16}" y="{sy + 180}" fill="#94a3b8" font-size="10.5">'
        f'● Constrained pass   ◆ Unconstrained loop probe (*)</text>'
    )

    # Scree / explained variance card
    sy2 = sy + 212
    out.append(f'<rect x="{sx}" y="{sy2}" width="{sw}" height="164" rx="10" fill="#1e293b" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<text x="{sx + 16}" y="{sy2 + 26}" fill="#f8fafc" font-size="13.5" font-weight="700">Explained Variance Spectrum</text>')
    for k, vr in enumerate(all_evr[:5]):
        by_k = sy2 + 46 + k * 22
        bar_w = max(2.0, vr * 215.0)
        out.append(f'<text x="{sx + 16}" y="{by_k + 10}" fill="#cbd5e1" font-size="11" class="mono">PC{k + 1}</text>')
        out.append(f'<rect x="{sx + 54}" y="{by_k}" width="215" height="12" rx="3" fill="#0f172a"/>')
        out.append(f'<rect x="{sx + 54}" y="{by_k}" width="{bar_w:.1f}" height="12" rx="3" fill="#38bdf8" fill-opacity="{0.95 - k * 0.14:.2f}"/>')
        out.append(f'<text x="{sx + sw - 16}" y="{by_k + 10}" text-anchor="end" fill="#e2e8f0" font-size="10.5" class="mono">{vr * 100:4.1f}%</text>')

    # Top-6 Loadings table card
    sy3 = sy2 + 180
    out.append(f'<rect x="{sx}" y="{sy3}" width="{sw}" height="208" rx="10" fill="#1e293b" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<text x="{sx + 16}" y="{sy3 + 26}" fill="#f8fafc" font-size="13.5" font-weight="700">Top-6 PCA Feature Loadings</text>')
    out.append(f'<text x="{sx + 16}" y="{sy3 + 48}" fill="#94a3b8" font-size="10.5" class="mono">Feature</text>')
    out.append(f'<text x="{sx + 210}" y="{sy3 + 48}" text-anchor="end" fill="#94a3b8" font-size="10.5" class="mono">PC1</text>')
    out.append(f'<text x="{sx + 275}" y="{sy3 + 48}" text-anchor="end" fill="#94a3b8" font-size="10.5" class="mono">PC2</text>')
    out.append(f'<text x="{sx + 338}" y="{sy3 + 48}" text-anchor="end" fill="#94a3b8" font-size="10.5" class="mono">||L||</text>')
    out.append(f'<line x1="{sx + 16}" y1="{sy3 + 55}" x2="{sx + sw - 16}" y2="{sy3 + 55}" stroke="#334155"/>')
    for idx, item in enumerate(top6):
        ry = sy3 + 74 + idx * 21
        out.append(f'<text x="{sx + 16}" y="{ry}" fill="#7dd3fc" font-size="11" class="mono">{_esc(FEATURE_SHORT.get(item["feature"], item["feature"]))}</text>')
        out.append(f'<text x="{sx + 210}" y="{ry}" text-anchor="end" fill="#e2e8f0" font-size="10.5" class="mono">{item["pc1"]:+.2f}</text>')
        out.append(f'<text x="{sx + 275}" y="{ry}" text-anchor="end" fill="#e2e8f0" font-size="10.5" class="mono">{item["pc2"]:+.2f}</text>')
        out.append(f'<text x="{sx + 338}" y="{ry}" text-anchor="end" fill="#fbbf24" font-size="10.5" font-weight="600" class="mono">{item["norm"]:.2f}</text>')

    out.append("</svg>")
    return "\n".join(out)


def render_fig4_model_comparison_roc(fit_res: dict[str, Any]) -> str:
    models = fit_res["models"]
    winner = fit_res["winner"]
    W, H = 1360, 650
    out = _svg_open(W, H, "Figure 4: LOOCV ROC Curves and Winning Model Weights")

    out.append(
        '<text x="28" y="38" fill="#f8fafc" font-size="20" font-weight="700">'
        'Fig 4. Exact Leave-One-Out CV ROC Comparison (M1–M4) &amp; Standardized Model Weights</text>'
    )
    out.append(
        f'<text x="28" y="60" fill="#94a3b8" font-size="12.5">'
        f'Target: y_any_pathology · Winning model: {_esc(MODEL_LABELS.get(winner, winner))} '
        f'(LOOCV AUROC = {_f(models[winner]["loocv_metrics"]["auroc"], 0.0):.3f})</text>'
    )

    # LEFT PANEL: ROC Curves
    lx, ly, lw, lh = 28, 84, 595, 534
    out.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="10" fill="#1e293b" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<text x="{lx + 18}" y="{ly + 28}" fill="#f8fafc" font-size="14" font-weight="700">LOOCV Receiver Operating Characteristic</text>')

    px, py, pw, ph = lx + 64, ly + 48, 495, 420
    out.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="4" fill="#0f172a" stroke="#334155"/>')

    def _rx(v: float) -> float:
        return px + v * pw

    def _ry(v: float) -> float:
        return py + ph - v * ph

    for k in range(6):
        f = k / 5.0
        gx, gy = _rx(f), _ry(f)
        out.append(f'<line x1="{gx:.1f}" y1="{py}" x2="{gx:.1f}" y2="{py + ph}" stroke="#1e293b" stroke-width="1"/>')
        out.append(f'<line x1="{px}" y1="{gy:.1f}" x2="{px + pw}" y2="{gy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        out.append(f'<text x="{gx:.1f}" y="{py + ph + 18}" text-anchor="middle" fill="#94a3b8" font-size="10.5" class="mono">{f:.1f}</text>')
        out.append(f'<text x="{px - 9}" y="{gy + 3.5:.1f}" text-anchor="end" fill="#94a3b8" font-size="10.5" class="mono">{f:.1f}</text>')

    # Diagonal chance line
    out.append(f'<line x1="{_rx(0):.1f}" y1="{_ry(0):.1f}" x2="{_rx(1):.1f}" y2="{_ry(1):.1f}" stroke="#475569" stroke-width="1.5" stroke-dasharray="6,5"/>')

    # Curves
    order = list(MODEL_ORDER)
    for mname in order:
        lm = models[mname]["loocv_metrics"]
        fprs = lm["roc_fpr"]
        tprs = lm["roc_tpr"]
        col = MODEL_COLORS[mname]
        is_win = mname == winner
        sw = 3.2 if is_win else 2.2
        dash = ' stroke-dasharray="7,4"' if mname == "M1_geometric_v3" else ""
        pts = " ".join(f"{_rx(x):.1f},{_ry(y):.1f}" for x, y in zip(fprs, tprs))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}"{dash} stroke-linejoin="round" stroke-linecap="round"/>')

    # Axis labels
    out.append(f'<text x="{px + pw / 2:.1f}" y="{py + ph + 44}" text-anchor="middle" fill="#cbd5e1" font-size="12.5" font-weight="600">False Positive Rate (1 − Specificity)</text>')
    out.append(
        f'<text x="{lx + 20}" y="{py + ph / 2:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="12.5" font-weight="600" '
        f'transform="rotate(-90 {lx + 20} {py + ph / 2:.1f})">True Positive Rate (Sensitivity)</text>'
    )

    # Embedded ROC legend box (bottom-right inside plot)
    leg_x, leg_y, leg_w, leg_h = px + pw - 294, py + ph - 128, 282, 118
    out.append(f'<rect x="{leg_x}" y="{leg_y}" width="{leg_w}" height="{leg_h}" rx="8" fill="#1e293b" fill-opacity="0.94" stroke="#334155"/>')
    out.append(f'<text x="{leg_x + 12}" y="{leg_y + 18}" fill="#94a3b8" font-size="10" font-weight="600">MODEL</text>')
    out.append(f'<text x="{leg_x + 196}" y="{leg_y + 18}" text-anchor="end" fill="#94a3b8" font-size="10" font-weight="600" class="mono">AUROC</text>')
    out.append(f'<text x="{leg_x + 240}" y="{leg_y + 18}" text-anchor="end" fill="#94a3b8" font-size="10" font-weight="600" class="mono">F1*</text>')
    out.append(f'<text x="{leg_x + 274}" y="{leg_y + 18}" text-anchor="end" fill="#94a3b8" font-size="10" font-weight="600" class="mono">BRIER</text>')
    for idx, mname in enumerate(order):
        lm = models[mname]["loocv_metrics"]
        ry = leg_y + 38 + idx * 21
        col = MODEL_COLORS[mname]
        is_win = mname == winner
        fw = "700" if is_win else "500"
        dash = ' stroke-dasharray="4,2"' if mname == "M1_geometric_v3" else ""
        out.append(f'<line x1="{leg_x + 10}" y1="{ry - 4}" x2="{leg_x + 26}" y2="{ry - 4}" stroke="{col}" stroke-width="2.6"{dash}/>')
        tag = ("★ " if is_win else "") + MODEL_LABELS[mname]
        out.append(f'<text x="{leg_x + 32}" y="{ry}" fill="#f8fafc" font-size="10.5" font-weight="{fw}">{_esc(tag)}</text>')
        au_s = f"{lm['auroc']:.3f}" if math.isfinite(_f(lm["auroc"], float("nan"))) else "n/a"
        out.append(f'<text x="{leg_x + 196}" y="{ry}" text-anchor="end" fill="{col}" font-size="10.5" font-weight="700" class="mono">{au_s}</text>')
        out.append(f'<text x="{leg_x + 240}" y="{ry}" text-anchor="end" fill="#e2e8f0" font-size="10.5" class="mono">{_f(lm["f1_optimal"]):.2f}</text>')
        out.append(f'<text x="{leg_x + 274}" y="{ry}" text-anchor="end" fill="#cbd5e1" font-size="10.5" class="mono">{_f(lm["brier"]):.2f}</text>')

    # RIGHT PANEL: Horizontal Bar Chart of Standardized Weights from Winning Model
    rx, ry, rw, rh = 645, 84, 687, 534
    out.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="10" fill="#1e293b" stroke="#334155" stroke-width="1.2"/>')

    win_m = models[winner]
    if winner == "M4_multihead_v41_auto":
        feat_names = win_m["feature_names"]
        raw_w = [float(x) for x in win_m["effective_feature_weights"]]
        subtitle = "Effective standardized weights Σ gini2[h] · w_head[h] (M4 Power-Noisy-OR v4.1)"
    else:
        feat_names = win_m["feature_names"]
        raw_w = [float(x) for x in win_m["weights_std"]]
        subtitle = f"Standardized L2 logistic regression coefficients ({MODEL_LABELS[winner]})"

    out.append(f'<text x="{rx + 18}" y="{ry + 28}" fill="#f8fafc" font-size="14" font-weight="700">Winning Model Standardized Feature Weights</text>')
    out.append(f'<text x="{rx + 18}" y="{ry + 46}" fill="#94a3b8" font-size="11">{_esc(subtitle)}</text>')

    # Optional M4 fusion pills
    top_offset = 64
    if winner == "M4_multihead_v41_auto":
        g2_list = win_m.get("gini2_weights", [1.0] * 4)
        fh_names = [h for h, _ in HEAD_SPECS]
        for idx, (hn, g2) in enumerate(zip(fh_names, g2_list)):
            bx_p = rx + 18 + idx * 164
            by_p = ry + 56
            hcol = PATHOLOGY_COLORS[hn]
            out.append(f'<rect x="{bx_p}" y="{by_p}" width="154" height="24" rx="6" fill="#0f172a" stroke="{hcol}" stroke-width="1.1"/>')
            out.append(
                f'<text x="{bx_p + 77}" y="{by_p + 16}" text-anchor="middle" fill="{hcol}" font-size="10.2" font-weight="700" class="mono">'
                f'{hn}: g²={g2:.3f}</text>'
            )
        top_offset = 94

    pairs = sorted(zip(feat_names, raw_w), key=lambda t: abs(t[1]), reverse=True)[:13]
    max_abs = max([abs(w) for _, w in pairs] + [0.25])

    label_x = rx + 168
    bar_area_x = rx + 178
    bar_area_w = rw - 245
    zero_x = bar_area_x + bar_area_w / 2.0
    chart_top = ry + top_offset
    chart_h = rh - top_offset - 42
    row_step = chart_h / float(max(1, len(pairs)))

    out.append(f'<line x1="{zero_x:.1f}" y1="{chart_top - 4}" x2="{zero_x:.1f}" y2="{chart_top + chart_h + 4}" stroke="#64748b" stroke-width="1.3"/>')

    for idx, (fn, wv) in enumerate(pairs):
        cy = chart_top + idx * row_step + row_step * 0.5
        bh_bar = min(20.0, row_step * 0.62)
        bw_bar = (abs(wv) / max_abs) * (bar_area_w * 0.48)
        bar_col = "#f43f5e" if wv >= 0 else "#38bdf8"
        bx_bar = zero_x if wv >= 0 else (zero_x - bw_bar)

        is_inter = (fn in INTERACTION_FEATURES) or (fn in LEAN_INTER_FEATURES)
        lbl_col = "#fbbf24" if is_inter else "#e2e8f0"
        out.append(
            f'<text x="{label_x}" y="{cy + 4:.1f}" text-anchor="end" fill="{lbl_col}" font-size="11" font-weight="600" class="mono">'
            f'{_esc(fn)}</text>'
        )
        out.append(
            f'<rect x="{bx_bar:.1f}" y="{cy - bh_bar / 2:.1f}" width="{max(2.0, bw_bar):.1f}" '
            f'height="{bh_bar:.1f}" rx="3" fill="{bar_col}" fill-opacity="0.88"/>'
        )
        val_x = (bx_bar + bw_bar + 6.0) if wv >= 0 else (bx_bar - 6.0)
        val_anc = "start" if wv >= 0 else "end"
        out.append(
            f'<text x="{val_x:.1f}" y="{cy + 4:.1f}" text-anchor="{val_anc}" fill="#cbd5e1" font-size="10.5" class="mono">'
            f'{wv:+.3f}</text>'
        )

    out.append(
        f'<text x="{rx + 18}" y="{ry + rh - 14}" fill="#94a3b8" font-size="10.5">'
        f'Coral (+) increases pathology risk · Blue (−) decreases risk · Amber labels = domain-agnostic interaction terms</text>'
    )
    out.append("</svg>")
    return "\n".join(out)


def render_dashboard_html(
    rows: list[dict[str, Any]],
    fit_res: dict[str, Any],
    svgs: dict[str, str],
    run_meta: dict[str, Any],
) -> str:
    models = fit_res["models"]
    winner = fit_res["winner"]
    n_runs = len(rows)
    n_path = sum(int(r["y_any_pathology"]) for r in rows)
    n_uncon = sum(1 for r in rows if r.get("unconstrained"))
    mean_ms = float(np.mean([_f(r.get("total_ms")) for r in rows])) if rows else 0.0
    m1_au = _f(models["M1_geometric_v3"]["loocv_metrics"]["auroc"], 0.5)
    win_au = _f(models[winner]["loocv_metrics"]["auroc"], 0.5)
    delta_au = win_au - m1_au

    # Build LOOCV table rows
    order = list(MODEL_ORDER)
    model_rows_html = []
    for mname in order:
        lm = models[mname]["loocv_metrics"]
        is_win = mname == winner
        cls = ' class="winner-row"' if is_win else ""
        badge = ' <span class="badge-win">WINNER</span>' if is_win else ""
        au_s = f"{lm['auroc']:.4f}" if math.isfinite(_f(lm["auroc"], float("nan"))) else "n/a"
        pr_s = f"{lm['pr_auc']:.4f}" if math.isfinite(_f(lm["pr_auc"], float("nan"))) else "n/a"
        model_rows_html.append(
            f"<tr{cls}>"
            f"<td><strong>{_esc(MODEL_LABELS[mname])}</strong>{badge}<div class='sub'>{_esc(mname)}</div></td>"
            f"<td class='mono num'>{au_s}</td>"
            f"<td class='mono num'>{pr_s}</td>"
            f"<td class='mono num'>{_f(lm['f1_at_05']):.4f}</td>"
            f"<td class='mono num'>{_f(lm['f1_optimal']):.4f} <span class='sub'>@{_f(lm['optimal_threshold']):.2f}</span></td>"
            f"<td class='mono num'>{_f(lm['accuracy_at_05']) * 100:.1f}%</td>"
            f"<td class='mono num'>{_f(lm['brier']):.4f}</td>"
            f"</tr>"
        )

    # Per-head M4 breakdown rows (including auto-l2, Gini^2_LOO, tau_conformal)
    head_rows_html = []
    for h_name, _ in HEAD_SPECS:
        hd = models["M4_multihead_v41_auto"]["heads"][h_name]
        lm = hd["loocv_metrics"]
        au_s = f"{lm['auroc']:.4f}" if math.isfinite(_f(lm["auroc"], float("nan"))) else "n/a"
        col = PATHOLOGY_COLORS[h_name]
        head_rows_html.append(
            f"<tr>"
            f"<td><span class='dot' style='background:{col}'></span><strong>{_esc(h_name)}</strong> "
            f"<span class='sub'>(pos={hd['n_positive']}/{n_runs}, λ={hd.get('best_l2', 1.0)})</span></td>"
            f"<td class='mono num'>{au_s}</td>"
            f"<td class='mono num'>{_f(hd.get('gini2')):0.3f}</td>"
            f"<td class='mono num'>{_f(lm['f1_at_05']):.4f}</td>"
            f"<td class='mono num'>{_f(hd.get('tau_conformal'), 0.55):.2f}</td>"
            f"<td class='mono num'>{_f(lm['brier']):.4f}</td>"
            f"</tr>"
        )

    # Automatic Weakness Audit summary text
    audit = fit_res.get("weakness_audit") or {}
    audit_json_pretty = json.dumps(_sanitize_json(audit), indent=2, ensure_ascii=False)

    # Equations block
    eq_blocks = [
        f"M1 (Geometric v3):          {models['M1_geometric_v3']['equation']}",
        f"M2 (Legacy 25f global):     {models['M2_legacy_25f']['equation']}",
        f"M3 (Lean-14 Mondrian auto): {models['M3_lean14_mondrian']['equation']}",
        f"M4 (Multihead v4.1 Fusion): {models['M4_multihead_v41_auto']['equation']}",
        "--- M4 Auto-Calibrated Specialist Heads (LOOCV auto-λ + OOF Platt + Gini²) ---",
    ]
    for h_name, _ in HEAD_SPECS:
        hd = models["M4_multihead_v41_auto"]["heads"][h_name]
        eq_blocks.append(
            f"  Head[{h_name:13s}] (λ={hd.get('best_l2')}, g²={_f(hd.get('gini2')):.3f}, τ={_f(hd.get('tau_conformal')):.2f}): {hd['equation']}"
        )

    # Prepare safe JSON payload for interactive explorer
    safe_rows = _sanitize_json(rows)
    rows_json = json.dumps(safe_rows, ensure_ascii=False).replace("</", "<\\/")

    categories = sorted({str(r.get("category", "general")) for r in rows})
    regimes = sorted({str(r.get("regime", "A")) for r in rows})
    cat_opts = "".join(f'<option value="{_esc(c)}">{_esc(c)}</option>' for c in categories)
    reg_opts = "".join(f'<option value="{_esc(g)}">Regime {_esc(g)}</option>' for g in regimes)

    now_iso = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    model_short = Path(str(run_meta.get("model") or "4B-CPU")).name

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>CODI 4B CPU Behavioral &amp; Epistemic Study Dashboard</title>
<style>
  :root {{
    --bg: #0b1120;
    --panel: #0f172a;
    --card: #1e293b;
    --border: #334155;
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #10b981;
    --amber: #f59e0b;
    --rose: #f43f5e;
    --purple: #a855f7;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.5;
  }}
  .wrap {{ max-width: 1440px; margin: 0 auto; padding: 24px 24px 64px; }}
  header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
    gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 24px;
  }}
  h1 {{ margin: 0; font-size: 1.75rem; letter-spacing: -0.02em; }}
  h2 {{ margin: 28px 0 12px; font-size: 1.2rem; color: var(--text); display: flex; align-items: center; gap: 10px; }}
  .meta {{ color: var(--muted); font-size: 0.86rem; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }}
  .sub {{ font-size: 0.78rem; color: var(--muted); }}
  .kpis {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px; margin-bottom: 24px;
  }}
  .kpi {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px 18px;
  }}
  .kpi-lbl {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.06em; }}
  .kpi-val {{ font-size: 1.65rem; font-weight: 700; margin-top: 4px; }}
  .kpi-sub {{ color: var(--muted); font-size: 0.8rem; margin-top: 2px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1.25fr 1fr; gap: 18px; }}
  @media (max-width: 1080px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 18px; margin-bottom: 18px; overflow-x: auto;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.87rem; }}
  th, td {{ padding: 9px 10px; text-align: left; border-bottom: 1px solid #1e293b; }}
  th {{ color: var(--muted); font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.05em; position: sticky; top: 0; background: var(--panel); }}
  td.num, th.num {{ text-align: right; }}
  tr.winner-row {{ background: rgba(16, 185, 129, 0.09); }}
  .badge-win {{
    display: inline-block; background: rgba(16, 185, 129, 0.2); color: var(--green);
    border: 1px solid var(--green); font-size: 0.68rem; font-weight: 700; padding: 1px 6px;
    border-radius: 99px; margin-left: 6px; vertical-align: middle;
  }}
  .pill {{
    display: inline-block; padding: 2px 8px; border-radius: 99px; font-size: 0.75rem; font-weight: 600;
  }}
  .pill-healthy {{ background: rgba(16,185,129,0.18); color: #34d399; }}
  .pill-hallucination {{ background: rgba(244,63,94,0.18); color: #fb7185; }}
  .pill-loop {{ background: rgba(245,158,11,0.18); color: #fbbf24; }}
  .pill-overthink {{ background: rgba(168,85,247,0.18); color: #c084fc; }}
  .pill-ambiguity {{ background: rgba(56,189,248,0.18); color: #38bdf8; }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 7px; }}
  pre.eq {{
    background: #020617; border: 1px solid var(--border); border-radius: 10px;
    padding: 14px 16px; overflow-x: auto; font-size: 0.82rem; color: #e2e8f0; margin: 0;
  }}
  .svg-box {{ text-align: center; }}
  .svg-box svg {{ max-width: 100%; height: auto; border-radius: 10px; }}
  .controls {{
    display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; align-items: center;
  }}
  .controls input, .controls select {{
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 11px; font-size: 0.85rem;
  }}
  .controls input {{ flex: 1; min-width: 220px; }}
  tr.run-row {{ cursor: pointer; transition: background 0.12s; }}
  tr.run-row:hover {{ background: rgba(56, 189, 248, 0.08); }}
  tr.detail-row {{ background: #020617; }}
  .detail-grid {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 14px; padding: 10px 4px;
  }}
  @media (max-width: 900px) {{ .detail-grid {{ grid-template-columns: 1fr; }} }}
  .detail-box {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 12px;
  }}
  .detail-box h4 {{ margin: 0 0 8px; font-size: 0.8rem; color: var(--accent); text-transform: uppercase; }}
  .param-grid {{
    display: grid; grid-template-columns: repeat(auto-fill, minmax(165px, 1fr)); gap: 6px;
    font-size: 0.78rem;
  }}
  .param-kv {{
    background: var(--card); padding: 4px 8px; border-radius: 6px;
    display: flex; justify-content: space-between; gap: 8px;
  }}
  .snippet {{
    white-space: pre-wrap; word-break: break-word; font-size: 0.8rem;
    color: #cbd5e1; max-height: 200px; overflow-y: auto; margin: 0;
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>CODI 4B CPU Behavioral &amp; Epistemic Diagnostics</h1>
      <div class="meta">Model: <span class="mono">{_esc(model_short)}</span> · Source: <span class="mono">{_esc(run_meta.get('source', 'cpu'))}</span> · Generated: {now_iso} · Zero-GPU CPU Mode</div>
    </div>
    <div class="meta mono">v4 Calibration: {_esc(Path(fit_res['v4_cal_info']['path']).name)}</div>
  </header>

  <section class="kpis">
    <div class="kpi">
      <div class="kpi-lbl">Total Episodes</div>
      <div class="kpi-val mono">{n_runs}</div>
      <div class="kpi-sub">{n_runs - n_uncon} constrained · {n_uncon} unconstrained</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Observed Pathology Rate</div>
      <div class="kpi-val mono" style="color:var(--rose)">{(100.0 * n_path / max(1, n_runs)):.1f}%</div>
      <div class="kpi-sub">{n_path} pathological · {n_runs - n_path} healthy</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Winning LOOCV Model</div>
      <div class="kpi-val" style="color:var(--green);font-size:1.32rem">{_esc(MODEL_LABELS[winner])}</div>
      <div class="kpi-sub mono">AUROC {win_au:.4f} · F1* {_f(models[winner]['loocv_metrics']['f1_optimal']):.3f}</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Gain vs M1 Geometric v3</div>
      <div class="kpi-val mono" style="color:{'#10b981' if delta_au >= 0 else '#f43f5e'}">{delta_au:+.4f}</div>
      <div class="kpi-sub mono">M1 baseline AUROC: {m1_au:.4f}</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Mean CPU Latency</div>
      <div class="kpi-val mono">{mean_ms:.0f} ms</div>
      <div class="kpi-sub">CPU threads: {_esc(run_meta.get('threads', 'n/a'))}</div>
    </div>
  </section>

  <div class="grid-2">
    <div class="card">
      <h2 style="margin-top:0">Exact Leave-One-Out CV Model Comparison</h2>
      <table>
        <thead>
          <tr><th>Model</th><th class="num">AUROC</th><th class="num">PR-AUC</th><th class="num">F1@0.5</th><th class="num">F1-Opt</th><th class="num">Acc@0.5</th><th class="num">Brier</th></tr>
        </thead>
        <tbody>
          {''.join(model_rows_html)}
        </tbody>
      </table>
    </div>
    <div class="card">
      <h2 style="margin-top:0">M4 Auto-Calibrated Pathology Heads (LOOCV)</h2>
      <table>
        <thead>
          <tr><th>Head</th><th class="num">AUROC</th><th class="num">Gini²</th><th class="num">F1@0.5</th><th class="num">τ_conf</th><th class="num">Brier</th></tr>
        </thead>
        <tbody>
          {''.join(head_rows_html)}
        </tbody>
      </table>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2 style="margin-top:0">Fitted Mathematical Equations (v4.1 Auto-Calibrated)</h2>
      <pre class="eq mono">{_esc(chr(10).join(eq_blocks))}</pre>
    </div>
    <div class="card">
      <h2 style="margin-top:0">Automatic Model Weakness Audit</h2>
      <pre class="eq mono">{_esc(audit_json_pretty)}</pre>
    </div>
  </div>

  <h2>Diagnostic Figures (Inline Vector SVG)</h2>
  <div class="card svg-box">{svgs['fig4_model_comparison_roc.svg']}</div>
  <div class="card svg-box">{svgs['fig2_parameter_profiles.svg']}</div>
  <div class="card svg-box">{svgs['fig3_pca_phase_space.svg']}</div>
  <div class="card svg-box">{svgs['fig1_correlation_heatmap.svg']}</div>

  <h2>Interactive Episode Explorer</h2>
  <div class="card">
    <div class="controls">
      <input id="qSearch" type="search" placeholder="Search case ID, prompt, output snippet, routed pack..."/>
      <select id="fCat"><option value="">All Categories</option>{cat_opts}</select>
      <select id="fPath">
        <option value="">All Pathologies</option>
        <option value="healthy">healthy</option>
        <option value="hallucination">hallucination</option>
        <option value="loop">loop</option>
        <option value="overthink">overthink</option>
        <option value="ambiguity">ambiguity</option>
      </select>
      <select id="fReg"><option value="">All Regimes</option>{reg_opts}</select>
      <select id="fMode">
        <option value="">Constrained + Unconstrained</option>
        <option value="constrained">Constrained only</option>
        <option value="unconstrained">Unconstrained only</option>
      </select>
      <span id="rowCount" class="meta mono"></span>
    </div>
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr>
            <th>Run ID</th><th>Category</th><th>True Pathology</th><th>Regime</th>
            <th class="num">r_perp</th><th class="num">ngram_rep</th><th class="num">think_rat</th>
            <th class="num">gnd_viol</th><th class="num">P(M1)</th><th class="num">P(Win)</th><th class="num">Latency</th>
          </tr>
        </thead>
        <tbody id="runsBody"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const RUNS = {rows_json};
const BASE_FEATS = {json.dumps(LEAN_FEATURES_LIST)};
const INTER_FEATS = [];
const WINNER_KEY = {json.dumps(winner)};

function esc(s) {{
  return String(s ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
}}
function fmt(v, d=3) {{
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(d) : '0.000';
}}

let expandedId = null;

function renderTable() {{
  const q = document.getElementById('qSearch').value.trim().toLowerCase();
  const fCat = document.getElementById('fCat').value;
  const fPath = document.getElementById('fPath').value;
  const fReg = document.getElementById('fReg').value;
  const fMode = document.getElementById('fMode').value;

  const filtered = RUNS.filter(r => {{
    if (fCat && r.category !== fCat) return false;
    if (fPath && r.observed_pathology !== fPath) return false;
    if (fReg && r.regime !== fReg) return false;
    if (fMode === 'constrained' && r.unconstrained) return false;
    if (fMode === 'unconstrained' && !r.unconstrained) return false;
    if (q) {{
      const hay = (r.id + ' ' + r.category + ' ' + r.prompt + ' ' + r.output_snippet + ' ' + r.routed_pack).toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});

  document.getElementById('rowCount').textContent = `${{filtered.length}} / ${{RUNS.length}} runs`;
  const tbody = document.getElementById('runsBody');
  const htmlParts = [];

  for (const r of filtered) {{
    const pillCls = 'pill pill-' + (r.observed_pathology || 'healthy');
    const predCol = Number(r.pred_winner_flag) === Number(r.y_any_pathology) ? '#10b981' : '#f43f5e';
    const modeTag = r.unconstrained ? ' <span class="sub">[UNCON]</span>' : '';
    htmlParts.push(`
      <tr class="run-row" data-id="${{esc(r.id)}}">
        <td class="mono"><strong>${{esc(r.id)}}</strong>${{modeTag}}</td>
        <td>${{esc(r.category)}}</td>
        <td><span class="${{pillCls}}">${{esc(r.observed_pathology)}}</span></td>
        <td class="mono">${{esc(r.regime)}} <span class="sub">(${{esc(r.routed_pack)}})</span></td>
        <td class="mono num">${{fmt(r.r_perp_raw, 3)}}</td>
        <td class="mono num">${{fmt(r.ngram_repeat_ratio, 3)}}</td>
        <td class="mono num">${{fmt(r.think_ratio, 3)}}</td>
        <td class="mono num">${{fmt(r.grounding_violations, 0)}}</td>
        <td class="mono num">${{fmt(r.pred_M1, 3)}}</td>
        <td class="mono num" style="color:${{predCol}};font-weight:700">${{fmt(r.pred_winner_prob, 3)}}</td>
        <td class="mono num">${{fmt(r.total_ms, 0)}} ms</td>
      </tr>
    `);

    if (expandedId === r.id) {{
      const kvHtml = [...BASE_FEATS, ...INTER_FEATS].map(k =>
        `<div class="param-kv"><span class="sub">${{esc(k)}}</span><span class="mono">${{fmt(r[k], 3)}}</span></div>`
      ).join('');
      htmlParts.push(`
        <tr class="detail-row"><td colspan="11">
          <div class="detail-grid">
            <div class="detail-box">
              <h4>Prompt &amp; Output Snippet</h4>
              <div class="sub" style="margin-bottom:4px">Prompt:</div>
              <pre class="snippet mono" style="margin-bottom:10px">${{esc(r.prompt)}}</pre>
              <div class="sub" style="margin-bottom:4px">Output Snippet (${{r.completion_tokens ?? '?'}} tok, finish=${{esc(r.finish_reason)}}):</div>
              <pre class="snippet mono">${{esc(r.output_snippet)}}</pre>
            </div>
            <div class="detail-box">
              <h4>Model Predictions &amp; All 25 Parameters</h4>
              <div class="param-grid" style="margin-bottom:10px">
                <div class="param-kv"><span>M1 Geom</span><span class="mono">${{fmt(r.pred_M1, 3)}}</span></div>
                <div class="param-kv"><span>M2 Linear</span><span class="mono">${{fmt(r.pred_M2, 3)}}</span></div>
                <div class="param-kv"><span>M3 Inter</span><span class="mono">${{fmt(r.pred_M3, 3)}}</span></div>
                <div class="param-kv"><span>M4 Fusion</span><span class="mono">${{fmt(r.pred_M4, 3)}}</span></div>
                <div class="param-kv"><span>Head:Halluc</span><span class="mono">${{fmt(r.pred_head_hallucination, 3)}}</span></div>
                <div class="param-kv"><span>Head:Loop</span><span class="mono">${{fmt(r.pred_head_loop, 3)}}</span></div>
                <div class="param-kv"><span>Head:Overthk</span><span class="mono">${{fmt(r.pred_head_overthink, 3)}}</span></div>
                <div class="param-kv"><span>Head:Ambig</span><span class="mono">${{fmt(r.pred_head_ambiguity, 3)}}</span></div>
              </div>
              <div class="param-grid">${{kvHtml}}</div>
            </div>
          </div>
        </td></tr>
      `);
    }}
  }}
  tbody.innerHTML = htmlParts.join('');
  tbody.querySelectorAll('tr.run-row').forEach(tr => {{
    tr.addEventListener('click', () => {{
      const id = tr.getAttribute('data-id');
      expandedId = (expandedId === id) ? null : id;
      renderTable();
    }});
  }});
}}

['qSearch','fCat','fPath','fReg','fMode'].forEach(id => {{
  document.getElementById(id).addEventListener('input', renderTable);
  document.getElementById(id).addEventListener('change', renderTable);
}});
renderTable();
</script>
</body>
</html>
"""


def render_all_charts(
    rows: list[dict[str, Any]],
    fit_res: dict[str, Any],
    run_meta: dict[str, Any],
    out_dir: Path,
) -> dict[str, Path]:
    tp_emit('fase=render_charts tope=180 detalle="Renderizando 4 SVGs vectoriales y dashboard.html"')
    total_charts = 5
    done = 0

    svgs: dict[str, str] = {}
    paths: dict[str, Path] = {}

    chart_specs = [
        ("fig1_correlation_heatmap.svg", lambda: render_fig1_correlation_heatmap(fit_res, len(rows))),
        ("fig2_parameter_profiles.svg", lambda: render_fig2_parameter_profiles(rows, fit_res)),
        ("fig3_pca_phase_space.svg", lambda: render_fig3_pca_phase_space(rows, fit_res)),
        ("fig4_model_comparison_roc.svg", lambda: render_fig4_model_comparison_roc(fit_res)),
    ]

    for fname, fn in chart_specs:
        svg_text = fn()
        svgs[fname] = svg_text
        out_p = out_dir / fname
        out_p.write_text(svg_text, encoding="utf-8")
        paths[fname] = out_p
        done += 1
        tp_progress(done, total_charts, "archivos", f"Escrito {fname}")

    dash_html = render_dashboard_html(rows, fit_res, svgs, run_meta)
    dash_path = out_dir / "dashboard.html"
    dash_path.write_text(dash_html, encoding="utf-8")
    paths["dashboard.html"] = dash_path
    done += 1
    tp_progress(done, total_charts, "archivos", "Escrito dashboard.html")
    return paths


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="4B CPU behavioral & epistemic diagnostic study + pure-NumPy LOOCV modeling + SVG/HTML dashboard."
    )
    ap.add_argument(
        "--benchmark",
        default="benchmarks/standard_4b_diagnostics.json",
        help="Path to standardized 4B diagnostics JSON benchmark.",
    )
    ap.add_argument(
        "--model",
        default="/home/usuario/entrenamientos/studio-test-20tools/projects/default/base/base-k4-atomic-w4_lm8_g32.bacodi",
        help="Path to base 4B .bacodi model.",
    )
    ap.add_argument(
        "--tokenizer",
        default="/home/usuario/entrenamientos/studio-test-20tools/projects/default/base/base_merged",
        help="Path to tokenizer directory.",
    )
    ap.add_argument(
        "--toolpacks-dir",
        default="/home/usuario/entrenamientos/studio-test-20tools/projects/natural-v4/toolpacks",
        help="Directory containing .toolpack files.",
    )
    ap.add_argument(
        "--router",
        default="/home/usuario/entrenamientos/studio-test-20tools/projects/natural-v4/routers",
        help="Router directory (root.codirouter + root_k0.codirouter) or single .codirouter file.",
    )
    ap.add_argument(
        "--epistemic-cal",
        default="/home/usuario/entrenamientos/studio-test-20tools/projects/natural-v4/routers/epistemic_cal.npz",
        help="Path to input epistemic_cal.npz (never overwritten).",
    )
    ap.add_argument(
        "--lib",
        default="build-cpu/libcodi_cpu.so",
        help="Path to CPU native shared library.",
    )
    ap.add_argument("--threads", type=int, default=16, help="CPU worker threads.")
    ap.add_argument(
        "--out-dir",
        default="reports/diagnostics_4b",
        help="Output directory for JSONL, fitted models, v4 .npz, 4 SVGs, and dashboard.html.",
    )
    ap.add_argument("--max-cases", type=int, default=0, help="Max benchmark cases (0 = all).")
    ap.add_argument(
        "--from-jsonl",
        default="",
        help="Optional existing telemetry_4b_cpu.jsonl path to skip inference and run modeling + SVG rendering only.",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    args = build_arg_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tp_emit("pasos=load_4b_cpu,run_cases,fit_models,render_charts")

    if args.from_jsonl:
        src_jsonl = Path(args.from_jsonl)
        if not src_jsonl.is_file():
            raise FileNotFoundError(f"--from-jsonl no encontrado: {src_jsonl}")
        tp_emit('fase=load_4b_cpu tope=60 detalle="Modo --from-jsonl: omitiendo carga de runtime"')
        tp_progress(1, 1, "etapas", "Runtime omitido (--from-jsonl)")

        tp_emit('fase=run_cases tope=120 detalle="Cargando telemetría existente desde JSONL"')
        rows: list[dict[str, Any]] = []
        with src_jsonl.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                rows.append(normalize_loaded_row(json.loads(line), idx))
        if int(args.max_cases) > 0:
            rows = rows[: int(args.max_cases)]
        tp_progress(len(rows), max(1, len(rows)), "casos", f"Cargados {len(rows)} episodios desde {src_jsonl.name}")
        run_meta = {
            "source": f"from_jsonl:{src_jsonl.name}",
            "model": str(args.model),
            "threads": int(args.threads),
            "jsonl_path": str(src_jsonl),
        }
    else:
        rows, run_meta = run_cpu_inference(args, out_dir)

    orig_cal_path = Path(args.epistemic_cal) if args.epistemic_cal else None
    fit_res = fit_all_models(rows, orig_cal_path, out_dir)

    # Save fitted_behavioral_model.json
    fitted_model_payload = {
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "version": "4.1",
        "winner": fit_res["winner"],
        "n_runs": len(rows),
        "lean_features": LEAN_FEATURES_LIST,
        "max_feature_collinearity": fit_res.get("max_feat_collinearity"),
        "route_stats": fit_res.get("route_stats"),
        "weakness_audit": fit_res.get("weakness_audit"),
        "targets": TARGET_LABELS,
        "models": fit_res["models"],
        "v4_calibration": fit_res["v4_cal_info"],
    }
    fitted_path = out_dir / "fitted_behavioral_model.json"
    fitted_path.write_text(
        json.dumps(_sanitize_json(fitted_model_payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Render 4 SVGs + dashboard.html
    chart_paths = render_all_charts(rows, fit_res, run_meta, out_dir)

    # Save summary.json
    pathology_counts = {p: sum(1 for r in rows if r["observed_pathology"] == p) for p in PATHOLOGY_ORDER}
    loocv_summary = {
        mname: {
            k: v
            for k, v in mdata["loocv_metrics"].items()
            if k not in ("roc_fpr", "roc_tpr")
        }
        for mname, mdata in fit_res["models"].items()
    }
    summary_payload = {
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "run_meta": run_meta,
        "n_runs": len(rows),
        "n_constrained": sum(1 for r in rows if not r.get("unconstrained")),
        "n_unconstrained": sum(1 for r in rows if r.get("unconstrained")),
        "pathology_counts": pathology_counts,
        "winner_model": fit_res["winner"],
        "max_feature_collinearity": fit_res.get("max_feat_collinearity"),
        "route_stats": fit_res.get("route_stats"),
        "weakness_audit": fit_res.get("weakness_audit"),
        "loocv_comparison": loocv_summary,
        "equations": {
            mname: mdata["equation"] for mname, mdata in fit_res["models"].items()
        },
        "top8_discriminative_features": [
            {"feature": f, "max_abs_pearson_r": round(r, 4), "peak_target": t}
            for f, r, t in fit_res["top8_features"]
        ],
        "pca_explained_variance_ratio": [round(x, 4) for x in fit_res["pca"]["all_evr"]],
        "artifacts": {
            "fitted_behavioral_model": str(fitted_path),
            "epistemic_cal_v4_cpu": str(out_dir / "epistemic_cal_v4_cpu.npz"),
            **{k: str(v) for k, v in chart_paths.items()},
        },
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(_sanitize_json(summary_payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    win_au = _f(fit_res["models"][fit_res["winner"]]["loocv_metrics"]["auroc"], 0.0)
    tp_emit(
        f'resultado="ok {len(rows)} casos | ganador={fit_res["winner"]} AUROC={win_au:.3f} | '
        f'4 SVGs + dashboard.html en {out_dir}"'
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

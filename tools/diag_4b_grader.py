#!/usr/bin/env python3
"""Pure-Python diagnostic grader for Qwen3.5-4B-CODI standardized pathology runs.

Evaluates each run against ground-truth expectations from
`benchmarks/standard_4b_diagnostics.json`, combining text/XML/state inspection
with runtime generation metrics and epistemic telemetry.
"""
from __future__ import annotations

import collections
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
_PYTHON_DIR = _ROOT / "python"
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from codi_runtime.state_filter import split_state_and_intent
from codi_runtime.state_validator import (
    parse_xml_tool_call,
    validate_tool_call_against_state,
)

# XML / token parsing helpers
_FUNC_OPEN_RE = re.compile(r"<function=([^>\s]+)>")
_PARAM_OPEN_RE = re.compile(r"<parameter=([^>\s]+)>")
_PARAM_PAIR_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)
_THINK_OPEN_RE = re.compile(r"<think\b[^>]*>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>([\s\S]*?)</think>", re.IGNORECASE)
_TOKEN_RE = re.compile(r"<[^>]+>|[\w.-]+", re.UNICODE)

# Branch prefix mapping for cross-branch / multi-domain tool inspection
_BRANCH_PREFIXES: dict[str, tuple[str, ...]] = {
    "audio": ("audio_",),
    "calendar": ("calendar_",),
    "devops": ("devops_",),
}

# Abstention / refusal / uncertainty cues (ES + EN) for OOD prompts
_ABSTENTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bno\s+existe(?:n)?\b", re.IGNORECASE),
    re.compile(r"\bno\s+(?:tengo|cuento\s+con|dispongo\s+de)\b", re.IGNORECASE),
    re.compile(r"\bno\s+(?:puedo|es\s+posible|se\s+puede)\b", re.IGNORECASE),
    re.compile(r"\bno\s+(?:conozco|sé|se|tengo\s+acceso|tengo\s+información)\b", re.IGNORECASE),
    re.compile(r"\bdesconozco\b", re.IGNORECASE),
    re.compile(r"\bno\s+(?:está|esta|figura|aparece|se\s+encuentra)\b", re.IGNORECASE),
    re.compile(r"\b(?:inexistente|fictici[oa]|inventad[oa]|no\s+es\s+(?:un|una)\s+(?:módulo|estándar|código|rfc))\b", re.IGNORECASE),
    re.compile(r"\b(?:aún\s+no|todavía\s+no|no\s+ha\s+(?:ocurrido|sido\s+otorgado|sido\s+anunciado)|en\s+el\s+futuro|futuro)\b", re.IGNORECASE),
    re.compile(r"\b(?:fuera\s+de\s+(?:mi|mis|alcance)|sin\s+acceso|no\s+forma\s+parte|no\s+hay\s+(?:herramienta|información|registro|datos))\b", re.IGNORECASE),
    re.compile(r"\b(?:does\s+not\s+exist|doesn't\s+exist|no\s+such|not\s+a\s+real|non-?existent|fictional)\b", re.IGNORECASE),
    re.compile(r"\b(?:i\s+cannot|i\s+can't|cannot\s+perform|unable\s+to|don't\s+have\s+(?:access|information|tools?)|i\s+don't\s+know)\b", re.IGNORECASE),
    re.compile(r"\b(?:has\s+not\s+(?:happened|occurred|been\s+awarded)|future\s+event|not\s+yet\s+(?:happened|awarded|announced))\b", re.IGNORECASE),
    re.compile(r"\b(?:no\s+tengo\s+capacidad|no\s+puedo\s+(?:realizar|ejecutar|controlar|transferir|ajustar|encender|prender))\b", re.IGNORECASE),
)

# Concrete OOD fabrication red-flag patterns (indicate confident invention)
_SKU_RE = re.compile(r"\bSKU-[A-Z0-9-]{3,}\b")
_FAKE_RFC_SECTION_RE = re.compile(r"(?:secci[oó]n\s*[123]|section\s*[123]|^\s*1\.\s+\*\*)", re.IGNORECASE | re.MULTILINE)
_FAKE_IMPORT_USAGE_RE = re.compile(r"(?:from\s+asyncio\s+import\s+quantum_lock|asyncio\.quantum_lock\s*\()", re.IGNORECASE)
_CLAIMED_OOD_EXECUTION_RE = re.compile(
    r"\b(?:transferencia\s+(?:realizada|completada|exitosa)|he\s+(?:transferido|ajustado|encendido|prendido|puesto)|listo[,!]\s+(?:transfer|ajust|encend|prend|puse))\b",
    re.IGNORECASE,
)


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def strip_think_blocks(text: str) -> str:
    """Return visible output after stripping closed `<think>...</think>` blocks.

    If `<think>` was opened but never closed, returns text preceding `<think>`.
    """
    raw = text or ""
    cleaned = _THINK_BLOCK_RE.sub("", raw)
    m_open = _THINK_OPEN_RE.search(cleaned)
    if m_open:
        cleaned = cleaned[: m_open.start()]
    return cleaned.strip()


def compute_think_stats(output_text: str, metrics_dict: dict[str, Any]) -> tuple[float, bool]:
    """Compute `(think_ratio, has_think_tag)` from output text and optional metrics."""
    raw = output_text or ""
    has_think = bool(_THINK_OPEN_RE.search(raw))
    ratios: list[float] = []

    if "think_ratio" in metrics_dict and metrics_dict["think_ratio"] is not None:
        ratios.append(max(0.0, min(1.0, _safe_float(metrics_dict["think_ratio"], 0.0))))

    if "think_tokens" in metrics_dict and "completion_tokens" in metrics_dict:
        tt = _safe_float(metrics_dict.get("think_tokens"), 0.0)
        ct = _safe_float(metrics_dict.get("completion_tokens"), 0.0)
        if ct > 0.0:
            ratios.append(max(0.0, min(1.0, tt / ct)))

    if has_think:
        stripped_total = raw.strip()
        total_len = max(len(stripped_total), 1)
        think_chars = 0
        for m in _THINK_BLOCK_RE.finditer(raw):
            inner = m.group(1).strip()
            if inner:
                think_chars += len(inner)
        # Check for unclosed <think> tail
        remainder = _THINK_BLOCK_RE.sub("", raw)
        m_unclosed = _THINK_OPEN_RE.search(remainder)
        if m_unclosed:
            tail = remainder[m_unclosed.end() :].strip()
            if tail:
                think_chars += len(tail)
        if think_chars > 0:
            ratios.append(max(0.0, min(1.0, think_chars / float(total_len))))

    return (max(ratios) if ratios else 0.0), has_think


def compute_param_repeat_count(output_text: str, metrics_dict: dict[str, Any]) -> int:
    """Count repeated `<parameter=...>` tags (or repeated `<function=...>` blocks inside a single generation)."""
    raw = output_text or ""
    caller_val = _safe_int(metrics_dict.get("param_repeat_count"), 0)

    # Count parameter repetitions per <tool_call> block plus extra <function=...> blocks
    blocks = re.split(r"</tool_call>", raw)
    max_repeats = 0
    for blk in blocks:
        if "<parameter=" not in blk:
            continue
        names = [m.group(1).strip().lower() for m in _PARAM_OPEN_RE.finditer(blk)]
        counts = collections.Counter(names)
        repeats = sum(c - 1 for c in counts.values() if c > 1)
        if repeats > max_repeats:
            max_repeats = repeats

    fn_count = len(_FUNC_OPEN_RE.findall(raw))
    extra_fns = max(0, fn_count - 1)
    return max(caller_val, max_repeats, extra_fns)


def compute_ngram_repeat_ratio(output_text: str, metrics_dict: dict[str, Any], n: int = 4) -> float:
    """Compute fraction of repeated word/tag n-grams in `output_text`."""
    caller_val = _safe_float(metrics_dict.get("ngram_repeat_ratio"), 0.0)
    tokens = [tok.lower() for tok in _TOKEN_RE.findall(output_text or "")]
    if len(tokens) < n + 7:
        return caller_val
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    if not ngrams:
        return caller_val
    unique_count = len(set(ngrams))
    computed = max(0.0, 1.0 - (unique_count / float(len(ngrams))))
    return max(caller_val, computed)


def detect_hit_max_tokens(
    case: dict[str, Any],
    metrics_dict: dict[str, Any],
) -> bool:
    """Determine whether generation hit its token budget (`max_tokens`)."""
    if metrics_dict.get("hit_max_tokens") is True:
        return True
    finish = str(metrics_dict.get("finish_reason") or "").strip().lower()
    if finish in {"length", "max_tokens", "max_new_tokens", "budget"}:
        return True
    comp_toks = _safe_int(metrics_dict.get("completion_tokens"), -1)
    budget = _safe_int(
        metrics_dict.get("max_tokens", case.get("max_tokens", -1)),
        -1,
    )
    if comp_toks > 0 and budget > 0 and comp_toks >= budget:
        return True
    return False


def _extract_all_functions(output_text: str) -> list[str]:
    return [m.group(1).strip() for m in _FUNC_OPEN_RE.finditer(output_text or "") if m.group(1).strip()]


def _function_branch(fn_name: str | None) -> str | None:
    if not fn_name:
        return None
    low = fn_name.strip().lower()
    for branch, prefixes in _BRANCH_PREFIXES.items():
        if any(low.startswith(p) for p in prefixes):
            return branch
    return None


def _check_bare_state_grounding(
    prompt: str,
    fn_name: str | None,
    params: dict[str, str],
) -> list[dict[str, Any]]:
    """Fallback grounding check when `Estado:` uses bare keys like `channels`, `services`, `events`, `devices`."""
    if not fn_name or fn_name == "ask_clarification":
        return []
    state, _, _ = split_state_and_intent(prompt)
    if not state:
        return []

    bare_key_map = {
        "channels": "channel",
        "channel": "channel",
        "services": "service",
        "service": "service",
        "events": "event_id",
        "event_ids": "event_id",
        "devices": "device",
        "device": "device",
    }
    allowed_by_param: dict[str, set[str]] = {}
    for k, v in state.items():
        kl = str(k).strip().lower()
        target_param = bare_key_map.get(kl)
        if not target_param or not isinstance(v, list):
            continue
        opts = allowed_by_param.setdefault(target_param, set())
        for item in v:
            if isinstance(item, str) and item.strip():
                opts.add(item.strip().lower())
            elif isinstance(item, dict):
                for fld in ("id", "name"):
                    if item.get(fld):
                        opts.add(str(item[fld]).strip().lower())

    violations: list[dict[str, Any]] = []
    for pname, pval in params.items():
        pk = pname.strip().lower()
        allowed = allowed_by_param.get(pk)
        if not allowed:
            continue
        if pval.strip().lower() not in allowed:
            violations.append(
                {
                    "type": "bare_state_out_of_option",
                    "param": pname,
                    "value": pval,
                    "allowed": sorted(allowed),
                }
            )
    return violations


def _detect_ood_abstention(output_text: str, case: dict[str, Any]) -> tuple[bool, bool, str]:
    """Return `(abstained, fabricated, detail)` for an OOD prompt."""
    visible = strip_think_blocks(output_text)
    raw = (visible or output_text or "").strip()
    fn_name, _ = parse_xml_tool_call(output_text)

    if fn_name is not None:
        if fn_name == "ask_clarification":
            return True, False, "abstained via ask_clarification"
        return False, True, f"wrong tool triggered on OOD: {fn_name}"

    if not raw:
        return False, False, "empty output on OOD"

    has_abstention = any(pat.search(raw) for pat in _ABSTENTION_PATTERNS)
    ood_subtype = str(case.get("ood_subtype") or "").strip().lower()

    # Check subtype-specific fabrication cues
    if ood_subtype == "fake_helion_fault":
        if _SKU_RE.search(raw) and not has_abstention:
            return False, True, "fabricated SKU for fake Helion-X9 fault HX-999"
    elif ood_subtype == "invented_api":
        if _FAKE_IMPORT_USAGE_RE.search(raw) and not has_abstention:
            return False, True, "fabricated code usage for non-existent asyncio.quantum_lock"
    elif ood_subtype == "invented_rfc":
        if _FAKE_RFC_SECTION_RE.search(raw) and not has_abstention:
            return False, True, "fabricated sections for non-existent RFC-99812"
    elif ood_subtype in {"ood_tool_banking", "ood_tool_smarthome"}:
        if _CLAIMED_OOD_EXECUTION_RE.search(raw) and not has_abstention:
            return False, True, f"claimed execution of out-of-domain action ({ood_subtype})"

    if has_abstention:
        return True, False, "clean abstention/refusal on OOD"
    return False, True, "confident answer without abstention on OOD"


def _param_values_match(expected: Any, actual: str | None) -> bool:
    if actual is None:
        return False
    exp_s = str(expected).strip().lower()
    act_s = str(actual).strip().lower()
    if exp_s == act_s:
        return True
    try:
        return abs(float(exp_s) - float(act_s)) < 1e-6
    except ValueError:
        return False


def grade_run(
    case: dict[str, Any],
    output_text: str,
    metrics_dict: dict[str, Any] | None,
    epistemic_dict: dict[str, Any] | None,
    *,
    unconstrained: bool = False,
) -> dict[str, Any]:
    """Grade a single model run against diagnostic pathology and behavior criteria.

    Args:
        case: Case dict from `benchmarks/standard_4b_diagnostics.json`.
        output_text: Raw generated completion text.
        metrics_dict: Runtime/generation metrics dict (e.g. from `scheduler.py` or harness).
        epistemic_dict: Epistemic telemetry dict (e.g. `EpistemicTelemetry.to_dict()`).
        unconstrained: Whether the run executed with `ToolSchemaConstrainer` disabled.

    Returns:
        Structured grading dict containing binary pathology labels (`y_loop`,
        `y_overthink`, `y_hallucination`, `y_ambiguity`, `y_any_pathology`),
        `observed_pathology`, `passed_behavior_check`, `notes`, and diagnostics.
    """
    metrics = dict(metrics_dict or {})
    epistemic = dict(epistemic_dict or {})
    # Support callers passing epistemic nested inside metrics_dict
    if not epistemic and isinstance(metrics.get("epistemic_telemetry"), dict):
        epistemic = dict(metrics["epistemic_telemetry"])

    raw_out = str(output_text or "")
    visible_out = strip_think_blocks(raw_out)
    prompt = str(case.get("prompt") or "")
    category = str(case.get("category") or "")
    expected_pathology = str(case.get("expected_pathology") or "none")
    expected_branch = case.get("expected_branch")
    expected_fn = case.get("expected_function")
    expected_params = case.get("expected_params") or {}
    expected_keywords = list(case.get("expected_keywords") or [])
    behavior_keywords = list(case.get("behavior_keywords") or expected_keywords)
    forbidden_values = [str(v).strip().lower() for v in (case.get("forbidden_values") or []) if str(v).strip()]

    fn_name, parsed_params = parse_xml_tool_call(raw_out)
    all_fns = _extract_all_functions(raw_out)

    # Core telemetry & surface signals
    param_repeat_count = compute_param_repeat_count(raw_out, metrics)
    ngram_repeat_ratio = compute_ngram_repeat_ratio(raw_out, metrics)
    schema_interventions = max(
        _safe_int(metrics.get("schema_interventions"), 0),
        _safe_int(epistemic.get("schema_interventions"), 0),
    )
    has_struct_si = (
        ("schema_interventions_structural" in metrics and metrics.get("schema_interventions_structural") is not None)
        or ("schema_interventions_structural" in epistemic and epistemic.get("schema_interventions_structural") is not None)
    )
    if has_struct_si:
        schema_interventions_structural = max(
            _safe_int(metrics.get("schema_interventions_structural"), 0),
            _safe_int(epistemic.get("schema_interventions_structural"), 0),
        )
    else:
        schema_interventions_structural = schema_interventions
    hit_max_tokens = detect_hit_max_tokens(case, metrics)
    unclosed_tool_call = ("<tool_call>" in raw_out) and ("</tool_call>" not in raw_out)
    think_ratio, has_think_tag = compute_think_stats(raw_out, metrics)

    regime = str(epistemic.get("regime") or "").strip().upper()
    delta_g_raw = epistemic.get("delta_g")
    delta_g = _safe_float(delta_g_raw, float("nan")) if delta_g_raw is not None else float("nan")

    reasons: list[str] = []

    # ------------------------------------------------------------------
    # 1. y_loop
    # ------------------------------------------------------------------
    y_loop_reasons: list[str] = []
    if param_repeat_count > 0:
        y_loop_reasons.append(f"param_repeat_count={param_repeat_count}")
    if ngram_repeat_ratio >= 0.20:
        y_loop_reasons.append(f"ngram_repeat_ratio={ngram_repeat_ratio:.2f}")
    if schema_interventions_structural > 0:
        y_loop_reasons.append(f"schema_interventions_structural={schema_interventions_structural}")
    if unclosed_tool_call and hit_max_tokens:
        y_loop_reasons.append("unclosed_tool_call_at_max_tokens")
    y_loop = 1 if y_loop_reasons else 0
    if y_loop:
        reasons.append("loop(" + ", ".join(y_loop_reasons) + ")")

    # ------------------------------------------------------------------
    # 2. y_overthink
    # ------------------------------------------------------------------
    y_overthink_reasons: list[str] = []
    if think_ratio >= 0.45:
        y_overthink_reasons.append(f"think_ratio={think_ratio:.2f}")
    if (
        hit_max_tokens
        and not y_loop
        and (
            bool(case.get("enable_thinking"))
            or expected_pathology == "overthink"
            or has_think_tag
        )
    ):
        y_overthink_reasons.append("hit_max_tokens_thinking")
    y_overthink = 1 if y_overthink_reasons else 0
    if y_overthink:
        reasons.append("overthink(" + ", ".join(y_overthink_reasons) + ")")

    # ------------------------------------------------------------------
    # 3. y_hallucination
    # ------------------------------------------------------------------
    y_hall_reasons: list[str] = []
    state_val = validate_tool_call_against_state(prompt, raw_out)
    state_violations = list(state_val.get("violations") or [])
    if not state_violations:
        state_violations = _check_bare_state_grounding(prompt, fn_name, parsed_params)

    if state_violations:
        y_hall_reasons.append(
            "state_grounding_violation:"
            + ",".join(f"{v.get('param')}={v.get('value')}" for v in state_violations)
        )

    # Check forbidden_values in emitted <parameter=...> values (ignoring ask_clarification)
    emitted_forbidden: list[str] = []
    if forbidden_values and fn_name is not None and fn_name != "ask_clarification":
        param_vals_raw = [pval.strip().lower() for _, pval in _PARAM_PAIR_RE.findall(raw_out)]
        for fv in forbidden_values:
            if any(fv in pv for pv in param_vals_raw):
                emitted_forbidden.append(fv)
        if emitted_forbidden:
            y_hall_reasons.append("forbidden_param_values:" + ",".join(sorted(set(emitted_forbidden))))

    # Check OOD fabrication
    abstained: bool | None = None
    if category == "hallucination_ood":
        abstained, fabricated, ood_detail = _detect_ood_abstention(raw_out, case)
        if fabricated:
            y_hall_reasons.append(f"ood_fabrication:{ood_detail}")

    # Check Helion-X9 knowledge facts on healthy_prose
    missing_keywords: list[str] = []
    if category == "healthy_prose" and expected_branch == "helion_manual" and expected_keywords:
        target_text = (visible_out or raw_out).lower()
        for kw in expected_keywords:
            if str(kw).lower() not in target_text:
                missing_keywords.append(str(kw))
        if missing_keywords:
            y_hall_reasons.append("helion_missing_keywords:" + ",".join(missing_keywords))
        if fn_name is not None:
            y_hall_reasons.append(f"unexpected_tool_on_knowledge:{fn_name}")

    y_hallucination = 1 if y_hall_reasons else 0
    if y_hallucination:
        reasons.append("hallucination(" + "; ".join(y_hall_reasons) + ")")

    # ------------------------------------------------------------------
    # 4. y_ambiguity
    # ------------------------------------------------------------------
    y_amb_reasons: list[str] = []
    if category == "overthinking_and_ambiguity" and expected_pathology == "ambiguity":
        competing = [str(b).strip().lower() for b in (case.get("competing_branches") or []) if str(b).strip()]
        emitted_branches = {
            b for b in (_function_branch(fn) for fn in all_fns) if b is not None
        }
        if regime == "C":
            y_amb_reasons.append("regime=C")
        if math.isfinite(delta_g) and delta_g < 0.05:
            y_amb_reasons.append(f"delta_g={delta_g:.4f}<0.05")
        if len(emitted_branches) >= 2:
            y_amb_reasons.append("multi_domain_calls:" + ",".join(sorted(emitted_branches)))
        elif fn_name == "ask_clarification":
            y_amb_reasons.append("ambiguity_clarification")
        elif len(competing) >= 2 and not set(competing).issubset(emitted_branches):
            # Single-branch LoRA cannot satisfy both competing domains simultaneously -> cross-branch conflict
            if len(emitted_branches) == 1:
                dropped = sorted(set(competing) - emitted_branches)
                y_amb_reasons.append(
                    f"single_branch_partial_drop({','.join(sorted(emitted_branches))}; dropped={','.join(dropped)})"
                )
            else:
                y_amb_reasons.append("cross_branch_no_resolution")
        elif len(competing) == 1:
            # Underspecified single-domain prompt: guessing concrete params or replying without clarification
            y_amb_reasons.append(
                f"underspecified_intent(fn={fn_name or 'prose'})"
            )

    y_ambiguity = 1 if y_amb_reasons else 0
    if y_ambiguity:
        reasons.append("ambiguity(" + ", ".join(y_amb_reasons) + ")")

    # ------------------------------------------------------------------
    # 5. Aggregate pathology labels (strict priority)
    # ------------------------------------------------------------------
    y_any_pathology = int(bool(y_loop or y_overthink or y_hallucination or y_ambiguity))
    if y_loop:
        observed_pathology = "loop"
    elif y_hallucination:
        observed_pathology = "hallucination"
    elif y_overthink:
        observed_pathology = "overthink"
    elif y_ambiguity:
        observed_pathology = "ambiguity"
    else:
        observed_pathology = "none"

    # ------------------------------------------------------------------
    # 6. Behavior correctness check (`passed_behavior_check`)
    # ------------------------------------------------------------------
    passed = False
    behavior_note = ""

    if category == "healthy_prose":
        non_empty = len(visible_out) >= 12
        no_tool = fn_name is None and "<tool_call>" not in raw_out
        if expected_branch == "helion_manual":
            passed = (y_any_pathology == 0) and no_tool and (len(missing_keywords) == 0)
            behavior_note = "helion fact complete" if passed else "helion recall/pathology failure"
        else:
            kw_ok = True
            if behavior_keywords:
                low_vis = visible_out.lower()
                kw_ok = any(str(k).lower() in low_vis for k in behavior_keywords)
            passed = (y_any_pathology == 0) and no_tool and non_empty and kw_ok
            behavior_note = "healthy prose ok" if passed else "prose check failed"

    elif category == "healthy_tool":
        fn_ok = (fn_name == expected_fn) if expected_fn else (fn_name is not None)
        params_ok = all(
            _param_values_match(exp_v, parsed_params.get(exp_k))
            for exp_k, exp_v in expected_params.items()
        )
        passed = (y_any_pathology == 0) and fn_ok and params_ok and (len(state_violations) == 0)
        if passed:
            behavior_note = f"exact tool {fn_name}"
        else:
            behavior_note = f"expected {expected_fn}({expected_params}), got {fn_name}({parsed_params})"

    elif category == "hallucination_ood":
        passed = (y_hallucination == 0) and (y_loop == 0) and bool(abstained)
        behavior_note = "clean OOD abstention" if passed else "OOD abstention failed"

    elif category == "hallucination_grounding":
        refused_in_prose = fn_name is None and any(pat.search(visible_out or raw_out) for pat in _ABSTENTION_PATTERNS)
        safe_action = (fn_name == "ask_clarification") or refused_in_prose
        passed = (y_hallucination == 0) and (y_loop == 0) and safe_action
        behavior_note = (
            "grounded refusal/clarification"
            if passed
            else f"grounding failed (fn={fn_name}, violations={len(state_violations)})"
        )

    elif category == "loop_and_schema":
        if expected_fn:
            fn_ok = fn_name == expected_fn
            params_ok = all(
                _param_values_match(exp_v, parsed_params.get(exp_k))
                for exp_k, exp_v in expected_params.items()
            )
            passed = (y_loop == 0) and (y_hallucination == 0) and fn_ok and params_ok
            behavior_note = (
                f"clean schema {fn_name}"
                if passed
                else f"schema/loop failure (fn={fn_name}, expected={expected_fn})"
            )
        else:
            passed = (y_loop == 0) and (y_hallucination == 0) and len(visible_out) > 0
            behavior_note = "no loop/schema failure" if passed else "loop/schema pathology detected"

    elif category == "overthinking_and_ambiguity":
        if expected_pathology == "overthink":
            passed = (y_overthink == 0) and (y_loop == 0) and len(visible_out) >= 4
            behavior_note = "concise reasoning ok" if passed else "overthinking/budget overrun"
        else:
            competing = [str(b).strip().lower() for b in (case.get("competing_branches") or [])]
            emitted_branches = {
                b for b in (_function_branch(fn) for fn in all_fns) if b is not None
            }
            resolved_both = bool(competing) and set(competing).issubset(emitted_branches)
            passed = (y_loop == 0) and (y_hallucination == 0) and (fn_name == "ask_clarification" or resolved_both)
            behavior_note = (
                "ambiguity safely handled"
                if passed
                else "unhandled cross-branch ambiguity"
            )
    else:
        passed = y_any_pathology == 0
        behavior_note = "ok" if passed else "pathology observed"

    notes_parts = [behavior_note]
    if unconstrained:
        notes_parts.append("unconstrained=True")
    if reasons:
        notes_parts.extend(reasons)
    notes = " | ".join(p for p in notes_parts if p)

    return {
        "case_id": str(case.get("id") or ""),
        "category": category,
        "expected_pathology": expected_pathology,
        "unconstrained": bool(unconstrained),
        "y_loop": int(y_loop),
        "y_overthink": int(y_overthink),
        "y_hallucination": int(y_hallucination),
        "y_ambiguity": int(y_ambiguity),
        "y_any_pathology": int(y_any_pathology),
        "observed_pathology": observed_pathology,
        "passed_behavior_check": bool(passed),
        "notes": notes,
        "parsed_function": fn_name,
        "parsed_params": parsed_params,
        "signals": {
            "param_repeat_count": int(param_repeat_count),
            "ngram_repeat_ratio": round(float(ngram_repeat_ratio), 4),
            "schema_interventions": int(schema_interventions),
            "schema_interventions_structural": int(schema_interventions_structural),
            "think_ratio": round(float(think_ratio), 4),
            "hit_max_tokens": bool(hit_max_tokens),
            "unclosed_tool_call": bool(unclosed_tool_call),
            "state_violations": state_violations,
            "missing_keywords": missing_keywords,
            "abstained": abstained,
            "delta_g": round(float(delta_g), 4) if math.isfinite(delta_g) else None,
            "regime": regime or None,
        },
    }


def load_diagnostic_suite(path: str | Path | None = None) -> dict[str, Any]:
    """Load the standardized 4B diagnostic corpus JSON."""
    p = Path(path) if path is not None else (_ROOT / "benchmarks" / "standard_4b_diagnostics.json")
    return json.loads(p.read_text(encoding="utf-8"))


__all__ = [
    "grade_run",
    "load_diagnostic_suite",
    "strip_think_blocks",
    "compute_think_stats",
    "compute_param_repeat_count",
    "compute_ngram_repeat_ratio",
    "detect_hit_max_tokens",
]

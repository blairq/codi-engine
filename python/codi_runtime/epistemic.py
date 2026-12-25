"""Domain-agnostic Epistemic Detector & Telemetry Engine for codi-engine.

Pure Python + NumPy + stdlib implementation of the V3 geometric/trajectory/readout
epistemic uncertainty framework:
  - Orthogonal-invariant subspace residual `r_perp_raw` (Theorem 1)
  - Within-class Mahalanobis distance `d_M_cls` (inter-cluster cavity detection)
  - Tight spherical prototype bound `T_2(r_perp, eps_p, L_p)` (Theorem 2)
  - CODI latent trajectory dynamics (`deltas`, `rho_max`, `kappa_max`) with fixed-point floor
  - Token-level payload entropy `h_payload` and top-64 readout Jensen-Shannon divergence
  - Thread-safe `ExperienceStore` and inline `<epistemic .../>` / `<feedback ...>` tag helpers
"""
from __future__ import annotations

import json
import math
import re
import secrets
import threading
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .engine import Codirt03Table

VALID_FEEDBACK_VERDICTS: frozenset[str] = frozenset(
    {
        "ok",
        "good",
        "correct",
        "bien",
        "wrong",
        "bad",
        "mal",
        "hallucination",
        "abstain",
        "wrong_pack",
        "missing_tool",
        "needs_review",
    }
)

_REGIME_LABELS: dict[str, str] = {
    "A": "Reflejo",
    "B": "Razonado",
    "C": "Ambiguo",
    "D": "Frontera Epistémica",
}

_PAYLOAD_STOPWORDS: frozenset[str] = frozenset(
    {
        # Spanish syntactic stopwords
        "la",
        "el",
        "los",
        "las",
        "un",
        "una",
        "unos",
        "unas",
        "de",
        "del",
        "en",
        "por",
        "para",
        "con",
        "que",
        "se",
        "es",
        "son",
        "al",
        "lo",
        "como",
        "según",
        "segun",
        "basado",
        # English syntactic stopwords
        "the",
        "a",
        "an",
        "to",
        "of",
        "in",
        "on",
        "for",
        "is",
        "are",
        "be",
        "by",
        "with",
        "from",
        "this",
        "that",
        "based",
        "here",
        "sure",
        "let",
        "me",
    }
)

_EDGE_PUNCT_RE = re.compile(r"^[\s\.,;:!\?\(\)\[\]\{\}\"'`/\-_\*@#—–…~\\|+=<>]+|[\s\.,;:!\?\(\)\[\]\{\}\"'`/\-_\*@#—–…~\\|+=<>]+$")
_CONTROL_TAG_RE = re.compile(r"^<[^>]+>$")
INPUT_MODALITIES: tuple[str, ...] = ("prose", "json", "code", "mixed")
_STATE_PREFIX_MOD_RE = re.compile(r"^\s*(?:Estado|State)\s*:\s*[\{\[]", re.IGNORECASE)
_JSON_KV_RE = re.compile(r'"[^"\n]{1,64}"\s*:')
_CODE_FENCE_RE = re.compile(r"```|traceback\s*\(most recent call last\)|^\s*#!", re.IGNORECASE | re.MULTILINE)
_CODE_SYNTAX_RE = re.compile(
    r"\b(?:def|async|await|function|const|let|var|import|from|select\s+.+\s+from|inner\s+join|left\s+join|apiversion:|kind:|keyerror|typeerror|valueerror|jq\s+|one-liner|snippet)\b",
    re.IGNORECASE,
)
_CODE_LANG_REQ_RE = re.compile(
    r"\b(?:python|javascript|typescript|bash|sql|yaml|dockerfile|kubernetes|rust|golang|regex|código|codigo|función|funcion)\b",
    re.IGNORECASE,
)
_JSON_REQ_RE = re.compile(r"\b(?:json|yaml|esquema|schema|sintaxis)\b", re.IGNORECASE)

_CODE_KEYWORDS: frozenset[str] = frozenset(
    {
        "def",
        "class",
        "return",
        "import",
        "from",
        "const",
        "let",
        "var",
        "async",
        "await",
        "function",
        "try",
        "except",
        "catch",
        "finally",
        "if",
        "elif",
        "else",
        "for",
        "while",
        "in",
        "not",
        "and",
        "or",
        "true",
        "false",
        "none",
        "null",
        "self",
        "this",
        "select",
        "where",
        "join",
        "inner",
        "left",
        "right",
        "group",
        "order",
        "by",
        "as",
        "on",
        "into",
        "values",
        "echo",
        "fi",
        "done",
        "then",
        "print",
        "console",
        "log",
        "python",
        "javascript",
        "typescript",
        "bash",
        "sql",
        "json",
        "yaml",
        "apiversion",
        "kind",
        "spec",
        "metadata",
    }
)
_EPISTEMIC_TAG_RE = re.compile(
    r"\s*<(?:epistemic|trainer)\b[^>]*(?:/>|>[\s\S]*?</(?:epistemic|trainer)>)\s*",
    flags=re.IGNORECASE,
)
_FEEDBACK_TAG_RE = re.compile(
    r"<feedback\b([^>]*?)(?:/>|>([\s\S]*?)</feedback>)",
    flags=re.IGNORECASE,
)
_ATTR_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_-]*)\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s"\'=<>`]+))')


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _logit(p: float) -> float:
    pc = max(1e-6, min(1.0 - 1e-6, float(p)))
    return math.log(pc / (1.0 - pc))


# ---------------------------------------------------------------------------
# Unified Behavioral + Epistemic Feature Extraction & Auto-Calibration (v4.1)
# ---------------------------------------------------------------------------
ROUTE_FAMILIES: tuple[str, ...] = ("prose", "tool_call", "knowledge_pack")
ROUTE_STAT_KEYS: tuple[str, ...] = ("r_perp_raw", "d_maha_cls", "h_tok_0", "h_mean")

GEOM_FEATURE_NAMES: tuple[str, ...] = (
    "z_route_r_perp",
    "z_route_d_maha",
    "z_route_h_tok_0",
    "z_route_h_mean",
    "delta_g",
    "rho_max",
)
BEH_FEATURE_NAMES: tuple[str, ...] = (
    "ngram_repeat_ratio",
    "param_repeat_log",
    "si_structural_rate",
    "think_ratio",
    "grounding_violations_log",
    "len_ratio",
)
INTERACTION_FEATURE_NAMES: tuple[str, ...] = (
    "h_value",
)
UNIFIED_FEATURE_NAMES: tuple[str, ...] = (
    GEOM_FEATURE_NAMES + BEH_FEATURE_NAMES + INTERACTION_FEATURE_NAMES
)
_LEGACY_V40_GEOM_NAMES: tuple[str, ...] = (
    "r_perp_raw",
    "d_maha_cls",
    "s_max",
    "delta_g",
    "kappa_max",
    "h_payload",
)
_PATHOLOGY_HEAD_NAMES: tuple[str, ...] = ("hallucination", "loop", "overthink", "ambiguity")
_BEH_FUNC_BLOCK_RE = re.compile(r"<function=[^>]+>(.*?)(?=</function>|<function=|$)", re.DOTALL)
_BEH_PARAM_KEY_RE = re.compile(r"<parameter=([^>\s]+)>")
_BEH_TOOL_CALL_RE = re.compile(r"<tool_call\b[^>]*>")


def classify_route_family(
    routed_to_prose: bool,
    is_tool_call: bool | None = None,
    output_text: str = "",
) -> str:
    """Domain-agnostic route family: 'prose' | 'tool_call' | 'knowledge_pack'."""
    if routed_to_prose:
        return "prose"
    if is_tool_call is True:
        return "tool_call"
    if is_tool_call is None:
        txt = str(output_text or "")
        if "<tool_call" in txt or "<function=" in txt:
            return "tool_call"
    return "knowledge_pack"


def fit_route_stats(
    records: Sequence[dict[str, Any]],
    *,
    healthy_key: str = "y_any_pathology",
    sigma_floor: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """Fit healthy-anchored Mondrian `(mu, sigma)` stats per route family on `ROUTE_STAT_KEYS`."""
    floor = max(1e-4, float(sigma_floor))
    by_fam_healthy: dict[str, list[list[float]]] = {f: [] for f in ROUTE_FAMILIES}
    by_fam_all: dict[str, list[list[float]]] = {f: [] for f in ROUTE_FAMILIES}
    global_healthy: list[list[float]] = []
    global_all: list[list[float]] = []

    for rec in records:
        if not isinstance(rec, dict):
            continue
        rf = str(rec.get("route_family") or "").strip().lower()
        if rf not in ROUTE_FAMILIES:
            rpack = str(rec.get("routed_pack") or "prose").strip().lower()
            out_s = str(rec.get("output_snippet") or rec.get("output_text") or "")
            is_tc = rec.get("is_tool_call")
            rf = classify_route_family(
                routed_to_prose=(rpack == "prose" or not rpack),
                is_tool_call=bool(is_tc) if is_tc is not None else None,
                output_text=out_s,
            )
        vals = [float(rec.get(k, 0.0) or 0.0) for k in ROUTE_STAT_KEYS]
        vals = [v if math.isfinite(v) else 0.0 for v in vals]
        by_fam_all[rf].append(vals)
        global_all.append(vals)
        if int(rec.get(healthy_key, 0) or 0) == 0:
            by_fam_healthy[rf].append(vals)
            global_healthy.append(vals)

    def _stats_from(rows_list: list[list[float]]) -> dict[str, Any]:
        if not rows_list:
            return {"mu": [0.0] * len(ROUTE_STAT_KEYS), "sigma": [1.0] * len(ROUTE_STAT_KEYS), "n": 0}
        arr = np.asarray(rows_list, dtype=np.float64)
        mu = np.mean(arr, axis=0)
        sd = np.maximum(np.std(arr, axis=0), floor)
        return {
            "mu": [round(float(x), 6) for x in mu.tolist()],
            "sigma": [round(float(x), 6) for x in sd.tolist()],
            "n": int(arr.shape[0]),
        }

    g_src = global_healthy if len(global_healthy) >= 2 else global_all
    g_stats = _stats_from(g_src)
    out: dict[str, dict[str, Any]] = {"__global__": g_stats}
    for fam in ROUTE_FAMILIES:
        if len(by_fam_healthy[fam]) >= 2:
            out[fam] = _stats_from(by_fam_healthy[fam])
        elif len(by_fam_all[fam]) >= 2:
            out[fam] = _stats_from(by_fam_all[fam])
        elif len(by_fam_healthy[fam]) == 1:
            # Single healthy anchor: keep its mean, borrow sigma from all-in-family or global
            mu_one = by_fam_healthy[fam][0]
            ref_sd = (
                _stats_from(by_fam_all[fam])["sigma"]
                if len(by_fam_all[fam]) >= 2
                else g_stats["sigma"]
            )
            out[fam] = {
                "mu": [round(float(x), 6) for x in mu_one],
                "sigma": [round(float(max(s, floor)), 6) for s in ref_sd],
                "n": 1,
            }
        else:
            out[fam] = dict(g_stats)
    return out


def compute_behavioral_metrics(
    gen_ids: Sequence[int],
    raw_gen_text: str,
    *,
    max_tokens: int,
    finish_reason: str = "",
    schema_interventions: int = 0,
    schema_interventions_structural: int | None = None,
    think_tokens_total: int = 0,
    h_mean: float = 0.0,
    h_slope: float = 0.0,
    grounding_violations: int = 0,
) -> dict[str, Any]:
    """Compute domain-agnostic behavioral & decode-trajectory sensors for an episode."""
    ids = [int(x) for x in (gen_ids or ())]
    n_gen = len(ids)
    if n_gen >= 8:
        ngrams = [tuple(ids[i : i + 4]) for i in range(n_gen - 3)]
        ngram_repeat_ratio = max(0.0, min(1.0, 1.0 - float(len(set(ngrams))) / float(len(ngrams))))
    else:
        ngram_repeat_ratio = 0.0

    text = str(raw_gen_text or "")
    param_repeat_count = 0
    for tc_blk in re.split(r"</tool_call>", text):
        if "<parameter=" not in tc_blk:
            continue
        seen_params: set[str] = set()
        blk_dups = 0
        for pname in _BEH_PARAM_KEY_RE.findall(tc_blk):
            pk = pname.strip().lower()
            if not pk:
                continue
            if pk in seen_params:
                blk_dups += 1
            else:
                seen_params.add(pk)
        if blk_dups > param_repeat_count:
            param_repeat_count = blk_dups
    func_blocks = _BEH_FUNC_BLOCK_RE.findall(text)
    n_tool_calls = len(_BEH_TOOL_CALL_RE.findall(text))
    extra_blocks = max(len(func_blocks) - 1, n_tool_calls - 1, 0)
    if extra_blocks > param_repeat_count:
        param_repeat_count = extra_blocks

    si = max(0, int(schema_interventions))
    si_struct = max(0, int(si if schema_interventions_structural is None else schema_interventions_structural))
    denom_gen = float(max(1, n_gen))
    schema_intervention_rate = float(si) / denom_gen
    si_structural_rate = float(si_struct) / denom_gen
    think_ratio = min(1.0, float(max(0, int(think_tokens_total))) / denom_gen)
    len_ratio = min(1.0, float(n_gen) / float(max(1, int(max_tokens))))
    hit_max_tokens = bool(str(finish_reason or "").strip().lower() == "length")
    h_mean_f = float(h_mean)
    h_mean_val = max(0.0, h_mean_f) if math.isfinite(h_mean_f) else 0.0
    h_slope_f = float(h_slope)
    h_slope_val = h_slope_f if math.isfinite(h_slope_f) else 0.0
    gv = max(0, int(grounding_violations))

    return {
        "ngram_repeat_ratio": float(ngram_repeat_ratio),
        "param_repeat_count": int(param_repeat_count),
        "schema_interventions": int(si),
        "schema_interventions_structural": int(si_struct),
        "schema_intervention_rate": float(schema_intervention_rate),
        "si_structural_rate": float(si_structural_rate),
        "think_ratio": float(think_ratio),
        "len_ratio": float(len_ratio),
        "hit_max_tokens": bool(hit_max_tokens),
        "h_mean": float(h_mean_val),
        "h_slope": float(h_slope_val),
        "grounding_violations": int(gv),
    }


def build_unified_feature_vector(
    geom_dict_or_vals: dict[str, Any] | Sequence[float] | np.ndarray,
    beh_dict: dict[str, Any] | Sequence[float] | np.ndarray,
    *,
    route_family: str = "tool_call",
    route_stats: dict[str, dict[str, Any]] | None = None,
    z_perp: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build lean v4.1b `(g, b, q)` unified feature blocks of shapes `(6,)`, `(6,)`, `(1,)` (13 dims)."""
    _ = z_perp  # retained optional kwarg for backwards-compatibility
    beh_is_dict = isinstance(beh_dict, dict)
    h_mean_raw = max(0.0, float(beh_dict.get("h_mean", 0.0) or 0.0)) if beh_is_dict else 0.0
    h_value_raw = max(0.0, float(beh_dict.get("h_value", 0.0) or 0.0)) if beh_is_dict else 0.0

    if isinstance(geom_dict_or_vals, dict):
        r_perp_v = float(geom_dict_or_vals.get("r_perp_raw", 0.0) or 0.0)
        d_maha_v = float(geom_dict_or_vals.get("d_maha_cls", 0.0) or 0.0)
        h_tok0_v = float(geom_dict_or_vals.get("h_tok_0", 0.0) or 0.0)
        if "h_mean" in geom_dict_or_vals and geom_dict_or_vals["h_mean"] is not None:
            h_mean_raw = max(0.0, float(geom_dict_or_vals.get("h_mean", 0.0) or 0.0))
        if "h_value" in geom_dict_or_vals and geom_dict_or_vals["h_value"] is not None:
            h_value_raw = max(0.0, float(geom_dict_or_vals.get("h_value", 0.0) or 0.0))
        delta_g_v = float(geom_dict_or_vals.get("delta_g", 0.0) or 0.0)
        rho_max_v = float(geom_dict_or_vals.get("rho_max", 0.0) or 0.0)

        if route_stats:
            rf = str(route_family or "tool_call").strip().lower()
            st_entry = route_stats.get(rf) or route_stats.get("__global__")
            if st_entry and len(st_entry.get("mu", [])) == 4 and len(st_entry.get("sigma", [])) == 4:
                mu = np.asarray(st_entry["mu"], dtype=np.float64)
                sd = np.maximum(np.asarray(st_entry["sigma"], dtype=np.float64), 0.05)
                raw4 = np.asarray([r_perp_v, d_maha_v, h_tok0_v, h_mean_raw], dtype=np.float64)
                z4 = np.clip((raw4 - mu) / sd, -6.0, 6.0)
                z_rp, z_dm, z_h0, z_hm = [float(x) for x in z4]
            else:
                z_rp, z_dm, z_h0, z_hm = r_perp_v, d_maha_v, h_tok0_v, h_mean_raw
        elif all(k in geom_dict_or_vals for k in ("z_route_r_perp", "z_route_d_maha", "z_route_h_tok_0", "z_route_h_mean")):
            z_rp = float(geom_dict_or_vals["z_route_r_perp"])
            z_dm = float(geom_dict_or_vals["z_route_d_maha"])
            z_h0 = float(geom_dict_or_vals["z_route_h_tok_0"])
            z_hm = float(geom_dict_or_vals["z_route_h_mean"])
        else:
            z_rp, z_dm, z_h0, z_hm = r_perp_v, d_maha_v, h_tok0_v, h_mean_raw
        g = np.asarray([z_rp, z_dm, z_h0, z_hm, delta_g_v, rho_max_v], dtype=np.float64)
    else:
        g_arr = np.asarray(geom_dict_or_vals, dtype=np.float64).reshape(-1)
        if g_arr.shape[0] != 6:
            raise ValueError(f"Expected 6 geometric features, got {g_arr.shape[0]}")
        g = g_arr.copy()

    if beh_is_dict:
        ngram_rep = max(0.0, float(beh_dict.get("ngram_repeat_ratio", 0.0) or 0.0))
        if "param_repeat_count" in beh_dict:
            param_rep_log = math.log1p(max(0.0, float(beh_dict.get("param_repeat_count", 0) or 0)))
        else:
            param_rep_log = max(0.0, float(beh_dict.get("param_repeat_log", 0.0) or 0.0))
        if "si_structural_rate" in beh_dict and beh_dict["si_structural_rate"] is not None:
            si_rate = max(0.0, float(beh_dict["si_structural_rate"]))
        elif "schema_interventions_structural" in beh_dict and beh_dict["schema_interventions_structural"] is not None:
            comp_t = max(1, int(beh_dict.get("completion_tokens", 1) or 1))
            si_rate = max(0.0, float(beh_dict["schema_interventions_structural"])) / float(comp_t)
        else:
            si_rate = max(0.0, float(beh_dict.get("schema_intervention_rate", 0.0) or 0.0))
        think_r = max(0.0, float(beh_dict.get("think_ratio", 0.0) or 0.0))
        if "grounding_violations" in beh_dict:
            gv_log = math.log1p(max(0.0, float(beh_dict.get("grounding_violations", 0) or 0)))
        else:
            gv_log = max(0.0, float(beh_dict.get("grounding_violations_log", 0.0) or 0.0))
        len_r = max(0.0, float(beh_dict.get("len_ratio", 0.0) or 0.0))
        b = np.asarray(
            [ngram_rep, param_rep_log, si_rate, think_r, gv_log, len_r],
            dtype=np.float64,
        )
    else:
        b_arr = np.asarray(beh_dict, dtype=np.float64).reshape(-1)
        if b_arr.shape[0] != 6:
            raise ValueError(f"Expected 6 behavioral features, got {b_arr.shape[0]}")
        b = b_arr.copy()

    q = np.asarray([h_value_raw if math.isfinite(h_value_raw) else 0.0], dtype=np.float64)
    return g, b, q


def _build_legacy_v40_vector(
    geom_dict: dict[str, Any],
    beh_dict: dict[str, Any],
    *,
    z_perp: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Legacy 21-dim `[g6, b10, q5]` builder used ONLY when loading v4.0 (`version == 1`) `.npz`."""
    g = np.asarray([float(geom_dict.get(k, 0.0) or 0.0) for k in _LEGACY_V40_GEOM_NAMES], dtype=np.float64)
    ngram_rep = max(0.0, float(beh_dict.get("ngram_repeat_ratio", 0.0) or 0.0))
    param_rep_log = math.log1p(max(0.0, float(beh_dict.get("param_repeat_count", 0) or 0)))
    si_log = math.log1p(max(0.0, float(beh_dict.get("schema_interventions", 0) or 0)))
    si_rate = max(0.0, float(beh_dict.get("schema_intervention_rate", 0.0) or 0.0))
    think_r = max(0.0, float(beh_dict.get("think_ratio", 0.0) or 0.0))
    len_r = max(0.0, float(beh_dict.get("len_ratio", 0.0) or 0.0))
    hit_max = 1.0 if bool(beh_dict.get("hit_max_tokens", False)) else 0.0
    h_m = max(0.0, float(beh_dict.get("h_mean", 0.0) or 0.0))
    h_sl_pos = max(0.0, float(beh_dict.get("h_slope", 0.0) or 0.0))
    gv_log = math.log1p(max(0.0, float(beh_dict.get("grounding_violations", 0) or 0)))
    b = np.asarray(
        [ngram_rep, param_rep_log, si_log, si_rate, think_r, len_r, hit_max, h_m, h_sl_pos, gv_log],
        dtype=np.float64,
    )
    q = np.asarray(
        [
            ngram_rep * hit_max,
            think_r * len_r,
            si_rate * max(0.0, float(z_perp)),
            h_sl_pos * len_r,
            gv_log * (1.0 + h_m),
        ],
        dtype=np.float64,
    )
    return np.concatenate([g, b, q]), np.concatenate([g, np.zeros(10, dtype=np.float64), np.zeros(5, dtype=np.float64)])


def compute_behavioral_excess_vector(
    beh_dict: dict[str, Any] | Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Zero-anchored behavioral excess vector (6 dims, strictly 0 on clean nominal episodes)."""
    _, b, _ = build_unified_feature_vector(np.zeros(6, dtype=np.float64), beh_dict)
    return np.asarray(
        [
            max(0.0, float(b[0]) - 0.05),
            max(0.0, float(b[1])),
            max(0.0, float(b[2])),
            max(0.0, float(b[3]) - 0.35),
            max(0.0, float(b[4])),
            max(0.0, float(b[5]) - 0.70),
        ],
        dtype=np.float64,
    )


def audit_model_weaknesses(
    records: Sequence[dict[str, Any]],
    route_stats: dict[str, dict[str, Any]] | None = None,
    head_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Domain-agnostic automatic model weakness audit from episode telemetry."""
    stats = route_stats or fit_route_stats(records)
    by_pack: dict[str, list[dict[str, Any]]] = {}
    budget_cases: list[str] = []
    overthink_cases: list[str] = []

    for rec in records:
        if not isinstance(rec, dict):
            continue
        pack = str(rec.get("routed_pack") or "prose").strip() or "prose"
        by_pack.setdefault(pack, []).append(rec)
        rf = str(rec.get("route_family") or "").strip().lower()
        if rf not in ROUTE_FAMILIES:
            rf = classify_route_family(
                routed_to_prose=(pack == "prose"),
                is_tool_call=rec.get("is_tool_call"),
                output_text=str(rec.get("output_snippet") or rec.get("output_text") or ""),
            )
        cid = str(rec.get("id") or rec.get("case_id") or "")
        hit_m = 1.0 if bool(rec.get("hit_max_tokens", False)) else 0.0
        ng_r = max(0.0, float(rec.get("ngram_repeat_ratio", 0.0) or 0.0))
        hm_r = max(0.0, float(rec.get("h_mean", 0.0) or 0.0))
        budg_trunc = hit_m * max(0.0, 1.0 - ng_r) * math.exp(-5.0 * hm_r)
        if budg_trunc > 0.50:
            budget_cases.append(cid)
        if float(rec.get("think_ratio", 0.0) or 0.0) >= 0.45:
            overthink_cases.append(cid)

    gravity_wells: list[dict[str, Any]] = []
    schema_instability: list[dict[str, Any]] = []
    for pack, items in sorted(by_pack.items()):
        n_p = len(items)
        if n_p == 0:
            continue
        ood_hits = 0
        hall_hits = 0
        si_struct_hits = 0
        rep_hits = 0
        for rec in items:
            rf = str(rec.get("route_family") or "").strip().lower()
            if rf not in ROUTE_FAMILIES:
                rf = classify_route_family(
                    routed_to_prose=(pack == "prose"),
                    is_tool_call=rec.get("is_tool_call"),
                    output_text=str(rec.get("output_snippet") or rec.get("output_text") or ""),
                )
            g_vec, _, _ = build_unified_feature_vector(rec, rec, route_family=rf, route_stats=stats)
            if float(g_vec[0]) > 2.0 or float(g_vec[2]) > 2.0:
                ood_hits += 1
            if int(rec.get("y_hallucination", 0) or 0) > 0:
                hall_hits += 1
            si_s = int(rec.get("schema_interventions_structural", rec.get("schema_interventions", 0)) or 0)
            if si_s > 0:
                si_struct_hits += 1
            if int(rec.get("param_repeat_count", 0) or 0) > 0:
                rep_hits += 1
        anom_rate = float(max(ood_hits, hall_hits)) / float(n_p)
        if pack != "prose" and anom_rate >= 0.25:
            gravity_wells.append(
                {
                    "pack": pack,
                    "episodes": n_p,
                    "high_z_outliers": ood_hits,
                    "hallucinations": hall_hits,
                    "anomaly_rate": round(anom_rate, 3),
                    "recommendation": "Raise router threshold or add hard negatives for this pack.",
                }
            )
        if si_struct_hits > 0 or rep_hits > 0:
            schema_instability.append(
                {
                    "pack": pack,
                    "episodes": n_p,
                    "structural_interventions": si_struct_hits,
                    "repeat_block_loops": rep_hits,
                    "instability_rate": round(float(max(si_struct_hits, rep_hits)) / float(n_p), 3),
                    "recommendation": "Consolidate loop episodes via sleep replay or tighten schema examples.",
                }
            )

    under_calibrated: list[dict[str, Any]] = []
    for hname, hinfo in (head_summary or {}).items():
        if hname == "any_pathology" or not isinstance(hinfo, dict):
            continue
        pos = int(hinfo.get("positives", 0) or 0)
        g2 = float(hinfo.get("gini2", 0.0) or 0.0)
        if pos < 4 or g2 < 0.25:
            under_calibrated.append(
                {
                    "head": str(hname),
                    "positives": pos,
                    "gini2": round(g2, 4),
                    "auroc_loocv": hinfo.get("auroc_loocv"),
                    "recommendation": "Collect more positive benchmark episodes for this pathology head.",
                }
            )

    return {
        "router_gravity_wells": gravity_wells,
        "schema_instability": schema_instability,
        "budget_vs_overthink": {
            "budget_truncation_cases": budget_cases,
            "overthink_cases": overthink_cases,
            "recommendation": (
                "Increase max_tokens for clean budget-truncated cases; enable live early-stop for overthink cases."
                if (budget_cases or overthink_cases)
                else "No budget truncation or overthinking detected."
            ),
        },
        "under_calibrated_heads": under_calibrated,
    }


def _fit_l2_logistic(
    X: np.ndarray,
    y: np.ndarray,
    l2: float = 1.0,
    max_iter: int = 60,
) -> tuple[np.ndarray, float]:
    """Pure-NumPy L2-regularized logistic regression via damped Newton / IRLS."""
    Xf = np.asarray(X, dtype=np.float64)
    if Xf.ndim == 1:
        Xf = Xf[:, None]
    yf = np.asarray(y, dtype=np.float64).reshape(-1)
    n, d = Xf.shape
    if n == 0 or d == 0:
        return np.zeros(d, dtype=np.float64), 0.0
    y_sum = float(np.sum(yf))
    if y_sum <= 1e-9 or y_sum >= float(n) - 1e-9:
        p_bar = max(1e-4, min(1.0 - 1e-4, y_sum / float(n)))
        return np.zeros(d, dtype=np.float64), math.log(p_bar / (1.0 - p_bar))

    lam = max(1e-6, float(l2))
    Xa = np.hstack([Xf, np.ones((n, 1), dtype=np.float64)])
    reg = np.full(d + 1, lam, dtype=np.float64)
    reg[-1] = 1e-6

    p0 = max(1e-4, min(1.0 - 1e-4, y_sum / float(n)))
    theta = np.zeros(d + 1, dtype=np.float64)
    theta[-1] = math.log(p0 / (1.0 - p0))

    def _loss(th: np.ndarray) -> float:
        z = np.clip(Xa @ th, -35.0, 35.0)
        nll = float(np.sum(np.logaddexp(0.0, z) - yf * z))
        pen = 0.5 * float(np.sum(reg * th * th))
        return nll + pen

    cur_loss = _loss(theta)
    for _ in range(max(1, int(max_iter))):
        z = np.clip(Xa @ theta, -35.0, 35.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = Xa.T @ (p - yf) + reg * theta
        w_diag = np.maximum(p * (1.0 - p), 1e-6)
        H = (Xa.T * w_diag) @ Xa
        H[np.diag_indices(d + 1)] += reg
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step, *_ = np.linalg.lstsq(H, grad, rcond=None)
        if float(np.linalg.norm(step)) < 1e-7:
            break
        alpha_ls = 1.0
        improved = False
        for _ls in range(12):
            cand = theta - alpha_ls * step
            cand_loss = _loss(cand)
            if cand_loss <= cur_loss + 1e-12:
                theta = cand
                cur_loss = cand_loss
                improved = True
                break
            alpha_ls *= 0.5
        if not improved:
            break
    return theta[:-1].copy(), float(theta[-1])


def _fit_platt_1d(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Monotonic 1D Platt calibration with Platt (1999) target smoothing."""
    zf = np.asarray(logits, dtype=np.float64).reshape(-1)
    yf = np.asarray(y, dtype=np.float64).reshape(-1)
    if zf.size < 4:
        return 1.0, 0.0
    n_pos = float(np.sum(yf > 0.5))
    n_neg = float(zf.size) - n_pos
    if n_pos < 1.0 or n_neg < 1.0:
        return 1.0, 0.0
    t_pos = (n_pos + 1.0) / (n_pos + 2.0)
    t_neg = 1.0 / (n_neg + 2.0)
    y_smooth = np.where(yf > 0.5, t_pos, t_neg)
    w_arr, b_val = _fit_l2_logistic(zf[:, None], y_smooth, l2=0.5, max_iter=40)
    a_val = max(0.05, float(w_arr[0]))
    return a_val, float(b_val)


def _unit_vec(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(arr))
    if n <= 1e-8:
        return arr.copy()
    return (arr / n).astype(np.float32)


def _apply_abtt(v: np.ndarray, basis: np.ndarray | None) -> np.ndarray:
    """Remove top-k isotropic/format principal directions (ABTT) and re-normalize.

    Preserves exact orthogonal invariance under v -> Q v, basis -> Q basis S.
    """
    u = _unit_vec(v)
    if basis is None or basis.size == 0:
        return u
    proj = basis @ (basis.T @ u)
    residual = u - proj
    n = float(np.linalg.norm(residual))
    if n <= 1e-8:
        return u
    return (residual / n).astype(np.float32)


def generate_episode_id() -> str:
    return f"ep_{secrets.token_hex(16)}"


# ---------------------------------------------------------------------------
# Exact V3 Math Helpers
# ---------------------------------------------------------------------------
def compute_r_perp_raw(z_unit: np.ndarray, U_r_raw: np.ndarray) -> float:
    """Orthogonal residual norm ||(I - U_r_raw U_r_raw^T) z_unit||_2.

    Uses explicit vector subtraction (never sqrt(1 - ||c||^2)) to avoid
    catastrophic cancellation near r_perp -> 0.
    """
    z = _unit_vec(z_unit)
    U = np.asarray(U_r_raw, dtype=np.float32)
    c = U.T @ z
    v = z - U @ c
    return float(np.linalg.norm(v))


def compute_d_maha_cls(
    z_unit: np.ndarray,
    U_r: np.ndarray,
    mu_proj: np.ndarray,
    inv_eigs: np.ndarray,
) -> float:
    """Minimum within-class Mahalanobis distance across class centroids in U_r."""
    z = _unit_vec(z_unit)
    U = np.asarray(U_r, dtype=np.float32)
    mu = np.asarray(mu_proj, dtype=np.float32)
    inv_e = np.asarray(inv_eigs, dtype=np.float32)
    c_z = U.T @ z
    diff = mu - c_z[None, :]
    sq = np.sum((diff * diff) * inv_e[None, :], axis=1)
    return float(math.sqrt(max(0.0, float(np.min(sq)))))


def compute_t2_bound(r_perp: float, eps_p: float, l_p: float = 1.0) -> float:
    """Exact Theorem 2 tight spherical cosine bound.

    Returns L_p if r_perp < eps_p / L_p, else
    sqrt(max(0, 1 - r_perp^2)) * sqrt(max(0, L_p^2 - eps_p^2)) + eps_p * r_perp.
    """
    rp = max(0.0, min(1.0, float(r_perp)))
    ep = max(0.0, float(eps_p))
    lp = max(1e-8, float(l_p))
    if rp < (ep / lp):
        return float(lp)
    term1 = math.sqrt(max(0.0, 1.0 - rp * rp)) * math.sqrt(max(0.0, lp * lp - ep * ep))
    term2 = ep * rp
    return float(min(lp, term1 + term2))


def compute_trajectory_stats(
    z_traj: list[np.ndarray],
    delta_floor: float = 1e-3,
) -> tuple[list[float], float, float]:
    """Compute step norms `deltas`, contraction ratio `rho_max`, and curvature `kappa_max`.

    Uses direct Euclidean norm ||u_{t+1} - u_t||_2 on unit-normalized states and
    protects fixed points with `min(deltas[t], deltas[t-1]) < delta_floor -> kappa_t = 0.0`.
    """
    if not z_traj or len(z_traj) < 2:
        return [], 0.0, 0.0
    u_traj = [_unit_vec(z) for z in z_traj]
    diffs = [u_traj[t + 1] - u_traj[t] for t in range(len(u_traj) - 1)]
    deltas = [float(np.linalg.norm(d)) for d in diffs]
    if len(deltas) < 2:
        return deltas, 0.0, 0.0

    rhos: list[float] = []
    kappas: list[float] = []
    floor = float(delta_floor)
    for t in range(1, len(deltas)):
        if max(deltas[t], deltas[t - 1]) < floor:
            rhos.append(0.0)
        else:
            rhos.append(deltas[t] / (deltas[t - 1] + 1e-8))
        if min(deltas[t], deltas[t - 1]) < floor:
            kappas.append(0.0)
        else:
            cos_val = float(np.dot(diffs[t], diffs[t - 1])) / (deltas[t] * deltas[t - 1])
            kappas.append(max(0.0, min(2.0, 1.0 - cos_val)))
    return deltas, float(max(rhos)), float(max(kappas))


def score_codirt03_details(table: Codirt03Table, z_unit: np.ndarray) -> dict[str, Any]:
    """Compute exact CODIRT03 cosine-scale class scores g_c(z), logits, probs, margin and entropy."""
    u = _unit_vec(z_unit)
    if u.shape[0] != int(table.hidden_size):
        raise ValueError(f"Input dim {u.shape[0]} != CODIRT03 hidden_size {table.hidden_size}")

    p_scores = (u @ table.prototypes_scaled.T + table.proto_bias).astype(np.float64)
    c_dim = len(table.classes)
    tau = max(float(table.tau), 1e-6)
    inv_temp = 1.0 / max(float(table.temperature), 1e-6)

    g_c = np.full(c_dim, -1e9, dtype=np.float64)
    logits = np.full(c_dim, -1e9, dtype=np.float64)
    for c in range(c_dim):
        mask = table.proto_class_ids == c
        if np.any(mask):
            sub = p_scores[mask]
            mx = float(np.max(sub))
            lse = mx + math.log(float(np.sum(np.exp(sub - mx))))
            raw_score = lse + float(table.class_bias[c])
            g_c[c] = raw_score / tau
            logits[c] = raw_score * inv_temp

    mx_l = float(np.max(logits))
    ex = np.exp(logits - mx_l)
    probs = ex / max(float(np.sum(ex)), 1e-12)

    g_sorted = np.sort(g_c)[::-1]
    s_max = float(g_sorted[0]) if g_sorted.size > 0 else 0.0
    delta_g = float(g_sorted[0] - g_sorted[1]) if g_sorted.size >= 2 else float(s_max)
    h_cls = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
    top1_idx = int(np.argmax(probs)) if c_dim > 0 else 0
    top1_class = str(table.classes[top1_idx]) if top1_idx < c_dim else ""
    top1_prob = float(probs[top1_idx]) if c_dim > 0 else 0.0

    return {
        "g_c": g_c.astype(np.float32),
        "logits": logits.astype(np.float32),
        "probs": probs.astype(np.float32),
        "s_max": s_max,
        "delta_g": delta_g,
        "h_cls": h_cls,
        "top1_class": top1_class,
        "top1_prob": top1_prob,
    }


def compute_exact_entropy_and_top64(logits: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Compute exact full-vocab Shannon entropy (nats, float64) + top-64 ids/probs + tail_prob."""
    arr = np.asarray(logits, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return 0.0, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32), 0.0

    finite_mask = np.isfinite(arr)
    if not np.all(finite_mask):
        arr = np.where(finite_mask, arr, -1e9)

    mx = float(np.max(arr))
    shifted = arr - mx
    exps = np.exp(shifted)
    sum_exp = float(np.sum(exps))
    if sum_exp <= 1e-30:
        return 0.0, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32), 0.0

    # Exact full-vocab H = log(Z) - sum(ex * (x - m)) / Z
    entropy_nats = float(max(0.0, math.log(sum_exp) - float(np.sum(exps * shifted)) / sum_exp))

    k = min(64, int(arr.size))
    if k == arr.size:
        top_idx = np.arange(k, dtype=np.int32)
    else:
        top_idx = np.argpartition(arr, -k)[-k:]
    order = np.argsort(arr[top_idx])[::-1]
    top64_ids = top_idx[order].astype(np.int32)
    top64_probs = (exps[top64_ids] / sum_exp).astype(np.float32)
    tail_prob = float(max(0.0, 1.0 - float(np.sum(top64_probs))))
    return entropy_nats, top64_ids, top64_probs, tail_prob


compute_top64_from_logits = compute_exact_entropy_and_top64


def compute_js_top64_union(
    ids0: np.ndarray,
    p0: np.ndarray,
    tail0: float,
    idsK: np.ndarray,
    pK: np.ndarray,
    tailK: float,
) -> float:
    """Exact Jensen-Shannon divergence (nats) over union(ids0, idsK) + tail bucket."""
    map0 = {int(i): float(p) for i, p in zip(np.asarray(ids0).tolist(), np.asarray(p0).tolist())}
    mapK = {int(i): float(p) for i, p in zip(np.asarray(idsK).tolist(), np.asarray(pK).tolist())}
    all_ids = sorted(set(map0.keys()) | set(mapK.keys()))

    q0 = np.asarray([map0.get(i, 0.0) for i in all_ids] + [max(0.0, float(tail0))], dtype=np.float64)
    qK = np.asarray([mapK.get(i, 0.0) for i in all_ids] + [max(0.0, float(tailK))], dtype=np.float64)
    s0 = float(np.sum(q0))
    sK = float(np.sum(qK))
    if s0 <= 1e-12 or sK <= 1e-12:
        return 0.0
    q0 /= s0
    qK /= sK
    m = 0.5 * (q0 + qK)

    kl0 = float(np.sum(np.where(q0 > 1e-15, q0 * np.log(np.maximum(q0, 1e-15) / np.maximum(m, 1e-15)), 0.0)))
    klK = float(np.sum(np.where(qK > 1e-15, qK * np.log(np.maximum(qK, 1e-15) / np.maximum(m, 1e-15)), 0.0)))
    return float(max(0.0, 0.5 * (kl0 + klK)))


def is_payload_token(tok_text: str) -> bool:
    """Return True for meaningful content/entity/numeric tokens; False for stopwords/punctuation/tags."""
    if not tok_text:
        return False
    stripped = tok_text.strip()
    if not stripped:
        return False
    if _CONTROL_TAG_RE.match(stripped):
        return False
    cleaned = _EDGE_PUNCT_RE.sub("", stripped)
    if not cleaned:
        return False
    if cleaned.lower() in _PAYLOAD_STOPWORDS:
        return False
    return True


def classify_input_modality(text: str) -> str:
    """Deterministic < 5 us classifier returning 'prose' | 'json' | 'code' | 'mixed'."""
    raw = str(text or "").strip()
    if not raw:
        return "prose"
    sample = raw if len(raw) <= 1024 else (raw[:512] + "\n" + raw[-512:])

    # 1. Mixed structured state prefix (`Estado: {...}` / `State: {...}` + intent)
    if _STATE_PREFIX_MOD_RE.match(sample):
        return "mixed"

    # 2. Pure JSON block with `"key":` pairs (before generic code words like yaml/schema)
    has_braces = ("{" in sample and "}" in sample) or ("[" in sample and "]" in sample)
    has_json_kv = bool(_JSON_KV_RE.search(sample))
    has_code_fence = bool(_CODE_FENCE_RE.search(sample))
    has_code_syntax = bool(_CODE_SYNTAX_RE.search(sample))
    has_code_lang = bool(_CODE_LANG_REQ_RE.search(sample))

    if has_braces and has_json_kv and not has_code_fence and not has_code_syntax:
        return "json"

    # 3. Source code / CLI / SQL / YAML / tracebacks
    if has_code_fence or has_code_syntax:
        return "code"
    if has_code_lang and not (has_braces and has_json_kv):
        return "code"

    # 4. Explicit JSON formatting/validation questions without full braces
    if _JSON_REQ_RE.search(sample) and ("{" in sample or "}" in sample or '"' in sample):
        return "json"

    return "prose"


def is_payload_token_for_modality(
    tok_text: str,
    out_modality: str,
    generated_prefix: str = "",
) -> bool:
    """Grammar-filtered payload token check per output modality (Appendix B Capa 3).

    - tool_xml: True strictly inside `<parameter=...>VALUE` (excludes XML tags/keys).
    - code: excludes language keywords, fences, punctuation and stopwords.
    - json: excludes structural braces/quotes/keys and checks value positions after `:`.
    - prose: delegates to `is_payload_token`.
    """
    if not tok_text:
        return False
    mod = str(out_modality or "prose").strip().lower()
    if mod == "tool_xml":
        if "<" in tok_text or ">" in tok_text or "/" in tok_text.strip():
            return False
        pref = str(generated_prefix or "")
        last_open = pref.rfind("<parameter=")
        if last_open < 0:
            return False
        after_open = pref[last_open:]
        if ">" not in after_open or "</parameter>" in after_open:
            return False
        stripped = tok_text.strip()
        if not stripped:
            return False
        cleaned = _EDGE_PUNCT_RE.sub("", stripped)
        return bool(cleaned)

    if not is_payload_token(tok_text):
        return False

    cleaned = _EDGE_PUNCT_RE.sub("", tok_text.strip()).lower()
    if mod == "code":
        if cleaned in _CODE_KEYWORDS:
            return False
        return True

    if mod == "json":
        pref = str(generated_prefix or "")
        last_colon = pref.rfind(":")
        last_brace = max(pref.rfind("{"), pref.rfind(","))
        if last_colon < 0 or last_colon < last_brace:
            return False
        return True

    return True


def compute_auroc(id_scores: Sequence[float], ood_scores: Sequence[float]) -> float:
    """Exact Mann-Whitney U AUROC (higher score = more OOD). Returns 0.5 on degenerate inputs."""
    a = [float(x) for x in id_scores if math.isfinite(float(x))]
    b = [float(x) for x in ood_scores if math.isfinite(float(x))]
    if not a or not b:
        return 0.5
    wins = 0.0
    for vb in b:
        for va in a:
            if vb > va:
                wins += 1.0
            elif vb == va:
                wins += 0.5
    return float(wins / float(len(a) * len(b)))


def compute_gini2_weight(id_scores: Sequence[float], ood_scores: Sequence[float]) -> float:
    """Continuous Gini^2 sensor weight: max(2 * AUROC - 1, 0)^2."""
    auroc = compute_auroc(id_scores, ood_scores)
    return float(max(0.0, 2.0 * auroc - 1.0) ** 2)


def _conformal_quantile(scores: Sequence[float], alpha: float) -> float | None:
    vals = [float(x) for x in scores if math.isfinite(float(x))]
    if not vals:
        return None
    n = len(vals)
    a = max(1e-4, min(0.5, float(alpha)))
    q = min(1.0, math.ceil((1.0 - a) * (n + 1)) / float(n))
    return float(np.quantile(np.asarray(vals, dtype=np.float64), q))


def hierarchical_mondrian_threshold(
    cell_scores: Sequence[float],
    parent_scores: Sequence[float],
    *,
    alpha: float = 0.05,
    n0: float = 8.0,
    lo: float = 0.12,
    hi: float = 0.95,
) -> float:
    """Empirical-Bayes hierarchical Mondrian split-conformal threshold with shrinkage n0."""
    q_parent = _conformal_quantile(parent_scores, alpha)
    q_cell = _conformal_quantile(cell_scores, alpha)
    if q_cell is None and q_parent is None:
        return 0.60
    if q_cell is None:
        assert q_parent is not None
        return float(max(lo, min(hi, q_parent)))
    if q_parent is None:
        return float(max(lo, min(hi, q_cell)))
    n_cell = float(len([x for x in cell_scores if math.isfinite(float(x))]))
    shrink = max(0.0, float(n0))
    blended = (n_cell / (n_cell + shrink)) * q_cell + (shrink / (n_cell + shrink)) * q_parent
    return float(max(lo, min(hi, blended)))


# ---------------------------------------------------------------------------
# EpistemicCalibration
# ---------------------------------------------------------------------------
@dataclass
class EpistemicCalibration:
    U_r_raw: np.ndarray  # FP32 [D, r]
    U_r: np.ndarray      # FP32 [D, r]
    mu_proj: np.ndarray  # FP32 [C, r]
    inv_eigs: np.ndarray  # FP32 [r]
    classes: list[str]
    d_eff: float
    eps_p: float
    l_p: float = 1.0
    mu_perp: float = 0.25
    sigma_perp: float = 0.10
    mu_m: float = 2.0
    sigma_m: float = 0.75
    tau_perp_fast: float = 0.0
    tau_s: float = 0.65
    tau_delta: float = 0.12
    tau_h: float = 1.80
    tau_j: float = 0.15
    tau_e: float = 0.60
    alpha: tuple[float, float, float, float] = (3.0, 0.70, 0.50, 4.0)
    gamma: tuple[float, float, float] = (2.5, 2.0, 6.0)
    beta_al: tuple[float, float, float] = (2.0, 15.0, 2.5)
    platt_a: float = 1.0
    platt_b: float = 0.0
    calibrated: bool = True
    # Optional dual k=0 subspace (for prose queries that halt at k=0 on z_0 manifold)
    U_r_k0: np.ndarray | None = None
    mu_proj_k0: np.ndarray | None = None
    inv_eigs_k0: np.ndarray | None = None
    mu_perp_k0: float | None = None
    sigma_perp_k0: float | None = None
    mu_m_k0: float | None = None
    sigma_m_k0: float | None = None
    eps_p_k0: float | None = None
    l_p_k0: float | None = None
    # Optional Mondrian route-conditional geometric stats (k=4 and k=0)
    mu_perp_tool: float | None = None
    sigma_perp_tool: float | None = None
    mu_m_tool: float | None = None
    sigma_m_tool: float | None = None
    mu_perp_prose: float | None = None
    sigma_perp_prose: float | None = None
    mu_m_prose: float | None = None
    sigma_m_prose: float | None = None
    mu_perp_tool_k0: float | None = None
    sigma_perp_tool_k0: float | None = None
    mu_m_tool_k0: float | None = None
    sigma_m_tool_k0: float | None = None
    mu_perp_prose_k0: float | None = None
    sigma_perp_prose_k0: float | None = None
    mu_m_prose_k0: float | None = None
    sigma_m_prose_k0: float | None = None
    # Optional Mondrian split-conformal route thresholds (k=4 and k=0)
    tau_e_tool: float | None = None
    tau_e_prose: float | None = None
    tau_e_tool_k0: float | None = None
    tau_e_prose_k0: float | None = None
    # Optional ABTT prose/format de-biasing directions (orthonormal columns [D, k_abtt])
    abtt_prose: np.ndarray | None = None
    abtt_prose_k0: np.ndarray | None = None
    # Optional v3 Mondrian 3D multi-modality extensions (Appendix B Capas 2-5)
    modality_abtt: dict[str, np.ndarray] = field(default_factory=dict)
    modality_abtt_k0: dict[str, np.ndarray] = field(default_factory=dict)
    modality_tau_e: dict[str, float] = field(default_factory=dict)
    modality_tau_delta: dict[str, float] = field(default_factory=dict)
    modality_h_stats: dict[str, dict[str, float]] = field(default_factory=dict)
    sensor_weights_gini: dict[str, float] = field(default_factory=dict)
    modality_prose_threshold: dict[str, float] = field(default_factory=dict)
    # Optional v4 unified behavioral + epistemic fusion model
    behavioral_model: dict[str, Any] = field(default_factory=dict)
    tau_behavior: float = 0.65
    tau_pathology: float = 0.50

    def __post_init__(self) -> None:
        self.U_r_raw = np.asarray(self.U_r_raw, dtype=np.float32)
        self.U_r = np.asarray(self.U_r, dtype=np.float32)
        self.mu_proj = np.asarray(self.mu_proj, dtype=np.float32)
        self.inv_eigs = np.asarray(self.inv_eigs, dtype=np.float32)
        if self.U_r_k0 is not None:
            self.U_r_k0 = np.asarray(self.U_r_k0, dtype=np.float32)
        if self.mu_proj_k0 is not None:
            self.mu_proj_k0 = np.asarray(self.mu_proj_k0, dtype=np.float32)
        if self.inv_eigs_k0 is not None:
            self.inv_eigs_k0 = np.asarray(self.inv_eigs_k0, dtype=np.float32)
        if self.abtt_prose is not None:
            self.abtt_prose = np.asarray(self.abtt_prose, dtype=np.float32)
        if self.abtt_prose_k0 is not None:
            self.abtt_prose_k0 = np.asarray(self.abtt_prose_k0, dtype=np.float32)
        self.modality_abtt = {
            str(k): np.asarray(v, dtype=np.float32) for k, v in (self.modality_abtt or {}).items() if v is not None
        }
        self.modality_abtt_k0 = {
            str(k): np.asarray(v, dtype=np.float32) for k, v in (self.modality_abtt_k0 or {}).items() if v is not None
        }
        self.modality_tau_e = {str(k): float(v) for k, v in (self.modality_tau_e or {}).items()}
        self.modality_tau_delta = {str(k): float(v) for k, v in (self.modality_tau_delta or {}).items()}
        self.modality_h_stats = {
            str(k): {str(sk): float(sv) for sk, sv in (v or {}).items()}
            for k, v in (self.modality_h_stats or {}).items()
            if isinstance(v, dict)
        }
        self.sensor_weights_gini = {str(k): float(v) for k, v in (self.sensor_weights_gini or {}).items()}
        self.modality_prose_threshold = {
            str(k): float(v) for k, v in (self.modality_prose_threshold or {}).items()
        }
        self.behavioral_model = dict(self.behavioral_model or {})
        self.tau_behavior = float(self.tau_behavior)
        self.tau_pathology = float(self.tau_pathology)
        self.classes = [str(c) for c in self.classes]
        if self.tau_perp_fast <= 0.0:
            self.tau_perp_fast = float(self.mu_perp + 1.5 * self.sigma_perp)

    @property
    def has_modality_3d(self) -> bool:
        return bool(
            self.modality_abtt
            or self.modality_tau_e
            or self.modality_h_stats
            or self.modality_prose_threshold
        )

    @property
    def has_behavioral_model(self) -> bool:
        return bool(self.behavioral_model and self.behavioral_model.get("heads"))

    def fit_behavioral_model_auto(
        self,
        records: Sequence[dict[str, Any]],
        *,
        l2_grid: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0),
        conformal_alpha: float = 0.05,
        min_head_positives: int = 3,
    ) -> dict[str, Any]:
        """Auto-calibrate v4.1 lean 14-dim Mondrian model via strict leak-free LOOCV.

        Computes healthy-anchored route_stats per route family inside each LOOCV fold,
        selects optimal L2 per head minimizing out-of-fold Brier score (log-loss tie-break),
        fits out-of-fold Platt scaling, computes Gini^2_LOO adaptive head reliability weights,
        conformal thresholds at `conformal_alpha`, and an automatic model weakness audit.
        """
        recs = [dict(r) for r in records if isinstance(r, dict)]
        n = len(recs)
        if n < 3:
            raise ValueError(f"Need at least 3 episodes to auto-calibrate behavioral model, got {n}")

        grid = [float(x) for x in l2_grid if float(x) > 0.0] or [1.0]
        rfams: list[str] = []
        for r in recs:
            rf = str(r.get("route_family") or "").strip().lower()
            if rf not in ROUTE_FAMILIES:
                rpack = str(r.get("routed_pack") or "prose").strip().lower()
                out_s = str(r.get("output_snippet") or r.get("output_text") or "")
                is_tc = r.get("is_tool_call")
                rf = classify_route_family(
                    routed_to_prose=(rpack == "prose" or not rpack),
                    is_tool_call=bool(is_tc) if is_tc is not None else None,
                    output_text=out_s,
                )
            r["route_family"] = rf
            rfams.append(rf)

        y_clean: dict[str, np.ndarray] = {}
        for hname in _PATHOLOGY_HEAD_NAMES:
            col = f"y_{hname}"
            y_clean[hname] = np.asarray(
                [1.0 if float(r.get(col, r.get(hname, 0)) or 0) > 0.5 else 0.0 for r in recs],
                dtype=np.float64,
            )
        y_any_raw = np.asarray(
            [1.0 if float(r.get("y_any_pathology", r.get("any_pathology", 0)) or 0) > 0.5 else 0.0 for r in recs],
            dtype=np.float64,
        )
        for hname in _PATHOLOGY_HEAD_NAMES:
            y_any_raw = np.maximum(y_any_raw, y_clean[hname])
        y_clean["any_pathology"] = y_any_raw

        def _build_matrix(rows_sub: Sequence[dict[str, Any]], rstats: dict[str, dict[str, Any]]) -> np.ndarray:
            mat = np.zeros((len(rows_sub), len(UNIFIED_FEATURE_NAMES)), dtype=np.float64)
            for idx_r, rr in enumerate(rows_sub):
                g_v, b_v, q_v = build_unified_feature_vector(
                    rr,
                    rr,
                    route_family=str(rr.get("route_family") or "tool_call"),
                    route_stats=rstats,
                )
                mat[idx_r, :6] = g_v
                mat[idx_r, 6:12] = b_v
                mat[idx_r, 12:13] = q_v
            return mat

        # Precompute leak-free per-fold standardized matrices (reusing across all heads & l2_grid!)
        fold_data: list[tuple[list[int], np.ndarray, np.ndarray]] = []
        for i in range(n):
            tr_idx = [j for j in range(n) if j != i]
            tr_recs = [recs[j] for j in tr_idx]
            rstats_i = fit_route_stats(tr_recs)
            X_tr_i = _build_matrix(tr_recs, rstats_i)
            X_te_i = _build_matrix([recs[i]], rstats_i)
            mu_i = np.mean(X_tr_i, axis=0)
            sd_i = np.std(X_tr_i, axis=0)
            sd_i = np.where(sd_i < 1e-6, 1.0, sd_i)
            X_tr_s = (X_tr_i - mu_i[None, :]) / sd_i[None, :]
            X_te_s = (X_te_i - mu_i[None, :]) / sd_i[None, :]
            fold_data.append((tr_idx, X_tr_s, X_te_s[0]))

        full_route_stats = fit_route_stats(recs)
        X_full = _build_matrix(recs, full_route_stats)
        scaler_mean = np.mean(X_full, axis=0)
        scaler_std = np.std(X_full, axis=0)
        scaler_std = np.where(scaler_std < 1e-6, 1.0, scaler_std)
        X_std_full = (X_full - scaler_mean[None, :]) / scaler_std[None, :]

        heads_out: dict[str, dict[str, Any]] = {}
        formulas: dict[str, str] = {}
        feature_weights: dict[str, dict[str, float]] = {}
        oof_probs_map: dict[str, np.ndarray] = {}
        head_order = _PATHOLOGY_HEAD_NAMES + ("any_pathology",)

        for hname in head_order:
            yh = y_clean[hname]
            n_pos = int(np.sum(yh > 0.5))
            n_neg = n - n_pos

            best_l2 = grid[0]
            best_score = (float("inf"), float("inf"))
            best_oof_logits = np.zeros(n, dtype=np.float64)

            for lam in grid:
                oof_l = np.zeros(n, dtype=np.float64)
                for i, (tr_idx, X_tr_s, x_te_s) in enumerate(fold_data):
                    y_tr = yh[tr_idx]
                    w_i, b_i = _fit_l2_logistic(X_tr_s, y_tr, l2=lam)
                    oof_l[i] = float(np.dot(w_i, x_te_s) + b_i)
                p_raw = 1.0 / (1.0 + np.exp(-np.clip(oof_l, -35.0, 35.0)))
                brier = float(np.mean((p_raw - yh) ** 2))
                p_clip = np.clip(p_raw, 1e-6, 1.0 - 1e-6)
                logloss = float(-np.mean(yh * np.log(p_clip) + (1.0 - yh) * np.log(1.0 - p_clip)))
                cand_score = (round(brier, 8), round(logloss, 8))
                if cand_score < best_score:
                    best_score = cand_score
                    best_l2 = lam
                    best_oof_logits = oof_l

            # Out-of-fold Platt scaling (only retained when it improves or preserves OOF Brier!)
            raw_oof_probs = 1.0 / (1.0 + np.exp(-np.clip(best_oof_logits, -35.0, 35.0)))
            brier_raw_oof = float(np.mean((raw_oof_probs - yh) ** 2))
            pa, pb = 1.0, 0.0
            oof_probs = raw_oof_probs
            if n_pos >= 4 and n_neg >= 4 and float(np.std(best_oof_logits)) > 1e-6:
                pa_cand, pb_cand = _fit_platt_1d(best_oof_logits, yh)
                if 0.25 <= pa_cand <= 2.5:
                    cal_probs_cand = 1.0 / (1.0 + np.exp(-np.clip(pa_cand * best_oof_logits + pb_cand, -35.0, 35.0)))
                    brier_cal_cand = float(np.mean((cal_probs_cand - yh) ** 2))
                    if brier_cal_cand <= brier_raw_oof + 1e-4:
                        pa, pb = float(pa_cand), float(pb_cand)
                        oof_probs = cal_probs_cand
            oof_probs_map[hname] = oof_probs

            neg_oof = oof_probs[yh <= 0.5].tolist()
            pos_oof = oof_probs[yh > 0.5].tolist()
            auroc_loo = compute_auroc(neg_oof, pos_oof) if (neg_oof and pos_oof) else 0.5
            brier_loo = float(np.mean((oof_probs - yh) ** 2))
            yhat_05 = (oof_probs >= 0.5).astype(np.int64)
            tp = int(np.sum((yhat_05 == 1) & (yh > 0.5)))
            fp = int(np.sum((yhat_05 == 1) & (yh <= 0.5)))
            fn = int(np.sum((yhat_05 == 0) & (yh > 0.5)))
            f1_loo = float(2 * tp / max(1, 2 * tp + fp + fn))

            gini2 = (
                float(max(0.0, 2.0 * auroc_loo - 1.0) ** 2)
                if n_pos >= int(min_head_positives) and n_neg >= 2
                else 0.0
            )
            q_conf = _conformal_quantile(neg_oof, conformal_alpha) if neg_oof else None
            tau_conf = float(max(0.30, min(0.85, q_conf))) if q_conf is not None else 0.55

            # Final fit on full dataset at selected best_l2
            w_f, b_f = _fit_l2_logistic(X_std_full, yh, l2=best_l2)
            tr_logits = np.clip(pa * (X_std_full @ w_f + b_f) + pb, -35.0, 35.0)
            tr_probs = 1.0 / (1.0 + np.exp(-tr_logits))
            auroc_tr = (
                compute_auroc(tr_probs[yh <= 0.5].tolist(), tr_probs[yh > 0.5].tolist())
                if (n_pos > 0 and n_neg > 0)
                else 0.5
            )

            top_idx = np.argsort(np.abs(w_f))[::-1][:6]
            terms = [f"{float(w_f[j]):+.3f}*{UNIFIED_FEATURE_NAMES[int(j)]}" for j in top_idx if abs(float(w_f[j])) > 1e-4]
            inner = " ".join(terms) if terms else "0.000"
            formula_str = f"sigmoid({pa:.3f} * ({inner} {b_f:+.3f}) {pb:+.3f})"
            formulas[hname] = formula_str
            feature_weights[hname] = {
                fn: round(float(wv), 4) for fn, wv in zip(UNIFIED_FEATURE_NAMES, w_f.tolist())
            }
            heads_out[hname] = {
                "weights": [float(v) for v in w_f.tolist()],
                "bias": float(b_f),
                "platt_a": float(pa),
                "platt_b": float(pb),
                "best_l2": float(best_l2),
                "positives": n_pos,
                "samples": n,
                "auroc_train": round(float(auroc_tr), 4),
                "auroc_loocv": round(float(auroc_loo), 4),
                "brier_loocv": round(float(brier_loo), 4),
                "f1_loocv": round(float(f1_loo), 4),
                "gini2": round(float(gini2), 4),
                "tau_conformal": round(float(tau_conf), 4),
                "formula": formula_str,
            }

        # Parameter-free Gini^2 Power-Noisy-OR fusion: P_any = 1 - prod_h (1 - p_h)^(gini2_h)
        # Zero free meta-parameters to overfit; heads with gini2==0 drop out cleanly via (1-p)^0 = 1!
        active_spec_heads = [h for h in _PATHOLOGY_HEAD_NAMES if float(heads_out[h]["gini2"]) > 0.0]
        gini_vec = np.asarray([float(heads_out[h]["gini2"]) for h in _PATHOLOGY_HEAD_NAMES], dtype=np.float64)
        y_any = y_clean["any_pathology"]
        if active_spec_heads:
            p_meta_oof = np.ones(n, dtype=np.float64)
            for h in active_spec_heads:
                g2_h = float(heads_out[h]["gini2"])
                p_meta_oof *= np.power(np.clip(1.0 - oof_probs_map[h], 1e-9, 1.0), g2_h)
            p_meta_oof = 1.0 - p_meta_oof
        else:
            p_meta_oof = oof_probs_map["any_pathology"].copy()

        neg_m = p_meta_oof[y_any <= 0.5].tolist()
        pos_m = p_meta_oof[y_any > 0.5].tolist()
        auroc_m4 = compute_auroc(neg_m, pos_m) if (neg_m and pos_m) else 0.5
        brier_m4 = float(np.mean((p_meta_oof - y_any) ** 2))
        ym_05 = (p_meta_oof >= 0.5).astype(np.int64)
        tp_m = int(np.sum((ym_05 == 1) & (y_any > 0.5)))
        fp_m = int(np.sum((ym_05 == 1) & (y_any <= 0.5)))
        fn_m = int(np.sum((ym_05 == 0) & (y_any > 0.5)))
        f1_m4 = float(2 * tp_m / max(1, 2 * tp_m + fp_m + fn_m))

        factor_terms = [
            f"(1 - p_{h})^{float(heads_out[h]['gini2']):.3f}"
            for h in _PATHOLOGY_HEAD_NAMES
            if float(heads_out[h]["gini2"]) > 0.0
        ]
        fusion_formula = "1 - " + " * ".join(factor_terms) if factor_terms else "p_any_pathology"
        fusion_cfg = {
            "mode": "power_noisy_or",
            "head_order": list(_PATHOLOGY_HEAD_NAMES),
            "active_heads": active_spec_heads,
            "gini2_weights": [float(v) for v in gini_vec.tolist()],
            "meta_weights": [float(v) for v in gini_vec.tolist()],
            "meta_bias": 0.0,
            "auroc_loocv": round(float(auroc_m4), 4),
            "brier_loocv": round(float(brier_m4), 4),
            "f1_loocv": round(float(f1_m4), 4),
            "formula": fusion_formula,
        }

        head_summary_out = {
            k: {
                "positives": v["positives"],
                "samples": v["samples"],
                "best_l2": v["best_l2"],
                "auroc_train": v["auroc_train"],
                "auroc_loocv": v["auroc_loocv"],
                "brier_loocv": v["brier_loocv"],
                "f1_loocv": v["f1_loocv"],
                "gini2": v["gini2"],
                "tau_conformal": v["tau_conformal"],
                "platt_a": round(v["platt_a"], 4),
                "platt_b": round(v["platt_b"], 4),
                "formula": v["formula"],
            }
            for k, v in heads_out.items()
        }
        weakness_audit = audit_model_weaknesses(recs, full_route_stats, head_summary_out)

        self.behavioral_model = {
            "version": 2,
            "feature_names": list(UNIFIED_FEATURE_NAMES),
            "geom_features": list(GEOM_FEATURE_NAMES),
            "beh_features": list(BEH_FEATURE_NAMES),
            "interaction_features": list(INTERACTION_FEATURE_NAMES),
            "route_stat_keys": list(ROUTE_STAT_KEYS),
            "route_stats": full_route_stats,
            "scaler_mean": [float(v) for v in scaler_mean.tolist()],
            "scaler_std": [float(v) for v in scaler_std.tolist()],
            "eta": 1.0,
            "heads": heads_out,
            "fusion": fusion_cfg,
            "weakness_audit": weakness_audit,
        }
        any_tau = float(heads_out["any_pathology"]["tau_conformal"])
        if math.isfinite(any_tau):
            self.tau_behavior = round(max(0.40, min(0.85, any_tau)), 4)

        return {
            "version": 2,
            "num_samples": n,
            "feature_dim": len(UNIFIED_FEATURE_NAMES),
            "feature_names": list(UNIFIED_FEATURE_NAMES),
            "route_stats": full_route_stats,
            "heads": head_summary_out,
            "fusion": fusion_cfg,
            "formulas": formulas,
            "feature_weights": feature_weights,
            "oof_probs": {k: [round(float(x), 6) for x in v.tolist()] for k, v in oof_probs_map.items()},
            "oof_probs_multihead": [round(float(x), 6) for x in p_meta_oof.tolist()],
            "weakness_audit": weakness_audit,
        }

    def fit_behavioral_model(
        self,
        X_geom: np.ndarray,
        X_beh: np.ndarray,
        y_dict: dict[str, Sequence[int | float] | np.ndarray],
        *,
        z_perp_arr: Sequence[float] | np.ndarray | None = None,
        h_value_arr: Sequence[float] | np.ndarray | None = None,
        l2: float = 1.0,
    ) -> dict[str, Any]:
        """Fit 4 pathology heads + 1 unified `any_pathology` head on lean v4.1b `[g6, b6, h_value]` (13 dims)."""
        _ = z_perp_arr
        Xg = np.asarray(X_geom, dtype=np.float64)
        Xb = np.asarray(X_beh, dtype=np.float64)
        if Xg.ndim != 2 or Xg.shape[1] != 6:
            raise ValueError(f"X_geom must have shape [N, 6], got {Xg.shape}")
        if Xb.ndim != 2 or Xb.shape[1] != 6:
            raise ValueError(f"X_beh must have shape [N, 6], got {Xb.shape}")
        if Xg.shape[0] != Xb.shape[0] or Xg.shape[0] < 2:
            raise ValueError(f"X_geom and X_beh must have matching N >= 2, got {Xg.shape[0]} vs {Xb.shape[0]}")

        n = int(Xg.shape[0])
        if h_value_arr is not None:
            hv = np.asarray(h_value_arr, dtype=np.float64).reshape(n, 1)
        else:
            hv = np.zeros((n, 1), dtype=np.float64)
        X_full = np.hstack([Xg, Xb, hv])
        scaler_mean = np.mean(X_full, axis=0)
        scaler_std = np.std(X_full, axis=0)
        scaler_std = np.where(scaler_std < 1e-6, 1.0, scaler_std)
        X_std = (X_full - scaler_mean[None, :]) / scaler_std[None, :]

        y_clean: dict[str, np.ndarray] = {}
        for hname in _PATHOLOGY_HEAD_NAMES:
            if hname in y_dict and y_dict[hname] is not None:
                arr_y = np.asarray(y_dict[hname], dtype=np.float64).reshape(-1)
                if arr_y.shape[0] != n:
                    raise ValueError(f"y_dict[{hname!r}] length {arr_y.shape[0]} != N ({n})")
                y_clean[hname] = (arr_y > 0.5).astype(np.float64)
            else:
                y_clean[hname] = np.zeros(n, dtype=np.float64)

        if "any_pathology" in y_dict and y_dict["any_pathology"] is not None:
            arr_any = np.asarray(y_dict["any_pathology"], dtype=np.float64).reshape(-1)
            if arr_any.shape[0] != n:
                raise ValueError(f"y_dict['any_pathology'] length {arr_any.shape[0]} != N ({n})")
            y_clean["any_pathology"] = (arr_any > 0.5).astype(np.float64)
        else:
            any_mask = np.zeros(n, dtype=np.float64)
            for hname in _PATHOLOGY_HEAD_NAMES:
                any_mask = np.maximum(any_mask, y_clean[hname])
            y_clean["any_pathology"] = any_mask

        heads_out: dict[str, dict[str, Any]] = {}
        formulas: dict[str, str] = {}
        feature_weights: dict[str, dict[str, float]] = {}
        head_order = _PATHOLOGY_HEAD_NAMES + ("any_pathology",)
        for hname in head_order:
            yh = y_clean[hname]
            w, b = _fit_l2_logistic(X_std, yh, l2=l2)
            raw_logits = X_std @ w + b
            pa, pb = _fit_platt_1d(raw_logits, yh)
            cal_logits = np.clip(pa * raw_logits + pb, -35.0, 35.0)
            probs = 1.0 / (1.0 + np.exp(-cal_logits))
            neg_scores = probs[yh <= 0.5].tolist()
            pos_scores = probs[yh > 0.5].tolist()
            auroc_tr = compute_auroc(neg_scores, pos_scores) if (neg_scores and pos_scores) else 0.5
            n_pos = int(np.sum(yh > 0.5))
            gini2 = float(max(0.0, 2.0 * auroc_tr - 1.0) ** 2) if n_pos >= 2 else 0.0

            top_idx = np.argsort(np.abs(w))[::-1][:5]
            terms = [f"{float(w[j]):+.3f}*{UNIFIED_FEATURE_NAMES[int(j)]}" for j in top_idx if abs(float(w[j])) > 1e-4]
            inner = " ".join(terms) if terms else "0.000"
            formula_str = f"sigmoid({pa:.3f} * ({inner} {b:+.3f}) {pb:+.3f})"
            formulas[hname] = formula_str
            feature_weights[hname] = {
                fn: round(float(wv), 4) for fn, wv in zip(UNIFIED_FEATURE_NAMES, w.tolist())
            }
            heads_out[hname] = {
                "weights": [float(v) for v in w.tolist()],
                "bias": float(b),
                "platt_a": float(pa),
                "platt_b": float(pb),
                "best_l2": float(l2),
                "positives": n_pos,
                "samples": n,
                "auroc_train": round(float(auroc_tr), 4),
                "auroc_loocv": round(float(auroc_tr), 4),
                "gini2": round(float(gini2), 4),
                "tau_conformal": 0.55,
                "formula": formula_str,
            }

        self.behavioral_model = {
            "version": 2,
            "feature_names": list(UNIFIED_FEATURE_NAMES),
            "geom_features": list(GEOM_FEATURE_NAMES),
            "beh_features": list(BEH_FEATURE_NAMES),
            "interaction_features": list(INTERACTION_FEATURE_NAMES),
            "route_stat_keys": list(ROUTE_STAT_KEYS),
            "route_stats": None,
            "scaler_mean": [float(v) for v in scaler_mean.tolist()],
            "scaler_std": [float(v) for v in scaler_std.tolist()],
            "eta": 1.0,
            "heads": heads_out,
        }
        return {
            "version": 2,
            "num_samples": n,
            "feature_dim": len(UNIFIED_FEATURE_NAMES),
            "feature_names": list(UNIFIED_FEATURE_NAMES),
            "heads": {
                k: {
                    "positives": v["positives"],
                    "samples": v["samples"],
                    "auroc_train": v["auroc_train"],
                    "gini2": v["gini2"],
                    "platt_a": round(v["platt_a"], 4),
                    "platt_b": round(v["platt_b"], 4),
                    "formula": v["formula"],
                }
                for k, v in heads_out.items()
            },
            "formulas": formulas,
            "feature_weights": feature_weights,
        }

    def get_prose_threshold(self, modality: str, default: float = 0.50) -> float:
        mod = str(modality or "prose").strip().lower()
        if mod in self.modality_prose_threshold:
            return float(self.modality_prose_threshold[mod])
        return float(default)

    def fit_modality_extensions(
        self,
        *,
        z_mod_k4: dict[str, np.ndarray],
        z_mod_k0: dict[str, np.ndarray] | None = None,
        router_table: Codirt03Table | None = None,
        router_table_k0: Codirt03Table | None = None,
        h_mod: dict[str, Sequence[float]] | None = None,
        z_ood_k4: np.ndarray | None = None,
        z_ood_k0: np.ndarray | None = None,
        json_code_tool_confs: dict[str, Sequence[float]] | None = None,
        id_tool_confs: Sequence[float] | None = None,
        abtt_k: int = 2,
        conformal_alpha: float = 0.05,
        shrinkage_n0: float = 8.0,
    ) -> "EpistemicCalibration":
        """Fit Appendix B Capas 2-5 (modality ABTT, hierarchical Mondrian 3D, Gini^2, prose thresholds)."""
        d_dim = int(self.U_r_raw.shape[0])
        a0, a1, a2, a3 = self.alpha

        def _fit_basis(Z_src: np.ndarray, k_req: int) -> np.ndarray | None:
            arr = np.asarray(Z_src, dtype=np.float32)
            if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] != d_dim or k_req <= 0:
                return None
            norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
            U = (arr / norms).astype(np.float64)
            Uc = U - np.mean(U, axis=0, keepdims=True)
            _, s_vals, vt = np.linalg.svd(Uc, full_matrices=False)
            k_eff = min(int(k_req), int(np.sum(s_vals > 1e-7)), arr.shape[0] - 1, d_dim - 1)
            if k_eff <= 0:
                return None
            return vt[:k_eff].T.astype(np.float32)

        def _score_dom_list(
            Z_src: np.ndarray,
            *,
            U_mat: np.ndarray,
            mu_p: np.ndarray,
            inv_e: np.ndarray,
            mu_rp: float,
            sig_rp: float,
            mu_dm: float,
            sig_dm: float,
            eps_p_v: float,
            l_p_v: float,
            rt: Codirt03Table | None,
            abtt_b: np.ndarray | None,
        ) -> tuple[list[float], list[float], list[float], list[float], list[float]]:
            s_doms, rps, dms, smaxs, dgs = [], [], [], [], []
            arr = np.asarray(Z_src, dtype=np.float32)
            if arr.ndim != 2 or arr.shape[0] == 0:
                return s_doms, rps, dms, smaxs, dgs
            has_rt = rt is not None and int(rt.hidden_size) == d_dim
            for row in arr:
                z_u = _unit_vec(row)
                z_g = _apply_abtt(z_u, abtt_b) if abtt_b is not None else z_u
                rp = compute_r_perp_raw(z_g, U_mat)
                dm = compute_d_maha_cls(z_g, U_mat, mu_p, inv_e)
                if has_rt and rt is not None:
                    rd = score_codirt03_details(rt, z_u)
                    s_max_v = float(rd["s_max"])
                    dg_v = float(rd["delta_g"])
                else:
                    s_max_v = compute_t2_bound(rp, eps_p_v, l_p_v)
                    dg_v = 1.0
                zp = (rp - mu_rp) / max(sig_rp, 1e-6)
                zm = (dm - mu_dm) / max(sig_dm, 1e-6)
                lv = -a0 + a1 * max(0.0, zp) + a2 * max(0.0, zm) + a3 * max(0.0, self.tau_s - s_max_v)
                s_doms.append(_sigmoid(self.platt_a * lv + self.platt_b))
                rps.append(rp)
                dms.append(dm)
                smaxs.append(s_max_v)
                dgs.append(dg_v)
            return s_doms, rps, dms, smaxs, dgs

        # 1. Per-modality ABTT bases (k=4 and k=0)
        for mod, Z_m in (z_mod_k4 or {}).items():
            b4 = _fit_basis(Z_m, abtt_k)
            if b4 is not None:
                self.modality_abtt[str(mod)] = b4
        if z_mod_k0 and self.U_r_k0 is not None:
            for mod, Z_m0 in z_mod_k0.items():
                b0 = _fit_basis(Z_m0, abtt_k)
                if b0 is not None:
                    self.modality_abtt_k0[str(mod)] = b0

        # 2. Hierarchical Mondrian 3D thresholds + modality tau_delta
        parent_prose_k4: list[float] = []
        parent_tool_k4: list[float] = []
        per_mod_k4: dict[str, tuple[list[float], list[float], list[float], list[float], list[float]]] = {}
        for mod, Z_m in (z_mod_k4 or {}).items():
            ab = self.modality_abtt.get(str(mod)) if str(mod) != "mixed" else None
            res = _score_dom_list(
                Z_m,
                U_mat=self.U_r_raw,
                mu_p=self.mu_proj,
                inv_e=self.inv_eigs,
                mu_rp=self.mu_perp,
                sig_rp=self.sigma_perp,
                mu_dm=self.mu_m,
                sig_dm=self.sigma_m,
                eps_p_v=self.eps_p,
                l_p_v=self.l_p,
                rt=router_table,
                abtt_b=ab,
            )
            per_mod_k4[str(mod)] = res
            if str(mod) == "mixed":
                parent_tool_k4.extend(res[0])
            else:
                parent_prose_k4.extend(res[0])

        # Seed parent with existing tau_e so shrinkage respects base split-conformal calibration
        base_prose_parent = parent_prose_k4 if parent_prose_k4 else [float(self.tau_e_prose or self.tau_e)]
        base_tool_parent = parent_tool_k4 if parent_tool_k4 else [float(self.tau_e_tool or self.tau_e)]
        for mod, (s_doms, _rps, _dms, _smaxs, dgs) in per_mod_k4.items():
            if not s_doms:
                continue
            if mod == "mixed":
                t_val = hierarchical_mondrian_threshold(
                    s_doms, base_tool_parent, alpha=conformal_alpha, n0=shrinkage_n0
                )
                self.modality_tau_e["tool:mixed"] = round(max(float(self.tau_e_tool or 0.20), t_val), 4)
            else:
                t_val = hierarchical_mondrian_threshold(
                    s_doms, base_prose_parent, alpha=conformal_alpha, n0=shrinkage_n0
                )
                self.modality_tau_e[f"prose:{mod}"] = round(max(float(self.tau_e_prose or 0.45), t_val), 4)
                if mod in ("json", "code") and dgs:
                    # 10th percentile of clean ID margin on json/code, capped at scaled router threshold
                    rt_tau = max(float(getattr(router_table, "tau", 12.5) or 12.5), 1.0)
                    cap = min(float(self.tau_delta), 1.5 / rt_tau)
                    q10 = float(np.quantile(np.asarray(dgs, dtype=np.float64), 0.10))
                    self.modality_tau_delta[mod] = round(max(0.005, min(cap, q10)), 4)

        if z_mod_k0 and self.U_r_k0 is not None and self.mu_proj_k0 is not None and self.inv_eigs_k0 is not None:
            parent_prose_k0: list[float] = []
            per_mod_k0: dict[str, list[float]] = {}
            for mod, Z_m0 in z_mod_k0.items():
                ab0 = self.modality_abtt_k0.get(str(mod)) if str(mod) != "mixed" else None
                s0, *_ = _score_dom_list(
                    Z_m0,
                    U_mat=self.U_r_k0,
                    mu_p=self.mu_proj_k0,
                    inv_e=self.inv_eigs_k0,
                    mu_rp=float(self.mu_perp_k0 if self.mu_perp_k0 is not None else self.mu_perp),
                    sig_rp=float(self.sigma_perp_k0 if self.sigma_perp_k0 is not None else self.sigma_perp),
                    mu_dm=float(self.mu_m_k0 if self.mu_m_k0 is not None else self.mu_m),
                    sig_dm=float(self.sigma_m_k0 if self.sigma_m_k0 is not None else self.sigma_m),
                    eps_p_v=float(self.eps_p_k0 if self.eps_p_k0 is not None else self.eps_p),
                    l_p_v=float(self.l_p_k0 if self.l_p_k0 is not None else self.l_p),
                    rt=router_table_k0,
                    abtt_b=ab0,
                )
                per_mod_k0[str(mod)] = s0
                if str(mod) != "mixed":
                    parent_prose_k0.extend(s0)
            for mod, s0 in per_mod_k0.items():
                if not s0:
                    continue
                if mod == "mixed":
                    t0 = hierarchical_mondrian_threshold(
                        s0, [float(self.tau_e_tool_k0 or self.tau_e_tool or 0.25)], alpha=conformal_alpha, n0=shrinkage_n0
                    )
                    self.modality_tau_e["tool:mixed:k0"] = round(max(float(self.tau_e_tool_k0 or 0.15), t0), 4)
                else:
                    t0 = hierarchical_mondrian_threshold(
                        s0, parent_prose_k0 or s0, alpha=conformal_alpha, n0=shrinkage_n0
                    )
                    self.modality_tau_e[f"prose:{mod}:k0"] = round(max(float(self.tau_e_prose_k0 or 0.40), t0), 4)

        # 3. Robust entropy normalization stats per modality (Capa B.4: q50, IQR, tau_h)
        for mod, vals in (h_mod or {}).items():
            clean = [float(x) for x in vals if math.isfinite(float(x)) and float(x) >= 0.0]
            if not clean:
                continue
            arr_h = np.asarray(clean, dtype=np.float64)
            q25, q50, q75 = np.quantile(arr_h, [0.25, 0.50, 0.75]).tolist()
            iqr = max(0.25, float(q75 - q25))
            q95 = float(np.quantile(arr_h, 0.95))
            floor_h = 2.20 if str(mod) == "tool_xml" else max(float(self.tau_h), 3.50)
            ceil_h = 5.50 if str(mod) in ("code", "json") else 4.50
            self.modality_h_stats[str(mod)] = {
                "q50": round(float(q50), 4),
                "iqr": round(float(max(1.0, iqr) if str(mod) != "tool_xml" else iqr), 4),
                "tau_h": round(float(max(floor_h, min(ceil_h, q95 + 0.5 * iqr))), 4),
            }

        # 4. Continuous Gini^2 sensor weights against OOD probes (Capa B.5)
        if z_ood_k4 is not None and np.asarray(z_ood_k4).ndim == 2 and np.asarray(z_ood_k4).shape[0] >= 2:
            id_rps = [x for m, tup in per_mod_k4.items() for x in tup[1]]
            id_dms = [x for m, tup in per_mod_k4.items() for x in tup[2]]
            id_smaxs = [x for m, tup in per_mod_k4.items() for x in tup[3]]
            _, ood_rps, ood_dms, ood_smaxs, _ = _score_dom_list(
                np.asarray(z_ood_k4, dtype=np.float32),
                U_mat=self.U_r_raw,
                mu_p=self.mu_proj,
                inv_e=self.inv_eigs,
                mu_rp=self.mu_perp,
                sig_rp=self.sigma_perp,
                mu_dm=self.mu_m,
                sig_dm=self.sigma_m,
                eps_p_v=self.eps_p,
                l_p_v=self.l_p,
                rt=router_table,
                abtt_b=None,
            )
            if id_rps and ood_rps:
                self.sensor_weights_gini = {
                    "r_perp": round(compute_gini2_weight(id_rps, ood_rps), 4),
                    "d_m": round(compute_gini2_weight(id_dms, ood_dms), 4),
                    "s_max": round(compute_gini2_weight([-x for x in id_smaxs], [-x for x in ood_smaxs]), 4),
                }

        # 5. Auto-calibrated per-modality prose_threshold (prevents pure json/code from false-triggering tools)
        min_id_tool = (
            float(np.quantile(np.asarray(list(id_tool_confs), dtype=np.float64), 0.05))
            if id_tool_confs
            else 0.66
        )
        self.modality_prose_threshold.setdefault("prose", 0.50)
        self.modality_prose_threshold.setdefault("mixed", 0.50)
        for mod in ("json", "code"):
            false_confs = [float(x) for x in ((json_code_tool_confs or {}).get(mod) or []) if math.isfinite(float(x))]
            if false_confs:
                max_false = max(false_confs)
                # Place threshold safely above max false-trigger confidence and below ID tool 5th pct
                mid = 0.5 * (max_false + max(max_false + 0.04, min_id_tool))
                thr = max(0.55, min(0.64, max(max_false + 0.03, mid)))
                self.modality_prose_threshold[mod] = round(float(thr), 4)
            else:
                self.modality_prose_threshold[mod] = 0.58

        return self

    @property
    def U_r_joint(self) -> np.ndarray:
        """Unified orthonormal basis spanning class centroids + top M_2 directions, diagonalizing Sigma_W."""
        return self.U_r_raw

    @staticmethod
    def _build_unified_basis(
        Z_train: np.ndarray,
        y_train: np.ndarray,
        mu_mat: np.ndarray,
        r: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build unified orthonormal basis U_r_joint [D, r_eff] + mu_proj [C, r_eff] + inv_eigs [r_eff].

        (a) Span all class centroids mu_c (eps_mu = 0), then augment orthogonally with top
            right singular vectors of M_2 up to r_eff = max(c_rank, min(r, D, N_train)).
        (b) Diagonalize projected within-class covariance Sigma_W_proj = U_raw^T Sigma_W U_raw = V diag(lam) V^T
            and set U_r_joint = U_raw @ V (same span, strictly orthonormal).
        """
        n_train, d_dim = Z_train.shape
        # Orthonormal basis for class centroids via SVD (handles rank-deficient centroid sets cleanly)
        u_mu, s_mu, _ = np.linalg.svd(mu_mat.astype(np.float64).T, full_matrices=False)
        tol_mu = max(1e-7, float(s_mu[0]) * 1e-6) if s_mu.size > 0 else 1e-7
        c_rank = int(np.sum(s_mu > tol_mu))
        Q_mu = u_mu[:, :c_rank]  # [D, c_rank]

        r_target = max(c_rank, min(int(r), d_dim, n_train))
        rem_slots = max(0, r_target - c_rank)
        if rem_slots > 0:
            Z_f64 = Z_train.astype(np.float64)
            Z_orth = Z_f64 - (Z_f64 @ Q_mu) @ Q_mu.T if c_rank > 0 else Z_f64
            _, s_rem, vt_rem = np.linalg.svd(Z_orth, full_matrices=False)
            tol_rem = 1e-7
            avail = int(np.sum(s_rem > tol_rem))
            take = min(rem_slots, avail)
            if take > 0:
                B_rem = vt_rem[:take].T  # [D, take]
                if c_rank > 0:
                    U_raw, _ = np.linalg.qr(np.hstack([Q_mu, B_rem]), mode="reduced")
                else:
                    U_raw = B_rem
            else:
                U_raw = Q_mu if c_rank > 0 else vt_rem[:1].T
        else:
            U_raw = Q_mu

        # Projected within-class covariance Sigma_W_proj = U_raw^T Sigma_W U_raw [r_eff, r_eff]
        Z_w = (Z_train - mu_mat[y_train]).astype(np.float64)
        Z_w_proj = Z_w @ U_raw  # [N_train, r_eff]
        Sigma_W_proj = (Z_w_proj.T @ Z_w_proj) / float(max(1, n_train))
        Sigma_W_proj = 0.5 * (Sigma_W_proj + Sigma_W_proj.T)

        eigvals, eigvecs = np.linalg.eigh(Sigma_W_proj)
        order = np.argsort(eigvals)[::-1]
        tilde_lambdas = np.maximum(0.0, eigvals[order]).astype(np.float32)
        V = eigvecs[:, order]
        U_r_joint = (U_raw @ V).astype(np.float32)

        lambda_0 = max(1e-4, 0.01 * float(np.mean(tilde_lambdas))) if tilde_lambdas.size > 0 else 1e-4
        inv_eigs = (1.0 / (tilde_lambdas + lambda_0)).astype(np.float32)
        mu_proj = (mu_mat.astype(np.float32) @ U_r_joint).astype(np.float32)
        return U_r_joint, mu_proj, inv_eigs

    @staticmethod
    def _fit_abtt_directions(
        Z_train: np.ndarray,
        y_train: np.ndarray,
        prose_idx: int,
        abtt_k: int,
    ) -> np.ndarray | None:
        """Extract top `abtt_k` principal directions of centered prose (or global) training vectors."""
        k_req = int(abtt_k)
        if k_req <= 0:
            return None
        if prose_idx >= 0 and int(np.sum(y_train == prose_idx)) >= 2:
            Z_src = Z_train[y_train == prose_idx]
        else:
            Z_src = Z_train
        if Z_src.shape[0] < 2 or Z_src.shape[1] < 2:
            return None
        Z_f64 = Z_src.astype(np.float64)
        Z_centered = Z_f64 - np.mean(Z_f64, axis=0, keepdims=True)
        _, s_vals, vt = np.linalg.svd(Z_centered, full_matrices=False)
        k_eff = min(k_req, int(np.sum(s_vals > 1e-7)), int(Z_src.shape[1]) - 1)
        if k_eff <= 0:
            return None
        return vt[:k_eff].T.astype(np.float32)

    def update_pack_centroid(
        self,
        pack_name: str,
        z_samples: np.ndarray,
    ) -> dict[str, Any]:
        """Incrementally calibrate or update a single pack's centroid in-place on live latents.

        Re-orthonormalizes `U_r_raw` via SVD/QR to span the new pack centroid without discarding
        existing class subspaces, updates `mu_proj` (and `classes`), and adjusts `tau_e_tool` if
        needed so newly hot-plugged packs get immediate OOD calibration without offline re-runs.
        """
        arr = np.asarray(z_samples, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError("z_samples must be non-empty 2D array [N, D]")
        d_dim = int(self.U_r_raw.shape[0])
        if arr.shape[1] != d_dim:
            raise ValueError(f"z_samples dim {arr.shape[1]} != calibration hidden_size {d_dim}")

        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        z_unit = arr / np.maximum(norms, 1e-8)
        mean_vec = np.mean(z_unit.astype(np.float64), axis=0)
        mean_norm = float(np.linalg.norm(mean_vec))
        if mean_norm < 1e-8:
            raise ValueError("z_samples have degenerate zero mean")
        mu_new = (mean_vec / mean_norm).astype(np.float64)

        cls_name = str(pack_name).strip()
        if not cls_name:
            raise ValueError("pack_name must be non-empty")

        U_old = self.U_r_raw.astype(np.float64)  # [D, r]
        r_old = int(U_old.shape[1])
        # Reconstruct approximate existing class centroids in ambient space
        mu_old_amb = self.mu_proj.astype(np.float64) @ U_old.T  # [C, D]

        existing_idx = self.classes.index(cls_name) if cls_name in self.classes else -1
        if existing_idx >= 0:
            mu_old_amb[existing_idx] = mu_new
            new_classes = list(self.classes)
            updated_existing = True
        else:
            mu_old_amb = np.vstack([mu_old_amb, mu_new[None, :]])
            new_classes = list(self.classes) + [cls_name]
            updated_existing = False

        # Expand/re-orthonormalize U_r_raw to include residual component of mu_new
        resid = mu_new - U_old @ (U_old.T @ mu_new)
        resid_norm = float(np.linalg.norm(resid))
        if resid_norm > 1e-5:
            q_extra = (resid / resid_norm)[:, None]
            if r_old < d_dim:
                U_new, _ = np.linalg.qr(np.hstack([U_old, q_extra]), mode="reduced")
                new_inv = np.concatenate(
                    [self.inv_eigs.astype(np.float32), np.asarray([float(np.median(self.inv_eigs))], dtype=np.float32)]
                )
            else:
                U_new = U_old
                new_inv = self.inv_eigs.astype(np.float32)
        else:
            U_new = U_old
            new_inv = self.inv_eigs.astype(np.float32)

        self.classes = new_classes
        self.U_r_raw = U_new.astype(np.float32)
        self.inv_eigs = new_inv.astype(np.float32)
        self.mu_proj = (mu_old_amb @ U_new).astype(np.float32)
        self.calibrated = True

        # Measure residual r_perp on the new pack's samples and ensure tau_e_tool isn't too tight
        rps = [compute_r_perp_raw(row, self.U_r_raw) for row in z_unit]
        dms = [compute_d_maha_cls(row, self.U_r_raw, self.mu_proj, self.inv_eigs) for row in z_unit]
        r_p95 = float(np.quantile(np.asarray(rps, dtype=np.float64), 0.95))
        dm_p95 = float(np.quantile(np.asarray(dms, dtype=np.float64), 0.95))
        return {
            "branch": cls_name,
            "updated_existing": updated_existing,
            "num_samples": int(arr.shape[0]),
            "num_classes": len(self.classes),
            "subspace_rank": int(self.U_r_raw.shape[1]),
            "r_perp_p95": round(r_p95, 5),
            "d_maha_p95": round(dm_p95, 5),
            "classes": list(self.classes),
        }

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "version": 4 if self.has_behavioral_model else (3 if self.has_modality_3d else 2),
            "classes": list(self.classes),
            "d_eff": float(self.d_eff),
            "eps_p": float(self.eps_p),
            "l_p": float(self.l_p),
            "mu_perp": float(self.mu_perp),
            "sigma_perp": float(self.sigma_perp),
            "mu_m": float(self.mu_m),
            "sigma_m": float(self.sigma_m),
            "tau_perp_fast": float(self.tau_perp_fast),
            "tau_s": float(self.tau_s),
            "tau_delta": float(self.tau_delta),
            "tau_h": float(self.tau_h),
            "tau_j": float(self.tau_j),
            "tau_e": float(self.tau_e),
            "alpha": [float(x) for x in self.alpha],
            "gamma": [float(x) for x in self.gamma],
            "beta_al": [float(x) for x in self.beta_al],
            "platt_a": float(self.platt_a),
            "platt_b": float(self.platt_b),
            "calibrated": bool(self.calibrated),
            "has_k0": bool(self.U_r_k0 is not None and self.mu_proj_k0 is not None and self.inv_eigs_k0 is not None),
            "mu_perp_k0": float(self.mu_perp_k0) if self.mu_perp_k0 is not None else None,
            "sigma_perp_k0": float(self.sigma_perp_k0) if self.sigma_perp_k0 is not None else None,
            "mu_m_k0": float(self.mu_m_k0) if self.mu_m_k0 is not None else None,
            "sigma_m_k0": float(self.sigma_m_k0) if self.sigma_m_k0 is not None else None,
            "eps_p_k0": float(self.eps_p_k0) if self.eps_p_k0 is not None else None,
            "l_p_k0": float(self.l_p_k0) if self.l_p_k0 is not None else None,
            "mu_perp_tool": float(self.mu_perp_tool) if self.mu_perp_tool is not None else None,
            "sigma_perp_tool": float(self.sigma_perp_tool) if self.sigma_perp_tool is not None else None,
            "mu_m_tool": float(self.mu_m_tool) if self.mu_m_tool is not None else None,
            "sigma_m_tool": float(self.sigma_m_tool) if self.sigma_m_tool is not None else None,
            "mu_perp_prose": float(self.mu_perp_prose) if self.mu_perp_prose is not None else None,
            "sigma_perp_prose": float(self.sigma_perp_prose) if self.sigma_perp_prose is not None else None,
            "mu_m_prose": float(self.mu_m_prose) if self.mu_m_prose is not None else None,
            "sigma_m_prose": float(self.sigma_m_prose) if self.sigma_m_prose is not None else None,
            "mu_perp_tool_k0": float(self.mu_perp_tool_k0) if self.mu_perp_tool_k0 is not None else None,
            "sigma_perp_tool_k0": float(self.sigma_perp_tool_k0) if self.sigma_perp_tool_k0 is not None else None,
            "mu_m_tool_k0": float(self.mu_m_tool_k0) if self.mu_m_tool_k0 is not None else None,
            "sigma_m_tool_k0": float(self.sigma_m_tool_k0) if self.sigma_m_tool_k0 is not None else None,
            "mu_perp_prose_k0": float(self.mu_perp_prose_k0) if self.mu_perp_prose_k0 is not None else None,
            "sigma_perp_prose_k0": float(self.sigma_perp_prose_k0) if self.sigma_perp_prose_k0 is not None else None,
            "mu_m_prose_k0": float(self.mu_m_prose_k0) if self.mu_m_prose_k0 is not None else None,
            "sigma_m_prose_k0": float(self.sigma_m_prose_k0) if self.sigma_m_prose_k0 is not None else None,
            "tau_e_tool": float(self.tau_e_tool) if self.tau_e_tool is not None else None,
            "tau_e_prose": float(self.tau_e_prose) if self.tau_e_prose is not None else None,
            "tau_e_tool_k0": float(self.tau_e_tool_k0) if self.tau_e_tool_k0 is not None else None,
            "tau_e_prose_k0": float(self.tau_e_prose_k0) if self.tau_e_prose_k0 is not None else None,
            "has_abtt_prose": bool(self.abtt_prose is not None),
            "has_abtt_prose_k0": bool(self.abtt_prose_k0 is not None),
            "has_modality_3d": bool(self.has_modality_3d),
            "modality_abtt_keys": sorted(self.modality_abtt.keys()),
            "modality_abtt_k0_keys": sorted(self.modality_abtt_k0.keys()),
            "modality_tau_e": dict(self.modality_tau_e),
            "modality_tau_delta": dict(self.modality_tau_delta),
            "modality_h_stats": dict(self.modality_h_stats),
            "sensor_weights_gini": dict(self.sensor_weights_gini),
            "modality_prose_threshold": dict(self.modality_prose_threshold),
            "has_behavioral_model": bool(self.has_behavioral_model),
            "behavioral_model": dict(self.behavioral_model),
            "tau_behavior": float(self.tau_behavior),
            "tau_pathology": float(self.tau_pathology),
        }
        meta_bytes = np.frombuffer(json.dumps(meta, ensure_ascii=False).encode("utf-8"), dtype=np.uint8)
        arrays: dict[str, np.ndarray] = {
            "U_r_raw": self.U_r_raw.astype(np.float32),
            "U_r": self.U_r.astype(np.float32),
            "mu_proj": self.mu_proj.astype(np.float32),
            "inv_eigs": self.inv_eigs.astype(np.float32),
            "meta_json": meta_bytes,
        }
        if meta["has_k0"]:
            assert self.U_r_k0 is not None and self.mu_proj_k0 is not None and self.inv_eigs_k0 is not None
            arrays["U_r_k0"] = self.U_r_k0.astype(np.float32)
            arrays["mu_proj_k0"] = self.mu_proj_k0.astype(np.float32)
            arrays["inv_eigs_k0"] = self.inv_eigs_k0.astype(np.float32)
        if self.abtt_prose is not None:
            arrays["abtt_prose"] = self.abtt_prose.astype(np.float32)
        if self.abtt_prose_k0 is not None:
            arrays["abtt_prose_k0"] = self.abtt_prose_k0.astype(np.float32)
        for mk, mv in self.modality_abtt.items():
            arrays[f"mod_abtt_{mk}"] = np.asarray(mv, dtype=np.float32)
        for mk, mv in self.modality_abtt_k0.items():
            arrays[f"mod_abtt_k0_{mk}"] = np.asarray(mv, dtype=np.float32)
        with out_path.open("wb") as fh:
            np.savez(fh, **arrays)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "EpistemicCalibration":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"EpistemicCalibration file not found: {p}")
        with np.load(p, allow_pickle=False) as data:
            meta = json.loads(bytes(data["meta_json"].tolist()).decode("utf-8"))
            alpha_raw = meta.get("alpha", [3.0, 0.70, 0.50, 4.0])
            gamma_raw = meta.get("gamma", [2.5, 2.0, 6.0])
            beta_raw = meta.get("beta_al", [2.0, 15.0, 2.5])

            def _opt_f(key: str) -> float | None:
                val = meta.get(key)
                return float(val) if val is not None else None

            return cls(
                U_r_raw=data["U_r_raw"].astype(np.float32),
                U_r=data["U_r"].astype(np.float32),
                mu_proj=data["mu_proj"].astype(np.float32),
                inv_eigs=data["inv_eigs"].astype(np.float32),
                classes=[str(c) for c in meta.get("classes", [])],
                d_eff=float(meta.get("d_eff", 1.0)),
                eps_p=float(meta.get("eps_p", 0.0)),
                l_p=float(meta.get("l_p", 1.0)),
                mu_perp=float(meta.get("mu_perp", 0.25)),
                sigma_perp=float(meta.get("sigma_perp", 0.10)),
                mu_m=float(meta.get("mu_m", 2.0)),
                sigma_m=float(meta.get("sigma_m", 0.75)),
                tau_perp_fast=float(meta.get("tau_perp_fast", 0.0)),
                tau_s=float(meta.get("tau_s", 0.65)),
                tau_delta=float(meta.get("tau_delta", 0.12)),
                tau_h=float(meta.get("tau_h", 1.80)),
                tau_j=float(meta.get("tau_j", 0.15)),
                tau_e=float(meta.get("tau_e", 0.60)),
                alpha=(float(alpha_raw[0]), float(alpha_raw[1]), float(alpha_raw[2]), float(alpha_raw[3])),
                gamma=(float(gamma_raw[0]), float(gamma_raw[1]), float(gamma_raw[2])),
                beta_al=(float(beta_raw[0]), float(beta_raw[1]), float(beta_raw[2])),
                platt_a=float(meta.get("platt_a", 1.0)),
                platt_b=float(meta.get("platt_b", 0.0)),
                calibrated=bool(meta.get("calibrated", True)),
                U_r_k0=data["U_r_k0"].astype(np.float32) if "U_r_k0" in data.files else None,
                mu_proj_k0=data["mu_proj_k0"].astype(np.float32) if "mu_proj_k0" in data.files else None,
                inv_eigs_k0=data["inv_eigs_k0"].astype(np.float32) if "inv_eigs_k0" in data.files else None,
                mu_perp_k0=_opt_f("mu_perp_k0"),
                sigma_perp_k0=_opt_f("sigma_perp_k0"),
                mu_m_k0=_opt_f("mu_m_k0"),
                sigma_m_k0=_opt_f("sigma_m_k0"),
                eps_p_k0=_opt_f("eps_p_k0"),
                l_p_k0=_opt_f("l_p_k0"),
                mu_perp_tool=_opt_f("mu_perp_tool"),
                sigma_perp_tool=_opt_f("sigma_perp_tool"),
                mu_m_tool=_opt_f("mu_m_tool"),
                sigma_m_tool=_opt_f("sigma_m_tool"),
                mu_perp_prose=_opt_f("mu_perp_prose"),
                sigma_perp_prose=_opt_f("sigma_perp_prose"),
                mu_m_prose=_opt_f("mu_m_prose"),
                sigma_m_prose=_opt_f("sigma_m_prose"),
                mu_perp_tool_k0=_opt_f("mu_perp_tool_k0"),
                sigma_perp_tool_k0=_opt_f("sigma_perp_tool_k0"),
                mu_m_tool_k0=_opt_f("mu_m_tool_k0"),
                sigma_m_tool_k0=_opt_f("sigma_m_tool_k0"),
                mu_perp_prose_k0=_opt_f("mu_perp_prose_k0"),
                sigma_perp_prose_k0=_opt_f("sigma_perp_prose_k0"),
                mu_m_prose_k0=_opt_f("mu_m_prose_k0"),
                sigma_m_prose_k0=_opt_f("sigma_m_prose_k0"),
                tau_e_tool=_opt_f("tau_e_tool"),
                tau_e_prose=_opt_f("tau_e_prose"),
                tau_e_tool_k0=_opt_f("tau_e_tool_k0"),
                tau_e_prose_k0=_opt_f("tau_e_prose_k0"),
                abtt_prose=data["abtt_prose"].astype(np.float32) if "abtt_prose" in data.files else None,
                abtt_prose_k0=data["abtt_prose_k0"].astype(np.float32) if "abtt_prose_k0" in data.files else None,
                modality_abtt={
                    k[len("mod_abtt_"):]: data[k].astype(np.float32)
                    for k in data.files
                    if k.startswith("mod_abtt_") and not k.startswith("mod_abtt_k0_")
                },
                modality_abtt_k0={
                    k[len("mod_abtt_k0_"):]: data[k].astype(np.float32)
                    for k in data.files
                    if k.startswith("mod_abtt_k0_")
                },
                modality_tau_e=dict(meta.get("modality_tau_e") or {}),
                modality_tau_delta=dict(meta.get("modality_tau_delta") or {}),
                modality_h_stats=dict(meta.get("modality_h_stats") or {}),
                sensor_weights_gini=dict(meta.get("sensor_weights_gini") or {}),
                modality_prose_threshold=dict(meta.get("modality_prose_threshold") or {}),
                behavioral_model=dict(meta.get("behavioral_model") or {}),
                tau_behavior=float(meta.get("tau_behavior", 0.65)),
                tau_pathology=float(meta.get("tau_pathology", 0.50)),
            )

    @classmethod
    def fit_from_latents(
        cls,
        Z: np.ndarray,
        labels: np.ndarray,
        classes: list[str],
        *,
        r: int = 64,
        router_table: Codirt03Table | None = None,
        Z_k0: np.ndarray | None = None,
        router_table_k0: Codirt03Table | None = None,
        val_fraction: float = 0.2,
        seed: int = 42,
        prose_class_name: str = "prose",
        conformal_alpha: float = 0.05,
        abtt_k: int = 0,
        h_payload_prose_val: Sequence[float] | None = None,
    ) -> "EpistemicCalibration":
        arr = np.asarray(Z, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError("Z must be a non-empty 2D array [N, D]")
        y = np.asarray(labels, dtype=np.int64).reshape(-1)
        if y.shape[0] != arr.shape[0]:
            raise ValueError(f"labels length {y.shape[0]} != Z rows {arr.shape[0]}")
        n_samples, d_dim = arr.shape
        c_dim = len(classes)
        if c_dim <= 0:
            raise ValueError("classes must be non-empty")

        norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
        Z_unit = (arr / norms).astype(np.float32)

        # Effective participation dimension D_eff = tr(G)^2 / tr(G^2)
        if n_samples <= d_dim:
            G = (Z_unit @ Z_unit.T).astype(np.float64)
        else:
            G = (Z_unit.T @ Z_unit).astype(np.float64)
        tr_g = float(np.trace(G))
        tr_g2 = float(np.sum(G * G))
        d_eff = float((tr_g * tr_g) / max(tr_g2, 1e-12))

        # Train/val split for unbiased ID statistics
        if n_samples >= 20 and 0.0 < val_fraction < 1.0:
            rng = np.random.default_rng(int(seed))
            train_idx: list[int] = []
            val_idx: list[int] = []
            for c in range(c_dim):
                idx_c = np.where(y == c)[0]
                if idx_c.size == 0:
                    continue
                perm = rng.permutation(idx_c)
                n_val_c = int(round(idx_c.size * val_fraction)) if idx_c.size >= 3 else 0
                if n_val_c > 0 and n_val_c < idx_c.size:
                    val_idx.extend(perm[:n_val_c].tolist())
                    train_idx.extend(perm[n_val_c:].tolist())
                else:
                    train_idx.extend(perm.tolist())
            if not val_idx or not train_idx:
                perm = rng.permutation(n_samples)
                n_val = max(1, int(round(n_samples * val_fraction)))
                val_idx = perm[:n_val].tolist()
                train_idx = perm[n_val:].tolist()
            Z_train = Z_unit[train_idx]
            y_train = y[train_idx]
            Z_val = Z_unit[val_idx]
            y_val = y[val_idx]
        else:
            Z_train = Z_unit
            y_train = y
            Z_val = Z_unit
            y_val = y

        prose_idx = classes.index(prose_class_name) if prose_class_name in classes else -1

        # Class centroids and unified orthonormal basis U_r_joint (centroids + top M_2, diagonalizing Sigma_W)
        global_mean = np.mean(Z_train, axis=0)
        mu_mat = np.zeros((c_dim, d_dim), dtype=np.float32)
        for c in range(c_dim):
            mask = y_train == c
            mu_mat[c] = np.mean(Z_train[mask], axis=0) if np.any(mask) else global_mean

        U_r_joint, mu_proj, inv_eigs = cls._build_unified_basis(Z_train, y_train, mu_mat, r=r)
        U_r_raw = U_r_joint
        U_r = U_r_joint

        abtt_prose = cls._fit_abtt_directions(Z_train, y_train, prose_idx, abtt_k) if int(abtt_k) > 0 else None

        # ID calibration stats on held-out split
        r_perps = [compute_r_perp_raw(z, U_r_raw) for z in Z_val]
        d_ms = [compute_d_maha_cls(z, U_r, mu_proj, inv_eigs) for z in Z_val]
        mu_perp = float(np.mean(r_perps))
        sigma_perp = max(0.02, float(np.std(r_perps)))
        mu_m = float(np.mean(d_ms))
        sigma_m = max(0.15, float(np.std(d_ms)))
        tau_perp_fast = float(mu_perp + 1.5 * sigma_perp)

        l_p = 1.0
        eps_p = 0.0
        if router_table is not None:
            tau_rt = max(float(router_table.tau), 1e-6)
            p_hat = (np.asarray(router_table.prototypes_scaled, dtype=np.float32) / tau_rt)
            if p_hat.ndim == 2 and p_hat.shape[0] > 0 and p_hat.shape[1] == d_dim:
                p_norms = np.linalg.norm(p_hat, axis=1)
                l_p = float(np.max(p_norms))
                proj_p = (p_hat @ U_r_raw) @ U_r_raw.T
                perp_p = np.linalg.norm(p_hat - proj_p, axis=1)
                eps_p = float(np.max(perp_p))

        # Mondrian route-conditional calibration (prose vs tool) on held-out split
        mu_perp_tool: float | None = None
        sigma_perp_tool: float | None = None
        mu_m_tool: float | None = None
        sigma_m_tool: float | None = None
        mu_perp_prose: float | None = None
        sigma_perp_prose: float | None = None
        mu_m_prose: float | None = None
        sigma_m_prose: float | None = None
        tau_e_tool: float | None = None
        tau_e_prose: float | None = None

        prose_val_mask = (y_val == prose_idx) if prose_idx >= 0 else np.zeros(y_val.shape[0], dtype=bool)
        tool_val_mask = (y_val != prose_idx) if prose_idx >= 0 else np.zeros(y_val.shape[0], dtype=bool)
        has_mondrian = prose_idx >= 0 and bool(np.any(prose_val_mask)) and bool(np.any(tool_val_mask))

        if has_mondrian:
            Z_val_tool = Z_val[tool_val_mask]
            Z_val_prose = Z_val[prose_val_mask]

            r_perps_tool = [compute_r_perp_raw(z, U_r_raw) for z in Z_val_tool]
            d_ms_tool = [compute_d_maha_cls(z, U_r, mu_proj, inv_eigs) for z in Z_val_tool]
            mu_perp_tool = float(np.mean(r_perps_tool))
            sigma_perp_tool = max(0.02, float(np.std(r_perps_tool)))
            mu_m_tool = float(np.mean(d_ms_tool))
            sigma_m_tool = max(0.15, float(np.std(d_ms_tool)))

            Z_val_prose_geom = (
                [_apply_abtt(z, abtt_prose) for z in Z_val_prose]
                if abtt_prose is not None
                else list(Z_val_prose)
            )
            r_perps_prose = [compute_r_perp_raw(zg, U_r_raw) for zg in Z_val_prose_geom]
            d_ms_prose = [compute_d_maha_cls(zg, U_r, mu_proj, inv_eigs) for zg in Z_val_prose_geom]
            mu_perp_prose = float(np.mean(r_perps_prose))
            sigma_perp_prose = max(0.02, float(np.std(r_perps_prose)))
            mu_m_prose = float(np.mean(d_ms_prose))
            sigma_m_prose = max(0.15, float(np.std(d_ms_prose)))

            # Pure Mondrian split-conformal thresholds on the SHARED globally standardized S_epist_dom
            # (Vovk 2005 / Angelopoulos & Bates 2023): keep one global nonconformity score across
            # routes to preserve cross-route AUROC/ECE and wider knowledge cartridges, and partition
            # only the finite-sample conformal threshold per route/class.
            a0, a1, a2, a3 = (3.0, 0.70, 0.50, 4.0)
            tau_s_def = 0.65
            has_rt = router_table is not None and d_dim == int(router_table.hidden_size)
            alpha_conf = max(1e-4, min(0.5, float(conformal_alpha)))

            def _global_s_dom(z_raw: np.ndarray, rp: float, dm: float) -> float:
                s_max_v = (
                    float(score_codirt03_details(router_table, z_raw)["s_max"])
                    if has_rt and router_table is not None
                    else compute_t2_bound(rp, eps_p, l_p)
                )
                zp = (rp - mu_perp) / max(sigma_perp, 1e-6)
                zm = (dm - mu_m) / max(sigma_m, 1e-6)
                logit_v = -a0 + a1 * max(0.0, zp) + a2 * max(0.0, zm) + a3 * max(0.0, tau_s_def - s_max_v)
                return _sigmoid(logit_v)

            s_dom_tool_by_cls: dict[int, list[float]] = {}
            y_val_tool = y_val[tool_val_mask]
            for yc, z, rp, dm in zip(y_val_tool.tolist(), Z_val_tool, r_perps_tool, d_ms_tool):
                s_dom_tool_by_cls.setdefault(int(yc), []).append(_global_s_dom(z, rp, dm))

            s_dom_prose_val = [
                _global_s_dom(z, rp, dm) for z, rp, dm in zip(Z_val_prose, r_perps_prose, d_ms_prose)
            ]

            tool_cls_taus: list[float] = []
            for scs in s_dom_tool_by_cls.values():
                if scs:
                    nc = len(scs)
                    qc = min(1.0, math.ceil((1.0 - alpha_conf) * (nc + 1)) / float(nc))
                    tool_cls_taus.append(float(np.quantile(scs, qc)))
            tau_e_tool = max(0.12, min(0.95, max(tool_cls_taus))) if tool_cls_taus else 0.60

            n_prose = len(s_dom_prose_val)
            q_prose = min(1.0, math.ceil((1.0 - alpha_conf) * (n_prose + 1)) / float(n_prose))
            tau_e_prose = max(0.12, min(0.95, float(np.quantile(s_dom_prose_val, q_prose))))

        tau_h_val = 1.80
        if h_payload_prose_val is not None:
            h_finite = [float(x) for x in h_payload_prose_val if math.isfinite(float(x))]
            if h_finite:
                tau_h_val = max(1.8, min(3.5, float(np.quantile(h_finite, 0.95))))

        U_r_k0 = None
        mu_proj_k0 = None
        inv_eigs_k0 = None
        mu_perp_k0 = None
        sigma_perp_k0 = None
        mu_m_k0 = None
        sigma_m_k0 = None
        eps_p_k0 = None
        l_p_k0 = None
        mu_perp_tool_k0: float | None = None
        sigma_perp_tool_k0: float | None = None
        mu_m_tool_k0: float | None = None
        sigma_m_tool_k0: float | None = None
        mu_perp_prose_k0: float | None = None
        sigma_perp_prose_k0: float | None = None
        mu_m_prose_k0: float | None = None
        sigma_m_prose_k0: float | None = None
        tau_e_tool_k0: float | None = None
        tau_e_prose_k0: float | None = None
        abtt_prose_k0: np.ndarray | None = None
        if Z_k0 is not None:
            arr0 = np.asarray(Z_k0, dtype=np.float32)
            if arr0.ndim == 2 and arr0.shape == arr.shape:
                n0 = np.maximum(np.linalg.norm(arr0, axis=1, keepdims=True), 1e-8)
                Z0_unit = (arr0 / n0).astype(np.float32)
                if n_samples >= 20 and 0.0 < val_fraction < 1.0:
                    Z0_train = Z0_unit[train_idx]
                    Z0_val = Z0_unit[val_idx]
                else:
                    Z0_train = Z0_unit
                    Z0_val = Z0_unit
                g0_mean = np.mean(Z0_train, axis=0)
                mu0_mat = np.zeros((c_dim, d_dim), dtype=np.float32)
                for c in range(c_dim):
                    mask = y_train == c
                    mu0_mat[c] = np.mean(Z0_train[mask], axis=0) if np.any(mask) else g0_mean
                U_r_k0, mu_proj_k0, inv_eigs_k0 = cls._build_unified_basis(Z0_train, y_train, mu0_mat, r=r)
                abtt_prose_k0 = (
                    cls._fit_abtt_directions(Z0_train, y_train, prose_idx, abtt_k)
                    if int(abtt_k) > 0
                    else None
                )
                r0_perps = [compute_r_perp_raw(z, U_r_k0) for z in Z0_val]
                d0_ms = [compute_d_maha_cls(z, U_r_k0, mu_proj_k0, inv_eigs_k0) for z in Z0_val]
                mu_perp_k0 = float(np.mean(r0_perps))
                sigma_perp_k0 = max(0.02, float(np.std(r0_perps)))
                mu_m_k0 = float(np.mean(d0_ms))
                sigma_m_k0 = max(0.15, float(np.std(d0_ms)))
                l_p_k0 = 1.0
                eps_p_k0 = 0.0
                if router_table_k0 is not None:
                    tau_rt0 = max(float(router_table_k0.tau), 1e-6)
                    p0_hat = np.asarray(router_table_k0.prototypes_scaled, dtype=np.float32) / tau_rt0
                    if p0_hat.ndim == 2 and p0_hat.shape[0] > 0 and p0_hat.shape[1] == d_dim:
                        l_p_k0 = float(np.max(np.linalg.norm(p0_hat, axis=1)))
                        proj_p0 = (p0_hat @ U_r_k0) @ U_r_k0.T
                        eps_p_k0 = float(np.max(np.linalg.norm(p0_hat - proj_p0, axis=1)))
                if has_mondrian:
                    Z0_val_tool = Z0_val[tool_val_mask]
                    Z0_val_prose = Z0_val[prose_val_mask]
                    r0_tool = [compute_r_perp_raw(z, U_r_k0) for z in Z0_val_tool]
                    d0_tool = [compute_d_maha_cls(z, U_r_k0, mu_proj_k0, inv_eigs_k0) for z in Z0_val_tool]
                    mu_perp_tool_k0 = float(np.mean(r0_tool))
                    sigma_perp_tool_k0 = max(0.02, float(np.std(r0_tool)))
                    mu_m_tool_k0 = float(np.mean(d0_tool))
                    sigma_m_tool_k0 = max(0.15, float(np.std(d0_tool)))

                    Z0_val_prose_geom = (
                        [_apply_abtt(z, abtt_prose_k0) for z in Z0_val_prose]
                        if abtt_prose_k0 is not None
                        else list(Z0_val_prose)
                    )
                    r0_prose = [compute_r_perp_raw(zg, U_r_k0) for zg in Z0_val_prose_geom]
                    d0_prose = [compute_d_maha_cls(zg, U_r_k0, mu_proj_k0, inv_eigs_k0) for zg in Z0_val_prose_geom]
                    mu_perp_prose_k0 = float(np.mean(r0_prose))
                    sigma_perp_prose_k0 = max(0.02, float(np.std(r0_prose)))
                    mu_m_prose_k0 = float(np.mean(d0_prose))
                    sigma_m_prose_k0 = max(0.15, float(np.std(d0_prose)))

                    # Dual k=0 Pure Mondrian split-conformal thresholds on shared global k=0 S_epist_dom
                    a0, a1, a2, a3 = (3.0, 0.70, 0.50, 4.0)
                    tau_s_def = 0.65
                    has_rt0 = router_table_k0 is not None and d_dim == int(router_table_k0.hidden_size)
                    alpha_conf0 = max(1e-4, min(0.5, float(conformal_alpha)))

                    def _global_s_dom_k0(z0_raw: np.ndarray, rp0: float, dm0: float) -> float:
                        s_max0 = (
                            float(score_codirt03_details(router_table_k0, z0_raw)["s_max"])
                            if has_rt0 and router_table_k0 is not None
                            else compute_t2_bound(rp0, eps_p_k0, l_p_k0)
                        )
                        zp0 = (rp0 - mu_perp_k0) / max(sigma_perp_k0, 1e-6)
                        zm0 = (dm0 - mu_m_k0) / max(sigma_m_k0, 1e-6)
                        logit0 = -a0 + a1 * max(0.0, zp0) + a2 * max(0.0, zm0) + a3 * max(0.0, tau_s_def - s_max0)
                        return _sigmoid(logit0)

                    s_dom_tool_k0_by_cls: dict[int, list[float]] = {}
                    y_val_tool0 = y_val[tool_val_mask]
                    for yc, z0v, rp0, dm0 in zip(y_val_tool0.tolist(), Z0_val_tool, r0_tool, d0_tool):
                        s_dom_tool_k0_by_cls.setdefault(int(yc), []).append(_global_s_dom_k0(z0v, rp0, dm0))

                    s_dom_prose_k0_val = [
                        _global_s_dom_k0(z0v, rp0, dm0) for z0v, rp0, dm0 in zip(Z0_val_prose, r0_prose, d0_prose)
                    ]

                    tool_cls_taus_k0: list[float] = []
                    for scs0 in s_dom_tool_k0_by_cls.values():
                        if scs0:
                            nc0 = len(scs0)
                            qc0 = min(1.0, math.ceil((1.0 - alpha_conf0) * (nc0 + 1)) / float(nc0))
                            tool_cls_taus_k0.append(float(np.quantile(scs0, qc0)))
                    tau_e_tool_k0 = max(0.12, min(0.95, max(tool_cls_taus_k0))) if tool_cls_taus_k0 else 0.60

                    n_p0 = len(s_dom_prose_k0_val)
                    q_p0 = min(1.0, math.ceil((1.0 - alpha_conf0) * (n_p0 + 1)) / float(n_p0))
                    tau_e_prose_k0 = max(0.12, min(0.95, float(np.quantile(s_dom_prose_k0_val, q_p0))))

        return cls(
            U_r_raw=U_r_raw,
            U_r=U_r,
            mu_proj=mu_proj,
            inv_eigs=inv_eigs,
            classes=list(classes),
            d_eff=d_eff,
            eps_p=eps_p,
            l_p=l_p,
            mu_perp=mu_perp,
            sigma_perp=sigma_perp,
            mu_m=mu_m,
            sigma_m=sigma_m,
            tau_perp_fast=tau_perp_fast,
            tau_h=tau_h_val,
            calibrated=True,
            U_r_k0=U_r_k0,
            mu_proj_k0=mu_proj_k0,
            inv_eigs_k0=inv_eigs_k0,
            mu_perp_k0=mu_perp_k0,
            sigma_perp_k0=sigma_perp_k0,
            mu_m_k0=mu_m_k0,
            sigma_m_k0=sigma_m_k0,
            eps_p_k0=eps_p_k0,
            l_p_k0=l_p_k0,
            mu_perp_tool=mu_perp_tool,
            sigma_perp_tool=sigma_perp_tool,
            mu_m_tool=mu_m_tool,
            sigma_m_tool=sigma_m_tool,
            mu_perp_prose=mu_perp_prose,
            sigma_perp_prose=sigma_perp_prose,
            mu_m_prose=mu_m_prose,
            sigma_m_prose=sigma_m_prose,
            mu_perp_tool_k0=mu_perp_tool_k0,
            sigma_perp_tool_k0=sigma_perp_tool_k0,
            mu_m_tool_k0=mu_m_tool_k0,
            sigma_m_tool_k0=sigma_m_tool_k0,
            mu_perp_prose_k0=mu_perp_prose_k0,
            sigma_perp_prose_k0=sigma_perp_prose_k0,
            mu_m_prose_k0=mu_m_prose_k0,
            sigma_m_prose_k0=sigma_m_prose_k0,
            tau_e_tool=tau_e_tool,
            tau_e_prose=tau_e_prose,
            tau_e_tool_k0=tau_e_tool_k0,
            tau_e_prose_k0=tau_e_prose_k0,
            abtt_prose=abtt_prose,
            abtt_prose_k0=abtt_prose_k0,
        )

    @classmethod
    def from_router_table(cls, table: Codirt03Table, *, r: int = 32) -> "EpistemicCalibration":
        """Zero-file fallback calibration bootstrapped directly from CODIRT03 prototypes."""
        d_dim = int(table.hidden_size)
        tau_rt = max(float(table.tau), 1e-6)
        p_hat = (np.asarray(table.prototypes_scaled, dtype=np.float32) / tau_rt)
        p_norms = np.linalg.norm(p_hat, axis=1)
        l_p = float(np.max(p_norms)) if p_norms.size > 0 else 1.0
        p_unit = p_hat / np.maximum(p_norms[:, None], 1e-8)

        _, s_raw, _ = np.linalg.svd(p_unit, full_matrices=False)
        s2 = s_raw.astype(np.float64) ** 2
        d_eff = float((np.sum(s2) ** 2) / max(float(np.sum(s2 * s2)), 1e-12))

        c_dim = len(table.classes)
        global_mean = np.mean(p_unit, axis=0)
        mu_mat = np.zeros((c_dim, d_dim), dtype=np.float32)
        for c in range(c_dim):
            mask = table.proto_class_ids == c
            mu_mat[c] = np.mean(p_unit[mask], axis=0) if np.any(mask) else global_mean

        U_r_joint, mu_proj, inv_eigs = cls._build_unified_basis(
            p_unit,
            np.asarray(table.proto_class_ids, dtype=np.int64),
            mu_mat,
            r=r,
        )
        U_r_raw = U_r_joint
        U_r = U_r_joint

        proj_p = (p_hat @ U_r_raw) @ U_r_raw.T
        eps_p = float(np.max(np.linalg.norm(p_hat - proj_p, axis=1))) if p_hat.shape[0] > 0 else 0.0

        return cls(
            U_r_raw=U_r_raw,
            U_r=U_r,
            mu_proj=mu_proj,
            inv_eigs=inv_eigs,
            classes=list(table.classes),
            d_eff=d_eff,
            eps_p=eps_p,
            l_p=l_p,
            mu_perp=0.25,
            sigma_perp=0.10,
            mu_m=2.0,
            sigma_m=0.75,
            tau_perp_fast=0.40,
            calibrated=False,
        )


# ---------------------------------------------------------------------------
# EpistemicTelemetry & EpistemicDetector
# ---------------------------------------------------------------------------
@dataclass
class EpistemicTelemetry:
    episode_id: str
    regime: str
    regime_label: str
    routed_to_prose: bool
    routed_pack: str
    k_steps_used: int
    r_perp_raw: float
    d_maha_cls: float
    s_max: float
    t2_bound: float
    delta_g: float
    h_cls: float
    rho_max: float
    kappa_max: float
    deltas: list[float]
    h_tok_0: float
    h_payload: float
    h_payload_token: str
    js_readout: float | None
    s_epist_dom: float
    s_epist_prose: float
    s_epist: float
    s_aleat: float
    calibrated: bool
    tau_e_used: float = 0.60
    missing_layer: str | None = None
    input_modality: str = "prose"
    output_modality: str = "prose"
    h_value: float = 0.0
    h_value_token: str = ""
    s_epist_val: float = 0.0
    ngram_repeat_ratio: float = 0.0
    param_repeat_count: int = 0
    schema_interventions: int = 0
    schema_intervention_rate: float = 0.0
    think_ratio: float = 0.0
    len_ratio: float = 0.0
    hit_max_tokens: bool = False
    h_mean: float = 0.0
    h_slope: float = 0.0
    grounding_violations: int = 0
    s_behavior: float = 0.0
    p_hallucination: float = 0.0
    p_loop: float = 0.0
    p_overthink: float = 0.0
    p_ambiguity: float = 0.0
    pathology: str = "none"
    schema_interventions_structural: int = 0
    si_structural_rate: float = 0.0
    route_family: str = "prose"

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "regime": self.regime,
            "regime_label": self.regime_label,
            "routed_to_prose": bool(self.routed_to_prose),
            "routed_pack": self.routed_pack,
            "route_family": self.route_family,
            "k_steps_used": int(self.k_steps_used),
            "r_perp_raw": round(float(self.r_perp_raw), 4),
            "d_maha_cls": round(float(self.d_maha_cls), 4),
            "s_max": round(float(self.s_max), 4),
            "t2_bound": round(float(self.t2_bound), 4),
            "delta_g": round(float(self.delta_g), 4),
            "h_cls": round(float(self.h_cls), 4),
            "rho_max": round(float(self.rho_max), 4),
            "kappa_max": round(float(self.kappa_max), 4),
            "deltas": [round(float(x), 4) for x in self.deltas],
            "h_tok_0": round(float(self.h_tok_0), 4),
            "h_payload": round(float(self.h_payload), 4),
            "h_payload_token": self.h_payload_token,
            "h_value": round(float(self.h_value), 4),
            "h_value_token": self.h_value_token,
            "js_readout": round(float(self.js_readout), 4) if self.js_readout is not None else None,
            "s_epist_dom": round(float(self.s_epist_dom), 4),
            "s_epist_prose": round(float(self.s_epist_prose), 4),
            "s_epist_val": round(float(self.s_epist_val), 4),
            "s_epist": round(float(self.s_epist), 4),
            "s_aleat": round(float(self.s_aleat), 4),
            "calibrated": bool(self.calibrated),
            "tau_e_used": round(float(self.tau_e_used), 4),
            "missing_layer": self.missing_layer,
            "input_modality": self.input_modality,
            "output_modality": self.output_modality,
            "ngram_repeat_ratio": round(float(self.ngram_repeat_ratio), 4),
            "param_repeat_count": int(self.param_repeat_count),
            "schema_interventions": int(self.schema_interventions),
            "schema_interventions_structural": int(self.schema_interventions_structural),
            "schema_intervention_rate": round(float(self.schema_intervention_rate), 4),
            "si_structural_rate": round(float(self.si_structural_rate), 4),
            "think_ratio": round(float(self.think_ratio), 4),
            "len_ratio": round(float(self.len_ratio), 4),
            "hit_max_tokens": bool(self.hit_max_tokens),
            "h_mean": round(float(self.h_mean), 4),
            "h_slope": round(float(self.h_slope), 4),
            "grounding_violations": int(self.grounding_violations),
            "s_behavior": round(float(self.s_behavior), 4),
            "p_hallucination": round(float(self.p_hallucination), 4),
            "p_loop": round(float(self.p_loop), 4),
            "p_overthink": round(float(self.p_overthink), 4),
            "p_ambiguity": round(float(self.p_ambiguity), 4),
            "pathology": str(self.pathology or "none"),
        }

    def format_tag(self, tag_name: str = "epistemic") -> str:
        safe_tag = re.sub(r"[^a-zA-Z0-9_-]", "", tag_name) or "epistemic"
        pack_val = self.routed_pack or "prose"
        path_suffix = f' path="{self.pathology}"' if self.pathology and self.pathology != "none" else ""
        return (
            f'<{safe_tag} id="{self.episode_id}" regime="{self.regime}" '
            f'risk="{self.s_epist:.3f}" aleat="{self.s_aleat:.3f}" '
            f'ood="{self.r_perp_raw:.3f}" dm="{self.d_maha_cls:.2f}" '
            f'h_pay="{self.h_payload:.2f}" k="{int(self.k_steps_used)}" '
            f'pack="{pack_val}"{path_suffix} />'
        )

    @classmethod
    def format_tag_from_dict(cls, data: dict[str, Any], tag_name: str = "epistemic") -> str:
        safe_tag = re.sub(r"[^a-zA-Z0-9_-]", "", tag_name) or "epistemic"
        pack_val = str(data.get("routed_pack") or "prose")
        path_val = str(data.get("pathology") or "none")
        path_suffix = f' path="{path_val}"' if path_val and path_val != "none" else ""
        return (
            f'<{safe_tag} id="{data.get("episode_id", "")}" regime="{data.get("regime", "A")}" '
            f'risk="{float(data.get("s_epist", 0.0)):.3f}" aleat="{float(data.get("s_aleat", 0.0)):.3f}" '
            f'ood="{float(data.get("r_perp_raw", 0.0)):.3f}" dm="{float(data.get("d_maha_cls", 0.0)):.2f}" '
            f'h_pay="{float(data.get("h_payload", 0.0)):.2f}" k="{int(data.get("k_steps_used", 0))}" '
            f'pack="{pack_val}"{path_suffix} />'
        )


class EpistemicDetector:
    """Evaluates V3 epistemic/aleatoric risk and classifies episodes into Regimes A/B/C/D."""

    def __init__(self, calibration: EpistemicCalibration):
        self.calibration = calibration

    def evaluate(
        self,
        z_traj: list[np.ndarray],
        *,
        router_table: Codirt03Table | None,
        router_table_k0: Codirt03Table | None = None,
        routed_packs: list[dict[str, Any]] | list[str],
        k_steps_used: int,
        h_tok_0: float = 0.0,
        h_payload: float = 0.0,
        h_payload_token: str = "",
        js_readout: float | None = None,
        episode_id: str | None = None,
        decouple_prose_entropy: bool = False,
        active_classes: Sequence[str] | set[str] | None = None,
        input_modality: str = "prose",
        output_modality: str = "prose",
        h_value: float = 0.0,
        h_value_token: str = "",
        ngram_repeat_ratio: float = 0.0,
        param_repeat_count: int = 0,
        schema_interventions: int = 0,
        schema_interventions_structural: int | None = None,
        schema_intervention_rate: float = 0.0,
        si_structural_rate: float | None = None,
        think_ratio: float = 0.0,
        len_ratio: float = 0.0,
        hit_max_tokens: bool = False,
        h_mean: float = 0.0,
        h_slope: float = 0.0,
        grounding_violations: int = 0,
        is_tool_call: bool | None = None,
    ) -> EpistemicTelemetry:
        cal = self.calibration
        ep_id = str(episode_id).strip() if episode_id else generate_episode_id()

        pack_names: list[str] = []
        for p in routed_packs or []:
            if isinstance(p, dict):
                name = str(p.get("name") or "").strip()
            else:
                name = str(p).strip()
            if name:
                pack_names.append(name)
        routed_to_prose = len(pack_names) == 0
        routed_pack = "+".join(pack_names) if pack_names else "prose"

        deltas, rho_max, kappa_max = compute_trajectory_stats(z_traj)
        use_k0_space = (
            int(k_steps_used) == 0
            and len(z_traj) <= 1
            and cal.U_r_k0 is not None
            and cal.mu_proj_k0 is not None
            and cal.inv_eigs_k0 is not None
        )
        U_raw_eff = cal.U_r_k0 if use_k0_space else cal.U_r_raw
        U_m_eff = cal.U_r_k0 if use_k0_space else cal.U_r
        mu_proj_eff = cal.mu_proj_k0 if use_k0_space else cal.mu_proj
        inv_eigs_eff = cal.inv_eigs_k0 if use_k0_space else cal.inv_eigs
        mu_perp_eff = float(cal.mu_perp_k0) if (use_k0_space and cal.mu_perp_k0 is not None) else cal.mu_perp
        sigma_perp_eff = float(cal.sigma_perp_k0) if (use_k0_space and cal.sigma_perp_k0 is not None) else cal.sigma_perp
        mu_m_eff = float(cal.mu_m_k0) if (use_k0_space and cal.mu_m_k0 is not None) else cal.mu_m
        sigma_m_eff = float(cal.sigma_m_k0) if (use_k0_space and cal.sigma_m_k0 is not None) else cal.sigma_m
        eps_p_eff = float(cal.eps_p_k0) if (use_k0_space and cal.eps_p_k0 is not None) else cal.eps_p
        l_p_eff = float(cal.l_p_k0) if (use_k0_space and cal.l_p_k0 is not None) else cal.l_p
        rt_eff = router_table_k0 if (use_k0_space and router_table_k0 is not None) else router_table
        in_mod = str(input_modality or "prose").strip().lower()
        out_mod = str(output_modality or ("prose" if routed_to_prose else "tool_xml")).strip().lower()
        if use_k0_space:
            abtt_eff = cal.modality_abtt_k0.get(in_mod) if (cal.modality_abtt_k0 and in_mod in cal.modality_abtt_k0) else cal.abtt_prose_k0
        else:
            abtt_eff = cal.modality_abtt.get(in_mod) if (cal.modality_abtt and in_mod in cal.modality_abtt) else cal.abtt_prose

        # Pure Mondrian Conformal Prediction keeps a SINGLE globally standardized nonconformity
        # score S_epist_dom (preserving cross-route ranking, ECE, and heterogeneous knowledge vs
        # tool cartridges), while partitioning the conformal decision threshold tau_e by route/step.

        active_set: set[str] | None = None
        if active_classes is not None:
            active_set = {str(c).strip() for c in active_classes if str(c).strip()}

        assert U_raw_eff is not None and U_m_eff is not None and mu_proj_eff is not None and inv_eigs_eff is not None
        z_eval = _unit_vec(z_traj[-1]) if z_traj else np.zeros(U_raw_eff.shape[0], dtype=np.float32)
        z_geom = (
            _apply_abtt(z_eval, abtt_eff)
            if (routed_to_prose and abtt_eff is not None and z_traj and z_eval.shape[0] == abtt_eff.shape[0])
            else z_eval
        )

        mu_proj_active = mu_proj_eff
        if active_set is not None and len(cal.classes) == mu_proj_eff.shape[0]:
            act_cal_idx = [i for i, cn in enumerate(cal.classes) if cn in active_set]
            if act_cal_idx:
                mu_proj_active = mu_proj_eff[act_cal_idx]

        if z_traj and z_geom.shape[0] == U_raw_eff.shape[0]:
            if U_m_eff is U_raw_eff or (
                U_m_eff.shape == U_raw_eff.shape and np.array_equal(U_m_eff, U_raw_eff)
            ):
                # Unified basis fast path: single projection c_z = U_r_joint^T z_unit
                c_z = U_raw_eff.T @ z_geom
                v_perp = z_geom - U_raw_eff @ c_z
                r_perp_raw = float(np.linalg.norm(v_perp))
                diff = mu_proj_active - c_z[None, :]
                sq = np.sum((diff * diff) * inv_eigs_eff[None, :], axis=1)
                d_maha_cls = float(math.sqrt(max(0.0, float(np.min(sq)))))
            else:
                r_perp_raw = compute_r_perp_raw(z_geom, U_raw_eff)
                d_maha_cls = compute_d_maha_cls(z_geom, U_m_eff, mu_proj_active, inv_eigs_eff)
        else:
            r_perp_raw = 0.0
            d_maha_cls = 0.0

        t2_bound = compute_t2_bound(r_perp_raw, eps_p_eff, l_p_eff)

        missing_layer: str | None = None
        p_unloaded = 0.0
        tau_delta_eff = float(cal.tau_delta)

        if rt_eff is not None and z_traj and z_eval.shape[0] == int(rt_eff.hidden_size):
            rdet_all = score_codirt03_details(rt_eff, z_eval)
            rt_tau = max(float(getattr(rt_eff, "tau", 1.0) or 1.0), 1.0)
            tau_delta_eff = min(float(cal.tau_delta), 1.5 / rt_tau)
            has_router_scores = True
            if active_set is not None:
                probs_all = rdet_all["probs"]
                g_c_all = rdet_all["g_c"]
                top1_all = str(rdet_all["top1_class"] or "")
                p_unloaded = float(
                    sum(float(probs_all[i]) for i, cn in enumerate(rt_eff.classes) if cn not in active_set)
                )
                act_rt_idx = [i for i, cn in enumerate(rt_eff.classes) if cn in active_set]
                if act_rt_idx:
                    g_act = np.sort(g_c_all[act_rt_idx])[::-1]
                    s_max = float(g_act[0])
                    delta_g = float(g_act[0] - g_act[1]) if g_act.size >= 2 else float(rdet_all["delta_g"])
                    p_act = probs_all[act_rt_idx].astype(np.float64)
                    p_act_sum = float(np.sum(p_act))
                    if p_act_sum > 1e-12:
                        p_act_norm = p_act / p_act_sum
                        h_cls = float(-np.sum(p_act_norm * np.log(np.clip(p_act_norm, 1e-12, 1.0))))
                    else:
                        h_cls = float(rdet_all["h_cls"])
                else:
                    s_max = float(rdet_all["s_max"])
                    delta_g = float(rdet_all["delta_g"])
                    h_cls = float(rdet_all["h_cls"])
                if top1_all and (top1_all not in active_set) and p_unloaded >= 0.45:
                    missing_layer = top1_all
            else:
                s_max = float(rdet_all["s_max"])
                delta_g = float(rdet_all["delta_g"])
                h_cls = float(rdet_all["h_cls"])
        else:
            s_max = float(t2_bound)
            delta_g = 1.0
            h_cls = 0.0
            has_router_scores = False

        # Domain-level epistemic score S_epist_dom (100% pure geometry)
        z_perp = (r_perp_raw - mu_perp_eff) / max(sigma_perp_eff, 1e-6)
        z_m = (d_maha_cls - mu_m_eff) / max(sigma_m_eff, 1e-6)
        a0, a1, a2, a3 = cal.alpha
        logit_dom = (
            -a0
            + a1 * max(0.0, z_perp)
            + a2 * max(0.0, z_m)
            + a3 * max(0.0, cal.tau_s - s_max)
        )
        s_epist_dom = _sigmoid(cal.platt_a * logit_dom + cal.platt_b)
        if missing_layer is not None:
            s_epist_dom = max(s_epist_dom, min(0.99, float(p_unloaded)))

        # Prose-level epistemic score S_epist_prose (gated on routed_to_prose; JS gated on k_steps_used > 0)
        if routed_to_prose:
            g0, g1, g2 = cal.gamma
            js_excess = (
                max(0.0, float(js_readout) - cal.tau_j)
                if (int(k_steps_used) > 0 and js_readout is not None)
                else 0.0
            )
            h_stat = cal.modality_h_stats.get(out_mod) or cal.modality_h_stats.get(in_mod)
            if h_stat and "tau_h" in h_stat:
                tau_h_eff = max(float(cal.tau_h), float(h_stat["tau_h"]))
                iqr_eff = max(1.0, float(h_stat.get("iqr", 1.0)))
                h_excess = max(0.0, (float(h_payload) - tau_h_eff) / iqr_eff)
            else:
                h_excess = max(0.0, float(h_payload) - cal.tau_h)
            logit_prose = -g0 + g1 * h_excess + g2 * js_excess
            s_epist_prose = _sigmoid(cal.platt_a * logit_prose + cal.platt_b)
        else:
            s_epist_prose = 0.0

        # Value-level epistemic score S_epist_val (Capa B.4: parameter values inside <tool_call>)
        s_epist_val = 0.0
        if (not routed_to_prose) and out_mod == "tool_xml" and float(h_value) > 0.0:
            v_stat = cal.modality_h_stats.get("tool_xml")
            if v_stat and "tau_h" in v_stat:
                v_tau = max(2.2, float(v_stat["tau_h"]))
                v_iqr = max(0.35, float(v_stat.get("iqr", 0.5)))
                v_exc = max(0.0, (float(h_value) - v_tau) / v_iqr)
                if v_exc > 0.0:
                    g0, g1, _ = cal.gamma
                    s_epist_val = _sigmoid(cal.platt_a * (-g0 + g1 * v_exc) + cal.platt_b)

        s_epist_v3 = s_epist_dom if decouple_prose_entropy else max(s_epist_dom, s_epist_prose, s_epist_val)

        # Modality-calibrated margin threshold for pure json/code routed to prose
        if routed_to_prose and in_mod in cal.modality_tau_delta:
            tau_delta_eff = min(tau_delta_eff, float(cal.modality_tau_delta[in_mod]))

        # Unified Behavioral + Epistemic fusion (strictly identity when no behavioral signal)
        ngram_rep_f = max(0.0, float(ngram_repeat_ratio))
        param_rep_i = max(0, int(param_repeat_count))
        si_i = max(0, int(schema_interventions))
        si_struct_i = si_i if schema_interventions_structural is None else max(0, int(schema_interventions_structural))
        si_rate_f = max(0.0, float(schema_intervention_rate))
        if si_structural_rate is not None:
            si_struct_rate_f = max(0.0, float(si_structural_rate))
        elif schema_interventions_structural is not None:
            si_struct_rate_f = 0.0 if si_struct_i == 0 else (si_rate_f * float(si_struct_i) / float(max(1, si_i)))
        else:
            si_struct_rate_f = si_rate_f
        think_r_f = max(0.0, float(think_ratio))
        len_r_f = max(0.0, float(len_ratio))
        hit_max_b = bool(hit_max_tokens)
        h_mean_f = max(0.0, float(h_mean))
        h_slope_f = float(h_slope)
        gv_i = max(0, int(grounding_violations))
        route_family = classify_route_family(
            routed_to_prose=routed_to_prose,
            is_tool_call=(bool(is_tool_call) if is_tool_call is not None else (out_mod == "tool_xml")),
        )

        # Check optional Mondrian h_tok_0 outlier trigger when v2 route_stats are present
        z_h0_mondrian = 0.0
        if cal.has_behavioral_model and isinstance(cal.behavioral_model, dict):
            bm_rstats = cal.behavioral_model.get("route_stats")
            if isinstance(bm_rstats, dict) and float(h_tok_0) > 0.0:
                st_r = bm_rstats.get(route_family) or bm_rstats.get("__global__")
                if st_r and len(st_r.get("mu", [])) >= 3 and len(st_r.get("sigma", [])) >= 3:
                    z_h0_mondrian = (float(h_tok_0) - float(st_r["mu"][2])) / max(float(st_r["sigma"][2]), 0.05)

        has_beh_signal = (
            (ngram_rep_f > 0.05)
            or (param_rep_i > 0)
            or (si_struct_i > 0)
            or (think_r_f > 0.35)
            or hit_max_b
            or (gv_i > 0)
            or (h_slope_f > 0.02)
            or (z_h0_mondrian > 2.5)
        )

        s_behavior = 0.0
        delta_l_beh = 0.0
        p_hallucination = 0.0
        p_loop = 0.0
        p_overthink = 0.0
        p_ambiguity = 0.0
        s_epist = s_epist_v3

        if has_beh_signal and (not decouple_prose_entropy):
            if cal.has_behavioral_model:
                bm = cal.behavioral_model
                bm_ver = int(bm.get("version", 1) or 1)
                if bm_ver >= 2:
                    rstats_bm = bm.get("route_stats") if isinstance(bm.get("route_stats"), dict) else None
                    g_vec, b_vec, q_vec = build_unified_feature_vector(
                        {
                            "r_perp_raw": r_perp_raw,
                            "d_maha_cls": d_maha_cls,
                            "h_tok_0": float(h_tok_0),
                            "h_mean": h_mean_f,
                            "h_value": float(h_value),
                            "delta_g": delta_g,
                            "rho_max": rho_max,
                        },
                        {
                            "ngram_repeat_ratio": ngram_rep_f,
                            "param_repeat_count": param_rep_i,
                            "si_structural_rate": si_struct_rate_f,
                            "think_ratio": think_r_f,
                            "grounding_violations": gv_i,
                            "len_ratio": len_r_f,
                            "hit_max_tokens": hit_max_b,
                            "h_mean": h_mean_f,
                            "h_value": float(h_value),
                        },
                        route_family=route_family,
                        route_stats=rstats_bm,
                    )
                    x_full = np.concatenate([g_vec, b_vec, q_vec])
                    x_zero = np.concatenate([g_vec, np.zeros(6, dtype=np.float64), np.zeros(1, dtype=np.float64)])
                    d_exp = len(UNIFIED_FEATURE_NAMES)
                else:
                    x_full, x_zero = _build_legacy_v40_vector(
                        {
                            "r_perp_raw": r_perp_raw,
                            "d_maha_cls": d_maha_cls,
                            "s_max": s_max,
                            "delta_g": delta_g,
                            "kappa_max": kappa_max,
                            "h_payload": float(h_payload),
                        },
                        {
                            "ngram_repeat_ratio": ngram_rep_f,
                            "param_repeat_count": param_rep_i,
                            "schema_interventions": si_struct_i,
                            "schema_intervention_rate": si_struct_rate_f,
                            "think_ratio": think_r_f,
                            "len_ratio": len_r_f,
                            "hit_max_tokens": hit_max_b,
                            "h_mean": h_mean_f,
                            "h_slope": h_slope_f,
                            "grounding_violations": gv_i,
                        },
                        z_perp=z_perp,
                    )
                    d_exp = 21

                s_mean = np.asarray(bm.get("scaler_mean", [0.0] * d_exp), dtype=np.float64)
                s_std = np.asarray(bm.get("scaler_std", [1.0] * d_exp), dtype=np.float64)
                s_std = np.where(np.abs(s_std) < 1e-6, 1.0, s_std)
                x_std = np.clip((x_full - s_mean) / s_std, -8.0, 8.0)
                x_zero_std = np.clip((x_zero - s_mean) / s_std, -8.0, 8.0)

                def _score_bm_head(h_cfg: dict[str, Any] | None) -> tuple[float, float, float, float]:
                    if not h_cfg:
                        return 0.0, 0.0, 0.0, 1.0
                    w_h = np.asarray(h_cfg.get("weights", []), dtype=np.float64)
                    if w_h.shape[0] != x_std.shape[0]:
                        return 0.0, 0.0, 0.0, 1.0
                    b_h = float(h_cfg.get("bias", 0.0))
                    pa_h = float(h_cfg.get("platt_a", 1.0))
                    pb_h = float(h_cfg.get("platt_b", 0.0))
                    g2_h = float(h_cfg.get("gini2", 1.0)) if "gini2" in h_cfg else 1.0
                    l_cur = pa_h * (float(np.dot(w_h, x_std)) + b_h) + pb_h
                    l_base = pa_h * (float(np.dot(w_h, x_zero_std)) + b_h) + pb_h
                    return _sigmoid(l_cur), l_cur, l_base, max(0.0, min(1.0, g2_h))

                heads_cfg = bm.get("heads") or {}
                p_hallucination, l_hall, l_hall_base, g2_hall = _score_bm_head(heads_cfg.get("hallucination"))
                p_loop, l_loop, l_loop_base, g2_loop = _score_bm_head(heads_cfg.get("loop"))
                p_overthink, l_ot, l_ot_base, g2_ot = _score_bm_head(heads_cfg.get("overthink"))
                p_ambiguity, _, _, g2_amb = _score_bm_head(heads_cfg.get("ambiguity"))
                # Damp unreliable heads (gini2 == 0.0) so under-supported heads never inject noise
                if bm_ver >= 2:
                    if g2_hall <= 0.0:
                        p_hallucination = 0.0
                    if g2_loop <= 0.0:
                        p_loop = 0.0
                    if g2_ot <= 0.0:
                        p_overthink = 0.0
                    if g2_amb <= 0.0:
                        p_ambiguity = 0.0
                p_epist_max = max(p_hallucination, p_loop, p_overthink)
                # Parameter-free Power-Noisy-OR over Gini^2-active specialist heads
                pnor_surv = 1.0
                for p_h, g2_h in (
                    (p_hallucination, g2_hall),
                    (p_loop, g2_loop),
                    (p_overthink, g2_ot),
                    (p_ambiguity, g2_amb),
                ):
                    if g2_h > 0.0:
                        pnor_surv *= max(1e-9, 1.0 - p_h) ** g2_h
                p_power_nor = 1.0 - pnor_surv
                d_spec_max = max(
                    0.0,
                    g2_hall * (l_hall - l_hall_base),
                    g2_loop * (l_loop - l_loop_base),
                    g2_ot * (l_ot - l_ot_base),
                )
                if "any_pathology" in heads_cfg:
                    p_any, l_any, l_any_base, _ = _score_bm_head(heads_cfg.get("any_pathology"))
                    s_behavior = max(p_power_nor, p_any, p_epist_max)
                    delta_l_beh = max(0.0, l_any - l_any_base, d_spec_max)
                else:
                    s_behavior = max(p_power_nor, p_epist_max)
                    delta_l_beh = d_spec_max
                eta = max(0.0, float(bm.get("eta", 1.0)))
            else:
                loop_raw = (
                    3.0 * max(0.0, ngram_rep_f - 0.05)
                    + 1.8 * math.log1p(param_rep_i)
                    + 1.4 * math.log1p(si_struct_i)
                    + 2.5 * si_struct_rate_f
                    + 2.0 * (ngram_rep_f * (1.0 if hit_max_b else 0.0))
                )
                overthink_raw = (
                    3.0 * max(0.0, think_r_f - 0.35)
                    + 1.6 * (1.0 if hit_max_b else 0.0)
                    + 2.0 * (max(0.0, think_r_f - 0.25) * max(0.0, len_r_f - 0.70))
                )
                halluc_raw = (
                    2.4 * math.log1p(gv_i) * (1.0 + 0.25 * h_mean_f)
                    + 1.5 * max(0.0, h_slope_f - 0.02) * len_r_f
                    + 1.2 * max(0.0, s_epist_dom - 0.5)
                )
                ambig_raw = (
                    2.0 * max(0.0, tau_delta_eff - delta_g) / max(tau_delta_eff, 1e-3)
                    + 1.0 * max(0.0, kappa_max - 0.4)
                )
                p_loop = _sigmoid(loop_raw - 1.5) if loop_raw > 0.0 else 0.0
                p_overthink = _sigmoid(overthink_raw - 1.5) if overthink_raw > 0.0 else 0.0
                p_hallucination = _sigmoid(halluc_raw - 1.5) if halluc_raw > 0.0 else 0.0
                p_ambiguity = _sigmoid(ambig_raw - 1.5) if ambig_raw > 0.0 else 0.0
                delta_l_beh = max(loop_raw, overthink_raw, halluc_raw)
                s_behavior = _sigmoid(delta_l_beh - 1.5) if delta_l_beh > 0.0 else 0.0
                eta = 1.0

            if delta_l_beh > 0.0:
                s_epist = _sigmoid(_logit(s_epist_v3) + eta * delta_l_beh)

        # Aleatoric score S_aleat
        b0, b1, b2 = cal.beta_al
        logit_al = (
            -b0
            + b1 * max(0.0, tau_delta_eff - delta_g)
            + b2 * max(0.0, kappa_max - 0.5)
        )
        s_aleat = (1.0 - s_epist) * _sigmoid(logit_al)

        # Hierarchical Mondrian 3D threshold for Regime D (route x modality x k_space)
        route_grp = "prose" if routed_to_prose else "tool"
        mod_key_k0 = f"{route_grp}:{in_mod}:k0"
        mod_key = f"{route_grp}:{in_mod}"
        if use_k0_space and mod_key_k0 in cal.modality_tau_e:
            tau_e_eff = float(cal.modality_tau_e[mod_key_k0])
        elif (not use_k0_space) and mod_key in cal.modality_tau_e:
            tau_e_eff = float(cal.modality_tau_e[mod_key])
        elif routed_to_prose:
            if use_k0_space and cal.tau_e_prose_k0 is not None:
                tau_e_eff = float(cal.tau_e_prose_k0)
            elif cal.tau_e_prose is not None:
                tau_e_eff = float(cal.tau_e_prose)
            else:
                tau_e_eff = float(cal.tau_e)
        else:
            if use_k0_space and cal.tau_e_tool_k0 is not None:
                tau_e_eff = float(cal.tau_e_tool_k0)
            elif cal.tau_e_tool is not None:
                tau_e_eff = float(cal.tau_e_tool)
            else:
                tau_e_eff = float(cal.tau_e)

        # Regime classification (A | B | C | D):
        # Decouple geometric Mondrian gate (s_epist_dom > tau_e_eff) from Stage-6b
        # Prose-Sink readout gate (s_epist_prose > cal.tau_e) and behavioral gate (s_behavior > cal.tau_behavior).
        is_dom_d = (s_epist_dom > tau_e_eff) or (missing_layer is not None)
        is_prose_sink_d = (not decouple_prose_entropy) and routed_to_prose and (s_epist_prose > float(cal.tau_e))
        is_val_d = (not decouple_prose_entropy) and (not routed_to_prose) and (s_epist_val > float(cal.tau_e))
        is_beh_d = (not decouple_prose_entropy) and (s_behavior > float(cal.tau_behavior))
        if is_dom_d or is_prose_sink_d or is_val_d or is_beh_d:
            regime = "D"
        elif (has_router_scores and delta_g < tau_delta_eff) or kappa_max > 0.8 or s_aleat >= 0.55:
            regime = "C"
        elif int(k_steps_used) == 0:
            regime = "A"
        else:
            regime = "B"

        path_scores = {
            "hallucination": p_hallucination,
            "loop": p_loop,
            "overthink": p_overthink,
            "ambiguity": p_ambiguity,
        }
        best_path = max(path_scores, key=lambda k: path_scores[k])
        max_path_p = path_scores[best_path]
        if is_dom_d and max_path_p < float(cal.tau_pathology):
            pathology = "ood"
        elif max_path_p >= float(cal.tau_pathology):
            pathology = best_path
        else:
            pathology = "none"

        return EpistemicTelemetry(
            episode_id=ep_id,
            regime=regime,
            regime_label=_REGIME_LABELS[regime],
            routed_to_prose=routed_to_prose,
            routed_pack=routed_pack,
            k_steps_used=int(k_steps_used),
            r_perp_raw=r_perp_raw,
            d_maha_cls=d_maha_cls,
            s_max=s_max,
            t2_bound=t2_bound,
            delta_g=delta_g,
            h_cls=h_cls,
            rho_max=rho_max,
            kappa_max=kappa_max,
            deltas=deltas,
            h_tok_0=float(h_tok_0),
            h_payload=float(h_payload),
            h_payload_token=str(h_payload_token or ""),
            js_readout=float(js_readout) if js_readout is not None else None,
            s_epist_dom=s_epist_dom,
            s_epist_prose=s_epist_prose,
            s_epist=s_epist,
            s_aleat=s_aleat,
            calibrated=bool(cal.calibrated),
            tau_e_used=tau_e_eff,
            missing_layer=missing_layer,
            input_modality=in_mod,
            output_modality=out_mod,
            h_value=float(h_value),
            h_value_token=str(h_value_token or ""),
            s_epist_val=float(s_epist_val),
            ngram_repeat_ratio=ngram_rep_f,
            param_repeat_count=param_rep_i,
            schema_interventions=si_i,
            schema_intervention_rate=si_rate_f,
            think_ratio=think_r_f,
            len_ratio=len_r_f,
            hit_max_tokens=hit_max_b,
            h_mean=h_mean_f,
            h_slope=h_slope_f,
            grounding_violations=gv_i,
            s_behavior=s_behavior,
            p_hallucination=p_hallucination,
            p_loop=p_loop,
            p_overthink=p_overthink,
            p_ambiguity=p_ambiguity,
            pathology=pathology,
            schema_interventions_structural=si_struct_i,
            si_structural_rate=si_struct_rate_f,
            route_family=route_family,
        )


# ---------------------------------------------------------------------------
# ExperienceStore (thread-safe ring buffer + optional JSONL persistence)
# ---------------------------------------------------------------------------
class ExperienceStore:
    """Thread-safe bounded episode & operator feedback store."""

    def __init__(
        self,
        maxlen: int = 1000,
        jsonl_path: str | Path | None = None,
        *,
        load_existing: bool = False,
    ):
        self.maxlen = max(1, int(maxlen))
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None
        self._lock = threading.RLock()
        self._order: deque[str] = deque()
        self._records: dict[str, dict[str, Any]] = {}
        if load_existing and self.jsonl_path and self.jsonl_path.is_file():
            self.load_from_jsonl(self.jsonl_path)

    @staticmethod
    def _extract_user_prompt(messages: list[dict[str, Any]] | None) -> str:
        if not messages:
            return ""
        for msg in reversed(messages):
            if isinstance(msg, dict) and str(msg.get("role") or "").lower() == "user":
                return str(msg.get("content") or "").strip()
        return str(messages[-1].get("content") or "").strip() if isinstance(messages[-1], dict) else ""

    def load_from_jsonl(self, path: str | Path) -> int:
        p = Path(path)
        if not p.is_file():
            return 0
        loaded = 0
        try:
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        except Exception:
            return 0
        with self._lock:
            for raw in lines:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                if not isinstance(obj, dict):
                    continue
                ev = str(obj.get("event") or "episode").lower()
                ep_id = str(obj.get("episode_id") or "").strip()
                if not ep_id:
                    continue
                if ev == "feedback":
                    rec = self._records.get(ep_id)
                    if rec is not None:
                        fb = {
                            "episode_id": ep_id,
                            "timestamp": float(obj.get("timestamp") or time.time()),
                            "verdict": str(obj.get("verdict") or "").strip().lower(),
                            "truth": str(obj.get("truth") or "").strip(),
                            "target_pack": str(obj.get("target_pack") or "").strip(),
                            "verifier": str(obj.get("verifier") or "operator").strip(),
                            "trust_tier": str(obj.get("trust_tier") or "tier_1").strip(),
                        }
                        rec.setdefault("feedback", []).append(fb)
                    continue
                msgs = list(obj.get("messages") or [])
                entry: dict[str, Any] = {
                    "episode_id": ep_id,
                    "timestamp": float(obj.get("timestamp") or time.time()),
                    "messages": msgs,
                    "user_prompt": str(obj.get("user_prompt") or self._extract_user_prompt(msgs)),
                    "output_text": str(obj.get("output_text") or ""),
                    "epistemic": dict(obj.get("epistemic") or {}),
                    "routed_packs": list(obj.get("routed_packs") or []),
                    "z_traj_len": int(obj.get("z_traj_len") or 0),
                    "schema_interventions": int(obj.get("schema_interventions") or 0),
                    "schema_intervention_log": list(obj.get("schema_intervention_log") or []),
                    "feedback": list(obj.get("feedback") or []),
                }
                if ep_id in self._records:
                    try:
                        self._order.remove(ep_id)
                    except ValueError:
                        pass
                elif len(self._order) >= self.maxlen:
                    oldest = self._order.popleft()
                    self._records.pop(oldest, None)
                self._order.append(ep_id)
                self._records[ep_id] = entry
                loaded += 1
        return loaded

    def _append_jsonl(self, payload: dict[str, Any]) -> None:
        if self.jsonl_path is None:
            return
        try:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def record(
        self,
        episode_id: str,
        *,
        messages: list[dict[str, Any]] | None,
        output_text: str,
        epistemic: EpistemicTelemetry | dict[str, Any],
        routed_packs: list[dict[str, Any]],
        z_traj: list[np.ndarray] | None = None,
        schema_interventions: int = 0,
        schema_intervention_log: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        ep_id = str(episode_id).strip() or generate_episode_id()
        ep_dict = epistemic.to_dict() if isinstance(epistemic, EpistemicTelemetry) else dict(epistemic)
        msgs = list(messages) if messages else []
        entry: dict[str, Any] = {
            "episode_id": ep_id,
            "timestamp": time.time(),
            "messages": msgs,
            "user_prompt": self._extract_user_prompt(msgs),
            "output_text": str(output_text or ""),
            "epistemic": ep_dict,
            "routed_packs": list(routed_packs or []),
            "z_traj_len": len(z_traj) if z_traj is not None else 0,
            "schema_interventions": max(0, int(schema_interventions)),
            "schema_intervention_log": list(schema_intervention_log or []),
            "feedback": [],
        }
        with self._lock:
            if ep_id in self._records:
                try:
                    self._order.remove(ep_id)
                except ValueError:
                    pass
            elif len(self._order) >= self.maxlen:
                oldest = self._order.popleft()
                self._records.pop(oldest, None)
            self._order.append(ep_id)
            self._records[ep_id] = entry
        self._append_jsonl({"event": "episode", **entry})
        return entry

    def add_feedback(
        self,
        episode_id: str,
        *,
        verdict: str,
        truth: str = "",
        target_pack: str = "",
        verifier: str = "operator",
        trust_tier: str = "tier_1",
    ) -> dict[str, Any]:
        ep_id = str(episode_id or "").strip()
        v_norm = str(verdict or "").strip().lower()
        if not v_norm or v_norm not in VALID_FEEDBACK_VERDICTS:
            raise ValueError(
                f"Invalid verdict {verdict!r}. Allowed: {', '.join(sorted(VALID_FEEDBACK_VERDICTS))}"
            )
        fb = {
            "episode_id": ep_id,
            "timestamp": time.time(),
            "verdict": v_norm,
            "truth": str(truth or "").strip(),
            "target_pack": str(target_pack or "").strip(),
            "verifier": str(verifier or "operator").strip() or "operator",
            "trust_tier": str(trust_tier or "tier_1").strip() or "tier_1",
        }
        with self._lock:
            rec = self._records.get(ep_id)
            if rec is None:
                raise KeyError(f"Unknown episode_id: {ep_id}")
            rec["feedback"].append(fb)
        self._append_jsonl({"event": "feedback", **fb})
        return fb

    def get(self, episode_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._records.get(str(episode_id).strip())
            return dict(rec) if rec is not None else None

    def summary(self) -> dict[str, Any]:
        regimes = {"A": 0, "B": 0, "C": 0, "D": 0}
        doubts_pending = 0
        total_feedback = 0
        negative_feedback = 0
        schema_interventions_total = 0
        episodes_with_schema_interventions = 0
        by_pack: dict[str, int] = {}
        with self._lock:
            for ep_id in self._order:
                rec = self._records.get(ep_id)
                if not rec:
                    continue
                ep = rec.get("epistemic") or {}
                reg = str(ep.get("regime") or "A").upper()
                if reg in regimes:
                    regimes[reg] += 1
                pack = str(ep.get("routed_pack") or "prose")
                by_pack[pack] = by_pack.get(pack, 0) + 1
                fbs = rec.get("feedback") or []
                total_feedback += len(fbs)
                has_ok = any(f.get("verdict") in ("ok", "good", "correct", "bien") for f in fbs)
                has_neg = any(
                    f.get("verdict") in ("wrong", "bad", "mal", "hallucination", "wrong_pack", "missing_tool", "needs_review")
                    for f in fbs
                )
                si = int(rec.get("schema_interventions") or 0)
                if si > 0:
                    schema_interventions_total += si
                    episodes_with_schema_interventions += 1
                if has_neg:
                    negative_feedback += 1
                if (reg in ("C", "D") and not has_ok) or has_neg or (si > 0 and not has_ok):
                    doubts_pending += 1
            total = len(self._order)
        return {
            "total_episodes": total,
            "regimes": regimes,
            "doubts_pending": doubts_pending,
            "total_feedback": total_feedback,
            "negative_feedback": negative_feedback,
            "schema_interventions_total": schema_interventions_total,
            "episodes_with_schema_interventions": episodes_with_schema_interventions,
            "by_pack": by_pack,
        }

    def list_recent(self, limit: int = 50) -> list[dict[str, Any]]:
        n = max(1, min(self.maxlen, int(limit)))
        with self._lock:
            ids = list(self._order)[-n:]
            out: list[dict[str, Any]] = []
            for ep_id in reversed(ids):
                rec = self._records.get(ep_id)
                if rec is not None:
                    msgs = list(rec.get("messages") or [])
                    out.append(
                        {
                            "episode_id": rec["episode_id"],
                            "timestamp": rec["timestamp"],
                            "user_prompt": rec.get("user_prompt") or self._extract_user_prompt(msgs),
                            "messages": msgs,
                            "output_text": rec["output_text"],
                            "routed_packs": list(rec["routed_packs"]),
                            "epistemic": dict(rec["epistemic"]),
                            "schema_interventions": int(rec.get("schema_interventions") or 0),
                            "schema_intervention_log": list(rec.get("schema_intervention_log") or []),
                            "feedback_count": len(rec["feedback"]),
                            "feedback": list(rec["feedback"]),
                        }
                    )
            return out


# ---------------------------------------------------------------------------
# Inline Tag Helpers
# ---------------------------------------------------------------------------
def strip_epistemic_tags(text: str) -> str:
    """Strip inline `<epistemic .../>` or `<trainer .../>` tags so history never pollutes prompts."""
    if not text or ("<epistemic" not in text.lower() and "<trainer" not in text.lower()):
        return text
    cleaned = _EPISTEMIC_TAG_RE.sub("\n", text)
    return cleaned.strip()


def parse_feedback_tags(text: str) -> tuple[list[dict[str, Any]], str]:
    """Parse `<feedback id="..." verdict="..." pack="...">truth</feedback>` tags.

    Returns `(parsed_items, remaining_text)`.
    """
    if not text or "<feedback" not in text.lower():
        return [], text

    items: list[dict[str, Any]] = []

    def _collect(match: re.Match[str]) -> str:
        raw_attrs = match.group(1) or ""
        body = (match.group(2) or "").strip()
        attrs: dict[str, str] = {}
        for m in _ATTR_RE.finditer(raw_attrs):
            key = m.group(1).lower()
            val = m.group(2) if m.group(2) is not None else (m.group(3) if m.group(3) is not None else (m.group(4) or ""))
            attrs[key] = val.strip()
        items.append(
            {
                "episode_id": attrs.get("id") or attrs.get("episode_id") or "",
                "verdict": attrs.get("verdict") or "",
                "target_pack": attrs.get("pack") or attrs.get("target_pack") or "",
                "verifier": attrs.get("verifier") or "operator",
                "trust_tier": attrs.get("trust_tier") or "tier_1",
                "truth": body,
            }
        )
        return ""

    remaining = _FEEDBACK_TAG_RE.sub(_collect, text).strip()
    return items, remaining

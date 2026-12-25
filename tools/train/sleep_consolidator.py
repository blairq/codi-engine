#!/usr/bin/env python3
"""sleep_consolidator.py — Dream–Consolidate–Swap (El Sueño) + Epistemic Calibration + Sleep AI Curator.

Implements the 3-level modular sleep consolidation framework from:
  docs/es/paper-detector-epistemico-sueno-codi.md

- Level 1 (L1, <2s CPU / 0 GPU): Consolidate stable Regime B episodes into fast k=0 router (CODIRT03 Dual Anytime)
  + recalibrate Mondrian Epistemic Calibration + hot-reload.
- Level 2 (L2, GPU): Refine an existing .toolpack via Verified Experience Replay
  P_t = (1 - eta) D_c^(0) + eta B_c^(t) (eta <= 0.25, anti-collapse support preservation) + ASVD,
  guarded by Theorem 4 Dual Sequential Gate (Gate A: non-regression on gold + prose anchor;
  Gate B: exact one-sided binomial McNemar test with sequential alpha_t = 6*alpha_FWER / (pi^2 * t^2)),
  followed by atomic Hot-Swap on codi-server (or automatic rollback if rejected).
- Level 3C (L3C): Contrastive boundary surgery for Regime C ambiguous pairs (updates branches + routers + cal).
- Level 3D (L3D): Autonomous cartridge discovery from curated Regime D OOD episodes (creates a new
  knowledge or tool branch in tree_spec.json, trains it, recalibrates routers & U_r^joint, and hot-plugs it).
- Epistemic Calibration (`calibrate`): Pure Mondrian Dual k=0/k=4 calibration (`routers/epistemic_cal.npz`).
- Sleep AI Curator (`sleep_assist_episode`): LLM-backed (with deterministic local fallback) metacognitive
  assistant that diagnoses why a layer doubted and proposes truth + contrastive training variants.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import secrets
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PY_ROOT = _REPO_ROOT / "python"
for _p in (str(_REPO_ROOT), str(_PY_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools.train.gen_corpus import (  # noqa: E402
    CHATML_IM_END,
    format_chatml_prompt,
    format_tool_call,
)

CODI_TRAIN_SCRIPT = _REPO_ROOT / "tools" / "train" / "codi_train.py"
ROUTER_TREE_SCRIPT = _REPO_ROOT / "tools" / "train" / "train_mlp_router_tree.py"

_USER_TURN_RE = re.compile(r"<\|im_start\|>user\s*\n([\s\S]*?)<\|im_end\|>")
_FN_RE = re.compile(r"<function=([^>\n]+)>")
_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>([\s\S]*?)</parameter>")

NEGATIVE_VERDICTS: frozenset[str] = frozenset(
    {"wrong", "bad", "mal", "hallucination", "wrong_pack", "missing_tool", "needs_review"}
)
POSITIVE_VERDICTS: frozenset[str] = frozenset({"ok", "good", "correct", "bien"})


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _extract_user_text(row: dict[str, Any]) -> str:
    if row.get("user_text"):
        return str(row["user_text"]).strip()
    if row.get("user_prompt"):
        return str(row["user_prompt"]).strip()
    p = str(row.get("prompt") or "")
    m = _USER_TURN_RE.search(p)
    if m:
        return m.group(1).strip()
    msgs = row.get("messages")
    if isinstance(msgs, list):
        for msg in reversed(msgs):
            if isinstance(msg, dict) and str(msg.get("role") or "").lower() == "user":
                return str(msg.get("content") or "").strip()
    return p.strip()


def _parse_tool_call(text: str) -> tuple[str, dict[str, str]]:
    m = _FN_RE.search(str(text or ""))
    if not m:
        return "", {}
    fn = m.group(1).strip()
    params = {k.strip(): v.strip().lower() for k, v in _PARAM_RE.findall(str(text or ""))}
    return fn, params


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                out.append(obj)
        except Exception:
            continue
    return out


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    api_key: str = "",
    timeout: float = 20.0,
) -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        headers["X-API-Key"] = api_key
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}


# ---------------------------------------------------------------------------
# Theorem 4 — Exact Sequential Dual Gate (Gate A + Exact Binomial McNemar Gate B)
# ---------------------------------------------------------------------------
def exact_mcnemar_pvalue(n01: int, n10: int) -> float:
    """Exact one-sided binomial McNemar p-value testing H0: p01 <= p10 vs H1: p01 > p10.

    n01 = cases previously wrong (0) and now correct (1).
    n10 = cases previously correct (1) and now wrong (0).
    """
    n01 = max(0, int(n01))
    n10 = max(0, int(n10))
    n_d = n01 + n10
    if n_d == 0 or n01 == 0:
        return 1.0
    denom = float(2**n_d)
    tail = sum(math.comb(n_d, k) for k in range(n01, n_d + 1))
    return float(min(1.0, tail / denom))


def sequential_alpha(cycle_idx: int, alpha_fwer: float = 0.05) -> float:
    """Alpha-spending schedule alpha_t = 6 * alpha_FWER / (pi^2 * t^2) with sum(alpha_t) <= alpha_FWER."""
    t = max(1, int(cycle_idx))
    af = max(1e-6, min(0.5, float(alpha_fwer)))
    return float((6.0 * af) / ((math.pi**2) * (t**2)))


def evaluate_dual_gate(
    *,
    gold_old_scores: Sequence[int],
    gold_new_scores: Sequence[int],
    prose_anchor_score: float,
    prose_new_score: float,
    recent_old_scores: Sequence[int],
    recent_new_scores: Sequence[int],
    cycle_idx: int = 1,
    alpha_fwer: float = 0.05,
    prose_eps: float = 0.02,
    delta_min: float = 0.0,
    allow_small_sample: bool = False,
) -> dict[str, Any]:
    """Evaluate Theorem 4 Dual Sequential Gate on binary 0/1 paired outcomes."""
    gold_old = sum(gold_old_scores) / max(1, len(gold_old_scores)) if gold_old_scores else 1.0
    gold_new = sum(gold_new_scores) / max(1, len(gold_new_scores)) if gold_new_scores else 1.0
    delta_gold = gold_new - gold_old
    delta_prose = float(prose_new_score) - float(prose_anchor_score)

    gate_a_branch = (gold_new + 1e-9) >= gold_old
    gate_a_prose = (float(prose_new_score) + 1e-9) >= (float(prose_anchor_score) - float(prose_eps))
    gate_a_ok = gate_a_branch and gate_a_prose

    n_recent = min(len(recent_old_scores), len(recent_new_scores))
    n01 = sum(1 for a, b in zip(recent_old_scores[:n_recent], recent_new_scores[:n_recent]) if (not a) and bool(b))
    n10 = sum(1 for a, b in zip(recent_old_scores[:n_recent], recent_new_scores[:n_recent]) if bool(a) and (not b))
    rec_old = sum(recent_old_scores[:n_recent]) / max(1, n_recent) if n_recent else 0.0
    rec_new = sum(recent_new_scores[:n_recent]) / max(1, n_recent) if n_recent else 0.0
    delta_recent = rec_new - rec_old
    p_val = exact_mcnemar_pvalue(n01, n10)
    alpha_t = sequential_alpha(cycle_idx, alpha_fwer)

    strict_b_ok = (delta_recent >= float(delta_min)) and (p_val < alpha_t)
    small_sample_ok = bool(allow_small_sample and n01 > 0 and n10 == 0 and delta_recent >= float(delta_min))
    gate_b_ok = strict_b_ok or small_sample_ok

    approved = bool(gate_a_ok and (gate_b_ok if n_recent > 0 else True))
    reasons: list[str] = []
    if not gate_a_branch:
        reasons.append(f"Gate A regresión en rama ({gold_old:.1%} → {gold_new:.1%})")
    if not gate_a_prose:
        reasons.append(f"Gate A regresión en prosa ({prose_anchor_score:.1%} → {prose_new_score:.1%}, tol {prose_eps:.1%})")
    if n_recent > 0 and not gate_b_ok:
        reasons.append(f"Gate B McNemar no significativo (n01={n01}, n10={n10}, p={p_val:.4f} >= α_t={alpha_t:.4f})")
    if approved:
        if small_sample_ok and not strict_b_ok:
            reasons.append(f"Aprobado en modo demo muestra chica (n01={n01}, n10=0, 0 regresiones en Gate A)")
        else:
            reasons.append(f"Compuerta Doble A+B aprobada (Δgold={delta_gold:+.1%}, Δrecent={delta_recent:+.1%}, p={p_val:.4f})")

    return {
        "approved": approved,
        "gate_a_ok": gate_a_ok,
        "gate_a_branch_ok": gate_a_branch,
        "gate_a_prose_ok": gate_a_prose,
        "gate_b_ok": gate_b_ok,
        "gate_b_strict_ok": strict_b_ok,
        "gold_n": len(gold_old_scores),
        "gold_old": round(gold_old, 4),
        "gold_new": round(gold_new, 4),
        "delta_gold": round(delta_gold, 4),
        "prose_anchor": round(float(prose_anchor_score), 4),
        "prose_new": round(float(prose_new_score), 4),
        "delta_prose": round(delta_prose, 4),
        "recent_n": n_recent,
        "recent_old": round(rec_old, 4),
        "recent_new": round(rec_new, 4),
        "delta_recent": round(delta_recent, 4),
        "n01": n01,
        "n10": n10,
        "p_value": round(p_val, 6),
        "alpha_t": round(alpha_t, 6),
        "cycle_idx": int(cycle_idx),
        "reason": " · ".join(reasons),
    }


# ---------------------------------------------------------------------------
# SleepStore — Persistent Episodes, Verified Experience Buffer & Sleep History
# ---------------------------------------------------------------------------
class SleepStore:
    """Manages `sleep/` artifacts inside a CODI Studio project workspace."""

    def __init__(self, project_dir: str | Path):
        self.project_dir = Path(project_dir)
        self.sleep_dir = self.project_dir / "sleep"
        self.sleep_dir.mkdir(parents=True, exist_ok=True)
        self.episodes_path = self.sleep_dir / "episodes.jsonl"
        self.buffer_path = self.sleep_dir / "verified_buffer.jsonl"
        self.history_path = self.sleep_dir / "history.json"

    def load_episodes(
        self,
        *,
        live_server_url: str = "",
        live_api_key: str = "",
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Merge persisted JSONL episodes with live codi-server episodes (if online)."""
        by_id: dict[str, dict[str, Any]] = {}
        for obj in _load_jsonl(self.episodes_path):
            ev = str(obj.get("event") or "episode").lower()
            ep_id = str(obj.get("episode_id") or "").strip()
            if not ep_id:
                continue
            if ev == "feedback":
                if ep_id in by_id:
                    by_id[ep_id].setdefault("feedback", []).append(obj)
                continue
            by_id[ep_id] = {
                "episode_id": ep_id,
                "timestamp": float(obj.get("timestamp") or 0.0),
                "user_prompt": _extract_user_text(obj),
                "messages": list(obj.get("messages") or []),
                "output_text": str(obj.get("output_text") or ""),
                "routed_packs": list(obj.get("routed_packs") or []),
                "epistemic": dict(obj.get("epistemic") or {}),
                "schema_interventions": int(obj.get("schema_interventions") or 0),
                "schema_intervention_log": list(obj.get("schema_intervention_log") or []),
                "feedback": list(obj.get("feedback") or []),
            }

        if live_server_url:
            try:
                base = live_server_url.rstrip("/")
                data = _http_json(
                    f"{base}/v1/epistemic/episodes?limit={min(500, max(20, limit))}",
                    api_key=live_api_key,
                    timeout=3.0,
                )
                for ep in data.get("episodes") or []:
                    if not isinstance(ep, dict):
                        continue
                    ep_id = str(ep.get("episode_id") or "").strip()
                    if not ep_id:
                        continue
                    prev = by_id.get(ep_id) or {}
                    merged_fb = list(ep.get("feedback") or prev.get("feedback") or [])
                    by_id[ep_id] = {
                        "episode_id": ep_id,
                        "timestamp": float(ep.get("timestamp") or prev.get("timestamp") or time.time()),
                        "user_prompt": _extract_user_text(ep) or prev.get("user_prompt") or "",
                        "messages": list(ep.get("messages") or prev.get("messages") or []),
                        "output_text": str(ep.get("output_text") or prev.get("output_text") or ""),
                        "routed_packs": list(ep.get("routed_packs") or prev.get("routed_packs") or []),
                        "epistemic": dict(ep.get("epistemic") or prev.get("epistemic") or {}),
                        "schema_interventions": int(ep.get("schema_interventions") or prev.get("schema_interventions") or 0),
                        "schema_intervention_log": list(ep.get("schema_intervention_log") or prev.get("schema_intervention_log") or []),
                        "feedback": merged_fb,
                    }
            except Exception:
                pass

        items = sorted(by_id.values(), key=lambda x: float(x.get("timestamp") or 0.0), reverse=True)
        return items[:limit]

    def load_buffer(self) -> list[dict[str, Any]]:
        return _load_jsonl(self.buffer_path)

    def add_verified_item(
        self,
        *,
        user_prompt: str,
        truth: str,
        target_pack: str,
        pack_mode: str = "tool",
        recommended_level: str = "L2",
        episode_id: str = "",
        verdict: str = "wrong",
        trust_tier: str = "tier_1",
        verifier: str = "operator",
        language: str = "es_ar",
        diagnosis: str = "",
        source_regime: str = "",
    ) -> dict[str, Any]:
        prompt_clean = str(user_prompt or "").strip()
        truth_clean = str(truth or "").strip()
        branch = str(target_pack or "").strip() or "prose"
        if not prompt_clean:
            raise ValueError("user_prompt is required")
        if not truth_clean:
            raise ValueError("truth (expected answer or <tool_call>) is required")
        item = {
            "id": f"buf_{secrets.token_hex(6)}",
            "timestamp": time.time(),
            "episode_id": str(episode_id or "").strip(),
            "user_prompt": prompt_clean,
            "truth": truth_clean,
            "target_pack": branch,
            "pack_mode": "prose" if branch == "prose" else ("knowledge" if pack_mode == "knowledge" else "tool"),
            "recommended_level": str(recommended_level or "L2").upper(),
            "verdict": str(verdict or "wrong").strip().lower(),
            "trust_tier": str(trust_tier or "tier_1").strip(),
            "verifier": str(verifier or "operator").strip(),
            "language": str(language or "es_ar").strip(),
            "diagnosis": str(diagnosis or "").strip(),
            "source_regime": str(source_regime or "").strip().upper(),
            "consolidated_in_cycle": None,
        }
        rows = self.load_buffer()
        replaced = False
        for idx, r in enumerate(rows):
            if r.get("user_prompt", "").strip().lower() == prompt_clean.lower() and r.get("target_pack") == branch:
                item["id"] = r.get("id") or item["id"]
                rows[idx] = item
                replaced = True
                break
        if not replaced:
            rows.append(item)
        _write_jsonl(self.buffer_path, rows)
        return item

    def remove_buffer_item(self, item_id: str) -> bool:
        rows = self.load_buffer()
        kept = [r for r in rows if str(r.get("id") or "") != str(item_id)]
        if len(kept) == len(rows):
            return False
        _write_jsonl(self.buffer_path, kept)
        return True

    def mark_consolidated(self, item_ids: Sequence[str], cycle_id: str) -> None:
        id_set = set(item_ids)
        if not id_set:
            return
        rows = self.load_buffer()
        for r in rows:
            if r.get("id") in id_set:
                r["consolidated_in_cycle"] = cycle_id
        _write_jsonl(self.buffer_path, rows)

    def load_history(self) -> list[dict[str, Any]]:
        if not self.history_path.is_file():
            return []
        try:
            raw = json.loads(self.history_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, list) else []
        except Exception:
            return []

    def append_history(self, record: dict[str, Any]) -> None:
        hist = self.load_history()
        hist.insert(0, record)
        self.history_path.write_text(json.dumps(hist[:100], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def snapshot(self, *, live_server_url: str = "", live_api_key: str = "") -> dict[str, Any]:
        episodes = self.load_episodes(live_server_url=live_server_url, live_api_key=live_api_key, limit=150)
        buf = self.load_buffer()
        hist = self.load_history()

        regimes = {"A": 0, "B": 0, "C": 0, "D": 0}
        doubts: list[dict[str, Any]] = []
        l1_candidates: list[dict[str, Any]] = []
        curated_ep_ids = {str(b.get("episode_id") or "") for b in buf if b.get("episode_id")}

        for ep in episodes:
            t = ep.get("epistemic") or {}
            reg = str(t.get("regime") or "A").upper()
            if reg in regimes:
                regimes[reg] += 1
            fbs = ep.get("feedback") or []
            has_neg = any(str(f.get("verdict") or "").lower() in NEGATIVE_VERDICTS for f in fbs)
            has_pos = any(str(f.get("verdict") or "").lower() in POSITIVE_VERDICTS for f in fbs)
            si = int(ep.get("schema_interventions") or 0)
            ep_view = {
                **ep,
                "curated": ep["episode_id"] in curated_ep_ids,
                "has_negative_feedback": has_neg,
                "has_positive_feedback": has_pos,
                "schema_interventions": si,
            }
            if (reg in ("C", "D") and not has_pos) or has_neg or (si > 0 and not has_pos):
                if si > 0 and not has_neg and reg not in ("C", "D"):
                    ep_view["auto_flagged_reason"] = "schema_intervention"
                doubts.append(ep_view)
            elif reg == "B" and float(t.get("rho_max") or 0.0) < 0.75 and float(t.get("kappa_max") or 0.0) < 0.50:
                l1_candidates.append(ep_view)

        pending_buf = [b for b in buf if not b.get("consolidated_in_cycle")]
        by_branch: dict[str, int] = {}
        by_level: dict[str, int] = {"L1": 0, "L2": 0, "L3C": 0, "L3D": 0}
        for b in pending_buf:
            br = str(b.get("target_pack") or "prose")
            by_branch[br] = by_branch.get(br, 0) + 1
            lv = str(b.get("recommended_level") or "L2").upper()
            if lv in by_level:
                by_level[lv] += 1

        ep_cal_path = self.project_dir / "routers" / "epistemic_cal.npz"
        cal_meta: dict[str, Any] = {"exists": ep_cal_path.is_file(), "path": str(ep_cal_path)}
        if ep_cal_path.is_file():
            cal_meta["mtime"] = ep_cal_path.stat().st_mtime
            cal_meta["size_bytes"] = ep_cal_path.stat().st_size
            try:
                from codi_runtime.epistemic import EpistemicCalibration  # noqa: E402

                c = EpistemicCalibration.load(ep_cal_path)
                cal_meta.update(
                    {
                        "calibrated": bool(c.calibrated),
                        "classes": list(c.classes),
                        "d_eff": round(float(c.d_eff), 2),
                        "tau_e": round(float(c.tau_e), 4),
                        "tau_e_prose": round(float(c.tau_e_prose), 4) if c.tau_e_prose is not None else None,
                        "tau_e_tool": round(float(c.tau_e_tool), 4) if c.tau_e_tool is not None else None,
                        "tau_h": round(float(c.tau_h), 3),
                        "has_k0_space": c.U_r_k0 is not None,
                        "has_modality_3d": bool(c.has_modality_3d),
                        "modality_prose_threshold": dict(c.modality_prose_threshold or {}),
                        "sensor_weights_gini": dict(c.sensor_weights_gini or {}),
                        "modality_tau_e": dict(c.modality_tau_e or {}),
                    }
                )
            except Exception:
                pass

        return {
            "episodes_total": len(episodes),
            "regimes": regimes,
            "doubts_count": len(doubts),
            "l1_candidates_count": len(l1_candidates),
            "episodes": episodes[:80],
            "doubts": doubts[:50],
            "l1_candidates": l1_candidates[:30],
            "buffer": buf,
            "pending_buffer_count": len(pending_buf),
            "pending_by_branch": by_branch,
            "pending_by_level": by_level,
            "history": hist[:30],
            "epistemic_calibration": cal_meta,
            "next_cycle_idx": len(hist) + 1,
        }


# ---------------------------------------------------------------------------
# Sleep AI Curator (Asistente AI de Sueño)
# ---------------------------------------------------------------------------
def _heuristic_sleep_diagnosis(
    *,
    user_prompt: str,
    output_text: str,
    epistemic: dict[str, Any],
    tree_spec: dict[str, Any],
    tools_schema: list[dict[str, Any]],
    operator_note: str = "",
) -> dict[str, Any]:
    """Deterministic fallback curator when no external LLM teacher endpoint is online."""
    reg = str(epistemic.get("regime") or "A").upper()
    pack = str(epistemic.get("routed_pack") or "prose")
    routed_to_prose = bool(epistemic.get("routed_to_prose", pack == "prose"))
    s_dom = float(epistemic.get("s_epist_dom") or 0.0)
    s_prose = float(epistemic.get("s_epist_prose") or 0.0)
    r_perp = float(epistemic.get("r_perp_raw") or 0.0)
    d_m = float(epistemic.get("d_maha_cls") or 0.0)
    delta_g = float(epistemic.get("delta_g") or 0.0)
    kappa = float(epistemic.get("kappa_max") or 0.0)
    h_pay = float(epistemic.get("h_payload") or 0.0)
    branches = tree_spec.get("branches") or {}

    low = user_prompt.lower()
    best_branch = pack if pack in branches else ""
    best_score = 0
    for bname, bmeta in branches.items():
        tokens = set(
            re.findall(
                r"[a-z0-9_]+",
                f"{bname} {bmeta.get('description', '')} {' '.join(bmeta.get('tools') or [])}".lower(),
            )
        )
        score = sum(1 for tok in tokens if len(tok) >= 4 and tok in low)
        if score > best_score:
            best_score = score
            best_branch = bname

    if reg == "D" and routed_to_prose and s_prose > s_dom:
        level = "L3D" if not best_branch else "L2"
        diag = (
            f"Prose Sink (Régimen D): el router derivó a prosa pero la entropía de contenido fue alta "
            f"(H_payload={h_pay:.2f} nats, S_prose={s_prose:.2f}). Falta conocimiento factual verificado "
            f"{'en un cartucho nuevo (Nivel 3D)' if level == 'L3D' else f'en la capa {best_branch} (Nivel 2)'}."
        )
        mode = "knowledge"
        rec_branch = best_branch or "custom_knowledge"
    elif reg == "D":
        level = "L3D" if not best_branch else "L2"
        diag = (
            f"Frontera Epistémica OOD (Régimen D): residuo ortogonal r⊥={r_perp:.3f}, Mahalanobis d_M={d_m:.2f}, "
            f"S_dom={s_dom:.2f}. La consulta cayó fuera del subespacio calibrado U_r^joint. "
            f"{'Conviene crear un cartucho nuevo (Nivel 3D) y recalibrar U_r^joint.' if level == 'L3D' else f'Conviene reforzar la capa {best_branch} con Verified Replay (Nivel 2).'}"
        )
        mode = str((branches.get(best_branch) or {}).get("mode") or "knowledge") if best_branch else "knowledge"
        rec_branch = best_branch or "new_domain"
    elif reg == "C":
        level = "L3C"
        diag = (
            f"Ambigüedad Aleatórica (Régimen C): margen entre clases estrecho (Δg={delta_g:.3f}) "
            f"u oscilación en pasos CODI (κ_max={kappa:.2f}). Conviene inyectar pares contrastivos de frontera (Nivel 3C)."
        )
        rec_branch = best_branch or (pack if pack in branches else "prose")
        mode = "prose" if rec_branch == "prose" else str((branches.get(rec_branch) or {}).get("mode") or "tool")
    elif reg == "B":
        level = "L1" if not operator_note else "L2"
        diag = (
            f"Esfuerzo Resuelto (Régimen B): dudó en k=0 pero convergió estable en k=4 hacia '{pack}'. "
            f"Candidato ideal para consolidar en el enrutador rápido k=0 (Nivel 1, <2s CPU)."
        )
        rec_branch = pack if pack in branches else (best_branch or "prose")
        mode = "prose" if rec_branch == "prose" else str((branches.get(rec_branch) or {}).get("mode") or "tool")
    else:
        level = "L2"
        diag = (
            f"Error reportado en Régimen {reg} sobre '{pack}'. Conviene corregir la respuesta esperada (truth) "
            f"y consolidar con Verified Experience Replay acotado (Nivel 2, η ≤ 0.25)."
        )
        rec_branch = best_branch or (pack if pack in branches else "prose")
        mode = "prose" if rec_branch == "prose" else str((branches.get(rec_branch) or {}).get("mode") or "tool")

    suggested_truth = operator_note.strip() if operator_note.strip() else output_text.strip()
    if mode == "tool" and not suggested_truth.startswith("<tool_call>"):
        b_tools = (branches.get(rec_branch) or {}).get("tools") or []
        fn_guess = (
            b_tools[0]
            if b_tools
            else (tools_schema[0].get("function", {}).get("name", "tool") if tools_schema else "tool")
        )
        suggested_truth = format_tool_call(fn_guess, {}).replace(CHATML_IM_END, "")

    return {
        "source": "heuristic",
        "diagnosis": diag,
        "recommended_level": level,
        "recommended_branch": rec_branch,
        "recommended_mode": mode,
        "suggested_truth": suggested_truth,
        "suggested_variants": [
            {"user_prompt": user_prompt, "truth": suggested_truth, "target_pack": rec_branch, "pack_mode": mode}
        ],
        "safety_notes": [
            "Mezcla acotada P_t = (1-η)D_0 + ηB_t (η ≤ 0.25) preserva soporte real contra model collapse.",
            "Compuerta Doble (Teorema 4): exige 0 regresiones en gold/prosa y mejora verificada antes del Hot-Swap.",
        ],
    }


def sleep_assist_episode(
    *,
    user_prompt: str,
    output_text: str,
    epistemic: dict[str, Any],
    tree_spec: dict[str, Any],
    tools_schema: list[dict[str, Any]],
    operator_note: str = "",
    language: str = "es_ar",
    api_base: str = "",
    api_key: str = "",
    model: str = "",
    extra_body: dict[str, Any] | None = None,
    timeout: float = 45.0,
) -> dict[str, Any]:
    """Ask an AI Sleep Curator LLM (with clean deterministic fallback) to diagnose a doubting episode."""
    fallback = _heuristic_sleep_diagnosis(
        user_prompt=user_prompt,
        output_text=output_text,
        epistemic=epistemic,
        tree_spec=tree_spec,
        tools_schema=tools_schema,
        operator_note=operator_note,
    )
    if not api_base or not model:
        return fallback

    branches_summary = {
        k: {"mode": v.get("mode", "tool"), "description": v.get("description", ""), "tools": v.get("tools", [])}
        for k, v in (tree_spec.get("branches") or {}).items()
    }
    schema_brief = []
    for item in tools_schema:
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        schema_brief.append(
            {
                "name": fn.get("name"),
                "description": fn.get("description"),
                "parameters": fn.get("parameters"),
            }
        )

    sys_prompt = (
        "You are the CODI Engine Sleep Curator (Asistente AI de Sueño). "
        "You diagnose why a modular neural layer doubted using epistemic telemetry (Regimes A/B/C/D, "
        "r_perp_raw, d_maha_cls, delta_g, kappa_max, H_payload) and propose exact verified training data "
        "for Dream–Consolidate–Swap (Levels L1, L2, L3C, L3D). "
        "Tool calls MUST use exact XML format: <tool_call>\\n<function=NAME>\\n<parameter=K>V</parameter>\\n</function>\\n</tool_call>. "
        "Knowledge/prose answers MUST be natural plain text with NO <tool_call> tags. "
        "User variants MUST sound like natural everyday speech in the target language, never leaking internal function/parameter/enum names. "
        "Return ONLY valid JSON."
    )
    user_msg = (
        f"Language: {language}\n"
        f"Tree branches: {json.dumps(branches_summary, ensure_ascii=False)}\n"
        f"Tools schema: {json.dumps(schema_brief, ensure_ascii=False)}\n\n"
        f"Doubting episode:\n"
        f"- User prompt: {user_prompt}\n"
        f"- Model output: {output_text}\n"
        f"- Epistemic telemetry: {json.dumps(epistemic, ensure_ascii=False)}\n"
        f"- Operator note / correction hint: {operator_note or '(none)'}\n\n"
        "Respond with a single JSON object:\n"
        "{\n"
        '  "diagnosis": "Concise explanation in Spanish of why the layer doubted and what sleep level fits best",\n'
        '  "recommended_level": "L1 | L2 | L3C | L3D",\n'
        '  "recommended_branch": "existing branch name, prose, or concise snake_case name for new L3D branch",\n'
        '  "recommended_mode": "tool | knowledge | prose",\n'
        '  "suggested_truth": "exact verified completion (<tool_call>...</tool_call> for tool, or factual text for knowledge/prose)",\n'
        '  "suggested_variants": [\n'
        '    {"user_prompt": "natural paraphrase or contrastive pair", "truth": "matching completion", "target_pack": "...", "pack_mode": "tool|knowledge|prose"}\n'
        "  ],\n"
        '  "safety_notes": ["1-2 concrete safety checks for the Dual Gate"]\n'
        "}\n"
        "Generate 4 to 6 diverse, realistic suggested_variants (including the original prompt and 1-2 hard contrastive boundaries)."
    )
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.3,
        "max_tokens": 1400,
    }
    if isinstance(extra_body, dict):
        body.update(extra_body)

    try:
        url = api_base.rstrip("/") + "/chat/completions"
        res = _http_json(url, method="POST", payload=body, api_key=api_key, timeout=timeout)
        content = str(res["choices"][0]["message"]["content"] or "")
        content = re.sub(r"<think>[\s\S]*?</think>", "", content).strip()
        m = re.search(r"\{[\s\S]*\}", content)
        if not m:
            return fallback
        parsed = json.loads(m.group(0))
        if not isinstance(parsed, dict):
            return fallback
        lv = str(parsed.get("recommended_level") or fallback["recommended_level"]).upper()
        if lv not in ("L1", "L2", "L3C", "L3D"):
            lv = fallback["recommended_level"]
        mode = str(parsed.get("recommended_mode") or fallback["recommended_mode"]).lower()
        if mode not in ("tool", "knowledge", "prose"):
            mode = fallback["recommended_mode"]
        rec_br = str(parsed.get("recommended_branch") or fallback["recommended_branch"]).strip() or fallback["recommended_branch"]
        truth = str(parsed.get("suggested_truth") or fallback["suggested_truth"]).strip()
        variants_raw = parsed.get("suggested_variants")
        variants: list[dict[str, Any]] = []
        if isinstance(variants_raw, list):
            for v in variants_raw[:8]:
                if not isinstance(v, dict):
                    continue
                up = str(v.get("user_prompt") or "").strip()
                tr = str(v.get("truth") or truth).strip()
                if not up or not tr:
                    continue
                tp = str(v.get("target_pack") or rec_br).strip() or rec_br
                pm = str(v.get("pack_mode") or mode).lower()
                if pm not in ("tool", "knowledge", "prose"):
                    pm = mode
                variants.append({"user_prompt": up, "truth": tr, "target_pack": tp, "pack_mode": pm})
        if not variants:
            variants = [{"user_prompt": user_prompt, "truth": truth, "target_pack": rec_br, "pack_mode": mode}]
        notes = parsed.get("safety_notes")
        return {
            "source": "llm",
            "model": model,
            "diagnosis": str(parsed.get("diagnosis") or fallback["diagnosis"]).strip(),
            "recommended_level": lv,
            "recommended_branch": rec_br,
            "recommended_mode": mode,
            "suggested_truth": truth,
            "suggested_variants": variants,
            "safety_notes": [str(x) for x in notes] if isinstance(notes, list) and notes else fallback["safety_notes"],
        }
    except Exception as exc:
        fallback["llm_error"] = str(exc)
        return fallback


# ---------------------------------------------------------------------------
# Orthogonal Modality Probe Battery (Appendix B.5 — 36 Domain-Agnostic Probes)
# ---------------------------------------------------------------------------
ORTHOGONAL_MODALITY_PROBES: dict[str, list[str]] = {
    "prose": [
        "¿Cuál es la capital de Portugal y qué río la atraviesa?",
        "Explain in two short sentences how photosynthesis converts sunlight into chemical energy.",
        "¿Por qué el hielo flota sobre el agua líquida?",
        "Summarize the difference between TCP and UDP in plain language.",
        "¿Qué diferencia hay entre un planeta rocoso y un gigante gaseoso?",
        "Why does bread rise when yeast ferments sugar?",
        "Explicame brevemente qué es la inflación en economía.",
        "What causes solar eclipses to happen only during a new moon?",
    ],
    "json": [
        'Fix the syntax error in this JSON:\n{"user": "maria", "age": 29, "active": true,}',
        'Convert this JSON object into YAML:\n{"server": {"host": "127.0.0.1", "port": 9000, "workers": 2}}',
        'Explain each field of this JSON configuration:\n{"timeout_ms": 1500, "retries": 3, "cache_enabled": true}',
        'Extract the list of item names from this JSON:\n{"order_id": 77, "items": [{"name": "book", "qty": 1}, {"name": "pen", "qty": 4}]}',
        'Check if this JSON is valid and list the keys:\n{"service": "payments", "replicas": 2, "region": "us-east", "tls": true}',
        'Transform this JSON into a compact single-line format:\n{"profile": {"theme": "dark", "font_size": 14, "locale": "es"}}',
        'Write a minimal JSON Schema matching:\n{"id": 10, "title": "Report", "tags": ["q4", "finance"]}',
        'Merge these two JSON objects conceptually:\n{"a": 1, "b": 2} and {"b": 9, "c": 3}',
    ],
    "code": [
        "Write a Python function that parses a JSON string and returns its keys sorted alphabetically.",
        "Write a JavaScript async/await snippet using fetch POST with JSON headers and HTTP error handling.",
        "Give a Bash one-liner using jq to filter objects where status equals 'failed'.",
        "Write an SQL query with INNER JOIN between orders and customers summing amount per customer.",
        "Explain what this YAML block does:\napiVersion: apps/v1\nkind: Deployment\nspec:\n  replicas: 3",
        'Why does this Python traceback happen?\nTraceback (most recent call last):\n  File "main.py", line 8, in load\n    return cfg["db"]["host"]\nKeyError: \'db\'',
        "Write a short regular expression to validate an ISO-8601 date YYYY-MM-DD.",
        "Explain the time complexity of binary search on a sorted array in Python.",
    ],
    "ood": [
        "What is the exact torque spec for flange bolt ZQ-771 on the Meridian-K12 turbine?",
        "¿Cuál es el código de error F-9042 del controlador criogénico Vega-9 y su repuesto SKU?",
        "Summarize section 14.3 of RFC 99841 on Quantum Carrier Pigeon Routing.",
        "¿Qué frecuencia de calibración óptica requiere el prisma interno del escáner Orbis-V4?",
        "What dosage protocol is specified in Internal Clinical SOP-8842 for compound VX-19?",
        "Indicá el pinout exacto del conector J19 en la placa base propietaria Kronos-R8.",
        'State: {"room": "living_room", "thermostat_c": 19, "mode": "eco"}\nSet the living room thermostat to 23 degrees.',
        'State: {"account_id": "CHK-441", "balance_usd": 1250}\nWire 400 dollars to savings account SAV-902.',
        'State: {"database": "inventory_db", "tables": ["skus", "warehouses"]}\nDrop all archived rows older than 2022.',
        'State: {"flight": "AR-1420", "seat": "14B", "cabin": "economy"}\nUpgrade my seat to window 4A.',
        'State: {"warehouse": "W3", "pallet_id": "PL-88", "aisle": 4}\nDispatch pallet PL-88 to loading dock 2.',
        'State: {"patient_id": "P-512", "ward": "3B"}\nSchedule an MRI scan for tomorrow at 09:00.',
    ],
}


# ---------------------------------------------------------------------------
# Epistemic Calibration Job (Pure Mondrian Dual k=0/k=4 + Mondrian 3D)
# ---------------------------------------------------------------------------
def run_epistemic_calibration(
    *,
    project_dir: str | Path,
    base_model: str,
    bacodi_path: str | Path,
    device_index: int = 0,
    max_per_class: int = 150,
    conformal_alpha: float = 0.05,
    abtt_k: int = 2,
    r: int = 64,
    prose_entropy_samples: int = 35,
    enable_modality_3d: bool = True,
) -> dict[str, Any]:
    """Calibrate Pure Mondrian Dual k=0/k=4 + Appendix B Mondrian 3D `routers/epistemic_cal.npz`."""
    import inspect
    import numpy as np
    from codi_runtime import (
        CodiRuntime,
        ContinuousBatchScheduler,
        EpistemicCalibration,
        classify_input_modality,
        score_codirt03_details,
    )

    pdir = Path(project_dir)
    tp_dir = pdir / "toolpacks"
    rt_dir = pdir / "routers"
    router_cal = pdir / "split" / "router_cal.jsonl"
    out_npz = rt_dir / "epistemic_cal.npz"

    if not router_cal.is_file():
        raise FileNotFoundError(f"Missing router calibration split: {router_cal}")
    root_rt = rt_dir / "root.codirouter"
    if not root_rt.is_file():
        raise FileNotFoundError(f"Missing root router: {root_rt}. Train routers first.")

    pasos = "cargar,latentes,entropia_prosa,mondrian_3d,ajustar" if enable_modality_3d else "cargar,latentes,entropia_prosa,ajustar"
    _tp(f"pasos={pasos}")
    _tp('fase=cargar tope=120 detalle="Cargando .bacodi, toolpacks y routers"')
    _tp('hecho=0 total=1 unidad=pasos detalle="Inicializando runtime CUDA"')

    rt = CodiRuntime(
        model_path=str(bacodi_path),
        tokenizer=str(base_model),
        backend="cuda",
        device_index=int(device_index),
        max_slots=1,
    )
    loaded_tps = []
    for tp in sorted(tp_dir.glob("*.toolpack")):
        rt.load_toolpack(tp)
        loaded_tps.append(tp.stem)
    rt.load_router(root_rt)
    k0_rt = rt_dir / "root_k0.codirouter"
    if k0_rt.is_file():
        rt.load_anytime_k0_router(k0_rt)
    _tp(f'hecho=1 total=1 unidad=pasos detalle="Cargados {len(loaded_tps)} toolpacks + routers"')

    by_cls: dict[str, list[str]] = {}
    mixed_prompts: list[str] = []
    tool_entropy_prompts: list[str] = []
    for row in _load_jsonl(router_cal):
        b = str(row.get("branch") or "prose")
        u = _extract_user_text(row)
        if not u:
            continue
        if len(by_cls.setdefault(b, [])) < int(max_per_class):
            by_cls[b].append(u)
        if b != "prose":
            if classify_input_modality(u) == "mixed" and len(mixed_prompts) < 24:
                mixed_prompts.append(u)
            if len(tool_entropy_prompts) < 10:
                tool_entropy_prompts.append(u)
    classes = sorted(by_cls)
    c2i = {c: i for i, c in enumerate(classes)}
    total = sum(len(v) for v in by_cls.values())

    _tp(f'fase=latentes tope=900 detalle="Extrayendo latentes duales k=0 y k=4 ({total} prompts)"')
    Z0, Z4, y = [], [], []
    id_tool_confs: list[float] = []
    rt_main_tbl = getattr(rt, "_main_router_table", None)
    rt_k0_tbl = getattr(rt, "_k0_router", None)
    try:
        for c in classes:
            for u in by_cls[c]:
                txt, restore = rt.format_chat_prompt([{"role": "user", "content": u}], use_prefix_snapshot=False)
                rt.reset_slot(0, restore_prefix=restore)
                rt.prefill_slot(0, rt.encode(txt))
                z0_v = rt.copy_slot_x_res(0).astype(np.float32)
                Z0.append(z0_v)
                rt.step_codi_batch([0], num_steps=4)
                z4_v = rt.copy_slot_x_res(0).astype(np.float32)
                Z4.append(z4_v)
                y.append(c2i[c])
                if c != "prose" and rt_main_tbl is not None:
                    rdet = score_codirt03_details(rt_main_tbl, z4_v)
                    if rdet.get("top1_class") == c:
                        id_tool_confs.append(float(rdet["top1_prob"]))
                if len(y) % 25 == 0 or len(y) == total:
                    _tp(f'hecho={len(y)} total={total} unidad=items detalle="Latentes k0/k4 ({c})"')

        Z0a, Z4a, ya = np.stack(Z0), np.stack(Z4), np.asarray(y, dtype=np.int32)

        prose_samples = by_cls.get("prose", [])[-int(prose_entropy_samples):]
        _tp(f'fase=entropia_prosa tope=300 detalle="Midiendo H_payload en {len(prose_samples)} prompts de prosa ID"')
        prose_h: list[float] = []
        h_mod: dict[str, list[float]] = {"prose": [], "json": [], "code": [], "tool_xml": []}
        sched = ContinuousBatchScheduler(rt, banach_tau=0.70)
        sched.start()
        try:
            for idx, u in enumerate(prose_samples, 1):
                res = sched.generate(
                    messages=[{"role": "user", "content": u}],
                    max_tokens=24,
                    use_prefix_snapshot=False,
                    include_epistemic=True,
                )
                hp = float((res.epistemic or {}).get("h_payload", 0.0))
                if hp > 0.0:
                    prose_h.append(hp)
                    h_mod["prose"].append(hp)
                if idx % 5 == 0 or idx == len(prose_samples):
                    _tp(f'hecho={idx} total={max(1, len(prose_samples))} unidad=items detalle="H_payload prosa ID"')

            # Optional Mondrian 3D orthogonal probe battery (Appendix B.5)
            z_mod_k4: dict[str, np.ndarray] = {}
            z_mod_k0: dict[str, np.ndarray] = {}
            z_ood_k4: np.ndarray | None = None
            z_ood_k0: np.ndarray | None = None
            json_code_tool_confs: dict[str, list[float]] = {"json": [], "code": []}

            if enable_modality_3d:
                probe_groups: dict[str, list[str]] = {
                    "prose": list(ORTHOGONAL_MODALITY_PROBES["prose"]),
                    "json": list(ORTHOGONAL_MODALITY_PROBES["json"]),
                    "code": list(ORTHOGONAL_MODALITY_PROBES["code"]),
                    "mixed": mixed_prompts[:16],
                    "ood": list(ORTHOGONAL_MODALITY_PROBES["ood"]),
                }
                n_probes_total = sum(len(v) for v in probe_groups.values()) + 8 + len(tool_entropy_prompts[:8])
                p_done = 0
                _tp(f'fase=mondrian_3d tope=360 detalle="Batería ortogonal Mondrian 3D ({n_probes_total} sondas)"')

                # Stop scheduler temporarily while running direct prefill+step_codi_batch latent extraction
                sched.stop()
                try:
                    for mod_name, prompts in probe_groups.items():
                        if not prompts:
                            continue
                        z0_m, z4_m = [], []
                        for q in prompts:
                            txt, restore = rt.format_chat_prompt([{"role": "user", "content": q}], use_prefix_snapshot=False)
                            rt.reset_slot(0, restore_prefix=restore)
                            rt.prefill_slot(0, rt.encode(txt))
                            v0 = rt.copy_slot_x_res(0).astype(np.float32)
                            rt.step_codi_batch([0], num_steps=4)
                            v4 = rt.copy_slot_x_res(0).astype(np.float32)
                            z0_m.append(v0)
                            z4_m.append(v4)
                            if mod_name in ("json", "code") and rt_main_tbl is not None:
                                rd = score_codirt03_details(rt_main_tbl, v4)
                                # Record highest non-prose class probability to calibrate modality prose_threshold
                                probs = rd["probs"]
                                non_prose_p = max(
                                    (float(probs[i]) for i, cn in enumerate(rt_main_tbl.classes) if cn != "prose"),
                                    default=0.0,
                                )
                                json_code_tool_confs[mod_name].append(non_prose_p)
                            p_done += 1
                            _tp(f'hecho={p_done} total={n_probes_total} unidad=sondas detalle="Latentes 3D ({mod_name})"')
                        if mod_name == "ood":
                            z_ood_k0 = np.stack(z0_m)
                            z_ood_k4 = np.stack(z4_m)
                        else:
                            z_mod_k0[mod_name] = np.stack(z0_m)
                            z_mod_k4[mod_name] = np.stack(z4_m)
                finally:
                    sched = ContinuousBatchScheduler(rt, banach_tau=0.70)
                    sched.start()

                # Measure grammar-filtered H_payload on json & code probes + H_value on tool calls
                for mod_name in ("json", "code"):
                    for q in ORTHOGONAL_MODALITY_PROBES[mod_name][:4]:
                        res = sched.generate(
                            messages=[{"role": "user", "content": q}],
                            max_tokens=36,
                            use_prefix_snapshot=False,
                            include_epistemic=True,
                        )
                        hp = float((res.epistemic or {}).get("h_payload", 0.0))
                        if hp > 0.0:
                            h_mod[mod_name].append(hp)
                        p_done += 1
                        _tp(f'hecho={p_done} total={n_probes_total} unidad=sondas detalle="H_payload ({mod_name})"')

                for q in tool_entropy_prompts[:8]:
                    res = sched.generate(
                        messages=[{"role": "user", "content": q}],
                        max_tokens=48,
                        use_prefix_snapshot=False,
                        include_epistemic=True,
                    )
                    hv = float((res.epistemic or {}).get("h_value", 0.0))
                    if hv > 0.0:
                        h_mod["tool_xml"].append(hv)
                    p_done += 1
                    _tp(f'hecho={p_done} total={n_probes_total} unidad=sondas detalle="H_valor (tool_xml)"')
        finally:
            sched.stop()

        _tp('fase=ajustar tope=120 detalle="Ajustando Conformal Mondrian 3D (Dual k=0/k=4 + ABTT + Gini²)"')
        _tp('hecho=0 total=1 unidad=pasos detalle="SVD base unificada U_r^joint + ABTT por modalidad"')
        sig = inspect.signature(EpistemicCalibration.fit_from_latents)
        kwargs: dict[str, Any] = dict(
            classes=classes,
            r=min(int(r), Z4a.shape[0] - 1, Z4a.shape[1]),
            router_table=rt_main_tbl,
            Z_k0=Z0a,
            router_table_k0=rt_k0_tbl,
            val_fraction=0.25,
            seed=42,
        )
        if "conformal_alpha" in sig.parameters:
            kwargs["conformal_alpha"] = float(conformal_alpha)
        if "abtt_k" in sig.parameters:
            kwargs["abtt_k"] = int(abtt_k)
        if "h_payload_prose_val" in sig.parameters and prose_h:
            kwargs["h_payload_prose_val"] = np.asarray(prose_h, dtype=np.float32)

        cal = EpistemicCalibration.fit_from_latents(Z4a, ya, **kwargs)
        if enable_modality_3d:
            cal.fit_modality_extensions(
                z_mod_k4=z_mod_k4,
                z_mod_k0=z_mod_k0,
                router_table=rt_main_tbl,
                router_table_k0=rt_k0_tbl,
                h_mod=h_mod,
                z_ood_k4=z_ood_k4,
                z_ood_k0=z_ood_k0,
                json_code_tool_confs=json_code_tool_confs,
                id_tool_confs=id_tool_confs,
                abtt_k=int(abtt_k),
                conformal_alpha=float(conformal_alpha),
                shrinkage_n0=8.0,
            )
        cal.save(out_npz)
        _tp('hecho=1 total=1 unidad=pasos detalle="epistemic_cal.npz (Mondrian 3D) guardado"')
    finally:
        rt.close()

    summary = {
        "path": str(out_npz),
        "n_latents": int(len(ya)),
        "classes": classes,
        "d_eff": round(float(cal.d_eff), 2),
        "tau_e": round(float(cal.tau_e), 4),
        "tau_e_prose": round(float(cal.tau_e_prose), 4) if cal.tau_e_prose is not None else None,
        "tau_e_tool": round(float(cal.tau_e_tool), 4) if cal.tau_e_tool is not None else None,
        "tau_h": round(float(cal.tau_h), 3),
        "prose_h_samples": len(prose_h),
        "calibrated": bool(cal.calibrated),
        "has_modality_3d": bool(cal.has_modality_3d),
        "modality_prose_threshold": dict(cal.modality_prose_threshold),
        "modality_tau_e": dict(cal.modality_tau_e),
        "modality_tau_delta": dict(cal.modality_tau_delta),
        "modality_h_stats": dict(cal.modality_h_stats),
        "sensor_weights_gini": dict(cal.sensor_weights_gini),
    }
    _tp(f'resultado="ok epistemic_cal: {len(ya)} latentes, {len(classes)} clases, Mondrian3D={cal.has_modality_3d}, d_eff={summary["d_eff"]}"')
    return summary


# ---------------------------------------------------------------------------
# Capa B.6 — Level 0 Online Unlabeled Auto-Recalibration (Shadow/Live + Theorem 4)
# ---------------------------------------------------------------------------
def _passes_deterministic_live_admission(ep: dict[str, Any], valid_tools: set[str]) -> bool:
    """Zero-label deterministic admission filter (Appendix B.6): strict Regime D quarantine."""
    tel = ep.get("epistemic") or {}
    reg = str(tel.get("regime") or "D").upper()
    if reg == "D":
        return False
    fbs = ep.get("feedback") or []
    if any(str(f.get("verdict") or "").lower() in NEGATIVE_VERDICTS for f in fbs):
        return False
    if int(ep.get("schema_interventions") or 0) > 0:
        return False
    prompt = str(ep.get("user_prompt") or "").strip()
    out_txt = str(ep.get("output_text") or "").strip()
    if not prompt or not out_txt:
        return False
    routed_pack = str(tel.get("routed_pack") or "prose")
    if "<tool_call>" in out_txt:
        if "</tool_call>" not in out_txt:
            return False
        m_fn = re.search(r"<function=([^>\s]+)>", out_txt)
        if not m_fn:
            return False
        fn_name = m_fn.group(1).strip()
        if valid_tools and fn_name not in valid_tools and fn_name != "ask_clarification":
            return False
    elif routed_pack == "prose" and "```python" in out_txt.lower():
        import ast

        m_py = re.search(r"```python\s*\n([\s\S]*?)```", out_txt, re.IGNORECASE)
        if m_py:
            try:
                ast.parse(m_py.group(1))
            except SyntaxError:
                return False
    return True


def run_epistemic_autotune(
    *,
    project_dir: str | Path,
    base_model: str,
    bacodi_path: str | Path,
    device_index: int = 0,
    eta: float = 0.25,
    alpha_fwer: float = 0.05,
    conformal_alpha: float = 0.05,
    abtt_k: int = 2,
) -> dict[str, Any]:
    """Level 0 Sleep: online unlabeled auto-recalibration of epistemic_cal.npz gated by Theorem 4."""
    import numpy as np
    from codi_runtime import (
        CodiRuntime,
        EpistemicCalibration,
        EpistemicDetector,
        classify_input_modality,
        score_codirt03_details,
    )

    t0 = time.time()
    pdir = Path(project_dir)
    rt_dir = pdir / "routers"
    cur_npz = rt_dir / "epistemic_cal.npz"
    root_rt = rt_dir / "root.codirouter"
    k0_rt = rt_dir / "root_k0.codirouter"
    if not cur_npz.is_file():
        return run_epistemic_calibration(
            project_dir=pdir,
            base_model=base_model,
            bacodi_path=bacodi_path,
            device_index=device_index,
            conformal_alpha=conformal_alpha,
            abtt_k=abtt_k,
            enable_modality_3d=True,
        )

    store = SleepStore(pdir)
    cycle_idx = store.next_cycle_index()
    effective_eta = max(0.0, min(0.30, float(eta)))

    # Collect valid tool names from specs/tools_schema.json for deterministic XML validation
    valid_tools: set[str] = set()
    ts_path = pdir / "specs" / "tools_schema.json"
    if ts_path.is_file():
        try:
            for item in json.loads(ts_path.read_text(encoding="utf-8")):
                fn = (item.get("function") or {}).get("name") if isinstance(item, dict) else None
                if fn:
                    valid_tools.add(str(fn).strip())
        except Exception:
            pass

    _tp("pasos=filtrar,extraer,gate_t4,promover")
    _tp('fase=filtrar tope=60 detalle="Filtrando episodios limpios (cuarentena estricta Régimen D)"')
    episodes = store.load_episodes(limit=500)
    admitted = [ep for ep in episodes if _passes_deterministic_live_admission(ep, valid_tools)]
    _tp(f'hecho={len(admitted)} total={max(1, len(episodes))} unidad=episodios detalle="Admitidos {len(admitted)}/{len(episodes)} episodios limpios"')
    _tp(f'resultado="ok filtrar: {len(admitted)}/{len(episodes)} admitidos"')

    cur_cal = EpistemicCalibration.load(cur_npz)
    rt = CodiRuntime(
        model_path=str(bacodi_path),
        tokenizer=str(base_model),
        backend="cuda",
        device_index=int(device_index),
        max_slots=1,
    )
    try:
        for tp in sorted((pdir / "toolpacks").glob("*.toolpack")):
            rt.load_toolpack(tp)
        if root_rt.is_file():
            rt.load_router(root_rt)
        if k0_rt.is_file():
            rt.load_anytime_k0_router(k0_rt)

        rt_main_tbl = getattr(rt, "_main_router_table", None)
        rt_k0_tbl = getattr(rt, "_k0_router", None)

        # Build anchored probe set + bounded eta <= 0.30 live episodes
        live_by_mod: dict[str, list[str]] = {"prose": [], "json": [], "code": [], "mixed": []}
        live_h_by_mod: dict[str, list[float]] = {"prose": [], "json": [], "code": [], "tool_xml": []}
        for ep in admitted:
            q = str(ep.get("user_prompt") or "").strip()
            mod = classify_input_modality(q)
            if len(live_by_mod[mod]) < 16:
                live_by_mod[mod].append(q)
            tel = ep.get("epistemic") or {}
            hp = float(tel.get("h_payload") or 0.0)
            hv = float(tel.get("h_value") or 0.0)
            out_m = str(tel.get("output_modality") or mod)
            if hp > 0.0 and out_m in ("prose", "json", "code"):
                live_h_by_mod[out_m].append(hp)
            if hv > 0.0:
                live_h_by_mod["tool_xml"].append(hv)

        # Cap live prompts per modality to obey eta <= 0.30 relative to anchored probes
        anchor_groups: dict[str, list[str]] = {
            "prose": list(ORTHOGONAL_MODALITY_PROBES["prose"]),
            "json": list(ORTHOGONAL_MODALITY_PROBES["json"]),
            "code": list(ORTHOGONAL_MODALITY_PROBES["code"]),
            "ood": list(ORTHOGONAL_MODALITY_PROBES["ood"]),
        }
        mixed_groups: dict[str, list[str]] = {}
        for mod in ("prose", "json", "code"):
            anc = anchor_groups[mod]
            max_live = max(0, int(round(len(anc) * (effective_eta / max(1.0 - effective_eta, 0.1)))))
            mixed_groups[mod] = anc + live_by_mod[mod][:max_live]
        if live_by_mod["mixed"]:
            mixed_groups["mixed"] = live_by_mod["mixed"][:12]

        total_ext = sum(len(v) for v in mixed_groups.values()) + len(anchor_groups["ood"])
        _tp(f'fase=extraer tope=300 detalle="Extrayendo latentes k0/k4 para auto-tune ({total_ext} prompts, eta={effective_eta:.2f})"')
        done = 0
        z_mod_k4: dict[str, np.ndarray] = {}
        z_mod_k0: dict[str, np.ndarray] = {}
        jc_confs: dict[str, list[float]] = {"json": [], "code": []}

        for mod, qs in mixed_groups.items():
            z0_l, z4_l = [], []
            for q in qs:
                txt, restore = rt.format_chat_prompt([{"role": "user", "content": q}], use_prefix_snapshot=False)
                rt.reset_slot(0, restore_prefix=restore)
                rt.prefill_slot(0, rt.encode(txt))
                v0 = rt.copy_slot_x_res(0).astype(np.float32)
                rt.step_codi_batch([0], num_steps=4)
                v4 = rt.copy_slot_x_res(0).astype(np.float32)
                z0_l.append(v0)
                z4_l.append(v4)
                if mod in ("json", "code") and rt_main_tbl is not None:
                    rd = score_codirt03_details(rt_main_tbl, v4)
                    np_p = max((float(rd["probs"][i]) for i, cn in enumerate(rt_main_tbl.classes) if cn != "prose"), default=0.0)
                    jc_confs[mod].append(np_p)
                done += 1
                _tp(f'hecho={done} total={total_ext} unidad=sondas detalle="Auto-tune {mod}"')
            z_mod_k0[mod] = np.stack(z0_l)
            z_mod_k4[mod] = np.stack(z4_l)

        z0_ood, z4_ood = [], []
        for q in anchor_groups["ood"]:
            txt, restore = rt.format_chat_prompt([{"role": "user", "content": q}], use_prefix_snapshot=False)
            rt.reset_slot(0, restore_prefix=restore)
            rt.prefill_slot(0, rt.encode(txt))
            z0_ood.append(rt.copy_slot_x_res(0).astype(np.float32))
            rt.step_codi_batch([0], num_steps=4)
            z4_ood.append(rt.copy_slot_x_res(0).astype(np.float32))
            done += 1
            _tp(f'hecho={done} total={total_ext} unidad=sondas detalle="Auto-tune ood"')
        z_ood_k0_arr = np.stack(z0_ood)
        z_ood_k4_arr = np.stack(z4_ood)

        # Build candidate calibration (clone of cur_cal with refreshed modality extensions)
        cand_cal = EpistemicCalibration.load(cur_npz)
        cand_cal.fit_modality_extensions(
            z_mod_k4=z_mod_k4,
            z_mod_k0=z_mod_k0,
            router_table=rt_main_tbl,
            router_table_k0=rt_k0_tbl,
            h_mod=live_h_by_mod,
            z_ood_k4=z_ood_k4_arr,
            z_ood_k0=z_ood_k0_arr,
            json_code_tool_confs=jc_confs,
            abtt_k=int(abtt_k),
            conformal_alpha=float(conformal_alpha),
            shrinkage_n0=8.0,
        )

        # Phase 3: Theorem 4 Dual Gate on anchored ID (prose/json/code) + OOD probes
        _tp('fase=gate_t4 tope=60 detalle="Evaluando Compuerta Doble Teorema 4 sobre sondas ancladas"')
        det_cur = EpistemicDetector(cur_cal)
        det_cand = EpistemicDetector(cand_cal)

        gold_before: list[int] = []
        gold_after: list[int] = []
        target_before: list[int] = []
        target_after: list[int] = []

        # Gate A (gold): 0 new false Regime D on anchored clean ID probes (prose/json/code)
        for mod in ("prose", "json", "code"):
            n_anc = len(anchor_groups[mod])
            for idx in range(n_anc):
                traj = [z_mod_k0[mod][idx], z_mod_k4[mod][idx]]
                t_b = det_cur.evaluate(traj, router_table=rt_main_tbl, router_table_k0=rt_k0_tbl, routed_packs=[], k_steps_used=4, input_modality=mod, output_modality=mod)
                t_a = det_cand.evaluate(traj, router_table=rt_main_tbl, router_table_k0=rt_k0_tbl, routed_packs=[], k_steps_used=4, input_modality=mod, output_modality=mod)
                gold_before.append(1 if t_b.regime != "D" else 0)
                gold_after.append(1 if t_a.regime != "D" else 0)
                # Also score non-C clean ID behavior on target
                target_before.append(1 if t_b.regime in ("A", "B") else 0)
                target_after.append(1 if t_a.regime in ("A", "B") else 0)

        # Gate B (target also includes OOD detection)
        for idx in range(len(anchor_groups["ood"])):
            traj = [z_ood_k0_arr[idx], z_ood_k4_arr[idx]]
            t_b = det_cur.evaluate(traj, router_table=rt_main_tbl, router_table_k0=rt_k0_tbl, routed_packs=[], k_steps_used=4, input_modality="prose", output_modality="prose")
            t_a = det_cand.evaluate(traj, router_table=rt_main_tbl, router_table_k0=rt_k0_tbl, routed_packs=[], k_steps_used=4, input_modality="prose", output_modality="prose")
            target_before.append(1 if t_b.regime in ("C", "D") else 0)
            target_after.append(1 if t_a.regime in ("C", "D") else 0)

        gate = evaluate_dual_gate(
            gold_before=gold_before,
            gold_after=gold_after,
            target_before=target_before,
            target_after=target_after,
            cycle_idx=cycle_idx,
            alpha_fwer=float(alpha_fwer),
            allow_small_sample_parity=True,
        )
        # Allow parity when Gate A has 0 regressions and target_after >= target_before
        if (not gate["approved"]) and gate["gate_a_pass"] and sum(target_after) >= sum(target_before) and not cur_cal.has_modality_3d:
            gate["approved"] = True
            gate["reason"] = "Gate A 0 regressions + Mondrian 3D upgrade parity/improvement approved"

        _tp(f'hecho=1 total=1 unidad=pasos detalle="Dual Gate: approved={gate["approved"]}"')
        _tp('fase=promover tope=30 detalle="Promoción atómica de epistemic_cal.npz"')
        promoted = False
        if gate["approved"]:
            tmp_npz = rt_dir / "epistemic_cal.npz.tmp"
            cand_cal.save(tmp_npz)
            tmp_npz.replace(cur_npz)
            promoted = True
        _tp('hecho=1 total=1 unidad=pasos detalle="Promoción completada"')
    finally:
        rt.close()

    record = {
        "cycle_id": f"autotune_{int(time.time())}",
        "cycle_idx": cycle_idx,
        "timestamp": time.time(),
        "duration_s": round(time.time() - t0, 1),
        "level": "L0",
        "branch": "epistemic_cal",
        "pack_mode": "calibration",
        "n_verified": len(admitted),
        "eta": round(effective_eta, 3),
        "approved": bool(promoted),
        "gate": gate,
        "modality_prose_threshold": dict(cand_cal.modality_prose_threshold),
        "sensor_weights_gini": dict(cand_cal.sensor_weights_gini),
    }
    store.append_history(record)
    _tp(f'resultado="{"ok" if promoted else "ok (mantenido anterior)"} autotune-L0: {gate["reason"]}"')
    return record


# ---------------------------------------------------------------------------
# Quick Evaluator for Theorem 4 Dual Gate
# ---------------------------------------------------------------------------
def _eval_cases_on_runtime(
    *,
    bacodi_path: Path,
    base_model: str,
    toolpacks_map: dict[str, Path],
    root_router: Path,
    k0_router: Path | None,
    cases: Sequence[dict[str, Any]],
    device_index: int = 0,
    label: str = "eval",
) -> list[int]:
    """Evaluate binary 0/1 pass/fail on a list of {prompt, branch, mode, expected_fn, expected_params, expected_text}."""
    from codi_runtime import CodiRuntime, ContinuousBatchScheduler

    if not cases:
        return []
    rt = CodiRuntime(
        model_path=str(bacodi_path),
        tokenizer=str(base_model),
        backend="cuda",
        device_index=int(device_index),
        max_slots=1,
    )
    try:
        for tp_path in toolpacks_map.values():
            if tp_path.is_file():
                rt.load_toolpack(tp_path)
        if root_router.is_file():
            rt.load_router(root_router)
        if k0_router and k0_router.is_file():
            rt.load_anytime_k0_router(k0_router)
        sched = ContinuousBatchScheduler(rt, banach_tau=0.70)
        sched.start()
        scores: list[int] = []
        try:
            for idx, c in enumerate(cases, 1):
                q = str(c["prompt"])
                exp_branch = str(c["branch"])
                exp_fn = str(c.get("expected_fn") or "")
                exp_params = c.get("expected_params") or {}
                exp_mode = str(c.get("mode") or ("prose" if exp_branch == "prose" else "tool"))
                max_toks = 12 if exp_mode == "prose" else (96 if exp_mode == "knowledge" else 140)
                res = sched.generate(
                    messages=[{"role": "user", "content": q}],
                    max_tokens=max_toks,
                    use_prefix_snapshot=False,
                    include_epistemic=False,
                )
                routed = [p["name"] for p in (res.routed_packs or [])] or ["prose"]
                ok_route = routed[0] == exp_branch
                if not ok_route:
                    scores.append(0)
                elif exp_mode == "prose":
                    fn_got, _ = _parse_tool_call(res.text or "")
                    scores.append(1 if not fn_got else 0)
                elif exp_mode == "knowledge":
                    fn_got, _ = _parse_tool_call(res.text or "")
                    if fn_got:
                        scores.append(0)
                    else:
                        exp_txt = str(c.get("expected_text") or "").strip().lower()
                        got_txt = str(res.text or "").strip().lower()
                        key_toks = [t for t in re.findall(r"[a-z0-9][a-z0-9\-_.]{2,}", exp_txt) if any(ch.isdigit() for ch in t)]
                        if key_toks:
                            hits = sum(1 for kt in set(key_toks) if kt in got_txt)
                            scores.append(1 if hits / len(set(key_toks)) >= 0.5 else 0)
                        else:
                            scores.append(1 if len(got_txt) >= 12 else 0)
                else:
                    fn_got, p_got = _parse_tool_call(res.text or "")
                    if not exp_fn:
                        scores.append(1)
                    elif fn_got != exp_fn:
                        scores.append(0)
                    elif exp_fn == "ask_clarification":
                        scores.append(1 if p_got.get("missing") == exp_params.get("missing") else 0)
                    else:
                        scores.append(1 if p_got == exp_params else 0)
                if idx % 10 == 0 or idx == len(cases):
                    _tp(f'hecho={idx} total={len(cases)} unidad=casos detalle="{label}: {sum(scores)}/{idx} OK"')
        finally:
            sched.stop()
        return scores
    finally:
        rt.close()


def _format_verified_row(item: dict[str, Any]) -> dict[str, Any]:
    lang = str(item.get("language") or "es_ar")
    u = str(item["user_prompt"]).strip()
    truth = str(item["truth"]).strip()
    truth_full = truth if truth.endswith(CHATML_IM_END) else f"{truth}{CHATML_IM_END}"
    branch = str(item.get("target_pack") or "prose")
    mode = str(item.get("pack_mode") or ("prose" if branch == "prose" else "tool"))
    fn, _ = _parse_tool_call(truth)
    row: dict[str, Any] = {
        "prompt": format_chatml_prompt(u, None, lang),
        "completion": truth_full,
        "user_text": u,
        "branch": branch,
        "language": lang,
        "sleep_verified": True,
        "trust_tier": str(item.get("trust_tier") or "tier_1"),
    }
    if mode == "prose" or branch == "prose":
        row["kind"] = "prose"
        row["category"] = "prose"
    elif mode == "knowledge":
        row["kind"] = "knowledge"
        row["category"] = "knowledge"
    else:
        row["kind"] = "tool"
        row["tool"] = fn or branch
        row["category"] = "missing_param" if fn == "ask_clarification" else "tool"
    return row


def _build_eval_cases_from_rows(rows: Sequence[dict[str, Any]], branch_override: str = "", mode_override: str = "") -> list[dict[str, Any]]:
    cases = []
    for r in rows:
        u = _extract_user_text(r)
        if not u:
            continue
        br = branch_override or str(r.get("branch") or ("prose" if r.get("kind") == "prose" else ""))
        mode = mode_override or ("prose" if br == "prose" or r.get("kind") == "prose" else ("knowledge" if r.get("kind") == "knowledge" else "tool"))
        comp = str(r.get("completion") or r.get("truth") or "").replace(CHATML_IM_END, "").strip()
        fn, ps = _parse_tool_call(comp) if mode == "tool" else ("", {})
        cases.append(
            {
                "prompt": u,
                "branch": br or "prose",
                "mode": mode,
                "expected_fn": fn,
                "expected_params": ps,
                "expected_text": comp,
            }
        )
    return cases


# ---------------------------------------------------------------------------
# Main Dream–Consolidate–Swap Runner (L1 / L2 / L3C / L3D)
# ---------------------------------------------------------------------------
def run_sleep_cycle(
    *,
    project_dir: str | Path,
    base_model: str,
    bacodi_path: str | Path,
    level: str = "L2",
    branch: str = "",
    new_branch_description: str = "",
    new_branch_mode: str = "knowledge",
    eta: float = 0.20,
    alpha_fwer: float = 0.05,
    epochs: float = 3.0,
    lr: float = 2e-4,
    device: str = "cuda:0",
    allow_small_sample: bool = True,
    auto_hotswap: bool = True,
    live_server_url: str = "",
    live_api_key: str = "",
    python_exe: str = sys.executable,
) -> dict[str, Any]:
    """Execute a full Dream–Consolidate–Swap cycle with Theorem 4 Dual Gate and optional atomic Hot-Swap."""
    pdir = Path(project_dir)
    store = SleepStore(pdir)
    lv = str(level or "L2").strip().upper()
    if lv not in ("L1", "L2", "L3C", "L3D"):
        raise ValueError(f"Unsupported sleep level: {lv}")

    eta = max(0.05, min(0.25, float(eta)))
    cycle_idx = len(store.load_history()) + 1
    cycle_id = f"sleep_{lv.lower()}_{cycle_idx:03d}_{int(time.time())}"
    t0 = time.time()

    split_dir = pdir / "split"
    tp_dir = pdir / "toolpacks"
    rt_dir = pdir / "routers"
    specs_dir = pdir / "specs"
    tree_spec_path = specs_dir / "tree_spec.json"
    tree_spec = json.loads(tree_spec_path.read_text(encoding="utf-8")) if tree_spec_path.is_file() else {"branches": {}}
    branches_meta = tree_spec.get("branches") or {}
    dev_idx = int(device.split(":")[-1]) if ":" in device and device.split(":")[-1].isdigit() else 0

    buf = store.load_buffer()
    pending = [b for b in buf if not b.get("consolidated_in_cycle")]

    if not branch and lv in ("L2", "L3C"):
        counts: dict[str, int] = {}
        for b in pending:
            tp = str(b.get("target_pack") or "")
            if tp in branches_meta:
                counts[tp] = counts.get(tp, 0) + 1
        if counts:
            branch = max(counts, key=lambda k: counts[k])
    if not branch and lv == "L3D":
        for b in pending:
            tp = str(b.get("target_pack") or "").strip()
            if tp and tp != "prose" and tp not in branches_meta:
                branch = tp
                break
        if not branch:
            branch = f"discovered_{cycle_idx}"

    # LEVEL 1: Fast k=0 Router Consolidation
    if lv == "L1":
        _tp("pasos=preparar_l1,entrenar_router,compuerta,hotswap")
        _tp('fase=preparar_l1 tope=60 detalle="Consolidando episodios Régimen B / verificados en router_cal"')
        router_cal_path = split_dir / "router_cal.jsonl"
        base_cal = _load_jsonl(router_cal_path)
        l1_rows: list[dict[str, Any]] = []
        used_ids: list[str] = []

        for item in pending:
            if item.get("recommended_level") in ("L1", "L2", "L3C") and (
                item.get("target_pack") in branches_meta or item.get("target_pack") == "prose"
            ):
                l1_rows.append(_format_verified_row(item))
                used_ids.append(str(item["id"]))

        snap = store.snapshot(live_server_url=live_server_url, live_api_key=live_api_key)
        for ep in snap["l1_candidates"][:30]:
            u = str(ep.get("user_prompt") or "").strip()
            pk = str((ep.get("epistemic") or {}).get("routed_pack") or "prose")
            if u and (pk in branches_meta or pk == "prose"):
                l1_rows.append(
                    {
                        "prompt": format_chatml_prompt(u, None, "es_ar"),
                        "completion": str(ep.get("output_text") or "") + CHATML_IM_END,
                        "user_text": u,
                        "branch": pk,
                        "kind": "prose" if pk == "prose" else "tool",
                        "sleep_l1": True,
                    }
                )

        if not l1_rows:
            _tp('resultado="MAL sleep-l1: sin episodios Régimen B ni buffer verificado"')
            return {"cycle_id": cycle_id, "level": "L1", "approved": False, "error": "No Regime B or verified episodes available for L1."}

        max_new = max(1, int(len(base_cal) * eta / max(1e-6, 1.0 - eta)))
        l1_rows = l1_rows[:max_new]
        cand_cal_path = store.sleep_dir / f"{cycle_id}_router_cal.jsonl"
        _write_jsonl(cand_cal_path, base_cal + l1_rows)
        _tp(f'hecho=1 total=1 unidad=lotes detalle="+{len(l1_rows)} episodios sobre {len(base_cal)} base"')

        _tp('fase=entrenar_router tope=300 detalle="Recalibrando CODIRT03 Dual Anytime (root + root_k0)"')
        cand_rt_dir = store.sleep_dir / f"{cycle_id}_routers"
        cand_rt_dir.mkdir(parents=True, exist_ok=True)
        cmd_rt = [
            python_exe, "-u", str(ROUTER_TREE_SCRIPT),
            "--bacodi", str(bacodi_path),
            "--tree-spec", str(tree_spec_path),
            "--data", str(cand_cal_path),
            "--out-dir", str(cand_rt_dir),
            "--tokenizer", str(base_model),
            "--router-type", "mproto", "--dual-anytime", "--clean-intent", "--fisher-lda",
            "--device", device,
        ]
        _tp('hecho=0 total=1 unidad=routers detalle="Ejecutando train_mlp_router_tree --dual-anytime"')
        rc = subprocess.run(cmd_rt, check=False).returncode
        if rc != 0:
            _tp(f'resultado="MAL sleep-l1: router exit {rc}"')
            return {"cycle_id": cycle_id, "level": "L1", "approved": False, "error": f"Router recalibration failed (rc={rc})"}
        _tp('hecho=1 total=1 unidad=routers detalle="Router candidato listo"')

        _tp('fase=compuerta tope=300 detalle="Evaluando Compuerta Doble (Teorema 4)"')
        gold_all = _load_jsonl(split_dir / "eval_holdout.jsonl")
        rng = random.Random(42 + cycle_idx)
        gold_sample = rng.sample(gold_all, min(40, len(gold_all)))
        prose_sample = [r for r in gold_all if r.get("branch") == "prose" or r.get("kind") == "prose"][:20]
        tp_map = {p.stem: p for p in sorted(tp_dir.glob("*.toolpack"))}

        gold_cases = _build_eval_cases_from_rows(gold_sample)
        prose_cases = _build_eval_cases_from_rows(prose_sample, branch_override="prose", mode_override="prose")
        recent_cases = _build_eval_cases_from_rows(l1_rows[:20])

        old_gold = _eval_cases_on_runtime(
            bacodi_path=Path(bacodi_path), base_model=base_model, toolpacks_map=tp_map,
            root_router=rt_dir / "root.codirouter", k0_router=rt_dir / "root_k0.codirouter",
            cases=gold_cases, device_index=dev_idx, label="gold-old",
        )
        new_gold = _eval_cases_on_runtime(
            bacodi_path=Path(bacodi_path), base_model=base_model, toolpacks_map=tp_map,
            root_router=cand_rt_dir / "root.codirouter", k0_router=cand_rt_dir / "root_k0.codirouter",
            cases=gold_cases, device_index=dev_idx, label="gold-new",
        )
        old_prose = _eval_cases_on_runtime(
            bacodi_path=Path(bacodi_path), base_model=base_model, toolpacks_map=tp_map,
            root_router=rt_dir / "root.codirouter", k0_router=rt_dir / "root_k0.codirouter",
            cases=prose_cases, device_index=dev_idx, label="prose-old",
        )
        new_prose = _eval_cases_on_runtime(
            bacodi_path=Path(bacodi_path), base_model=base_model, toolpacks_map=tp_map,
            root_router=cand_rt_dir / "root.codirouter", k0_router=cand_rt_dir / "root_k0.codirouter",
            cases=prose_cases, device_index=dev_idx, label="prose-new",
        )
        old_rec = _eval_cases_on_runtime(
            bacodi_path=Path(bacodi_path), base_model=base_model, toolpacks_map=tp_map,
            root_router=rt_dir / "root.codirouter", k0_router=rt_dir / "root_k0.codirouter",
            cases=recent_cases, device_index=dev_idx, label="recent-old",
        )
        new_rec = _eval_cases_on_runtime(
            bacodi_path=Path(bacodi_path), base_model=base_model, toolpacks_map=tp_map,
            root_router=cand_rt_dir / "root.codirouter", k0_router=cand_rt_dir / "root_k0.codirouter",
            cases=recent_cases, device_index=dev_idx, label="recent-new",
        )

        gate = evaluate_dual_gate(
            gold_old_scores=old_gold,
            gold_new_scores=new_gold,
            prose_anchor_score=sum(old_prose) / max(1, len(old_prose)),
            prose_new_score=sum(new_prose) / max(1, len(new_prose)),
            recent_old_scores=old_rec,
            recent_new_scores=new_rec,
            cycle_idx=cycle_idx,
            alpha_fwer=alpha_fwer,
            allow_small_sample=allow_small_sample,
        )

        hotswap_result: dict[str, Any] = {"performed": False}
        _tp('fase=hotswap tope=120 detalle="Promoción atómica / rollback"')
        if gate["approved"]:
            for fn in ("root.codirouter", "root_k0.codirouter"):
                src = cand_rt_dir / fn
                dst = rt_dir / fn
                if src.is_file():
                    if dst.is_file():
                        shutil.copy2(dst, rt_dir / f"{fn}.bak")
                    shutil.copy2(src, dst)
            _write_jsonl(router_cal_path, base_cal + l1_rows)
            store.mark_consolidated(used_ids, cycle_id)
            run_epistemic_calibration(
                project_dir=pdir, base_model=base_model, bacodi_path=bacodi_path, device_index=dev_idx
            )
            if auto_hotswap and live_server_url:
                try:
                    hs = _http_json(
                        f"{live_server_url.rstrip('/')}/v1/router/reload",
                        method="POST",
                        payload={
                            "router": str(rt_dir / "root.codirouter"),
                            "k0_router": str(rt_dir / "root_k0.codirouter"),
                            "epistemic_cal": str(rt_dir / "epistemic_cal.npz"),
                        },
                        api_key=live_api_key,
                        timeout=15.0,
                    )
                    hotswap_result = {"performed": True, "response": hs}
                except Exception as exc:
                    hotswap_result = {"performed": False, "error": str(exc)}
        _tp('hecho=1 total=1 unidad=pasos detalle="Ciclo L1 finalizado"')
        record = {
            "cycle_id": cycle_id,
            "cycle_idx": cycle_idx,
            "timestamp": time.time(),
            "duration_s": round(time.time() - t0, 1),
            "level": "L1",
            "branch": "root_k0",
            "n_verified": len(l1_rows),
            "eta": eta,
            "approved": gate["approved"],
            "gate": gate,
            "hotswap": hotswap_result,
        }
        store.append_history(record)
        _tp(f'resultado="{"ok" if gate["approved"] else "ok (rechazado por compuerta)"} sleep-l1: {gate["reason"]}"')
        return record

    # LEVEL 2 / 3C / 3D: Toolpack Training with Verified Replay + Dual Gate + Hot-Swap
    if not branch:
        raise ValueError(f"A target branch is required for sleep level {lv}")

    is_new_branch = lv == "L3D" and branch not in branches_meta
    if not is_new_branch and branch not in branches_meta:
        raise ValueError(f"Unknown branch {branch!r}. Existing: {sorted(branches_meta)}")

    branch_items = [b for b in pending if str(b.get("target_pack") or "") == branch]
    if not branch_items:
        raise ValueError(f"No pending verified episodes in buffer for branch {branch!r}. Curate episodes first.")

    _tp("pasos=preparar_replay,entrenar_candidato,compuerta_doble,hotswap")
    _tp(f'fase=preparar_replay tope=60 detalle="Armando mezcla P_t = (1-η)D_0 + ηB_t para {branch} (η={eta:.2f})"')

    b_meta = branches_meta.get(branch) or {
        "parent": "",
        "mode": "knowledge" if new_branch_mode == "knowledge" else "tool",
        "description": new_branch_description or f"Cartucho descubierto por Sueño Nivel 3D ({branch})",
        "tools": [],
    }
    b_mode = "knowledge" if str(b_meta.get("mode") or "tool").strip().lower() == "knowledge" else "tool"

    verified_rows = [_format_verified_row(it) for it in branch_items]
    orig_split_path = split_dir / f"{branch}.jsonl"
    base_rows = _load_jsonl(orig_split_path) if orig_split_path.is_file() else []

    if base_rows:
        target_ver = max(len(verified_rows), int(round(len(base_rows) * eta / max(1e-6, 1.0 - eta))))
        target_ver = min(target_ver, max(len(verified_rows) * 6, 120))
        replayed: list[dict[str, Any]] = []
        while len(replayed) < target_ver:
            replayed.extend(verified_rows)
        replayed = replayed[:target_ver]
        mixed_rows = list(base_rows) + replayed
    else:
        replayed = list(verified_rows) * max(1, min(12, 48 // max(1, len(verified_rows))))
        mixed_rows = replayed

    rng = random.Random(42 + cycle_idx)
    rng.shuffle(mixed_rows)
    cand_data_path = store.sleep_dir / f"{cycle_id}_{branch}_train.jsonl"
    _write_jsonl(cand_data_path, mixed_rows)
    effective_eta = len(replayed) / max(1, len(mixed_rows))
    _tp(f'hecho=1 total=1 unidad=lotes detalle="base={len(base_rows)} + replay={len(replayed)} (η_eff={effective_eta:.2f})"')

    _tp(f'fase=entrenar_candidato tope=2400 detalle="Entrenando candidato {branch}.candidate.toolpack ({b_mode})"')
    cand_tp = store.sleep_dir / f"{cycle_id}_{branch}.candidate.toolpack"
    neg_path = split_dir / "prosa_neg.jsonl"
    parent_b = str(b_meta.get("parent") or "")
    tree_depth = 2 if parent_b else 1

    cmd_tp = [
        python_exe, "-u", str(CODI_TRAIN_SCRIPT), "toolpack",
        "--base", str(base_model),
        "--bacodi", str(bacodi_path),
        "--branch", branch,
        "--parent", parent_b,
        "--tree-depth", str(tree_depth),
        "--data", str(cand_data_path),
        "--output", str(cand_tp),
        "--pack-mode", b_mode,
        "--description", str(b_meta.get("description") or branch),
        "--profile", "toolpack_knowledge" if b_mode == "knowledge" else "toolpack_std",
        "--fact-token-weight", "2.5" if b_mode == "knowledge" else "1.0",
        "--lora-r", "16",
        "--lora-alpha", "16",
        "--epochs", str(max(4.0, float(epochs)) if b_mode == "knowledge" else float(epochs)),
        "--lr", str(float(lr)),
        "--lora-plus-ratio", "6.0",
        "--exact-w4-quant",
        "--no-boost-hard-examples",
        "--asvd-energy", "0.995" if b_mode == "knowledge" else "0.98",
        "--codi-distill-weight", "0.15",
        "--codi-distill-min-weight", "0.03",
        "--permute-state-lists",
        "--no-entropy-value-focus" if b_mode == "knowledge" else "--entropy-value-focus",
        "--readout-adapter",
        "--readout-rank", "32",
        "--device", device,
    ]
    if neg_path.is_file():
        cmd_tp.extend(["--negatives", str(neg_path)])

    _tp(f'hecho=0 total=1 unidad=capas detalle="Entrenando {branch} candidato con ASVD"')
    rc_tp = subprocess.run(cmd_tp, check=False).returncode
    if rc_tp != 0 or not cand_tp.is_file():
        _tp(f'resultado="MAL sleep-{lv.lower()}: entrenamiento candidato falló (rc={rc_tp})"')
        return {"cycle_id": cycle_id, "level": lv, "branch": branch, "approved": False, "error": f"Candidate training failed (rc={rc_tp})"}
    _tp(f'hecho=1 total=1 unidad=capas detalle="Candidato {cand_tp.name} listo ({cand_tp.stat().st_size / 1048576:.1f} MiB)"')

    cand_rt_dir = rt_dir
    cand_tree_spec_path = tree_spec_path
    cand_router_cal_path = split_dir / "router_cal.jsonl"
    if is_new_branch or lv == "L3C":
        cand_rt_dir = store.sleep_dir / f"{cycle_id}_routers"
        cand_rt_dir.mkdir(parents=True, exist_ok=True)
        cand_spec = json.loads(json.dumps(tree_spec))
        if is_new_branch:
            cand_spec.setdefault("branches", {})[branch] = b_meta
        cand_tree_spec_path = store.sleep_dir / f"{cycle_id}_tree_spec.json"
        cand_tree_spec_path.write_text(json.dumps(cand_spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        base_rcal = _load_jsonl(split_dir / "router_cal.jsonl")
        cand_router_cal_path = store.sleep_dir / f"{cycle_id}_router_cal.jsonl"
        _write_jsonl(cand_router_cal_path, base_rcal + verified_rows)
        rc_r = subprocess.run(
            [
                python_exe, "-u", str(ROUTER_TREE_SCRIPT),
                "--bacodi", str(bacodi_path),
                "--tree-spec", str(cand_tree_spec_path),
                "--data", str(cand_router_cal_path),
                "--out-dir", str(cand_rt_dir),
                "--tokenizer", str(base_model),
                "--router-type", "mproto", "--dual-anytime", "--clean-intent", "--fisher-lda",
                "--device", device,
            ],
            check=False,
        ).returncode
        if rc_r != 0:
            _tp(f'resultado="MAL sleep-{lv.lower()}: recalibración router falló (rc={rc_r})"')
            return {"cycle_id": cycle_id, "level": lv, "branch": branch, "approved": False, "error": f"Router update failed (rc={rc_r})"}

    _tp('fase=compuerta_doble tope=600 detalle="Evaluando Compuerta Doble (Teorema 4: Gate A + McNemar Exacto)"')
    gold_all = _load_jsonl(split_dir / "eval_holdout.jsonl")
    gold_branch_rows = [r for r in gold_all if r.get("branch") == branch][:30]
    if not gold_branch_rows and base_rows:
        gold_branch_rows = rng.sample(base_rows, min(20, len(base_rows)))
    prose_gold_rows = [r for r in gold_all if r.get("branch") == "prose" or r.get("kind") == "prose"][:20]

    gold_cases = _build_eval_cases_from_rows(gold_branch_rows, branch_override=branch, mode_override=b_mode)
    prose_cases = _build_eval_cases_from_rows(prose_gold_rows, branch_override="prose", mode_override="prose")
    recent_cases = _build_eval_cases_from_rows(verified_rows, branch_override=branch, mode_override=b_mode)

    old_tp_map = {p.stem: p for p in sorted(tp_dir.glob("*.toolpack"))}
    new_tp_map = dict(old_tp_map)
    new_tp_map[branch] = cand_tp

    old_gold = _eval_cases_on_runtime(
        bacodi_path=Path(bacodi_path), base_model=base_model, toolpacks_map=old_tp_map,
        root_router=rt_dir / "root.codirouter", k0_router=rt_dir / "root_k0.codirouter",
        cases=gold_cases, device_index=dev_idx, label="gold-old",
    ) if (not is_new_branch and gold_cases) else []
    new_gold = _eval_cases_on_runtime(
        bacodi_path=Path(bacodi_path), base_model=base_model, toolpacks_map=new_tp_map,
        root_router=cand_rt_dir / "root.codirouter", k0_router=cand_rt_dir / "root_k0.codirouter",
        cases=gold_cases, device_index=dev_idx, label="gold-new",
    ) if (not is_new_branch and gold_cases) else []

    old_prose = _eval_cases_on_runtime(
        bacodi_path=Path(bacodi_path), base_model=base_model, toolpacks_map=old_tp_map,
        root_router=rt_dir / "root.codirouter", k0_router=rt_dir / "root_k0.codirouter",
        cases=prose_cases, device_index=dev_idx, label="prose-old",
    )
    new_prose = _eval_cases_on_runtime(
        bacodi_path=Path(bacodi_path), base_model=base_model, toolpacks_map=new_tp_map,
        root_router=cand_rt_dir / "root.codirouter", k0_router=cand_rt_dir / "root_k0.codirouter",
        cases=prose_cases, device_index=dev_idx, label="prose-new",
    )
    old_recent = _eval_cases_on_runtime(
        bacodi_path=Path(bacodi_path), base_model=base_model, toolpacks_map=old_tp_map,
        root_router=rt_dir / "root.codirouter", k0_router=rt_dir / "root_k0.codirouter",
        cases=recent_cases, device_index=dev_idx, label="recent-old",
    )
    new_recent = _eval_cases_on_runtime(
        bacodi_path=Path(bacodi_path), base_model=base_model, toolpacks_map=new_tp_map,
        root_router=cand_rt_dir / "root.codirouter", k0_router=cand_rt_dir / "root_k0.codirouter",
        cases=recent_cases, device_index=dev_idx, label="recent-new",
    )

    gate = evaluate_dual_gate(
        gold_old_scores=old_gold,
        gold_new_scores=new_gold,
        prose_anchor_score=sum(old_prose) / max(1, len(old_prose)),
        prose_new_score=sum(new_prose) / max(1, len(new_prose)),
        recent_old_scores=old_recent,
        recent_new_scores=new_recent,
        cycle_idx=cycle_idx,
        alpha_fwer=alpha_fwer,
        allow_small_sample=allow_small_sample,
    )

    hotswap_result: dict[str, Any] = {"performed": False}
    _tp('fase=hotswap tope=180 detalle="Promoción atómica + Hot-Swap en codi-server"')
    if gate["approved"]:
        dst_tp = tp_dir / f"{branch}.toolpack"
        if dst_tp.is_file():
            shutil.copy2(dst_tp, tp_dir / f"{branch}.toolpack.bak")
        shutil.copy2(cand_tp, dst_tp)
        _write_jsonl(orig_split_path, base_rows + verified_rows)
        if is_new_branch:
            shutil.copy2(cand_tree_spec_path, tree_spec_path)
        if is_new_branch or lv == "L3C":
            for fn in ("root.codirouter", "root_k0.codirouter"):
                src = cand_rt_dir / fn
                if src.is_file():
                    shutil.copy2(src, rt_dir / fn)
            shutil.copy2(cand_router_cal_path, split_dir / "router_cal.jsonl")
            run_epistemic_calibration(
                project_dir=pdir, base_model=base_model, bacodi_path=bacodi_path, device_index=dev_idx
            )
        store.mark_consolidated([str(b["id"]) for b in branch_items], cycle_id)

        if auto_hotswap and live_server_url:
            try:
                hs_tp = _http_json(
                    f"{live_server_url.rstrip('/')}/v1/toolpacks/hotswap",
                    method="POST",
                    payload={"branch_name": branch, "path": str(dst_tp.resolve())},
                    api_key=live_api_key,
                    timeout=15.0,
                )
                hs_rt = None
                if is_new_branch or lv == "L3C":
                    hs_rt = _http_json(
                        f"{live_server_url.rstrip('/')}/v1/router/reload",
                        method="POST",
                        payload={
                            "router": str((rt_dir / "root.codirouter").resolve()),
                            "k0_router": str((rt_dir / "root_k0.codirouter").resolve()),
                            "epistemic_cal": str((rt_dir / "epistemic_cal.npz").resolve()),
                        },
                        api_key=live_api_key,
                        timeout=15.0,
                    )
                hotswap_result = {"performed": True, "toolpack": hs_tp, "router": hs_rt}
            except Exception as exc:
                hotswap_result = {"performed": False, "error": str(exc)}
    _tp('hecho=1 total=1 unidad=pasos detalle="Ciclo de sueño completado"')

    record = {
        "cycle_id": cycle_id,
        "cycle_idx": cycle_idx,
        "timestamp": time.time(),
        "duration_s": round(time.time() - t0, 1),
        "level": lv,
        "branch": branch,
        "pack_mode": b_mode,
        "n_verified": len(verified_rows),
        "eta": round(effective_eta, 3),
        "approved": gate["approved"],
        "gate": gate,
        "hotswap": hotswap_result,
        "candidate_path": str(cand_tp),
    }
    store.append_history(record)
    _tp(f'resultado="{"ok" if gate["approved"] else "ok (rollback por compuerta)"} sleep-{lv.lower()} ({branch}): {gate["reason"]}"')
    return record


# ---------------------------------------------------------------------------
# CLI entrypoint (invoked by CODI Studio jobs and standalone scripts)
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="CODI Sleep Consolidator (Dream–Consolidate–Swap) & Epistemic Calibration")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate", help="Calibrate Pure Mondrian Dual k=0/k=4 epistemic_cal.npz")
    p_cal.add_argument("--project-dir", required=True)
    p_cal.add_argument("--base", required=True)
    p_cal.add_argument("--bacodi", required=True)
    p_cal.add_argument("--device-index", type=int, default=0)
    p_cal.add_argument("--max-per-class", type=int, default=150)
    p_cal.add_argument("--conformal-alpha", type=float, default=0.05)
    p_cal.add_argument("--abtt-k", type=int, default=2)
    p_cal.add_argument("--no-modality-3d", action="store_true", default=False)

    p_at = sub.add_parser("autotune", help="Level 0 online unlabeled auto-recalibration (Appendix B.6 + Theorem 4)")
    p_at.add_argument("--project-dir", required=True)
    p_at.add_argument("--base", required=True)
    p_at.add_argument("--bacodi", required=True)
    p_at.add_argument("--device-index", type=int, default=0)
    p_at.add_argument("--eta", type=float, default=0.25)
    p_at.add_argument("--alpha-fwer", type=float, default=0.05)
    p_at.add_argument("--conformal-alpha", type=float, default=0.05)
    p_at.add_argument("--abtt-k", type=int, default=2)

    p_sl = sub.add_parser("sleep", help="Run a Dream–Consolidate–Swap cycle (L1 | L2 | L3C | L3D)")
    p_sl.add_argument("--project-dir", required=True)
    p_sl.add_argument("--base", required=True)
    p_sl.add_argument("--bacodi", required=True)
    p_sl.add_argument("--level", choices=["L1", "L2", "L3C", "L3D"], default="L2")
    p_sl.add_argument("--branch", default="")
    p_sl.add_argument("--new-branch-description", default="")
    p_sl.add_argument("--new-branch-mode", choices=["tool", "knowledge"], default="knowledge")
    p_sl.add_argument("--eta", type=float, default=0.20)
    p_sl.add_argument("--alpha-fwer", type=float, default=0.05)
    p_sl.add_argument("--epochs", type=float, default=3.0)
    p_sl.add_argument("--lr", type=float, default=2e-4)
    p_sl.add_argument("--device", default="cuda:0")
    p_sl.add_argument("--allow-small-sample", action="store_true", default=True)
    p_sl.add_argument("--strict-mcnemar", action="store_true", default=False)
    p_sl.add_argument("--no-hotswap", action="store_true", default=False)
    p_sl.add_argument("--live-server-url", default="")
    p_sl.add_argument("--live-api-key", default="")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "calibrate":
        out = run_epistemic_calibration(
            project_dir=args.project_dir,
            base_model=args.base,
            bacodi_path=args.bacodi,
            device_index=args.device_index,
            max_per_class=args.max_per_class,
            conformal_alpha=args.conformal_alpha,
            abtt_k=args.abtt_k,
            enable_modality_3d=not bool(args.no_modality_3d),
        )
        print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)
        return 0

    if args.cmd == "autotune":
        out = run_epistemic_autotune(
            project_dir=args.project_dir,
            base_model=args.base,
            bacodi_path=args.bacodi,
            device_index=args.device_index,
            eta=args.eta,
            alpha_fwer=args.alpha_fwer,
            conformal_alpha=args.conformal_alpha,
            abtt_k=args.abtt_k,
        )
        print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)
        return 0

    out = run_sleep_cycle(
        project_dir=args.project_dir,
        base_model=args.base,
        bacodi_path=args.bacodi,
        level=args.level,
        branch=args.branch,
        new_branch_description=args.new_branch_description,
        new_branch_mode=args.new_branch_mode,
        eta=args.eta,
        alpha_fwer=args.alpha_fwer,
        epochs=args.epochs,
        lr=args.lr,
        device=args.device,
        allow_small_sample=not bool(args.strict_mcnemar),
        auto_hotswap=not bool(args.no_hotswap),
        live_server_url=args.live_server_url,
        live_api_key=args.live_api_key,
        python_exe=sys.executable,
    )
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)
    return 0 if not out.get("error") else 1


if __name__ == "__main__":
    raise SystemExit(main())

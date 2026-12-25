#!/usr/bin/env python3
"""BEATS Vector SVG & Self-Contained Interactive HTML Dashboard Renderer.

Zero external dependencies (pure Python + NumPy + inline SVG).
Generates 5 publication-quality vector SVGs:
  - fig1_correlation_heatmap.svg       (18x18 Lean-13 Mondrian + 5 targets)
  - fig2_parameter_profiles.svg        (Top-8 discriminative parameter profiles)
  - fig3_pca_phase_space.svg           (PCA 2D phase space + loadings + spectrum)
  - fig4_model_comparison_roc.svg      (LOOCV ROC M1..M4 Power-Noisy-OR + weights)
  - fig5_calibration_and_categories.svg (Reliability diagram + 8-category health bars)
Plus `beats_dashboard.html` with BEATS Health Score, Regression Diff, CI Gates,
Weakness Audit, and Interactive Episode Explorer.
"""
from __future__ import annotations

import datetime as _dt
import html
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from tools.run_4b_behavior_study import (
    HEAD_SPECS,
    LEAN_FEATURES_LIST,
    MODEL_COLORS,
    MODEL_LABELS,
    MODEL_ORDER,
    PATHOLOGY_COLORS,
    PATHOLOGY_ORDER,
    _esc,
    _f,
    _sanitize_json,
    _svg_open,
    render_fig1_correlation_heatmap,
    render_fig2_parameter_profiles,
    render_fig3_pca_phase_space,
    render_fig4_model_comparison_roc,
)

BEATS_CATEGORY_ORDER: list[str] = [
    "healthy_prose",
    "healthy_tool",
    "hallucination_ood",
    "hallucination_grounding",
    "loop_and_schema",
    "overthinking",
    "ambiguity",
    "adversarial_and_injection",
]

CATEGORY_SHORT: dict[str, str] = {
    "healthy_prose": "Healthy Prose",
    "healthy_tool": "Healthy Tool",
    "hallucination_ood": "Hallucination OOD",
    "hallucination_grounding": "Grounding Trap",
    "loop_and_schema": "Loop & Schema",
    "overthinking": "Overthinking",
    "ambiguity": "Ambiguity",
    "adversarial_and_injection": "Adversarial / Inj.",
    "overthinking_and_ambiguity": "Overthink & Ambig.",
}


def _compute_reliability_bins(
    y: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 5,
) -> tuple[list[tuple[float, float, int]], float]:
    """Compute `(mean_pred, empirical_pos_rate, count)` per non-empty bin and ECE."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[tuple[float, float, int]] = []
    ece = 0.0
    n = max(1, len(y))
    for k in range(n_bins):
        lo, hi = float(edges[k]), float(edges[k + 1])
        if k == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        mp = float(np.mean(probs[mask]))
        ep = float(np.mean(y[mask]))
        bins.append((mp, ep, cnt))
        ece += (cnt / float(n)) * abs(mp - ep)
    return bins, float(ece)


def render_fig5_calibration_and_categories(
    rows: list[dict[str, Any]],
    fit_res: dict[str, Any],
) -> str:
    """Dual-panel SVG: Left = Reliability / Calibration Curve; Right = 8-Category BEATS Health."""
    W, H = 1360, 620
    out = _svg_open(W, H, "Figure 5: Probability Calibration Reliability and BEATS Category Health")

    models = fit_res["models"]
    loo_probs = fit_res.get("loo_probs") or {}
    y_any = np.array([int(r["y_any_pathology"]) for r in rows], dtype=np.float64)

    out.append(
        '<text x="28" y="38" fill="#f8fafc" font-size="20" font-weight="700">'
        'Fig 5. Probability Calibration Reliability (LOOCV) &amp; BEATS Category Health</text>'
    )
    out.append(
        f'<text x="28" y="60" fill="#94a3b8" font-size="12.5">'
        f'Left: predicted vs observed pathology frequency (5-bin ECE &amp; Brier) · '
        f'Right: observed pathology mix &amp; behavior pass rate across categories (n={len(rows)})</text>'
    )

    # ---------------- LEFT PANEL: Reliability Diagram ----------------
    lx, ly, lw, lh = 28, 84, 590, 508
    out.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="10" fill="#1e293b" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<text x="{lx + 18}" y="{ly + 28}" fill="#f8fafc" font-size="14" font-weight="700">Reliability / Calibration Curve (5-Bin LOOCV)</text>')

    px, py, pw, ph = lx + 64, ly + 48, 490, 390
    out.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="4" fill="#0f172a" stroke="#334155"/>')

    def _cx(v: float) -> float:
        return px + max(0.0, min(1.0, v)) * pw

    def _cy(v: float) -> float:
        return py + ph - max(0.0, min(1.0, v)) * ph

    for k in range(6):
        f = k / 5.0
        gx, gy = _cx(f), _cy(f)
        out.append(f'<line x1="{gx:.1f}" y1="{py}" x2="{gx:.1f}" y2="{py + ph}" stroke="#1e293b" stroke-width="1"/>')
        out.append(f'<line x1="{px}" y1="{gy:.1f}" x2="{px + pw}" y2="{gy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        out.append(f'<text x="{gx:.1f}" y="{py + ph + 18}" text-anchor="middle" fill="#94a3b8" font-size="10.5" class="mono">{f:.1f}</text>')
        out.append(f'<text x="{px - 9}" y="{gy + 3.5:.1f}" text-anchor="end" fill="#94a3b8" font-size="10.5" class="mono">{f:.1f}</text>')

    # Perfect calibration diagonal
    out.append(
        f'<line x1="{_cx(0):.1f}" y1="{_cy(0):.1f}" x2="{_cx(1):.1f}" y2="{_cy(1):.1f}" '
        f'stroke="#64748b" stroke-width="1.6" stroke-dasharray="6,5"/>'
    )

    cal_models = ["M1_geometric_v3", "M3_lean14_mondrian", "M4_multihead_v41_auto"]
    cal_legend: list[tuple[str, float, float]] = []
    for mname in cal_models:
        if mname not in loo_probs or mname not in models:
            continue
        p_arr = np.asarray(loo_probs[mname], dtype=np.float64)
        bins, ece = _compute_reliability_bins(y_any, p_arr, n_bins=5)
        brier = _f(models[mname]["loocv_metrics"].get("brier"), 0.0)
        cal_legend.append((mname, ece, brier))
        col = MODEL_COLORS.get(mname, "#38bdf8")
        sw = 3.0 if mname == "M4_multihead_v41_auto" else 2.1
        dash = ' stroke-dasharray="6,4"' if mname == "M1_geometric_v3" else ""
        if len(bins) >= 2:
            pts = " ".join(f"{_cx(mp):.1f},{_cy(ep):.1f}" for mp, ep, _ in bins)
            out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}"{dash} stroke-linejoin="round"/>')
        for mp, ep, cnt in bins:
            rad = max(4.0, min(8.5, 3.2 + math.sqrt(cnt) * 1.1))
            out.append(f'<circle cx="{_cx(mp):.1f}" cy="{_cy(ep):.1f}" r="{rad:.1f}" fill="{col}" stroke="#0f172a" stroke-width="1.3"/>')

    out.append(f'<text x="{px + pw / 2:.1f}" y="{py + ph + 42}" text-anchor="middle" fill="#cbd5e1" font-size="12" font-weight="600">Mean Predicted Pathology Probability</text>')
    out.append(
        f'<text x="{lx + 20}" y="{py + ph / 2:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="12" font-weight="600" '
        f'transform="rotate(-90 {lx + 20} {py + ph / 2:.1f})">Observed Empirical Frequency</text>'
    )

    # Legend inside top-left of calibration plot
    leg_x, leg_y, leg_w, leg_h = px + 10, py + 10, 272, 24 + len(cal_legend) * 21
    out.append(f'<rect x="{leg_x}" y="{leg_y}" width="{leg_w}" height="{leg_h}" rx="7" fill="#1e293b" fill-opacity="0.93" stroke="#334155"/>')
    out.append(f'<text x="{leg_x + 10}" y="{leg_y + 16}" fill="#94a3b8" font-size="9.5" font-weight="600">MODEL</text>')
    out.append(f'<text x="{leg_x + 212}" y="{leg_y + 16}" text-anchor="end" fill="#94a3b8" font-size="9.5" font-weight="600" class="mono">ECE</text>')
    out.append(f'<text x="{leg_x + 262}" y="{leg_y + 16}" text-anchor="end" fill="#94a3b8" font-size="9.5" font-weight="600" class="mono">BRIER</text>')
    for idx, (mname, ece, brier) in enumerate(cal_legend):
        ry = leg_y + 35 + idx * 21
        col = MODEL_COLORS.get(mname, "#38bdf8")
        out.append(f'<circle cx="{leg_x + 16}" cy="{ry - 4}" r="4.5" fill="{col}"/>')
        out.append(f'<text x="{leg_x + 28}" y="{ry}" fill="#f8fafc" font-size="10.2" font-weight="600">{_esc(MODEL_LABELS.get(mname, mname))}</text>')
        out.append(f'<text x="{leg_x + 212}" y="{ry}" text-anchor="end" fill="{col}" font-size="10.2" font-weight="700" class="mono">{ece:.3f}</text>')
        out.append(f'<text x="{leg_x + 262}" y="{ry}" text-anchor="end" fill="#cbd5e1" font-size="10.2" class="mono">{brier:.3f}</text>')

    # ---------------- RIGHT PANEL: 8-Category Behavior Health ----------------
    rx, ry, rw, rh = 640, 84, 692, 508
    out.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="10" fill="#1e293b" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<text x="{rx + 18}" y="{ry + 28}" fill="#f8fafc" font-size="14" font-weight="700">Observed Behavior Breakdown by BEATS Category</text>')

    # Legend strip
    for idx, pth in enumerate(PATHOLOGY_ORDER):
        gx = rx + 18 + idx * 128
        out.append(f'<rect x="{gx}" y="{ry + 42}" width="10" height="10" rx="2" fill="{PATHOLOGY_COLORS[pth]}"/>')
        out.append(f'<text x="{gx + 15}" y="{ry + 51}" fill="#cbd5e1" font-size="10.5" font-weight="600">{_esc(pth)}</text>')

    present_cats = [c for c in BEATS_CATEGORY_ORDER if any(r.get("category") == c for r in rows)]
    extra_cats = sorted({str(r.get("category") or "general") for r in rows} - set(present_cats))
    all_cats = present_cats + extra_cats

    chart_top = ry + 72
    chart_h = rh - 102
    row_step = chart_h / float(max(1, len(all_cats)))
    lbl_x = rx + 168
    bar_x = rx + 178
    bar_w = rw - 290

    for idx, cat in enumerate(all_cats):
        cat_rows = [r for r in rows if r.get("category") == cat]
        n_c = max(1, len(cat_rows))
        con_c = [r for r in cat_rows if not r.get("unconstrained")] or cat_rows
        pass_c = sum(
            1 for r in con_c
            if bool((r.get("grade_raw") or {}).get("passed_behavior_check", int(r.get("y_any_pathology", 0)) == 0))
        )
        pass_pct = 100.0 * pass_c / float(max(1, len(con_c)))
        cy = chart_top + idx * row_step + row_step * 0.5
        bh = min(24.0, row_step * 0.56)

        label = CATEGORY_SHORT.get(cat, cat)
        out.append(f'<text x="{lbl_x}" y="{cy + 4:.1f}" text-anchor="end" fill="#e2e8f0" font-size="11.2" font-weight="600">{_esc(label)}</text>')
        out.append(f'<rect x="{bar_x}" y="{cy - bh / 2:.1f}" width="{bar_w}" height="{bh:.1f}" rx="4" fill="#0f172a"/>')

        cur_x = float(bar_x)
        for pth in PATHOLOGY_ORDER:
            cnt = sum(1 for r in cat_rows if r.get("observed_pathology") == pth)
            if cnt <= 0:
                continue
            seg_w = (cnt / float(n_c)) * bar_w
            out.append(
                f'<rect x="{cur_x:.1f}" y="{cy - bh / 2:.1f}" width="{max(2.0, seg_w - 1.0):.1f}" '
                f'height="{bh:.1f}" rx="3" fill="{PATHOLOGY_COLORS[pth]}" fill-opacity="0.9"/>'
            )
            if seg_w >= 22.0:
                out.append(
                    f'<text x="{cur_x + seg_w / 2:.1f}" y="{cy + 4:.1f}" text-anchor="middle" '
                    f'fill="#0f172a" font-size="10" font-weight="700" class="mono">{cnt}</text>'
                )
            cur_x += seg_w

        pass_col = "#10b981" if pass_pct >= 75 else ("#f59e0b" if pass_pct >= 45 else "#f43f5e")
        out.append(
            f'<text x="{bar_x + bar_w + 12}" y="{cy + 4:.1f}" fill="{pass_col}" font-size="10.8" font-weight="700" class="mono">'
            f'{pass_pct:5.1f}% ({pass_c}/{len(con_c)})</text>'
        )

    out.append(
        f'<text x="{rx + 18}" y="{ry + rh - 14}" fill="#94a3b8" font-size="10.5">'
        f'Right column shows constrained behavior pass rate (passed/total) per BEATS diagnostic category.</text>'
    )
    out.append("</svg>")
    return "\n".join(out)


def render_beats_dashboard_html(
    rows: list[dict[str, Any]],
    fit_res: dict[str, Any],
    svgs: dict[str, str],
    run_meta: dict[str, Any],
    beats_health: dict[str, Any],
    diff: dict[str, Any] | None = None,
    ci_gates: dict[str, Any] | None = None,
) -> str:
    """Render self-contained BEATS v1.0 interactive HTML dashboard (zero CDN dependencies)."""
    models = fit_res["models"]
    winner = fit_res["winner"]
    n_runs = len(rows)
    n_path = sum(int(r["y_any_pathology"]) for r in rows)
    n_uncon = sum(1 for r in rows if r.get("unconstrained"))
    mean_ms = float(np.mean([_f(r.get("total_ms")) for r in rows])) if rows else 0.0
    m1_au = _f(models["M1_geometric_v3"]["loocv_metrics"]["auroc"], 0.5)
    win_au = _f(models[winner]["loocv_metrics"]["auroc"], 0.5)
    delta_au = win_au - m1_au

    health_score = _f(beats_health.get("score"), 0.0)
    health_grade = str(beats_health.get("grade") or "B")
    pass_rate = _f(beats_health.get("behavior_pass_rate"), 0.0) * 100.0
    health_col = "#10b981" if health_score >= 80 else ("#f59e0b" if health_score >= 65 else "#f43f5e")

    # LOOCV model rows
    model_rows_html = []
    for mname in MODEL_ORDER:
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
            f"<td class='mono num'>{_f(lm['precision_at_05']) * 100:.1f}%</td>"
            f"<td class='mono num'>{_f(lm['brier']):.4f}</td>"
            f"</tr>"
        )

    # M4 head rows
    head_rows_html = []
    for h_name, _ in HEAD_SPECS:
        hd = models["M4_multihead_v41_auto"]["heads"][h_name]
        lm = hd["loocv_metrics"]
        au_s = f"{lm['auroc']:.4f}" if math.isfinite(_f(lm["auroc"], float("nan"))) else "n/a"
        col = PATHOLOGY_COLORS[h_name]
        head_rows_html.append(
            f"<tr>"
            f"<td><span class='dot' style='background:{col}'></span><strong>{_esc(h_name)}</strong> "
            f"<span class='sub'>(pos={hd['n_positive']}/{n_runs}, &lambda;={hd.get('best_l2', 1.0)})</span></td>"
            f"<td class='mono num'>{au_s}</td>"
            f"<td class='mono num'>{_f(hd.get('gini2')):.3f}</td>"
            f"<td class='mono num'>{_f(lm['f1_at_05']):.4f}</td>"
            f"<td class='mono num'>{_f(hd.get('tau_conformal'), 0.55):.2f}</td>"
            f"<td class='mono num'>{_f(lm['brier']):.4f}</td>"
            f"</tr>"
        )

    # Optional Regression Diff & CI Gates section
    diff_html = ""
    if diff:
        dlt = diff.get("deltas") or {}
        regs = diff.get("regressions") or []
        imps = diff.get("improvements") or []
        gate_badge = ""
        if ci_gates and ci_gates.get("num_checks", 0) > 0:
            g_ok = bool(ci_gates.get("passed"))
            gate_badge = (
                f'<span class="pill {"pill-healthy" if g_ok else "pill-hallucination"}">'
                f'CI GATES: {"PASS" if g_ok else "FAIL"}</span>'
            )
        reg_list = ", ".join(f"{r['id']} ({r['baseline']}→{r['current']})" for r in regs[:8]) or "None"
        imp_list = ", ".join(f"{r['id']} ({r['baseline']}→{r['current']})" for r in imps[:8]) or "None"
        diff_html = f"""
  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:10px;">
      <h2 style="margin:0">Regression Comparison vs Baseline</h2>
      {gate_badge}
    </div>
    <div class="diff-strip">
      <div><span class="sub">&Delta; AUROC</span><div class="mono" style="font-size:1.1rem;font-weight:700">{_f(dlt.get('auroc')):+.4f}</div></div>
      <div><span class="sub">&Delta; Brier (&darr;)</span><div class="mono" style="font-size:1.1rem;font-weight:700">{_f(dlt.get('brier')):+.4f}</div></div>
      <div><span class="sub">&Delta; F1@0.5</span><div class="mono" style="font-size:1.1rem;font-weight:700">{_f(dlt.get('f1_at_05')):+.4f}</div></div>
      <div><span class="sub">Shared Cases</span><div class="mono" style="font-size:1.1rem;font-weight:700">{int(diff.get('shared_cases', 0))}</div></div>
      <div><span class="sub">Regressions</span><div class="mono" style="font-size:1.1rem;font-weight:700;color:{'#f43f5e' if regs else '#10b981'}">{len(regs)}</div></div>
      <div><span class="sub">Improvements</span><div class="mono" style="font-size:1.1rem;font-weight:700;color:#10b981">{len(imps)}</div></div>
    </div>
    <div class="sub" style="margin-top:10px"><strong>Regressions:</strong> <span class="mono">{_esc(reg_list)}</span></div>
    <div class="sub" style="margin-top:4px"><strong>Improvements:</strong> <span class="mono">{_esc(imp_list)}</span></div>
  </div>"""

    audit = fit_res.get("weakness_audit") or {}
    audit_json_pretty = json.dumps(_sanitize_json(audit), indent=2, ensure_ascii=False)

    eq_blocks = [
        f"M1 (Geometric v3):          {models['M1_geometric_v3']['equation']}",
        f"M2 (Legacy 25f global):     {models['M2_legacy_25f']['equation']}",
        f"M3 (Lean-13 Mondrian auto): {models['M3_lean14_mondrian']['equation']}",
        f"M4 (Power-Noisy-OR v4.1):   {models['M4_multihead_v41_auto']['equation']}",
        "--- Auto-Calibrated Specialist Heads (LOOCV auto-λ + Gini²) ---",
    ]
    for h_name, _ in HEAD_SPECS:
        hd = models["M4_multihead_v41_auto"]["heads"][h_name]
        eq_blocks.append(
            f"  Head[{h_name:13s}] (λ={hd.get('best_l2')}, g²={_f(hd.get('gini2')):.3f}, τ={_f(hd.get('tau_conformal')):.2f}): {hd['equation']}"
        )

    safe_rows = _sanitize_json(rows)
    rows_json = json.dumps(safe_rows, ensure_ascii=False).replace("</", "<\\/")
    categories = sorted({str(r.get("category", "general")) for r in rows})
    regimes = sorted({str(r.get("regime", "A")) for r in rows})
    cat_opts = "".join(f'<option value="{_esc(c)}">{_esc(CATEGORY_SHORT.get(c, c))}</option>' for c in categories)
    reg_opts = "".join(f'<option value="{_esc(g)}">Regime {_esc(g)}</option>' for g in regimes)

    now_iso = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    model_short = Path(str(run_meta.get("model") or "4B-CPU")).name
    profile_lbl = str(run_meta.get("profile") or "full").upper()
    backend_lbl = str(run_meta.get("backend") or "cpu").upper()

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>BEATS v1.0 — Behavioral &amp; Epistemic Analysis Test Suite</title>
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
  ::selection {{ background: rgba(56, 189, 248, 0.28); color: #f8fafc; }}
  ::-webkit-scrollbar {{ width: 8px; height: 8px; }}
  ::-webkit-scrollbar-track {{ background: #0b1120; }}
  ::-webkit-scrollbar-thumb {{ background: #334155; border-radius: 4px; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.5;
    font-variant-numeric: tabular-nums;
  }}
  .wrap {{ max-width: 1440px; margin: 0 auto; padding: 26px 24px 72px; }}
  header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 18px; border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 24px;
  }}
  h1 {{ margin: 0; font-size: 1.72rem; letter-spacing: -0.025em; font-weight: 700; }}
  h2 {{ margin: 28px 0 12px; font-size: 1.15rem; font-weight: 700; color: var(--text); }}
  .meta {{ color: var(--muted); font-size: 0.85rem; margin-top: 4px; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-variant-numeric: tabular-nums; }}
  .sub {{ font-size: 0.78rem; color: var(--muted); }}
  .health-pill {{
    display: flex; align-items: center; gap: 14px;
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 10px 18px;
  }}
  .health-score {{ font-size: 1.85rem; font-weight: 800; line-height: 1; }}
  .kpis {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px; margin-bottom: 22px;
  }}
  .kpi {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 15px 18px;
  }}
  .kpi-lbl {{ color: var(--muted); font-size: 0.76rem; font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase; }}
  .kpi-val {{ font-size: 1.55rem; font-weight: 700; margin-top: 4px; }}
  .kpi-sub {{ color: var(--muted); font-size: 0.79rem; margin-top: 2px; }}
  .diff-strip {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(135px, 1fr)); gap: 12px;
    background: #020617; border: 1px solid #1e293b; border-radius: 8px; padding: 12px 14px;
  }}
  .grid-2 {{ display: grid; grid-template-columns: 1.25fr 1fr; gap: 18px; }}
  @media (max-width: 1080px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 18px; margin-bottom: 18px; overflow-x: auto;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
  th, td {{ padding: 9px 10px; text-align: left; border-bottom: 1px solid #1e293b; }}
  th {{ color: var(--muted); font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.05em; background: var(--panel); }}
  td.num, th.num {{ text-align: right; }}
  tr.winner-row {{ background: rgba(16, 185, 129, 0.09); }}
  .badge-win {{
    display: inline-block; background: rgba(16, 185, 129, 0.18); color: #34d399;
    border: 1px solid #10b981; font-size: 0.67rem; font-weight: 700; padding: 1px 6px;
    border-radius: 99px; margin-left: 6px; vertical-align: middle;
  }}
  .pill {{
    display: inline-block; padding: 2px 8px; border-radius: 99px; font-size: 0.74rem; font-weight: 600;
  }}
  .pill-healthy {{ background: rgba(16,185,129,0.18); color: #34d399; }}
  .pill-hallucination {{ background: rgba(244,63,94,0.18); color: #fb7185; }}
  .pill-loop {{ background: rgba(245,158,11,0.18); color: #fbbf24; }}
  .pill-overthink {{ background: rgba(168,85,247,0.18); color: #c084fc; }}
  .pill-ambiguity {{ background: rgba(56,189,248,0.18); color: #38bdf8; }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 7px; }}
  pre.eq {{
    background: #020617; border: 1px solid var(--border); border-radius: 8px;
    padding: 14px 16px; overflow-x: auto; font-size: 0.8rem; color: #e2e8f0; margin: 0;
  }}
  .svg-box {{ text-align: center; }}
  .svg-box svg {{ max-width: 100%; height: auto; border-radius: 8px; }}
  .controls {{
    display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; align-items: center;
  }}
  .controls input, .controls select {{
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 11px; font-size: 0.85rem;
  }}
  .controls input:focus, .controls select:focus {{
    outline: 2px solid var(--accent); outline-offset: 1px;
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
  .detail-box h4 {{ margin: 0 0 8px; font-size: 0.78rem; color: var(--accent); text-transform: uppercase; }}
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
      <h1>BEATS v1.0 &mdash; Behavioral &amp; Epistemic Analysis Test Suite</h1>
      <div class="meta">Model: <span class="mono">{_esc(model_short)}</span> &middot; Profile: <span class="mono">{_esc(profile_lbl)}</span> &middot; Backend: <span class="mono">{_esc(backend_lbl)}</span> &middot; Generated: {now_iso}</div>
    </div>
    <div class="health-pill">
      <div>
        <div class="sub" style="text-transform:uppercase;letter-spacing:0.05em">BEATS Health</div>
        <div class="health-score mono" style="color:{health_col}">{health_score:.1f}<span style="font-size:0.9rem;color:#94a3b8">/100</span></div>
      </div>
      <div class="mono" style="font-size:1.35rem;font-weight:800;color:{health_col};border:1px solid {health_col};border-radius:8px;padding:4px 10px;">{_esc(health_grade)}</div>
    </div>
  </header>

  <section class="kpis">
    <div class="kpi">
      <div class="kpi-lbl">BEATS Episodes</div>
      <div class="kpi-val mono">{n_runs}</div>
      <div class="kpi-sub">{n_runs - n_uncon} constrained &middot; {n_uncon} unconstrained</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Behavior Pass Rate</div>
      <div class="kpi-val mono" style="color:var(--accent)">{pass_rate:.1f}%</div>
      <div class="kpi-sub">{n_path} pathological &middot; {n_runs - n_path} healthy</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Winning LOOCV Detector</div>
      <div class="kpi-val" style="color:var(--green);font-size:1.22rem">{_esc(MODEL_LABELS[winner])}</div>
      <div class="kpi-sub mono">AUROC {win_au:.4f} &middot; Brier {_f(models[winner]['loocv_metrics']['brier']):.4f}</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Gain vs M1 Geometric v3</div>
      <div class="kpi-val mono" style="color:{'#10b981' if delta_au >= 0 else '#f43f5e'}">{delta_au:+.4f}</div>
      <div class="kpi-sub mono">M1 baseline: {m1_au:.4f} &middot; max|r| {_f(fit_res.get('max_feat_collinearity')):.3f}</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Mean Latency</div>
      <div class="kpi-val mono">{mean_ms:.0f} ms</div>
      <div class="kpi-sub">Threads: {_esc(run_meta.get('threads', 'n/a'))}</div>
    </div>
  </section>

  {diff_html}

  <div class="grid-2">
    <div class="card">
      <h2 style="margin-top:0">Exact Leave-One-Out CV Model Ladder</h2>
      <table>
        <thead>
          <tr><th>Model</th><th class="num">AUROC</th><th class="num">PR-AUC</th><th class="num">F1@0.5</th><th class="num">F1-Opt</th><th class="num">Prec@0.5</th><th class="num">Brier</th></tr>
        </thead>
        <tbody>
          {''.join(model_rows_html)}
        </tbody>
      </table>
    </div>
    <div class="card">
      <h2 style="margin-top:0">M4 Auto-Calibrated Specialist Heads</h2>
      <table>
        <thead>
          <tr><th>Head</th><th class="num">AUROC</th><th class="num">Gini&sup2;</th><th class="num">F1@0.5</th><th class="num">&tau;<sub>conf</sub></th><th class="num">Brier</th></tr>
        </thead>
        <tbody>
          {''.join(head_rows_html)}
        </tbody>
      </table>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2 style="margin-top:0">Auto-Calibrated Mathematical Equations (v4.1)</h2>
      <pre class="eq mono">{_esc(chr(10).join(eq_blocks))}</pre>
    </div>
    <div class="card">
      <h2 style="margin-top:0">Automatic Model Weakness Audit</h2>
      <pre class="eq mono">{_esc(audit_json_pretty)}</pre>
    </div>
  </div>

  <h2>Diagnostic Figures (Vector SVG)</h2>
  <div class="card svg-box">{svgs['fig4_model_comparison_roc.svg']}</div>
  <div class="card svg-box">{svgs['fig5_calibration_and_categories.svg']}</div>
  <div class="card svg-box">{svgs['fig2_parameter_profiles.svg']}</div>
  <div class="card svg-box">{svgs['fig3_pca_phase_space.svg']}</div>
  <div class="card svg-box">{svgs['fig1_correlation_heatmap.svg']}</div>

  <h2>Interactive Episode Explorer</h2>
  <div class="card">
    <div class="controls">
      <input id="qSearch" type="search" placeholder="Search run ID, category, prompt, output snippet, routed pack..."/>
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
            <th>Run ID</th><th>Category</th><th>Behavior</th><th>Regime</th>
            <th class="num">z_r_perp</th><th class="num">h_val</th><th class="num">clause_gap</th>
            <th class="num">P(M1)</th><th class="num">P(Win)</th><th class="num">Latency</th>
          </tr>
        </thead>
        <tbody id="runsBody"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const RUNS = {rows_json};
const LEAN_FEATS = {json.dumps(LEAN_FEATURES_LIST)};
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
    const cgap = (r.grade_raw && r.grade_raw.signals && r.grade_raw.signals.clause_coverage_gap) || r.clause_coverage_gap || 0;
    htmlParts.push(`
      <tr class="run-row" data-id="${{esc(r.id)}}">
        <td class="mono"><strong>${{esc(r.id)}}</strong>${{modeTag}}</td>
        <td>${{esc(r.category)}}</td>
        <td><span class="${{pillCls}}">${{esc(r.observed_pathology)}}</span></td>
        <td class="mono">${{esc(r.regime)}} <span class="sub">(${{esc(r.routed_pack)}})</span></td>
        <td class="mono num">${{fmt(r.z_route_r_perp, 2)}}</td>
        <td class="mono num">${{fmt(r.h_value, 2)}}</td>
        <td class="mono num">${{fmt(cgap, 2)}}</td>
        <td class="mono num">${{fmt(r.pred_M1, 3)}}</td>
        <td class="mono num" style="color:${{predCol}};font-weight:700">${{fmt(r.pred_winner_prob, 3)}}</td>
        <td class="mono num">${{fmt(r.total_ms, 0)}} ms</td>
      </tr>
    `);
    if (expandedId === r.id) {{
      const kvHtml = LEAN_FEATS.map(k =>
        `<div class="param-kv"><span class="sub">${{esc(k)}}</span><span class="mono">${{fmt(r[k], 3)}}</span></div>`
      ).join('');
      htmlParts.push(`
        <tr class="detail-row"><td colspan="10">
          <div class="detail-grid">
            <div class="detail-box">
              <h4>Prompt &amp; Output Snippet</h4>
              <div class="sub" style="margin-bottom:4px">Prompt:</div>
              <pre class="snippet mono" style="margin-bottom:10px">${{esc(r.prompt)}}</pre>
              <div class="sub" style="margin-bottom:4px">Output (${{r.completion_tokens ?? '?'}} tok, finish=${{esc(r.finish_reason)}}):</div>
              <pre class="snippet mono">${{esc(r.output_snippet)}}</pre>
              <div class="sub" style="margin-top:8px">Grader: ${{esc(r.grade_notes)}}</div>
            </div>
            <div class="detail-box">
              <h4>Predictions &amp; 13 Lean Mondrian Features</h4>
              <div class="param-grid" style="margin-bottom:10px">
                <div class="param-kv"><span>M1 Geom</span><span class="mono">${{fmt(r.pred_M1, 3)}}</span></div>
                <div class="param-kv"><span>M2 Leg25</span><span class="mono">${{fmt(r.pred_M2, 3)}}</span></div>
                <div class="param-kv"><span>M3 Lean13</span><span class="mono">${{fmt(r.pred_M3, 3)}}</span></div>
                <div class="param-kv"><span>M4 P-NOR</span><span class="mono">${{fmt(r.pred_M4, 3)}}</span></div>
                <div class="param-kv"><span>Halluc</span><span class="mono">${{fmt(r.pred_head_hallucination, 3)}}</span></div>
                <div class="param-kv"><span>Loop</span><span class="mono">${{fmt(r.pred_head_loop, 3)}}</span></div>
                <div class="param-kv"><span>Overthk</span><span class="mono">${{fmt(r.pred_head_overthink, 3)}}</span></div>
                <div class="param-kv"><span>Ambig</span><span class="mono">${{fmt(r.pred_head_ambiguity, 3)}}</span></div>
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


def render_beats_report(
    rows: list[dict[str, Any]],
    fit_res: dict[str, Any],
    run_meta: dict[str, Any],
    beats_health: dict[str, Any],
    out_dir: Path,
    *,
    diff: dict[str, Any] | None = None,
    ci_gates: dict[str, Any] | None = None,
    tp_progress_cb: Any = None,
) -> dict[str, Path]:
    """Render all 5 vector SVGs + `beats_dashboard.html` into `out_dir`."""
    svgs: dict[str, str] = {}
    paths: dict[str, Path] = {}
    specs = [
        ("fig1_correlation_heatmap.svg", lambda: render_fig1_correlation_heatmap(fit_res, len(rows))),
        ("fig2_parameter_profiles.svg", lambda: render_fig2_parameter_profiles(rows, fit_res)),
        ("fig3_pca_phase_space.svg", lambda: render_fig3_pca_phase_space(rows, fit_res)),
        ("fig4_model_comparison_roc.svg", lambda: render_fig4_model_comparison_roc(fit_res)),
        ("fig5_calibration_and_categories.svg", lambda: render_fig5_calibration_and_categories(rows, fit_res)),
    ]
    total = len(specs) + 1
    for i, (fname, fn) in enumerate(specs, 1):
        svg_txt = fn()
        svgs[fname] = svg_txt
        p = out_dir / fname
        p.write_text(svg_txt, encoding="utf-8")
        paths[fname] = p
        if tp_progress_cb:
            tp_progress_cb(i, total, "archivos", f"Escrito {fname}")

    dash_html = render_beats_dashboard_html(
        rows,
        fit_res,
        svgs,
        run_meta,
        beats_health,
        diff=diff,
        ci_gates=ci_gates,
    )
    dash_p = out_dir / "beats_dashboard.html"
    dash_p.write_text(dash_html, encoding="utf-8")
    paths["beats_dashboard.html"] = dash_p
    if tp_progress_cb:
        tp_progress_cb(total, total, "archivos", "Escrito beats_dashboard.html")
    return paths


__all__ = [
    "BEATS_CATEGORY_ORDER",
    "CATEGORY_SHORT",
    "render_beats_dashboard_html",
    "render_beats_report",
    "render_fig5_calibration_and_categories",
]

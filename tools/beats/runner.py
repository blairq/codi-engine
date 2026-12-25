#!/usr/bin/env python3
"""BEATS Runner — CPU, CUDA, HTTP, and --from-jsonl diagnostic study executor.

Emits linear `@@TP` progress lines for `testspane-run`, calibrates the v4.1b
Mondrian Power-Noisy-OR model via `EpistemicCalibration.fit_behavioral_model_auto`,
clones `epistemic_cal_beats_v4.npz` (never overwriting the source calibration),
computes optional regression diffs & CI gates, and writes 5 SVGs + `beats_dashboard.html`.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

# Check argv early so CPU / --from-jsonl / HTTP modes NEVER touch CUDA!
def _should_disable_cuda(argv: list[str] | None) -> bool:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if "--from-jsonl" in args_list or "--http-url" in args_list:
        return True
    for i, tok in enumerate(args_list):
        if tok == "--backend" and i + 1 < len(args_list):
            return args_list[i + 1].strip().lower() in ("cpu", "http")
        if tok.startswith("--backend="):
            return tok.split("=", 1)[1].strip().lower() in ("cpu", "http")
    # Default backend is cpu unless --backend cuda is explicitly passed
    return True


if _should_disable_cuda(None):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools.beats.charts import render_beats_report
from tools.beats.compare import compare_summaries, evaluate_ci_gates
from tools.beats.grader import (
    DEFAULT_BEATS_BENCHMARK,
    compute_beats_health_score,
    grade_run,
    load_beats_benchmark,
)
from tools.run_4b_behavior_study import (
    LEAN_FEATURES_LIST,
    PATHOLOGY_ORDER,
    TARGET_LABELS,
    _f,
    _sanitize_json,
    build_telemetry_row,
    fit_all_models,
    normalize_loaded_row,
    tp_emit,
    tp_progress,
)


def _run_http_cases(
    cases: list[dict[str, Any]],
    *,
    http_url: str,
    api_key: str,
    out_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tp_emit('fase=load_model tope=60 detalle="Conectando a servidor CODI HTTP"')
    base = http_url.rstrip("/")
    tp_progress(1, 1, "componentes", f"Endpoint HTTP {base}")

    tp_emit('fase=run_beats tope=1800 detalle="Ejecutando BEATS sobre HTTP"')
    jsonl_path = out_dir / "beats_telemetry.jsonl"
    rows: list[dict[str, Any]] = []
    total_runs = len(cases)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        headers["X-API-Key"] = api_key

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for idx, case in enumerate(cases, 1):
            t0 = time.perf_counter()
            payload = {
                "model": "codi",
                "messages": [{"role": "user", "content": str(case["prompt"])}],
                "max_tokens": int(case.get("max_tokens", 128)),
                "stream": False,
                "include_epistemic": True,
                "enable_thinking": bool(case.get("enable_thinking", False)),
            }
            req = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            dt_ms = (time.perf_counter() - t0) * 1000.0
            choice = (data.get("choices") or [{}])[0]
            text = str((choice.get("message") or {}).get("content") or "")
            usage = data.get("usage") or {}
            cm = data.get("codi_metrics") or {}
            ep = data.get("epistemic_telemetry") or cm.get("epistemic_telemetry") or {}
            res_ns = SimpleNamespace(
                text=text,
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
                finish_reason=str(choice.get("finish_reason") or "stop"),
                ttft_ms=_f(cm.get("ttft_ms"), dt_ms),
                total_ms=_f(cm.get("total_ms"), dt_ms),
                decode_tps=_f(cm.get("decode_tps"), 0.0),
                schema_interventions=int(cm.get("schema_interventions", ep.get("schema_interventions", 0)) or 0),
                schema_interventions_structural=int(
                    cm.get("schema_interventions_structural", ep.get("schema_interventions_structural", 0)) or 0
                ),
            )
            grade = grade_run(case, text, cm, ep, unconstrained=False)
            row = build_telemetry_row(case, res_ns, cm, ep, grade, unconstrained=False)
            row["passed_behavior_check"] = bool(grade.get("passed_behavior_check", False))
            row["clause_coverage_gap"] = float((grade.get("signals") or {}).get("clause_coverage_gap", 0.0))
            rows.append(row)
            fh.write(json.dumps(_sanitize_json(row), ensure_ascii=False) + "\n")
            fh.flush()
            tp_progress(idx, total_runs, "casos", f"{row['id']} -> {row['observed_pathology']} ({row['total_ms']:.0f}ms)")

    return rows, {
        "source": "http_live",
        "backend": "http",
        "http_url": base,
        "jsonl_path": str(jsonl_path),
    }


def _run_native_cases(
    args: argparse.Namespace,
    cases: list[dict[str, Any]],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    backend = str(args.backend or "cpu").strip().lower()
    if backend == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    from codi_runtime import CodiRuntime, ContinuousBatchScheduler

    tp_emit(f'fase=load_model tope=600 detalle="Cargando modelo BEATS ({backend.upper()})"')
    tp_files = sorted(Path(args.toolpacks_dir).glob("*.toolpack")) if Path(args.toolpacks_dir).is_dir() else []
    total_load = 1 + len(tp_files) + 2
    done_load = 0

    t_load0 = time.perf_counter()
    rt_kwargs: dict[str, Any] = {
        "model_path": args.model,
        "tokenizer": args.tokenizer,
        "backend": backend,
        "max_slots": 1,
        "max_context": 2048,
    }
    if backend == "cpu":
        rt_kwargs["lib_path"] = args.lib
        rt_kwargs["threads"] = int(args.threads)
    else:
        rt_kwargs["device"] = int(getattr(args, "device", 0) or 0)

    rt = CodiRuntime(**rt_kwargs)
    done_load += 1
    tp_progress(done_load, total_load, "componentes", f"Runtime {backend.upper()} abierto ({Path(args.model).name})")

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

        cal_path = Path(args.epistemic_cal) if args.epistemic_cal else None
        if cal_path and cal_path.is_file():
            rt.load_epistemic_calibration(cal_path)
        done_load += 1
        tp_progress(done_load, total_load, "componentes", f"Calibración cargada ({cal_path.name if cal_path else 'auto'})")
        load_sec = time.perf_counter() - t_load0

        tp_emit(f'fase=run_beats tope=3600 detalle="Ejecutando BEATS ({args.profile}) en {backend.upper()}"')
        total_runs = sum(2 if c.get("test_unconstrained_loop") else 1 for c in cases)
        sched = ContinuousBatchScheduler(
            rt,
            banach_tau=0.70,
            enable_session_cache=False,
            enable_live_pathology_stop=bool(args.live_early_stop),
        )
        sched.start()

        jsonl_path = out_dir / "beats_telemetry.jsonl"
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
                    row["passed_behavior_check"] = bool(grade.get("passed_behavior_check", False))
                    row["clause_coverage_gap"] = float((grade.get("signals") or {}).get("clause_coverage_gap", 0.0))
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
                        row_u["passed_behavior_check"] = bool(grade_u.get("passed_behavior_check", False))
                        row_u["clause_coverage_gap"] = float((grade_u.get("signals") or {}).get("clause_coverage_gap", 0.0))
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

        return rows, {
            "source": f"live_{backend}",
            "backend": backend,
            "profile": str(args.profile),
            "live_early_stop": bool(args.live_early_stop),
            "model": str(args.model),
            "lib": str(args.lib) if backend == "cpu" else "libcodi.so",
            "threads": int(args.threads) if backend == "cpu" else 1,
            "loaded_toolpacks": loaded_packs,
            "loaded_routers": loaded_routers,
            "load_seconds": round(load_sec, 2),
            "jsonl_path": str(jsonl_path),
        }
    finally:
        try:
            rt.close()
        except Exception:
            pass


def run_beats(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tp_emit("pasos=load_model,run_beats,fit_models,render_report")

    if args.from_jsonl:
        src_jsonl = Path(args.from_jsonl)
        if not src_jsonl.is_file():
            raise FileNotFoundError(f"--from-jsonl not found: {src_jsonl}")
        tp_emit('fase=load_model tope=60 detalle="Modo --from-jsonl: omitiendo carga de runtime"')
        tp_progress(1, 1, "componentes", "Runtime omitido (--from-jsonl)")
        tp_emit('fase=run_beats tope=120 detalle="Cargando telemetría BEATS existente"')
        rows: list[dict[str, Any]] = []
        for idx, line in enumerate(src_jsonl.read_text(encoding="utf-8").splitlines()):
            s = line.strip()
            if not s:
                continue
            r = normalize_loaded_row(json.loads(s), idx)
            if "passed_behavior_check" not in r:
                r["passed_behavior_check"] = bool(
                    (r.get("grade_raw") or {}).get("passed_behavior_check", int(r.get("y_any_pathology", 0)) == 0)
                )
            if "clause_coverage_gap" not in r:
                r["clause_coverage_gap"] = float(
                    ((r.get("grade_raw") or {}).get("signals") or {}).get("clause_coverage_gap", 0.0)
                )
            rows.append(r)
        if int(args.max_cases) > 0:
            rows = rows[: int(args.max_cases)]
        tp_progress(len(rows), max(1, len(rows)), "casos", f"Cargados {len(rows)} episodios")
        run_meta = {
            "source": f"from_jsonl:{src_jsonl.name}",
            "backend": "from_jsonl",
            "profile": str(args.profile),
            "model": str(args.model),
            "threads": int(args.threads),
            "jsonl_path": str(src_jsonl),
        }
    else:
        _, cases = load_beats_benchmark(
            args.benchmark,
            profile=str(args.profile),
            max_cases=int(args.max_cases),
        )
        if not cases:
            raise RuntimeError(f"No BEATS cases found for profile={args.profile!r} in {args.benchmark}")
        if args.http_url or str(args.backend).strip().lower() == "http":
            if not args.http_url:
                raise ValueError("--http-url is required when --backend http")
            rows, run_meta = _run_http_cases(
                cases,
                http_url=str(args.http_url),
                api_key=str(args.api_key or ""),
                out_dir=out_dir,
            )
            run_meta["profile"] = str(args.profile)
        else:
            rows, run_meta = _run_native_cases(args, cases, out_dir)

    orig_cal_path = Path(args.epistemic_cal) if args.epistemic_cal else None
    fit_res = fit_all_models(rows, orig_cal_path, out_dir)

    # Rename/copy cloned calibration to canonical BEATS filename (never touching source calibration!)
    legacy_npz = out_dir / "epistemic_cal_v4_cpu.npz"
    beats_npz = out_dir / "epistemic_cal_beats_v4.npz"
    if legacy_npz.is_file():
        shutil.copy2(legacy_npz, beats_npz)
        fit_res["v4_cal_info"]["path"] = str(beats_npz)

    winner = fit_res["winner"]
    win_metrics = fit_res["models"][winner]["loocv_metrics"]
    beats_health = compute_beats_health_score(rows, win_metrics)

    # Category summary
    category_summary: dict[str, dict[str, Any]] = {}
    for cat in sorted({str(r.get("category") or "general") for r in rows}):
        c_rows = [r for r in rows if r.get("category") == cat]
        con_c = [r for r in c_rows if not r.get("unconstrained")] or c_rows
        pass_c = sum(1 for r in con_c if bool(r.get("passed_behavior_check", False)))
        category_summary[cat] = {
            "runs": len(c_rows),
            "constrained_runs": len(con_c),
            "passed": pass_c,
            "pass_rate": round(pass_c / float(max(1, len(con_c))), 4),
            "pathologies": {p: sum(1 for r in c_rows if r.get("observed_pathology") == p) for p in PATHOLOGY_ORDER},
        }

    # Optional regression diff vs baseline
    diff_payload: dict[str, Any] | None = None
    loocv_summary = {
        mname: {k: v for k, v in mdata["loocv_metrics"].items() if k not in ("roc_fpr", "roc_tpr")}
        for mname, mdata in fit_res["models"].items()
    }
    pathology_counts = {p: sum(1 for r in rows if r["observed_pathology"] == p) for p in PATHOLOGY_ORDER}

    prelim_summary = {
        "suite": "BEATS",
        "full_name": "Behavioral & Epistemic Analysis Test Suite",
        "version": "1.0.0",
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "run_meta": run_meta,
        "n_runs": len(rows),
        "n_constrained": sum(1 for r in rows if not r.get("unconstrained")),
        "n_unconstrained": sum(1 for r in rows if r.get("unconstrained")),
        "beats_health": beats_health,
        "pathology_counts": pathology_counts,
        "category_summary": category_summary,
        "winner_model": winner,
        "max_feature_collinearity": fit_res.get("max_feat_collinearity"),
        "route_stats": fit_res.get("route_stats"),
        "weakness_audit": fit_res.get("weakness_audit"),
        "loocv_comparison": loocv_summary,
        "equations": {mname: mdata["equation"] for mname, mdata in fit_res["models"].items()},
    }

    if args.compare:
        base_p = Path(args.compare)
        if base_p.is_file():
            base_summary = json.loads(base_p.read_text(encoding="utf-8"))
            diff_payload = compare_summaries(prelim_summary, base_summary, current_rows=rows)
            (out_dir / "beats_diff.json").write_text(
                json.dumps(_sanitize_json(diff_payload), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

    ci_gates = evaluate_ci_gates(
        prelim_summary,
        diff_payload,
        min_auroc=args.gate_min_auroc,
        max_brier=args.gate_max_brier,
        min_pass_rate=args.gate_min_pass_rate,
        max_regressions=args.gate_max_regressions,
    )

    # Render 5 SVGs + beats_dashboard.html
    tp_emit('fase=render_report tope=180 detalle="Renderizando 5 SVGs y beats_dashboard.html"')
    chart_paths = render_beats_report(
        rows,
        fit_res,
        run_meta,
        beats_health,
        out_dir,
        diff=diff_payload,
        ci_gates=ci_gates,
        tp_progress_cb=tp_progress,
    )

    # Save beats_model.json & beats_summary.json
    model_path = out_dir / "beats_model.json"
    model_path.write_text(
        json.dumps(
            _sanitize_json(
                {
                    "suite": "BEATS",
                    "version": "1.0.0",
                    "generated_at": prelim_summary["generated_at"],
                    "winner": winner,
                    "n_runs": len(rows),
                    "lean_features": LEAN_FEATURES_LIST,
                    "max_feature_collinearity": fit_res.get("max_feat_collinearity"),
                    "route_stats": fit_res.get("route_stats"),
                    "weakness_audit": fit_res.get("weakness_audit"),
                    "targets": TARGET_LABELS,
                    "models": fit_res["models"],
                    "v4_calibration": fit_res["v4_cal_info"],
                }
            ),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    prelim_summary["ci_gates"] = ci_gates
    if diff_payload is not None:
        prelim_summary["regression_diff"] = diff_payload
    prelim_summary["artifacts"] = {
        "beats_model": str(model_path),
        "epistemic_cal_beats_v4": str(beats_npz),
        **{k: str(v) for k, v in chart_paths.items()},
    }
    summary_path = out_dir / "beats_summary.json"
    summary_path.write_text(
        json.dumps(_sanitize_json(prelim_summary), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    win_au = _f(win_metrics.get("auroc"), 0.0)
    gate_tag = "" if ci_gates["num_checks"] == 0 else (" | CI=PASS" if ci_gates["passed"] else " | CI=FAIL")
    tp_emit(
        f'resultado="ok BEATS {len(rows)} corridas | Health={beats_health["score"]:.1f}/100 ({beats_health["grade"]}) '
        f'| {winner} AUROC={win_au:.3f}{gate_tag}"'
    )
    return 0 if ci_gates["passed"] else 2


def build_cli_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m tools.beats",
        description="BEATS v1.0 — Behavioral & Epistemic Analysis Test Suite for codi-engine.",
    )
    sub = ap.add_subparsers(dest="command")

    # `run` subcommand
    p_run = sub.add_parser("run", help="Run BEATS diagnostic suite, auto-calibrate v4.1, and render SVG/HTML report.")
    p_run.add_argument("--profile", default="full", choices=["quick", "full", "stress", "all"])
    p_run.add_argument("--backend", default="cpu", choices=["cpu", "cuda", "http"])
    p_run.add_argument("--device", type=int, default=0)
    p_run.add_argument("--threads", type=int, default=16)
    p_run.add_argument("--benchmark", default=str(DEFAULT_BEATS_BENCHMARK))
    p_run.add_argument(
        "--model",
        default="/home/usuario/entrenamientos/studio-test-20tools/projects/default/base/base-k4-atomic-w4_lm8_g32.bacodi",
    )
    p_run.add_argument(
        "--tokenizer",
        default="/home/usuario/entrenamientos/studio-test-20tools/projects/default/base/base_merged",
    )
    p_run.add_argument(
        "--toolpacks-dir",
        default="/home/usuario/entrenamientos/studio-test-20tools/projects/natural-v4/toolpacks",
    )
    p_run.add_argument(
        "--router",
        default="/home/usuario/entrenamientos/studio-test-20tools/projects/natural-v4/routers",
    )
    p_run.add_argument(
        "--epistemic-cal",
        default="/home/usuario/entrenamientos/studio-test-20tools/projects/natural-v4/routers/epistemic_cal.npz",
    )
    p_run.add_argument("--lib", default="build-cpu/libcodi_cpu.so")
    p_run.add_argument("--http-url", default="")
    p_run.add_argument("--api-key", default="codi-dev-key")
    p_run.add_argument("--live-early-stop", action="store_true")
    p_run.add_argument("--from-jsonl", default="")
    p_run.add_argument("--compare", default="")
    p_run.add_argument("--max-cases", type=int, default=0)
    p_run.add_argument("--out-dir", default="reports/beats")
    p_run.add_argument("--gate-min-auroc", type=float, default=None)
    p_run.add_argument("--gate-max-brier", type=float, default=None)
    p_run.add_argument("--gate-min-pass-rate", type=float, default=None)
    p_run.add_argument("--gate-max-regressions", type=int, default=None)

    # `compare` subcommand
    p_cmp = sub.add_parser("compare", help="Compare two BEATS summary JSON files and check CI gates.")
    p_cmp.add_argument("current", help="Path to current beats_summary.json")
    p_cmp.add_argument("baseline", help="Path to baseline summary.json / beats_summary.json")
    p_cmp.add_argument("--out", default="", help="Optional output path for diff JSON")
    p_cmp.add_argument("--gate-min-auroc", type=float, default=None)
    p_cmp.add_argument("--gate-max-brier", type=float, default=None)
    p_cmp.add_argument("--gate-min-pass-rate", type=float, default=None)
    p_cmp.add_argument("--gate-max-regressions", type=int, default=None)

    # `list-cases` subcommand
    p_ls = sub.add_parser("list-cases", help="List cases in the BEATS benchmark for a given profile.")
    p_ls.add_argument("--benchmark", default=str(DEFAULT_BEATS_BENCHMARK))
    p_ls.add_argument("--profile", default="full", choices=["quick", "full", "stress", "all"])
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_cli_parser()
    args = ap.parse_args(argv)
    if args.command == "run":
        return run_beats(args)
    if args.command == "compare":
        cur = json.loads(Path(args.current).read_text(encoding="utf-8"))
        base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        diff = compare_summaries(cur, base)
        gates = evaluate_ci_gates(
            cur,
            diff,
            min_auroc=args.gate_min_auroc,
            max_brier=args.gate_max_brier,
            min_pass_rate=args.gate_min_pass_rate,
            max_regressions=args.gate_max_regressions,
        )
        payload = {"diff": diff, "ci_gates": gates}
        txt = json.dumps(_sanitize_json(payload), indent=2, ensure_ascii=False)
        if args.out:
            Path(args.out).write_text(txt, encoding="utf-8")
        print(txt)
        return 0 if gates["passed"] else 2
    if args.command == "list-cases":
        meta, cases = load_beats_benchmark(args.benchmark, profile=args.profile)
        by_cat: dict[str, int] = {}
        for c in cases:
            cat = str(c.get("category") or "general")
            by_cat[cat] = by_cat.get(cat, 0) + 1
        print(f"BEATS v{meta.get('version', '1.0.0')} | profile={args.profile} | cases={len(cases)}")
        for k, v in sorted(by_cat.items()):
            print(f"  {k:28s}: {v:2d}")
        return 0
    ap.print_help()
    return 0


__all__ = ["build_cli_parser", "main", "run_beats"]

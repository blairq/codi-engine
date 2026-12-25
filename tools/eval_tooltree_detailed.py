#!/usr/bin/env python3
"""Evaluador detallado de Tool Tree (.bacodi base + directorio de .toolpack) en vivo
sobre libcodi.so (CUDA) o libcodi_cpu.so (CPU), con progreso lineal @@TP y diagnóstico
de fallos (FnName vs FnExact vs Routing vs Prosa).
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))

from codi_runtime import CodiRuntime
from codi_runtime.schema_constrainer import ToolSchemaConstrainer
from codi_dev.format_io import BacodiFile
from tools.train.dataset import strip_tools_from_prompt

FN_RE = re.compile(r"<function=([^>\s]+)>")
PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.S)


def parse_tool_call(text: str) -> tuple[str, dict[str, str]]:
    m = FN_RE.search(text)
    fn = m.group(1).strip() if m else ""
    params = {pm.group(1).strip(): pm.group(2).strip() for pm in PARAM_RE.finditer(text)}
    return fn, params


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-bacodi", type=Path, required=True)
    ap.add_argument("--toolpacks", type=Path, required=True, help="Directorio con *.toolpack")
    ap.add_argument("--eval-jsonl", type=Path, required=True, help="JSONL con branch, prompt, completion, herramienta")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--backend", default="cuda")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--codi-k", type=int, default=1)
    ap.add_argument("--commit-steps", type=int, default=2)
    ap.add_argument("--max-per-branch", type=int, default=40)
    ap.add_argument("--max-prose", type=int, default=20)
    ap.add_argument("--show-errors", type=int, default=8)
    ap.add_argument("--router", type=Path, default=None, help="Ruta opcional a router MLP CODIRT01 (.codirouter)")
    ap.add_argument("--constrained-schema", action="store_true", help="Restringe <function=...> y <parameter=...> al Trie del pack")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    print("@@TP pasos=load,eval", flush=True)
    print('@@TP fase=load detalle="Cargando base .bacodi y .toolpack(s)"', flush=True)

    rt = CodiRuntime(
        model_path=args.base_bacodi,
        tokenizer=args.tokenizer,
        backend=args.backend,
        device_index=args.device,
        max_slots=1,
        enable_trie=False,
    )
    try:
        loaded = []
        for tp in sorted(args.toolpacks.glob("*.toolpack")):
            info = rt.load_toolpack(tp)
            loaded.append(info)
        if args.router:
            if args.router.is_dir():
                main_cand = args.router / "root.codirouter"
                if main_cand.is_file():
                    rt.load_router(main_cand)
                    print(f"Cargado router principal: {main_cand.name}", flush=True)
                for rf in sorted(args.router.glob("*.codirouter")):
                    if rf.name.endswith("_k0.codirouter"):
                        rt.load_anytime_k0_router(rf)
                        print(f"Cargado router companion k=0: {rf.name}", flush=True)
                    elif rf != main_cand:
                        rt.load_router(rf)
                        print(f"Cargado router nodo: {rf.name}", flush=True)
            else:
                rt.load_router(args.router)
                print(f"Cargado router: {args.router}", flush=True)
                k0_cand = args.router.parent / f"{args.router.stem}_k0.codirouter"
                if k0_cand.is_file() and k0_cand != args.router:
                    rt.load_anytime_k0_router(k0_cand)
                    print(f"Cargado router companion k=0: {k0_cand.name}", flush=True)
        act_to_orig = None
        if args.constrained_schema:
            with BacodiFile(args.base_bacodi, verify_sha256=False) as bf:
                act_to_orig = bf.vocab.act_to_orig.copy()
        branch_names = {i.branch_name for i in loaded}
        print(f"Cargados {len(loaded)} toolpacks: {sorted(branch_names)}", flush=True)
        print(f'@@TP hecho=1 total=1 unidad=motores detalle="{len(loaded)} packs cargados"', flush=True)

        # Leer casos hold-out filtrados a las ramas cargadas + prose
        rows = []
        counts = collections.Counter()
        with args.eval_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                b = d.get("branch", "")
                if b == "prose":
                    if counts["prose"] >= args.max_prose:
                        continue
                elif b in branch_names:
                    if counts[b] >= args.max_per_branch:
                        continue
                else:
                    continue
                if "<tools>" in d.get("prompt", ""):
                    d["prompt"] = strip_tools_from_prompt(d["prompt"], short_system="")
                rows.append(d)
                counts[b] += 1

        eos = set(rt.eos_ids)

        # Warmup
        rt.reset_slot(0, False)
        rt.prefill_slot(0, [1, 2, 3, 4])
        rt.step_codi_batch([0], args.codi_k)
        ft = rt.run_codi_batch([0], 0)[0]
        rt.decode_batch([0], [ft])

        print(f'@@TP fase=eval detalle="Evaluando {len(rows)} casos hold-out ({dict(counts)})"', flush=True)

        per_branch = collections.defaultdict(lambda: {
            "total": 0, "route_ok": 0, "fn_ok": 0, "exact_ok": 0, "sem_ok": 0, "prose_ok": 0,
            "ttft_ms": [], "tot_ms": [], "tps": [],
        })
        falta_stats = {"total": 0, "fn_ok": 0}
        errors = []

        for idx, r in enumerate(rows, 1):
            b = r["branch"]
            st = per_branch[b]
            st["total"] += 1
            ids = rt.encode(r["prompt"])

            t0 = time.perf_counter()
            rt.reset_slot(0, False)
            rt.set_slot_toolpacks(0, [], [])
            rt.prefill_slot(0, ids)
            rt.step_codi_batch([0], args.codi_k)
            dec = rt.route_slot(0)
            routed_names = [p.name for p in dec.packs]

            if b == "prose":
                if len(routed_names) == 0:
                    st["route_ok"] += 1
            else:
                if b in routed_names:
                    st["route_ok"] += 1

            constrainer = None
            if dec.packs:
                rt.set_slot_toolpacks(0, [p.pack_id for p in dec.packs], [p.weight for p in dec.packs])
                commit_k = args.commit_steps
                if args.constrained_schema and act_to_orig is not None:
                    schemas = [rt.get_pack_schema(p.pack_id) for p in dec.packs]
                    constrainer = ToolSchemaConstrainer(rt.tokenizer, act_to_orig, schemas)
            else:
                rt.set_slot_toolpacks(0, [], [])
                commit_k = 0

            tok = rt.run_codi_batch([0], commit_k)[0]
            t_first = time.perf_counter()
            gen = [tok]
            cur = tok
            max_t = 64 if b != "prose" else 36
            while len(gen) < max_t and cur not in eos:
                cur = rt.decode_batch([0], [cur])[0]
                if constrainer is not None:
                    cur_txt = rt.decode(gen, skip_special_tokens=False)
                    allowed = constrainer.get_allowed_orig_tokens(cur_txt)
                    if allowed and cur not in allowed:
                        logits = rt.copy_last_logits()
                        picked = constrainer.pick_constrained_token(logits, allowed)
                        if picked is not None:
                            cur = picked
                if cur in eos:
                    break
                gen.append(cur)
            t_end = time.perf_counter()

            txt = rt.decode(gen, skip_special_tokens=False).replace("<|im_end|>", "").strip()
            ttft_ms = (t_first - t0) * 1000.0
            tot_ms = (t_end - t0) * 1000.0
            tps = max(1, len(gen) - 1) / max(1e-6, t_end - t_first)
            st["ttft_ms"].append(ttft_ms)
            st["tot_ms"].append(tot_ms)
            st["tps"].append(tps)

            if b == "prose":
                if "<tool_call>" not in txt and "<function=" not in txt and len(txt) >= 10:
                    st["prose_ok"] += 1
                elif len(errors) < args.show_errors:
                    errors.append({"branch": b, "route": routed_names, "got": txt[:140]})
            else:
                ref_txt = r["completion"].replace("<|im_end|>", "").strip()
                ref_fn, ref_params = parse_tool_call(ref_txt)
                got_fn, got_params = parse_tool_call(txt)
                exp_fn = ref_fn or r.get("herramienta", "")
                ok_fn = bool(exp_fn) and (got_fn == exp_fn)
                ok_ex = ok_fn and (got_params == ref_params)
                if exp_fn in ("falta_dato", "derivar"):
                    ok_sem = ok_fn and (len(got_params) > 0 or len(ref_params) == 0)
                else:
                    ok_sem = ok_ex
                if exp_fn == "falta_dato":
                    falta_stats["total"] += 1
                    if ok_fn:
                        falta_stats["fn_ok"] += 1
                if ok_fn:
                    st["fn_ok"] += 1
                if ok_ex:
                    st["exact_ok"] += 1
                if ok_sem:
                    st["sem_ok"] += 1
                elif len(errors) < args.show_errors:
                    errors.append({
                        "branch": b, "route": routed_names, "conf": round(dec.confidence, 3),
                        "exp_fn": exp_fn, "got_fn": got_fn,
                        "exp_params": ref_params, "got_params": got_params,
                        "got_raw": txt.replace("\n", " ")[:140],
                    })

            if idx % 10 == 0 or idx == len(rows):
                t_tot = sum(v["total"] for k, v in per_branch.items() if k != "prose")
                t_fn = sum(v["fn_ok"] for k, v in per_branch.items() if k != "prose")
                t_ex = sum(v["exact_ok"] for k, v in per_branch.items() if k != "prose")
                print(
                    f'@@TP hecho={idx} total={len(rows)} unidad=casos detalle="({idx}/{len(rows)}) fn={t_fn}/{t_tot} ex={t_ex}/{t_tot} {tps:.1f}t/s"',
                    flush=True,
                )

        summary = {"branches": {}, "totals": {}, "falta_dato": falta_stats, "errors_sample": errors}
        tot_r_ok = tot_r = tot_fn = tot_ex = tot_sem = tot_tools = tot_p_ok = tot_p = 0
        all_ttft, all_tot, all_tps = [], [], []
        for b, st in sorted(per_branch.items()):
            tot_r_ok += st["route_ok"]
            tot_r += st["total"]
            all_ttft.extend(st["ttft_ms"])
            all_tot.extend(st["tot_ms"])
            all_tps.extend(st["tps"])
            if b == "prose":
                tot_p_ok += st["prose_ok"]
                tot_p += st["total"]
            else:
                tot_fn += st["fn_ok"]
                tot_ex += st["exact_ok"]
                tot_sem += st["sem_ok"]
                tot_tools += st["total"]
            summary["branches"][b] = {
                "route": f"{st['route_ok']}/{st['total']}",
                "fn_name": f"{st['fn_ok']}/{st['total']}" if b != "prose" else "-",
                "fn_exact": f"{st['exact_ok']}/{st['total']}" if b != "prose" else f"{st['prose_ok']}/{st['total']} prosa",
                "fn_semantic": f"{st['sem_ok']}/{st['total']}" if b != "prose" else f"{st['prose_ok']}/{st['total']} prosa",
                "ttft_ms": round(statistics.mean(st["ttft_ms"]), 1),
                "tot_ms": round(statistics.mean(st["tot_ms"]), 1),
                "decode_tps": round(statistics.mean(st["tps"]), 1),
            }

        summary["totals"] = {
            "route": f"{tot_r_ok}/{tot_r} ({100.0*tot_r_ok/max(1,tot_r):.1f}%)",
            "fn_name": f"{tot_fn}/{tot_tools} ({100.0*tot_fn/max(1,tot_tools):.1f}%)",
            "fn_exact": f"{tot_ex}/{tot_tools} ({100.0*tot_ex/max(1,tot_tools):.1f}%)",
            "fn_semantic": f"{tot_sem}/{tot_tools} ({100.0*tot_sem/max(1,tot_tools):.1f}%)",
            "prose": f"{tot_p_ok}/{tot_p} ({100.0*tot_p_ok/max(1,tot_p):.1f}%)" if tot_p else "-",
            "ttft_ms": round(statistics.mean(all_ttft), 1),
            "tot_ms": round(statistics.mean(all_tot), 1),
            "decode_tps": round(statistics.mean(all_tps), 1),
        }

        print("\n=== RESUMEN TOOL TREE DETALLADO ===", flush=True)
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        if args.out_json:
            args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f'@@TP resultado="ok route={summary["totals"]["route"]} fn={summary["totals"]["fn_name"]} '
            f'ex={summary["totals"]["fn_exact"]} dec={summary["totals"]["decode_tps"]} tok/s"',
            flush=True,
        )
        return 0
    finally:
        rt.close()


if __name__ == "__main__":
    raise SystemExit(main())

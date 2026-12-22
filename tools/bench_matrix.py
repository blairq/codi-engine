#!/usr/bin/env python3
"""Benchmark unificado 100% compilado (-O3 release) sobre:
  - Backends: CUDA (libcodi.so, RTX 3090), CPU (libcodi_cpu.so, AVX-512 16T), Vulkan (libcodi_vulkan.so, RADV Wave32)
  - Modelos : v10-codi-es-w4lm8g32.bacodi (2.26 GB) y v10-codi-es-e8mlp.bacodi (1.55 GB)
  - Casos   : 30 tool-callings reales + 5 chats prosa español (con warmup previo por celda)

Emite progreso lineal @@TP compatible con testspane-run.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from codi_dev.cuda_bridge import CudaCodiEngine

RE_FN = re.compile(r"<function=([^>\n]+)>")


def tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def extract_fn(text: str) -> str:
    m = RE_FN.search(text)
    return m.group(1).strip() if m else ""


def load_cases(corpus_path: Path, prefix_text: str, tok, n_tools: int = 30, n_chat: int = 5) -> list[dict]:
    tools_rows, chat_rows = [], []
    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not r["prompt"].startswith(prefix_text):
                continue
            if r.get("tipo") == "herramienta" and len(tools_rows) < n_tools:
                tools_rows.append(r)
            elif r.get("tipo") != "herramienta" and len(chat_rows) < n_chat:
                chat_rows.append(r)
            if len(tools_rows) >= n_tools and len(chat_rows) >= n_chat:
                break

    out = []
    for r in tools_rows + chat_rows:
        full_suf = r["prompt"][len(prefix_text):]
        # Turno corto (solo la frase del operador + cierre de turno, asumiendo estado cacheado)
        frase = r.get("frase", "").strip()
        short_suf = f"{frase}<|im_end|>\n<|im_start|>assistant\n" if frase else full_suf[-120:]
        out.append({
            "tipo": r.get("tipo", "charla"),
            "frase": frase,
            "target": r.get("completion", "").strip(),
            "target_fn": extract_fn(r.get("completion", "")),
            "full_ids": tok.encode(full_suf, add_special_tokens=False),
            "short_ids": tok.encode(short_suf, add_special_tokens=False),
        })
    return out


def run_cell(
    backend: str,
    lib_path: str,
    model_name: str,
    model_path: str,
    cases: list[dict],
    tok,
    eos_ids: set[int],
    mode_suffix: str,
    max_tokens_tool: int,
    max_tokens_chat: int,
    cpu_threads: int,
    device_index: int,
    fase_id: str,
) -> dict:
    t_open0 = time.perf_counter()
    with CudaCodiEngine(lib_path, model_path, device_index=device_index) as eng:
        open_ms = (time.perf_counter() - t_open0) * 1000.0
        if backend == "cpu" and hasattr(eng._lib, "codi_cpu_set_threads"):
            eng._lib.codi_cpu_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            eng._lib.codi_cpu_set_threads.restype = ctypes.c_int
            eng._lib.codi_cpu_set_threads(eng._handle, cpu_threads)

        # Warmup explícito (2 iteraciones: captura CUDA Graph / VkCommandBuffer / calienta cachés)
        for _ in range(2):
            eng.reset_session(restore_prefix=True)
            eng.prefill([1, 2, 3, 4])
            w_tok = eng.run_codi_and_sample_graph(eng.info.codi_k)
            eng.decode_step_graph(w_tok)

        tool_prefill_ms, tool_ttft_ms, tool_total_ms, tool_tps = [], [], [], []
        chat_prefill_ms, chat_ttft_ms, chat_total_ms, chat_tps = [], [], [], []
        tool_valid = 0
        tool_fn_exact = 0
        tool_total = 0
        chat_ok = 0
        chat_total = 0
        suf_lens = []

        n_tot = len(cases)
        for idx, c in enumerate(cases, start=1):
            ids = c["full_ids"] if mode_suffix == "full" else c["short_ids"]
            suf_lens.append(len(ids))
            is_tool = c["tipo"] == "herramienta"
            max_toks = max_tokens_tool if is_tool else max_tokens_chat

            t0 = time.perf_counter()
            eng.reset_session(restore_prefix=True)
            eng.prefill(ids)
            t_pre = time.perf_counter()
            first_tok = eng.run_codi_and_sample_graph(eng.info.codi_k)
            t_first = time.perf_counter()

            gen_ids = [first_tok]
            cur_tok = first_tok
            while len(gen_ids) < max_toks and cur_tok not in eos_ids:
                cur_tok = eng.decode_step_graph(cur_tok)
                if cur_tok in eos_ids:
                    break
                gen_ids.append(cur_tok)
            t_end = time.perf_counter()

            pre_ms = (t_pre - t0) * 1000.0
            ttft_ms = (t_first - t0) * 1000.0
            tot_ms = (t_end - t0) * 1000.0
            dec_s = max(1e-6, t_end - t_first)
            n_dec = max(1, len(gen_ids) - 1)
            tps = n_dec / dec_s

            gen_txt = tok.decode(gen_ids, skip_special_tokens=False).strip()
            if is_tool:
                tool_total += 1
                tool_prefill_ms.append(pre_ms)
                tool_ttft_ms.append(ttft_ms)
                tool_total_ms.append(tot_ms)
                tool_tps.append(tps)
                if "<tool_call>" in gen_txt and "<function=" in gen_txt:
                    tool_valid += 1
                if c["target_fn"] and extract_fn(gen_txt) == c["target_fn"]:
                    tool_fn_exact += 1
            else:
                chat_total += 1
                chat_prefill_ms.append(pre_ms)
                chat_ttft_ms.append(ttft_ms)
                chat_total_ms.append(tot_ms)
                chat_tps.append(tps)
                if len(gen_txt) >= 8:
                    chat_ok += 1

            tp(f'hecho={idx} total={n_tot} unidad=casos detalle="{fase_id} ({idx}/{n_tot}) TTFT={ttft_ms:.0f}ms tot={tot_ms:.0f}ms"')

    def _p95(vals: list[float]) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        return s[min(len(s) - 1, int(0.95 * len(s)))]

    return {
        "backend": backend,
        "model": model_name,
        "suffix_mode": mode_suffix,
        "avg_suf_toks": round(statistics.mean(suf_lens), 1),
        "open_ms": round(open_ms, 1),
        "tool_prefill_ms": round(statistics.mean(tool_prefill_ms), 1),
        "tool_ttft_ms": round(statistics.mean(tool_ttft_ms), 1),
        "tool_total_ms": round(statistics.mean(tool_total_ms), 1),
        "tool_total_p95_ms": round(_p95(tool_total_ms), 1),
        "tool_decode_tps": round(statistics.mean(tool_tps), 1),
        "tool_valid": f"{tool_valid}/{tool_total}",
        "tool_fn_exact": f"{tool_fn_exact}/{tool_total}",
        "chat_prefill_ms": round(statistics.mean(chat_prefill_ms), 1),
        "chat_ttft_ms": round(statistics.mean(chat_ttft_ms), 1),
        "chat_total_ms": round(statistics.mean(chat_total_ms), 1),
        "chat_decode_tps": round(statistics.mean(chat_tps), 1),
        "chat_ok": f"{chat_ok}/{chat_total}",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="/home/usuario/entrenamientos/fabrica/v10-codi-es/adaptador")
    ap.add_argument("--corpus", default="/home/usuario/entrenamientos/corpus/es/validar_codi.jsonl")
    ap.add_argument("--w4-model", default="/home/usuario/entrenamientos/fabrica/v10-codi-es/v10-codi-es-w4lm8g32.bacodi")
    ap.add_argument("--e8-model", default="/home/usuario/entrenamientos/fabrica/v10-codi-es/v10-codi-es-e8mlp.bacodi")
    ap.add_argument("--n-tools", type=int, default=30)
    ap.add_argument("--n-chat", type=int, default=5)
    ap.add_argument("--cpu-threads", type=int, default=16)
    ap.add_argument("--only-cell", default=None, help="Ejecuta solo una celda en subproceso limpio y escribe JSON a --out-json")
    ap.add_argument("--out-json", default="/home/usuario/entrenamientos/fabrica/v10-codi-es/bench-matrix.json")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    eos_ids = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    prefix_text = Path(args.w4_model + ".prefix.txt").read_text(encoding="utf-8")
    cases = load_cases(Path(args.corpus), prefix_text, tok, n_tools=args.n_tools, n_chat=args.n_chat)

    lib_cuda = str(ROOT / "build" / "libcodi.so")
    lib_vk = str(ROOT / "build" / "libcodi_vulkan.so")
    lib_cpu = str(ROOT / "build-cpu" / "libcodi_cpu.so")

    plan = [
        # (fase_id, backend, lib, model_name, model_path, suffix_mode, dev_idx)
        ("cuda_w4_full",   "cuda",   lib_cuda, "w4_lm8_g32",    args.w4_model, "full",  0),
        ("cuda_e8_full",   "cuda",   lib_cuda, "e8_mlp_w3_gdn", args.e8_model, "full",  0),
        ("cuda_w4_short",  "cuda",   lib_cuda, "w4_lm8_g32",    args.w4_model, "short", 0),
        ("cuda_e8_short",  "cuda",   lib_cuda, "e8_mlp_w3_gdn", args.e8_model, "short", 0),
        ("cpu_w4_short",   "cpu",    lib_cpu,  "w4_lm8_g32",    args.w4_model, "short", 0),
        ("cpu_e8_short",   "cpu",    lib_cpu,  "e8_mlp_w3_gdn", args.e8_model, "short", 0),
        ("vk_w4_short",    "vulkan", lib_vk,   "w4_lm8_g32",    args.w4_model, "short", -1),
        ("vk_e8_short",    "vulkan", lib_vk,   "e8_mlp_w3_gdn", args.e8_model, "short", -1),
    ]

    if args.only_cell:
        matches = [p for p in plan if p[0] == args.only_cell]
        if not matches:
            raise SystemExit(f"Celda desconocida: {args.only_cell}")
        fase_id, backend, lib_p, mname, mpath, smode, didx = matches[0]
        res = run_cell(
            backend=backend,
            lib_path=lib_p,
            model_name=mname,
            model_path=mpath,
            cases=cases,
            tok=tok,
            eos_ids=eos_ids,
            mode_suffix=smode,
            max_tokens_tool=48,
            max_tokens_chat=48,
            cpu_threads=args.cpu_threads,
            device_index=didx,
            fase_id=fase_id,
        )
        Path(args.out_json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0

    import subprocess
    tp("pasos=" + ",".join(p[0] for p in plan))

    results = []
    for fase_id, backend, lib_p, mname, mpath, smode, didx in plan:
        tp(f'fase={fase_id} tope=1200 detalle="Bench {backend} {mname} ({smode})"')
        cell_json = Path(args.out_json).with_suffix(f".{fase_id}.json")
        if cell_json.exists():
            res = json.loads(cell_json.read_text(encoding="utf-8"))
        else:
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--tokenizer", args.tokenizer,
                "--corpus", args.corpus,
                "--w4-model", args.w4_model,
                "--e8-model", args.e8_model,
                "--n-tools", str(args.n_tools),
                "--n-chat", str(args.n_chat),
                "--cpu-threads", str(args.cpu_threads),
                "--only-cell", fase_id,
                "--out-json", str(cell_json),
            ]
            rc = subprocess.run(cmd).returncode
            if rc != 0:
                raise SystemExit(f"Fallo celda {fase_id} (rc={rc})")
            res = json.loads(cell_json.read_text(encoding="utf-8"))
        results.append(res)
        tp(
            f'resultado="ok {fase_id}: pre={res["tool_prefill_ms"]:.0f}ms TTFT={res["tool_ttft_ms"]:.0f}ms '
            f'tot={res["tool_total_ms"]:.0f}ms ({res["tool_decode_tps"]:.1f} tok/s) fn={res["tool_fn_exact"]}"'
        )

    print("\n" + "=" * 124)
    print(f"{'Backend':<8} {'Modelo':<14} {'Suf':<6} {'Toks':>5} {'Open':>7} {'Pre(ms)':>8} {'TTFT(ms)':>9} {'Tot(ms)':>8} {'p95(ms)':>8} {'Dec(t/s)':>9} {'ToolOK':>7} {'FnEx':>7} {'Chat(t/s)':>10}")
    print("-" * 124)
    for r in results:
        print(
            f"{r['backend']:<8} {r['model']:<14} {r['suffix_mode']:<6} {r['avg_suf_toks']:>5.1f} "
            f"{r['open_ms']:>7.0f} {r['tool_prefill_ms']:>8.1f} {r['tool_ttft_ms']:>9.1f} "
            f"{r['tool_total_ms']:>8.1f} {r['tool_total_p95_ms']:>8.1f} {r['tool_decode_tps']:>9.1f} "
            f"{r['tool_valid']:>7} {r['tool_fn_exact']:>7} {r['chat_decode_tps']:>10.1f}"
        )
    print("=" * 124, flush=True)

    Path(args.out_json).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Guardado en {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Benchmark autónomo (solo stdlib Python + ctypes, sin numpy/torch/transformers)
para correr en notebooks remotas (ej. ThinkPad X13 Gen 1 Ryzen 7 PRO 4750U).

Prueba:
  - CPU AVX2+F16C (8T): w4_lm8_g32 y e8_mlp_w3_gdn, Trie OFF vs Trie ON
  - Vulkan Vega 6 (Wave64): w4_lm8_g32 y e8_mlp_w3_gdn
Emite progreso lineal @@TP.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path


class CodiModelInfo(ctypes.Structure):
    _fields_ = [
        ("hidden_size", ctypes.c_uint32),
        ("intermediate_size", ctypes.c_uint32),
        ("num_layers", ctypes.c_uint32),
        ("active_vocab_size", ctypes.c_uint32),
        ("full_vocab_size", ctypes.c_uint32),
        ("codi_k", ctypes.c_uint32),
        ("has_prefix_snapshot", ctypes.c_uint32),
        ("prefix_num_tokens", ctypes.c_uint32),
        ("mmap_bytes", ctypes.c_uint64),
        ("vram_weights_bytes", ctypes.c_uint64),
        ("vram_state_bytes", ctypes.c_uint64),
    ]


class MiniCodiEngine:
    def __init__(self, lib_path: str, model_path: str, device_index: int = 0, cpu_threads: int = 0):
        self.lib = ctypes.CDLL(lib_path)
        self.lib.codi_engine_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
        self.lib.codi_engine_open.restype = ctypes.c_void_p
        self.lib.codi_engine_close.argtypes = [ctypes.c_void_p]
        self.lib.codi_engine_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(CodiModelInfo)]
        self.lib.codi_engine_reset_session.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.codi_engine_reset_session.restype = ctypes.c_int
        self.lib.codi_engine_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t]
        self.lib.codi_engine_prefill.restype = ctypes.c_int
        self.lib.codi_engine_run_codi_and_sample_graph.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
        self.lib.codi_engine_run_codi_and_sample_graph.restype = ctypes.c_int
        self.lib.codi_engine_decode_step_graph.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
        self.lib.codi_engine_decode_step_graph.restype = ctypes.c_int

        err = ctypes.create_string_buffer(512)
        t0 = time.perf_counter()
        self.h = self.lib.codi_engine_open(model_path.encode(), device_index, err, len(err))
        self.open_ms = (time.perf_counter() - t0) * 1000.0
        if not self.h:
            raise RuntimeError(f"open failed: {err.value.decode(errors='replace')}")
        self.info = CodiModelInfo()
        self.lib.codi_engine_get_info(self.h, ctypes.byref(self.info))
        if cpu_threads > 0 and hasattr(self.lib, "codi_cpu_set_threads"):
            self.lib.codi_cpu_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            self.lib.codi_cpu_set_threads.restype = ctypes.c_int
            self.lib.codi_cpu_set_threads(self.h, cpu_threads)
        self.dev_desc = ""
        if hasattr(self.lib, "codi_vulkan_get_device_info"):
            nb = ctypes.create_string_buffer(256)
            ws = ctypes.c_uint32(0)
            fp16 = ctypes.c_uint32(0)
            dev_type = ctypes.c_uint32(0)
            coop = ctypes.c_uint32(0)
            self.lib.codi_vulkan_get_device_info.argtypes = [
                ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ]
            self.lib.codi_vulkan_get_device_info(
                self.h, nb, len(nb),
                ctypes.byref(ws), ctypes.byref(fp16),
                ctypes.byref(dev_type), ctypes.byref(coop),
            )
            self.dev_desc = f"{nb.value.decode(errors='replace')} (wave={ws.value}, fp16={bool(fp16.value)}, coop={bool(coop.value)})"
        elif hasattr(self.lib, "codi_cpu_get_device_info"):
            nb, ib = ctypes.create_string_buffer(256), ctypes.create_string_buffer(64)
            nt = ctypes.c_uint32(0)
            self.lib.codi_cpu_get_device_info.argtypes = [
                ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_char_p, ctypes.c_size_t
            ]
            self.lib.codi_cpu_get_device_info(self.h, nb, len(nb), ctypes.byref(nt), ib, len(ib))
            self.dev_desc = f"{nb.value.decode(errors='replace')} ({nt.value}T, {ib.value.decode(errors='replace')})"

    def close(self):
        if self.h:
            self.lib.codi_engine_close(self.h)
            self.h = None

    def reset(self):
        if self.lib.codi_engine_reset_session(self.h, 1) != 0:
            raise RuntimeError("reset failed")

    def prefill(self, ids: list[int]):
        arr = (ctypes.c_uint32 * len(ids))(*ids)
        if self.lib.codi_engine_prefill(self.h, arr, len(ids)) != 0:
            raise RuntimeError("prefill failed")

    def codi_first(self) -> int:
        out = ctypes.c_uint32(0)
        if self.lib.codi_engine_run_codi_and_sample_graph(self.h, self.info.codi_k, ctypes.byref(out)) != 0:
            raise RuntimeError("codi failed")
        return int(out.value)

    def decode1(self, tok: int) -> int:
        out = ctypes.c_uint32(0)
        if self.lib.codi_engine_decode_step_graph(self.h, tok, ctypes.byref(out)) != 0:
            raise RuntimeError("decode failed")
        return int(out.value)

    def verify(self, draft: list[int]) -> list[int]:
        if len(draft) <= 1 or not hasattr(self.lib, "codi_engine_verify_tokens"):
            return [self.decode1(draft[0])]
        fn = self.lib.codi_engine_verify_tokens
        fn.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_size_t)
        ]
        fn.restype = ctypes.c_int
        n = len(draft)
        in_a = (ctypes.c_uint32 * n)(*draft)
        out_a = (ctypes.c_uint32 * n)()
        out_n = ctypes.c_size_t(0)
        if fn(self.h, in_a, n, out_a, ctypes.byref(out_n)) != 0:
            raise RuntimeError("verify failed")
        return [int(out_a[i]) for i in range(out_n.value)]


def propose_from_table(trie_tbl: dict[str, list[int]], history: list[int], max_draft: int = 6) -> list[int]:
    sim = list(history)
    draft = []
    for _ in range(max_draft):
        picked = None
        for l in range(min(8, len(sim)), 0, -1):
            key = ",".join(str(x) for x in sim[-l:])
            val = trie_tbl.get(key)
            if val is not None:
                picked = val
                break
        if picked is None:
            break
        draft.append(picked)
        sim.append(picked)
    return draft


def run_cell(cell_name: str, lib_path: str, model_path: str, data: dict, use_trie: bool, dev_idx: int, threads: int, max_draft: int = 3) -> dict:
    eos_ids = set(data["eos_ids"])
    trie_tbl = data["trie_table"]
    cases = data["cases"]

    eng = MiniCodiEngine(lib_path, model_path, device_index=dev_idx, cpu_threads=threads)
    try:
        # Warmup
        eng.reset()
        eng.prefill([1, 2, 3, 4])
        wt = eng.codi_first()
        eng.decode1(wt)

        pre_ms_l, ttft_ms_l, tot_ms_l, tps_l = [], [], [], []
        tool_tps_l, tool_tot_l, prosa_tps_l = [], [], []
        tot_steps, tot_toks = 0, 0
        for idx, c in enumerate(cases, start=1):
            ids = c["short_ids"]
            max_toks = 40 if c["tipo"] == "herramienta" else 32
            t0 = time.perf_counter()
            eng.reset()
            eng.prefill(ids)
            t_pre = time.perf_counter()
            first = eng.codi_first()
            t_first = time.perf_counter()

            gen = [first]
            cur = first
            while len(gen) < max_toks and cur not in eos_ids:
                if use_trie:
                    d = propose_from_table(trie_tbl, gen, max_draft=max_draft)
                    acc = eng.verify([cur] + d)
                    tot_steps += 1
                    tot_toks += len(acc)
                    for tk in acc:
                        if tk in eos_ids or len(gen) >= max_toks:
                            cur = tk
                            break
                        gen.append(tk)
                        cur = tk
                else:
                    cur = eng.decode1(cur)
                    tot_steps += 1
                    tot_toks += 1
                    if cur in eos_ids:
                        break
                    gen.append(cur)
            t_end = time.perf_counter()

            pre_ms = (t_pre - t0) * 1000.0
            ttft_ms = (t_first - t0) * 1000.0
            tot_ms = (t_end - t0) * 1000.0
            n_dec = max(1, len(gen) - 1)
            tps = n_dec / max(1e-6, t_end - t_first)
            pre_ms_l.append(pre_ms)
            ttft_ms_l.append(ttft_ms)
            tot_ms_l.append(tot_ms)
            tps_l.append(tps)
            if c["tipo"] == "herramienta":
                tool_tps_l.append(tps)
                tool_tot_l.append(tot_ms)
            else:
                prosa_tps_l.append(tps)
            print(f'@@TP hecho={idx} total={len(cases)} unidad=casos detalle="{cell_name} [{c["tipo"][:4]}] ({idx}/{len(cases)}) TTFT={ttft_ms:.0f}ms tot={tot_ms:.0f}ms {tps:.1f}t/s"', flush=True)

        return {
            "cell": cell_name,
            "device": eng.dev_desc,
            "max_draft": max_draft if use_trie else 0,
            "open_ms": round(eng.open_ms, 1),
            "prefill_ms": round(statistics.mean(pre_ms_l), 1),
            "ttft_ms": round(statistics.mean(ttft_ms_l), 1),
            "total_ms": round(statistics.mean(tot_ms_l), 1),
            "tool_total_ms": round(statistics.mean(tool_tot_l), 1) if tool_tot_l else 0.0,
            "decode_tps": round(statistics.mean(tps_l), 1),
            "tool_decode_tps": round(statistics.mean(tool_tps_l), 1) if tool_tps_l else 0.0,
            "prosa_decode_tps": round(statistics.mean(prosa_tps_l), 1) if prosa_tps_l else 0.0,
            "avg_acc": round(tot_toks / max(1, tot_steps), 2),
        }
    finally:
        eng.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(Path.home() / "codi-bench"))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-draft", type=int, default=3)
    ap.add_argument("--only-cell", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    d = Path(args.dir)
    data = json.loads((d / "cases_bundle.json").read_text())
    lib_cpu = str(d / "libcodi_cpu_avx2.so")
    lib_vk = str(d / "libcodi_vulkan.so")
    m_w4 = str(d / "v10-codi-es-w4lm8g32.bacodi")
    m_e8 = str(d / "v10-codi-es-e8mlp.bacodi")

    plan = [
        ("cpu_w4_off", lib_cpu, m_w4, False, 0,  args.threads),
        ("cpu_w4_trie", lib_cpu, m_w4, True, 0,  args.threads),
        ("cpu_e8_off", lib_cpu, m_e8, False, 0,  args.threads),
        ("cpu_e8_trie", lib_cpu, m_e8, True, 0,  args.threads),
        ("vk_w4_vega", lib_vk,  m_w4, False, -1, 0),
        ("vk_e8_vega", lib_vk,  m_e8, False, -1, 0),
    ]

    if args.only_cell:
        row = [p for p in plan if p[0] == args.only_cell][0]
        res = run_cell(*row[:1], *row[1:3], data, *row[3:], max_draft=args.max_draft)
        Path(args.out_json).write_text(json.dumps(res, indent=2))
        return 0

    print("@@TP pasos=" + ",".join(p[0] for p in plan), flush=True)
    results = []
    for p in plan:
        cname = p[0]
        cj = d / f"res_{cname}.json"
        if args.skip_existing and cj.exists():
            r = json.loads(cj.read_text())
            results.append(r)
            print(f'@@TP fase={cname} tope=60 detalle="Cache: {cname}"', flush=True)
            print(f'@@TP hecho=1 total=1 unidad=casos detalle="reutilizado {cname}"', flush=True)
            print(
                f'@@TP resultado="ok (cache) {cname}: pre={r["prefill_ms"]:.0f}ms TTFT={r["ttft_ms"]:.0f}ms '
                f'tot={r["total_ms"]:.0f}ms ({r["decode_tps"]:.1f} tok/s, acc={r["avg_acc"]})"',
                flush=True,
            )
            continue
        print(f'@@TP fase={cname} tope=600 detalle="ThinkPad 4750U: {cname}"', flush=True)
        rc = subprocess.run([
            sys.executable, str(Path(__file__).resolve()),
            "--dir", str(d), "--threads", str(args.threads),
            "--max-draft", str(args.max_draft),
            "--only-cell", cname, "--out-json", str(cj),
        ]).returncode
        if rc != 0:
            print(f'@@TP resultado="MAL {cname} rc={rc}"', flush=True)
            continue
        r = json.loads(cj.read_text())
        results.append(r)
        print(
            f'@@TP resultado="ok {cname}: pre={r["prefill_ms"]:.0f}ms TTFT={r["ttft_ms"]:.0f}ms '
            f'tot={r["total_ms"]:.0f}ms ({r["decode_tps"]:.1f} tok/s, acc={r["avg_acc"]})"',
            flush=True,
        )

    print("\n" + "=" * 112)
    print(f"{'Celda':<14} {'Open':>7} {'Pre(ms)':>8} {'TTFT(ms)':>9} {'Tot(ms)':>8} {'Dec(t/s)':>9} {'Acc':>5}  {'Dispositivo'}")
    print("-" * 112)
    for r in results:
        print(
            f"{r['cell']:<14} {r['open_ms']:>7.0f} {r['prefill_ms']:>8.1f} {r['ttft_ms']:>9.1f} "
            f"{r['total_ms']:>8.1f} {r['decode_tps']:>9.1f} {r['avg_acc']:>5.2f}  {r['device']}"
        )
    print("=" * 112, flush=True)
    (d / "bench_4750u.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

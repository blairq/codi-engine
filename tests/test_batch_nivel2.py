#!/usr/bin/env python3
"""Test y benchmark Concurrencia Nivel 2 (Multi-Slot & Continuous Batching) en CUDA y CPU.

Verifica:
  1. Paridad 100% exacta: 24 tokens generados para 4 prompts distintos en serie (B=1, slot 0)
     vs simultáneos en decode_batch (B=4, slots 0..3), tanto en CUDA como en CPU.
  2. Regresión cero en APIs legacy sobre slot 0.
  3. Benchmark real de throughput agregado: B=1, B=4 y B=8 en CUDA (RTX 3090) y CPU (AVX-512 16T).
"""
from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CUDA_LIB = ROOT / "build" / "libcodi.so"
DEFAULT_CPU_LIB = ROOT / "build-cpu" / "libcodi_cpu.so"
DEFAULT_MODEL = Path("/home/usuario/entrenamientos/fabrica/v10-codi-es/v10-codi-es-w4lm8g32.bacodi")
DEFAULT_TOKENIZER = Path("/home/usuario/entrenamientos/fabrica/v10-codi-es/adaptador")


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


class CodiEngineFFI:
    def __init__(self, lib_path: Path, model_path: Path, device_index: int = 0) -> None:
        self._lib = ctypes.CDLL(str(lib_path))
        self._bind()
        err = ctypes.create_string_buffer(512)
        self._handle = self._lib.codi_engine_open(
            str(model_path).encode("utf-8"),
            ctypes.c_int32(device_index),
            err,
            len(err),
        )
        if not self._handle:
            raise RuntimeError(f"codi_engine_open falló ({lib_path.name}): {err.value.decode()}")
        self.info = self.get_info()

    def _bind(self) -> None:
        L = self._lib
        L.codi_engine_open.argtypes = [ctypes.c_char_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_size_t]
        L.codi_engine_open.restype = ctypes.c_void_p
        L.codi_engine_close.argtypes = [ctypes.c_void_p]
        L.codi_engine_close.restype = None
        L.codi_engine_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(CodiModelInfo)]
        L.codi_engine_get_info.restype = ctypes.c_int
        L.codi_engine_reset_session.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.codi_engine_reset_session.restype = ctypes.c_int
        L.codi_engine_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t]
        L.codi_engine_prefill.restype = ctypes.c_int
        L.codi_engine_run_codi_and_sample_graph.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        L.codi_engine_run_codi_and_sample_graph.restype = ctypes.c_int
        L.codi_engine_decode_step_graph.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        L.codi_engine_decode_step_graph.restype = ctypes.c_int

        # Concurrencia Nivel 2
        L.codi_engine_set_max_slots.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        L.codi_engine_set_max_slots.restype = ctypes.c_int
        L.codi_engine_get_max_slots.argtypes = [ctypes.c_void_p]
        L.codi_engine_get_max_slots.restype = ctypes.c_uint32
        L.codi_engine_reset_slot.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int]
        L.codi_engine_reset_slot.restype = ctypes.c_int
        L.codi_engine_prefill_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
        ]
        L.codi_engine_prefill_slot.restype = ctypes.c_int
        L.codi_engine_run_codi_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        L.codi_engine_run_codi_batch.restype = ctypes.c_int
        L.codi_engine_decode_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        L.codi_engine_decode_batch.restype = ctypes.c_int

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.codi_engine_close(self._handle)
            self._handle = None

    def __enter__(self) -> "CodiEngineFFI":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def get_info(self) -> CodiModelInfo:
        info = CodiModelInfo()
        if self._lib.codi_engine_get_info(self._handle, ctypes.byref(info)) != 0:
            raise RuntimeError("codi_engine_get_info falló")
        return info

    def set_max_slots(self, n: int) -> None:
        if self._lib.codi_engine_set_max_slots(self._handle, ctypes.c_uint32(n)) != 0:
            raise RuntimeError(f"codi_engine_set_max_slots({n}) falló")
        got = int(self._lib.codi_engine_get_max_slots(self._handle))
        if got != n:
            raise RuntimeError(f"get_max_slots() devolvió {got}, esperaba {n}")

    def reset_session(self, restore_prefix: bool) -> None:
        if self._lib.codi_engine_reset_session(self._handle, int(restore_prefix)) != 0:
            raise RuntimeError("codi_engine_reset_session falló")

    def prefill(self, ids: list[int]) -> None:
        arr = (ctypes.c_uint32 * len(ids))(*ids)
        if self._lib.codi_engine_prefill(self._handle, arr, len(ids)) != 0:
            raise RuntimeError("codi_engine_prefill falló")

    def run_codi_graph(self, k: int) -> int:
        out = ctypes.c_uint32(0)
        if self._lib.codi_engine_run_codi_and_sample_graph(self._handle, ctypes.c_uint32(k), ctypes.byref(out)) != 0:
            raise RuntimeError("codi_engine_run_codi_and_sample_graph falló")
        return int(out.value)

    def decode_step_graph(self, tok: int) -> int:
        out = ctypes.c_uint32(0)
        if self._lib.codi_engine_decode_step_graph(self._handle, ctypes.c_uint32(tok), ctypes.byref(out)) != 0:
            raise RuntimeError("codi_engine_decode_step_graph falló")
        return int(out.value)

    def reset_slot(self, slot_id: int, restore_prefix: bool) -> None:
        if self._lib.codi_engine_reset_slot(self._handle, ctypes.c_uint32(slot_id), int(restore_prefix)) != 0:
            raise RuntimeError(f"codi_engine_reset_slot({slot_id}) falló")

    def prefill_slot(self, slot_id: int, ids: list[int]) -> None:
        arr = (ctypes.c_uint32 * len(ids))(*ids)
        if self._lib.codi_engine_prefill_slot(self._handle, ctypes.c_uint32(slot_id), arr, len(ids)) != 0:
            raise RuntimeError(f"codi_engine_prefill_slot({slot_id}) falló")

    def run_codi_batch(self, slot_ids: list[int], k: int) -> list[int]:
        n = len(slot_ids)
        s_arr = (ctypes.c_uint32 * n)(*slot_ids)
        o_arr = (ctypes.c_uint32 * n)()
        if self._lib.codi_engine_run_codi_batch(self._handle, s_arr, n, ctypes.c_uint32(k), o_arr) != 0:
            raise RuntimeError("codi_engine_run_codi_batch falló")
        return [int(o_arr[i]) for i in range(n)]

    def decode_batch(self, slot_ids: list[int], in_tokens: list[int]) -> list[int]:
        n = len(slot_ids)
        s_arr = (ctypes.c_uint32 * n)(*slot_ids)
        t_arr = (ctypes.c_uint32 * n)(*in_tokens)
        o_arr = (ctypes.c_uint32 * n)()
        if self._lib.codi_engine_decode_batch(self._handle, s_arr, t_arr, n, o_arr) != 0:
            raise RuntimeError("codi_engine_decode_batch falló")
        return [int(o_arr[i]) for i in range(n)]


def build_prompts(tok_dir: Path) -> list[list[int]]:
    texts = [
        "<|im_start|>user\nApagá la luz del estudio 1 y subí el volumen de la música.<|im_end|>\n<|im_start|>assistant\n",
        "<|im_start|>user\n¿Qué temperatura hace en Buenos Aires hoy?<|im_end|>\n<|im_start|>assistant\n",
        "<|im_start|>user\nProgramá la grabación del canal 3 para las 20:00 horas.<|im_end|>\n<|im_start|>assistant\n",
        "<|im_start|>user\nDame el estado de las cámaras de vigilancia del edificio.<|im_end|>\n<|im_start|>assistant\n",
        "<|im_start|>user\nEnviá un mensaje al equipo de producción avisando que salimos al aire.<|im_end|>\n<|im_start|>assistant\n",
        "<|im_start|>user\nCambiá la escena del switcher a cámara principal con zócalo de noticias.<|im_end|>\n<|im_start|>assistant\n",
        "<|im_start|>user\nVerificá el nivel de audio del micrófono 2 y activá el compresor.<|im_end|>\n<|im_start|>assistant\n",
        "<|im_start|>user\nListame los próximos tres eventos agendados en la grilla de hoy.<|im_end|>\n<|im_start|>assistant\n",
    ]
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=True)
        return [tok.encode(t, add_special_tokens=False) for t in texts]
    except Exception:
        # Fallback determinista si no hay transformers
        return [[151644, 872, 198, 1000 + i * 37, 2000 + i * 19, 3000 + i * 11, 151645, 198] for i in range(8)]


def run_backend_suite(
    name: str,
    lib_path: Path,
    model_path: Path,
    prompts: list[list[int]],
    device_index: int,
    n_gen_parity: int,
    n_gen_bench: int,
    tp_base: int,
    tp_total: int,
) -> dict:
    print(f"\n==================== [{name}] {lib_path.name} ====================", flush=True)
    with CodiEngineFFI(lib_path, model_path, device_index=device_index) as eng:
        use_snap = bool(eng.info.has_prefix_snapshot)
        codi_k = int(eng.info.codi_k)
        state_1 = eng.get_info().vram_state_bytes

        # 1. Generar 4 prompts en serie (B=1, API legacy sobre slot 0)
        ref_seqs: list[list[int]] = []
        for idx in range(4):
            eng.reset_session(restore_prefix=use_snap)
            eng.prefill(prompts[idx])
            tok = eng.run_codi_graph(codi_k)
            seq = [tok]
            for _ in range(n_gen_parity - 1):
                tok = eng.decode_step_graph(tok)
                seq.append(tok)
            ref_seqs.append(seq)
            print(
                f'@@TP hecho={tp_base + idx + 1} total={tp_total} unidad=pasos detalle="{name}: ref B=1 prompt {idx+1}/4"',
                flush=True,
            )

        # 2. Reservar 16 slots y medir delta de memoria por slot (Prefix KV Zero-Copy!)
        eng.set_max_slots(16)
        state_16 = eng.get_info().vram_state_bytes
        per_slot_mb = (state_16 - state_1) / (15.0 * 1024 * 1024)
        print(
            f"[{name}] Memoria estado: 1 slot={state_1/(1024**2):.1f} MB, 16 slots={state_16/(1024**2):.1f} MB "
            f"(+{per_slot_mb:.1f} MB/slot)",
            flush=True,
        )

        # Medir latencia real de reset_slot(restore_prefix=True)
        cuda_sync = None
        if name == "CUDA":
            try:
                cudart = ctypes.CDLL("libcudart.so")
                cuda_sync = cudart.cudaDeviceSynchronize
            except Exception:
                cuda_sync = None
        eng.reset_slot(0, restore_prefix=use_snap)
        if cuda_sync:
            cuda_sync()
        n_resets = 20
        t_r0 = time.perf_counter()
        for r in range(n_resets):
            eng.reset_slot(r % 16, restore_prefix=use_snap)
        if cuda_sync:
            cuda_sync()
        reset_ms = (time.perf_counter() - t_r0) * 1000.0 / n_resets
        print(f"[{name}] reset_slot(restore_prefix={use_snap}): {reset_ms:.3f} ms/slot (promedio {n_resets}x)", flush=True)

        # 3. Paridad 100% exacta: 4 prompts simultáneos en slots 0..3
        for idx in range(4):
            eng.reset_slot(idx, restore_prefix=use_snap)
            eng.prefill_slot(idx, prompts[idx])
        sids4 = [0, 1, 2, 3]
        cur = eng.run_codi_batch(sids4, codi_k)
        batch_seqs = [[t] for t in cur]
        for _ in range(n_gen_parity - 1):
            cur = eng.decode_batch(sids4, cur)
            for idx in range(4):
                batch_seqs[idx].append(cur[idx])

        matches = 0
        total_toks = 4 * n_gen_parity
        for idx in range(4):
            m_i = sum(1 for a, b in zip(ref_seqs[idx], batch_seqs[idx]) if a == b)
            matches += m_i
            if m_i != n_gen_parity:
                print(f"  [MISMATCH] prompt {idx}: ref={ref_seqs[idx][:8]} vs batch={batch_seqs[idx][:8]}", flush=True)
        parity_pct = 100.0 * matches / total_toks
        print(f"[{name}] Paridad B=4 vs B=1: {matches}/{total_toks} tokens ({parity_pct:.2f}%)", flush=True)
        print(
            f'@@TP hecho={tp_base + 5} total={tp_total} unidad=pasos detalle="{name}: paridad {matches}/{total_toks} ({parity_pct:.1f}%)"',
            flush=True,
        )
        if matches != total_toks:
            raise AssertionError(f"[{name}] Paridad falló: {matches}/{total_toks}")

        # 4. Verificar regresión cero en API legacy tras set_max_slots(8)
        eng.reset_session(restore_prefix=use_snap)
        eng.prefill(prompts[0])
        t0 = eng.run_codi_graph(codi_k)
        t1 = eng.decode_step_graph(t0)
        assert [t0, t1] == ref_seqs[0][:2], f"[{name}] Regresión legacy slot 0: {[t0, t1]} != {ref_seqs[0][:2]}"

        # 5. Benchmark throughput agregado: B=1, B=4, B=8
        bench_results: dict[int, dict[str, float]] = {}
        for bi, B in enumerate([1, 4, 8]):
            sids = list(range(B))
            for s in sids:
                eng.reset_slot(s, restore_prefix=use_snap)
                eng.prefill_slot(s, prompts[s % len(prompts)])
            cur = eng.run_codi_batch(sids, codi_k)
            # Warmup (2 pasos)
            for _ in range(2):
                cur = eng.decode_batch(sids, cur)
            t_start = time.perf_counter()
            for _ in range(n_gen_bench):
                cur = eng.decode_batch(sids, cur)
            elapsed = time.perf_counter() - t_start
            ms_step = (elapsed / n_gen_bench) * 1000.0
            agg_tps = (B * n_gen_bench) / elapsed
            slot_tps = n_gen_bench / elapsed
            bench_results[B] = {
                "ms_step": ms_step,
                "agg_tps": agg_tps,
                "slot_tps": slot_tps,
            }
            print(
                f"[{name}] B={B}: {agg_tps:7.1f} tok/s agregados | {slot_tps:6.1f} tok/s/slot | {ms_step:6.2f} ms/paso",
                flush=True,
            )
            print(
                f'@@TP hecho={tp_base + 6 + bi} total={tp_total} unidad=pasos detalle="{name} B={B}: {agg_tps:.1f} tok/s"',
                flush=True,
            )

        return {
            "backend": name,
            "parity_matches": matches,
            "parity_total": total_toks,
            "per_slot_mb": per_slot_mb,
            "reset_ms": reset_ms,
            "bench": bench_results,
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["cuda", "cpu", "both"], default="both")
    ap.add_argument("--cuda-lib", type=Path, default=DEFAULT_CUDA_LIB)
    ap.add_argument("--cpu-lib", type=Path, default=DEFAULT_CPU_LIB)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    ap.add_argument("--cuda-dev", type=int, default=0)
    ap.add_argument("--cpu-threads", type=int, default=16)
    ap.add_argument("--parity-tokens", type=int, default=24)
    ap.add_argument("--bench-steps", type=int, default=40)
    args = ap.parse_args()

    prompts = build_prompts(args.tokenizer)
    steps_per_backend = 8

    if args.backend == "cuda":
        run_backend_suite(
            "CUDA", args.cuda_lib, args.model, prompts, args.cuda_dev,
            args.parity_tokens, args.bench_steps, 0, steps_per_backend,
        )
    elif args.backend == "cpu":
        run_backend_suite(
            "CPU", args.cpu_lib, args.model, prompts, args.cpu_threads,
            args.parity_tokens, args.bench_steps, 0, steps_per_backend,
        )
    else:
        run_backend_suite(
            "CUDA", args.cuda_lib, args.model, prompts, args.cuda_dev,
            args.parity_tokens, args.bench_steps, 0, steps_per_backend * 2,
        )
        run_backend_suite(
            "CPU", args.cpu_lib, args.model, prompts, args.cpu_threads,
            args.parity_tokens, args.bench_steps, steps_per_backend, steps_per_backend * 2,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

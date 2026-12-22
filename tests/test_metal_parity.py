#!/usr/bin/env python3
"""Test de paridad, determinismo, verify_tokens lossless y benchmark para Apple Silicon Metal.

Diseñado con cero dependencias externas obligatorias (solo stdlib + ctypes; numpy/torch opcionales),
listo para correr directamente en una MacBook Pro M1/M2/M3/M4 igual que bench_remote_4750u.py.
"""
from __future__ import annotations

import argparse
import ctypes
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIB = ROOT / "build-metal" / "libcodi_metal.dylib"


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


class MetalCodiEngine:
    """Wrapper minimalista stdlib+ctypes sobre build-metal/libcodi_metal.dylib."""

    def __init__(self, lib_path: Path, model_path: Path, device_index: int = -1):
        self._lib = ctypes.CDLL(str(lib_path))
        self._bind_api()
        err_buf = ctypes.create_string_buffer(1024)
        self._handle = self._lib.codi_engine_open(
            str(model_path).encode("utf-8"),
            ctypes.c_int32(device_index),
            err_buf,
            len(err_buf),
        )
        if not self._handle:
            raise RuntimeError(f"codi_engine_open falló: {err_buf.value.decode('utf-8', errors='replace')}")
        self.info = CodiModelInfo()
        if self._lib.codi_engine_get_info(self._handle, ctypes.byref(self.info)) != 0:
            raise RuntimeError("codi_engine_get_info falló")

    def _bind_api(self) -> None:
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
        L.codi_engine_step_codi.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        L.codi_engine_step_codi.restype = ctypes.c_int
        L.codi_engine_decode_greedy.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        L.codi_engine_decode_greedy.restype = ctypes.c_int
        L.codi_engine_eval_logits.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        L.codi_engine_eval_logits.restype = ctypes.c_size_t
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
        L.codi_engine_verify_tokens.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        L.codi_engine_verify_tokens.restype = ctypes.c_int
        L.codi_engine_hibernate.argtypes = [ctypes.c_void_p]
        L.codi_engine_hibernate.restype = None
        L.codi_engine_wake.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        L.codi_engine_wake.restype = ctypes.c_int
        L.codi_engine_is_hibernated.argtypes = [ctypes.c_void_p]
        L.codi_engine_is_hibernated.restype = ctypes.c_int
        L.codi_metal_get_device_info.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        L.codi_metal_get_device_info.restype = ctypes.c_int

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.codi_engine_close(self._handle)
            self._handle = None

    def __enter__(self) -> "MetalCodiEngine":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def device_info(self) -> tuple[str, int, bool, int]:
        name_buf = ctypes.create_string_buffer(256)
        max_tg = ctypes.c_uint32(0)
        unified = ctypes.c_uint32(0)
        rec_ws = ctypes.c_uint64(0)
        rc = self._lib.codi_metal_get_device_info(
            self._handle,
            name_buf,
            len(name_buf),
            ctypes.byref(max_tg),
            ctypes.byref(unified),
            ctypes.byref(rec_ws),
        )
        if rc != 0:
            raise RuntimeError("codi_metal_get_device_info falló")
        return (
            name_buf.value.decode("utf-8", errors="replace"),
            int(max_tg.value),
            bool(unified.value),
            int(rec_ws.value),
        )

    def reset_session(self, restore_prefix: bool = False) -> None:
        if self._lib.codi_engine_reset_session(self._handle, int(restore_prefix)) != 0:
            raise RuntimeError("codi_engine_reset_session falló")

    def prefill(self, token_ids: list[int]) -> None:
        arr = (ctypes.c_uint32 * len(token_ids))(*token_ids)
        if self._lib.codi_engine_prefill(self._handle, arr, len(token_ids)) != 0:
            raise RuntimeError("codi_engine_prefill falló")

    def run_codi_and_sample_graph(self, k: int) -> int:
        out = ctypes.c_uint32(0)
        if self._lib.codi_engine_run_codi_and_sample_graph(self._handle, k, ctypes.byref(out)) != 0:
            raise RuntimeError("codi_engine_run_codi_and_sample_graph falló")
        return int(out.value)

    def decode_step_graph(self, in_tok: int) -> int:
        out = ctypes.c_uint32(0)
        if self._lib.codi_engine_decode_step_graph(self._handle, in_tok, ctypes.byref(out)) != 0:
            raise RuntimeError("codi_engine_decode_step_graph falló")
        return int(out.value)

    def verify_tokens(self, draft_tokens: list[int]) -> list[int]:
        n = len(draft_tokens)
        in_arr = (ctypes.c_uint32 * n)(*draft_tokens)
        out_arr = (ctypes.c_uint32 * n)()
        n_acc = ctypes.c_size_t(0)
        if self._lib.codi_engine_verify_tokens(self._handle, in_arr, n, out_arr, ctypes.byref(n_acc)) != 0:
            raise RuntimeError("codi_engine_verify_tokens falló")
        return [int(out_arr[i]) for i in range(int(n_acc.value))]

    def eval_logits(self, prompt_ids: list[int], run_codi: bool = True, use_prefix_snapshot: bool = False) -> list[float]:
        v_act = int(self.info.active_vocab_size)
        in_arr = (ctypes.c_uint32 * len(prompt_ids))(*prompt_ids)
        out_arr = (ctypes.c_float * v_act)()
        written = self._lib.codi_engine_eval_logits(
            self._handle,
            in_arr,
            len(prompt_ids),
            int(run_codi),
            int(use_prefix_snapshot),
            out_arr,
            v_act,
        )
        if written != v_act:
            raise RuntimeError(f"codi_engine_eval_logits retornó {written} != {v_act}")
        return [float(out_arr[i]) for i in range(v_act)]

    def hibernate(self) -> None:
        self._lib.codi_engine_hibernate(self._handle)

    def wake(self) -> None:
        err_buf = ctypes.create_string_buffer(1024)
        if self._lib.codi_engine_wake(self._handle, err_buf, len(err_buf)) != 0:
            raise RuntimeError(f"codi_engine_wake falló: {err_buf.value.decode('utf-8', errors='replace')}")

    def is_hibernated(self) -> bool:
        return bool(self._lib.codi_engine_is_hibernated(self._handle))


def run_standalone_metal_suite(
    lib_path: Path,
    model_path: Path,
    device_index: int = -1,
    decode_tokens: int = 16,
    prompt_ids: list[int] | None = None,
) -> dict:
    if prompt_ids is None:
        prompt_ids = [151644, 872, 198, 3838, 1234, 5678, 910, 1112]

    print("@@TP pasos=open,parity_verify,determinism,bench", flush=True)
    print(f'@@TP fase=open tope=120 detalle="Abriendo {model_path.name} en Metal (Zero-Copy)"', flush=True)

    t0 = time.perf_counter()
    with MetalCodiEngine(lib_path, model_path, device_index=device_index) as eng:
        open_ms = (time.perf_counter() - t0) * 1000.0
        dev_name, max_tg, unified, rec_ws = eng.device_info()
        info = eng.info
        use_snap = bool(info.has_prefix_snapshot and info.prefix_num_tokens > 0)
        print(
            f"  [metal] device={dev_name} | unified={unified} | max_tg={max_tg} | "
            f"rec_working_set={rec_ws / (1024**3):.2f} GiB | open={open_ms:.1f} ms",
            flush=True,
        )
        print(
            f"  [model] D={info.hidden_size} inter={info.intermediate_size} L={info.num_layers} "
            f"V_act={info.active_vocab_size} K={info.codi_k} prefix={info.prefix_num_tokens} | "
            f"weights={info.vram_weights_bytes / (1024**3):.2f} GiB state={info.vram_state_bytes / (1024**2):.1f} MiB",
            flush=True,
        )
        print(f'@@TP hecho=1 total=1 unidad=modelos detalle="Abierto en {open_ms:.1f} ms"', flush=True)

        # 1. Finite logits + sequential reference + verify_tokens lossless parity (full accept & partial rollback!)
        print('@@TP fase=parity_verify tope=180 detalle="Verificando logits, verify_tokens lossless y rollback"', flush=True)
        logits = eng.eval_logits(prompt_ids, run_codi=True, use_prefix_snapshot=use_snap)
        assert all(math.isfinite(x) for x in logits), "NaN/Inf detectado en logits Metal!"
        print('@@TP hecho=1 total=4 unidad=checks detalle="eval_logits finito OK"', flush=True)

        # Sequential reference (8 tokens)
        eng.reset_session(restore_prefix=use_snap)
        eng.prefill(prompt_ids)
        tok0 = eng.run_codi_and_sample_graph(info.codi_k)
        ref_seq = [tok0]
        cur = tok0
        for _ in range(7):
            cur = eng.decode_step_graph(cur)
            ref_seq.append(cur)

        # Test A: verify_tokens with 100% matching draft [tok0, tok1, tok2, tok3, tok4, tok5] -> should accept all 6!
        eng.reset_session(restore_prefix=use_snap)
        eng.prefill(prompt_ids)
        t_v0 = eng.run_codi_and_sample_graph(info.codi_k)
        assert t_v0 == ref_seq[0]
        acc_all = eng.verify_tokens(ref_seq[:6])
        assert acc_all == ref_seq[1:7], f"verify_tokens full-accept mismatch: got {acc_all} != {ref_seq[1:7]}"
        t_after = eng.decode_step_graph(acc_all[-1])
        assert t_after == ref_seq[7], f"Post full-accept decode mismatch: got {t_after} != {ref_seq[7]}"
        print('@@TP hecho=2 total=4 unidad=checks detalle="verify_tokens full-accept (6/6) OK"', flush=True)

        # Test B: verify_tokens with corrupted draft at index 3 -> forces partial rollback (n_acc = 3 < 6)!
        bad_tok = (ref_seq[3] + 7) % max(1, int(info.active_vocab_size))
        if bad_tok == ref_seq[3]:
            bad_tok = (bad_tok + 1) % max(1, int(info.active_vocab_size))
        corrupt_draft = [ref_seq[0], ref_seq[1], ref_seq[2], bad_tok, ref_seq[4], ref_seq[5]]

        eng.reset_session(restore_prefix=use_snap)
        eng.prefill(prompt_ids)
        t_v0 = eng.run_codi_and_sample_graph(info.codi_k)
        assert t_v0 == ref_seq[0]
        acc_part = eng.verify_tokens(corrupt_draft)
        assert acc_part == ref_seq[1:4], f"verify_tokens partial-rollback mismatch: got {acc_part} != {ref_seq[1:4]}"
        # Continue decoding sequentially after rollback -> MUST match ref_seq[4..7] 100%!
        tail = []
        cur = acc_part[-1]
        for _ in range(4):
            cur = eng.decode_step_graph(cur)
            tail.append(cur)
        assert tail == ref_seq[4:8], f"Post-rollback state diverged: got {tail} != {ref_seq[4:8]}"
        print('@@TP hecho=3 total=4 unidad=checks detalle="verify_tokens partial-rollback (3/6 + tail) OK"', flush=True)

        # Test C: hibernate + wake
        eng.hibernate()
        assert eng.is_hibernated(), "Expected hibernated=True"
        eng.wake()
        assert not eng.is_hibernated(), "Expected hibernated=False"
        eng.reset_session(restore_prefix=use_snap)
        eng.prefill(prompt_ids)
        t_wake = eng.run_codi_and_sample_graph(info.codi_k)
        assert t_wake == ref_seq[0], f"Wake token mismatch: {t_wake} != {ref_seq[0]}"
        print('@@TP hecho=4 total=4 unidad=checks detalle="hibernate/wake OK"', flush=True)

        # 2. Determinism (5 repetitions)
        print('@@TP fase=determinism tope=180 detalle="Determinismo 5/5 corridas Metal"', flush=True)
        for rep in range(5):
            eng.reset_session(restore_prefix=use_snap)
            eng.prefill(prompt_ids)
            s0 = eng.run_codi_and_sample_graph(info.codi_k)
            s1 = eng.decode_step_graph(s0)
            s2 = eng.decode_step_graph(s1)
            assert [s0, s1, s2] == ref_seq[:3], f"Non-deterministic run {rep}: {[s0, s1, s2]} != {ref_seq[:3]}"
            print(f'@@TP hecho={rep + 1} total=5 unidad=corridas detalle="run {rep + 1}/5 identico"', flush=True)

        # 3. Throughput benchmark
        print(f'@@TP fase=bench tope=180 detalle="Benchmark Metal ({decode_tokens} tokens decode)"', flush=True)
        t_r0 = time.perf_counter()
        eng.reset_session(restore_prefix=use_snap)
        reset_ms = (time.perf_counter() - t_r0) * 1000.0

        t_p0 = time.perf_counter()
        eng.prefill(prompt_ids)
        prefill_ms = (time.perf_counter() - t_p0) * 1000.0

        t_c0 = time.perf_counter()
        tok = eng.run_codi_and_sample_graph(info.codi_k)
        codi_ms = (time.perf_counter() - t_c0) * 1000.0

        # Warmup 1 decode
        tok = eng.decode_step_graph(tok)

        t_d0 = time.perf_counter()
        for i in range(decode_tokens):
            tok = eng.decode_step_graph(tok)
            print(f'@@TP hecho={i + 1} total={decode_tokens} unidad=tokens detalle="tok={tok}"', flush=True)
        dec_s = time.perf_counter() - t_d0
        tok_s = decode_tokens / dec_s if dec_s > 0 else 0.0

        # Measure 6-token verify_tokens batch latency
        t_vb0 = time.perf_counter()
        _ = eng.verify_tokens([tok, 1, 2, 3, 4, 5])
        verify6_ms = (time.perf_counter() - t_vb0) * 1000.0

        print(
            f"  [bench] open={open_ms:.1f} ms | reset={reset_ms:.2f} ms | "
            f"prefill({len(prompt_ids)}t)={prefill_ms:.1f} ms | CODI K={info.codi_k}: {codi_ms:.1f} ms | "
            f"decode={tok_s:.2f} tok/s ({(dec_s * 1000.0) / decode_tokens:.1f} ms/tok) | "
            f"verify(M=6)={verify6_ms:.1f} ms",
            flush=True,
        )
        print(f'@@TP resultado="ok Metal {dev_name}: {tok_s:.2f} tok/s, CODI {codi_ms:.1f} ms"', flush=True)
        return {
            "device": dev_name,
            "open_ms": open_ms,
            "reset_ms": reset_ms,
            "prefill_ms": prefill_ms,
            "codi_ms": codi_ms,
            "decode_tok_s": tok_s,
            "verify6_ms": verify6_ms,
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="Paridad lossless + benchmark para Apple Silicon Metal")
    ap.add_argument("--lib", type=Path, default=DEFAULT_LIB)
    ap.add_argument("--model", type=Path, required=True, help="Ruta a archivo .bacodi/.codi")
    ap.add_argument("--device", type=int, default=-1)
    ap.add_argument("--decode-tokens", type=int, default=16)
    args = ap.parse_args()

    if not args.lib.exists():
        print(f"ERROR: no existe {args.lib}. Compilá primero con: python3 tools/build_metal.py", file=sys.stderr)
        return 2
    if not args.model.exists():
        print(f"ERROR: no existe modelo {args.model}", file=sys.stderr)
        return 2

    run_standalone_metal_suite(
        lib_path=args.lib,
        model_path=args.model,
        device_index=args.device,
        decode_tokens=args.decode_tokens,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

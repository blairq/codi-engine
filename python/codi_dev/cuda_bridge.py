"""Wrapper ctypes sobre libcodi.so (C ABI) para tests de paridad y benchmark."""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np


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


class CudaCodiEngine:
    """Interfaz Python hacia libcodi.so compilada en CUDA (modo release)."""

    def __init__(self, lib_path: str | Path, model_path: str | Path, device_index: int = 0):
        self._lib = ctypes.CDLL(str(lib_path))
        self._bind_signatures()

        err_buf = ctypes.create_string_buffer(512)
        self._handle = self._lib.codi_engine_open(
            str(model_path).encode("utf-8"),
            ctypes.c_int32(device_index),
            err_buf,
            ctypes.c_size_t(len(err_buf)),
        )
        if not self._handle:
            raise RuntimeError(f"codi_engine_open falló: {err_buf.value.decode('utf-8', errors='replace')}")

        self.info = CodiModelInfo()
        self._lib.codi_engine_get_info(self._handle, ctypes.byref(self.info))

    def _bind_signatures(self) -> None:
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

        L.codi_engine_copy_last_logits.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        L.codi_engine_copy_last_logits.restype = ctypes.c_size_t

        L.codi_engine_hibernate.argtypes = [ctypes.c_void_p]
        L.codi_engine_hibernate.restype = None

        L.codi_engine_wake.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        L.codi_engine_wake.restype = ctypes.c_int

        L.codi_engine_is_hibernated.argtypes = [ctypes.c_void_p]
        L.codi_engine_is_hibernated.restype = ctypes.c_int

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.codi_engine_close(self._handle)
            self._handle = None

    def __enter__(self) -> "CudaCodiEngine":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def reset_session(self, restore_prefix: bool = False) -> None:
        rc = self._lib.codi_engine_reset_session(self._handle, int(restore_prefix))
        if rc != 0:
            raise RuntimeError("codi_engine_reset_session falló")

    def prefill(self, token_ids: list[int]) -> None:
        arr = (ctypes.c_uint32 * len(token_ids))(*token_ids)
        rc = self._lib.codi_engine_prefill(self._handle, arr, len(token_ids))
        if rc != 0:
            raise RuntimeError("codi_engine_prefill falló")

    def step_codi_eager(self, k: int) -> None:
        rc = self._lib.codi_engine_step_codi(self._handle, ctypes.c_uint32(k))
        if rc != 0:
            raise RuntimeError("codi_engine_step_codi falló")

    def decode_greedy(self) -> int:
        tok = ctypes.c_uint32(0)
        rc = self._lib.codi_engine_decode_greedy(self._handle, ctypes.byref(tok))
        if rc != 0:
            raise RuntimeError("codi_engine_decode_greedy falló")
        return int(tok.value)

    def run_codi_and_sample_graph(self, k: int) -> int:
        tok = ctypes.c_uint32(0)
        rc = self._lib.codi_engine_run_codi_and_sample_graph(self._handle, ctypes.c_uint32(k), ctypes.byref(tok))
        if rc != 0:
            raise RuntimeError("codi_engine_run_codi_and_sample_graph falló")
        return int(tok.value)

    def decode_step_graph(self, in_token_id: int) -> int:
        tok = ctypes.c_uint32(0)
        rc = self._lib.codi_engine_decode_step_graph(
            self._handle, ctypes.c_uint32(in_token_id), ctypes.byref(tok)
        )
        if rc != 0:
            raise RuntimeError("codi_engine_decode_step_graph falló")
        return int(tok.value)

    def has_verify_tokens(self) -> bool:
        return hasattr(self._lib, "codi_engine_verify_tokens")

    def verify_tokens(self, draft_tokens: list[int]) -> list[int]:
        """Verificación especulativa lossless de [t_0, d_1, ..., d_{M-1}].
        Devuelve la lista de 1..M nuevos tokens aceptados (siempre >= 1)."""
        if not draft_tokens:
            return []
        if len(draft_tokens) == 1 or not self.has_verify_tokens():
            return [self.decode_step_graph(draft_tokens[0])]
        fn = self._lib.codi_engine_verify_tokens
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        fn.restype = ctypes.c_int
        n = len(draft_tokens)
        in_arr = (ctypes.c_uint32 * n)(*draft_tokens)
        out_arr = (ctypes.c_uint32 * n)()
        out_n = ctypes.c_size_t(0)
        rc = fn(self._handle, in_arr, n, out_arr, ctypes.byref(out_n))
        if rc != 0:
            raise RuntimeError(f"codi_engine_verify_tokens falló (rc={rc})")
        return [int(out_arr[i]) for i in range(out_n.value)]

    def copy_last_logits(self) -> np.ndarray:
        out = np.empty(self.info.active_vocab_size, dtype=np.float32)
        n = self._lib.codi_engine_copy_last_logits(
            self._handle, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), out.size
        )
        if n != self.info.active_vocab_size:
            raise RuntimeError(f"copy_last_logits devolvió {n} != {self.info.active_vocab_size}")
        return out

    def eval_logits(self, prompt_ids: list[int], run_codi: bool = True, use_prefix_snapshot: bool = False) -> np.ndarray:
        arr = (ctypes.c_uint32 * len(prompt_ids))(*prompt_ids)
        out = np.empty(self.info.active_vocab_size, dtype=np.float32)
        n = self._lib.codi_engine_eval_logits(
            self._handle,
            arr,
            len(prompt_ids),
            int(run_codi),
            int(use_prefix_snapshot),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.size,
        )
        if n != self.info.active_vocab_size:
            raise RuntimeError(f"eval_logits devolvió {n} != {self.info.active_vocab_size}")
        return out

    def hibernate(self) -> None:
        self._lib.codi_engine_hibernate(self._handle)

    def wake(self) -> None:
        err_buf = ctypes.create_string_buffer(512)
        rc = self._lib.codi_engine_wake(self._handle, err_buf, len(err_buf))
        if rc != 0:
            raise RuntimeError(f"codi_engine_wake falló: {err_buf.value.decode('utf-8', errors='replace')}")

    def is_hibernated(self) -> bool:
        return bool(self._lib.codi_engine_is_hibernated(self._handle))

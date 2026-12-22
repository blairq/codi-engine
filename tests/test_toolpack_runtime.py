#!/usr/bin/env python3
"""Test integral de Workstream A: .toolpack (CODITP01) + Router + LoRA CUDA/CPU + Nivel 2.

Valida contra v10-codi-es-w4lm8g32.bacodi:
  1. Formato binario CODITP01 (structs 256/192/64/32 B, alineación 16KB/256B, SHA-256)
     y rechazo estricto de SHA-256 corrupto o sign_seed incompatible.
  2. Hot-load / list / get_trie_json / hot-unload en CUDA y CPU.
  3. step_codi_batch + route_slot + get_slot_route_confidence:
     - Prosa (0 packs), top-1 (1 pack, w=1.0), top-2 (2 packs, g1+g2=1.0) en modos coseno y lineal.
     - Paridad exacta de routing CUDA vs CPU.
  4. set_slot_toolpacks + paridad numérica CUDA vs CPU:
     - 0 packs (regresión cero vs baseline sin toolpacks).
     - 1 pack activo (LoRA en GDN + Attn + MLP incluyendo MLP_GATE/MLP_UP intercalados).
     - 2 packs activos (g1*LoRA1 + g2*LoRA2).
     - Nivel 2 multi-slot heterogéneo (slot 0 = prosa, slot 1 = pack A, slot 2 = 0.6*A + 0.4*B).
     - verify_tokens especulativo 100% exacto con ToolPack activo.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CUDA_LIB = ROOT / "build" / "libcodi.so"
DEFAULT_CPU_LIB = ROOT / "build-cpu" / "libcodi_cpu.so"
DEFAULT_MODEL = Path("/home/usuario/entrenamientos/fabrica/v10-codi-es/v10-codi-es-w4lm8g32.bacodi")

SECTION_ALIGN = 16384
TENSOR_ALIGN = 256

TP_FLAG_HADAMARD_ROTATED = 1 << 0
TP_FLAG_HAS_ROUTER_LINEAR = 1 << 1
TP_FLAG_HAS_NEG_PROTOTYPE = 1 << 2
TP_FLAG_HAS_TRIE_JSON = 1 << 4

HEADER_FMT = "<8sIIQ4If5I10Q32s32s48s"
ROUTER_FMT = "<64s64sIIffffII32s"
LORA_ENTRY_FMT = "<4H2I6Q"
TRIE_HDR_FMT = "<4I16s"

assert struct.calcsize(HEADER_FMT) == 256
assert struct.calcsize(ROUTER_FMT) == 192
assert struct.calcsize(LORA_ENTRY_FMT) == 64
assert struct.calcsize(TRIE_HDR_FMT) == 32


def tp_progress(hecho: int, total: int, detalle: str) -> None:
    print(f"@@TP hecho={hecho} total={total} unidad=casos detalle=\"{detalle}\"", flush=True)


def align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


def read_bacodi_hadamard_meta(model_path: Path) -> dict:
    """Lee flags y HadamardCodiMeta del .bacodi para construir toolpacks compatibles."""
    with open(model_path, "rb") as f:
        hdr = f.read(256)
        magic, version, flags, num_tensors, total_bytes = struct.unpack_from("<4sIIIQ", hdr, 0)
        assert magic == b"CODI" and version == 1
        # manifest_off(24), manifest_len(32), tensor_dir_off(40), tensor_dir_len(48), hadamard_off(56), hadamard_len(64)
        m_off, m_len, _, _, h_off, h_len = struct.unpack_from("<6Q", hdr, 24)
        f.seek(m_off)
        manifest = json.loads(f.read(m_len).decode("utf-8"))
        had = {
            "is_rotated": bool(flags & 1),
            "hidden_size": int(manifest["hidden_size"]),
            "intermediate_size": int(manifest["intermediate_size"]),
            "num_layers": int(manifest["num_layers"]),
            "layer_types": manifest.get("layer_types", []),
            "sign_seed": 0,
            "had_down_block": 0,
            "had_o_block": 0,
            "had_out_block": 0,
        }
        if h_off != 0 and h_len >= 32:
            f.seek(h_off)
            h_d, h_down, h_o, h_out, codi_k, sign_seed, eps, h_outer = struct.unpack("<6IfI", f.read(32))
            had.update(
                sign_seed=sign_seed,
                had_down_block=h_down,
                had_o_block=h_o,
                had_out_block=h_out,
                codi_k=codi_k,
            )
        return had


def build_synthetic_toolpack(
    out_path: Path,
    meta: dict,
    *,
    branch_name: str,
    parent_branch: str = "",
    router_mode: int = 0,
    threshold_tau: float = 0.35,
    router_bias: float = 0.0,
    router_temperature: float = 0.05,
    prototype: np.ndarray | None = None,
    router_w: np.ndarray | None = None,
    lora_seed: int = 1234,
    lora_scale: float = 0.015,
    rank: int = 4,
    trie_json: dict | None = None,
    corrupt_sha: bool = False,
    override_sign_seed: int | None = None,
) -> None:
    D = meta["hidden_size"]
    I = meta["intermediate_size"]
    L = meta["num_layers"]
    layer_types = meta["layer_types"]
    rng = np.random.default_rng(lora_seed)

    flags = TP_FLAG_HADAMARD_ROTATED if meta["is_rotated"] else 0
    if router_w is not None:
        flags |= TP_FLAG_HAS_ROUTER_LINEAR
    if trie_json is not None:
        flags |= TP_FLAG_HAS_TRIE_JSON

    if prototype is None:
        p = rng.standard_normal(D).astype(np.float32)
        p /= np.linalg.norm(p) + 1e-8
    else:
        p = np.asarray(prototype, dtype=np.float32).reshape(D)

    # Elegir 1 capa GDN y 1 capa Full-Attn en la mitad superior para cubrir todos los tipos de proyección
    gdn_layer = next(l for l in range(L // 2, L) if l < len(layer_types) and layer_types[l] != "full_attention")
    attn_layer = next(l for l in range(L // 2, L) if l < len(layer_types) and layer_types[l] == "full_attention")

    # Proyecciones: GDN (IN_QKV=0, IN_Z=1, OUT_PROJ=2, IN_B=10, IN_A=11),
    #               Attn (Q=3, K=4, V=5, O=6),
    #               MLP (GATE=7, UP=8, DOWN=9)
    specs = [
        (gdn_layer, 0, D, 8192),
        (gdn_layer, 1, D, 4096),
        (gdn_layer, 2, 4096, D),
        (gdn_layer, 10, D, 32),
        (gdn_layer, 11, D, 32),
        (gdn_layer, 7, D, I),
        (gdn_layer, 8, D, I),
        (gdn_layer, 9, I, D),
        (attn_layer, 3, D, 8192),
        (attn_layer, 4, D, 1024),
        (attn_layer, 5, D, 1024),
        (attn_layer, 6, 4096, D),
        (attn_layer, 9, I, D),
    ]

    meta_bytes = json.dumps({
        "format": "codi_toolpack_v1",
        "branch_name": branch_name,
        "parent_branch": parent_branch,
        "lora_r": rank,
    }).encode("utf-8")

    # Sección 1B: Router
    bname = branch_name.encode("utf-8")[:63]
    pname = parent_branch.encode("utf-8")[:63]
    router_hdr = struct.pack(
        ROUTER_FMT,
        bname.ljust(64, b"\x00"),
        pname.ljust(64, b"\x00"),
        router_mode,
        D,
        float(threshold_tau),
        float(router_bias),
        float(router_temperature),
        0.0,  # neg_weight
        1 if not parent_branch else 2,
        10,   # priority
        b"\x00" * 32,
    )
    router_payload = bytearray(router_hdr)
    router_payload += p.astype("<f4").tobytes()
    if router_w is not None:
        router_payload += np.asarray(router_w, dtype="<f4").reshape(D).tobytes()

    # Calcular offsets de secciones
    sec1a_off = SECTION_ALIGN
    sec1b_off = align_up(sec1a_off + len(meta_bytes), SECTION_ALIGN)
    sec2_off = align_up(sec1b_off + len(router_payload), SECTION_ALIGN)
    lora_dir_len = len(specs) * 64
    sec3_off = align_up(sec2_off + lora_dir_len, SECTION_ALIGN)

    # Construir pesos FP16 alineados a 256 B
    weights_blob = bytearray()
    entries_bytes = bytearray()
    for layer_idx, tid, in_f, out_f in specs:
        a = (rng.standard_normal((rank, in_f)) * lora_scale).astype("<f2")
        b = (rng.standard_normal((out_f, rank)) * lora_scale).astype("<f2")

        pad_a = align_up(len(weights_blob), TENSOR_ALIGN) - len(weights_blob)
        weights_blob += b"\x00" * pad_a
        a_off = sec3_off + len(weights_blob)
        a_raw = a.tobytes()
        weights_blob += a_raw

        pad_b = align_up(len(weights_blob), TENSOR_ALIGN) - len(weights_blob)
        weights_blob += b"\x00" * pad_b
        b_off = sec3_off + len(weights_blob)
        b_raw = b.tobytes()
        weights_blob += b_raw

        entries_bytes += struct.pack(
            LORA_ENTRY_FMT,
            layer_idx,
            tid,
            rank,
            1,  # FP16
            in_f,
            out_f,
            a_off,
            len(a_raw),
            b_off,
            len(b_raw),
            0,
            0,
        )

    weights_len = len(weights_blob)
    if trie_json is not None:
        sec4_off = align_up(sec3_off + weights_len, SECTION_ALIGN)
        tj_bytes = json.dumps(trie_json).encode("utf-8")
        trie_payload = struct.pack(TRIE_HDR_FMT, 0, len(tj_bytes), len(trie_json.get("tools", [])), 0, b"\x00" * 16) + tj_bytes
        total_file_bytes = align_up(sec4_off + len(trie_payload), SECTION_ALIGN)
    else:
        sec4_off = 0
        trie_payload = b""
        total_file_bytes = align_up(sec3_off + weights_len, SECTION_ALIGN)

    sign_seed = meta["sign_seed"] if override_sign_seed is None else override_sign_seed

    def pack_header(sha: bytes) -> bytes:
        return struct.pack(
            HEADER_FMT,
            b"CODITP01",
            1,
            flags,
            total_file_bytes,
            D,
            I,
            L,
            rank,
            float(rank),
            sign_seed,
            meta["had_down_block"],
            meta["had_o_block"],
            meta["had_out_block"],
            len(specs),
            sec1a_off,
            len(meta_bytes),
            sec1b_off,
            len(router_payload),
            sec2_off,
            lora_dir_len,
            sec3_off,
            weights_len,
            sec4_off,
            len(trie_payload),
            b"\x00" * 32,
            sha,
            b"\x00" * 48,
        )

    buf = bytearray(total_file_bytes)
    buf[0:256] = pack_header(b"\x00" * 32)
    buf[sec1a_off : sec1a_off + len(meta_bytes)] = meta_bytes
    buf[sec1b_off : sec1b_off + len(router_payload)] = router_payload
    buf[sec2_off : sec2_off + lora_dir_len] = entries_bytes
    buf[sec3_off : sec3_off + weights_len] = weights_blob
    if trie_payload:
        buf[sec4_off : sec4_off + len(trie_payload)] = trie_payload

    digest = hashlib.sha256(bytes(buf[:sec3_off])).digest()
    if corrupt_sha:
        digest = bytes([digest[0] ^ 0xFF]) + digest[1:]
    buf[176:208] = digest

    out_path.write_bytes(buf)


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


class CodiToolpackInfo(ctypes.Structure):
    _fields_ = [
        ("pack_id", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("lora_rank_max", ctypes.c_uint32),
        ("num_lora_entries", ctypes.c_uint32),
        ("router_mode", ctypes.c_uint32),
        ("tree_depth", ctypes.c_uint32),
        ("threshold_tau", ctypes.c_float),
        ("reserved_pad", ctypes.c_uint32),
        ("file_bytes", ctypes.c_uint64),
        ("vram_bytes", ctypes.c_uint64),
        ("branch_name", ctypes.c_char * 64),
        ("parent_branch", ctypes.c_char * 64),
        ("path", ctypes.c_char * 256),
    ]


class CodiRouterConfig(ctypes.Structure):
    _fields_ = [
        ("prose_threshold", ctypes.c_float),
        ("multi_branch_tau", ctypes.c_float),
        ("multi_branch_ratio", ctypes.c_float),
        ("merge_gain", ctypes.c_float),
        ("max_active_packs", ctypes.c_uint32),
        ("commit_steps", ctypes.c_uint32),
        ("disable_prose", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 1),
    ]


class EngineHandle:
    def __init__(self, lib_path: Path, model_path: Path) -> None:
        self.lib = ctypes.CDLL(str(lib_path))
        self._bind()
        err = ctypes.create_string_buffer(512)
        self.h = self.lib.codi_engine_open(str(model_path).encode(), ctypes.c_int32(0), err, len(err))
        if not self.h:
            raise RuntimeError(f"open failed ({lib_path.name}): {err.value.decode()}")
        self.info = CodiModelInfo()
        assert self.lib.codi_engine_get_info(self.h, ctypes.byref(self.info)) == 0

    def _bind(self) -> None:
        L = self.lib
        L.codi_engine_open.argtypes = [ctypes.c_char_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_size_t]
        L.codi_engine_open.restype = ctypes.c_void_p
        L.codi_engine_close.argtypes = [ctypes.c_void_p]
        L.codi_engine_close.restype = None
        L.codi_engine_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(CodiModelInfo)]
        L.codi_engine_get_info.restype = ctypes.c_int
        L.codi_engine_set_max_slots.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        L.codi_engine_set_max_slots.restype = ctypes.c_int
        L.codi_engine_reset_slot.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int]
        L.codi_engine_reset_slot.restype = ctypes.c_int
        L.codi_engine_prefill_slot.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t]
        L.codi_engine_prefill_slot.restype = ctypes.c_int
        L.codi_engine_run_codi_and_sample_graph.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
        L.codi_engine_run_codi_and_sample_graph.restype = ctypes.c_int
        L.codi_engine_decode_step_graph.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
        L.codi_engine_decode_step_graph.restype = ctypes.c_int
        L.codi_engine_copy_last_logits.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        L.codi_engine_copy_last_logits.restype = ctypes.c_size_t
        L.codi_engine_run_codi_batch.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
        L.codi_engine_run_codi_batch.restype = ctypes.c_int
        L.codi_engine_decode_batch.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint32)]
        L.codi_engine_decode_batch.restype = ctypes.c_int
        L.codi_engine_verify_tokens.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_size_t)]
        L.codi_engine_verify_tokens.restype = ctypes.c_int

        # ToolPack C ABI (10 funciones)
        L.codi_engine_load_toolpack.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_char_p, ctypes.c_size_t]
        L.codi_engine_load_toolpack.restype = ctypes.c_int
        L.codi_engine_unload_toolpack.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        L.codi_engine_unload_toolpack.restype = ctypes.c_int
        L.codi_engine_list_toolpacks.argtypes = [ctypes.c_void_p, ctypes.POINTER(CodiToolpackInfo), ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
        L.codi_engine_list_toolpacks.restype = ctypes.c_int
        L.codi_engine_step_codi_batch.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t, ctypes.c_uint32]
        L.codi_engine_step_codi_batch.restype = ctypes.c_int
        L.codi_engine_route_slot.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
        L.codi_engine_route_slot.restype = ctypes.c_int
        L.codi_engine_get_slot_route_confidence.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
        L.codi_engine_get_slot_route_confidence.restype = ctypes.c_int
        L.codi_engine_set_slot_toolpacks.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        L.codi_engine_set_slot_toolpacks.restype = ctypes.c_int
        L.codi_engine_set_router_config.argtypes = [ctypes.c_void_p, ctypes.POINTER(CodiRouterConfig)]
        L.codi_engine_set_router_config.restype = ctypes.c_int
        L.codi_engine_get_router_config.argtypes = [ctypes.c_void_p, ctypes.POINTER(CodiRouterConfig)]
        L.codi_engine_get_router_config.restype = ctypes.c_int
        L.codi_engine_get_toolpack_trie_json.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t]
        L.codi_engine_get_toolpack_trie_json.restype = ctypes.c_size_t

    def close(self) -> None:
        if self.h:
            self.lib.codi_engine_close(self.h)
            self.h = None

    def load_toolpack(self, path: Path) -> tuple[int, str]:
        pid = ctypes.c_uint32(0)
        err = ctypes.create_string_buffer(512)
        rc = self.lib.codi_engine_load_toolpack(self.h, str(path).encode(), ctypes.byref(pid), err, len(err))
        if rc != 0:
            return 0, err.value.decode()
        return int(pid.value), ""

    def unload_toolpack(self, pid: int) -> bool:
        return self.lib.codi_engine_unload_toolpack(self.h, ctypes.c_uint32(pid)) == 0

    def list_toolpacks(self) -> list[CodiToolpackInfo]:
        cnt = ctypes.c_size_t(0)
        assert self.lib.codi_engine_list_toolpacks(self.h, None, 0, ctypes.byref(cnt)) == 0
        n = int(cnt.value)
        if n == 0:
            return []
        arr = (CodiToolpackInfo * n)()
        assert self.lib.codi_engine_list_toolpacks(self.h, arr, n, ctypes.byref(cnt)) == 0
        return list(arr)

    def get_trie_json(self, pid: int) -> str:
        sz = int(self.lib.codi_engine_get_toolpack_trie_json(self.h, ctypes.c_uint32(pid), None, 0))
        if sz == 0:
            return ""
        buf = ctypes.create_string_buffer(sz + 1)
        self.lib.codi_engine_get_toolpack_trie_json(self.h, ctypes.c_uint32(pid), buf, sz + 1)
        return buf.value.decode("utf-8")

    def reset_slot(self, slot_id: int, restore_prefix: bool = False) -> None:
        assert self.lib.codi_engine_reset_slot(self.h, ctypes.c_uint32(slot_id), int(restore_prefix)) == 0

    def prefill_slot(self, slot_id: int, ids: list[int]) -> None:
        arr = (ctypes.c_uint32 * len(ids))(*ids)
        assert self.lib.codi_engine_prefill_slot(self.h, ctypes.c_uint32(slot_id), arr, len(ids)) == 0

    def step_codi_batch(self, slot_ids: list[int], k: int) -> None:
        arr = (ctypes.c_uint32 * len(slot_ids))(*slot_ids)
        assert self.lib.codi_engine_step_codi_batch(self.h, arr, len(slot_ids), ctypes.c_uint32(k)) == 0

    def route_slot(self, slot_id: int, max_k: int = 2) -> tuple[list[int], list[float], float, float]:
        pids = (ctypes.c_uint32 * max_k)()
        ws = (ctypes.c_float * max_k)()
        nsel = ctypes.c_size_t(0)
        assert self.lib.codi_engine_route_slot(self.h, ctypes.c_uint32(slot_id), pids, ws, max_k, ctypes.byref(nsel)) == 0
        top_c = ctypes.c_float(0.0)
        prose_s = ctypes.c_float(0.0)
        assert self.lib.codi_engine_get_slot_route_confidence(self.h, ctypes.c_uint32(slot_id), ctypes.byref(top_c), ctypes.byref(prose_s)) == 0
        n = int(nsel.value)
        return [int(pids[i]) for i in range(n)], [float(ws[i]) for i in range(n)], float(top_c.value), float(prose_s.value)

    def set_slot_toolpacks(self, slot_id: int, pids: list[int], weights: list[float]) -> None:
        n = len(pids)
        if n == 0:
            assert self.lib.codi_engine_set_slot_toolpacks(self.h, ctypes.c_uint32(slot_id), None, None, 0) == 0
        else:
            p_arr = (ctypes.c_uint32 * n)(*pids)
            w_arr = (ctypes.c_float * n)(*weights)
            assert self.lib.codi_engine_set_slot_toolpacks(self.h, ctypes.c_uint32(slot_id), p_arr, w_arr, n) == 0

    def run_codi_graph(self, k: int) -> int:
        out = ctypes.c_uint32(0)
        assert self.lib.codi_engine_run_codi_and_sample_graph(self.h, ctypes.c_uint32(k), ctypes.byref(out)) == 0
        return int(out.value)

    def decode_step_graph(self, tok: int) -> int:
        out = ctypes.c_uint32(0)
        assert self.lib.codi_engine_decode_step_graph(self.h, ctypes.c_uint32(tok), ctypes.byref(out)) == 0
        return int(out.value)

    def copy_last_logits(self) -> np.ndarray:
        v = self.info.active_vocab_size
        buf = np.empty(v, dtype=np.float32)
        n = self.lib.codi_engine_copy_last_logits(self.h, buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), v)
        assert n == v
        return buf

    def run_codi_batch(self, slot_ids: list[int], k: int) -> list[int]:
        n = len(slot_ids)
        s = (ctypes.c_uint32 * n)(*slot_ids)
        o = (ctypes.c_uint32 * n)()
        assert self.lib.codi_engine_run_codi_batch(self.h, s, n, ctypes.c_uint32(k), o) == 0
        return [int(o[i]) for i in range(n)]

    def decode_batch(self, slot_ids: list[int], toks: list[int]) -> list[int]:
        n = len(slot_ids)
        s = (ctypes.c_uint32 * n)(*slot_ids)
        t = (ctypes.c_uint32 * n)(*toks)
        o = (ctypes.c_uint32 * n)()
        assert self.lib.codi_engine_decode_batch(self.h, s, t, n, o) == 0
        return [int(o[i]) for i in range(n)]

    def verify_tokens(self, draft: list[int]) -> list[int]:
        n = len(draft)
        d = (ctypes.c_uint32 * n)(*draft)
        o = (ctypes.c_uint32 * n)()
        acc = ctypes.c_size_t(0)
        assert self.lib.codi_engine_verify_tokens(self.h, d, n, o, ctypes.byref(acc)) == 0
        return [int(o[i]) for i in range(int(acc.value))]


def main() -> int:
    total_cases = 10
    tp_progress(0, total_cases, "Iniciando test_toolpack_runtime")

    assert DEFAULT_CUDA_LIB.exists(), f"Falta {DEFAULT_CUDA_LIB}"
    assert DEFAULT_CPU_LIB.exists(), f"Falta {DEFAULT_CPU_LIB}"
    assert DEFAULT_MODEL.exists(), f"Falta {DEFAULT_MODEL}"

    meta = read_bacodi_hadamard_meta(DEFAULT_MODEL)
    D = meta["hidden_size"]
    K = meta.get("codi_k", 4)
    prompt_ids = [151644, 872, 198, 785, 2299, 151645, 198, 151644, 77091, 198]

    with tempfile.TemporaryDirectory(prefix="codi_tp_test_") as td:
        tmp = Path(td)
        tp_bad_sha = tmp / "bad_sha.toolpack"
        tp_bad_seed = tmp / "bad_seed.toolpack"
        tp_a = tmp / "alpha.toolpack"
        tp_b = tmp / "beta.toolpack"
        tp_prose_test = tmp / "gamma_prose.toolpack"

        build_synthetic_toolpack(tp_bad_sha, meta, branch_name="bad_sha", corrupt_sha=True)
        build_synthetic_toolpack(tp_bad_seed, meta, branch_name="bad_seed", override_sign_seed=999999)

        # Pack A (modo lineal calibrado con bias positivo fuerte -> se activa siempre que se cargue solo)
        trie_a = {"format": "codi_tool_trie_v1", "branch_name": "alpha", "tools": [{"name": "do_alpha"}]}
        build_synthetic_toolpack(
            tp_a, meta,
            branch_name="alpha",
            router_mode=1,
            threshold_tau=0.40,
            router_bias=2.6,
            router_temperature=1.0,
            router_w=np.zeros(D, dtype=np.float32),
            lora_seed=101,
            lora_scale=0.02,
            rank=4,
            trie_json=trie_a,
        )
        # Pack B (modo lineal calibrado con bias positivo cercano a A -> activa top-2 bajo softmax conjunto!)
        build_synthetic_toolpack(
            tp_b, meta,
            branch_name="beta",
            router_mode=1,
            threshold_tau=0.40,
            router_bias=2.5,
            router_temperature=1.0,
            router_w=np.zeros(D, dtype=np.float32),
            lora_seed=202,
            lora_scale=0.02,
            rank=4,
        )
        # Pack C (modo coseno con umbral imposible 0.9999 y vector cero -> fuerza PROSA)
        build_synthetic_toolpack(
            tp_prose_test, meta,
            branch_name="gamma_prose",
            router_mode=0,
            threshold_tau=0.95,
            router_temperature=0.05,
            prototype=np.zeros(D, dtype=np.float32),
            lora_seed=303,
            rank=4,
        )

        tp_progress(1, total_cases, "Abriendo motores CUDA y CPU")
        cuda_eng = EngineHandle(DEFAULT_CUDA_LIB, DEFAULT_MODEL)
        cpu_eng = EngineHandle(DEFAULT_CPU_LIB, DEFAULT_MODEL)
        try:
            assert cuda_eng.lib.codi_engine_set_max_slots(cuda_eng.h, 4) == 0
            assert cpu_eng.lib.codi_engine_set_max_slots(cpu_eng.h, 4) == 0

            # 1. Baseline 0 packs antes de cargar cualquier toolpack
            tp_progress(2, total_cases, "Baseline 0 packs (CUDA vs CPU)")
            cuda_eng.reset_slot(0, False)
            cpu_eng.reset_slot(0, False)
            cuda_eng.prefill_slot(0, prompt_ids)
            cpu_eng.prefill_slot(0, prompt_ids)
            tok0_cuda_base = cuda_eng.run_codi_graph(K)
            tok0_cpu_base = cpu_eng.run_codi_graph(K)
            logits_cuda_base = cuda_eng.copy_last_logits()
            logits_cpu_base = cpu_eng.copy_last_logits()
            base_diff = float(np.max(np.abs(logits_cuda_base - logits_cpu_base)))
            assert tok0_cuda_base == tok0_cpu_base, f"Baseline token mismatch: {tok0_cuda_base} vs {tok0_cpu_base}"
            print(f"[OK] Baseline 0 packs: tok={tok0_cuda_base}, max_logit_diff={base_diff:.5f}", flush=True)

            # 2. Validación de errores: SHA-256 corrupto y sign_seed incompatible
            tp_progress(3, total_cases, "Validacion SHA-256 corrupto y sign_seed")
            for name, eng in [("CUDA", cuda_eng), ("CPU", cpu_eng)]:
                pid, err = eng.load_toolpack(tp_bad_sha)
                assert pid == 0 and "SHA-256" in err, f"{name} no rechazó SHA-256 corrupto: {err}"
                if meta["is_rotated"]:
                    pid, err = eng.load_toolpack(tp_bad_seed)
                    assert pid == 0 and "sign_seed" in err, f"{name} no rechazó sign_seed incompatible: {err}"
            print("[OK] Rechazo estricto de SHA-256 corrupto y sign_seed incompatible", flush=True)

            # 3. Hot-load, list, trie_json, duplicate rejection
            tp_progress(4, total_cases, "Hot-load, list_toolpacks y trie_json")
            pid_a_cuda, err = cuda_eng.load_toolpack(tp_a)
            assert pid_a_cuda > 0, f"CUDA load alpha failed: {err}"
            pid_a_cpu, err = cpu_eng.load_toolpack(tp_a)
            assert pid_a_cpu > 0, f"CPU load alpha failed: {err}"

            # Duplicado debe fallar
            dup_pid, dup_err = cuda_eng.load_toolpack(tp_a)
            assert dup_pid == 0 and "already loaded" in dup_err

            # list_toolpacks y trie_json
            for name, eng, pid in [("CUDA", cuda_eng, pid_a_cuda), ("CPU", cpu_eng, pid_a_cpu)]:
                infos = eng.list_toolpacks()
                assert len(infos) == 1
                assert infos[0].pack_id == pid
                assert infos[0].branch_name.decode() == "alpha"
                tj = json.loads(eng.get_trie_json(pid))
                assert tj["branch_name"] == "alpha" and tj["tools"][0]["name"] == "do_alpha"
            print("[OK] Hot-load, list_toolpacks, rechazo duplicado y get_toolpack_trie_json", flush=True)

            # 4. step_codi_batch + route_slot: PROSA, top-1 y top-2 (CUDA vs CPU)
            tp_progress(5, total_cases, "Router post-CODI: top-1, top-2 y PROSA")
            # 4a. top-1 (solo alpha cargado)
            for eng in (cuda_eng, cpu_eng):
                eng.reset_slot(0, False)
                eng.prefill_slot(0, prompt_ids)
                eng.step_codi_batch([0], K)
            p_cu, w_cu, c_cu, pr_cu = cuda_eng.route_slot(0, 2)
            p_cp, w_cp, c_cp, pr_cp = cpu_eng.route_slot(0, 2)
            assert len(p_cu) == 1 and p_cu[0] == pid_a_cuda and abs(w_cu[0] - 1.0) < 1e-6
            assert len(p_cp) == 1 and p_cp[0] == pid_a_cpu and abs(w_cp[0] - 1.0) < 1e-6
            assert abs(c_cu - c_cp) < 1e-5 and abs(pr_cu - pr_cp) < 1e-5

            # 4b. Cargar beta -> top-2 compuesto!
            pid_b_cuda, err = cuda_eng.load_toolpack(tp_b)
            assert pid_b_cuda > 0, err
            pid_b_cpu, err = cpu_eng.load_toolpack(tp_b)
            assert pid_b_cpu > 0, err
            p_cu2, w_cu2, c_cu2, _ = cuda_eng.route_slot(0, 2)
            p_cp2, w_cp2, c_cp2, _ = cpu_eng.route_slot(0, 2)
            assert len(p_cu2) == 2 and p_cu2 == [pid_a_cuda, pid_b_cuda]
            assert len(p_cp2) == 2 and p_cp2 == [pid_a_cpu, pid_b_cpu]
            assert abs(sum(w_cu2) - 1.0) < 1e-5 and abs(w_cu2[0] - w_cp2[0]) < 1e-5
            assert w_cu2[0] > w_cu2[1] > 0.3

            # 4c. Prosa (descargar alpha y beta, cargar gamma_prose)
            assert cuda_eng.unload_toolpack(pid_a_cuda) and cuda_eng.unload_toolpack(pid_b_cuda)
            assert cpu_eng.unload_toolpack(pid_a_cpu) and cpu_eng.unload_toolpack(pid_b_cpu)
            assert len(cuda_eng.list_toolpacks()) == 0 and len(cpu_eng.list_toolpacks()) == 0
            pid_g_cuda, err = cuda_eng.load_toolpack(tp_prose_test)
            assert pid_g_cuda > 0, err
            pid_g_cpu, err = cpu_eng.load_toolpack(tp_prose_test)
            assert pid_g_cpu > 0, err
            p_cu0, _, _, pr_cu0 = cuda_eng.route_slot(0, 2)
            p_cp0, _, _, pr_cp0 = cpu_eng.route_slot(0, 2)
            assert len(p_cu0) == 0 and len(p_cp0) == 0 and pr_cu0 > 0.99 and pr_cp0 > 0.99
            assert cuda_eng.unload_toolpack(pid_g_cuda) and cpu_eng.unload_toolpack(pid_g_cpu)
            print(f"[OK] Router post-CODI: top-1 (w=1.0), top-2 (w={w_cu2[0]:.3f}/{w_cu2[1]:.3f}) y PROSA (0 packs)", flush=True)

            # Recargar alpha y beta para pruebas de inferencia LoRA
            pid_a_cuda, _ = cuda_eng.load_toolpack(tp_a)
            pid_b_cuda, _ = cuda_eng.load_toolpack(tp_b)
            pid_a_cpu, _ = cpu_eng.load_toolpack(tp_a)
            pid_b_cpu, _ = cpu_eng.load_toolpack(tp_b)

            # 5. Regresión 0 cuando n_packs == 0 (aun con packs cargados en memoria!)
            tp_progress(6, total_cases, "Cero regresion con n_packs == 0")
            cuda_eng.reset_slot(0, False)
            cpu_eng.reset_slot(0, False)
            cuda_eng.prefill_slot(0, prompt_ids)
            cpu_eng.prefill_slot(0, prompt_ids)
            tok0_cu_zero = cuda_eng.run_codi_graph(K)
            tok0_cp_zero = cpu_eng.run_codi_graph(K)
            assert tok0_cu_zero == tok0_cuda_base and tok0_cp_zero == tok0_cpu_base
            assert float(np.max(np.abs(cuda_eng.copy_last_logits() - logits_cuda_base))) == 0.0
            print("[OK] Cero regresion bit-exacta cuando n_packs == 0", flush=True)

            # 6. Paridad CUDA vs CPU con 1 pack activo (top-1)
            tp_progress(7, total_cases, "Paridad CUDA vs CPU con 1 pack activo")
            for eng, pid in [(cuda_eng, pid_a_cuda), (cpu_eng, pid_a_cpu)]:
                eng.reset_slot(0, False)
                eng.prefill_slot(0, prompt_ids)
                eng.step_codi_batch([0], K)
                eng.set_slot_toolpacks(0, [pid], [1.0])
            tok1_cu = cuda_eng.run_codi_graph(1)
            tok1_cp = cpu_eng.run_codi_graph(1)
            lg1_cu = cuda_eng.copy_last_logits()
            lg1_cp = cpu_eng.copy_last_logits()
            diff1 = float(np.max(np.abs(lg1_cu - lg1_cp)))
            cos1 = float(np.dot(lg1_cu, lg1_cp) / (np.linalg.norm(lg1_cu) * np.linalg.norm(lg1_cp) + 1e-12))
            delta_vs_base = float(np.max(np.abs(lg1_cu - logits_cuda_base)))
            assert delta_vs_base > 1e-2, f"LoRA 1-pack no afectó los logits (delta={delta_vs_base})"
            assert diff1 < max(0.08, base_diff * 3.0) and cos1 > 0.99999, (
                f"Paridad 1-pack CUDA vs CPU excedió tolerancia: diff={diff1:.5f} (base={base_diff:.5f}), cos={cos1:.7f}"
            )
            assert tok1_cu == tok1_cp, f"Token 1-pack mismatch: CUDA={tok1_cu} vs CPU={tok1_cp}"
            # 4 pasos de decode con 1 pack activo
            seq1_cu, seq1_cp = [tok1_cu], [tok1_cp]
            t_cu, t_cp = tok1_cu, tok1_cp
            for _ in range(4):
                t_cu = cuda_eng.decode_step_graph(t_cu)
                t_cp = cpu_eng.decode_step_graph(t_cp)
                seq1_cu.append(t_cu)
                seq1_cp.append(t_cp)
            assert seq1_cu == seq1_cp, f"Decode 1-pack mismatch: CUDA={seq1_cu} vs CPU={seq1_cp}"
            print(f"[OK] Paridad 1 pack (top-1): max_logit_diff={diff1:.5f}, delta_vs_base={delta_vs_base:.4f}, seq={seq1_cu}", flush=True)

            # 7. Paridad CUDA vs CPU con 2 packs activos (g1*LoRA1 + g2*LoRA2)
            tp_progress(8, total_cases, "Paridad CUDA vs CPU con 2 packs activos (top-2)")
            for eng, pa, pb in [(cuda_eng, pid_a_cuda, pid_b_cuda), (cpu_eng, pid_a_cpu, pid_b_cpu)]:
                eng.reset_slot(0, False)
                eng.prefill_slot(0, prompt_ids)
                eng.step_codi_batch([0], K)
                eng.set_slot_toolpacks(0, [pa, pb], [0.6, 0.4])
            tok2_cu = cuda_eng.run_codi_graph(1)
            tok2_cp = cpu_eng.run_codi_graph(1)
            lg2_cu = cuda_eng.copy_last_logits()
            lg2_cp = cpu_eng.copy_last_logits()
            diff2 = float(np.max(np.abs(lg2_cu - lg2_cp)))
            cos2 = float(np.dot(lg2_cu, lg2_cp) / (np.linalg.norm(lg2_cu) * np.linalg.norm(lg2_cp) + 1e-12))
            delta_1_vs_2 = float(np.max(np.abs(lg2_cu - lg1_cu)))
            assert delta_1_vs_2 > 1e-2, f"LoRA 2-pack no difirió de 1-pack (delta={delta_1_vs_2})"
            assert diff2 < max(0.08, base_diff * 3.0) and cos2 > 0.99999, (
                f"Paridad 2-pack CUDA vs CPU excedió tolerancia: diff={diff2:.5f} (base={base_diff:.5f}), cos={cos2:.7f}"
            )
            assert tok2_cu == tok2_cp, f"Token 2-pack mismatch: CUDA={tok2_cu} vs CPU={tok2_cp}"
            seq2_cu, seq2_cp = [tok2_cu], [tok2_cp]
            t_cu, t_cp = tok2_cu, tok2_cp
            for _ in range(4):
                t_cu = cuda_eng.decode_step_graph(t_cu)
                t_cp = cpu_eng.decode_step_graph(t_cp)
                seq2_cu.append(t_cu)
                seq2_cp.append(t_cp)
            assert seq2_cu == seq2_cp, f"Decode 2-pack mismatch: CUDA={seq2_cu} vs CPU={seq2_cp}"
            print(f"[OK] Paridad 2 packs (0.6*A+0.4*B): max_logit_diff={diff2:.5f}, seq={seq2_cu}", flush=True)

            # 8. Nivel 2 multi-slot heterogéneo: slot 0 = 0 packs, slot 1 = 1 pack, slot 2 = 2 packs
            tp_progress(9, total_cases, "Nivel 2 multi-slot heterogeneo + verify_tokens")
            for name, eng, pa, pb in [("CUDA", cuda_eng, pid_a_cuda, pid_b_cuda), ("CPU", cpu_eng, pid_a_cpu, pid_b_cpu)]:
                for s in (0, 1, 2):
                    eng.reset_slot(s, False)
                    eng.prefill_slot(s, prompt_ids)
                eng.step_codi_batch([0, 1, 2], K)
                eng.set_slot_toolpacks(0, [], [])
                eng.set_slot_toolpacks(1, [pa], [1.0])
                eng.set_slot_toolpacks(2, [pa, pb], [0.6, 0.4])
                t0_prose = eng.run_codi_batch([0], 0)[0]
                t_tools = eng.run_codi_batch([1, 2], 1)
                assert t0_prose == tok0_cuda_base, f"{name} multislot prose mismatch: {t0_prose} vs {tok0_cuda_base}"
                assert t_tools[0] == tok1_cu, f"{name} multislot top-1 mismatch: {t_tools[0]} vs {tok1_cu}"
                assert t_tools[1] == tok2_cu, f"{name} multislot top-2 mismatch: {t_tools[1]} vs {tok2_cu}"
                cur = [t0_prose, t_tools[0], t_tools[1]]
                hist1, hist2 = [cur[1]], [cur[2]]
                for _ in range(4):
                    cur = eng.decode_batch([0, 1, 2], cur)
                    hist1.append(cur[1])
                    hist2.append(cur[2])
                assert hist1 == seq1_cu, f"{name} multislot decode top-1 mismatch: {hist1} vs {seq1_cu}"
                assert hist2 == seq2_cu, f"{name} multislot decode top-2 mismatch: {hist2} vs {seq2_cu}"

            # 9. verify_tokens especulativo con ToolPack activo (CUDA y CPU)
            for name, eng, pa in [("CUDA", cuda_eng, pid_a_cuda), ("CPU", cpu_eng, pid_a_cpu)]:
                eng.reset_slot(0, False)
                eng.prefill_slot(0, prompt_ids)
                eng.step_codi_batch([0], K)
                eng.set_slot_toolpacks(0, [pa], [1.0])
                t0 = eng.run_codi_graph(1)
                assert t0 == seq1_cu[0]
                # Draft exacto de 4 tokens -> debe aceptar los 4 + bonus (o 4 tokens exactos)
                draft = [seq1_cu[0], seq1_cu[1], seq1_cu[2], seq1_cu[3]]
                acc = eng.verify_tokens(draft)
                assert acc == seq1_cu[1:5], f"{name} verify_tokens con LoRA mismatch: {acc} vs {seq1_cu[1:5]}"
            print("[OK] Nivel 2 multi-slot heterogeneo (0/1/2 packs) + verify_tokens 100% exactos", flush=True)

            # 9b. Toggle disable_prose en vivo (CUDA y CPU)
            for name, eng in [("CUDA", cuda_eng), ("CPU", cpu_eng)]:
                eng.reset_slot(0, False)
                eng.prefill_slot(0, prompt_ids)
                eng.step_codi_batch([0], K)
                orig_cfg = CodiRouterConfig()
                assert eng.lib.codi_engine_get_router_config(eng.h, ctypes.byref(orig_cfg)) == 0
                assert orig_cfg.disable_prose == 0
                # Forzar corte prosa con threshold altisimo y disable_prose=0
                strict_prose = CodiRouterConfig(
                    prose_threshold=0.999999,
                    multi_branch_tau=0.45,
                    multi_branch_ratio=0.65,
                    merge_gain=1.0,
                    max_active_packs=2,
                    commit_steps=1,
                    disable_prose=0,
                )
                assert eng.lib.codi_engine_set_router_config(eng.h, ctypes.byref(strict_prose)) == 0
                p_off, _, _, _ = eng.route_slot(0, 2)
                assert len(p_off) == 0, f"{name}: esperado 0 packs con prose_threshold=0.999999 y disable_prose=0"
                # Ahora activar disable_prose=1 -> debe enmascarar prose y seleccionar una rama
                strict_prose.disable_prose = 1
                assert eng.lib.codi_engine_set_router_config(eng.h, ctypes.byref(strict_prose)) == 0
                chk_cfg = CodiRouterConfig()
                assert eng.lib.codi_engine_get_router_config(eng.h, ctypes.byref(chk_cfg)) == 0
                assert chk_cfg.disable_prose == 1
                p_on, w_on, _, ps_on = eng.route_slot(0, 2)
                assert len(p_on) >= 1 and ps_on == 0.0, f"{name}: disable_prose=1 fallo (packs={p_on}, prose_score={ps_on})"
                assert eng.lib.codi_engine_set_router_config(eng.h, ctypes.byref(orig_cfg)) == 0
            print("[OK] Toggle disable_prose (0->prosa, 1->solo tools con prose_score=0.0) en CUDA y CPU", flush=True)

            # 10. Hot-unload final limpio
            assert cuda_eng.unload_toolpack(pid_a_cuda) and cuda_eng.unload_toolpack(pid_b_cuda)
            assert cpu_eng.unload_toolpack(pid_a_cpu) and cpu_eng.unload_toolpack(pid_b_cpu)
            tp_progress(10, total_cases, "Todos los checks pasaron 100%")
        finally:
            cuda_eng.close()
            cpu_eng.close()

    print("@@TP resultado=\"ok test_toolpack_runtime (10/10 casos, paridad CUDA/CPU exacta)\"", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

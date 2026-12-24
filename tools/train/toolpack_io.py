#!/usr/bin/env python3
"""Binary reader/writer for .toolpack (CODITP01) + exact FP64 Hadamard LoRA transforms.

100% bit-compatible with `include/codi/toolpack.hpp` (Section 3 of the Tool Tree
design):
  - Header:      CodiToolpackHeader    (256 B, aligned to 64 B, page 0 = 16 KB)
  - Section 1A:  Metadata JSON UTF-8   (16 KB aligned)
  - Section 1B:  CodiToolpackRouterMeta (192 B) + prototype[D] + [router_w[D]] + [neg_prototype[D]]
  - Section 2:   CodiToolpackLoraEntry[N] (64 B each, 16 KB aligned)
  - Section 3:   LoRA FP16 tensors A_rot [rank, in_f] & B_rot [out_f, rank] (256 B aligned)
  - Section 4:   Optional Trie (CodiToolpackTrieHeader 32 B + [CSR] + [JSON UTF-8], 16 KB aligned)
"""
from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
import struct
import sys
from dataclasses import dataclass, field
from enum import IntEnum, IntFlag
from pathlib import Path
from typing import Any, Optional

import numpy as np
import xxhash

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

# ---------------------------------------------------------------------------
# Binary format constants (exact match with include/codi/toolpack.hpp)
# ---------------------------------------------------------------------------

MAGIC = b"CODITP01"
FORMAT_VERSION = 1
SECTION_ALIGN = 16384  # 16 KB (Apple Silicon + Linux 4 KB compatible)
TENSOR_ALIGN = 256     # 256 B (CUDA uint4 + AVX-512)
MAX_LOADED_TOOLPACKS = 64
MAX_ACTIVE_PACKS_PER_SLOT = 4
MAX_LORA_RANK = 64
MAX_TREE_DEPTH = 4
DTYPE_FP16 = 1         # fmt::Dtype::FP16


class ToolpackFlags(IntFlag):
    NONE = 0
    HADAMARD_ROTATED = 1 << 0
    HAS_ROUTER_LINEAR = 1 << 1
    HAS_NEG_PROTOTYPE = 1 << 2
    HAS_TRIE_CSR = 1 << 3
    HAS_TRIE_JSON = 1 << 4
    IS_INTERNAL_NODE = 1 << 5


class RouterMode(IntEnum):
    COSINE_PROTOTYPE = 0
    LINEAR_CALIBRATED = 1


class LoraTargetId(IntEnum):
    GDN_IN_QKV = 0
    GDN_IN_Z = 1
    GDN_OUT_PROJ = 2
    ATTN_Q_PROJ = 3
    ATTN_K_PROJ = 4
    ATTN_V_PROJ = 5
    ATTN_O_PROJ = 6
    MLP_GATE = 7
    MLP_UP = 8
    MLP_DOWN = 9
    GDN_IN_B = 10
    GDN_IN_A = 11
    READOUT_HEAD = 12
    COUNT = 13


INPUT_RESIDUAL_TARGETS = frozenset({
    LoraTargetId.GDN_IN_QKV,
    LoraTargetId.GDN_IN_Z,
    LoraTargetId.GDN_IN_B,
    LoraTargetId.GDN_IN_A,
    LoraTargetId.ATTN_Q_PROJ,
    LoraTargetId.ATTN_K_PROJ,
    LoraTargetId.ATTN_V_PROJ,
    LoraTargetId.MLP_GATE,
    LoraTargetId.MLP_UP,
})

OUTPUT_RESIDUAL_TARGETS = frozenset({
    LoraTargetId.GDN_OUT_PROJ,
    LoraTargetId.ATTN_O_PROJ,
    LoraTargetId.MLP_DOWN,
})

HF_SUFFIX_TO_TARGET_ID: dict[str, LoraTargetId] = {
    "linear_attn.in_proj_qkv": LoraTargetId.GDN_IN_QKV,
    "linear_attn.in_proj_z": LoraTargetId.GDN_IN_Z,
    "linear_attn.out_proj": LoraTargetId.GDN_OUT_PROJ,
    "self_attn.q_proj": LoraTargetId.ATTN_Q_PROJ,
    "self_attn.k_proj": LoraTargetId.ATTN_K_PROJ,
    "self_attn.v_proj": LoraTargetId.ATTN_V_PROJ,
    "self_attn.o_proj": LoraTargetId.ATTN_O_PROJ,
    "mlp.gate_proj": LoraTargetId.MLP_GATE,
    "mlp.up_proj": LoraTargetId.MLP_UP,
    "mlp.down_proj": LoraTargetId.MLP_DOWN,
    "linear_attn.in_proj_b": LoraTargetId.GDN_IN_B,
    "linear_attn.in_proj_a": LoraTargetId.GDN_IN_A,
}

TARGET_ID_TO_HF_SUFFIX: dict[LoraTargetId, str] = {v: k for k, v in HF_SUFFIX_TO_TARGET_ID.items()}

# Struct formats (little-endian, zero implicit padding)
HEADER_FMT = "<8sIIQ4If5I10Q32s32s48s"
ROUTER_META_FMT = "<64s64sIIffffII32s"
LORA_ENTRY_FMT = "<4H2I6Q"
TRIE_HEADER_FMT = "<4I16s"

assert struct.calcsize(HEADER_FMT) == 256
assert struct.calcsize(ROUTER_META_FMT) == 192
assert struct.calcsize(LORA_ENTRY_FMT) == 64
assert struct.calcsize(TRIE_HEADER_FMT) == 32

HEADER_SHA256_OFFSET = 176
HEADER_SHA256_SIZE = 32


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def xxh3_64_bytes(data: bytes | bytearray | memoryview) -> int:
    return int(xxhash.xxh3_64_intdigest(data))


def _pack_fixed_str(text: str, size: int) -> bytes:
    raw = text.encode("utf-8")
    if len(raw) >= size:
        raise ValueError(f"String exceeds {size - 1} UTF-8 bytes: {text!r}")
    return raw + b"\x00" * (size - len(raw))


def _unpack_fixed_str(buf: bytes) -> str:
    return buf.split(b"\x00", 1)[0].decode("utf-8")


# ---------------------------------------------------------------------------
# Struct dataclasses
# ---------------------------------------------------------------------------


@dataclass
class CodiToolpackHeader:
    magic: bytes = MAGIC
    version: int = FORMAT_VERSION
    flags: int = 0
    total_file_bytes: int = 0
    hidden_size: int = 2560
    intermediate_size: int = 9216
    num_layers: int = 32
    lora_rank_max: int = 0
    lora_alpha: float = 8.0
    sign_seed: int = 20260924
    had_down_block: int = 512
    had_o_block: int = 256
    had_out_block: int = 128
    num_lora_entries: int = 0
    metadata_json_off: int = 0
    metadata_json_len: int = 0
    router_off: int = 0
    router_len: int = 0
    lora_dir_off: int = 0
    lora_dir_len: int = 0
    weights_off: int = 0
    weights_len: int = 0
    trie_off: int = 0
    trie_len: int = 0
    base_fingerprint_sha256: bytes = b"\x00" * 32
    header_and_dir_sha256: bytes = b"\x00" * 32
    reserved: bytes = b"\x00" * 48

    def pack(self) -> bytes:
        if len(self.magic) != 8:
            raise ValueError(f"Invalid magic length: {len(self.magic)}")
        if len(self.base_fingerprint_sha256) != 32:
            raise ValueError("base_fingerprint_sha256 must be 32 bytes")
        if len(self.header_and_dir_sha256) != 32:
            raise ValueError("header_and_dir_sha256 must be 32 bytes")
        if len(self.reserved) != 48:
            raise ValueError("reserved must be 48 bytes")
        return struct.pack(
            HEADER_FMT,
            self.magic,
            int(self.version),
            int(self.flags),
            int(self.total_file_bytes),
            int(self.hidden_size),
            int(self.intermediate_size),
            int(self.num_layers),
            int(self.lora_rank_max),
            float(self.lora_alpha),
            int(self.sign_seed),
            int(self.had_down_block),
            int(self.had_o_block),
            int(self.had_out_block),
            int(self.num_lora_entries),
            int(self.metadata_json_off),
            int(self.metadata_json_len),
            int(self.router_off),
            int(self.router_len),
            int(self.lora_dir_off),
            int(self.lora_dir_len),
            int(self.weights_off),
            int(self.weights_len),
            int(self.trie_off),
            int(self.trie_len),
            self.base_fingerprint_sha256,
            self.header_and_dir_sha256,
            self.reserved,
        )

    @classmethod
    def unpack(cls, buf: bytes | memoryview) -> "CodiToolpackHeader":
        v = struct.unpack(HEADER_FMT, buf[:256])
        return cls(
            magic=v[0],
            version=v[1],
            flags=v[2],
            total_file_bytes=v[3],
            hidden_size=v[4],
            intermediate_size=v[5],
            num_layers=v[6],
            lora_rank_max=v[7],
            lora_alpha=v[8],
            sign_seed=v[9],
            had_down_block=v[10],
            had_o_block=v[11],
            had_out_block=v[12],
            num_lora_entries=v[13],
            metadata_json_off=v[14],
            metadata_json_len=v[15],
            router_off=v[16],
            router_len=v[17],
            lora_dir_off=v[18],
            lora_dir_len=v[19],
            weights_off=v[20],
            weights_len=v[21],
            trie_off=v[22],
            trie_len=v[23],
            base_fingerprint_sha256=v[24],
            header_and_dir_sha256=v[25],
            reserved=v[26],
        )


@dataclass
class CodiToolpackRouterMeta:
    branch_name: str
    parent_branch: str = ""
    router_mode: int = int(RouterMode.COSINE_PROTOTYPE)
    hidden_size: int = 2560
    threshold_tau: float = 0.35
    router_bias: float = 0.0
    router_temperature: float = 0.05
    neg_weight: float = 0.0
    tree_depth: int = 1
    priority: int = 0
    reserved: bytes = b"\x00" * 32

    def pack(self) -> bytes:
        if not self.branch_name:
            raise ValueError("branch_name cannot be empty")
        return struct.pack(
            ROUTER_META_FMT,
            _pack_fixed_str(self.branch_name, 64),
            _pack_fixed_str(self.parent_branch, 64),
            int(self.router_mode),
            int(self.hidden_size),
            float(self.threshold_tau),
            float(self.router_bias),
            float(self.router_temperature),
            float(self.neg_weight),
            int(self.tree_depth),
            int(self.priority),
            self.reserved,
        )

    @classmethod
    def unpack(cls, buf: bytes | memoryview) -> "CodiToolpackRouterMeta":
        v = struct.unpack(ROUTER_META_FMT, buf[:192])
        return cls(
            branch_name=_unpack_fixed_str(v[0]),
            parent_branch=_unpack_fixed_str(v[1]),
            router_mode=v[2],
            hidden_size=v[3],
            threshold_tau=v[4],
            router_bias=v[5],
            router_temperature=v[6],
            neg_weight=v[7],
            tree_depth=v[8],
            priority=v[9],
            reserved=v[10],
        )


@dataclass
class RouterSection:
    meta: CodiToolpackRouterMeta
    prototype: np.ndarray  # float32 [D]
    router_w: Optional[np.ndarray] = None  # float32 [D]
    neg_prototype: Optional[np.ndarray] = None  # float32 [D]

    def pack(self) -> tuple[bytes, int]:
        d = int(self.meta.hidden_size)
        proto = np.ascontiguousarray(self.prototype, dtype="<f4").reshape(-1)
        if proto.size != d:
            raise ValueError(f"prototype size {proto.size} != hidden_size {d}")
        out = bytearray(self.meta.pack())
        out.extend(proto.tobytes())
        extra_flags = 0
        if self.router_w is not None:
            rw = np.ascontiguousarray(self.router_w, dtype="<f4").reshape(-1)
            if rw.size != d:
                raise ValueError(f"router_w size {rw.size} != hidden_size {d}")
            out.extend(rw.tobytes())
            extra_flags |= int(ToolpackFlags.HAS_ROUTER_LINEAR)
        if self.neg_prototype is not None:
            np_arr = np.ascontiguousarray(self.neg_prototype, dtype="<f4").reshape(-1)
            if np_arr.size != d:
                raise ValueError(f"neg_prototype size {np_arr.size} != hidden_size {d}")
            out.extend(np_arr.tobytes())
            extra_flags |= int(ToolpackFlags.HAS_NEG_PROTOTYPE)
        return bytes(out), extra_flags

    @classmethod
    def unpack(cls, buf: bytes | memoryview, flags: int) -> "RouterSection":
        meta = CodiToolpackRouterMeta.unpack(buf[:192])
        d = int(meta.hidden_size)
        vec_bytes = d * 4
        pos = 192
        proto = np.frombuffer(buf[pos : pos + vec_bytes], dtype="<f4").copy()
        pos += vec_bytes
        router_w = None
        if flags & int(ToolpackFlags.HAS_ROUTER_LINEAR):
            router_w = np.frombuffer(buf[pos : pos + vec_bytes], dtype="<f4").copy()
            pos += vec_bytes
        neg_proto = None
        if flags & int(ToolpackFlags.HAS_NEG_PROTOTYPE):
            neg_proto = np.frombuffer(buf[pos : pos + vec_bytes], dtype="<f4").copy()
            pos += vec_bytes
        return cls(meta=meta, prototype=proto, router_w=router_w, neg_prototype=neg_proto)


@dataclass
class CodiToolpackLoraEntry:
    layer_idx: int
    target_id: int
    rank: int
    dtype: int = DTYPE_FP16
    in_features: int = 0
    out_features: int = 0
    a_offset: int = 0
    a_bytes: int = 0
    b_offset: int = 0
    b_bytes: int = 0
    a_xxh3_64: int = 0
    b_xxh3_64: int = 0

    def pack(self) -> bytes:
        return struct.pack(
            LORA_ENTRY_FMT,
            int(self.layer_idx),
            int(self.target_id),
            int(self.rank),
            int(self.dtype),
            int(self.in_features),
            int(self.out_features),
            int(self.a_offset),
            int(self.a_bytes),
            int(self.b_offset),
            int(self.b_bytes),
            int(self.a_xxh3_64),
            int(self.b_xxh3_64),
        )

    @classmethod
    def unpack(cls, buf: bytes | memoryview) -> "CodiToolpackLoraEntry":
        v = struct.unpack(LORA_ENTRY_FMT, buf[:64])
        return cls(
            layer_idx=v[0],
            target_id=v[1],
            rank=v[2],
            dtype=v[3],
            in_features=v[4],
            out_features=v[5],
            a_offset=v[6],
            a_bytes=v[7],
            b_offset=v[8],
            b_bytes=v[9],
            a_xxh3_64=v[10],
            b_xxh3_64=v[11],
        )


@dataclass
class CodiToolpackTrieHeader:
    csr_len: int = 0
    json_len: int = 0
    num_tools: int = 0
    flags: int = 0
    reserved: bytes = b"\x00" * 16

    def pack(self) -> bytes:
        return struct.pack(
            TRIE_HEADER_FMT,
            int(self.csr_len),
            int(self.json_len),
            int(self.num_tools),
            int(self.flags),
            self.reserved,
        )

    @classmethod
    def unpack(cls, buf: bytes | memoryview) -> "CodiToolpackTrieHeader":
        v = struct.unpack(TRIE_HEADER_FMT, buf[:32])
        return cls(
            csr_len=v[0],
            json_len=v[1],
            num_tools=v[2],
            flags=v[3],
            reserved=v[4],
        )


# ---------------------------------------------------------------------------
# Base .bacodi fingerprint helper
# ---------------------------------------------------------------------------


def compute_base_fingerprint(bacodi_path: str | Path) -> bytes:
    """Compute SHA-256 over HadamardCodiSection + canonical geometry JSON of a .bacodi file."""
    from codi_dev.format_io import BacodiFile

    with BacodiFile(str(bacodi_path), verify_sha256=True) as bf:
        h = hashlib.sha256()
        if bf.hadamard is not None:
            h.update(bf.hadamard.pack())
        geom = {
            "hidden_size": bf.manifest.get("hidden_size"),
            "intermediate_size": bf.manifest.get("intermediate_size"),
            "num_layers": bf.manifest.get("num_layers"),
            "layer_types": bf.manifest.get("layer_types"),
            "codi_k": bf.manifest.get("codi_k", 0),
        }
        h.update(json.dumps(geom, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        return h.digest()


# ---------------------------------------------------------------------------
# Exact FP64 Hadamard LoRA transforms + Frobenius FP16 balancing
# ---------------------------------------------------------------------------


def map_mlp_gate_up_row(row: int, target_id: LoraTargetId, had_down_block: int, intermediate_size: int) -> int:
    """Map logical MLP_GATE / MLP_UP row index to interleaved w_gate_up destination row."""
    blk = had_down_block if had_down_block > 0 else intermediate_size
    if target_id == LoraTargetId.MLP_GATE:
        return (row // blk) * (2 * blk) + (row % blk)
    if target_id == LoraTargetId.MLP_UP:
        return (row // blk) * (2 * blk) + blk + (row % blk)
    raise ValueError(f"Expected MLP_GATE or MLP_UP, got {target_id}")


def rotate_vector_q_res_fp64(
    vec: np.ndarray,
    signs: np.ndarray,
    h_outer: Optional[np.ndarray] = None,
    *,
    transpose: bool = False,
) -> np.ndarray:
    """Rotate 1D or 2D row vectors by Q_res (or Q_res^T) in FP64 using codi_dev.hadamard."""
    import torch
    from codi_dev.hadamard import apply_q_res

    t_v = torch.as_tensor(np.asarray(vec, dtype=np.float64), dtype=torch.float64)
    t_s = torch.as_tensor(np.asarray(signs, dtype=np.float64), dtype=torch.float64)
    t_ho = (
        torch.as_tensor(np.asarray(h_outer, dtype=np.float64), dtype=torch.float64)
        if (h_outer is not None and np.asarray(h_outer).size > 0)
        else None
    )
    out = apply_q_res(t_v, t_s, t_ho, transpose=transpose)
    return out.cpu().numpy()


def balance_lora_fp16(a_f64: np.ndarray, b_f64: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Frobenius-norm balance (A, B) in FP64 before casting to contiguous little-endian FP16."""
    norm_a = float(np.linalg.norm(a_f64, ord="fro"))
    norm_b = float(np.linalg.norm(b_f64, ord="fro"))
    if norm_a > 0.0 and norm_b > 0.0:
        c = math.sqrt((norm_b + 1e-12) / (norm_a + 1e-12))
        a_bal = a_f64 * c
        b_bal = b_f64 / c
    else:
        a_bal = a_f64
        b_bal = b_f64
    return (
        np.ascontiguousarray(a_bal, dtype="<f2"),
        np.ascontiguousarray(b_bal, dtype="<f2"),
    )


def rotate_lora_pair_fp64(
    target_id: LoraTargetId | int,
    a_weight: np.ndarray,
    b_weight: np.ndarray,
    *,
    lora_alpha: float,
    rotate_hadamard: bool = True,
    signs: Optional[np.ndarray] = None,
    h_outer: Optional[np.ndarray] = None,
    rmsnorm_scale: Optional[np.ndarray] = None,
    had_down_block: int = 512,
    had_o_block: int = 256,
    had_out_block: int = 128,
    balance_fp16: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform LoRA (A [r, in_f], B [out_f, r]) into rotated Hadamard space in FP64.

    Follows Section 2.2 Master Table:
      - Input residual projections (0,1,3,4,5,7,8,10,11):
          A_rot = (A * g) @ Q_res,          B_rot = (alpha / r) * B
      - Output residual projections (2,6,9):
          A_rot = A @ diag(H_blk),          B_rot = (alpha / r) * (Q_res^T @ B)
      - Readout residual head (12, pre-lm_head post-unit-RMSNorm):
          A_rot = A @ Q_res,                B_rot = (alpha / r) * (Q_res^T @ B)
      - Non-rotated base (`rotate_hadamard=False`):
          A_rot = A,                        B_rot = (alpha / r) * B
    Then applies Frobenius balancing `c = sqrt((||B||_F + 1e-12)/(||A||_F + 1e-12))`
    and casts to contiguous `<f2` (FP16).
    """
    tid = LoraTargetId(int(target_id))
    a_f64 = np.asarray(a_weight, dtype=np.float64)
    b_f64 = np.asarray(b_weight, dtype=np.float64)
    if a_f64.ndim != 2 or b_f64.ndim != 2:
        raise ValueError(f"Expected 2D A and B, got shapes {a_f64.shape}, {b_f64.shape}")
    r, in_f = a_f64.shape
    out_f, r_b = b_f64.shape
    if r != r_b or r == 0:
        raise ValueError(f"Rank mismatch between A {a_f64.shape} and B {b_f64.shape}")

    scale = float(lora_alpha) / float(r)

    if not rotate_hadamard:
        a_rot = a_f64
        b_rot = scale * b_f64
    else:
        if signs is None:
            raise ValueError("signs is required when rotate_hadamard=True")
        import torch
        from codi_dev.hadamard import apply_hadamard_blocks, apply_q_res, hadamard_pow2

        t_s = torch.as_tensor(np.asarray(signs, dtype=np.float64), dtype=torch.float64)
        t_ho = (
            torch.as_tensor(np.asarray(h_outer, dtype=np.float64), dtype=torch.float64)
            if (h_outer is not None and np.asarray(h_outer).size > 0)
            else None
        )

        if tid in INPUT_RESIDUAL_TARGETS:
            a_scaled = a_f64
            if rmsnorm_scale is not None:
                g = np.asarray(rmsnorm_scale, dtype=np.float64).reshape(1, -1)
                if g.shape[1] != in_f:
                    raise ValueError(f"rmsnorm_scale len {g.shape[1]} != in_f {in_f}")
                a_scaled = a_f64 * g
            a_rot = apply_q_res(torch.from_numpy(a_scaled), t_s, t_ho, transpose=False).numpy()
            b_rot = scale * b_f64
        elif tid in OUTPUT_RESIDUAL_TARGETS:
            blk = (
                had_out_block
                if tid == LoraTargetId.GDN_OUT_PROJ
                else (had_o_block if tid == LoraTargetId.ATTN_O_PROJ else had_down_block)
            )
            t_a = torch.from_numpy(a_f64)
            if blk > 0 and (in_f % blk == 0):
                h_blk = hadamard_pow2(blk, dtype=torch.float64)
                a_rot = apply_hadamard_blocks(t_a, h_blk).numpy()
            else:
                a_rot = a_f64
            # Q_res^T @ B = (B^T @ Q_res)^T
            t_bt = torch.from_numpy(np.ascontiguousarray(b_f64.T))
            b_rot = scale * apply_q_res(t_bt, t_s, t_ho, transpose=False).numpy().T
        elif tid == LoraTargetId.READOUT_HEAD:
            # Operates on unit-RMSNorm rotated state x_norm = u @ Q_res right before lm_head:
            #   (u @ Q_res) @ A_rot^T = u @ A^T  =>  A_rot = A @ Q_res
            #   delta @ Q_res         = (u @ A^T) @ B_rot^T  =>  B_rot = scale * (Q_res^T @ B)
            a_rot = apply_q_res(torch.from_numpy(a_f64), t_s, t_ho, transpose=False).numpy()
            t_bt = torch.from_numpy(np.ascontiguousarray(b_f64.T))
            b_rot = scale * apply_q_res(t_bt, t_s, t_ho, transpose=False).numpy().T
        else:
            raise ValueError(f"Unsupported LoraTargetId: {tid}")

    if balance_fp16:
        return balance_lora_fp16(a_rot, b_rot)
    return (
        np.ascontiguousarray(a_rot, dtype="<f2"),
        np.ascontiguousarray(b_rot, dtype="<f2"),
    )


# ---------------------------------------------------------------------------
# ToolpackWriter & ToolpackFile
# ---------------------------------------------------------------------------


@dataclass
class _PendingLora:
    layer_idx: int
    target_id: int
    rank: int
    in_features: int
    out_features: int
    a_bytes: bytes
    b_bytes: bytes


class ToolpackWriter:
    """Builds a 16 KB / 256 B aligned .toolpack (CODITP01) binary file."""

    def __init__(
        self,
        *,
        hidden_size: int = 2560,
        intermediate_size: int = 9216,
        num_layers: int = 32,
        lora_alpha: float = 8.0,
        hadamard_rotated: bool = True,
        sign_seed: int = 20260924,
        had_down_block: int = 512,
        had_o_block: int = 256,
        had_out_block: int = 128,
        base_fingerprint_sha256: bytes = b"\x00" * 32,
        metadata: Optional[dict[str, Any]] = None,
        is_internal_node: bool = False,
    ):
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_layers = int(num_layers)
        self.lora_alpha = float(lora_alpha)
        self.hadamard_rotated = bool(hadamard_rotated)
        self.sign_seed = int(sign_seed)
        self.had_down_block = int(had_down_block)
        self.had_o_block = int(had_o_block)
        self.had_out_block = int(had_out_block)
        self.base_fingerprint_sha256 = bytes(base_fingerprint_sha256)
        if len(self.base_fingerprint_sha256) != 32:
            raise ValueError("base_fingerprint_sha256 must be 32 bytes")
        self.metadata: dict[str, Any] = dict(metadata or {})
        self.is_internal_node = bool(is_internal_node)

        self._router: Optional[RouterSection] = None
        self._loras: list[_PendingLora] = []
        self._seen_keys: set[tuple[int, int]] = set()
        self._trie_json: Optional[dict[str, Any]] = None
        self._trie_csr: bytes = b""

    def set_metadata(self, metadata: dict[str, Any]) -> None:
        self.metadata = dict(metadata)

    def set_router(
        self,
        branch_name: str,
        prototype: np.ndarray,
        *,
        parent_branch: str = "",
        router_mode: int = int(RouterMode.COSINE_PROTOTYPE),
        threshold_tau: float = 0.35,
        router_w: Optional[np.ndarray] = None,
        router_bias: float = 0.0,
        router_temperature: float = 0.05,
        neg_prototype: Optional[np.ndarray] = None,
        neg_weight: float = 0.0,
        tree_depth: int = 1,
        priority: int = 0,
    ) -> None:
        if not branch_name or not branch_name.strip():
            raise ValueError("branch_name must be non-empty")
        if not (1 <= tree_depth <= MAX_TREE_DEPTH):
            raise ValueError(f"tree_depth must be in 1..{MAX_TREE_DEPTH}, got {tree_depth}")
        if router_temperature <= 0.0:
            raise ValueError(f"router_temperature must be > 0, got {router_temperature}")
        meta = CodiToolpackRouterMeta(
            branch_name=branch_name.strip(),
            parent_branch=parent_branch.strip(),
            router_mode=int(router_mode),
            hidden_size=self.hidden_size,
            threshold_tau=float(threshold_tau),
            router_bias=float(router_bias),
            router_temperature=float(router_temperature),
            neg_weight=float(neg_weight),
            tree_depth=int(tree_depth),
            priority=int(priority),
        )
        self._router = RouterSection(
            meta=meta,
            prototype=np.ascontiguousarray(prototype, dtype="<f4").reshape(-1),
            router_w=np.ascontiguousarray(router_w, dtype="<f4").reshape(-1) if router_w is not None else None,
            neg_prototype=np.ascontiguousarray(neg_prototype, dtype="<f4").reshape(-1) if neg_prototype is not None else None,
        )

    def add_lora_pair(
        self,
        layer_idx: int,
        target_id: LoraTargetId | int,
        a_rot_fp16: np.ndarray,
        b_rot_fp16: np.ndarray,
    ) -> None:
        lid = int(layer_idx)
        tid = int(target_id)
        if not (0 <= lid < self.num_layers):
            raise ValueError(f"layer_idx {lid} out of range 0..{self.num_layers - 1}")
        if not (0 <= tid < int(LoraTargetId.COUNT)):
            raise ValueError(f"target_id {tid} out of range 0..{int(LoraTargetId.COUNT) - 1}")
        key = (lid, tid)
        if key in self._seen_keys:
            raise ValueError(f"Duplicate LoRA entry for (layer={lid}, target={tid})")

        a_arr = np.ascontiguousarray(a_rot_fp16, dtype="<f2")
        b_arr = np.ascontiguousarray(b_rot_fp16, dtype="<f2")
        if a_arr.ndim != 2 or b_arr.ndim != 2:
            raise ValueError(f"A and B must be 2D, got {a_arr.shape}, {b_arr.shape}")
        rank, in_f = int(a_arr.shape[0]), int(a_arr.shape[1])
        out_f, rank_b = int(b_arr.shape[0]), int(b_arr.shape[1])
        if rank != rank_b or not (1 <= rank <= MAX_LORA_RANK):
            raise ValueError(f"Invalid LoRA rank: A={a_arr.shape}, B={b_arr.shape}")

        self._seen_keys.add(key)
        self._loras.append(
            _PendingLora(
                layer_idx=lid,
                target_id=tid,
                rank=rank,
                in_features=in_f,
                out_features=out_f,
                a_bytes=a_arr.tobytes(),
                b_bytes=b_arr.tobytes(),
            )
        )

    def set_trie(self, trie_json_dict: Optional[dict[str, Any]], csr_bytes: bytes = b"") -> None:
        self._trie_json = dict(trie_json_dict) if trie_json_dict is not None else None
        self._trie_csr = bytes(csr_bytes)

    def write(self, out_path: str | Path) -> CodiToolpackHeader:
        if self._router is None:
            raise ValueError("set_router() must be called before write()")
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        flags = int(ToolpackFlags.NONE)
        if self.hadamard_rotated:
            flags |= int(ToolpackFlags.HADAMARD_ROTATED)
        if self.is_internal_node:
            flags |= int(ToolpackFlags.IS_INTERNAL_NODE)

        router_bytes, router_flags = self._router.pack()
        flags |= router_flags

        meta_obj = dict(self.metadata)
        meta_obj.setdefault("format", "codi_toolpack_v1")
        meta_obj.setdefault("branch_name", self._router.meta.branch_name)
        meta_obj.setdefault("parent_branch", self._router.meta.parent_branch)
        meta_bytes = json.dumps(meta_obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")

        # Sort LoRA entries deterministically by (layer_idx, target_id)
        loras_sorted = sorted(self._loras, key=lambda x: (x.layer_idx, x.target_id))
        lora_rank_max = max((x.rank for x in loras_sorted), default=0)

        # Build Trie payload (Section 4) if present
        trie_bytes = b""
        if self._trie_json is not None or self._trie_csr:
            json_bytes = (
                json.dumps(self._trie_json, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                if self._trie_json is not None
                else b""
            )
            num_tools = len(self._trie_json.get("tools", [])) if isinstance(self._trie_json, dict) else 0
            trie_flags = 0
            if self._trie_csr:
                flags |= int(ToolpackFlags.HAS_TRIE_CSR)
                trie_flags |= 1
            if json_bytes:
                flags |= int(ToolpackFlags.HAS_TRIE_JSON)
                trie_flags |= 2
            thdr = CodiToolpackTrieHeader(
                csr_len=len(self._trie_csr),
                json_len=len(json_bytes),
                num_tools=num_tools,
                flags=trie_flags,
            )
            trie_bytes = thdr.pack() + self._trie_csr + json_bytes

        # Compute 16 KB aligned section offsets
        cur = SECTION_ALIGN  # Page 0: Header (256 B) + zeros

        metadata_off = cur
        metadata_len = len(meta_bytes)
        cur = align_up(cur + metadata_len, SECTION_ALIGN)

        router_off = cur
        router_len = len(router_bytes)
        cur = align_up(cur + router_len, SECTION_ALIGN)

        lora_dir_off = cur
        lora_dir_len = len(loras_sorted) * 64
        cur = align_up(cur + lora_dir_len, SECTION_ALIGN)

        weights_off = cur
        w_cur = weights_off
        entries: list[CodiToolpackLoraEntry] = []
        for item in loras_sorted:
            w_cur = align_up(w_cur, TENSOR_ALIGN)
            a_off = w_cur
            w_cur += len(item.a_bytes)
            w_cur = align_up(w_cur, TENSOR_ALIGN)
            b_off = w_cur
            w_cur += len(item.b_bytes)
            entries.append(
                CodiToolpackLoraEntry(
                    layer_idx=item.layer_idx,
                    target_id=item.target_id,
                    rank=item.rank,
                    dtype=DTYPE_FP16,
                    in_features=item.in_features,
                    out_features=item.out_features,
                    a_offset=a_off,
                    a_bytes=len(item.a_bytes),
                    b_offset=b_off,
                    b_bytes=len(item.b_bytes),
                    a_xxh3_64=xxh3_64_bytes(item.a_bytes),
                    b_xxh3_64=xxh3_64_bytes(item.b_bytes),
                )
            )
        weights_len = w_cur - weights_off
        cur = align_up(w_cur, SECTION_ALIGN)

        if trie_bytes:
            trie_off = cur
            trie_len = len(trie_bytes)
            cur = align_up(cur + trie_len, SECTION_ALIGN)
        else:
            trie_off = 0
            trie_len = 0

        total_file_bytes = cur

        header = CodiToolpackHeader(
            magic=MAGIC,
            version=FORMAT_VERSION,
            flags=flags,
            total_file_bytes=total_file_bytes,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            num_layers=self.num_layers,
            lora_rank_max=lora_rank_max,
            lora_alpha=self.lora_alpha,
            sign_seed=self.sign_seed,
            had_down_block=self.had_down_block,
            had_o_block=self.had_o_block,
            had_out_block=self.had_out_block,
            num_lora_entries=len(entries),
            metadata_json_off=metadata_off,
            metadata_json_len=metadata_len,
            router_off=router_off,
            router_len=router_len,
            lora_dir_off=lora_dir_off,
            lora_dir_len=lora_dir_len,
            weights_off=weights_off,
            weights_len=weights_len,
            trie_off=trie_off,
            trie_len=trie_len,
            base_fingerprint_sha256=self.base_fingerprint_sha256,
            header_and_dir_sha256=b"\x00" * 32,
        )

        # Build [0 .. weights_off) in memory and compute SHA-256
        prefix_buf = bytearray(weights_off)
        prefix_buf[0:256] = header.pack()
        prefix_buf[metadata_off : metadata_off + metadata_len] = meta_bytes
        prefix_buf[router_off : router_off + router_len] = router_bytes
        pos = lora_dir_off
        for e in entries:
            prefix_buf[pos : pos + 64] = e.pack()
            pos += 64

        digest = hashlib.sha256(prefix_buf).digest()
        header.header_and_dir_sha256 = digest
        prefix_buf[0:256] = header.pack()

        with open(out_path, "wb") as fh:
            fh.write(prefix_buf)
            for item, entry in zip(loras_sorted, entries):
                cur_pos = fh.tell()
                if entry.a_offset > cur_pos:
                    fh.write(b"\x00" * (entry.a_offset - cur_pos))
                fh.write(item.a_bytes)
                cur_pos = fh.tell()
                if entry.b_offset > cur_pos:
                    fh.write(b"\x00" * (entry.b_offset - cur_pos))
                fh.write(item.b_bytes)
            if trie_bytes:
                cur_pos = fh.tell()
                if trie_off > cur_pos:
                    fh.write(b"\x00" * (trie_off - cur_pos))
                fh.write(trie_bytes)
            cur_pos = fh.tell()
            if total_file_bytes > cur_pos:
                fh.write(b"\x00" * (total_file_bytes - cur_pos))

        return header


class ToolpackFile:
    """Zero-copy mmap reader for .toolpack (CODITP01) with strict SHA-256 & XXH3-64 validation."""

    def __init__(self, path: str | Path, *, verify_sha256: bool = True):
        self.path = Path(path)
        self._fd = os.open(self.path, os.O_RDONLY)
        self._mm: Optional[mmap.mmap] = None
        self._mv: Optional[memoryview] = None
        try:
            self._size = os.fstat(self._fd).st_size
            if self._size < SECTION_ALIGN:
                raise ValueError(f"File too small to be a .toolpack: {self._size} B")
            self._mm = mmap.mmap(self._fd, 0, access=mmap.ACCESS_READ)
            self._mv = memoryview(self._mm)
            self.header = CodiToolpackHeader.unpack(self._mv[:256])
            self._validate_header(verify_sha256=verify_sha256)

            m_off = self.header.metadata_json_off
            m_len = self.header.metadata_json_len
            self.metadata: dict[str, Any] = json.loads(
                bytes(self._mv[m_off : m_off + m_len]).decode("utf-8")
            )

            r_off = self.header.router_off
            r_len = self.header.router_len
            self.router = RouterSection.unpack(self._mv[r_off : r_off + r_len], self.header.flags)
            if self.router.meta.hidden_size != self.header.hidden_size:
                raise ValueError(
                    f"router.hidden_size ({self.router.meta.hidden_size}) != header.hidden_size ({self.header.hidden_size})"
                )
            if not self.router.meta.branch_name:
                raise ValueError("router.branch_name cannot be empty")

            self.lora_entries: list[CodiToolpackLoraEntry] = []
            self.lora_by_key: dict[tuple[int, int], CodiToolpackLoraEntry] = {}
            d_off = self.header.lora_dir_off
            for i in range(self.header.num_lora_entries):
                e = CodiToolpackLoraEntry.unpack(self._mv[d_off + i * 64 : d_off + (i + 1) * 64])
                if e.layer_idx >= self.header.num_layers:
                    raise ValueError(f"LoRA entry layer_idx {e.layer_idx} >= num_layers {self.header.num_layers}")
                if e.target_id >= int(LoraTargetId.COUNT):
                    raise ValueError(f"LoRA entry target_id {e.target_id} >= COUNT")
                if e.rank == 0 or e.rank > MAX_LORA_RANK:
                    raise ValueError(f"LoRA entry invalid rank {e.rank}")
                if e.dtype != DTYPE_FP16:
                    raise ValueError(f"LoRA entry unsupported dtype {e.dtype}")
                if e.a_offset % TENSOR_ALIGN != 0 or e.b_offset % TENSOR_ALIGN != 0:
                    raise ValueError(f"LoRA tensors misaligned: a={e.a_offset}, b={e.b_offset}")
                if e.a_offset + e.a_bytes > self._size or e.b_offset + e.b_bytes > self._size:
                    raise ValueError("LoRA tensor exceeds EOF")
                self.lora_entries.append(e)
                self.lora_by_key[(e.layer_idx, e.target_id)] = e

            self.trie_header: Optional[CodiToolpackTrieHeader] = None
            self.trie_csr: bytes = b""
            self.trie_json: Optional[dict[str, Any]] = None
            if self.header.trie_off > 0 and self.header.trie_len >= 32:
                t_off = self.header.trie_off
                th = CodiToolpackTrieHeader.unpack(self._mv[t_off : t_off + 32])
                self.trie_header = th
                pos = t_off + 32
                if th.csr_len > 0:
                    self.trie_csr = bytes(self._mv[pos : pos + th.csr_len])
                    pos += th.csr_len
                if th.json_len > 0:
                    self.trie_json = json.loads(bytes(self._mv[pos : pos + th.json_len]).decode("utf-8"))
        except Exception:
            self.close()
            raise

    def _validate_header(self, *, verify_sha256: bool) -> None:
        h = self.header
        if h.magic != MAGIC:
            raise ValueError(f"Invalid .toolpack magic: {h.magic!r}")
        if h.version != FORMAT_VERSION:
            raise ValueError(f"Unsupported .toolpack version: {h.version}")
        if h.total_file_bytes != self._size:
            raise ValueError(f"Header total_file_bytes ({h.total_file_bytes}) != actual size ({self._size})")
        for name, off in (
            ("metadata_json", h.metadata_json_off),
            ("router", h.router_off),
            ("lora_dir", h.lora_dir_off),
            ("weights", h.weights_off),
            ("trie", h.trie_off),
        ):
            if off != 0 and off % SECTION_ALIGN != 0:
                raise ValueError(f"Section {name} not aligned to {SECTION_ALIGN}: {off}")

        if verify_sha256:
            assert self._mv is not None
            hasher = hashlib.sha256()
            hasher.update(self._mv[:HEADER_SHA256_OFFSET])
            hasher.update(b"\x00" * HEADER_SHA256_SIZE)
            hasher.update(self._mv[HEADER_SHA256_OFFSET + HEADER_SHA256_SIZE : h.weights_off])
            if hasher.digest() != h.header_and_dir_sha256:
                raise ValueError("SHA-256 mismatch on .toolpack header and directory")

    def get_lora_pair(
        self,
        layer_idx: int,
        target_id: LoraTargetId | int,
        *,
        verify_hash: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self._mv is not None
        e = self.lora_by_key[(int(layer_idx), int(target_id))]
        a_view = self._mv[e.a_offset : e.a_offset + e.a_bytes]
        b_view = self._mv[e.b_offset : e.b_offset + e.b_bytes]
        if verify_hash:
            if e.a_xxh3_64 != 0 and xxh3_64_bytes(a_view) != e.a_xxh3_64:
                raise ValueError(f"XXH3-64 mismatch on A tensor (layer={layer_idx}, target={target_id})")
            if e.b_xxh3_64 != 0 and xxh3_64_bytes(b_view) != e.b_xxh3_64:
                raise ValueError(f"XXH3-64 mismatch on B tensor (layer={layer_idx}, target={target_id})")
        a_arr = np.frombuffer(a_view, dtype="<f2").copy().reshape(e.rank, e.in_features)
        b_arr = np.frombuffer(b_view, dtype="<f2").copy().reshape(e.out_features, e.rank)
        return a_arr, b_arr

    def verify_all_tensors(self) -> int:
        """Verify XXH3-64 checksums of every LoRA tensor in the file."""
        assert self._mv is not None
        for e in self.lora_entries:
            if e.a_xxh3_64 != 0:
                if xxh3_64_bytes(self._mv[e.a_offset : e.a_offset + e.a_bytes]) != e.a_xxh3_64:
                    raise ValueError(f"XXH3-64 mismatch on A (layer={e.layer_idx}, target={e.target_id})")
            if e.b_xxh3_64 != 0:
                if xxh3_64_bytes(self._mv[e.b_offset : e.b_offset + e.b_bytes]) != e.b_xxh3_64:
                    raise ValueError(f"XXH3-64 mismatch on B (layer={e.layer_idx}, target={e.target_id})")
        return len(self.lora_entries)

    def close(self) -> None:
        if self._mv is not None:
            self._mv.release()
            self._mv = None
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> "ToolpackFile":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# In-place router section updater (copies Section 3 + Section 4 byte-for-byte)
# ---------------------------------------------------------------------------


def update_toolpack_router(
    path: str | Path,
    *,
    router_w: Optional[np.ndarray],
    router_bias: float,
    router_temperature: float,
    threshold_tau: float,
    router_mode: int = int(RouterMode.LINEAR_CALIBRATED),
    prototype: Optional[np.ndarray] = None,
    neg_prototype: Optional[np.ndarray] = None,
    neg_weight: Optional[float] = None,
) -> CodiToolpackHeader:
    """Update Section 1B (router) and header SHA-256 while copying Section 3 & 4 verbatim.

    Preserves exact LoRA weights and Trie bytes without re-encoding or modifying them.
    """
    src_path = Path(path)
    with ToolpackFile(src_path, verify_sha256=True) as tf:
        old_h = tf.header
        assert tf._mv is not None
        meta_bytes = bytes(tf._mv[old_h.metadata_json_off : old_h.metadata_json_off + old_h.metadata_json_len])
        old_entries = list(tf.lora_entries)
        tail_bytes = bytes(tf._mv[old_h.weights_off : old_h.total_file_bytes])

        new_meta = CodiToolpackRouterMeta(
            branch_name=tf.router.meta.branch_name,
            parent_branch=tf.router.meta.parent_branch,
            router_mode=int(router_mode),
            hidden_size=old_h.hidden_size,
            threshold_tau=float(threshold_tau),
            router_bias=float(router_bias),
            router_temperature=float(router_temperature),
            neg_weight=float(tf.router.meta.neg_weight if neg_weight is None else neg_weight),
            tree_depth=tf.router.meta.tree_depth,
            priority=tf.router.meta.priority,
        )
        new_router = RouterSection(
            meta=new_meta,
            prototype=tf.router.prototype if prototype is None else np.ascontiguousarray(prototype, dtype="<f4").reshape(-1),
            router_w=np.ascontiguousarray(router_w, dtype="<f4").reshape(-1) if router_w is not None else None,
            neg_prototype=(
                tf.router.neg_prototype
                if neg_prototype is None
                else np.ascontiguousarray(neg_prototype, dtype="<f4").reshape(-1)
            ),
        )

    router_bytes, router_flags = new_router.pack()
    new_flags = (
        int(old_h.flags)
        & ~(int(ToolpackFlags.HAS_ROUTER_LINEAR) | int(ToolpackFlags.HAS_NEG_PROTOTYPE))
    ) | router_flags

    cur = SECTION_ALIGN
    metadata_off = cur
    metadata_len = len(meta_bytes)
    cur = align_up(cur + metadata_len, SECTION_ALIGN)

    router_off = cur
    router_len = len(router_bytes)
    cur = align_up(cur + router_len, SECTION_ALIGN)

    lora_dir_off = cur
    lora_dir_len = len(old_entries) * 64
    cur = align_up(cur + lora_dir_len, SECTION_ALIGN)

    new_weights_off = cur
    delta_off = new_weights_off - old_h.weights_off

    updated_entries: list[CodiToolpackLoraEntry] = []
    for e in old_entries:
        updated_entries.append(
            CodiToolpackLoraEntry(
                layer_idx=e.layer_idx,
                target_id=e.target_id,
                rank=e.rank,
                dtype=e.dtype,
                in_features=e.in_features,
                out_features=e.out_features,
                a_offset=e.a_offset + delta_off,
                a_bytes=e.a_bytes,
                b_offset=e.b_offset + delta_off,
                b_bytes=e.b_bytes,
                a_xxh3_64=e.a_xxh3_64,
                b_xxh3_64=e.b_xxh3_64,
            )
        )

    new_trie_off = (old_h.trie_off + delta_off) if old_h.trie_off > 0 else 0
    new_total_bytes = old_h.total_file_bytes + delta_off

    new_h = CodiToolpackHeader(
        magic=old_h.magic,
        version=old_h.version,
        flags=new_flags,
        total_file_bytes=new_total_bytes,
        hidden_size=old_h.hidden_size,
        intermediate_size=old_h.intermediate_size,
        num_layers=old_h.num_layers,
        lora_rank_max=old_h.lora_rank_max,
        lora_alpha=old_h.lora_alpha,
        sign_seed=old_h.sign_seed,
        had_down_block=old_h.had_down_block,
        had_o_block=old_h.had_o_block,
        had_out_block=old_h.had_out_block,
        num_lora_entries=len(updated_entries),
        metadata_json_off=metadata_off,
        metadata_json_len=metadata_len,
        router_off=router_off,
        router_len=router_len,
        lora_dir_off=lora_dir_off,
        lora_dir_len=lora_dir_len,
        weights_off=new_weights_off,
        weights_len=old_h.weights_len,
        trie_off=new_trie_off,
        trie_len=old_h.trie_len,
        base_fingerprint_sha256=old_h.base_fingerprint_sha256,
        header_and_dir_sha256=b"\x00" * 32,
    )

    prefix_buf = bytearray(new_weights_off)
    prefix_buf[0:256] = new_h.pack()
    prefix_buf[metadata_off : metadata_off + metadata_len] = meta_bytes
    prefix_buf[router_off : router_off + router_len] = router_bytes
    pos = lora_dir_off
    for e in updated_entries:
        prefix_buf[pos : pos + 64] = e.pack()
        pos += 64

    new_h.header_and_dir_sha256 = hashlib.sha256(prefix_buf).digest()
    prefix_buf[0:256] = new_h.pack()

    tmp_path = src_path.with_suffix(src_path.suffix + ".tmp")
    with open(tmp_path, "wb") as fh:
        fh.write(prefix_buf)
        fh.write(tail_bytes)
    tmp_path.replace(src_path)
    return new_h


def write_codirouter(
    out_path: str | Path,
    *,
    classes: Sequence[str],
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    parent_branch: str = "",
    temperature: float = 1.0,
    rotate_hadamard: bool = False,
    already_rotated: bool = False,
    signs: Optional[np.ndarray] = None,
    h_outer: Optional[np.ndarray] = None,
    sign_seed: int = 0,
    route_layer: int = 0,
) -> Path:
    """Exporta un router MLP de 2 capas en formato binario CODIRT01 (~2.5 MiB).

    `parent_branch=""` es el router raíz (Nivel 1); cualquier otro nombre (ej. `"camaras"`)
    registra un mini-router de sub-rama (Niveles 2..4) independiente del resto del árbol.
    `route_layer=0` usa la última capa (default); `route_layer=15` habilita ruteo a mitad de red.
    """
    w1_arr = np.asarray(w1, dtype=np.float64)
    b1_arr = np.asarray(b1, dtype=np.float32).reshape(-1)
    w2_arr = np.asarray(w2, dtype=np.float32)
    b2_arr = np.asarray(b2, dtype=np.float32).reshape(-1)

    h_dim, d_dim = w1_arr.shape
    c_dim = len(classes)
    if b1_arr.shape != (h_dim,) or w2_arr.shape != (c_dim, h_dim) or b2_arr.shape != (c_dim,):
        raise ValueError(
            f"Incompatible MLP router shapes: w1={w1_arr.shape}, b1={b1_arr.shape}, "
            f"w2={w2_arr.shape}, b2={b2_arr.shape}, classes={c_dim}"
        )

    if rotate_hadamard and not already_rotated:
        if signs is None:
            raise ValueError("rotate_hadamard=True requires signs array")
        w1_rot = np.empty((h_dim, d_dim), dtype=np.float32)
        for j in range(h_dim):
            w1_rot[j] = rotate_vector_q_res_fp64(w1_arr[j], signs, h_outer).astype(np.float32)
    else:
        w1_rot = w1_arr.astype(np.float32)

    is_rot_flag = 1 if (rotate_hadamard or already_rotated) else 0
    meta_obj = {"parent": str(parent_branch), "classes": list(classes)}
    meta_bytes = json.dumps(meta_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    hdr = struct.pack(
        "<8sIIIIIQfIIHH12s",
        b"CODIRT01",
        1,
        int(d_dim),
        int(h_dim),
        int(c_dim),
        is_rot_flag,
        int(sign_seed) if is_rot_flag else 0,
        float(temperature),
        len(meta_bytes),
        int(route_layer),
        0,
        0,
        b"\x00" * 12,
    )
    assert len(hdr) == 64

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as fh:
        fh.write(hdr)
        fh.write(meta_bytes)
        fh.write(np.ascontiguousarray(w1_rot, dtype=np.float32).tobytes())
        fh.write(np.ascontiguousarray(b1_arr, dtype=np.float32).tobytes())
        fh.write(np.ascontiguousarray(w2_arr, dtype=np.float32).tobytes())
        fh.write(np.ascontiguousarray(b2_arr, dtype=np.float32).tobytes())
    return dst


def write_codirouter_gbdt(
    out_path: str | Path,
    *,
    classes: Sequence[str],
    hidden_size: int,
    proj_matrix: Optional[np.ndarray],
    trees_nodes: np.ndarray,
    bias: np.ndarray,
    parent_branch: str = "",
    temperature: float = 1.0,
    already_rotated: bool = True,
    sign_seed: int = 0,
    route_layer: int = 0,
    linear_residual: bool = False,
) -> Path:
    """Exporta un router GBDT compacto INT8 en formato binario CODIRT02 (~30-100 KB, <0.02 ms).

    `proj_matrix`: optional FP32 [K, D] quantized per-row to INT8 + FP32 scale.
    `trees_nodes`: int16/structured array of shape [C, T, N_nodes, 4] = (feat, left, right, val_q).
    `bias`: FP32 [C].
    `linear_residual`: when True, sets reserved[0] bit 0 so C++ starts each class score from
      `bias[c] + proj[c]` and boosts only the nonlinear residual via trees (ResLin+GBDT).
    """
    c_dim = len(classes)
    nodes_arr = np.asarray(trees_nodes)
    if nodes_arr.ndim != 4 or nodes_arr.shape[0] != c_dim or nodes_arr.shape[3] != 4:
        raise ValueError(f"trees_nodes must have shape [C, T, N_nodes, 4], got {nodes_arr.shape}")
    _, n_trees, n_nodes, _ = nodes_arr.shape
    bias_arr = np.asarray(bias, dtype=np.float32).reshape(c_dim)

    if proj_matrix is not None and proj_matrix.size > 0:
        pm = np.asarray(proj_matrix, dtype=np.float32)
        n_proj, d_dim = pm.shape
        if d_dim != int(hidden_size):
            raise ValueError(f"proj_matrix dim {d_dim} != hidden_size {hidden_size}")
        max_abs = np.max(np.abs(pm), axis=1)
        scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
        proj_q = np.clip(np.round(pm / scales[:, None]), -127, 127).astype(np.int8)
    else:
        n_proj = 0
        proj_q = np.zeros((0, int(hidden_size)), dtype=np.int8)
        scales = np.zeros((0,), dtype=np.float32)

    is_rot_flag = 1 if already_rotated else 0
    meta_obj = {
        "parent": str(parent_branch),
        "classes": list(classes),
        "format": "CODIRT02_RESLIN_GBDT" if linear_residual else "CODIRT02_GBDT",
    }
    meta_bytes = json.dumps(meta_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    res_bytes = (b"\x01" + b"\x00" * 11) if linear_residual else (b"\x00" * 12)
    hdr = struct.pack(
        "<8sIIIIIQfIIHH12s",
        b"CODIRT02",
        1,
        int(hidden_size),
        int(n_trees),
        int(c_dim),
        is_rot_flag,
        int(sign_seed) if is_rot_flag else 0,
        float(temperature),
        len(meta_bytes),
        int(route_layer),
        int(n_nodes),
        int(n_proj),
        res_bytes,
    )
    assert len(hdr) == 64

    # Pack GbdtNode { uint16 feat; int16 left; int16 right; int16 val_q; } (8 bytes)
    flat_nodes = nodes_arr.reshape(-1, 4)
    node_bytes = bytearray(len(flat_nodes) * 8)
    for i, (ft, lf, rg, vq) in enumerate(flat_nodes):
        struct.pack_into("<Hhhh", node_bytes, i * 8, int(ft), int(lf), int(rg), int(vq))

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as fh:
        fh.write(hdr)
        fh.write(meta_bytes)
        if n_proj > 0:
            fh.write(np.ascontiguousarray(proj_q, dtype=np.int8).tobytes())
            fh.write(np.ascontiguousarray(scales, dtype=np.float32).tobytes())
        fh.write(node_bytes)
        fh.write(np.ascontiguousarray(bias_arr, dtype=np.float32).tobytes())
    return dst


def write_codirouter_mproto(
    out_path: str | Path,
    *,
    classes: Sequence[str],
    prototypes: np.ndarray,
    proto_class_ids: np.ndarray,
    tau: float = 20.0,
    proto_bias: Optional[np.ndarray] = None,
    class_bias: Optional[np.ndarray] = None,
    parent_branch: str = "",
    temperature: float = 1.0,
    already_rotated: bool = True,
    sign_seed: int = 0,
    route_layer: int = 0,
) -> Path:
    """Exporta un router Multi-Prototype Spherical K-Means INT8 en formato binario CODIRT03 (~165 KB, ~15 us).

    `prototypes`: FP32 [K, D] (L2-normalized sub-cluster centroids per class).
    `proto_class_ids`: uint16 [K] class index in [0, C) for each prototype.
    `tau`: cosine LogSumExp sharpness baked into effective per-row scales (`scale * tau / sqrt(D)`).
    """
    c_dim = len(classes)
    pm = np.asarray(prototypes, dtype=np.float32)
    if pm.ndim != 2 or pm.shape[0] == 0:
        raise ValueError(f"prototypes must be non-empty 2D [K, D], got {pm.shape}")
    k_protos, d_dim = pm.shape
    cls_ids = np.asarray(proto_class_ids, dtype="<u2").reshape(k_protos)
    if int(cls_ids.max()) >= c_dim:
        raise ValueError(f"proto_class_ids max {int(cls_ids.max())} >= num_classes {c_dim}")

    # Unit-normalize prototypes defensively, quantize per-row to INT8, and bake tau/sqrt(D) into scale
    norms = np.linalg.norm(pm, axis=1, keepdims=True) + 1e-8
    pm_unit = (pm / norms).astype(np.float32)
    max_abs = np.max(np.abs(pm_unit), axis=1)
    raw_scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    proto_q = np.clip(np.round(pm_unit / raw_scales[:, None]), -127, 127).astype(np.int8)
    eff_scales = (raw_scales * (float(tau) / math.sqrt(float(d_dim)))).astype(np.float32)

    pb_arr = (
        np.zeros((k_protos,), dtype=np.float32)
        if proto_bias is None
        else np.asarray(proto_bias, dtype=np.float32).reshape(k_protos)
    )
    cb_arr = (
        np.zeros((c_dim,), dtype=np.float32)
        if class_bias is None
        else np.asarray(class_bias, dtype=np.float32).reshape(c_dim)
    )

    is_rot_flag = 1 if already_rotated else 0
    meta_obj = {
        "parent": str(parent_branch),
        "classes": list(classes),
        "format": "CODIRT03_MPROTO",
        "num_protos": int(k_protos),
        "tau": float(tau),
    }
    meta_bytes = json.dumps(meta_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    hdr = struct.pack(
        "<8sIIIIIQfIIHH12s",
        b"CODIRT03",
        1,
        int(d_dim),
        int(k_protos),
        int(c_dim),
        is_rot_flag,
        int(sign_seed) if is_rot_flag else 0,
        float(temperature),
        len(meta_bytes),
        int(route_layer),
        0,
        int(k_protos),
        b"\x00" * 12,
    )
    assert len(hdr) == 64

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as fh:
        fh.write(hdr)
        fh.write(meta_bytes)
        fh.write(np.ascontiguousarray(proto_q, dtype=np.int8).tobytes())
        fh.write(np.ascontiguousarray(eff_scales, dtype="<f4").tobytes())
        fh.write(np.ascontiguousarray(cls_ids, dtype="<u2").tobytes())
        fh.write(np.ascontiguousarray(pb_arr, dtype="<f4").tobytes())
        fh.write(np.ascontiguousarray(cb_arr, dtype="<f4").tobytes())
    return dst

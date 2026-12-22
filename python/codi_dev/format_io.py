"""Lector/escritor binario .bacodi / .codi 100% bit-compatible con include/codi/format.hpp."""
from __future__ import annotations

import hashlib
import json
import mmap
import os
import struct
from dataclasses import dataclass, field
from enum import IntEnum, IntFlag
from pathlib import Path
from typing import Any

import numpy as np
import xxhash

MAGIC = b"CODI"
FORMAT_VERSION = 1
PAGE_ALIGN = 16384  # 16 KB (Apple Silicon zero-copy + Linux 4 KB compatible)
TENSOR_ALIGN = 256
NO_SCALE_IDX = (1 << 64) - 1


class Dtype(IntEnum):
    FP32 = 0
    FP16 = 1
    BF16 = 2
    INT8 = 3
    UINT32 = 4
    W16_FP16 = 5
    W8_SYM_PC = 6
    W4_SYM_G64 = 10
    W4_TC_G128 = 11
    W2_E8_G64 = 12
    W3_LLOYD_G64 = 13
    W4_SYM_G32 = 14
    W2_LLOYD_G64 = 15


class Flags(IntFlag):
    NONE = 0
    HADAMARD_ROTATED = 1 << 0
    HAS_CODI_BRIDGE = 1 << 1
    PRUNED_LM_HEAD = 1 << 2
    HAS_PREFIX_SNAP = 1 << 3
    HAS_TOOL_TRIE = 1 << 4
    HAS_MMPROJ = 1 << 5


# Formatos struct little-endian exactamente alineados con include/codi/format.hpp
FILE_HEADER_FMT = "<4sIIIQ14Q32s88s"
TENSOR_ENTRY_FMT = "<64sQQ4IHHIQQ8s"
HADAMARD_META_FMT = "<6IfI"
TRIE_NODE_FMT = "<IHH"
TRIE_EDGE_FMT = "<II"

assert struct.calcsize(FILE_HEADER_FMT) == 256
assert struct.calcsize(TENSOR_ENTRY_FMT) == 128
assert struct.calcsize(HADAMARD_META_FMT) == 32
assert struct.calcsize(TRIE_NODE_FMT) == 8
assert struct.calcsize(TRIE_EDGE_FMT) == 8

SHA256_FIELD_OFFSET = 136
SHA256_FIELD_SIZE = 32


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def xxh3_64_bytes(data: bytes | bytearray | memoryview) -> int:
    return xxhash.xxh3_64_intdigest(data)


@dataclass
class FileHeader:
    magic: bytes = MAGIC
    version: int = FORMAT_VERSION
    flags: int = 0
    num_tensors: int = 0
    total_file_bytes: int = 0
    manifest_json_off: int = 0
    manifest_json_len: int = 0
    tensor_dir_off: int = 0
    tensor_dir_len: int = 0
    hadamard_off: int = 0
    hadamard_len: int = 0
    vocab_off: int = 0
    vocab_len: int = 0
    weights_off: int = 0
    weights_len: int = 0
    snapshot_off: int = 0
    snapshot_len: int = 0
    extras_off: int = 0
    extras_len: int = 0
    header_and_dir_sha256: bytes = b"\x00" * 32
    reserved: bytes = b"\x00" * 88

    def pack(self) -> bytes:
        assert len(self.magic) == 4
        assert len(self.header_and_dir_sha256) == 32
        assert len(self.reserved) == 88
        return struct.pack(
            FILE_HEADER_FMT,
            self.magic,
            self.version,
            int(self.flags),
            self.num_tensors,
            self.total_file_bytes,
            self.manifest_json_off,
            self.manifest_json_len,
            self.tensor_dir_off,
            self.tensor_dir_len,
            self.hadamard_off,
            self.hadamard_len,
            self.vocab_off,
            self.vocab_len,
            self.weights_off,
            self.weights_len,
            self.snapshot_off,
            self.snapshot_len,
            self.extras_off,
            self.extras_len,
            self.header_and_dir_sha256,
            self.reserved,
        )

    @classmethod
    def unpack(cls, buf: bytes | memoryview) -> "FileHeader":
        vals = struct.unpack(FILE_HEADER_FMT, buf[:256])
        return cls(
            magic=vals[0],
            version=vals[1],
            flags=vals[2],
            num_tensors=vals[3],
            total_file_bytes=vals[4],
            manifest_json_off=vals[5],
            manifest_json_len=vals[6],
            tensor_dir_off=vals[7],
            tensor_dir_len=vals[8],
            hadamard_off=vals[9],
            hadamard_len=vals[10],
            vocab_off=vals[11],
            vocab_len=vals[12],
            weights_off=vals[13],
            weights_len=vals[14],
            snapshot_off=vals[15],
            snapshot_len=vals[16],
            extras_off=vals[17],
            extras_len=vals[18],
            header_and_dir_sha256=vals[19],
            reserved=vals[20],
        )


@dataclass
class TensorEntry:
    name: str
    data_offset: int
    data_bytes: int
    shape: tuple[int, int, int, int]
    ndim: int
    dtype: Dtype
    group_size: int = 0
    scale_tensor_idx: int = NO_SCALE_IDX
    xxh3_64: int = 0
    reserved: bytes = b"\x00" * 8

    def logical_shape(self) -> tuple[int, ...]:
        return self.shape[: self.ndim]

    def pack(self) -> bytes:
        name_b = self.name.encode("utf-8")
        if len(name_b) >= 64:
            raise ValueError(f"Nombre de tensor excede 63 bytes UTF-8: {self.name!r}")
        name_padded = name_b + b"\x00" * (64 - len(name_b))
        return struct.pack(
            TENSOR_ENTRY_FMT,
            name_padded,
            self.data_offset,
            self.data_bytes,
            self.shape[0],
            self.shape[1],
            self.shape[2],
            self.shape[3],
            self.ndim,
            int(self.dtype),
            self.group_size,
            self.scale_tensor_idx,
            self.xxh3_64,
            self.reserved,
        )

    @classmethod
    def unpack(cls, buf: bytes | memoryview) -> "TensorEntry":
        vals = struct.unpack(TENSOR_ENTRY_FMT, buf[:128])
        raw_name = vals[0].split(b"\x00", 1)[0].decode("utf-8")
        return cls(
            name=raw_name,
            data_offset=vals[1],
            data_bytes=vals[2],
            shape=(vals[3], vals[4], vals[5], vals[6]),
            ndim=vals[7],
            dtype=Dtype(vals[8]),
            group_size=vals[9],
            scale_tensor_idx=vals[10],
            xxh3_64=vals[11],
            reserved=vals[12],
        )


@dataclass
class HadamardCodiSection:
    hidden_size: int
    had_down_block: int
    had_o_block: int
    had_out_block: int
    codi_k: int
    sign_seed: int
    rms_norm_eps: float
    h_outer_dim: int
    sign_bitmask: bytes
    h_outer_matrix: np.ndarray  # float32 [h_outer_dim, h_outer_dim] o vacío si h_outer_dim == 0
    gamma_final: np.ndarray  # float32 [hidden_size]

    def pack(self) -> bytes:
        expected_mask = (self.hidden_size + 7) // 8
        assert len(self.sign_bitmask) == expected_mask
        h_outer = np.ascontiguousarray(self.h_outer_matrix, dtype="<f4")
        gamma = np.ascontiguousarray(self.gamma_final, dtype="<f4")
        assert h_outer.size == self.h_outer_dim * self.h_outer_dim
        assert gamma.size == self.hidden_size
        meta = struct.pack(
            HADAMARD_META_FMT,
            self.hidden_size,
            self.had_down_block,
            self.had_o_block,
            self.had_out_block,
            self.codi_k,
            self.sign_seed,
            float(self.rms_norm_eps),
            self.h_outer_dim,
        )
        return meta + self.sign_bitmask + h_outer.tobytes() + gamma.tobytes()

    @classmethod
    def unpack(cls, buf: bytes | memoryview) -> "HadamardCodiSection":
        (
            hidden_size,
            had_down_block,
            had_o_block,
            had_out_block,
            codi_k,
            sign_seed,
            rms_norm_eps,
            h_outer_dim,
        ) = struct.unpack(HADAMARD_META_FMT, buf[:32])
        pos = 32
        mask_len = (hidden_size + 7) // 8
        sign_bitmask = bytes(buf[pos : pos + mask_len])
        pos += mask_len
        h_bytes = h_outer_dim * h_outer_dim * 4
        if h_outer_dim > 0:
            h_outer = np.frombuffer(buf[pos : pos + h_bytes], dtype="<f4").copy().reshape(h_outer_dim, h_outer_dim)
        else:
            h_outer = np.empty((0, 0), dtype=np.float32)
        pos += h_bytes
        g_bytes = hidden_size * 4
        gamma_final = np.frombuffer(buf[pos : pos + g_bytes], dtype="<f4").copy().reshape(hidden_size)
        return cls(
            hidden_size=hidden_size,
            had_down_block=had_down_block,
            had_o_block=had_o_block,
            had_out_block=had_out_block,
            codi_k=codi_k,
            sign_seed=sign_seed,
            rms_norm_eps=rms_norm_eps,
            h_outer_dim=h_outer_dim,
            sign_bitmask=sign_bitmask,
            h_outer_matrix=h_outer,
            gamma_final=gamma_final,
        )


@dataclass
class VocabSection:
    full_vocab_size: int
    act_to_orig: np.ndarray  # uint32 [V_act]
    orig_to_act: np.ndarray  # int32 [full_vocab_size], -1 si ausente
    tokenizer_json: bytes = b""

    def pack(self) -> bytes:
        a2o = np.ascontiguousarray(self.act_to_orig, dtype="<u4")
        o2a = np.ascontiguousarray(self.orig_to_act, dtype="<i4")
        assert o2a.size == self.full_vocab_size
        hdr = struct.pack("<III", self.full_vocab_size, a2o.size, len(self.tokenizer_json))
        return hdr + a2o.tobytes() + o2a.tobytes() + self.tokenizer_json

    @classmethod
    def unpack(cls, buf: bytes | memoryview) -> "VocabSection":
        full_v, act_v, tok_len = struct.unpack("<III", buf[:12])
        pos = 12
        a2o = np.frombuffer(buf[pos : pos + act_v * 4], dtype="<u4").copy()
        pos += act_v * 4
        o2a = np.frombuffer(buf[pos : pos + full_v * 4], dtype="<i4").copy()
        pos += full_v * 4
        tok_json = bytes(buf[pos : pos + tok_len])
        return cls(full_vocab_size=full_v, act_to_orig=a2o, orig_to_act=o2a, tokenizer_json=tok_json)


@dataclass
class TrieSection:
    nodes: list[tuple[int, int, int]] = field(default_factory=list)  # (first_edge_idx, num_edges, chain_len)
    edges: list[tuple[int, int]] = field(default_factory=list)  # (token_orig_id, target_node_idx)

    def pack(self) -> bytes:
        out = bytearray(struct.pack("<II", len(self.nodes), len(self.edges)))
        for first_e, num_e, chain_l in self.nodes:
            out.extend(struct.pack(TRIE_NODE_FMT, first_e, num_e, chain_l))
        for tok_id, tgt in self.edges:
            out.extend(struct.pack(TRIE_EDGE_FMT, tok_id, tgt))
        return bytes(out)

    @classmethod
    def unpack(cls, buf: bytes | memoryview) -> "TrieSection":
        n_nodes, n_edges = struct.unpack("<II", buf[:8])
        pos = 8
        nodes = []
        for _ in range(n_nodes):
            nodes.append(struct.unpack(TRIE_NODE_FMT, buf[pos : pos + 8]))
            pos += 8
        edges = []
        for _ in range(n_edges):
            edges.append(struct.unpack(TRIE_EDGE_FMT, buf[pos : pos + 8]))
            pos += 8
        return cls(nodes=nodes, edges=edges)


@dataclass
class _PendingTensor:
    name: str
    raw_bytes: bytes
    shape: tuple[int, int, int, int]
    ndim: int
    dtype: Dtype
    group_size: int
    scale_name: str | None


class BacodiWriter:
    """Construye un archivo .bacodi/.codi alineado a 4096 B (secciones) y 256 B (tensores)."""

    def __init__(self, manifest: dict[str, Any], flags: int = 0):
        self.manifest = dict(manifest)
        self.flags = int(flags)
        self.hadamard: HadamardCodiSection | None = None
        self.vocab: VocabSection | None = None
        self.trie: TrieSection | None = None
        self._weight_tensors: list[_PendingTensor] = []
        self._snapshot_prefix_tokens: np.ndarray | None = None
        self._snapshot_tensors: list[_PendingTensor] = []

    def set_hadamard(self, sec: HadamardCodiSection) -> None:
        self.hadamard = sec
        self.flags |= int(Flags.HADAMARD_ROTATED)
        if sec.codi_k > 0:
            self.flags |= int(Flags.HAS_CODI_BRIDGE)

    def set_vocab(self, sec: VocabSection, pruned: bool = False) -> None:
        self.vocab = sec
        if pruned:
            self.flags |= int(Flags.PRUNED_LM_HEAD)

    def set_trie(self, sec: TrieSection) -> None:
        self.trie = sec
        self.flags |= int(Flags.HAS_TOOL_TRIE)

    def add_tensor(
        self,
        name: str,
        raw_bytes: bytes,
        shape: tuple[int, ...] | list[int],
        dtype: Dtype,
        group_size: int = 0,
        scale_name: str | None = None,
        section: str = "weights",
    ) -> None:
        ndim = len(shape)
        if not (1 <= ndim <= 4):
            raise ValueError(f"ndim inválido ({ndim}) para {name}")
        padded_shape = tuple(int(s) for s in shape) + (1,) * (4 - ndim)
        pt = _PendingTensor(
            name=name,
            raw_bytes=raw_bytes,
            shape=padded_shape,  # type: ignore[arg-type]
            ndim=ndim,
            dtype=Dtype(dtype),
            group_size=int(group_size),
            scale_name=scale_name,
        )
        if section == "weights":
            self._weight_tensors.append(pt)
        elif section == "snapshot":
            self._snapshot_tensors.append(pt)
        else:
            raise ValueError(f"Sección desconocida: {section}")

    def set_snapshot_prefix(self, prefix_tokens: list[int] | np.ndarray) -> None:
        self._snapshot_prefix_tokens = np.ascontiguousarray(prefix_tokens, dtype="<u4")
        self.flags |= int(Flags.HAS_PREFIX_SNAP)

    def write(self, path: str | Path) -> FileHeader:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Incluir metadatos del prefijo en el manifest si existe snapshot
        if self._snapshot_prefix_tokens is not None:
            pref_bytes = self._snapshot_prefix_tokens.tobytes()
            self.manifest["prefix_num_tokens"] = int(self._snapshot_prefix_tokens.size)
            self.manifest["prefix_sha256"] = hashlib.sha256(pref_bytes).hexdigest()
            self.add_tensor(
                "snapshot.prefix_tokens",
                pref_bytes,
                shape=(int(self._snapshot_prefix_tokens.size),),
                dtype=Dtype.UINT32,
                section="snapshot",
            )

        manifest_bytes = json.dumps(self.manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        had_bytes = self.hadamard.pack() if self.hadamard is not None else b""
        vocab_bytes = self.vocab.pack() if self.vocab is not None else b""
        extras_bytes = self.trie.pack() if self.trie is not None else b""

        all_tensors = self._weight_tensors + self._snapshot_tensors
        name_to_idx = {t.name: i for i, t in enumerate(all_tensors)}
        if len(name_to_idx) != len(all_tensors):
            raise ValueError("Nombres de tensores duplicados al escribir .bacodi")

        # Calcular offsets de secciones alineadas a PAGE_ALIGN (4096 B)
        cur = PAGE_ALIGN  # Página 0 reservada para FileHeader (256 B) + ceros

        manifest_off = cur
        manifest_len = len(manifest_bytes)
        cur = align_up(cur + manifest_len, PAGE_ALIGN)

        tensor_dir_off = cur
        tensor_dir_len = len(all_tensors) * 128
        cur = align_up(cur + tensor_dir_len, PAGE_ALIGN)

        hadamard_off = cur if had_bytes else 0
        hadamard_len = len(had_bytes)
        if had_bytes:
            cur = align_up(cur + hadamard_len, PAGE_ALIGN)

        vocab_off = cur if vocab_bytes else 0
        vocab_len = len(vocab_bytes)
        if vocab_bytes:
            cur = align_up(cur + vocab_len, PAGE_ALIGN)

        weights_off = cur
        w_cur = weights_off
        entries: list[TensorEntry] = []

        for pt in self._weight_tensors:
            w_cur = align_up(w_cur, TENSOR_ALIGN)
            scale_idx = NO_SCALE_IDX if pt.scale_name is None else name_to_idx[pt.scale_name]
            entries.append(
                TensorEntry(
                    name=pt.name,
                    data_offset=w_cur,
                    data_bytes=len(pt.raw_bytes),
                    shape=pt.shape,
                    ndim=pt.ndim,
                    dtype=pt.dtype,
                    group_size=pt.group_size,
                    scale_tensor_idx=scale_idx,
                    xxh3_64=xxh3_64_bytes(pt.raw_bytes),
                )
            )
            w_cur += len(pt.raw_bytes)
        weights_len = w_cur - weights_off
        cur = align_up(w_cur, PAGE_ALIGN)

        if self._snapshot_tensors:
            snapshot_off = cur
            s_cur = snapshot_off
            for pt in self._snapshot_tensors:
                s_cur = align_up(s_cur, TENSOR_ALIGN)
                scale_idx = NO_SCALE_IDX if pt.scale_name is None else name_to_idx[pt.scale_name]
                entries.append(
                    TensorEntry(
                        name=pt.name,
                        data_offset=s_cur,
                        data_bytes=len(pt.raw_bytes),
                        shape=pt.shape,
                        ndim=pt.ndim,
                        dtype=pt.dtype,
                        group_size=pt.group_size,
                        scale_tensor_idx=scale_idx,
                        xxh3_64=xxh3_64_bytes(pt.raw_bytes),
                    )
                )
                s_cur += len(pt.raw_bytes)
            snapshot_len = s_cur - snapshot_off
            cur = align_up(s_cur, PAGE_ALIGN)
        else:
            snapshot_off = 0
            snapshot_len = 0

        if extras_bytes:
            extras_off = cur
            extras_len = len(extras_bytes)
            cur = align_up(cur + extras_len, PAGE_ALIGN)
        else:
            extras_off = 0
            extras_len = 0

        total_file_bytes = cur

        header = FileHeader(
            magic=MAGIC,
            version=FORMAT_VERSION,
            flags=self.flags,
            num_tensors=len(entries),
            total_file_bytes=total_file_bytes,
            manifest_json_off=manifest_off,
            manifest_json_len=manifest_len,
            tensor_dir_off=tensor_dir_off,
            tensor_dir_len=tensor_dir_len,
            hadamard_off=hadamard_off,
            hadamard_len=hadamard_len,
            vocab_off=vocab_off,
            vocab_len=vocab_len,
            weights_off=weights_off,
            weights_len=weights_len,
            snapshot_off=snapshot_off,
            snapshot_len=snapshot_len,
            extras_off=extras_off,
            extras_len=extras_len,
            header_and_dir_sha256=b"\x00" * 32,
        )

        # Construir el prefijo [0 .. weights_off) en memoria para calcular SHA-256 exacto
        prefix_buf = bytearray(weights_off)
        prefix_buf[0:256] = header.pack()
        prefix_buf[manifest_off : manifest_off + manifest_len] = manifest_bytes
        dir_pos = tensor_dir_off
        for e in entries:
            prefix_buf[dir_pos : dir_pos + 128] = e.pack()
            dir_pos += 128
        if had_bytes:
            prefix_buf[hadamard_off : hadamard_off + hadamard_len] = had_bytes
        if vocab_bytes:
            prefix_buf[vocab_off : vocab_off + vocab_len] = vocab_bytes

        digest = hashlib.sha256(prefix_buf).digest()
        header.header_and_dir_sha256 = digest
        prefix_buf[0:256] = header.pack()

        # Escribir archivo completo
        with open(path, "wb") as f:
            f.write(prefix_buf)
            # Pesos + snapshot
            for pt, entry in zip(all_tensors, entries):
                cur_pos = f.tell()
                if entry.data_offset > cur_pos:
                    f.write(b"\x00" * (entry.data_offset - cur_pos))
                f.write(pt.raw_bytes)
            # Extras
            if extras_bytes:
                cur_pos = f.tell()
                if extras_off > cur_pos:
                    f.write(b"\x00" * (extras_off - cur_pos))
                f.write(extras_bytes)
            # Pad final a PAGE_ALIGN
            cur_pos = f.tell()
            if total_file_bytes > cur_pos:
                f.write(b"\x00" * (total_file_bytes - cur_pos))

        return header


class BacodiFile:
    """Lector zero-copy mmap de archivos .bacodi / .codi con validación SHA-256 y XXH3-64."""

    def __init__(self, path: str | Path, verify_sha256: bool = True):
        self.path = Path(path)
        self._fd = os.open(self.path, os.O_RDONLY)
        try:
            self._size = os.fstat(self._fd).st_size
            if self._size < PAGE_ALIGN:
                raise ValueError(f"Archivo demasiado pequeño para ser .bacodi: {self._size} B")
            self._mm = mmap.mmap(self._fd, 0, access=mmap.ACCESS_READ)
            self._mv = memoryview(self._mm)
            self.header = FileHeader.unpack(self._mv[:256])
            self._validate_header(verify_sha256=verify_sha256)

            m_off = self.header.manifest_json_off
            m_len = self.header.manifest_json_len
            self.manifest: dict[str, Any] = json.loads(bytes(self._mv[m_off : m_off + m_len]).decode("utf-8"))

            self.entries: list[TensorEntry] = []
            self.entries_by_name: dict[str, TensorEntry] = {}
            d_off = self.header.tensor_dir_off
            for i in range(self.header.num_tensors):
                e = TensorEntry.unpack(self._mv[d_off + i * 128 : d_off + (i + 1) * 128])
                if e.data_offset % TENSOR_ALIGN != 0:
                    raise ValueError(f"Tensor {e.name} desalineado: offset={e.data_offset}")
                if e.data_offset + e.data_bytes > self._size:
                    raise ValueError(f"Tensor {e.name} excede EOF")
                self.entries.append(e)
                self.entries_by_name[e.name] = e

            self.hadamard: HadamardCodiSection | None = None
            if self.header.hadamard_len > 0:
                h_off = self.header.hadamard_off
                h_len = self.header.hadamard_len
                self.hadamard = HadamardCodiSection.unpack(self._mv[h_off : h_off + h_len])

            self.vocab: VocabSection | None = None
            if self.header.vocab_len > 0:
                v_off = self.header.vocab_off
                v_len = self.header.vocab_len
                self.vocab = VocabSection.unpack(self._mv[v_off : v_off + v_len])

            self.trie: TrieSection | None = None
            if self.header.extras_len > 0 and (self.header.flags & int(Flags.HAS_TOOL_TRIE)):
                e_off = self.header.extras_off
                e_len = self.header.extras_len
                self.trie = TrieSection.unpack(self._mv[e_off : e_off + e_len])
        except Exception:
            self.close()
            raise

    def _validate_header(self, verify_sha256: bool) -> None:
        h = self.header
        if h.magic != MAGIC:
            raise ValueError(f"Magic inválido: {h.magic!r}")
        if h.version != FORMAT_VERSION:
            raise ValueError(f"Versión no soportada: {h.version}")
        if h.total_file_bytes != self._size:
            raise ValueError(f"Tamaño en header ({h.total_file_bytes}) != archivo ({self._size})")
        for name, off in (
            ("manifest", h.manifest_json_off),
            ("tensor_dir", h.tensor_dir_off),
            ("hadamard", h.hadamard_off),
            ("vocab", h.vocab_off),
            ("weights", h.weights_off),
            ("snapshot", h.snapshot_off),
            ("extras", h.extras_off),
        ):
            if off != 0 and off % PAGE_ALIGN != 0:
                raise ValueError(f"Sección {name} no alineada a {PAGE_ALIGN}: {off}")

        if verify_sha256:
            hasher = hashlib.sha256()
            hasher.update(self._mv[:SHA256_FIELD_OFFSET])
            hasher.update(b"\x00" * SHA256_FIELD_SIZE)
            hasher.update(self._mv[SHA256_FIELD_OFFSET + SHA256_FIELD_SIZE : h.weights_off])
            if hasher.digest() != h.header_and_dir_sha256:
                raise ValueError("SHA-256 de cabecera y directorio no coincide (archivo corrupto)")

    def has_tensor(self, name: str) -> bool:
        return name in self.entries_by_name

    def get_entry(self, name: str) -> TensorEntry:
        return self.entries_by_name[name]

    def get_tensor_view(self, name: str, verify_hash: bool = True) -> memoryview:
        e = self.entries_by_name[name]
        view = self._mv[e.data_offset : e.data_offset + e.data_bytes]
        if verify_hash:
            calc = xxh3_64_bytes(view)
            if calc != e.xxh3_64:
                raise ValueError(f"Checksum XXH3-64 falló para tensor {name}")
        return view

    def get_scale_view(self, name: str, verify_hash: bool = True) -> memoryview | None:
        e = self.entries_by_name[name]
        if e.scale_tensor_idx == NO_SCALE_IDX:
            return None
        se = self.entries[e.scale_tensor_idx]
        view = self._mv[se.data_offset : se.data_offset + se.data_bytes]
        if verify_hash:
            calc = xxh3_64_bytes(view)
            if calc != se.xxh3_64:
                raise ValueError(f"Checksum XXH3-64 falló para escalas de {name}")
        return view

    def close(self) -> None:
        if getattr(self, "_mv", None) is not None:
            self._mv.release()
            self._mv = None  # type: ignore[assignment]
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None  # type: ignore[assignment]
        if getattr(self, "_fd", None) is not None:
            os.close(self._fd)
            self._fd = None  # type: ignore[assignment]

    def __enter__(self) -> "BacodiFile":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

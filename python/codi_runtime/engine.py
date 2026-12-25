"""Public Python runtime wrapper over compiled codi-engine native libraries."""
from __future__ import annotations

import ctypes
import json
import math
import os
import platform
import re
import struct
import threading
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from .epistemic import (
    EpistemicCalibration,
    EpistemicDetector,
    compute_top64_from_logits,
    strip_epistemic_tags,
)
from .metrics import StepTelemetryEvent

CODI_MAX_LOADED_TOOLPACKS = 64
CODI_MAX_ACTIVE_PACKS_PER_SLOT = 4
TP_FLAG_HAS_TRIE_CSR = 1 << 3
TP_FLAG_HAS_TRIE_JSON = 1 << 4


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


class CodiToolpackInfoC(ctypes.Structure):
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


class CodiRouterConfigC(ctypes.Structure):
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


@dataclass
class ToolpackInfo:
    pack_id: int
    branch_name: str
    parent_branch: str
    path: str
    flags: int
    lora_rank_max: int
    num_lora_entries: int
    router_mode: int
    tree_depth: int
    threshold_tau: float
    file_bytes: int
    vram_bytes: int
    has_trie: bool = False
    status: str = "loaded"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RoutedPack:
    pack_id: int
    name: str
    weight: float

    def to_dict(self) -> dict[str, Any]:
        return {"pack_id": self.pack_id, "name": self.name, "weight": round(float(self.weight), 4)}


@dataclass
class RouteDecision:
    packs: list[RoutedPack]
    confidence: float
    prose_score: float


@dataclass
class RouterConfig:
    prose_threshold: float = 0.50
    multi_branch_tau: float = 0.45
    multi_branch_ratio: float = 0.65
    merge_gain: float = 1.00
    max_active_packs: int = 2
    commit_steps: int = 1
    disable_prose: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Codirt03Table:
    """Pure-NumPy representation of a CODIRT03 Multi-Prototype Spherical K-Means INT8 router."""

    classes: list[str]
    parent: str
    hidden_size: int
    prototypes_scaled: Any  # np.ndarray float32 [K, D] (unit-scaled by tau)
    proto_class_ids: Any    # np.ndarray int32 [K]
    proto_bias: Any         # np.ndarray float32 [K]
    class_bias: Any         # np.ndarray float32 [C]
    temperature: float = 1.0
    route_layer: int = 0
    tau: float = 20.0
    sign_seed: int = 0


def _load_codirt03_table(path: str | Path) -> Codirt03Table:
    """Parse a binary CODIRT03 (.codirouter) file into a pure-NumPy `Codirt03Table`."""
    import numpy as np  # type: ignore

    raw = Path(path).read_bytes()
    if len(raw) < 64:
        raise ValueError(f"Truncated CODIRT03 router file (< 64 B): {path}")

    (
        magic,
        version,
        d_dim,
        k_protos_u32,
        c_dim,
        _is_rot,
        sign_seed,
        temperature,
        meta_len,
        route_layer,
        _res_u16,
        k_protos_u16,
        _res_pad,
    ) = struct.unpack("<8sIIIIIQfIIHH12s", raw[:64])

    if magic != b"CODIRT03":
        raise ValueError(f"Expected CODIRT03 magic, got {magic!r} in {path}")
    if version != 1:
        raise ValueError(f"Unsupported CODIRT03 version {version} in {path}")

    k_protos = int(k_protos_u16) if int(k_protos_u16) > 0 else int(k_protos_u32)
    if k_protos <= 0 or d_dim <= 0 or c_dim <= 0:
        raise ValueError(f"Invalid CODIRT03 dimensions D={d_dim}, K={k_protos}, C={c_dim}")

    pos = 64
    meta_end = pos + int(meta_len)
    if meta_end > len(raw):
        raise ValueError(f"Truncated CODIRT03 metadata in {path}")
    meta = json.loads(raw[pos:meta_end].decode("utf-8"))
    pos = meta_end

    n_pq = k_protos * int(d_dim)
    n_sc = k_protos * 4
    n_cid = k_protos * 2
    n_pb = k_protos * 4
    n_cb = int(c_dim) * 4
    need = pos + n_pq + n_sc + n_cid + n_pb + n_cb
    if len(raw) < need:
        raise ValueError(f"Truncated CODIRT03 payload: got {len(raw)} B, need {need} B")

    proto_q = np.frombuffer(raw, dtype=np.int8, count=n_pq, offset=pos).reshape(k_protos, int(d_dim))
    pos += n_pq
    eff_scales = np.frombuffer(raw, dtype="<f4", count=k_protos, offset=pos).copy()
    pos += n_sc
    cls_ids = np.frombuffer(raw, dtype="<u2", count=k_protos, offset=pos).astype(np.int32)
    pos += n_cid
    proto_bias = np.frombuffer(raw, dtype="<f4", count=k_protos, offset=pos).copy()
    pos += n_pb
    class_bias = np.frombuffer(raw, dtype="<f4", count=int(c_dim), offset=pos).copy()

    # In CODIRT03, eff_scales = raw_scales * (tau / sqrt(D)) so dot(x_rms, proto_q) * eff_scales == tau * cos(x, p_q).
    # Pre-multiply by sqrt(D) so dot(unit(x), prototypes_scaled.T) == tau * cos(x, p_q) directly.
    prototypes_scaled = (
        proto_q.astype(np.float32) * (eff_scales * math.sqrt(float(d_dim)))[:, None]
    ).astype(np.float32)

    classes = [str(c) for c in meta.get("classes", [])]
    if len(classes) != int(c_dim):
        raise ValueError(f"CODIRT03 classes length {len(classes)} != header C={c_dim}")

    return Codirt03Table(
        classes=classes,
        parent=str(meta.get("parent", "")),
        hidden_size=int(d_dim),
        prototypes_scaled=prototypes_scaled,
        proto_class_ids=cls_ids,
        proto_bias=proto_bias,
        class_bias=class_bias,
        temperature=float(temperature) if float(temperature) > 0.0 else 1.0,
        route_layer=int(route_layer),
        tau=float(meta.get("tau", 20.0)),
        sign_seed=int(sign_seed),
    )


def _score_codirt03_table(table: Codirt03Table, x: Any) -> Any:
    """Compute CODIRT03 LogSumExp(tau * cos) softmax probabilities for 1D `[D]` or 2D `[N, D]` input."""
    import numpy as np  # type: ignore

    arr = np.asarray(x, dtype=np.float32)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[None, :]
    if arr.shape[1] != table.hidden_size:
        raise ValueError(f"Input dim {arr.shape[1]} != CODIRT03 hidden_size {table.hidden_size}")

    norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8
    u = arr / norms
    p_scores = u @ table.prototypes_scaled.T + table.proto_bias[None, :]

    c_dim = len(table.classes)
    logits = np.full((arr.shape[0], c_dim), -1e9, dtype=np.float32)
    inv_temp = 1.0 / max(float(table.temperature), 1e-6)
    for c in range(c_dim):
        mask = table.proto_class_ids == c
        if np.any(mask):
            sub = p_scores[:, mask]
            mx = np.max(sub, axis=1)
            lse = mx + np.log(np.sum(np.exp(sub - mx[:, None]), axis=1))
            logits[:, c] = (lse + table.class_bias[c]) * inv_temp

    mx_l = np.max(logits, axis=1, keepdims=True)
    ex = np.exp(logits - mx_l)
    probs = (ex / np.maximum(np.sum(ex, axis=1, keepdims=True), 1e-8)).astype(np.float32)
    return probs[0] if is_1d else probs


class ToolSpecTrie:
    """Lossless deterministic n-gram Trie proposer for XML `<tool_call>` grammar."""

    def __init__(self, max_ctx: int = 8):
        self.max_ctx = max_ctx
        self.next_counts: dict[tuple[int, ...], Counter[int]] = defaultdict(Counter)

    def add_sequence(self, token_ids: list[int], weight: int = 1) -> None:
        n = len(token_ids)
        for i in range(n - 1):
            nxt = token_ids[i + 1]
            max_l = min(self.max_ctx, i + 1)
            for l in range(1, max_l + 1):
                ctx = tuple(token_ids[i + 1 - l : i + 1])
                self.next_counts[ctx][nxt] += weight

    @classmethod
    def from_prefix_and_tools(cls, tok: Any, prefix_text: str, eos_id: int | None = None) -> "ToolSpecTrie":
        trie = cls(max_ctx=8)
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        end_tok = [im_end] if (im_end is not None and im_end >= 0) else ([eos_id] if eos_id is not None else [])

        base_patterns = [
            "<tool_call>\n<function=",
            ">\n</function>\n</tool_call>",
            "\n</function>\n</tool_call>",
            "</parameter>\n</function>\n</tool_call>",
            "</parameter>\n<parameter=",
            ">\n<parameter=",
        ]
        for pat in base_patterns:
            ids = tok.encode(pat, add_special_tokens=False)
            if pat.endswith("</tool_call>"):
                ids = ids + end_tok
            trie.add_sequence(ids, weight=50)

        fn_names = set(re.findall(r'"name"\s*:\s*"([a-zA-Z0-9_.-]+)"', prefix_text))
        fn_names.update(re.findall(r"<function=([a-zA-Z0-9_.-]+)>", prefix_text))
        param_names = set(re.findall(r'"([a-zA-Z0-9_]+)"\s*:\s*\{\s*"type"', prefix_text))
        param_names.update(re.findall(r"<parameter=([a-zA-Z0-9_]+)>", prefix_text))

        for fn in sorted(fn_names):
            seq0 = tok.encode(
                f"<tool_call>\n<function={fn}>\n</function>\n</tool_call>",
                add_special_tokens=False,
            ) + end_tok
            trie.add_sequence(seq0, weight=5)
            seq1 = tok.encode(f"<tool_call>\n<function={fn}>\n<parameter=", add_special_tokens=False)
            trie.add_sequence(seq1, weight=5)

        for prm in sorted(param_names):
            seqp = tok.encode(f"<parameter={prm}>", add_special_tokens=False)
            trie.add_sequence(seqp, weight=5)
            seqp2 = tok.encode("</parameter>\n</function>\n</tool_call>", add_special_tokens=False) + end_tok
            trie.add_sequence(seqp2, weight=10)

        return trie

    @classmethod
    def from_json_spec(
        cls,
        tok: Any,
        spec: dict[str, Any] | str,
        eos_id: int | None = None,
    ) -> "ToolSpecTrie":
        data = json.loads(spec) if isinstance(spec, str) else dict(spec)
        trie = cls(max_ctx=int(data.get("max_ctx", 8)))
        if str(data.get("pack_mode") or "").strip().lower() == "knowledge" or (
            not data.get("tools") and not data.get("sequences")
        ):
            return trie
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        end_tok = [im_end] if (im_end is not None and im_end >= 0) else ([eos_id] if eos_id is not None else [])

        base_patterns = [
            "<tool_call>\n<function=",
            ">\n</function>\n</tool_call>",
            "\n</function>\n</tool_call>",
            "</parameter>\n</function>\n</tool_call>",
            "</parameter>\n<parameter=",
            ">\n<parameter=",
        ]
        for pat in base_patterns:
            ids = tok.encode(pat, add_special_tokens=False)
            if pat.endswith("</tool_call>"):
                ids = ids + end_tok
            trie.add_sequence(ids, weight=50)

        for seq in data.get("sequences") or []:
            toks = seq.get("tokens")
            if isinstance(toks, list) and len(toks) >= 2:
                trie.add_sequence([int(t) for t in toks], weight=max(1, int(seq.get("weight", 1))))

        for tool in data.get("tools") or []:
            if not isinstance(tool, dict):
                continue
            fn = str(tool.get("name") or "").strip()
            raw_params = tool.get("parameters") if "parameters" in tool else tool.get("params", [])
            params = [str(p).strip() for p in (raw_params or []) if str(p).strip()]
            if fn:
                if not params:
                    seq0 = tok.encode(
                        f"<tool_call>\n<function={fn}>\n</function>\n</tool_call>",
                        add_special_tokens=False,
                    ) + end_tok
                    trie.add_sequence(seq0, weight=10)
                else:
                    seq1 = tok.encode(
                        f"<tool_call>\n<function={fn}>\n<parameter={params[0]}>",
                        add_special_tokens=False,
                    )
                    trie.add_sequence(seq1, weight=10)
                    for idx_p, p_name in enumerate(params):
                        seqp = tok.encode(f"<parameter={p_name}>", add_special_tokens=False)
                        trie.add_sequence(seqp, weight=5)
                        if idx_p + 1 < len(params):
                            seq_next = tok.encode(
                                f"</parameter>\n<parameter={params[idx_p + 1]}>",
                                add_special_tokens=False,
                            )
                            trie.add_sequence(seq_next, weight=6)
                    seq_close = tok.encode(
                        "</parameter>\n</function>\n</tool_call>",
                        add_special_tokens=False,
                    ) + end_tok
                    trie.add_sequence(seq_close, weight=10)
                    if "missing" in params and "question" in params:
                        seq_cl1 = tok.encode(
                            f"<tool_call>\n<function={fn}>\n<parameter=missing>",
                            add_special_tokens=False,
                        )
                        trie.add_sequence(seq_cl1, weight=15)
                        seq_cl2 = tok.encode(
                            "</parameter>\n<parameter=question>",
                            add_special_tokens=False,
                        )
                        trie.add_sequence(seq_cl2, weight=15)

        for tmpl in data.get("clarification_templates") or []:
            if isinstance(tmpl, str) and tmpl.strip():
                t_ids = tok.encode(tmpl, add_special_tokens=False)
                if tmpl.rstrip().endswith("</tool_call>"):
                    t_ids = t_ids + end_tok
                if len(t_ids) >= 2:
                    trie.add_sequence(t_ids, weight=12)

        return trie

    @classmethod
    def merge_tries(
        cls,
        tries: list["ToolSpecTrie"],
        weights: list[float] | None = None,
    ) -> "ToolSpecTrie":
        if not tries:
            return cls(max_ctx=8)
        max_ctx = max(t.max_ctx for t in tries)
        merged = cls(max_ctx=max_ctx)
        wts = weights if (weights and len(weights) == len(tries)) else [1.0] * len(tries)
        for tr, w in zip(tries, wts):
            scale = max(1, int(round(max(0.05, float(w)) * 100)))
            for ctx, cnt in tr.next_counts.items():
                dst = merged.next_counts[ctx]
                for tid, val in cnt.items():
                    dst[tid] += val * scale
        return merged

    def propose(self, history: list[int], max_draft: int = 6, min_conf: float = 0.65) -> list[int]:
        if not history or max_draft <= 0:
            return []
        sim = list(history)
        draft: list[int] = []
        for _ in range(max_draft):
            picked = None
            max_l = min(self.max_ctx, len(sim))
            for l in range(max_l, 0, -1):
                ctx = tuple(sim[-l:])
                cnt = self.next_counts.get(ctx)
                if not cnt:
                    continue
                top_tok, top_w = cnt.most_common(1)[0]
                tot_w = sum(cnt.values())
                if (l >= 2 and top_w / tot_w >= min_conf) or (l == 1 and top_w / tot_w >= 0.85):
                    picked = top_tok
                    break
            if picked is None:
                break
            draft.append(picked)
            sim.append(picked)
        return draft


class _TokenizerAdapter:
    """Uniform tokenizer wrapper supporting HuggingFace `transformers` and `tokenizers`."""

    def __init__(self, backend_tok: Any, kind: str):
        self._tok = backend_tok
        self._kind = kind  # "transformers" | "tokenizers" | "mock"
        self.eos_ids: set[int] = set()
        if kind == "transformers":
            im_end = self.convert_tokens_to_ids("<|im_end|>")
            if im_end is not None and im_end >= 0:
                self.eos_ids.add(im_end)
            eos = getattr(backend_tok, "eos_token_id", None)
            if eos is not None and eos >= 0:
                self.eos_ids.add(int(eos))
        elif kind == "tokenizers":
            for special in ("<|im_end|>", "<|endoftext|>", "</s>"):
                tid = self.convert_tokens_to_ids(special)
                if tid is not None and tid >= 0:
                    self.eos_ids.add(tid)
        else:
            self.eos_ids.add(151645)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if self._kind == "transformers":
            return list(self._tok.encode(text, add_special_tokens=add_special_tokens))
        if self._kind == "tokenizers":
            return list(self._tok.encode(text, add_special_tokens=add_special_tokens).ids)
        # Mock byte-level fallback
        return [ord(c) % 32000 for c in text] or [1]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        if self._kind == "transformers":
            return str(self._tok.decode(token_ids, skip_special_tokens=skip_special_tokens))
        if self._kind == "tokenizers":
            return str(self._tok.decode(token_ids, skip_special_tokens=skip_special_tokens))
        return self._tok.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def convert_tokens_to_ids(self, token: str) -> int | None:
        if self._kind == "transformers":
            tid = self._tok.convert_tokens_to_ids(token)
            return int(tid) if isinstance(tid, int) and tid >= 0 else None
        if self._kind == "tokenizers":
            tid = self._tok.token_to_id(token)
            return int(tid) if tid is not None and tid >= 0 else None
        if token == "<|im_end|>":
            return 151645
        return None


def _load_tokenizer(tokenizer_spec: str | Path | None, model_path: Path | None) -> _TokenizerAdapter:
    candidates: list[Path] = []
    if tokenizer_spec:
        p = Path(str(tokenizer_spec))
        if p.exists():
            candidates.append(p)
    if model_path is not None:
        candidates.append(model_path.parent)
        candidates.append(model_path.parent / "adaptador")

    # 1. Try transformers.AutoTokenizer
    try:
        from transformers import AutoTokenizer  # type: ignore

        src = str(tokenizer_spec) if tokenizer_spec else (str(candidates[0]) if candidates else "Qwen/Qwen3.5-4B")
        tok = AutoTokenizer.from_pretrained(src)
        return _TokenizerAdapter(tok, "transformers")
    except Exception:
        pass

    # 2. Try tokenizers.Tokenizer from tokenizer.json
    try:
        from tokenizers import Tokenizer  # type: ignore

        for cand in candidates:
            tj = cand if cand.is_file() and cand.name.endswith(".json") else cand / "tokenizer.json"
            if tj.is_file():
                return _TokenizerAdapter(Tokenizer.from_file(str(tj)), "tokenizers")
    except Exception:
        pass

    raise RuntimeError(
        f"No se pudo cargar el tokenizer ({tokenizer_spec!r}). "
        "Instalá `transformers` o `tokenizers`, o pasá un directorio con `tokenizer.json`."
    )


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def discover_backend_libraries(backend: str = "auto", search_root: Path | None = None) -> list[tuple[str, Path]]:
    """Return ordered list of `(backend_name, lib_path)` candidates that exist on disk."""
    env_lib = os.environ.get("CODI_LIB_PATH")
    if env_lib:
        p = Path(env_lib)
        if p.is_file():
            return [(backend if backend != "auto" else "custom", p)]

    root = search_root or _repo_root()
    table: dict[str, list[Path]] = {
        "cuda": [
            root / "build" / "libcodi.so",
            root / "build" / "libcodi_cuda.so",
        ],
        "vulkan": [
            root / "build-vulkan" / "libcodi_vulkan.so",
            root / "build" / "libcodi_vulkan.so",
        ],
        "metal": [
            root / "build-metal" / "libcodi_metal.dylib",
            root / "build" / "libcodi_metal.dylib",
        ],
        "cpu": [
            root / "build-cpu" / "libcodi_cpu.so",
            root / "build" / "libcodi_cpu.so",
        ],
        "cpu-avx2": [
            root / "build-cpu" / "libcodi_cpu_avx2.so",
            root / "build" / "libcodi_cpu_avx2.so",
        ],
        "cpu-scalar": [
            root / "build-cpu" / "libcodi_cpu_scalar.so",
            root / "build" / "libcodi_cpu_scalar.so",
        ],
    }

    if backend == "auto":
        order = ["metal", "cpu"] if platform.system() == "Darwin" else ["cuda", "vulkan", "cpu", "cpu-avx2", "cpu-scalar"]
    else:
        b = backend.lower().strip()
        if b not in table:
            raise ValueError(f"Backend desconocido: {backend!r}. Opciones: auto, {', '.join(table)}")
        order = [b]

    found: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for name in order:
        for path in table[name]:
            resolved = path.resolve()
            if resolved.is_file() and resolved not in seen:
                seen.add(resolved)
                found.append((name, resolved))
    return found


@dataclass
class _MockSlotState:
    tokens: list[int]
    cursor: int = 0


class _MockTokenizer:
    """Lightweight deterministic word/piece tokenizer for --mock mode."""

    EOS_ID = 151645

    def __init__(self) -> None:
        self._id_to_piece: dict[int, str] = {}
        self._piece_to_id: dict[str, int] = {}
        self._next_id = 100

    def intern(self, piece: str) -> int:
        tid = self._piece_to_id.get(piece)
        if tid is None:
            tid = self._next_id
            self._next_id += 1
            self._piece_to_id[piece] = tid
            self._id_to_piece[tid] = piece
        return tid

    def tokenize_chunks(self, text: str) -> list[int]:
        parts = re.findall(r"<[^>]+>|\s+|[^\s<]+", text)
        return [self.intern(p) for p in parts] + [self.EOS_ID]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        out: list[str] = []
        for tid in token_ids:
            if tid == self.EOS_ID:
                if not skip_special_tokens:
                    out.append("<|im_end|>")
                continue
            out.append(self._id_to_piece.get(tid, ""))
        return "".join(out)


def get_host_ram_info() -> dict[str, int]:
    """Read host RAM stats (MiB) from /proc/meminfo on Linux; returns 0s on other OS."""
    total_kb = 0
    avail_kb = 0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
                if total_kb and avail_kb:
                    break
    except Exception:
        pass
    return {
        "ram_total_mb": total_kb // 1024,
        "ram_available_mb": avail_kb // 1024,
    }


class CodiRuntime:
    """High-level runtime managing native CODI library, tokenizer, prefix snapshot and slots."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        tokenizer: str | Path | None = None,
        backend: str = "auto",
        device_index: int = 0,
        threads: int = 16,
        max_slots: int = 8,
        max_context: int = 4096,
        vram_reserve_mb: int = 1536,
        enable_trie: bool = True,
        mtp_path: str | Path | None = None,
        codi_k_override: int | None = None,
        toolpacks: list[str | Path] | None = None,
        mock: bool = False,
        lib_path: str | Path | None = None,
    ):
        self.mock = bool(mock)
        self.model_path = Path(model_path) if model_path else None
        self.mtp_path = Path(mtp_path) if mtp_path else None
        self.codi_k_override = int(codi_k_override) if codi_k_override is not None else None
        self.model_name = self.model_path.stem if self.model_path else "codi-mock-v10-es"
        self.device_index = int(device_index)
        self.threads = int(threads)
        self._requested_max_slots = max(1, int(max_slots))
        self._requested_max_context = max(512, min(32768, int(max_context)))
        self._requested_vram_reserve_mb = max(128, min(8192, int(vram_reserve_mb)))

        self._lib: ctypes.CDLL | None = None
        self._handle: int | None = None
        self.lib_path: Path | None = None
        self.backend_name: str = "mock" if self.mock else backend
        self.supports_level2: bool = False
        self.has_verify_tokens: bool = False
        self.has_mtp: bool = False
        self.has_toolpacks: bool = False
        self.max_slots: int = 1
        self.prefix_text: str = ""
        self.trie: ToolSpecTrie | None = None
        self.info = CodiModelInfo()
        self._active_vocab: set[int] | None = None

        # Tool Tree hot-plug state
        self._tp_lock = threading.RLock()
        self._pack_tries: dict[int, ToolSpecTrie] = {}
        self._merged_trie_cache: dict[tuple[tuple[int, int], ...], ToolSpecTrie] = {}
        self._pack_names: dict[int, str] = {}
        self._k0_router: Codirt03Table | None = None
        self._main_router_table: Codirt03Table | None = None
        self._epistemic_detector: EpistemicDetector | None = None

        # Telemetry callbacks (zero-overhead when empty)
        self._cb_lock = threading.Lock()
        self._telemetry_callbacks: list[Callable[[StepTelemetryEvent], None]] = []
        self._native_telemetry_cb: Any = None
        self._has_copy_last_logits: bool = False

        # Mock internals
        self._mock_tok = _MockTokenizer()
        self._mock_slots: dict[int, _MockSlotState] = {}
        self._mock_last_prompt: dict[int, str] = {}
        self._mock_packs: dict[int, ToolpackInfo] = {}
        self._mock_next_pack_id: int = 1
        self._mock_slot_packs: dict[int, list[RoutedPack]] = {}
        self._mock_slot_route_meta: dict[int, tuple[float, float]] = {}
        self._mock_router_config = RouterConfig()
        self._mock_hibernated: bool = False
        self._mock_snapshots: dict[int, dict[str, Any]] = {}
        self._mock_next_snap_id: int = 1

        if self.mock:
            self._init_mock()
            for tp_path in toolpacks or []:
                self.load_toolpack(tp_path)
            return

        if not self.model_path or not self.model_path.is_file():
            raise FileNotFoundError(f"Modelo .bacodi no encontrado: {model_path!r}")

        ram_info = get_host_ram_info()
        if ram_info["ram_total_mb"] > 0 and ram_info["ram_available_mb"] < 1024:
            raise MemoryError(
                f"Host RAM demasiado baja ({ram_info['ram_available_mb']} MiB disponibles, "
                f"mínimo 1024 MiB) para abrir {self.model_path}"
            )

        self._load_native(backend=backend, lib_path=Path(lib_path) if lib_path else None)
        self._load_active_vocab()
        self._load_prefix_text()
        self.tokenizer = _load_tokenizer(tokenizer, self.model_path)
        self.eos_ids = set(self.tokenizer.eos_ids)

        if enable_trie and self.prefix_text:
            self.trie = ToolSpecTrie.from_prefix_and_tools(
                self.tokenizer,
                self.prefix_text,
                eos_id=next(iter(self.eos_ids), None),
            )

        for tp_path in toolpacks or []:
            self.load_toolpack(tp_path)

    def _init_mock(self) -> None:
        self.backend_name = "mock-cuda-l2"
        self.supports_level2 = True
        self.has_verify_tokens = False
        self.has_toolpacks = True
        self.max_slots = self._requested_max_slots
        self.tokenizer = _TokenizerAdapter(self._mock_tok, "mock")
        self.eos_ids = {self._mock_tok.EOS_ID}
        self.info.hidden_size = 2560
        self.info.intermediate_size = 9216
        self.info.num_layers = 32
        self.info.active_vocab_size = 151936
        self.info.full_vocab_size = 248320
        self.info.codi_k = 6
        self.info.has_prefix_snapshot = 1
        self.info.prefix_num_tokens = 1480
        self.info.vram_weights_bytes = 2_260_000_000
        self.info.vram_state_bytes = 42_000_000 * self.max_slots

    def _load_native(self, backend: str, lib_path: Path | None) -> None:
        if lib_path is not None:
            candidates = [(backend if backend != "auto" else "custom", lib_path)]
        else:
            candidates = discover_backend_libraries(backend)
            if not candidates:
                raise FileNotFoundError(
                    f"No se encontró ninguna librería nativa compilada para backend={backend!r} "
                    f"en build/, build-cpu/, build-vulkan/ o build-metal/."
                )

        errors: list[str] = []
        old_ctx_env = os.environ.get("CODI_MAX_CONTEXT")
        old_res_env = os.environ.get("CODI_VRAM_RESERVE_MB")
        os.environ["CODI_MAX_CONTEXT"] = str(self._requested_max_context)
        os.environ["CODI_VRAM_RESERVE_MB"] = str(self._requested_vram_reserve_mb)
        try:
            for bname, path in candidates:
                try:
                    lib = ctypes.CDLL(str(path))
                    self._bind_signatures(lib)
                    err_buf = ctypes.create_string_buffer(512)
                    dev = -1 if bname == "vulkan" and self.device_index == 0 else self.device_index
                    handle = lib.codi_engine_open(
                        str(self.model_path).encode("utf-8"),
                        ctypes.c_int32(dev),
                        err_buf,
                        ctypes.c_size_t(len(err_buf)),
                    )
                    if not handle:
                        msg = err_buf.value.decode("utf-8", errors="replace")
                        errors.append(f"{bname} ({path.name}): {msg}")
                        continue

                    self._lib = lib
                    self._handle = handle
                    self.lib_path = path
                    self.backend_name = bname
                    break
                except Exception as exc:
                    errors.append(f"{bname} ({path.name}): {exc}")
        finally:
            if old_ctx_env is None:
                os.environ.pop("CODI_MAX_CONTEXT", None)
            else:
                os.environ["CODI_MAX_CONTEXT"] = old_ctx_env
            if old_res_env is None:
                os.environ.pop("CODI_VRAM_RESERVE_MB", None)
            else:
                os.environ["CODI_VRAM_RESERVE_MB"] = old_res_env

        if not self._handle or not self._lib:
            raise RuntimeError("Falló la apertura del motor nativo:\n  - " + "\n  - ".join(errors))

        if self.threads > 0 and hasattr(self._lib, "codi_cpu_set_threads"):
            fn = self._lib.codi_cpu_set_threads
            fn.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            fn.restype = ctypes.c_int
            fn(self._handle, ctypes.c_int32(self.threads))

        self.has_verify_tokens = hasattr(self._lib, "codi_engine_verify_tokens")
        self._has_copy_last_logits = hasattr(self._lib, "codi_engine_copy_last_logits")
        self._has_gpu_logit_entropy = hasattr(self._lib, "codi_engine_get_last_logit_entropy")
        self.has_toolpacks = (
            hasattr(self._lib, "codi_engine_load_toolpack")
            and hasattr(self._lib, "codi_engine_unload_toolpack")
            and hasattr(self._lib, "codi_engine_list_toolpacks")
            and hasattr(self._lib, "codi_engine_step_codi_batch")
            and hasattr(self._lib, "codi_engine_route_slot")
            and hasattr(self._lib, "codi_engine_set_slot_toolpacks")
        )
        self._maybe_attach_native_telemetry_hook()

        # Detect Continuous Batching Level 2
        if (
            hasattr(self._lib, "codi_engine_set_max_slots")
            and hasattr(self._lib, "codi_engine_decode_batch")
            and hasattr(self._lib, "codi_engine_run_codi_batch")
            and hasattr(self._lib, "codi_engine_prefill_slot")
            and hasattr(self._lib, "codi_engine_reset_slot")
        ):
            rc = self._lib.codi_engine_set_max_slots(self._handle, ctypes.c_uint32(self._requested_max_slots))
            if rc == 0:
                self.supports_level2 = True
                if hasattr(self._lib, "codi_engine_get_max_slots"):
                    self.max_slots = max(1, int(self._lib.codi_engine_get_max_slots(self._handle)))
                else:
                    self.max_slots = self._requested_max_slots
            else:
                self.supports_level2 = False
                self.max_slots = 1
        else:
            self.supports_level2 = False
            self.max_slots = 1

        self._lib.codi_engine_get_info(self._handle, ctypes.byref(self.info))
        self._maybe_load_mtp()

    def _maybe_load_mtp(self) -> None:
        if not self._lib or not self._handle or not hasattr(self._lib, "codi_engine_load_mtp"):
            self.has_mtp = False
            return
        # Solo cargar MTP si se pasó explícitamente mtp_path (opt-in)
        cand: Path | None = self.mtp_path
        if cand is None or not cand.is_file():
            self.has_mtp = False
            return
        err_buf = ctypes.create_string_buffer(512)
        rc = self._lib.codi_engine_load_mtp(
            self._handle,
            str(cand).encode("utf-8"),
            err_buf,
            ctypes.c_size_t(len(err_buf)),
        )
        if rc == 0 and hasattr(self._lib, "codi_engine_has_mtp"):
            self.has_mtp = bool(self._lib.codi_engine_has_mtp(self._handle))
            self.mtp_path = cand
        else:
            self.has_mtp = False

    @staticmethod
    def _bind_signatures(L: ctypes.CDLL) -> None:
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

        if hasattr(L, "codi_engine_verify_tokens"):
            L.codi_engine_verify_tokens.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_size_t),
            ]
            L.codi_engine_verify_tokens.restype = ctypes.c_int

        if hasattr(L, "codi_engine_set_max_slots"):
            L.codi_engine_set_max_slots.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            L.codi_engine_set_max_slots.restype = ctypes.c_int

        if hasattr(L, "codi_engine_get_max_slots"):
            L.codi_engine_get_max_slots.argtypes = [ctypes.c_void_p]
            L.codi_engine_get_max_slots.restype = ctypes.c_uint32

        if hasattr(L, "codi_engine_set_max_context"):
            L.codi_engine_set_max_context.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            L.codi_engine_set_max_context.restype = ctypes.c_int

        if hasattr(L, "codi_engine_get_max_context"):
            L.codi_engine_get_max_context.argtypes = [ctypes.c_void_p]
            L.codi_engine_get_max_context.restype = ctypes.c_uint32

        if hasattr(L, "codi_engine_get_vram_info"):
            L.codi_engine_get_vram_info.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
            ]
            L.codi_engine_get_vram_info.restype = ctypes.c_int

        if hasattr(L, "codi_engine_hibernate"):
            L.codi_engine_hibernate.argtypes = [ctypes.c_void_p]
            L.codi_engine_hibernate.restype = None

        if hasattr(L, "codi_engine_wake"):
            L.codi_engine_wake.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
            L.codi_engine_wake.restype = ctypes.c_int

        if hasattr(L, "codi_engine_is_hibernated"):
            L.codi_engine_is_hibernated.argtypes = [ctypes.c_void_p]
            L.codi_engine_is_hibernated.restype = ctypes.c_int

        if hasattr(L, "codi_engine_save_slot_state"):
            L.codi_engine_save_slot_state.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint64),
            ]
            L.codi_engine_save_slot_state.restype = ctypes.c_int

        if hasattr(L, "codi_engine_restore_slot_state"):
            L.codi_engine_restore_slot_state.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint64,
            ]
            L.codi_engine_restore_slot_state.restype = ctypes.c_int

        if hasattr(L, "codi_engine_drop_slot_state"):
            L.codi_engine_drop_slot_state.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
            L.codi_engine_drop_slot_state.restype = ctypes.c_int

        if hasattr(L, "codi_engine_clear_slot_states"):
            L.codi_engine_clear_slot_states.argtypes = [ctypes.c_void_p]
            L.codi_engine_clear_slot_states.restype = None

        if hasattr(L, "codi_engine_reset_slot"):
            L.codi_engine_reset_slot.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int]
            L.codi_engine_reset_slot.restype = ctypes.c_int

        if hasattr(L, "codi_engine_prefill_slot"):
            L.codi_engine_prefill_slot.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_size_t,
            ]
            L.codi_engine_prefill_slot.restype = ctypes.c_int

        if hasattr(L, "codi_engine_run_codi_batch"):
            L.codi_engine_run_codi_batch.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_size_t,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            L.codi_engine_run_codi_batch.restype = ctypes.c_int

        if hasattr(L, "codi_engine_copy_last_logits"):
            L.codi_engine_copy_last_logits.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
            ]
            L.codi_engine_copy_last_logits.restype = ctypes.c_size_t

        if hasattr(L, "codi_engine_get_last_logit_entropy"):
            L.codi_engine_get_last_logit_entropy.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_int),
            ]
            L.codi_engine_get_last_logit_entropy.restype = ctypes.c_int

        if hasattr(L, "codi_engine_decode_batch"):
            L.codi_engine_decode_batch.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            L.codi_engine_decode_batch.restype = ctypes.c_int

        if hasattr(L, "codi_engine_load_mtp"):
            L.codi_engine_load_mtp.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_size_t,
            ]
            L.codi_engine_load_mtp.restype = ctypes.c_int

        if hasattr(L, "codi_engine_has_mtp"):
            L.codi_engine_has_mtp.argtypes = [ctypes.c_void_p]
            L.codi_engine_has_mtp.restype = ctypes.c_int

        if hasattr(L, "codi_engine_mtp_draft"):
            L.codi_engine_mtp_draft.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            L.codi_engine_mtp_draft.restype = ctypes.c_int

        # Tool Tree Jerárquico — Hot-Plug .toolpack (CODITP01) + Router post-CODI
        if hasattr(L, "codi_engine_load_toolpack"):
            L.codi_engine_load_toolpack.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_char_p,
                ctypes.c_size_t,
            ]
            L.codi_engine_load_toolpack.restype = ctypes.c_int

        if hasattr(L, "codi_engine_unload_toolpack"):
            L.codi_engine_unload_toolpack.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
            ]
            L.codi_engine_unload_toolpack.restype = ctypes.c_int

        if hasattr(L, "codi_engine_list_toolpacks"):
            L.codi_engine_list_toolpacks.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(CodiToolpackInfoC),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            L.codi_engine_list_toolpacks.restype = ctypes.c_int

        if hasattr(L, "codi_engine_step_codi_batch"):
            L.codi_engine_step_codi_batch.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_size_t,
                ctypes.c_uint32,
            ]
            L.codi_engine_step_codi_batch.restype = ctypes.c_int

        if hasattr(L, "codi_engine_route_slot"):
            L.codi_engine_route_slot.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            L.codi_engine_route_slot.restype = ctypes.c_int

        if hasattr(L, "codi_engine_get_slot_route_confidence"):
            L.codi_engine_get_slot_route_confidence.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
            ]
            L.codi_engine_get_slot_route_confidence.restype = ctypes.c_int

        if hasattr(L, "codi_engine_set_slot_toolpacks"):
            L.codi_engine_set_slot_toolpacks.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
            ]
            L.codi_engine_set_slot_toolpacks.restype = ctypes.c_int

        if hasattr(L, "codi_engine_set_router_config"):
            L.codi_engine_set_router_config.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(CodiRouterConfigC),
            ]
            L.codi_engine_set_router_config.restype = ctypes.c_int

        if hasattr(L, "codi_engine_get_router_config"):
            L.codi_engine_get_router_config.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(CodiRouterConfigC),
            ]
            L.codi_engine_get_router_config.restype = ctypes.c_int

        if hasattr(L, "codi_engine_get_toolpack_trie_json"):
            L.codi_engine_get_toolpack_trie_json.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_char_p,
                ctypes.c_size_t,
            ]
            L.codi_engine_get_toolpack_trie_json.restype = ctypes.c_size_t

        if hasattr(L, "codi_engine_load_router"):
            L.codi_engine_load_router.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_size_t,
            ]
            L.codi_engine_load_router.restype = ctypes.c_int

        if hasattr(L, "codi_engine_copy_slot_x_res"):
            L.codi_engine_copy_slot_x_res.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
            ]
            L.codi_engine_copy_slot_x_res.restype = ctypes.c_size_t

        if hasattr(L, "codi_engine_copy_slot_x_res_layer"):
            L.codi_engine_copy_slot_x_res_layer.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
            ]
            L.codi_engine_copy_slot_x_res_layer.restype = ctypes.c_size_t

        if hasattr(L, "codi_engine_step_codi_mid_route"):
            L.codi_engine_step_codi_mid_route.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            L.codi_engine_step_codi_mid_route.restype = ctypes.c_int

    def _load_active_vocab(self) -> None:
        self._act_to_orig = None
        if self.mock or not self.model_path or not self.model_path.is_file():
            self._active_vocab = None
            return
        try:
            import numpy as np
            from codi_dev.format_io import BacodiFile  # type: ignore

            with BacodiFile(self.model_path, verify_sha256=False) as bf:
                if bf.vocab is not None and getattr(bf.vocab, "act_to_orig", None) is not None:
                    arr = np.asarray(bf.vocab.act_to_orig, dtype=np.int32)
                    self._act_to_orig = arr
                    self._active_vocab = set(int(x) for x in arr.tolist())
                    return
        except Exception:
            pass
        self._active_vocab = None

    @property
    def active_vocab(self) -> set[int] | None:
        return self._active_vocab

    @property
    def act_to_orig(self) -> Any:
        return getattr(self, "_act_to_orig", None)

    def _load_prefix_text(self) -> None:
        if not self.model_path:
            return
        cand = Path(str(self.model_path) + ".prefix.txt")
        if cand.is_file():
            self.prefix_text = cand.read_text(encoding="utf-8")

    def close(self) -> None:
        if self._handle and self._lib:
            self._lib.codi_engine_close(self._handle)
            self._handle = None

    def __enter__(self) -> "CodiRuntime":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def get_max_context(self) -> int:
        if self.mock or not self._lib or not self._handle:
            return int(self._requested_max_context)
        if hasattr(self._lib, "codi_engine_get_max_context"):
            return int(self._lib.codi_engine_get_max_context(self._handle))
        return int(self._requested_max_context)

    def set_max_context(self, max_context: int) -> int:
        val = max(512, min(32768, int(max_context)))
        self._requested_max_context = val
        if self.mock or not self._lib or not self._handle:
            return val
        if hasattr(self._lib, "codi_engine_set_max_context"):
            rc = self._lib.codi_engine_set_max_context(self._handle, ctypes.c_uint32(val))
            if rc != 0:
                raise RuntimeError(f"codi_engine_set_max_context({val}) failed")
            self._lib.codi_engine_get_info(self._handle, ctypes.byref(self.info))
            return self.get_max_context()
        return val

    def get_vram_info(self) -> tuple[int, int]:
        if self.mock or not self._lib or not self._handle:
            return (0, 0)
        if not hasattr(self._lib, "codi_engine_get_vram_info"):
            return (0, 0)
        free_b = ctypes.c_uint64(0)
        total_b = ctypes.c_uint64(0)
        rc = self._lib.codi_engine_get_vram_info(self._handle, ctypes.byref(free_b), ctypes.byref(total_b))
        if rc != 0:
            return (0, 0)
        return (int(free_b.value), int(total_b.value))

    def is_hibernated(self) -> bool:
        if self.mock:
            return bool(self._mock_hibernated)
        if not self._lib or not self._handle or not hasattr(self._lib, "codi_engine_is_hibernated"):
            return False
        return bool(self._lib.codi_engine_is_hibernated(self._handle))

    def hibernate(self) -> bool:
        if self.mock:
            self._mock_hibernated = True
            return True
        if not self._lib or not self._handle or not hasattr(self._lib, "codi_engine_hibernate"):
            return False
        self._lib.codi_engine_hibernate(self._handle)
        return self.is_hibernated()

    def wake(self) -> bool:
        if self.mock:
            self._mock_hibernated = False
            return True
        if not self._lib or not self._handle or not hasattr(self._lib, "codi_engine_wake"):
            return False
        err_buf = ctypes.create_string_buffer(512)
        rc = self._lib.codi_engine_wake(self._handle, err_buf, ctypes.c_size_t(len(err_buf)))
        if rc != 0:
            msg = err_buf.value.decode("utf-8", errors="replace")
            raise RuntimeError(f"codi_engine_wake failed: {msg}")
        if hasattr(self._lib, "codi_engine_get_max_slots"):
            self.max_slots = max(1, int(self._lib.codi_engine_get_max_slots(self._handle)))
        self._lib.codi_engine_get_info(self._handle, ctypes.byref(self.info))
        return True

    def save_slot_state(self, slot_id: int = 0) -> int | None:
        if self.mock:
            sid = self._mock_next_snap_id
            self._mock_next_snap_id += 1
            st = self._mock_slots.get(int(slot_id))
            self._mock_snapshots[sid] = {
                "prompt": self._mock_last_prompt.get(int(slot_id), ""),
                "slot_copy": (list(st.tokens), int(st.cursor)) if st is not None else None,
            }
            if len(self._mock_snapshots) > 8:
                oldest = next(iter(self._mock_snapshots))
                self._mock_snapshots.pop(oldest, None)
            return sid
        if not self._lib or not self._handle or not hasattr(self._lib, "codi_engine_save_slot_state"):
            return None
        out_id = ctypes.c_uint64(0)
        rc = self._lib.codi_engine_save_slot_state(
            self._handle, ctypes.c_uint32(int(slot_id)), ctypes.byref(out_id)
        )
        return int(out_id.value) if (rc == 0 and int(out_id.value) > 0) else None

    def restore_slot_state(self, slot_id: int, state_id: int) -> bool:
        if int(state_id) <= 0:
            return False
        if self.mock:
            snap = self._mock_snapshots.get(int(state_id))
            if snap is None:
                return False
            self._mock_last_prompt[int(slot_id)] = str(snap.get("prompt") or "")
            sc = snap.get("slot_copy")
            if sc is not None:
                self._mock_slots[int(slot_id)] = _MockSlotState(tokens=list(sc[0]), cursor=int(sc[1]))
            self._mock_slot_packs[int(slot_id)] = []
            return True
        if not self._lib or not self._handle or not hasattr(self._lib, "codi_engine_restore_slot_state"):
            return False
        rc = self._lib.codi_engine_restore_slot_state(
            self._handle, ctypes.c_uint32(int(slot_id)), ctypes.c_uint64(int(state_id))
        )
        return rc == 0

    def drop_slot_state(self, state_id: int) -> bool:
        if int(state_id) <= 0:
            return False
        if self.mock:
            return self._mock_snapshots.pop(int(state_id), None) is not None
        if not self._lib or not self._handle or not hasattr(self._lib, "codi_engine_drop_slot_state"):
            return False
        return self._lib.codi_engine_drop_slot_state(self._handle, ctypes.c_uint64(int(state_id))) == 0

    def clear_slot_states(self) -> None:
        if self.mock:
            self._mock_snapshots.clear()
            return
        if self._lib and self._handle and hasattr(self._lib, "codi_engine_clear_slot_states"):
            self._lib.codi_engine_clear_slot_states(self._handle)

    def get_system_memory_info(self) -> dict[str, int]:
        free_b, total_b = self.get_vram_info()
        ram = get_host_ram_info()
        vram_free_mb = free_b // (1024 * 1024)
        vram_total_mb = total_b // (1024 * 1024)
        vram_used_mb = max(0, vram_total_mb - vram_free_mb) if vram_total_mb > 0 else 0
        return {
            "vram_free_mb": vram_free_mb,
            "vram_total_mb": vram_total_mb,
            "vram_used_mb": vram_used_mb,
            "vram_weights_mb": int(self.info.vram_weights_bytes) // (1024 * 1024),
            "vram_state_mb": int(self.info.vram_state_bytes) // (1024 * 1024),
            "ram_available_mb": ram["ram_available_mb"],
            "ram_total_mb": ram["ram_total_mb"],
        }

    def hardware_info(self) -> dict[str, Any]:
        mem = self.get_system_memory_info()
        return {
            "backend": self.backend_name,
            "library": str(self.lib_path.name) if self.lib_path else ("mock" if self.mock else "unknown"),
            "model": self.model_name,
            "max_slots": self.max_slots,
            "max_context": self.get_max_context(),
            "level2_batching": self.supports_level2,
            "trie_enabled": self.trie is not None,
            "mtp_enabled": self.has_mtp,
            "has_prefix_snapshot": bool(self.info.has_prefix_snapshot),
            "prefix_num_tokens": int(self.info.prefix_num_tokens),
            "codi_k": int(self.info.codi_k),
            "num_layers": int(self.info.num_layers),
            "hidden_size": int(self.info.hidden_size),
            "vram_weights_bytes": int(self.info.vram_weights_bytes),
            "vram_state_bytes": int(self.info.vram_state_bytes),
            "vram_free_mb": mem["vram_free_mb"],
            "vram_total_mb": mem["vram_total_mb"],
            "vram_used_mb": mem["vram_used_mb"],
            "ram_available_mb": mem["ram_available_mb"],
            "ram_total_mb": mem["ram_total_mb"],
            "hibernated": self.is_hibernated(),
            "toolpacks_supported": self.has_toolpacks,
            "loaded_toolpacks": len(self.list_toolpacks()) if self.has_toolpacks else 0,
            "mock": self.mock,
        }

    def format_chat_prompt(
        self,
        messages: list[dict[str, str]],
        *,
        use_prefix_snapshot: bool = True,
    ) -> tuple[str, bool]:
        """Format OpenAI messages into Qwen3.5 / v10-codi-es prompt.

        Returns `(text_to_tokenize, actually_restore_prefix)`.
        """
        has_snap = bool(self.info.has_prefix_snapshot) and use_prefix_snapshot
        non_sys = [m for m in messages if m.get("role") != "system"]
        sys_msgs = [m for m in messages if m.get("role") == "system"]

        # Fast path: single user turn on top of baked prefix snapshot
        # Tool Tree (.toolpack) models are trained on clean ChatML (`<|im_start|>assistant\n`),
        # without `<think>\n\n</think>\n\n`.
        use_empty_think = (int(self.info.codi_k) > 0) and (not self.has_toolpacks) and bool(self.info.has_prefix_snapshot)
        asst_suffix = "<|im_start|>assistant\n<think>\n\n</think>\n\n" if use_empty_think else "<|im_start|>assistant\n"
        if has_snap and not sys_msgs and len(non_sys) == 1 and non_sys[0].get("role") == "user":
            user_text = strip_epistemic_tags(non_sys[0].get("content", "")).strip()
            if self.prefix_text and self.prefix_text.endswith("<|im_start|>user\n"):
                return f"{user_text}<|im_end|>\n{asst_suffix}", True
            if self.prefix_text and self.prefix_text.endswith("<|im_end|>\n"):
                return f"<|im_start|>user\n{user_text}<|im_end|>\n{asst_suffix}", True
            return f"{user_text}<|im_end|>\n{asst_suffix}", True

        # Multi-turn on top of prefix snapshot
        if has_snap and not sys_msgs and non_sys:
            parts: list[str] = []
            starts_in_user = bool(self.prefix_text and self.prefix_text.endswith("<|im_start|>user\n"))
            for idx, m in enumerate(non_sys):
                role = m.get("role", "user")
                content = strip_epistemic_tags(m.get("content", "")).strip()
                if idx == 0 and starts_in_user and role == "user":
                    parts.append(f"{content}<|im_end|>\n")
                else:
                    parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
            parts.append(asst_suffix)
            return "".join(parts), True

        # Full prompt without prefix snapshot
        parts = []
        if not sys_msgs and self.prefix_text:
            parts.append(self.prefix_text)
            if self.prefix_text.endswith("<|im_start|>user\n") and non_sys and non_sys[0].get("role") == "user":
                parts.append(f"{strip_epistemic_tags(non_sys[0].get('content', '')).strip()}<|im_end|>\n")
                non_sys = non_sys[1:]
        else:
            for m in sys_msgs:
                parts.append(f"<|im_start|>system\n{strip_epistemic_tags(m.get('content', '')).strip()}<|im_end|>\n")
        for m in non_sys:
            role = m.get("role", "user")
            content = strip_epistemic_tags(m.get("content", "")).strip()
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        parts.append(asst_suffix)
        return "".join(parts), False

    def encode(self, text: str, oov_fallback: bool = True) -> list[int]:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        vocab = self._active_vocab
        if not oov_fallback or not vocab or all(tid in vocab for tid in ids):
            return ids
        out: list[int] = []
        for tid in ids:
            if tid in vocab:
                out.append(tid)
                continue
            piece = self.tokenizer.decode([tid], skip_special_tokens=False)
            if not piece:
                out.append(tid)
                continue
            if piece.startswith(" ") and len(piece) > 1:
                sub = (
                    self.tokenizer.encode(" ", add_special_tokens=False)
                    + self.tokenizer.encode(piece[1:], add_special_tokens=False)
                )
                if sub and all(s in vocab for s in sub):
                    out.extend(sub)
                    continue
            char_ids: list[int] = []
            for ch in piece:
                char_ids.extend(self.tokenizer.encode(ch, add_special_tokens=False))
            if char_ids:
                out.extend(char_ids)
            else:
                out.append(tid)
        return out

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    # ------------------------------------------------------------------
    # Internal hidden-state & logit telemetry callbacks
    # ------------------------------------------------------------------
    def add_telemetry_callback(self, cb: Callable[[StepTelemetryEvent], None]) -> None:
        with self._cb_lock:
            if cb not in self._telemetry_callbacks:
                self._telemetry_callbacks.append(cb)

    def remove_telemetry_callback(self, cb: Callable[[StepTelemetryEvent], None]) -> None:
        with self._cb_lock:
            if cb in self._telemetry_callbacks:
                self._telemetry_callbacks.remove(cb)

    def has_telemetry_callbacks(self) -> bool:
        return bool(self._telemetry_callbacks)

    def emit_telemetry(self, event: StepTelemetryEvent) -> None:
        if not self._telemetry_callbacks:
            return
        with self._cb_lock:
            cbs = list(self._telemetry_callbacks)
        for cb in cbs:
            try:
                cb(event)
            except Exception:
                pass

    def _maybe_attach_native_telemetry_hook(self) -> None:
        """If the native .so exports `codi_engine_set_telemetry_callback`, bind it via CFUNCTYPE."""
        if not self._lib or not self._handle or not hasattr(self._lib, "codi_engine_set_telemetry_callback"):
            return
        # Signature: void cb(uint32_t slot_id, uint32_t stage, uint32_t step_idx,
        #                    float l2_norm, float rms, float max_abs, float cos_prev,
        #                    float logit_max, float logit_margin, float logit_entropy,
        #                    int has_nan_inf, void* user_data)
        cb_type = ctypes.CFUNCTYPE(
            None,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_void_p,
        )
        stage_names = {0: "prefill", 1: "codi", 2: "decode"}

        def _on_native(
            slot_id: int,
            stage_code: int,
            step_idx: int,
            l2_norm: float,
            rms: float,
            max_abs: float,
            cos_prev: float,
            logit_max: float,
            logit_margin: float,
            logit_entropy: float,
            has_nan_inf: int,
            _user_data: Any,
        ) -> None:
            if not self._telemetry_callbacks:
                return
            ev = StepTelemetryEvent(
                timestamp=time.time(),
                request_id=f"slot-{slot_id}",
                slot_id=int(slot_id),
                stage=stage_names.get(int(stage_code), "decode"),
                step_index=int(step_idx),
                hidden_l2_norm=float(l2_norm),
                hidden_rms=float(rms),
                hidden_max_abs=float(max_abs),
                hidden_cos_prev=None if math.isnan(cos_prev) else float(cos_prev),
                logit_max=float(logit_max),
                logit_margin=float(logit_margin),
                logit_entropy=float(logit_entropy),
                has_nan_inf=bool(has_nan_inf),
            )
            self.emit_telemetry(ev)

        c_cb = cb_type(_on_native)
        fn = self._lib.codi_engine_set_telemetry_callback
        fn.argtypes = [ctypes.c_void_p, cb_type, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        rc = fn(self._handle, c_cb, None)
        if rc == 0:
            self._native_telemetry_cb = c_cb

    def _compute_logit_stats_native(self) -> tuple[float, float, float, bool]:
        """Fallback telemetry from `codi_engine_copy_last_logits` (top-64 softmax entropy + margin)."""
        if not self._lib or not self._handle or not self._has_copy_last_logits:
            return 0.0, 0.0, 0.0, False
        v_act = int(self.info.active_vocab_size)
        if v_act <= 0:
            return 0.0, 0.0, 0.0, False

        try:
            import numpy as np  # type: ignore

            buf = np.empty(v_act, dtype=np.float32)
            n = self._lib.codi_engine_copy_last_logits(
                self._handle,
                buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                v_act,
            )
            if n <= 0:
                return 0.0, 0.0, 0.0, False
            arr = buf[:n]
            has_nan_inf = bool(not np.all(np.isfinite(arr)))
            finite = arr[np.isfinite(arr)] if has_nan_inf else arr
            if finite.size == 0:
                return 0.0, 0.0, 0.0, True
            k = min(64, int(finite.size))
            top_idx = np.argpartition(finite, -k)[-k:]
            top_vals = np.sort(finite[top_idx])[::-1].astype(np.float64)
            logit_max = float(top_vals[0])
            logit_margin = float(top_vals[0] - top_vals[1]) if top_vals.size >= 2 else 0.0
            exps = np.exp(top_vals - logit_max)
            probs = exps / np.sum(exps)
            entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
            return logit_max, logit_margin, entropy, has_nan_inf
        except Exception:
            buf = (ctypes.c_float * v_act)()
            n = self._lib.codi_engine_copy_last_logits(self._handle, buf, v_act)
            if n <= 0:
                return 0.0, 0.0, 0.0, False
            vals = [float(buf[i]) for i in range(n)]
            has_nan_inf = any(not math.isfinite(x) for x in vals)
            finite_vals = [x for x in vals if math.isfinite(x)]
            if not finite_vals:
                return 0.0, 0.0, 0.0, True
            finite_vals.sort(reverse=True)
            top = finite_vals[:64]
            logit_max = top[0]
            logit_margin = (top[0] - top[1]) if len(top) >= 2 else 0.0
            exps = [math.exp(x - logit_max) for x in top]
            s = sum(exps) or 1.0
            entropy = -sum((e / s) * math.log(max(1e-12, e / s)) for e in exps)
            return logit_max, logit_margin, entropy, has_nan_inf

    def sample_step_telemetry(
        self,
        *,
        request_id: str,
        slot_id: int,
        stage: str,
        step_index: int,
        token_id: int | None = None,
        token_text: str = "",
    ) -> StepTelemetryEvent:
        """Build a `StepTelemetryEvent` for the current step (native logits fallback or realistic mock)."""
        now = time.time()
        if self.mock:
            h_dim = max(1, int(self.info.hidden_size))
            wave = math.sin((step_index + 1) * 0.7 + slot_id * 0.4)
            if stage == "codi":
                codi_norms = (22.4, 25.6, 27.1, 27.8)
                codi_maxs = (3.15, 3.95, 4.35, 4.55)
                codi_cos = (None, 0.64, 0.82, 0.94)
                idx = min(step_index, 3)
                l2 = round(codi_norms[idx] + 0.35 * wave, 4)
                max_abs = round(codi_maxs[idx] + 0.12 * wave, 4)
                cos_prev = round(min(0.99, max(0.1, codi_cos[idx] + 0.02 * wave)), 4) if codi_cos[idx] is not None else None
                rms = round(l2 / math.sqrt(h_dim), 4)
                is_final_codi = step_index >= 3
                l_max = round(18.4 + 1.1 * wave, 4) if is_final_codi else 0.0
                l_margin = round(3.8 + 0.9 * wave, 4) if is_final_codi else 0.0
                l_ent = round(0.24 + 0.06 * abs(wave), 4) if is_final_codi else 0.0
            else:
                is_syntax = any(ch in token_text for ch in ("<", ">", "=", "/"))
                l2 = round(26.2 + 1.8 * wave, 4)
                rms = round(l2 / math.sqrt(h_dim), 4)
                max_abs = round(4.6 + 0.45 * abs(wave), 4)
                cos_prev = round(0.84 + 0.06 * wave, 4)
                l_max = round((20.5 if is_syntax else 16.8) + 1.2 * wave, 4)
                l_margin = round((5.4 if is_syntax else 2.6) + 0.7 * wave, 4)
                l_ent = round((0.11 if is_syntax else 0.38) + 0.05 * abs(wave), 4)

            return StepTelemetryEvent(
                timestamp=now,
                request_id=request_id,
                slot_id=slot_id,
                stage=stage,
                step_index=step_index,
                token_id=token_id,
                token_text=token_text,
                hidden_l2_norm=l2,
                hidden_rms=rms,
                hidden_max_abs=max_abs,
                hidden_cos_prev=cos_prev,
                logit_max=l_max,
                logit_margin=l_margin,
                logit_entropy=l_ent,
                has_nan_inf=False,
            )

        l_max, l_margin, l_ent, has_nan_inf = self._compute_logit_stats_native()
        return StepTelemetryEvent(
            timestamp=now,
            request_id=request_id,
            slot_id=slot_id,
            stage=stage,
            step_index=step_index,
            token_id=token_id,
            token_text=token_text,
            hidden_l2_norm=0.0,
            hidden_rms=0.0,
            hidden_max_abs=0.0,
            hidden_cos_prev=None,
            logit_max=round(l_max, 4),
            logit_margin=round(l_margin, 4),
            logit_entropy=round(l_ent, 4),
            has_nan_inf=has_nan_inf,
        )

    # ------------------------------------------------------------------
    # Low-level slot & batch operations (real native + mock)
    # ------------------------------------------------------------------
    def _mock_generate_reply(self, prompt_hint: str) -> str:
        low = prompt_hint.lower()
        if "luz" in low or "luces" in low or "estudio" in low:
            zona = "estudio_2" if "2" in low else "estudio_1"
            accion = "apagar" if ("apag" in low or "off" in low) else "encender"
            return (
                "<tool_call>\n"
                "<function=control_iluminacion>\n"
                f"<parameter=zona>{zona}</parameter>\n"
                f"<parameter=accion>{accion}</parameter>\n"
                "</function>\n"
                "</tool_call>"
            )
        if "cámara" in low or "camara" in low or "micrófono" in low or "microfono" in low:
            return (
                "<tool_call>\n"
                "<function=switcher_video_audio>\n"
                "<parameter=camara>3</parameter>\n"
                "<parameter=microfono_conductor>subir</parameter>\n"
                "</function>\n"
                "</tool_call>"
            )
        if "alerta" in low or "emergencia" in low or "aire" in low or "grafica" in low or "gráfica" in low:
            return (
                "<tool_call>\n"
                "<function=broadcast_alerta>\n"
                "<parameter=prioridad>critica</parameter>\n"
                "<parameter=estado>activa</parameter>\n"
                "</function>\n"
                "</tool_call>"
            )
        return (
            "CODI comprime el razonamiento en K pasos latentes continuos antes de decodificar, "
            "reduciendo la latencia TTFT y permitiendo Continuous Batching multi-slot con pesos compartidos."
        )

    def set_mock_prompt_hint(self, slot_id: int, text: str) -> None:
        if self.mock:
            self._mock_last_prompt[slot_id] = text

    def reset_slot(self, slot_id: int, restore_prefix: bool = True) -> None:
        if self.mock:
            self._mock_slots.pop(slot_id, None)
            self._mock_slot_packs.pop(slot_id, None)
            self._mock_slot_route_meta.pop(slot_id, None)
            return
        assert self._lib is not None and self._handle is not None
        if self.supports_level2:
            rc = self._lib.codi_engine_reset_slot(self._handle, ctypes.c_uint32(slot_id), int(restore_prefix))
        else:
            rc = self._lib.codi_engine_reset_session(self._handle, int(restore_prefix))
        if rc != 0:
            raise RuntimeError(f"reset_slot({slot_id}) falló (rc={rc})")

    def prefill_slot(self, slot_id: int, token_ids: list[int]) -> None:
        if not token_ids:
            return
        if self.mock:
            time.sleep(0.004)
            reply = self._mock_generate_reply(self._mock_last_prompt.get(slot_id, ""))
            self._mock_slots[slot_id] = _MockSlotState(tokens=self._mock_tok.tokenize_chunks(reply), cursor=0)
            return
        assert self._lib is not None and self._handle is not None
        arr = (ctypes.c_uint32 * len(token_ids))(*token_ids)
        if self.supports_level2:
            rc = self._lib.codi_engine_prefill_slot(self._handle, ctypes.c_uint32(slot_id), arr, len(token_ids))
        else:
            rc = self._lib.codi_engine_prefill(self._handle, arr, len(token_ids))
        if rc != 0:
            raise RuntimeError(f"prefill_slot({slot_id}) falló (rc={rc})")

    def run_codi_batch(self, slot_ids: list[int], num_steps: int | None = None) -> list[int]:
        if not slot_ids:
            return []
        default_k = self.codi_k_override if self.codi_k_override is not None else self.info.codi_k
        k = int(num_steps if num_steps is not None else default_k)
        if self.mock:
            time.sleep(0.008)
            out: list[int] = []
            for sid in slot_ids:
                st = self._mock_slots.get(sid)
                if not st or st.cursor >= len(st.tokens):
                    out.append(self._mock_tok.EOS_ID)
                else:
                    out.append(st.tokens[st.cursor])
                    st.cursor += 1
            return out
        assert self._lib is not None and self._handle is not None
        if self.supports_level2:
            n = len(slot_ids)
            s_arr = (ctypes.c_uint32 * n)(*slot_ids)
            out_arr = (ctypes.c_uint32 * n)()
            rc = self._lib.codi_engine_run_codi_batch(self._handle, s_arr, n, ctypes.c_uint32(k), out_arr)
            if rc != 0:
                raise RuntimeError(f"codi_engine_run_codi_batch falló (rc={rc})")
            return [int(out_arr[i]) for i in range(n)]
        out = []
        for _ in slot_ids:
            tok = ctypes.c_uint32(0)
            rc = self._lib.codi_engine_run_codi_and_sample_graph(self._handle, ctypes.c_uint32(k), ctypes.byref(tok))
            if rc != 0:
                raise RuntimeError(f"codi_engine_run_codi_and_sample_graph falló (rc={rc})")
            out.append(int(tok.value))
        return out

    def decode_batch(self, slot_ids: list[int], in_tokens: list[int]) -> list[int]:
        if not slot_ids:
            return []
        if self.mock:
            time.sleep(0.005)
            out: list[int] = []
            for sid in slot_ids:
                st = self._mock_slots.get(sid)
                if not st or st.cursor >= len(st.tokens):
                    out.append(self._mock_tok.EOS_ID)
                else:
                    out.append(st.tokens[st.cursor])
                    st.cursor += 1
            return out
        assert self._lib is not None and self._handle is not None
        if self.supports_level2:
            n = len(slot_ids)
            s_arr = (ctypes.c_uint32 * n)(*slot_ids)
            t_arr = (ctypes.c_uint32 * n)(*in_tokens)
            out_arr = (ctypes.c_uint32 * n)()
            rc = self._lib.codi_engine_decode_batch(self._handle, s_arr, t_arr, n, out_arr)
            if rc != 0:
                raise RuntimeError(f"codi_engine_decode_batch falló (rc={rc})")
            return [int(out_arr[i]) for i in range(n)]
        out = []
        for tok_in in in_tokens:
            tok = ctypes.c_uint32(0)
            rc = self._lib.codi_engine_decode_step_graph(
                self._handle, ctypes.c_uint32(tok_in), ctypes.byref(tok)
            )
            if rc != 0:
                raise RuntimeError(f"codi_engine_decode_step_graph falló (rc={rc})")
            out.append(int(tok.value))
        return out

    def verify_tokens(self, draft_tokens: list[int]) -> list[int]:
        if not draft_tokens:
            return []
        if self.mock or len(draft_tokens) == 1 or not self.has_verify_tokens:
            return self.decode_batch([0], [draft_tokens[0]])
        assert self._lib is not None and self._handle is not None
        n = len(draft_tokens)
        in_arr = (ctypes.c_uint32 * n)(*draft_tokens)
        out_arr = (ctypes.c_uint32 * n)()
        out_n = ctypes.c_size_t(0)
        rc = self._lib.codi_engine_verify_tokens(self._handle, in_arr, n, out_arr, ctypes.byref(out_n))
        if rc != 0:
            raise RuntimeError(f"codi_engine_verify_tokens falló (rc={rc})")
        return [int(out_arr[i]) for i in range(out_n.value)]

    def mtp_draft(self, cur_token: int, n_draft: int = 3) -> list[int]:
        if self.mock or not self.has_mtp or n_draft <= 0:
            return []
        assert self._lib is not None and self._handle is not None
        nd = max(1, min(8, int(n_draft)))
        out_arr = (ctypes.c_uint32 * nd)()
        rc = self._lib.codi_engine_mtp_draft(
            self._handle,
            ctypes.c_uint32(cur_token),
            ctypes.c_uint32(nd),
            out_arr,
        )
        if rc != 0:
            raise RuntimeError(f"codi_engine_mtp_draft falló (rc={rc})")
        return [int(out_arr[i]) for i in range(nd)]

    # ------------------------------------------------------------------
    # Tool Tree Jerárquico — Hot-Plug .toolpack + Router post-CODI
    # ------------------------------------------------------------------
    def has_loaded_toolpacks(self) -> bool:
        if not self.has_toolpacks:
            return False
        if self.mock:
            with self._tp_lock:
                return bool(self._mock_packs)
        with self._tp_lock:
            if self._pack_names:
                return True
        return bool(self.list_toolpacks())

    @staticmethod
    def _c_toolpack_to_info(c_info: CodiToolpackInfoC) -> ToolpackInfo:
        flags = int(c_info.flags)
        return ToolpackInfo(
            pack_id=int(c_info.pack_id),
            branch_name=c_info.branch_name.decode("utf-8", errors="replace"),
            parent_branch=c_info.parent_branch.decode("utf-8", errors="replace"),
            path=c_info.path.decode("utf-8", errors="replace"),
            flags=flags,
            lora_rank_max=int(c_info.lora_rank_max),
            num_lora_entries=int(c_info.num_lora_entries),
            router_mode=int(c_info.router_mode),
            tree_depth=int(c_info.tree_depth),
            threshold_tau=round(float(c_info.threshold_tau), 4),
            file_bytes=int(c_info.file_bytes),
            vram_bytes=int(c_info.vram_bytes),
            has_trie=bool(flags & (TP_FLAG_HAS_TRIE_CSR | TP_FLAG_HAS_TRIE_JSON)),
            status="loaded",
        )

    def _mock_parse_branch(self, path_str: str) -> tuple[str, str, int]:
        if path_str.startswith("mock://"):
            raw = path_str[len("mock://") :].strip().strip("/")
            if not raw:
                raise ValueError("Ruta mock:// debe incluir nombre de rama (ej. mock://audio)")
            parts = [p for p in raw.split("/") if p]
            branch_name = "/".join(parts)
            parent_branch = "/".join(parts[:-1]) if len(parts) > 1 else ""
            return branch_name, parent_branch, 7_700_480
        p = Path(path_str)
        if not p.is_file():
            raise FileNotFoundError(f"Toolpack no encontrado: {path_str}")
        size = int(p.stat().st_size)
        branch_name = p.stem
        parent_branch = ""
        try:
            head = p.read_bytes()[:4096]
            if head.startswith(b"{"):
                meta = json.loads(head.decode("utf-8"))
                if isinstance(meta, dict) and meta.get("branch_name"):
                    branch_name = str(meta["branch_name"])
                    parent_branch = str(meta.get("parent_branch") or "")
        except Exception:
            pass
        return branch_name, parent_branch, max(size, 7_700_480)

    def load_toolpack(self, path: str | Path) -> ToolpackInfo:
        path_str = str(path).strip()
        if not path_str:
            raise ValueError("La ruta del .toolpack no puede estar vacía")
        if not self.has_toolpacks:
            raise RuntimeError("El backend nativo cargado no soporta .toolpack (Tool Tree)")

        with self._tp_lock:
            if self.mock:
                branch_name, parent_branch, fbytes = self._mock_parse_branch(path_str)
                for existing in self._mock_packs.values():
                    if existing.branch_name == branch_name:
                        raise ValueError(f"La rama '{branch_name}' ya está cargada (pack_id={existing.pack_id})")
                if len(self._mock_packs) >= CODI_MAX_LOADED_TOOLPACKS:
                    raise ValueError(f"Se alcanzó el máximo de {CODI_MAX_LOADED_TOOLPACKS} toolpacks cargados")
                pack_id = self._mock_next_pack_id
                self._mock_next_pack_id += 1
                depth = branch_name.count("/") + 1
                info = ToolpackInfo(
                    pack_id=pack_id,
                    branch_name=branch_name,
                    parent_branch=parent_branch,
                    path=path_str,
                    flags=TP_FLAG_HAS_TRIE_JSON,
                    lora_rank_max=8,
                    num_lora_entries=36,
                    router_mode=1,
                    tree_depth=depth,
                    threshold_tau=0.5,
                    file_bytes=fbytes,
                    vram_bytes=fbytes,
                    has_trie=True,
                    status="loaded",
                )
                self._mock_packs[pack_id] = info
                self._pack_names[pack_id] = branch_name
                self._merged_trie_cache.clear()
                return info

            p = Path(path_str)
            if not p.is_file():
                raise FileNotFoundError(f"Toolpack no encontrado: {path_str}")
            assert self._lib is not None and self._handle is not None
            out_id = ctypes.c_uint32(0)
            err_buf = ctypes.create_string_buffer(512)
            rc = self._lib.codi_engine_load_toolpack(
                self._handle,
                str(p).encode("utf-8"),
                ctypes.byref(out_id),
                err_buf,
                ctypes.c_size_t(len(err_buf)),
            )
            if rc != 0:
                msg = err_buf.value.decode("utf-8", errors="replace") or f"codi_engine_load_toolpack falló (rc={rc})"
                raise ValueError(msg)

            pack_id = int(out_id.value)
            infos = self.list_toolpacks()
            found = next((i for i in infos if i.pack_id == pack_id), None)
            if found is None:
                raise RuntimeError(f"Toolpack cargado (pack_id={pack_id}) pero no aparece en list_toolpacks()")

            self._pack_names[pack_id] = found.branch_name
            self._merged_trie_cache.clear()

            if hasattr(self._lib, "codi_engine_get_toolpack_trie_json"):
                req_sz = int(self._lib.codi_engine_get_toolpack_trie_json(self._handle, ctypes.c_uint32(pack_id), None, 0))
                if req_sz > 0:
                    jbuf = ctypes.create_string_buffer(req_sz + 1)
                    got = int(
                        self._lib.codi_engine_get_toolpack_trie_json(
                            self._handle,
                            ctypes.c_uint32(pack_id),
                            jbuf,
                            ctypes.c_size_t(req_sz + 1),
                        )
                    )
                    if got > 0:
                        try:
                            raw_json = jbuf.raw[:got].decode("utf-8", errors="replace").rstrip("\x00")
                            raw_dict = json.loads(raw_json)
                            if not hasattr(self, "_pack_schemas"):
                                self._pack_schemas = {}
                            self._pack_schemas[pack_id] = raw_dict
                            is_knowledge_or_empty = (
                                str(raw_dict.get("pack_mode") or "").strip().lower() == "knowledge"
                                or (not raw_dict.get("tools") and not raw_dict.get("sequences"))
                            )
                            if is_knowledge_or_empty:
                                self._pack_tries.pop(pack_id, None)
                                found.has_trie = False
                            else:
                                self._pack_tries[pack_id] = ToolSpecTrie.from_json_spec(
                                    self.tokenizer,
                                    raw_dict,
                                    eos_id=next(iter(self.eos_ids), None),
                                )
                                found.has_trie = True
                        except Exception:
                            pass
            return found

    def load_router(self, router_path: str | Path | None) -> None:
        """Carga (o descarga si router_path es None/'') un router sidecar CODIRT01 (MLP), CODIRT02 (GBDT) o CODIRT03 (Multi-Proto INT8)."""
        if not router_path:
            self._router_route_layer = 0
            self._router_format = ""
            self._main_router_table = None
        else:
            try:
                raw_hdr = Path(router_path).read_bytes()[:64]
                if len(raw_hdr) >= 48:
                    magic = raw_hdr[:8].decode("ascii", errors="ignore")
                    rl = int.from_bytes(raw_hdr[44:48], "little", signed=False)
                    if magic in ("CODIRT01", "CODIRT02", "CODIRT03"):
                        self._router_format = magic
                        if rl > 0:
                            self._router_route_layer = rl
                    if magic == "CODIRT03":
                        try:
                            self._main_router_table = _load_codirt03_table(router_path)
                        except Exception:
                            self._main_router_table = None
            except Exception:
                pass
        if self.mock or not self._lib or not self._handle:
            return
        if not hasattr(self._lib, "codi_engine_load_router"):
            raise RuntimeError("La librería compilada no soporta codi_engine_load_router")
        p_bytes = str(router_path).encode("utf-8") if router_path else b""
        err = ctypes.create_string_buffer(512)
        rc = self._lib.codi_engine_load_router(self._handle, p_bytes, err, ctypes.sizeof(err))
        if rc != 0:
            raise RuntimeError(f"codi_engine_load_router falló: {err.value.decode('utf-8', errors='replace')}")

    def load_epistemic_calibration(self, path: str | Path | None) -> EpistemicCalibration | None:
        """Load (or clear if None/'') an `EpistemicCalibration` `.npz` file."""
        if not path:
            self._epistemic_detector = None
            return None
        cal = EpistemicCalibration.load(path)
        self._epistemic_detector = EpistemicDetector(cal)
        return cal

    def get_epistemic_detector(self, auto_bootstrap: bool = True) -> EpistemicDetector | None:
        """Return active `EpistemicDetector`, optionally bootstrapping from loaded CODIRT03 router or mock."""
        if self._epistemic_detector is not None:
            return self._epistemic_detector
        if not auto_bootstrap:
            return None
        table = self._main_router_table or self._k0_router
        if table is not None:
            cal = EpistemicCalibration.from_router_table(table)
            self._epistemic_detector = EpistemicDetector(cal)
            return self._epistemic_detector
        if self.mock:
            import numpy as np  # type: ignore

            d = max(16, min(64, int(self.info.hidden_size) or 64))
            r = 4
            eye = np.eye(d, r, dtype=np.float32)
            mu_proj = np.eye(2, r, dtype=np.float32)
            inv_eigs = np.ones(r, dtype=np.float32) * 10.0
            cal = EpistemicCalibration(
                U_r_raw=eye,
                U_r=eye,
                mu_proj=mu_proj,
                inv_eigs=inv_eigs,
                classes=["prose", "audio"],
                d_eff=float(r),
                eps_p=0.05,
                l_p=1.0,
                mu_perp=0.20,
                sigma_perp=0.08,
                mu_m=1.20,
                sigma_m=0.40,
                calibrated=False,
            )
            self._epistemic_detector = EpistemicDetector(cal)
            return self._epistemic_detector
        return None

    def compute_last_logit_entropy(self) -> float | None:
        """Fast GPU-native exact Shannon entropy (nats) of last logits (< 25 us, 0 PCIe logits copy)."""
        if self.mock or not self._lib or not self._handle:
            return None
        if getattr(self, "_has_gpu_logit_entropy", False):
            try:
                ent = ctypes.c_float(0.0)
                lmax = ctypes.c_float(0.0)
                has_nan = ctypes.c_int(0)
                rc = int(
                    self._lib.codi_engine_get_last_logit_entropy(
                        self._handle,
                        ctypes.byref(ent),
                        ctypes.byref(lmax),
                        ctypes.byref(has_nan),
                    )
                )
                if rc == 0:
                    return float(ent.value)
            except Exception:
                pass
        t64 = self.compute_last_logit_top64()
        return float(t64[0]) if t64 is not None else None

    def compute_last_logit_top64(self) -> tuple[float, Any, Any, float] | None:
        """Fast NumPy extraction of `(entropy_nats, top64_ids, top64_probs, tail_prob)` from last logits."""
        if self.mock or not self._lib or not self._handle or not self._has_copy_last_logits:
            return None
        try:
            logits = self.copy_last_logits()
            if logits is None or getattr(logits, "size", 0) == 0:
                return None
            return compute_top64_from_logits(logits)
        except Exception:
            return None

    def load_anytime_k0_router(self, router_path: str | Path | None) -> None:
        """Load (or clear if None/'') a companion k=0 CODIRT03 table for zero-loss dual anytime halting."""
        if not router_path:
            self._k0_router = None
            return
        self._k0_router = _load_codirt03_table(router_path)

    def _route_with_codirt03_table(
        self,
        table: Codirt03Table,
        x_vec: Any,
        max_k: int | None = None,
    ) -> RouteDecision:
        """Score a latent vector against a pure-NumPy CODIRT03 table and map to loaded toolpacks."""
        probs = _score_codirt03_table(table, x_vec)
        rcfg = self.get_router_config()
        k_lim = max(1, min(CODI_MAX_ACTIVE_PACKS_PER_SLOT, int(max_k if max_k is not None else rcfg.max_active_packs)))

        prose_idx = table.classes.index("prose") if "prose" in table.classes else -1
        prose_score = float(probs[prose_idx]) if prose_idx >= 0 else 0.0

        with self._tp_lock:
            name_to_pid = {name: pid for pid, name in self._pack_names.items()}
        if not name_to_pid and self.has_toolpacks:
            for info in self.list_toolpacks():
                name_to_pid[info.branch_name] = info.pack_id

        candidates: list[tuple[float, int, str]] = []
        for idx, cls_name in enumerate(table.classes):
            if cls_name == "prose":
                continue
            pid = name_to_pid.get(cls_name)
            if pid is not None:
                candidates.append((float(probs[idx]), int(pid), cls_name))
        candidates.sort(key=lambda item: (-item[0], item[1]))

        if not candidates:
            return RouteDecision(
                packs=[],
                confidence=prose_score if prose_idx >= 0 else 1.0,
                prose_score=prose_score if prose_idx >= 0 else 1.0,
            )

        top1_p, top1_pid, top1_name = candidates[0]
        if not rcfg.disable_prose and (prose_score >= top1_p or top1_p < rcfg.prose_threshold):
            return RouteDecision(packs=[], confidence=prose_score, prose_score=prose_score)

        if k_lim >= 2 and len(candidates) >= 2:
            top2_p, top2_pid, top2_name = candidates[1]
            if top2_p >= rcfg.multi_branch_tau and top2_p >= rcfg.multi_branch_ratio * top1_p:
                denom = max(top1_p + top2_p, 1e-8)
                w1 = (top1_p / denom) * rcfg.merge_gain
                w2 = (top2_p / denom) * rcfg.merge_gain
                return RouteDecision(
                    packs=[
                        RoutedPack(pack_id=top1_pid, name=top1_name, weight=round(float(w1), 4)),
                        RoutedPack(pack_id=top2_pid, name=top2_name, weight=round(float(w2), 4)),
                    ],
                    confidence=top1_p,
                    prose_score=prose_score,
                )

        return RouteDecision(
            packs=[RoutedPack(pack_id=top1_pid, name=top1_name, weight=1.0)],
            confidence=top1_p,
            prose_score=prose_score,
        )

    @property
    def router_route_layer(self) -> int:
        return int(getattr(self, "_router_route_layer", 0) or 0)

    @property
    def router_format(self) -> str:
        return str(getattr(self, "_router_format", "") or "")

    def uses_mid_layer_routing(self) -> bool:
        rl = self.router_route_layer
        nl = int(getattr(self.info, "num_layers", 32) or 32)
        return (0 < rl < nl - 1) and (not self.mock) and bool(self._lib) and hasattr(self._lib, "codi_engine_step_codi_mid_route")

    def copy_slot_x_res(self, slot_id: int = 0):
        """Copia el vector latente residual z_{K-1} [D] del slot indicado (en espacio Q_res)."""
        import numpy as np
        d = int(self.info.hidden_size)
        if self.mock:
            return np.zeros(d, dtype=np.float32)
        if not hasattr(self._lib, "codi_engine_copy_slot_x_res"):
            raise RuntimeError("La librería compilada no soporta codi_engine_copy_slot_x_res")
        buf = np.empty(d, dtype=np.float32)
        got = int(self._lib.codi_engine_copy_slot_x_res(
            self._handle,
            ctypes.c_uint32(slot_id),
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_size_t(d),
        ))
        return buf[:got]

    def copy_slot_x_res_layer(self, slot_id: int = 0, layer_idx: int = 15):
        """Copia el vector latente residual tras la capa `layer_idx` (p. ej. 15 para ruteo a mitad de red)."""
        import numpy as np
        d = int(self.info.hidden_size)
        if self.mock:
            return np.zeros(d, dtype=np.float32)
        if not hasattr(self._lib, "codi_engine_copy_slot_x_res_layer"):
            return self.copy_slot_x_res(slot_id)
        buf = np.empty(d, dtype=np.float32)
        got = int(self._lib.codi_engine_copy_slot_x_res_layer(
            self._handle,
            ctypes.c_uint32(slot_id),
            ctypes.c_uint32(layer_idx),
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_size_t(d),
        ))
        return buf[:got]

    def step_codi_mid_route(self, slot_id: int = 0, num_steps: int = 4, max_k: int = 2) -> list[tuple[int, float]]:
        """Ejecuta K pasos CODI fusionando ruteo a mitad de red (capa 15/16) si el router tiene route_layer > 0."""
        if self.mock or not self._lib or not self._handle:
            return []
        if not hasattr(self._lib, "codi_engine_step_codi_mid_route"):
            self.step_codi_batch([slot_id], num_steps=num_steps)
            sel = self.route_slot(slot_id, max_k=max_k)
            if sel:
                self.set_slot_toolpacks(slot_id, sel)
                self.step_codi_batch([slot_id], num_steps=1)
            return sel
        pids = (ctypes.c_uint32 * max_k)()
        wts = (ctypes.c_float * max_k)()
        n_sel = ctypes.c_size_t(0)
        rc = int(self._lib.codi_engine_step_codi_mid_route(
            self._handle,
            ctypes.c_uint32(slot_id),
            ctypes.c_uint32(num_steps),
            pids,
            wts,
            ctypes.c_size_t(max_k),
            ctypes.byref(n_sel),
        ))
        if rc != 0:
            raise RuntimeError(f"codi_engine_step_codi_mid_route falló (rc={rc})")
        return [(int(pids[i]), float(wts[i])) for i in range(int(n_sel.value))]

    def copy_last_logits(self):
        """Copia el vector de logits [V_act] del último decode/run_codi en slot 0."""
        import numpy as np
        v_act = int(self.info.active_vocab_size)
        buf = np.empty(v_act, dtype=np.float32)
        got = int(self._lib.codi_engine_copy_last_logits(
            self._handle, buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.c_size_t(v_act)
        ))
        return buf[:got]

    def get_pack_schema(self, pack_id: int) -> dict[str, Any] | None:
        return getattr(self, "_pack_schemas", {}).get(pack_id)

    def get_schema_constrainer_for_packs(self, pack_ids: list[int]) -> Any | None:
        """Return a cached ToolSchemaConstrainer for the active pack_ids (or None if no tool schemas)."""
        tok = getattr(self, "tokenizer", None)
        if self.mock or not pack_ids or tok is None:
            return None
        act_to_orig = getattr(self, "_act_to_orig", None)
        if act_to_orig is None:
            return None
        schemas: list[dict[str, Any]] = []
        cache_key_parts: list[tuple[int, int]] = []
        for pid in sorted(int(p) for p in pack_ids):
            sch = self.get_pack_schema(pid)
            if isinstance(sch, dict) and sch.get("tools"):
                schemas.append(sch)
                cache_key_parts.append((pid, id(sch)))
        if not schemas:
            return None
        cache = getattr(self, "_schema_constrainer_cache", None)
        if cache is None:
            cache = {}
            self._schema_constrainer_cache = cache
        key = tuple(cache_key_parts)
        cached = cache.get(key)
        if cached is not None:
            return cached
        try:
            from .schema_constrainer import ToolSchemaConstrainer

            constrainer = ToolSchemaConstrainer(tok, act_to_orig, schemas)
            if not constrainer.fn_params:
                return None
            if len(cache) > 32:
                cache.clear()
            cache[key] = constrainer
            return constrainer
        except Exception:
            return None

    def unload_toolpack(self, pack_id: int) -> None:
        pid = int(pack_id)
        if not self.has_toolpacks:
            raise RuntimeError("El backend nativo cargado no soporta .toolpack (Tool Tree)")
        with self._tp_lock:
            if self.mock:
                if pid not in self._mock_packs:
                    raise KeyError(f"Toolpack pack_id={pid} no encontrado")
                self._mock_packs.pop(pid, None)
                self._pack_names.pop(pid, None)
                self._pack_tries.pop(pid, None)
                self._merged_trie_cache.clear()
                for sid in list(self._mock_slot_packs.keys()):
                    self._mock_slot_packs[sid] = [p for p in self._mock_slot_packs[sid] if p.pack_id != pid]
                return

            assert self._lib is not None and self._handle is not None
            rc = self._lib.codi_engine_unload_toolpack(self._handle, ctypes.c_uint32(pid))
            if rc != 0:
                raise KeyError(f"Toolpack pack_id={pid} no encontrado (rc={rc})")
            self._pack_names.pop(pid, None)
            self._pack_tries.pop(pid, None)
            self._merged_trie_cache.clear()

    def list_toolpacks(self) -> list[ToolpackInfo]:
        if not self.has_toolpacks:
            return []
        with self._tp_lock:
            if self.mock:
                return [self._mock_packs[k] for k in sorted(self._mock_packs.keys())]
            assert self._lib is not None and self._handle is not None
            count = ctypes.c_size_t(0)
            rc = self._lib.codi_engine_list_toolpacks(self._handle, None, 0, ctypes.byref(count))
            if rc != 0 or count.value == 0:
                self._pack_names.clear()
                return []
            n = min(int(count.value), CODI_MAX_LOADED_TOOLPACKS)
            arr = (CodiToolpackInfoC * n)()
            out_n = ctypes.c_size_t(0)
            rc = self._lib.codi_engine_list_toolpacks(self._handle, arr, n, ctypes.byref(out_n))
            if rc != 0:
                raise RuntimeError(f"codi_engine_list_toolpacks falló (rc={rc})")
            infos = [self._c_toolpack_to_info(arr[i]) for i in range(min(n, int(out_n.value)))]
            self._pack_names = {i.pack_id: i.branch_name for i in infos}
            return infos

    def step_codi_batch(self, slot_ids: list[int], num_steps: int | None = None) -> None:
        if not slot_ids:
            return
        default_k = self.codi_k_override if self.codi_k_override is not None else self.info.codi_k
        k = int(num_steps if num_steps is not None else default_k)
        if self.mock:
            time.sleep(0.004)
            return
        assert self._lib is not None and self._handle is not None
        if not hasattr(self._lib, "codi_engine_step_codi_batch"):
            raise RuntimeError("El backend nativo no exporta codi_engine_step_codi_batch")
        n = len(slot_ids)
        s_arr = (ctypes.c_uint32 * n)(*slot_ids)
        rc = self._lib.codi_engine_step_codi_batch(self._handle, s_arr, n, ctypes.c_uint32(k))
        if rc != 0:
            raise RuntimeError(f"codi_engine_step_codi_batch falló (rc={rc})")

    @staticmethod
    def _mock_branch_keywords(branch_name: str) -> tuple[str, ...]:
        leaf = branch_name.split("/")[-1].lower().strip()
        table: dict[str, tuple[str, ...]] = {
            "audio": ("audio", "mic", "micrófono", "microfono", "sonido", "música", "musica", "mute", "silenci", "volumen"),
            "video": ("video", "cámara", "camara", "escena", "switcher", "noticiero", "tribuna", "mosaico"),
            "iluminacion": ("luz", "luces", "iluminacion", "iluminación", "estudio", "lighting", "apag", "encend"),
            "lighting": ("luz", "luces", "lighting", "light", "lamp", "estudio"),
            "alerta": ("alerta", "emergencia", "aire", "grafica", "gráfica", "broadcast"),
            "broadcast": ("alerta", "emergencia", "aire", "broadcast", "gráfica", "grafica"),
            "calendar": ("calendar", "calendario", "evento", "reunión", "reunion", "agenda", "recordatorio", "cita"),
            "email": ("email", "correo", "mail", "enviar", "bandeja"),
            "devops": ("devops", "git", "deploy", "commit", "pipeline", "docker"),
        }
        kws = set(table.get(leaf, ()))
        kws.add(leaf)
        for seg in branch_name.lower().split("/"):
            if len(seg) >= 3:
                kws.add(seg)
        return tuple(sorted(kws))

    def route_slot(self, slot_id: int, max_k: int | None = None) -> RouteDecision:
        if not self.has_toolpacks:
            return RouteDecision(packs=[], confidence=1.0, prose_score=1.0)
        rcfg = self.get_router_config()
        k_lim = max(1, min(CODI_MAX_ACTIVE_PACKS_PER_SLOT, int(max_k if max_k is not None else rcfg.max_active_packs)))

        if self.mock:
            with self._tp_lock:
                packs = [self._mock_packs[k] for k in sorted(self._mock_packs.keys())]
            if not packs:
                return RouteDecision(packs=[], confidence=1.0, prose_score=1.0)
            prompt_low = self._mock_last_prompt.get(slot_id, "").lower()
            scored: list[tuple[float, ToolpackInfo]] = []
            for p in packs:
                kws = self._mock_branch_keywords(p.branch_name)
                hits = sum(1 for kw in kws if kw and kw in prompt_low)
                if hits > 0:
                    score = min(0.98, 0.84 + 0.05 * min(hits, 3))
                    scored.append((score, p))
            scored.sort(key=lambda x: (-x[0], x[1].pack_id))
            if not scored or (not rcfg.disable_prose and scored[0][0] < rcfg.prose_threshold):
                if rcfg.disable_prose:
                    fallback = next(
                        (p for p in packs if ("deriv" in p.branch_name.lower() or "escalat" in p.branch_name.lower())),
                        packs[0],
                    )
                    self._mock_slot_route_meta[slot_id] = (0.55, 0.0)
                    return RouteDecision(
                        packs=[RoutedPack(pack_id=fallback.pack_id, name=fallback.branch_name, weight=1.0)],
                        confidence=0.55,
                        prose_score=0.0,
                    )
                self._mock_slot_route_meta[slot_id] = (0.92, 0.92)
                return RouteDecision(packs=[], confidence=0.92, prose_score=0.92)
            top1_score, top1_pack = scored[0]
            if k_lim >= 2 and len(scored) >= 2:
                top2_score, top2_pack = scored[1]
                if top2_score >= rcfg.multi_branch_tau and top2_score >= rcfg.multi_branch_ratio * top1_score:
                    w1 = round(0.58 * rcfg.merge_gain, 4)
                    w2 = round(0.42 * rcfg.merge_gain, 4)
                    conf = round((top1_score + top2_score) * 0.5, 4)
                    self._mock_slot_route_meta[slot_id] = (conf, round(1.0 - conf, 4))
                    return RouteDecision(
                        packs=[
                            RoutedPack(pack_id=top1_pack.pack_id, name=top1_pack.branch_name, weight=w1),
                            RoutedPack(pack_id=top2_pack.pack_id, name=top2_pack.branch_name, weight=w2),
                        ],
                        confidence=conf,
                        prose_score=round(1.0 - conf, 4),
                    )
            self._mock_slot_route_meta[slot_id] = (round(top1_score, 4), round(1.0 - top1_score, 4))
            return RouteDecision(
                packs=[RoutedPack(pack_id=top1_pack.pack_id, name=top1_pack.branch_name, weight=1.0)],
                confidence=round(top1_score, 4),
                prose_score=round(1.0 - top1_score, 4),
            )

        assert self._lib is not None and self._handle is not None
        out_ids = (ctypes.c_uint32 * k_lim)()
        out_wts = (ctypes.c_float * k_lim)()
        out_n = ctypes.c_size_t(0)
        rc = self._lib.codi_engine_route_slot(
            self._handle,
            ctypes.c_uint32(slot_id),
            out_ids,
            out_wts,
            ctypes.c_size_t(k_lim),
            ctypes.byref(out_n),
        )
        if rc != 0:
            raise RuntimeError(f"codi_engine_route_slot({slot_id}) falló (rc={rc})")

        top_conf = ctypes.c_float(0.0)
        prose_sc = ctypes.c_float(1.0)
        if hasattr(self._lib, "codi_engine_get_slot_route_confidence"):
            self._lib.codi_engine_get_slot_route_confidence(
                self._handle,
                ctypes.c_uint32(slot_id),
                ctypes.byref(top_conf),
                ctypes.byref(prose_sc),
            )

        n_sel = min(k_lim, int(out_n.value))
        with self._tp_lock:
            routed = [
                RoutedPack(
                    pack_id=int(out_ids[i]),
                    name=self._pack_names.get(int(out_ids[i]), f"pack-{int(out_ids[i])}"),
                    weight=float(out_wts[i]),
                )
                for i in range(n_sel)
            ]
        return RouteDecision(
            packs=routed,
            confidence=float(top_conf.value) if n_sel > 0 else float(prose_sc.value),
            prose_score=float(prose_sc.value),
        )

    def route_slot_anytime(
        self,
        slot_id: int,
        *,
        max_k: int | None = None,
        max_steps: int | None = None,
        banach_tau: float = 0.70,
        out_z_traj: list[Any] | None = None,
    ) -> tuple[RouteDecision, int]:
        """Anytime Adaptive Banach Halting over CODI latent steps.

        Evaluates the router at s = 0 (zero CODI layers executed) and halts
        immediately if prose_score >= banach_tau (when prose) or
        confidence >= banach_tau (when tool). Otherwise steps 1 CODI step at a
        time up to k_total, halting as soon as confidence reaches banach_tau.
        Returns `(decision, steps_executed)`.
        """
        if max_steps is not None:
            k_total = max(0, int(max_steps))
        else:
            default_k = self.codi_k_override if self.codi_k_override is not None else int(self.info.codi_k)
            k_total = max(0, int(default_k))

        tau = float(banach_tau)
        if tau <= 0.0 or k_total == 0:
            if k_total > 0:
                if out_z_traj is not None and not self.mock:
                    for _ in range(k_total):
                        self.step_codi_batch([slot_id], num_steps=1)
                        try:
                            out_z_traj.append(self.copy_slot_x_res(slot_id))
                        except Exception:
                            pass
                else:
                    self.step_codi_batch([slot_id], num_steps=k_total)
            dec = self.route_slot(slot_id, max_k=max_k)
            return dec, k_total

        def _should_halt(d: RouteDecision) -> bool:
            if not d.packs:
                return float(d.prose_score) >= tau
            return float(d.confidence) >= tau

        if self._k0_router is not None and not self.mock:
            nl = int(getattr(self.info, "num_layers", 32) or 32)
            rl = int(self._k0_router.route_layer)
            x0 = self.copy_slot_x_res_layer(slot_id, rl) if (0 < rl < nl - 1) else self.copy_slot_x_res(slot_id)
            dec = self._route_with_codirt03_table(self._k0_router, x0, max_k=max_k)
        else:
            dec = self.route_slot(slot_id, max_k=max_k)
        if _should_halt(dec):
            return dec, 0

        for s in range(1, k_total + 1):
            self.step_codi_batch([slot_id], num_steps=1)
            if out_z_traj is not None and not self.mock:
                try:
                    out_z_traj.append(self.copy_slot_x_res(slot_id))
                except Exception:
                    pass
            dec = self.route_slot(slot_id, max_k=max_k)
            if _should_halt(dec) or s == k_total:
                return dec, s

        return dec, k_total

    def set_slot_toolpacks(self, slot_id: int, pack_ids: list[int], weights: list[float]) -> None:
        if not self.has_toolpacks:
            return
        if len(pack_ids) != len(weights):
            raise ValueError("pack_ids y weights deben tener la misma longitud")
        n = min(len(pack_ids), CODI_MAX_ACTIVE_PACKS_PER_SLOT)
        if self.mock:
            with self._tp_lock:
                self._mock_slot_packs[slot_id] = [
                    RoutedPack(
                        pack_id=int(pack_ids[i]),
                        name=self._pack_names.get(int(pack_ids[i]), f"pack-{int(pack_ids[i])}"),
                        weight=float(weights[i]),
                    )
                    for i in range(n)
                ]
            return
        assert self._lib is not None and self._handle is not None
        if n == 0:
            rc = self._lib.codi_engine_set_slot_toolpacks(self._handle, ctypes.c_uint32(slot_id), None, None, 0)
        else:
            p_arr = (ctypes.c_uint32 * n)(*[int(x) for x in pack_ids[:n]])
            w_arr = (ctypes.c_float * n)(*[float(x) for x in weights[:n]])
            rc = self._lib.codi_engine_set_slot_toolpacks(self._handle, ctypes.c_uint32(slot_id), p_arr, w_arr, n)
        if rc != 0:
            raise RuntimeError(f"codi_engine_set_slot_toolpacks({slot_id}) falló (rc={rc})")

    def set_router_config(self, cfg: RouterConfig) -> None:
        if self.mock:
            with self._tp_lock:
                self._mock_router_config = RouterConfig(
                    prose_threshold=float(cfg.prose_threshold),
                    multi_branch_tau=float(cfg.multi_branch_tau),
                    multi_branch_ratio=float(cfg.multi_branch_ratio),
                    merge_gain=float(cfg.merge_gain),
                    max_active_packs=max(1, min(CODI_MAX_ACTIVE_PACKS_PER_SLOT, int(cfg.max_active_packs))),
                    commit_steps=max(0, int(cfg.commit_steps)),
                    disable_prose=bool(cfg.disable_prose),
                )
            return
        if not self._lib or not self._handle or not hasattr(self._lib, "codi_engine_set_router_config"):
            return
        c_cfg = CodiRouterConfigC(
            prose_threshold=float(cfg.prose_threshold),
            multi_branch_tau=float(cfg.multi_branch_tau),
            multi_branch_ratio=float(cfg.multi_branch_ratio),
            merge_gain=float(cfg.merge_gain),
            max_active_packs=int(cfg.max_active_packs),
            commit_steps=int(cfg.commit_steps),
            disable_prose=1 if cfg.disable_prose else 0,
        )
        rc = self._lib.codi_engine_set_router_config(self._handle, ctypes.byref(c_cfg))
        if rc != 0:
            raise RuntimeError(f"codi_engine_set_router_config falló (rc={rc})")

    def get_router_config(self) -> RouterConfig:
        if self.mock:
            with self._tp_lock:
                c = self._mock_router_config
                return RouterConfig(
                    prose_threshold=c.prose_threshold,
                    multi_branch_tau=c.multi_branch_tau,
                    multi_branch_ratio=c.multi_branch_ratio,
                    merge_gain=c.merge_gain,
                    max_active_packs=c.max_active_packs,
                    commit_steps=c.commit_steps,
                    disable_prose=bool(c.disable_prose),
                )
        if not self._lib or not self._handle or not hasattr(self._lib, "codi_engine_get_router_config"):
            return RouterConfig()
        c_cfg = CodiRouterConfigC()
        rc = self._lib.codi_engine_get_router_config(self._handle, ctypes.byref(c_cfg))
        if rc != 0:
            return RouterConfig()
        return RouterConfig(
            prose_threshold=round(float(c_cfg.prose_threshold), 4),
            multi_branch_tau=round(float(c_cfg.multi_branch_tau), 4),
            multi_branch_ratio=round(float(c_cfg.multi_branch_ratio), 4),
            merge_gain=round(float(c_cfg.merge_gain), 4),
            max_active_packs=int(c_cfg.max_active_packs),
            commit_steps=int(c_cfg.commit_steps),
            disable_prose=bool(c_cfg.disable_prose),
        )

    def get_trie_for_packs(self, pack_ids: list[int], weights: list[float] | None = None) -> ToolSpecTrie | None:
        if not pack_ids:
            return None
        with self._tp_lock:
            present: list[tuple[int, ToolSpecTrie, float]] = []
            wts = weights if (weights and len(weights) == len(pack_ids)) else [1.0] * len(pack_ids)
            for pid, w in zip(pack_ids, wts):
                tr = self._pack_tries.get(int(pid))
                if tr is not None:
                    present.append((int(pid), tr, float(w)))
            if not present:
                return None
            if len(present) == 1:
                return present[0][1]
            key = tuple((pid, int(round(w * 100))) for pid, _, w in present)
            cached = self._merged_trie_cache.get(key)
            if cached is None:
                cached = ToolSpecTrie.merge_tries([t for _, t, _ in present], [w for _, _, w in present])
                self._merged_trie_cache[key] = cached
            return cached

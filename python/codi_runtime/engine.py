"""Public Python runtime wrapper over compiled codi-engine native libraries."""
from __future__ import annotations

import ctypes
import math
import os
import platform
import re
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .metrics import StepTelemetryEvent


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
            seqp = tok.encode(f"<parameter={prm}>\n", add_special_tokens=False)
            trie.add_sequence(seqp, weight=5)
            seqp2 = tok.encode("\n</parameter>\n</function>\n</tool_call>", add_special_tokens=False) + end_tok
            trie.add_sequence(seqp2, weight=10)

        return trie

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
        enable_trie: bool = True,
        mtp_path: str | Path | None = None,
        codi_k_override: int | None = None,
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

        self._lib: ctypes.CDLL | None = None
        self._handle: int | None = None
        self.lib_path: Path | None = None
        self.backend_name: str = "mock" if self.mock else backend
        self.supports_level2: bool = False
        self.has_verify_tokens: bool = False
        self.has_mtp: bool = False
        self.max_slots: int = 1
        self.prefix_text: str = ""
        self.trie: ToolSpecTrie | None = None
        self.info = CodiModelInfo()

        # Telemetry callbacks (zero-overhead when empty)
        self._cb_lock = threading.Lock()
        self._telemetry_callbacks: list[Callable[[StepTelemetryEvent], None]] = []
        self._native_telemetry_cb: Any = None
        self._has_copy_last_logits: bool = False

        # Mock internals
        self._mock_tok = _MockTokenizer()
        self._mock_slots: dict[int, _MockSlotState] = {}
        self._mock_last_prompt: dict[int, str] = {}

        if self.mock:
            self._init_mock()
            return

        if not self.model_path or not self.model_path.is_file():
            raise FileNotFoundError(f"Modelo .bacodi no encontrado: {model_path!r}")

        self._load_native(backend=backend, lib_path=Path(lib_path) if lib_path else None)
        self._load_prefix_text()
        self.tokenizer = _load_tokenizer(tokenizer, self.model_path)
        self.eos_ids = set(self.tokenizer.eos_ids)

        if enable_trie and self.prefix_text:
            self.trie = ToolSpecTrie.from_prefix_and_tools(
                self.tokenizer,
                self.prefix_text,
                eos_id=next(iter(self.eos_ids), None),
            )

    def _init_mock(self) -> None:
        self.backend_name = "mock-cuda-l2"
        self.supports_level2 = True
        self.has_verify_tokens = False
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

        if not self._handle or not self._lib:
            raise RuntimeError("Falló la apertura del motor nativo:\n  - " + "\n  - ".join(errors))

        if self.threads > 0 and hasattr(self._lib, "codi_cpu_set_threads"):
            fn = self._lib.codi_cpu_set_threads
            fn.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            fn.restype = ctypes.c_int
            fn(self._handle, ctypes.c_int32(self.threads))

        self.has_verify_tokens = hasattr(self._lib, "codi_engine_verify_tokens")
        self._has_copy_last_logits = hasattr(self._lib, "codi_engine_copy_last_logits")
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

    def hardware_info(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name,
            "library": str(self.lib_path.name) if self.lib_path else ("mock" if self.mock else "unknown"),
            "model": self.model_name,
            "max_slots": self.max_slots,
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
        asst_suffix = "<|im_start|>assistant\n<think>\n\n</think>\n\n" if int(self.info.codi_k) > 0 else "<|im_start|>assistant\n"
        if has_snap and not sys_msgs and len(non_sys) == 1 and non_sys[0].get("role") == "user":
            user_text = non_sys[0].get("content", "").strip()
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
                content = m.get("content", "").strip()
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
                parts.append(f"{non_sys[0].get('content', '').strip()}<|im_end|>\n")
                non_sys = non_sys[1:]
        else:
            for m in sys_msgs:
                parts.append(f"<|im_start|>system\n{m.get('content', '').strip()}<|im_end|>\n")
        for m in non_sys:
            role = m.get("role", "user")
            content = m.get("content", "").strip()
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        parts.append(asst_suffix)
        return "".join(parts), False

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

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

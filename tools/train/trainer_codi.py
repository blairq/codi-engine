#!/usr/bin/env python3
"""Domain-agnostic PyTorch + PEFT LoRA trainer supporting SFT and real CODI.

Key capabilities:
  - Shared-prefix KV/GDN cache amortization (compute the shared system prefix once
    per step, reuse across micro-batches with exact gradient accumulation).
  - Real CODI (arXiv:2502.21074) with K continuous latent BPTT steps (`codi_steps > 0`)
    and decoupled Teacher -> Student backward (~40% lower peak VRAM, identical math).
  - Hybrid-model support (e.g., Qwen3.5 Gated DeltaNet + full attention) with
    layer-by-layer gradient checkpointing and optional pinned-RAM activation offload
    (`offload_ram` / `--a-ram`).
  - Fused chunked cross-entropy over frozen `lm_head` to avoid materializing full
    `[tokens, vocab]` logits in backward.
  - Single-GPU and multi-GPU (`torchrun` / FSDP2) with resumable checkpoints and
    linear `@@TP` progress reporting.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from .dataset import CorpusExample, detect_common_prefix, load_splits

STOPPED_RC = 3


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


@dataclass
class TrainConfig:
    base_model: str = "Qwen/Qwen3.5-4B"
    data_path: str = ""
    output_dir: str = ""
    language: str = "es"
    train_file: Optional[str] = None
    val_file: Optional[str] = None
    initial_adapter: Optional[str] = None
    resume: bool = False
    keep_checkpoints: bool = False
    save_every_min: float = 10.0

    # CODI & loss weighting
    codi_steps: int = 0
    codi_distill_weight: float = 1.0
    codi_teacher_weight: float = 1.0
    function_weight: float = 4.0
    per_example_norm: bool = True

    # Hyperparameters & LoRA
    epochs: float = 2.0
    lr: float = 2e-4
    lora_r: int = 32
    lora_alpha: Optional[int] = None
    lora_dropout: float = 0.05
    grad_clip: float = 1.0
    batch_size: int = 16
    eval_every: int = 100
    seed: int = 7
    max_steps: int = 0

    # Hardware & memory
    fsdp: bool = False
    micro_batch: int = 0
    weights_mode: str = "auto"  # "auto" | "full" | "sharded"
    four_bit: bool = False
    grad_checkpoint: bool = True
    fused_ce: bool = True
    offload_ram: bool = False
    use_chat_template: bool = False
    bake_tools: bool = True


# ---------------------------------------------------------------------------
# Self-contained hybrid cache, layer checkpointing, RAM offload & fused CE
# ---------------------------------------------------------------------------

_RECOMPUTE_STATE: dict[str, Any] = {"active": False, "record": None}
_RAM_OFFLOAD_STATE: dict[str, Any] = {"active": False, "buffers": {}}
_CACHE_ATTRS = (
    "conv_states",
    "recurrent_states",
    "has_previous_state",
    "is_conv_states_initialized",
    "is_recurrent_states_initialized",
    "keys",
    "values",
    "is_initialized",
)


def _is_hybrid(model) -> bool:
    types = getattr(getattr(model, "config", None), "layer_types", None)
    return bool(types) and "linear_attention" in types


def _is_linear_cache_layer(layer) -> bool:
    return hasattr(layer, "recurrent_states")


def _patch_hybrid_gdn() -> None:
    """Allow Qwen3.5 GatedDeltaNet layers to continue from cached prefix state with seq_len > 1."""
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q

    if getattr(q.Qwen3_5GatedDeltaNet, "_codi_prefix_patched", False):
        return
    import inspect
    orig_fwd = q.Qwen3_5GatedDeltaNet.forward
    if "cache" in inspect.signature(orig_fwd).parameters:
        def forward_native_oop(self, hidden_states, cache=None, attention_mask=None, **kwargs):
            if cache is not None and torch.is_grad_enabled() and hasattr(cache, "get_recurrent_state"):
                orig_get_rec = cache.get_recurrent_state
                orig_get_conv = getattr(cache, "get_conv_state", None)
                def _safe_get_rec(layer_idx, state_idx=0):
                    t = orig_get_rec(layer_idx, state_idx=state_idx)
                    return t.clone() if t is not None else None
                cache.get_recurrent_state = _safe_get_rec
                if orig_get_conv is not None:
                    def _safe_get_conv(layer_idx, state_idx=0):
                        t = orig_get_conv(layer_idx, state_idx=state_idx)
                        return t.clone() if t is not None else None
                    cache.get_conv_state = _safe_get_conv
                try:
                    return orig_fwd(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
                finally:
                    cache.get_recurrent_state = orig_get_rec
                    if orig_get_conv is not None:
                        cache.get_conv_state = orig_get_conv
            return orig_fwd(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
        q.Qwen3_5GatedDeltaNet.forward = forward_native_oop
        q.Qwen3_5GatedDeltaNet._codi_prefix_patched = True
        return

    def forward(self, hidden_states, cache_params=None, attention_mask=None):
        B, L, _ = hidden_states.shape
        layer_cache = cache_params.layers[self.layer_idx] if cache_params is not None else None
        cont = layer_cache is not None and L > 1 and cache_params.has_previous_state(self.layer_idx)
        if not cont:
            return orig_fwd(self, hidden_states, cache_params=cache_params, attention_mask=attention_mask)
        hidden_states = q.apply_mask_to_padding_states(hidden_states, attention_mask)
        mixed = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(B, L, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)
        K = self.conv_kernel_size
        prev = layer_cache.conv_states.to(mixed.dtype)
        x = torch.cat([prev[..., -(K - 1) :], mixed], dim=-1)
        conv = F.conv1d(x, self.conv1d.weight, self.conv1d.bias, groups=x.shape[1])
        mixed = F.silu(conv).transpose(1, 2)
        layer_cache.conv_states = x[..., -K:]
        query, key, value = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.reshape(B, L, -1, self.head_k_dim)
        key = key.reshape(B, L, -1, self.head_k_dim)
        value = value.reshape(B, L, -1, self.head_v_dim)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
        out, state = self.chunk_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=layer_cache.recurrent_states,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        layer_cache.recurrent_states = state
        out = self.norm(out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        return self.out_proj(out.reshape(B, L, -1))

    def forward_on_device(self, hidden_states, cache_params=None, attention_mask=None):
        with torch.cuda.device(hidden_states.device):
            return forward(self, hidden_states, cache_params=cache_params, attention_mask=attention_mask)

    q.Qwen3_5GatedDeltaNet.forward = forward_on_device
    q.Qwen3_5GatedDeltaNet._codi_prefix_patched = True

    try:
        import triton.runtime.autotuner as at

        if not getattr(at.Autotuner, "_codi_locked", False):
            lock = threading.RLock()
            orig_run = at.Autotuner.run

            def locked_run(self, *a, **kw):
                with lock:
                    return orig_run(self, *a, **kw)

            at.Autotuner.run = locked_run
            at.Autotuner._codi_locked = True
    except ImportError:
        pass


def _cache_repeat(kv, n: int) -> None:
    for c in kv.layers:
        if _is_linear_cache_layer(c):
            c.conv_states = c.conv_states.repeat_interleave(n, 0)
            c.recurrent_states = c.recurrent_states.repeat_interleave(n, 0)
            c.max_batch_size = n
        else:
            c.batch_repeat_interleave(n)


def _cache_to_tensors(kv) -> list:
    out = []
    for c in kv.layers:
        if _is_linear_cache_layer(c):
            out += [c.conv_states, c.recurrent_states]
        else:
            out += [c.keys, c.values]
    return out


def _tensors_to_cache(config, ts):
    from transformers import DynamicCache

    kv = DynamicCache(config=config)
    it = iter(ts)
    for c in kv.layers:
        a, b = next(it), next(it)
        if _is_linear_cache_layer(c):
            c.lazy_initialization(conv_states=a, recurrent_states=b)
            c.conv_states, c.recurrent_states = a, b
            c.has_previous_state = True
        else:
            c.update(a, b)
    return kv


def _snapshot_cache_layer(c) -> dict[str, Any]:
    return {k: getattr(c, k) for k in _CACHE_ATTRS if hasattr(c, k)}


def _restore_cache_layer(c, snap: dict[str, Any]) -> None:
    for k, v in snap.items():
        setattr(c, k, v)


class _RamBuffer:
    __slots__ = ("t", "device")

    def __init__(self, h, key):
        import torch

        self.device = h.device
        k = (key, tuple(h.shape), h.dtype)
        buf = _RAM_OFFLOAD_STATE["buffers"].get(k)
        if buf is None:
            buf = _RAM_OFFLOAD_STATE["buffers"][k] = torch.empty(h.shape, dtype=h.dtype, pin_memory=h.is_cuda)
        self.t = buf.copy_(h, non_blocking=True)

    def fetch(self):
        return self.t.to(self.device, non_blocking=True)


def _save_input(h, key):
    h = h.detach()
    return _RamBuffer(h, key) if _RAM_OFFLOAD_STATE["active"] else h


def _fetch_input(h):
    return h.fetch() if isinstance(h, _RamBuffer) else h


def _install_layer_checkpointing(model) -> int:
    import torch
    from torch.utils.checkpoint import checkpoint

    layers = [m for m in model.modules() if type(m).__name__.endswith("DecoderLayer")]
    for i, layer in enumerate(layers):
        attr = "_old_forward" if hasattr(layer, "_old_forward") else "forward"
        orig = getattr(layer, attr)
        idx = getattr(layer, "layer_idx", i)

        def wrapped(hidden_states, *a, _orig=orig, _idx=idx, _layer=layer, **kw):
            if _RECOMPUTE_STATE["record"] is not None:
                kv = kw.get("past_key_values")
                _RECOMPUTE_STATE["record"].append(
                    (
                        _layer,
                        _idx,
                        _save_input(hidden_states, _idx),
                        a,
                        kw,
                        _snapshot_cache_layer(kv.layers[_idx]) if kv is not None else None,
                    )
                )
                with torch.no_grad():
                    return _orig(hidden_states, *a, **kw)
            if not (_RECOMPUTE_STATE["active"] and torch.is_grad_enabled()):
                return _orig(hidden_states, *a, **kw)
            kv = kw.get("past_key_values")
            snap = _snapshot_cache_layer(kv.layers[_idx]) if kv is not None else None

            def fn(h):
                if snap is not None:
                    _restore_cache_layer(kv.layers[_idx], snap)
                return _orig(h, *a, **kw)

            return checkpoint(fn, hidden_states, use_reentrant=False)

        setattr(layer, attr, wrapped)
    return len(layers)


class _recomputing:
    def __enter__(self):
        _RECOMPUTE_STATE["active"] = True

    def __exit__(self, *exc):
        _RECOMPUTE_STATE["active"] = False


class _recording:
    def __enter__(self):
        _RECOMPUTE_STATE["record"] = []
        return _RECOMPUTE_STATE["record"]

    def __exit__(self, *exc):
        _RECOMPUTE_STATE["record"] = None


def _backward_by_layers(record, kv, grads) -> None:
    import torch

    g = None
    for layer, idx, h, a, kw, snap in reversed(record):
        _restore_cache_layer(kv.layers[idx], snap)
        x = _fetch_input(h).detach().requires_grad_(True)
        with torch.enable_grad():
            out = layer(x, *a, **kw)
        out = out[0] if isinstance(out, tuple) else out
        roots = [out]
        gs = [torch.zeros_like(out) if g is None else g.to(out.device)]
        c = kv.layers[idx]
        c_tensors = [c.conv_states, c.recurrent_states] if _is_linear_cache_layer(c) else [c.keys, c.values]
        for t, gt in zip(c_tensors, grads[2 * idx : 2 * idx + 2]):
            if gt is not None and t is not None and t.requires_grad:
                roots.append(t)
                gs.append(gt.to(t.device))
        torch.autograd.backward(roots, gs)
        g = x.grad
        del out, roots, gs, x


def _fused_ce_sum(h, lm_head, targets, weights=None, chunk: int = 512):
    """Chunked fused cross-entropy + dL/dh over a frozen bias-free lm_head."""
    import torch

    class _FusedCE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, h_in, w_in, t_in, pw_in):
            total = torch.zeros((), dtype=torch.float32, device=h_in.device)
            dh = torch.empty_like(h_in)
            for i in range(0, h_in.shape[0], chunk):
                lg = (h_in[i : i + chunk].to(w_in.dtype) @ w_in.t()).float()
                t = t_in[i : i + chunk]
                lse = torch.logsumexp(lg, dim=-1)
                ce = lse - lg.gather(1, t[:, None]).squeeze(1)
                lg.sub_(lse[:, None]).exp_()
                lg[torch.arange(t.shape[0], device=lg.device), t] -= 1
                if pw_in is not None:
                    pw = pw_in[i : i + chunk]
                    total += (ce * pw).sum()
                    lg.mul_(pw[:, None])
                else:
                    total += ce.sum()
                dh[i : i + chunk] = (lg.to(w_in.dtype) @ w_in).to(dh.dtype)
                del lg
            ctx.save_for_backward(dh)
            return total

        @staticmethod
        def backward(ctx, grad_out):
            (dh,) = ctx.saved_tensors
            return dh * grad_out.to(dh.dtype), None, None, None

    w = lm_head.weight
    if w.requires_grad or getattr(lm_head, "bias", None) is not None:
        raise ValueError("fused_ce requires frozen bias-free lm_head")
    pw = None if weights is None else weights.to(device=w.device, dtype=torch.float32)
    return _FusedCE.apply(h.to(w.device), w, targets.to(w.device), pw)


# ---------------------------------------------------------------------------
# FSDP2 & resumable state helpers
# ---------------------------------------------------------------------------

def _fsdp_shard(model, reshard_after_forward: Optional[bool] = None):
    import torch
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    layers = [m for m in inner.modules() if type(m).__name__.endswith("DecoderLayer")]
    if reshard_after_forward is None:
        nbytes = sum(p.numel() * p.element_size() for p in model.parameters())
        reshard_after_forward = nbytes > 0.35 * torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    for layer in layers:
        fully_shard(layer, mp_policy=mp, reshard_after_forward=reshard_after_forward)
    fully_shard(inner.model, mp_policy=mp)
    with torch.no_grad():
        inner.model(input_ids=torch.zeros((1, 1), dtype=torch.long, device=torch.cuda.current_device()))
    _fsdp_reshard_all(model)
    return inner.model, len(layers)


def _fsdp_reshard_all(model) -> None:
    from torch.distributed.fsdp import FSDPModule

    for m in model.modules():
        if isinstance(m, FSDPModule):
            m.reshard()


def _lora_full_state_dict(model):
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

    opts = StateDictOptions(full_state_dict=True, cpu_offload=True, ignore_frozen_params=True)
    return get_model_state_dict(model, options=opts)


def _save_resume_state(state_dir: Path, model, opt, extra: dict[str, Any], is_main: bool) -> None:
    import torch
    import torch.distributed as dist
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
        get_optimizer_state_dict,
    )

    opts = StateDictOptions(full_state_dict=True, cpu_offload=True, ignore_frozen_params=True)
    sd = get_model_state_dict(model, options=opts)
    osd = get_optimizer_state_dict(model, opt, options=opts)
    if is_main:
        state_dir.mkdir(parents=True, exist_ok=True)
        tmp = state_dir / "state.pt.tmp"
        torch.save({"model": sd, "opt": osd, **extra}, tmp)
        os.replace(tmp, state_dir / "state.pt")
    if dist.is_initialized():
        dist.barrier()


def _load_resume_state(state_dir: Path, model, opt) -> dict[str, Any]:
    import torch
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        set_model_state_dict,
        set_optimizer_state_dict,
    )

    opts = StateDictOptions(full_state_dict=True, cpu_offload=True, ignore_frozen_params=True)
    payload = torch.load(state_dir / "state.pt", map_location="cpu", weights_only=False)
    set_model_state_dict(model, payload.pop("model"), options=opts)
    set_optimizer_state_dict(model, opt, payload.pop("opt"), options=opts)
    return payload


# ---------------------------------------------------------------------------
# Multi-GPU supervisor (torchrun)
# ---------------------------------------------------------------------------

def _supervise_fsdp(cfg: TrainConfig) -> None:
    import torch

    n_gpus = torch.cuda.device_count()
    if n_gpus < 2:
        raise SystemExit("--fsdp requires at least 2 visible CUDA GPUs")
    state_dir = Path(cfg.output_dir).expanduser() / "state"
    oom_marker = state_dir / "oom"
    stop_file = Path(cfg.output_dir).expanduser() / "STOP"
    micro = cfg.micro_batch or 4

    cfg_dir = Path(cfg.output_dir).expanduser()
    cfg_dir.mkdir(parents=True, exist_ok=True)
    worker_cfg_path = cfg_dir / ".worker_config.json"

    for attempt in range(1, 6):
        worker_cfg = copy.deepcopy(cfg)
        worker_cfg.micro_batch = micro
        if (state_dir / "state.pt").exists() and (cfg.resume or attempt > 1):
            worker_cfg.resume = True
        worker_cfg_path.write_text(json.dumps(asdict(worker_cfg), indent=2), encoding="utf-8")

        torchrun_bin = Path(sys.executable).parent / "torchrun"
        cmd = [
            str(torchrun_bin),
            "--nproc_per_node",
            str(n_gpus),
            "--master_port",
            str(29500 + os.getpid() % 1000),
            "-m",
            "tools.train.trainer_codi",
            "--worker-config",
            str(worker_cfg_path),
        ]
        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "4")
        env.setdefault("PYTHONWARNINGS", "ignore::UserWarning")
        env.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")
        root_dir = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = f"{root_dir}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else root_dir

        proc = subprocess.Popen(cmd, start_new_session=True, env=env)
        try:
            rc = proc.wait()
        except KeyboardInterrupt:
            os.killpg(proc.pid, signal.SIGTERM)
            raise
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

        if rc == 0:
            worker_cfg_path.unlink(missing_ok=True)
            return
        if rc == STOPPED_RC or stop_file.exists():
            print("[supervisor] Stopped by request; not restarting.", flush=True)
            sys.exit(STOPPED_RC)
        if oom_marker.exists():
            oom_marker.unlink()
            micro = max(1, micro // 2)
            print(f"[supervisor] OOM detected; retrying with micro_batch={micro}", flush=True)
        else:
            print(f"[supervisor] Worker exited with rc={rc}; restarting from last checkpoint", flush=True)
    raise SystemExit("[supervisor] Failed after 5 attempts")


# ---------------------------------------------------------------------------
# Main training entry point
# ---------------------------------------------------------------------------

def train_lora(cfg: TrainConfig) -> Path:
    """Train a LoRA adapter (standard SFT or real CODI with K latent BPTT steps)."""
    out_dir = Path(cfg.output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    make_codi = int(cfg.codi_steps) > 0

    if cfg.fsdp and "LOCAL_RANK" not in os.environ:
        if not cfg.micro_batch:
            cfg.micro_batch = 4
        if not cfg.resume:
            (out_dir / "train_config.json").write_text(
                json.dumps({"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "config": asdict(cfg)}, indent=2),
                encoding="utf-8",
            )
        _supervise_fsdp(cfg)
        return out_dir

    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    if sys.platform == "linux" and "LOCAL_RANK" in os.environ:
        import ctypes

        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL)

    dist_on = "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1
    if dist_on:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1

    dev = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}")
    torch.cuda.set_device(dev)
    torch.manual_seed(cfg.seed)
    is_main = rank == 0

    def log(*a):
        if is_main:
            print(*a, flush=True)

    if is_main and not cfg.resume:
        (out_dir / "train_config.json").write_text(
            json.dumps({"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "config": asdict(cfg)}, indent=2),
            encoding="utf-8",
        )
        _tp("pasos=preparar,entrenar,guardar")
        _tp('fase=preparar detalle="Loading tokenizer, dataset, and base model"')
        _tp('hecho=0 total=3 unidad=pasos detalle="Loading corpus"')

    tok = AutoTokenizer.from_pretrained(cfg.base_model)
    train_ex, val_ex, tr_path, va_path = load_splits(
        cfg.data_path,
        prefer_codi=make_codi,
        train_file=cfg.train_file,
        val_file=cfg.val_file,
        tokenizer=tok,
        use_chat_template=cfg.use_chat_template,
        bake_tools=cfg.bake_tools,
    )
    if not train_ex:
        raise SystemExit("Training corpus is empty")

    # Detect shared prefix across train + val
    prefix_text = detect_common_prefix([ex.prompt for ex in train_ex + val_ex])
    ids_pre = tok(prefix_text, add_special_tokens=False).input_ids if prefix_text else []
    Lp = len(ids_pre)

    re_fn = re.compile(r"<function=([^>\n]+)>")
    empty_think_tail = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    open_think_tail = "<|im_end|>\n<|im_start|>assistant\n<think>\n"

    def _token_weights(comp_text: str, n_toks: int) -> list[float]:
        if cfg.function_weight == 1.0 and not cfg.per_example_norm:
            return [1.0] * n_toks
        w = [1.0] * n_toks
        if cfg.function_weight != 1.0 and n_toks > 0:
            w[0] = float(cfg.function_weight)
            m = re_fn.search(comp_text)
            if m:
                s0, s1 = m.span(1)
                enc = tok(comp_text, add_special_tokens=False, return_offsets_mapping=True)
                for j, (o0, o1) in enumerate(enc["offset_mapping"]):
                    if j < n_toks and o1 > s0 and o0 < s1:
                        w[j] = float(cfg.function_weight)
        if cfg.per_example_norm:
            tot = sum(w)
            if tot > 0:
                w = [x / tot for x in w]
        return w

    def _tokenize_split(examples: list[CorpusExample]):
        out = []
        dropped = 0
        for ex in examples:
            suf = ex.prompt[len(prefix_text) :] if Lp else ex.prompt
            a = tok(suf, add_special_tokens=False).input_ids
            b = tok(ex.completion, add_special_tokens=False).input_ids
            if not b:
                dropped += 1
                continue
            if Lp and tok(ex.prompt + ex.completion, add_special_tokens=False).input_ids != ids_pre + a + b:
                dropped += 1
                continue
            pw = _token_weights(ex.completion, len(b))
            if not make_codi:
                out.append((a + b, len(b), pw))
                continue
            codi_info = None
            if ex.think:
                if suf.endswith(empty_think_tail):
                    suf_open = suf[: -len(empty_think_tail)] + open_think_tail
                elif suf.endswith("<|im_start|>assistant\n"):
                    suf_open = suf + "<think>\n"
                else:
                    suf_open = suf
                a_th = tok(suf_open, add_special_tokens=False).input_ids
                th_ids = tok(ex.think + "\n</think>\n\n", add_special_tokens=False).input_ids
                codi_info = {
                    "u_len": len(a),
                    "t_ids": a_th + th_ids + b,
                    "t_n": len(th_ids) + len(b),
                    "t_anchor": len(a_th) + len(th_ids) - 1,
                }
            out.append((a + b, len(b), pw, codi_info))
        return out, dropped

    # Cache tokenized corpus next to the training file
    h_key = hashlib.sha256()
    h_key.update(tr_path.read_bytes())
    if va_path is not None and va_path.is_file():
        h_key.update(va_path.read_bytes())
    h_key.update(
        f"{cfg.base_model}|w={cfg.function_weight}|pe={cfg.per_example_norm}|codi={int(make_codi)}|Lp={Lp}".encode()
    )
    cache_key = h_key.hexdigest()[:16]
    cache_file = tr_path.parent / f".codi_tokens-{cache_key}.json"
    if cache_file.is_file():
        E, V, drop_e, drop_v = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        E, drop_e = _tokenize_split(train_ex)
        V, drop_v = _tokenize_split(val_ex)
        if is_main:
            tmp = cache_file.with_suffix(".tmp")
            tmp.write_text(json.dumps([E, V, drop_e, drop_v]), encoding="utf-8")
            os.replace(tmp, cache_file)

    if not E:
        raise SystemExit("No valid training examples remained after tokenization")
    if is_main:
        _tp(f'hecho=1 total=3 unidad=pasos detalle="Tokenized train={len(E)}, val={len(V)}, prefix={Lp} tok"')
    log(
        f"[data] prefix={Lp} tok · train={len(E)} · val={len(V)} · dropped={drop_e + drop_v} · "
        f"mode={'CODI K=' + str(cfg.codi_steps) if make_codi else 'SFT'}"
    )

    if cfg.four_bit:
        from transformers import BitsAndBytesConfig

        q4 = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            cfg.base_model, dtype=torch.bfloat16, attn_implementation="sdpa", quantization_config=q4, device_map={"": dev}
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            cfg.base_model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": dev}
        )
    model.config.use_cache = True
    hybrid = _is_hybrid(model)

    if make_codi and hybrid:
        try:
            from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule

            n_p = 0
            for m in model.modules():
                if hasattr(m, "recurrent_gated_delta_rule"):
                    m.recurrent_gated_delta_rule = torch_recurrent_gated_delta_rule
                    n_p += 1
            if n_p:
                log(f"[codi] Enabled full autograd BPTT on {n_p} GDN layers (torch_recurrent_gated_delta_rule)")
        except Exception as exc:
            log(f"[codi] Warning: could not patch torch_recurrent_gated_delta_rule: {exc}")

    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    if hybrid:
        _patch_hybrid_gdn()
        target_modules += ["in_proj_qkv", "in_proj_z", "out_proj"]

    lora_alpha = cfg.lora_alpha if cfg.lora_alpha is not None else cfg.lora_r
    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        target_modules=target_modules,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)

    if cfg.initial_adapter:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        sd_init = load_file(str(Path(cfg.initial_adapter).expanduser() / "adapter_model.safetensors"))
        set_peft_model_state_dict(model, sd_init)
        log(f"[lora] Loaded initial adapter from {cfg.initial_adapter} ({len(sd_init)} tensors)")

    if cfg.grad_checkpoint:
        n_ckpt = _install_layer_checkpointing(model)
        log(f"[mem] Layer-by-layer gradient checkpointing installed on {n_ckpt} layers")
        if cfg.offload_ram:
            _RAM_OFFLOAD_STATE["active"] = True
            log("[mem] Pinned-RAM activation offload enabled (--offload-ram / --a-ram)")

    trainable = [p for p in model.parameters() if p.requires_grad]
    for p in trainable:
        p.data = p.data.float()
    if dist_on:
        for p in trainable:
            dist.broadcast(p.data, 0)

    fsdp_root = None
    if cfg.fsdp:
        if not dist_on or cfg.four_bit or not cfg.grad_checkpoint:
            raise SystemExit("--fsdp requires >=2 GPUs, grad_checkpoint=True, and four_bit=False")
        wmode = cfg.weights_mode
        if wmode == "auto":
            nbytes = sum(p.numel() * p.element_size() for p in model.parameters())
            wmode = "full" if nbytes < 0.35 * torch.cuda.get_device_properties(dev).total_memory else "sharded"
        if wmode == "sharded":
            fsdp_root, n_sh = _fsdp_shard(model, reshard_after_forward=True)
            trainable = [p for p in model.parameters() if p.requires_grad]
            log(f"[fsdp] FSDP2 sharded {n_sh} layers across {world} GPUs")
        else:
            log(f"[fsdp] Full weights per GPU across {world} GPUs")

    use_fused_ce = cfg.fused_ce
    if use_fused_ce:
        lm_head = (model.get_base_model() if hasattr(model, "get_base_model") else model).lm_head
        if type(lm_head.weight) is not torch.nn.Parameter or lm_head.weight.requires_grad:
            use_fused_ce = False
            log("[mem] Fused CE disabled (lm_head is sharded or trainable); falling back to chunked CE")

    opt = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=0.01, fused=True)
    ids_pre_t = torch.tensor([ids_pre], device=dev) if Lp > 0 else None
    inner_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = inner_model.model

    if is_main:
        _tp('hecho=3 total=3 unidad=pasos detalle="Model ready"')
        _tp('resultado="ok preparar"')

    def _ce_from_hs(h_sel, t_sel, lm_head, w_sel=None, grad=True):
        if use_fused_ce and grad:
            return _fused_ce_sum(h_sel, lm_head, t_sel, weights=w_sel)
        total = torch.zeros((), dtype=torch.float32, device=lm_head.weight.device)
        for i in range(0, h_sel.shape[0], 512):
            lg = lm_head(h_sel[i : i + 512].to(lm_head.weight.device))
            if w_sel is not None:
                ce = F.cross_entropy(lg.float(), t_sel[i : i + 512].to(lg.device), reduction="none")
                total = total + (ce * w_sel[i : i + 512].to(lg.device)).sum()
            else:
                total = total + F.cross_entropy(lg.float(), t_sel[i : i + 512].to(lg.device), reduction="sum")
        return total

    def _clone_kv(kv_src):
        if hybrid:
            return _tensors_to_cache(model.config, _cache_to_tensors(kv_src))
        return copy.deepcopy(kv_src)

    def _codi_eval_or_loss(batch, grad=True, kv_given=None):
        lm_head = inner_model.lm_head
        K = max(1, int(cfg.codi_steps))
        ctx = _recomputing() if (cfg.grad_checkpoint and grad) else contextlib.nullcontext()
        with torch.autocast("cuda", dtype=torch.bfloat16), torch.set_grad_enabled(grad):
            if kv_given is not None:
                kv_base = kv_given
            elif Lp > 0:
                kv_base = DynamicCache(config=model.config)
                with ctx:
                    backbone(input_ids=ids_pre_t, past_key_values=kv_base, use_cache=True)
            else:
                kv_base = None

            total_loss = torch.zeros((), dtype=torch.float32, device=lm_head.weight.device)
            total_denom = torch.zeros((), dtype=torch.float32, device=lm_head.weight.device)

            for it in batch:
                s, n, w_list = it[0], it[1], it[2]
                cinfo = it[3] if len(it) > 3 else None
                u_len = len(s) - n

                kv_s = _clone_kv(kv_base) if kv_base is not None else DynamicCache(config=model.config)
                u_ids = torch.tensor([s[:u_len]], device=dev)
                pos_u = torch.arange(Lp, Lp + u_len, device=dev).unsqueeze(0)
                mask_u = torch.ones((1, Lp + u_len), dtype=torch.long, device=dev)
                with ctx:
                    hs_u = backbone(
                        input_ids=u_ids, attention_mask=mask_u, position_ids=pos_u, past_key_values=kv_s, use_cache=True
                    ).last_hidden_state
                h_cur = hs_u[:, -1:, :]
                cur_pos = Lp + u_len
                # Always run K CODI latent steps on the student (both tool calls and prose)
                for _ in range(K):
                    pos_k = torch.tensor([[cur_pos]], device=dev)
                    mask_k = torch.ones((1, cur_pos + 1), dtype=torch.long, device=dev)
                    with ctx:
                        h_cur = backbone(
                            inputs_embeds=h_cur, attention_mask=mask_k, position_ids=pos_k, past_key_values=kv_s, use_cache=True
                        ).last_hidden_state
                    cur_pos += 1
                h_stu_anchor = h_cur[:, 0, :]

                comp_ids = torch.tensor([s[u_len:]], device=dev)
                if n > 1:
                    pos_c = torch.arange(cur_pos, cur_pos + n - 1, device=dev).unsqueeze(0)
                    mask_c = torch.ones((1, cur_pos + n - 1), dtype=torch.long, device=dev)
                    with ctx:
                        hs_c = backbone(
                            input_ids=comp_ids[:, :-1], attention_mask=mask_c, position_ids=pos_c, past_key_values=kv_s, use_cache=True
                        ).last_hidden_state
                    h_pred = torch.cat([h_stu_anchor.unsqueeze(1), hs_c], dim=1)[0]
                else:
                    h_pred = h_stu_anchor.unsqueeze(0)
                del kv_s

                t_sel = comp_ids[0].to(h_pred.device)
                w_sel = torch.tensor(w_list, dtype=torch.float32, device=h_pred.device)
                l_stu = _ce_from_hs(h_pred, t_sel, lm_head, w_sel=w_sel, grad=grad)
                total_loss = total_loss + l_stu
                total_denom = total_denom + w_sel.sum().to(total_loss.device)

                if grad and cinfo is not None:
                    kv_t = _clone_kv(kv_base) if kv_base is not None else DynamicCache(config=model.config)
                    t_ids = cinfo["t_ids"]
                    t_n = cinfo["t_n"]
                    t_anchor = cinfo["t_anchor"]
                    ti = torch.tensor([t_ids], device=dev)
                    pos_t = torch.arange(Lp, Lp + len(t_ids), device=dev).unsqueeze(0)
                    mask_t = torch.ones((1, Lp + len(t_ids)), dtype=torch.long, device=dev)
                    with ctx:
                        hs_t = backbone(
                            input_ids=ti, attention_mask=mask_t, position_ids=pos_t, past_key_values=kv_t, use_cache=True
                        ).last_hidden_state[0]
                    del kv_t
                    h_t_sel = hs_t[len(t_ids) - t_n - 1 : len(t_ids) - 1]
                    y_t_sel = ti[0, len(t_ids) - t_n :].to(h_t_sel.device)
                    w_t = torch.full((t_n,), 1.0 / max(1, t_n), dtype=torch.float32, device=h_t_sel.device)
                    l_tea = _ce_from_hs(h_t_sel, y_t_sel, lm_head, w_sel=w_t, grad=True)
                    h_tea_anchor = hs_t[t_anchor].detach()
                    l_dist = F.smooth_l1_loss(
                        h_stu_anchor.float().to(lm_head.weight.device),
                        h_tea_anchor.float().to(lm_head.weight.device),
                    )
                    total_loss = total_loss + cfg.codi_teacher_weight * l_tea + cfg.codi_distill_weight * l_dist
            return total_loss, total_denom

    def _codi_micro_step(sub, leaves, scale):
        """Decoupled Teacher -> Student backward for real CODI (identical math, ~40% lower VRAM)."""
        lm_head = inner_model.lm_head
        K = max(1, int(cfg.codi_steps))
        ctx = _recomputing() if cfg.grad_checkpoint else contextlib.nullcontext()
        scale_dev = scale.to(lm_head.weight.device)
        total_sum = torch.zeros((), dtype=torch.float32, device=lm_head.weight.device)

        for it in sub:
            s, n, w_list = it[0], it[1], it[2]
            cinfo = it[3] if len(it) > 3 else None
            u_len = len(s) - n
            h_tea_anchor = None

            # 1) Teacher branch first: backward immediately and free graph
            if cinfo is not None:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    kv_t = _tensors_to_cache(model.config, leaves) if leaves is not None else DynamicCache(config=model.config)
                    t_ids = cinfo["t_ids"]
                    t_n = cinfo["t_n"]
                    t_anchor = cinfo["t_anchor"]
                    ti = torch.tensor([t_ids], device=dev)
                    pos_t = torch.arange(Lp, Lp + len(t_ids), device=dev).unsqueeze(0)
                    mask_t = torch.ones((1, Lp + len(t_ids)), dtype=torch.long, device=dev)
                    with ctx:
                        hs_t = backbone(
                            input_ids=ti, attention_mask=mask_t, position_ids=pos_t, past_key_values=kv_t, use_cache=True
                        ).last_hidden_state[0]
                    del kv_t
                    h_tea_anchor = hs_t[t_anchor].detach().clone()
                    h_t_sel = hs_t[len(t_ids) - t_n - 1 : len(t_ids) - 1]
                    y_t_sel = ti[0, len(t_ids) - t_n :].to(h_t_sel.device)
                    w_t = torch.full((t_n,), 1.0 / max(1, t_n), dtype=torch.float32, device=h_t_sel.device)
                    l_tea = _ce_from_hs(h_t_sel, y_t_sel, lm_head, w_sel=w_t, grad=True)
                    total_sum = total_sum + cfg.codi_teacher_weight * l_tea.detach()
                (cfg.codi_teacher_weight * l_tea * scale_dev).backward()
                del hs_t, h_t_sel, y_t_sel, w_t, l_tea

            # 2) Student branch with K latent BPTT steps + Smooth-L1 distillation
            with torch.autocast("cuda", dtype=torch.bfloat16):
                kv_s = _tensors_to_cache(model.config, leaves) if leaves is not None else DynamicCache(config=model.config)
                u_ids = torch.tensor([s[:u_len]], device=dev)
                pos_u = torch.arange(Lp, Lp + u_len, device=dev).unsqueeze(0)
                mask_u = torch.ones((1, Lp + u_len), dtype=torch.long, device=dev)
                with ctx:
                    hs_u = backbone(
                        input_ids=u_ids, attention_mask=mask_u, position_ids=pos_u, past_key_values=kv_s, use_cache=True
                    ).last_hidden_state
                h_cur = hs_u[:, -1:, :]
                del hs_u
                cur_pos = Lp + u_len
                # Always run K CODI latent steps on the student (both tool calls and prose)
                for _ in range(K):
                    pos_k = torch.tensor([[cur_pos]], device=dev)
                    mask_k = torch.ones((1, cur_pos + 1), dtype=torch.long, device=dev)
                    with ctx:
                        h_cur = backbone(
                            inputs_embeds=h_cur, attention_mask=mask_k, position_ids=pos_k, past_key_values=kv_s, use_cache=True
                        ).last_hidden_state
                    cur_pos += 1
                h_stu_anchor = h_cur[:, 0, :]

                comp_ids = torch.tensor([s[u_len:]], device=dev)
                if n > 1:
                    pos_c = torch.arange(cur_pos, cur_pos + n - 1, device=dev).unsqueeze(0)
                    mask_c = torch.ones((1, cur_pos + n - 1), dtype=torch.long, device=dev)
                    with ctx:
                        hs_c = backbone(
                            input_ids=comp_ids[:, :-1], attention_mask=mask_c, position_ids=pos_c, past_key_values=kv_s, use_cache=True
                        ).last_hidden_state
                    h_pred = torch.cat([h_stu_anchor.unsqueeze(1), hs_c], dim=1)[0]
                    del hs_c
                else:
                    h_pred = h_stu_anchor.unsqueeze(0)
                del kv_s

                t_sel = comp_ids[0].to(h_pred.device)
                w_sel = torch.tensor(w_list, dtype=torch.float32, device=h_pred.device)
                l_stu = _ce_from_hs(h_pred, t_sel, lm_head, w_sel=w_sel, grad=True)
                loss_s = l_stu
                if h_tea_anchor is not None:
                    l_dist = F.smooth_l1_loss(
                        h_stu_anchor.float().to(lm_head.weight.device),
                        h_tea_anchor.float().to(lm_head.weight.device),
                    )
                    loss_s = loss_s + cfg.codi_distill_weight * l_dist
                total_sum = total_sum + loss_s.detach()
            (loss_s * scale_dev).backward()
            del h_cur, h_stu_anchor, h_pred, l_stu, loss_s
        return total_sum

    def _sft_loss(batch, grad=True, kv_given=None):
        if make_codi and (grad or any(len(it) > 3 and it[3] is not None for it in batch)):
            return _codi_eval_or_loss(batch, grad=grad, kv_given=kv_given)
        ctx = _recomputing() if (cfg.grad_checkpoint and grad) else contextlib.nullcontext()
        with torch.autocast("cuda", dtype=torch.bfloat16), torch.set_grad_enabled(grad):
            if kv_given is not None:
                kv = kv_given
            elif Lp > 0:
                kv = DynamicCache(config=model.config)
                with ctx:
                    backbone(input_ids=ids_pre_t, past_key_values=kv, use_cache=True)
            else:
                kv = None
            if kv is not None:
                if hybrid:
                    _cache_repeat(kv, len(batch))
                else:
                    kv.batch_repeat_interleave(len(batch))

            L = max(len(it[0]) for it in batch)
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
            ids = torch.full((len(batch), L), pad_id, device=dev)
            mask = torch.zeros((len(batch), Lp + L), dtype=torch.long, device=dev)
            if Lp > 0:
                mask[:, :Lp] = 1
            labels = torch.full((len(batch), L), -100, device=dev)
            weights = torch.zeros((len(batch), L), dtype=torch.float32, device=dev)
            for i, it in enumerate(batch):
                s, n, w_list = it[0], it[1], it[2]
                ids[i, : len(s)] = torch.tensor(s, device=dev)
                mask[i, Lp : Lp + len(s)] = 1
                labels[i, len(s) - n - 1 : len(s) - 1] = torch.tensor(s[len(s) - n :], device=dev)
                weights[i, len(s) - n - 1 : len(s) - 1] = torch.tensor(w_list, dtype=torch.float32, device=dev)
            pos = torch.arange(Lp, Lp + L, device=dev).unsqueeze(0).expand(len(batch), -1)
            with ctx:
                hs = backbone(
                    input_ids=ids,
                    attention_mask=mask,
                    position_ids=pos,
                    past_key_values=kv,
                    use_cache=kv is not None,
                ).last_hidden_state
            sel = labels != -100
            h_sel = hs[sel]
            t_sel = labels.to(hs.device)[sel]
            w_sel = weights.to(hs.device)[sel]
            denom = w_sel.sum()
            total = _ce_from_hs(h_sel, t_sel, inner_model.lm_head, w_sel=w_sel, grad=grad)
            return total, denom.to(total.device)

    def _amortized_step(batch, micro: int):
        rec = None
        leaves = None
        kv0 = None
        ts = None
        if Lp > 0:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                kv0 = DynamicCache(config=model.config)
                if cfg.grad_checkpoint:
                    with _recording() as rec:
                        backbone(input_ids=ids_pre_t, past_key_values=kv0, use_cache=True)
                else:
                    backbone(input_ids=ids_pre_t, past_key_values=kv0, use_cache=True)
            ts = _cache_to_tensors(kv0)
            leaves = [t.detach().requires_grad_(t.is_floating_point()) for t in ts]

        n_total = torch.tensor(float(sum(sum(it[2]) for it in batch)), device=dev)
        if dist_on:
            dist.all_reduce(n_total)
        total_sum = torch.zeros((), dtype=torch.float32, device=dev)

        if fsdp_root is not None:
            fsdp_root.set_requires_gradient_sync(False)

        for i in range(0, len(batch), micro):
            sub = batch[i : i + micro]
            if make_codi:
                s_val = _codi_micro_step(sub, leaves, world / n_total)
                total_sum = total_sum + s_val.detach().to(dev)
            else:
                kv = _tensors_to_cache(model.config, leaves) if leaves is not None else None
                s_val, _ = _sft_loss(sub, grad=True, kv_given=kv)
                (s_val / n_total.to(s_val.device) * world).backward()
                total_sum = total_sum + s_val.detach().to(dev)

        if fsdp_root is not None:
            fsdp_root.set_requires_gradient_sync(True)

        if rec is not None and leaves is not None:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _backward_by_layers(rec, kv0, [h.grad for h in leaves])
        elif ts is not None and leaves is not None:
            pairs = [(t, h.grad) for t, h in zip(ts, leaves) if h.grad is not None and t.requires_grad]
            if pairs:
                torch.autograd.backward([t for t, _ in pairs], [g for _, g in pairs])

        return total_sum, n_total

    def _prefix_no_grad():
        if Lp == 0:
            return None
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            kv0 = DynamicCache(config=model.config)
            backbone(input_ids=ids_pre_t, past_key_values=kv0, use_cache=True)
            return _cache_to_tensors(kv0)

    def _evaluate() -> float:
        model.eval()
        aligned = V[: (len(V) // world) * world] if len(V) >= world else V
        mine = aligned[rank::world] if len(aligned) >= world else V
        acc = torch.zeros(2, device=dev)
        step_sz = max(1, 2 * cfg.micro_batch) if cfg.micro_batch else 16
        ts_pre = _prefix_no_grad()
        with torch.no_grad():
            for i in range(0, len(mine), step_sz):
                kv = _tensors_to_cache(model.config, ts_pre) if ts_pre is not None else None
                a, b = _sft_loss(mine[i : i + step_sz], grad=False, kv_given=kv)
                acc += torch.stack([a.detach().float(), b.float()]).to(dev)
        if dist_on:
            dist.all_reduce(acc)
        if fsdp_root is not None:
            _fsdp_reshard_all(model)
        model.train()
        return (acc[0] / acc[1].clamp(min=1e-6)).item()

    def _save_adapter(dest: Path, sd=None):
        sd = sd if sd is not None else _lora_full_state_dict(model)
        if is_main:
            dest.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(dest), state_dict=sd)
            tok.save_pretrained(str(dest))
            if make_codi:
                (dest / "codi.json").write_text(
                    json.dumps(
                        {
                            "make_codi": True,
                            "codi_steps": cfg.codi_steps,
                            "codi_pasos": cfg.codi_steps,
                            "codi_distill_weight": cfg.codi_distill_weight,
                            "codi_teacher_weight": cfg.codi_teacher_weight,
                            "language": cfg.language,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
        return sd

    steps_per_epoch = max(1, len(E) // cfg.batch_size)
    total_steps = cfg.max_steps if cfg.max_steps > 0 else max(1, int(steps_per_epoch * cfg.epochs))
    warmup_steps = max(1, int(0.05 * total_steps))

    def _lr_at(step: int) -> float:
        if step < warmup_steps:
            return cfg.lr * (step + 1) / warmup_steps
        return cfg.lr * 0.5 * (1.0 + math.cos(math.pi * (step - warmup_steps) / max(1, total_steps - warmup_steps)))

    rnd = random.Random(cfg.seed)
    order: list[int] = []
    best_val, best_step = float("inf"), -1
    saved_ckpts: list[Path] = []
    best_sd = None
    state_dir = out_dir / "state"
    stop_file = out_dir / "STOP"

    plan = {
        "cache_key": cache_key,
        "base_model": cfg.base_model,
        "batch_size": cfg.batch_size,
        "epochs": cfg.epochs,
        "lr": cfg.lr,
        "lora_r": cfg.lora_r,
        "lora_dropout": cfg.lora_dropout,
        "grad_clip": cfg.grad_clip,
        "seed": cfg.seed,
        "total_steps": total_steps,
        "world": world,
        "codi_steps": cfg.codi_steps,
    }

    start_step, prev_secs = 0, 0.0
    if cfg.resume and (state_dir / "state.pt").is_file():
        st = _load_resume_state(state_dir, model, opt)
        if st.get("plan") != plan:
            raise SystemExit(f"--resume: saved plan differs from current config")
        start_step = st["step"]
        order = st["order"]
        prev_secs = st["seconds"]
        rnd.setstate(st["rnd"])
        best_val = st["best_val"]
        best_step = st["best_step"]
        best_sd = st["best_sd"]
        saved_ckpts = [Path(p) for p in st["saved_ckpts"]]
        log(f"[resume] Resuming at step {start_step + 1}/{total_steps} (best={best_val:.4f} @ {best_step})")

    def _save_state(done_step: int) -> None:
        _save_resume_state(
            state_dir,
            model,
            opt,
            {
                "plan": plan,
                "step": done_step,
                "order": order,
                "rnd": rnd.getstate(),
                "seconds": prev_secs + time.time() - t0,
                "best_val": best_val,
                "best_step": best_step,
                "best_sd": best_sd,
                "saved_ckpts": [str(p) for p in saved_ckpts],
            },
            is_main,
        )

    t0 = time.time()
    t_state = time.time()
    model.train()
    if is_main:
        _tp(f'fase=entrenar detalle="Training {total_steps} steps (batch={cfg.batch_size}, lr={cfg.lr})"')
        _tp(f'hecho={start_step} total={total_steps} unidad=pasos detalle="Starting"')

    for step in range(start_step, total_steps):
        if len(order) < cfg.batch_size:
            order = list(range(len(E)))
            rnd.shuffle(order)
            while len(order) < cfg.batch_size:
                order.extend(range(len(E)))
        batch_ids = order[: cfg.batch_size]
        order = order[cfg.batch_size :]
        batch_ids = sorted(batch_ids, key=lambda i: -len(E[i][0]))
        mine = [
            E[i]
            for k, i in enumerate(batch_ids)
            if (k % world if (k // world) % 2 == 0 else world - 1 - k % world) == rank
        ]
        for g in opt.param_groups:
            g["lr"] = _lr_at(step)

        use_amortized = make_codi or cfg.fsdp or (cfg.micro_batch and cfg.micro_batch < len(mine))
        if use_amortized:
            micro = cfg.micro_batch or len(mine)
            while True:
                try:
                    loss_sum, n_tot = _amortized_step(mine, micro)
                    break
                except torch.OutOfMemoryError:
                    if cfg.fsdp:
                        state_dir.mkdir(parents=True, exist_ok=True)
                        (state_dir / "oom").write_text(str(micro), encoding="utf-8")
                        os._exit(STOPPED_RC)
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    if micro <= 1:
                        raise
                    micro = max(1, micro // 2)
                    log(f"[mem] Step {step + 1}: OOM, retrying with micro_batch={micro}")
        else:
            loss_sum, n_loc = _sft_loss(mine, grad=True)
            n_tot = n_loc.float()
            if dist_on:
                dist.all_reduce(n_tot)
            (loss_sum / n_tot * world).backward()

        if dist_on and fsdp_root is None:
            for p in trainable:
                if p.grad is not None:
                    dist.all_reduce(p.grad)
                    p.grad /= world
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)

        if is_main and ((step + 1) % 10 == 0 or step + 1 == total_steps):
            dt = time.time() - t0
            done = step + 1 - start_step
            loss_v = (loss_sum / n_tot.clamp(min=1e-6) * world).item()
            s_per_step = dt / max(1, done)
            eta_min = s_per_step * (total_steps - step - 1) / 60.0
            print(
                f"step {step + 1}/{total_steps} · loss {loss_v:.4f} · {s_per_step:.2f} s/step · ETA {eta_min:.1f} min",
                flush=True,
            )
            _tp(
                f'hecho={step + 1} total={total_steps} unidad=pasos '
                f'detalle="loss {loss_v:.4f} · {s_per_step:.2f} s/step"'
            )

        if (step + 1) % cfg.eval_every == 0 or step + 1 == total_steps:
            val_loss = _evaluate()
            log(f"  eval step {step + 1}: val_loss={val_loss:.4f}")
            if is_main:
                _tp(f'resultado="ok eval step {step + 1}: val {val_loss:.4f}"')
            cp_dir = out_dir / f"checkpoint-{step + 1}"
            sd = _save_adapter(cp_dir)
            saved_ckpts.append(cp_dir)
            if val_loss < best_val:
                best_val, best_step = val_loss, step + 1
                best_sd = sd if is_main else None
            if is_main and not cfg.keep_checkpoints:
                for c in saved_ckpts[:-2]:
                    if c.name != f"checkpoint-{best_step}" and c.exists():
                        shutil.rmtree(c)
            _save_state(step + 1)
            t_state = time.time()

        if (step + 1) % 10 == 0 and step + 1 < total_steps:
            flags = torch.tensor(
                [float(time.time() - t_state > cfg.save_every_min * 60.0), float(stop_file.exists())],
                device=dev,
            )
            if dist_on:
                dist.broadcast(flags, 0)
            do_save, do_stop = bool(flags[0].item()), bool(flags[1].item())
            if do_save or do_stop:
                _save_state(step + 1)
                t_state = time.time()
            if do_stop:
                log(f"[stop] Stopped by request at step {step + 1}")
                if dist_on:
                    dist.barrier()
                    dist.destroy_process_group()
                sys.exit(STOPPED_RC)

    if is_main:
        _tp('fase=guardar detalle="Saving best LoRA adapter"')
        _save_adapter(out_dir, sd=best_sd)
        _tp('hecho=1 total=1 unidad=adaptadores detalle="Saved best adapter"')
        _tp(f'resultado="ok train: best step {best_step} (val {best_val:.4f})"')
        print(
            f"[train] Done: best_step={best_step} (val={best_val:.4f}) · "
            f"{(prev_secs + time.time() - t0) / 60:.1f} min · {out_dir}",
            flush=True,
        )

    if dist_on:
        dist.barrier()
        dist.destroy_process_group()
    return out_dir


def _main_worker() -> int:
    ap = argparse.ArgumentParser(description="Internal torchrun worker entry point for trainer_codi.")
    ap.add_argument("--worker-config", required=True, help="Path to serialized TrainConfig JSON.")
    args = ap.parse_args()
    raw = json.loads(Path(args.worker_config).read_text(encoding="utf-8"))
    cfg = TrainConfig(**raw)
    train_lora(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main_worker())

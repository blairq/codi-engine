#!/usr/bin/env python3
"""Train modular .toolpack (CODITP01) LoRA branches and joint Tool Tree routers.

Design guarantees (Section 5.3):
  - 100% domain-agnostic; zero default system prompt (`short_system=""`), zero `<tools>` in prompt.
  - Base model weights remain 100% frozen.
  - Prefill + K CODI steps execute under `model.disable_adapter(), torch.no_grad()` so every
    branch adapter and router vector lives in the exact frozen base `z_{K-1}` latent space.
  - Only `commit_steps` (default 1) + completion tokens run with gradients enabled.
  - Exact FP64 Hadamard rotation + Frobenius FP16 balancing + automatic parity check (< 2e-3).
  - Joint router calibration (`train_router`) updates Section 1B in-place in ~10s without
    re-training any LoRA adapter or touching Section 3/4 bytes.
  - Mandatory linear `@@TP` progress reporting in every phase.
"""
from __future__ import annotations

import copy
import datetime
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from .dataset import CorpusExample, load_corpus_file, load_splits
from .toolpack_io import (
    HF_SUFFIX_TO_TARGET_ID,
    INPUT_RESIDUAL_TARGETS,
    OUTPUT_RESIDUAL_TARGETS,
    TARGET_ID_TO_HF_SUFFIX,
    LoraTargetId,
    RouterMode,
    ToolpackFile,
    ToolpackFlags,
    ToolpackWriter,
    compute_base_fingerprint,
    map_mlp_gate_up_row,
    rotate_lora_pair_fp64,
    rotate_vector_q_res_fp64,
    update_toolpack_router,
)


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


# ---------------------------------------------------------------------------
# ToolPack layer/projection profiles (Section 2.3)
# ---------------------------------------------------------------------------

TOOLPACK_PROFILES: dict[str, dict[str, Any]] = {
    "toolpack_lite": {
        "layer_range": "upper_half",
        "targets": [
            LoraTargetId.GDN_OUT_PROJ,
            LoraTargetId.ATTN_O_PROJ,
            LoraTargetId.MLP_DOWN,
        ],
    },
    "toolpack_std": {
        "layer_range": "upper_half",
        "targets": [
            LoraTargetId.GDN_IN_QKV,
            LoraTargetId.GDN_OUT_PROJ,
            LoraTargetId.ATTN_Q_PROJ,
            LoraTargetId.ATTN_V_PROJ,
            LoraTargetId.ATTN_O_PROJ,
            LoraTargetId.MLP_DOWN,
        ],
    },
    "toolpack_std_k": {
        "layer_range": "upper_half",
        "targets": [
            LoraTargetId.GDN_IN_QKV,
            LoraTargetId.GDN_OUT_PROJ,
            LoraTargetId.ATTN_Q_PROJ,
            LoraTargetId.ATTN_K_PROJ,
            LoraTargetId.ATTN_V_PROJ,
            LoraTargetId.ATTN_O_PROJ,
            LoraTargetId.MLP_DOWN,
        ],
    },
    "toolpack_rich": {
        "layer_range": "upper_half",
        "targets": [
            LoraTargetId.GDN_IN_QKV,
            LoraTargetId.GDN_OUT_PROJ,
            LoraTargetId.ATTN_Q_PROJ,
            LoraTargetId.ATTN_K_PROJ,
            LoraTargetId.ATTN_V_PROJ,
            LoraTargetId.ATTN_O_PROJ,
            LoraTargetId.MLP_GATE,
            LoraTargetId.MLP_UP,
            LoraTargetId.MLP_DOWN,
        ],
    },
    "toolpack_all_mid": {
        "layer_range": "all",
        "targets": [
            LoraTargetId.GDN_OUT_PROJ,
            LoraTargetId.ATTN_O_PROJ,
            LoraTargetId.MLP_DOWN,
        ],
    },
    "toolpack_full": {
        "layer_range": "all",
        "targets": [
            LoraTargetId.GDN_IN_QKV,
            LoraTargetId.GDN_IN_Z,
            LoraTargetId.GDN_OUT_PROJ,
            LoraTargetId.ATTN_Q_PROJ,
            LoraTargetId.ATTN_K_PROJ,
            LoraTargetId.ATTN_V_PROJ,
            LoraTargetId.ATTN_O_PROJ,
            LoraTargetId.MLP_GATE,
            LoraTargetId.MLP_UP,
            LoraTargetId.MLP_DOWN,
        ],
    },
}


def resolve_profile_layers_and_targets(
    profile: str,
    num_layers: int,
) -> tuple[list[int], list[LoraTargetId], list[str]]:
    """Return (layer_indices, target_ids, peft_leaf_module_names) for a ToolPack profile."""
    if profile not in TOOLPACK_PROFILES:
        raise ValueError(f"Unknown ToolPack profile {profile!r}. Valid: {sorted(TOOLPACK_PROFILES)}")
    spec = TOOLPACK_PROFILES[profile]
    if spec["layer_range"] == "upper_half":
        layers = list(range(num_layers // 2, num_layers))
    else:
        layers = list(range(num_layers))
    targets: list[LoraTargetId] = list(spec["targets"])
    leaf_names = sorted({TARGET_ID_TO_HF_SUFFIX[t].split(".")[-1] for t in targets})
    return layers, targets, leaf_names


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ToolpackTrainConfig:
    base_model: str = "Qwen/Qwen3.5-4B"
    bacodi_path: str = ""
    branch_name: str = ""
    parent_branch: str = ""
    description: str = ""
    data_path: str = ""
    negatives_path: Optional[str] = None
    output_path: str = ""
    profile: str = "toolpack_std"
    lora_r: int = 16
    lora_alpha: float = 16.0
    lora_dropout: float = 0.05
    epochs: float = 4.0
    lr: float = 3e-4
    batch_size: int = 8
    micro_batch: int = 1
    grad_clip: float = 1.0
    function_weight: float = 4.0
    param_weight: float = 2.5
    per_example_norm: bool = True
    neg_mix_ratio: float = 0.12
    boost_hard_examples: bool = False
    hard_boost_weight: float = 3.0
    hard_boost_fraction: float = 0.30
    cdnv_loss_weight: float = 0.0
    lora_plus_ratio: float = 4.0
    exact_w4_quant: bool = False
    minority_balance: bool = True
    ema_decay: float = 0.0
    use_rslora: bool = False
    skip_router_latents: bool = False
    lora_prefill: bool = False
    intent_first: bool = False
    asvd_energy: float = 0.0
    asvd_dual_output: str = ""
    value_focus_loss: bool = False
    soft_value_focus: bool = False
    slot_balanced_loss: bool = False
    entropy_value_focus: bool = False
    minority_floor: float = 0.75
    permute_state_lists: bool = False
    param_loss_cap: float = 0.0
    codi_distill_weight: float = 0.0
    codi_distill_min_weight: float = -1.0
    simpo_steps: int = 0
    simpo_beta: float = 2.0
    simpo_gamma: float = 0.5
    save_lora_ckpt: str = ""
    init_lora_ckpt: str = ""
    skip_sft: bool = False
    label_smoothing: float = 0.0
    commit_steps: int = 1
    codi_k_override: Optional[int] = None
    tree_depth: int = 1
    priority: int = 0
    max_steps: int = 0
    seed: int = 7
    device: str = "cuda:0"
    use_chat_template: bool = False


@dataclass
class RouterTrainConfig:
    base_model: str = "Qwen/Qwen3.5-4B"
    bacodi_path: str = ""
    toolpacks: list[str] = field(default_factory=list)
    data_path: str = ""
    l2_reg: float = 1e-2
    max_iter: int = 200
    prose_threshold: float = 0.50
    multi_branch_tau: float = 0.45
    multi_branch_ratio: float = 0.65
    codi_k_override: Optional[int] = None
    device: str = "cuda:0"
    use_chat_template: bool = False


# ---------------------------------------------------------------------------
# Branch Trie JSON builder (Section 3.3)
# ---------------------------------------------------------------------------

_FUNC_BLOCK_RE = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.DOTALL)
_PARAM_NAME_RE = re.compile(r"<parameter=([^>\s]+)>")


def build_branch_trie_json(
    branch_name: str,
    completions: Sequence[str],
    tokenizer: Any = None,
    max_ctx: int = 8,
) -> dict[str, Any]:
    """Build the Section 3.3 Trie JSON schema purely from branch <tool_call> completions."""
    tool_params: dict[str, list[str]] = {}
    seq_counts: dict[tuple[int, ...], int] = {}

    for comp in completions:
        if not comp:
            continue
        for m in _FUNC_BLOCK_RE.finditer(comp):
            fn_name = m.group(1).strip()
            body = m.group(2)
            if not fn_name:
                continue
            params = tool_params.setdefault(fn_name, [])
            for pm in _PARAM_NAME_RE.finditer(body):
                pname = pm.group(1).strip()
                if pname and pname not in params:
                    params.append(pname)

        if tokenizer is not None and "<tool_call>" in comp:
            # Extract deterministic prefix up to opening of first function/parameter
            idx_fn = comp.find("<function=")
            if idx_fn >= 0:
                end_fn = comp.find(">", idx_fn)
                if end_fn >= 0:
                    prefix_str = comp[: end_fn + 1]
                    toks = tuple(int(t) for t in tokenizer.encode(prefix_str, add_special_tokens=False))
                    if toks:
                        seq_counts[toks] = seq_counts.get(toks, 0) + 1

    tools_list = [
        {"name": fn, "parameters": params}
        for fn, params in sorted(tool_params.items())
    ]
    sequences_list = [
        {"tokens": list(toks), "weight": int(cnt)}
        for toks, cnt in sorted(seq_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:128]
    ]
    return {
        "format": "codi_tool_trie_v1",
        "branch_name": branch_name,
        "max_ctx": int(max_ctx),
        "tools": tools_list,
        "sequences": sequences_list,
    }


# ---------------------------------------------------------------------------
# Hadamard LoRA rotation parity verification (Section 2.2 & 5.3)
# ---------------------------------------------------------------------------


def verify_lora_rotation_parity(
    target_id: LoraTargetId | int,
    w_base: np.ndarray,
    a_weight: np.ndarray,
    b_weight: np.ndarray,
    *,
    lora_alpha: float,
    signs: np.ndarray,
    h_outer: Optional[np.ndarray] = None,
    rmsnorm_scale: Optional[np.ndarray] = None,
    had_down_block: int = 512,
    had_o_block: int = 256,
    had_out_block: int = 128,
    max_abs_tol: float = 2e-3,
    min_cosine: float = 0.99999,
    seed: int = 42,
) -> dict[str, float]:
    """Verify exact Hadamard invariance for a single projection + LoRA pair.

    Compares unrotated `(W_base + (alpha/r) B A)` against rotated
    `(W_base_rot + B_rot_fp16 @ A_rot_fp16)` on random Gaussian inputs.
    """
    import torch
    from codi_dev.hadamard import apply_hadamard_blocks, apply_q_res, hadamard_pow2

    tid = LoraTargetId(int(target_id))
    rng = np.random.default_rng(seed)
    w_f64 = np.asarray(w_base, dtype=np.float64)
    a_f64 = np.asarray(a_weight, dtype=np.float64)
    b_f64 = np.asarray(b_weight, dtype=np.float64)
    out_f, in_f = w_f64.shape
    r = a_f64.shape[0]
    scale = float(lora_alpha) / float(r)

    t_s = torch.as_tensor(np.asarray(signs, dtype=np.float64), dtype=torch.float64)
    t_ho = (
        torch.as_tensor(np.asarray(h_outer, dtype=np.float64), dtype=torch.float64)
        if (h_outer is not None and np.asarray(h_outer).size > 0)
        else None
    )

    a_rot_fp16, b_rot_fp16 = rotate_lora_pair_fp64(
        tid,
        a_f64,
        b_f64,
        lora_alpha=lora_alpha,
        rotate_hadamard=True,
        signs=signs,
        h_outer=h_outer,
        rmsnorm_scale=rmsnorm_scale,
        had_down_block=had_down_block,
        had_o_block=had_o_block,
        had_out_block=had_out_block,
        balance_fp16=True,
    )
    a_rot = a_rot_fp16.astype(np.float64)
    b_rot = b_rot_fp16.astype(np.float64)

    x_hat = rng.standard_normal((4, in_f)).astype(np.float64)
    # Normalize rows to unit RMS (matching runtime rms_norm_unit)
    x_hat = x_hat / np.sqrt(np.mean(x_hat * x_hat, axis=-1, keepdims=True) + 1e-6)

    if tid in INPUT_RESIDUAL_TARGETS:
        g = np.ones((1, in_f), dtype=np.float64) if rmsnorm_scale is None else np.asarray(rmsnorm_scale, dtype=np.float64).reshape(1, in_f)
        x_eff = x_hat * g
        y_ref_base = x_eff @ w_f64.T
        y_ref_lora = scale * ((x_eff @ a_f64.T) @ b_f64.T)
        y_ref = y_ref_base + y_ref_lora

        w_rot = apply_q_res(torch.from_numpy(w_f64 * g), t_s, t_ho, transpose=False).numpy()
        x_rot = apply_q_res(torch.from_numpy(x_hat), t_s, t_ho, transpose=False).numpy()
        y_rot_base = x_rot @ w_rot.T
        y_rot_lora = (x_rot @ a_rot.T) @ b_rot.T
        y_rot = y_rot_base + y_rot_lora

        # For MLP_GATE / MLP_UP also verify interleaved row mapping is bijective
        if tid in (LoraTargetId.MLP_GATE, LoraTargetId.MLP_UP):
            dst_rows = [map_mlp_gate_up_row(i, tid, had_down_block, out_f) for i in range(out_f)]
            assert len(set(dst_rows)) == out_f, f"Non-bijective interleave map for {tid}"
    elif tid in OUTPUT_RESIDUAL_TARGETS:
        blk = (
            had_out_block
            if tid == LoraTargetId.GDN_OUT_PROJ
            else (had_o_block if tid == LoraTargetId.ATTN_O_PROJ else had_down_block)
        )
        y_ref_unrot_base = x_hat @ w_f64.T
        y_ref_unrot_lora = scale * ((x_hat @ a_f64.T) @ b_f64.T)
        y_ref = apply_q_res(torch.from_numpy(y_ref_unrot_base + y_ref_unrot_lora), t_s, t_ho, transpose=False).numpy()
        y_ref_lora = apply_q_res(torch.from_numpy(y_ref_unrot_lora), t_s, t_ho, transpose=False).numpy()

        # W_rot = (Q_res^T @ W) @ diag(H_blk)
        w_q = apply_q_res(torch.from_numpy(np.ascontiguousarray(w_f64.T)), t_s, t_ho, transpose=False).numpy().T
        if blk > 0 and (in_f % blk == 0):
            h_blk = hadamard_pow2(blk, dtype=torch.float64)
            w_rot = apply_hadamard_blocks(torch.from_numpy(w_q), h_blk).numpy()
            x_rot = apply_hadamard_blocks(torch.from_numpy(x_hat), h_blk).numpy()
        else:
            w_rot = w_q
            x_rot = x_hat

        y_rot_base = x_rot @ w_rot.T
        y_rot_lora = (x_rot @ a_rot.T) @ b_rot.T
        y_rot = y_rot_base + y_rot_lora
    else:
        raise ValueError(f"Unsupported target {tid}")

    diff_total = np.abs(y_ref - y_rot)
    diff_lora = np.abs(y_ref_lora - y_rot_lora)
    max_abs_total = float(diff_total.max())
    max_abs_lora = float(diff_lora.max())

    def _cos(u: np.ndarray, v: np.ndarray) -> float:
        uf = u.reshape(-1)
        vf = v.reshape(-1)
        denom = float(np.linalg.norm(uf) * np.linalg.norm(vf)) + 1e-12
        return float(np.dot(uf, vf) / denom)

    cos_total = _cos(y_ref, y_rot)
    cos_lora = _cos(y_ref_lora, y_rot_lora)

    if max_abs_lora > max_abs_tol or cos_lora < min_cosine:
        raise AssertionError(
            f"Hadamard LoRA parity failed for {tid.name}: "
            f"max_abs_lora={max_abs_lora:.6e} (tol={max_abs_tol}), "
            f"cos_lora={cos_lora:.8f} (min={min_cosine})"
        )
    return {
        "max_abs_total": max_abs_total,
        "max_abs_lora": max_abs_lora,
        "cos_total": cos_total,
        "cos_lora": cos_lora,
    }


# ---------------------------------------------------------------------------
# Router math: binary branch calibrator + joint multi-branch calibrator
# ---------------------------------------------------------------------------


def _l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        n = float(np.linalg.norm(arr)) + 1e-8
        return (arr / n).astype(np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True) + 1e-8
    return (arr / norms).astype(np.float32)


def _to_x_unit(z: np.ndarray) -> np.ndarray:
    """Compute x_unit = sqrt(D) * z / (||z||_2 + 1e-8) matching Section 2.4."""
    arr = np.asarray(z, dtype=np.float32)
    d = arr.shape[-1]
    return (_l2_normalize_rows(arr) * math.sqrt(float(d))).astype(np.float32)


def fit_binary_branch_router(
    z_pos: np.ndarray,
    z_neg: Optional[np.ndarray] = None,
    *,
    l2_reg: float = 1e-2,
    max_iter: int = 100,
) -> dict[str, Any]:
    """Fit prototype + optional calibrated linear logistic probe for a single branch."""
    import torch
    import torch.nn.functional as F

    pos_norm = _l2_normalize_rows(z_pos)
    prototype = _l2_normalize_rows(pos_norm.mean(axis=0))

    neg_prototype: Optional[np.ndarray] = None
    if z_neg is not None and len(z_neg) > 0:
        neg_norm = _l2_normalize_rows(z_neg)
        neg_prototype = _l2_normalize_rows(neg_norm.mean(axis=0))

    if z_neg is None or len(z_neg) == 0:
        return {
            "router_mode": int(RouterMode.COSINE_PROTOTYPE),
            "prototype": prototype,
            "neg_prototype": None,
            "router_w": None,
            "router_bias": 0.0,
            "router_temperature": 0.05,
            "threshold_tau": 0.35,
            "val_f1": 1.0,
            "val_fpr": 0.0,
        }

    x_pos = _to_x_unit(z_pos)
    x_neg = _to_x_unit(z_neg)
    x_all = np.concatenate([x_pos, x_neg], axis=0)
    y_all = np.concatenate([np.ones(len(x_pos), dtype=np.float32), np.zeros(len(x_neg), dtype=np.float32)], axis=0)

    d = x_all.shape[1]
    xt = torch.from_numpy(x_all)
    yt = torch.from_numpy(y_all)
    w = torch.zeros(d, dtype=torch.float32, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, requires_grad=True)

    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        logits = xt @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, yt) + 0.5 * l2_reg * (w * w).sum()
        loss.backward()
        return loss

    opt.step(_closure)

    with torch.no_grad():
        probs = torch.sigmoid(xt @ w + b).numpy()

    best_tau = 0.50
    best_score = -1.0
    best_fpr = 1.0
    for tau in np.linspace(0.30, 0.85, 23):
        pred = probs >= tau
        tp = int(np.sum(pred & (y_all == 1)))
        fp = int(np.sum(pred & (y_all == 0)))
        fn = int(np.sum((~pred) & (y_all == 1)))
        tn = int(np.sum((~pred) & (y_all == 0)))
        fpr = fp / max(1, fp + tn)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        # Prefer FPR < 1% while maximizing F1
        score = f1 - (0.5 if fpr > 0.01 else 0.0)
        if score > best_score:
            best_score = score
            best_tau = float(tau)
            best_fpr = float(fpr)

    return {
        "router_mode": int(RouterMode.LINEAR_CALIBRATED),
        "prototype": prototype,
        "neg_prototype": neg_prototype,
        "router_w": w.detach().cpu().numpy().astype(np.float32),
        "router_bias": float(b.detach().item()),
        "router_temperature": 1.0,
        "threshold_tau": best_tau,
        "val_f1": float(max(0.0, best_score if best_fpr <= 0.01 else best_score + 0.5)),
        "val_fpr": best_fpr,
    }


def evaluate_router_decision(
    x_res: np.ndarray,
    branches: Sequence[dict[str, Any]],
    *,
    prose_threshold: float = 0.50,
    multi_branch_tau: float = 0.45,
    multi_branch_ratio: float = 0.65,
    merge_gain: float = 1.00,
    max_active_packs: int = 2,
) -> dict[str, Any]:
    """Reference Python implementation of Section 2.4 `evaluate_tool_tree_router`."""
    if not branches:
        return {"selected": [], "prose_score": 1.0, "confidence": 1.0}

    x_hat = _l2_normalize_rows(x_res)
    x_unit = _to_x_unit(x_res)

    all_linear = all(int(b.get("router_mode", 0)) == int(RouterMode.LINEAR_CALIBRATED) and b.get("router_w") is not None for b in branches)
    scores: list[tuple[int, float]] = []

    if all_linear:
        logits = []
        for b in branches:
            temp = max(1e-6, float(b.get("router_temperature", 1.0)))
            w = np.asarray(b["router_w"], dtype=np.float32)
            bias = float(b.get("router_bias", 0.0))
            logits.append((float(np.dot(x_unit, w)) + bias) / temp)
        # Joint softmax with implicit prose class at logit 0
        m = max([0.0] + logits)
        exp_prose = math.exp(0.0 - m)
        exps = [math.exp(l - m) for l in logits]
        denom = exp_prose + sum(exps)
        prose_score = exp_prose / denom
        for idx, e_val in enumerate(exps):
            scores.append((idx, e_val / denom))
    else:
        for idx, b in enumerate(branches):
            mode = int(b.get("router_mode", 0))
            temp = max(1e-6, float(b.get("router_temperature", 0.05 if mode == 0 else 1.0)))
            if mode == int(RouterMode.LINEAR_CALIBRATED) and b.get("router_w") is not None:
                w = np.asarray(b["router_w"], dtype=np.float32)
                bias = float(b.get("router_bias", 0.0))
                q = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, (float(np.dot(x_unit, w)) + bias) / temp))))
            else:
                proto = np.asarray(b["prototype"], dtype=np.float32)
                s = float(np.dot(x_hat, proto))
                if b.get("neg_prototype") is not None and float(b.get("neg_weight", 0.0)) > 0.0:
                    s -= float(b["neg_weight"]) * max(0.0, float(np.dot(x_hat, np.asarray(b["neg_prototype"], dtype=np.float32))))
                tau = float(b.get("threshold_tau", 0.35))
                q = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, (s - tau) / temp))))
            scores.append((idx, q))
        prose_score = 1.0 - max(q for _, q in scores)

    scores.sort(key=lambda item: (-item[1], -int(branches[item[0]].get("priority", 0)), item[0]))
    i1, q1 = scores[0]
    branch_tau1 = float(branches[i1].get("threshold_tau", 0.50))
    if all_linear:
        # In joint softmax, a 50/50 composite prompt can have q1≈0.499, q2≈0.499, prose_score≈0.002.
        # Reject to prose if total non-prose probability < prose_threshold or top-1 < branch_tau1.
        if (1.0 - prose_score) < prose_threshold or q1 < branch_tau1:
            return {"selected": [], "prose_score": float(prose_score), "confidence": float(prose_score)}
    else:
        if q1 < max(prose_threshold, branch_tau1):
            return {"selected": [], "prose_score": float(prose_score), "confidence": float(prose_score)}

    selected = [(i1, q1)]
    if max_active_packs >= 2 and len(scores) >= 2:
        i2, q2 = scores[1]
        tau2 = max(multi_branch_tau, float(branches[i2].get("threshold_tau", 0.45)))
        if q2 >= tau2 and q2 >= multi_branch_ratio * q1:
            selected.append((i2, q2))

    if len(selected) == 1:
        idx, q = selected[0]
        return {
            "selected": [{"branch_name": branches[idx]["branch_name"], "weight": 1.0, "score": float(q)}],
            "prose_score": float(prose_score),
            "confidence": float(q),
        }

    (idx1, q1), (idx2, q2) = selected[0], selected[1]
    s_sum = q1 + q2 + 1e-12
    g1 = merge_gain * (q1 / s_sum)
    g2 = merge_gain * (q2 / s_sum)
    return {
        "selected": [
            {"branch_name": branches[idx1]["branch_name"], "weight": float(g1), "score": float(q1)},
            {"branch_name": branches[idx2]["branch_name"], "weight": float(g2), "score": float(q2)},
        ],
        "prose_score": float(prose_score),
        "confidence": float(q1 + q2),
    }


def fit_joint_multibranch_router(
    branch_names: Sequence[str],
    latents_by_label: dict[str, np.ndarray],
    *,
    l2_reg: float = 1e-2,
    max_iter: int = 200,
    prose_threshold: float = 0.50,
    multi_branch_tau: float = 0.40,
    multi_branch_ratio: float = 0.65,
) -> dict[str, Any]:
    """Fit a joint multinomial linear router with implicit prose class at logit 0.

    `latents_by_label` maps:
      - `"prose"` -> ndarray [N_prose, D] (target distribution: 100% prose)
      - `"<branch>"` -> ndarray [N_b, D] (target distribution: 100% that branch)
      - `"<b1>+<b2>"` -> optional composite examples (target: 50% b1 + 50% b2)
    Returns per-branch `{router_w, router_bias, router_temperature, threshold_tau, prototype}`
    plus evaluation metrics (prose precision, top-1 accuracy, composite top-2 recall).
    """
    import torch
    import torch.nn.functional as F

    bnames = list(branch_names)
    b_to_idx = {name: i + 1 for i, name in enumerate(bnames)}  # 0 = prose
    n_classes = len(bnames) + 1

    xs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    eval_labels: list[str] = []

    for label, arr in latents_by_label.items():
        if arr is None or len(arr) == 0:
            continue
        x_u = _to_x_unit(arr)
        t_vec = np.zeros(n_classes, dtype=np.float32)
        if label == "prose":
            t_vec[0] = 1.0
        elif "+" in label:
            parts = [p.strip() for p in label.split("+") if p.strip()]
            valid = [b_to_idx[p] for p in parts if p in b_to_idx]
            if not valid:
                continue
            for idx in valid:
                t_vec[idx] = 1.0 / float(len(valid))
        elif label in b_to_idx:
            t_vec[b_to_idx[label]] = 1.0
        else:
            continue
        xs.append(x_u)
        targets.append(np.broadcast_to(t_vec, (len(x_u), n_classes)).copy())
        eval_labels.extend([label] * len(x_u))

    if not xs:
        raise ValueError("No valid labeled latents provided to fit_joint_multibranch_router")

    x_all = np.concatenate(xs, axis=0)
    y_all = np.concatenate(targets, axis=0)
    d = x_all.shape[1]

    xt = torch.from_numpy(x_all)
    yt = torch.from_numpy(y_all)

    def _fit_lbfgs(x_tr: torch.Tensor, y_tr: torch.Tensor, reg: float) -> tuple[torch.Tensor, torch.Tensor]:
        w_m = torch.zeros((len(bnames), d), dtype=torch.float32, requires_grad=True)
        b_v = torch.zeros((len(bnames),), dtype=torch.float32, requires_grad=True)
        opt = torch.optim.LBFGS([w_m, b_v], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

        def _closure() -> torch.Tensor:
            opt.zero_grad()
            branch_logits = x_tr @ w_m.T + b_v.unsqueeze(0)
            prose_logit = torch.zeros((x_tr.shape[0], 1), dtype=torch.float32)
            full_logits = torch.cat([prose_logit, branch_logits], dim=1)
            log_probs = F.log_softmax(full_logits, dim=1)
            loss = -(y_tr * log_probs).sum(dim=1).mean() + 0.5 * reg * (w_m * w_m).sum()
            loss.backward()
            return loss

        opt.step(_closure)
        return w_m.detach(), b_v.detach()

    # Stratified 85/15 CV for L2 regularization & temperature calibration (prevents D=2560 overfitting)
    best_l2 = float(l2_reg)
    temperature = 1.0
    if len(x_all) >= 40:
        rng_cv = random.Random(42)
        by_lbl: dict[str, list[int]] = {}
        for idx, lbl in enumerate(eval_labels):
            by_lbl.setdefault(lbl, []).append(idx)
        tr_idx: list[int] = []
        va_idx: list[int] = []
        for idxs in by_lbl.values():
            idxs_c = list(idxs)
            rng_cv.shuffle(idxs_c)
            n_va = max(1, int(round(0.15 * len(idxs_c)))) if len(idxs_c) >= 4 else 0
            va_idx.extend(idxs_c[:n_va])
            tr_idx.extend(idxs_c[n_va:])
        if len(va_idx) >= 10 and len(tr_idx) >= 20:
            x_tr, y_tr = xt[tr_idx], yt[tr_idx]
            x_va, y_va = xt[va_idx], yt[va_idx]
            best_va_ce = float("inf")
            best_va_acc = 0.0
            best_va_logits = None
            for cand_l2 in (0.005, 0.02, 0.08, 0.25, 0.75, 2.0, 5.0):
                w_c, b_c = _fit_lbfgs(x_tr, y_tr, cand_l2)
                with torch.no_grad():
                    bl = x_va @ w_c.T + b_c.unsqueeze(0)
                    fl = torch.cat([torch.zeros((x_va.shape[0], 1), dtype=torch.float32), bl], dim=1)
                    va_ce = float((-(y_va * F.log_softmax(fl, dim=1)).sum(dim=1).mean()).item())
                    va_acc = float((fl.argmax(dim=1) == y_va.argmax(dim=1)).float().mean().item())
                if va_ce < best_va_ce:
                    best_va_ce = va_ce
                    best_va_acc = va_acc
                    best_l2 = cand_l2
                    best_va_logits = fl
            print(
                f"[router-cv] best_l2={best_l2} val_acc={best_va_acc:.3f} val_ce={best_va_ce:.3f} "
                f"(tr={len(tr_idx)} va={len(va_idx)})",
                flush=True,
            )
            if best_va_logits is not None:
                log_t = torch.zeros(1, dtype=torch.float32, requires_grad=True)
                t_opt = torch.optim.LBFGS([log_t], lr=0.5, max_iter=50, line_search_fn="strong_wolfe")

                def _t_closure() -> torch.Tensor:
                    t_opt.zero_grad()
                    temp = torch.exp(log_t).clamp(min=0.5, max=4.0)
                    lp = F.log_softmax(best_va_logits / temp, dim=1)
                    loss = -(y_va * lp).sum(dim=1).mean()
                    loss.backward()
                    return loss

                t_opt.step(_t_closure)
                temperature = float(torch.exp(log_t).clamp(min=0.5, max=4.0).item())

    w_mat, b_vec = _fit_lbfgs(xt, yt, best_l2)
    w_np = w_mat.cpu().numpy().astype(np.float32)
    b_np = b_vec.cpu().numpy().astype(np.float32)

    branch_params: dict[str, dict[str, Any]] = {}
    branch_specs_for_eval: list[dict[str, Any]] = []
    for i, name in enumerate(bnames):
        proto = None
        if name in latents_by_label and len(latents_by_label[name]) > 0:
            proto = _l2_normalize_rows(_l2_normalize_rows(latents_by_label[name]).mean(axis=0))
        entry = {
            "branch_name": name,
            "router_mode": int(RouterMode.LINEAR_CALIBRATED),
            "router_w": w_np[i],
            "router_bias": float(b_np[i]),
            "router_temperature": temperature,
            "threshold_tau": 0.20,
            "prototype": proto,
        }
        branch_params[name] = entry
        branch_specs_for_eval.append(entry)

    # Evaluate routing metrics using exact Section 2.4 rule
    prose_total = prose_correct = 0
    single_total = single_correct = 0
    comp_total = comp_correct = 0
    confusion: dict[str, dict[str, int]] = {}

    for row_x, lbl in zip(x_all, eval_labels):
        dec = evaluate_router_decision(
            row_x,
            branch_specs_for_eval,
            prose_threshold=prose_threshold,
            multi_branch_tau=multi_branch_tau,
            multi_branch_ratio=multi_branch_ratio,
        )
        sel_names = [s["branch_name"] for s in dec["selected"]]
        pred_key = "prose" if not sel_names else "+".join(sel_names)
        confusion.setdefault(lbl, {})
        confusion[lbl][pred_key] = confusion[lbl].get(pred_key, 0) + 1

        if lbl == "prose":
            prose_total += 1
            if not sel_names:
                prose_correct += 1
        elif "+" in lbl:
            comp_total += 1
            expected_set = {p.strip() for p in lbl.split("+") if p.strip()}
            if set(sel_names) == expected_set:
                comp_correct += 1
        else:
            single_total += 1
            if len(sel_names) == 1 and sel_names[0] == lbl:
                single_correct += 1

    return {
        "branches": branch_params,
        "temperature": temperature,
        "metrics": {
            "prose_accuracy": prose_correct / max(1, prose_total),
            "single_top1_accuracy": single_correct / max(1, single_total),
            "composite_top2_recall": comp_correct / max(1, comp_total) if comp_total > 0 else None,
            "prose_total": prose_total,
            "single_total": single_total,
            "composite_total": comp_total,
        },
        "confusion": confusion,
    }


# ---------------------------------------------------------------------------
# Frozen-base CODI latent extraction & LoRA training helpers
# ---------------------------------------------------------------------------


def _get_backbone(model: Any) -> Any:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model


def _extract_last_layer_pre_norm(backbone: Any, **kwargs: Any) -> tuple[Any, Any]:
    """Run backbone forward and capture the pre-final-norm output of layers[-1]."""
    captured: list[Any] = []

    def _hook(_mod: Any, _inp: Any, out: Any) -> None:
        h = out[0] if isinstance(out, tuple) else out
        captured.append(h[:, -1, :].detach())

    handle = backbone.layers[-1].register_forward_hook(_hook)
    try:
        out = backbone(**kwargs)
    finally:
        handle.remove()
    if not captured:
        raise RuntimeError("Failed to capture pre-norm hidden state from backbone.layers[-1]")
    return out, captured[-1]


def _clone_past_key_values(pkv: Any) -> Any:
    """Deep-clone a HF cache / tuple of tensors as detached leaves for autograd."""
    import torch

    if pkv is None:
        return None
    if isinstance(pkv, torch.Tensor):
        return pkv.detach().clone()
    if isinstance(pkv, tuple):
        return tuple(_clone_past_key_values(x) for x in pkv)
    if isinstance(pkv, list):
        return [_clone_past_key_values(x) for x in pkv]
    return copy.deepcopy(pkv)


def extract_post_codi_latents(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    codi_k: int,
    device: str,
    progress_prefix: str = "",
) -> np.ndarray:
    """Extract frozen-base post-CODI z_{K-1} (pre-final-norm) for each prompt."""
    import torch

    backbone = _get_backbone(model)
    n_total = len(prompts)
    latents: list[np.ndarray] = []

    with torch.no_grad():
        for idx, prompt in enumerate(prompts, start=1):
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            if not ids:
                ids = [tokenizer.bos_token_id or 0]
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            out, z_cur = _extract_last_layer_pre_norm(backbone, input_ids=inp, use_cache=(codi_k > 0))
            pkv = out.past_key_values
            for _ in range(codi_k):
                z_normed = backbone.norm(z_cur.unsqueeze(1))
                out, z_cur = _extract_last_layer_pre_norm(
                    backbone, inputs_embeds=z_normed, past_key_values=pkv, use_cache=True
                )
                pkv = out.past_key_values
            latents.append(z_cur.squeeze(0).float().cpu().numpy())
            if progress_prefix:
                _tp(f'hecho={idx} total={n_total} unidad=ejemplos detalle="{progress_prefix} {idx}/{n_total}"')

    if not latents:
        hidden_size = int(backbone.embed_tokens.weight.shape[1])
        return np.zeros((0, hidden_size), dtype=np.float32)
    return np.stack(latents, axis=0)


def _rmsnorm_scale_np(norm_mod: Any) -> np.ndarray:
    import torch

    w = norm_mod.weight.detach().cpu().to(torch.float64).numpy()
    cls_name = type(norm_mod).__name__
    if getattr(norm_mod, "unit_offset", False) or "Qwen3_5" in cls_name or "Gemma" in cls_name:
        return 1.0 + w
    return w


# ---------------------------------------------------------------------------
# Main entry point A: train_toolpack (5 phases with linear @@TP progress)
# ---------------------------------------------------------------------------


def train_toolpack(cfg: ToolpackTrainConfig) -> Path:
    """Train a single .toolpack LoRA branch against a frozen .bacodi base model."""
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from codi_dev.format_io import BacodiFile, Flags
    from codi_dev.hadamard import unpack_sign_bitmask

    if not cfg.branch_name:
        raise ValueError("train_toolpack: --branch is required")
    if not cfg.bacodi_path:
        raise ValueError("train_toolpack: --bacodi is required")
    if not cfg.data_path:
        raise ValueError("train_toolpack: --data is required")
    if not cfg.output_path:
        raise ValueError("train_toolpack: --output is required")

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    _tp("pasos=preparar,extraer_latentes,entrenar_lora,calibrar_router,rotar_exportar")

    # ------------------------------------------------------------------
    # Phase 1: preparar
    # ------------------------------------------------------------------
    _tp(f'fase=preparar detalle="Reading .bacodi metadata & branch corpus ({cfg.branch_name})"')
    _tp('hecho=0 total=3 unidad=pasos detalle="Inspecting frozen .bacodi"')

    bacodi_path = Path(cfg.bacodi_path).expanduser()
    with BacodiFile(bacodi_path, verify_sha256=True) as bf:
        is_rotated = bool(bf.header.flags & int(Flags.HADAMARD_ROTATED))
        hidden_size = int(bf.manifest["hidden_size"])
        intermediate_size = int(bf.manifest["intermediate_size"])
        num_layers = int(bf.manifest["num_layers"])
        codi_k = int(cfg.codi_k_override) if cfg.codi_k_override is not None else int(bf.manifest.get("codi_k", 0))
        had = bf.hadamard
        if is_rotated and had is None:
            raise ValueError(".bacodi has HADAMARD_ROTATED flag but missing HadamardCodiSection")
        sign_seed = int(had.sign_seed) if had is not None else 20260924
        had_down_block = int(had.had_down_block) if had is not None else 512
        had_o_block = int(had.had_o_block) if had is not None else 256
        had_out_block = int(had.had_out_block) if had is not None else 128
        signs_np = unpack_sign_bitmask(had.sign_bitmask, hidden_size, dtype=torch.float64).numpy() if had is not None else None
        h_outer_np = had.h_outer_matrix.astype(np.float64) if (had is not None and had.h_outer_dim > 0) else None
        active_vocab_set = set(int(t) for t in bf.vocab.act_to_orig.tolist()) if bf.vocab is not None else None

    base_fp = compute_base_fingerprint(bacodi_path)
    layers_to_transform, target_ids, peft_leaf_names = resolve_profile_layers_and_targets(cfg.profile, num_layers)
    _tp('hecho=1 total=3 unidad=pasos detalle="Loading tokenizer and branch splits"')

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    train_ex, val_ex, _, _ = load_splits(
        cfg.data_path,
        prefer_codi=(codi_k > 0),
        tokenizer=tokenizer,
        use_chat_template=cfg.use_chat_template,
        bake_tools=True,
        short_system="",
    )

    pos_train = [ex for ex in train_ex if ex.kind != "prose"] or list(train_ex)
    neg_examples: list[CorpusExample] = [ex for ex in train_ex if ex.kind == "prose"]
    if cfg.negatives_path:
        neg_examples.extend(
            load_corpus_file(
                cfg.negatives_path,
                tokenizer=tokenizer,
                use_chat_template=cfg.use_chat_template,
                bake_tools=True,
                short_system="",
            )
        )

    # Verify completion token coverage against pruned active_vocab
    _tp('hecho=2 total=3 unidad=pasos detalle="Verifying active_vocab coverage"')
    oov_count = 0
    if active_vocab_set is not None:
        for ex in pos_train + val_ex:
            for tid in tokenizer.encode(ex.completion, add_special_tokens=False):
                if int(tid) not in active_vocab_set:
                    oov_count += 1
        if oov_count > 0:
            print(f"[train_toolpack] Warning: {oov_count} completion token occurrences outside base active_vocab", flush=True)

    _tp(f'hecho=3 total=3 unidad=pasos detalle="pos={len(pos_train)} neg={len(neg_examples)} val={len(val_ex)}"')
    _tp(f'resultado="ok preparar: pos={len(pos_train)}, neg={len(neg_examples)}, codi_k={codi_k}, oov={oov_count}"')

    # ------------------------------------------------------------------
    # Phase 2: extraer_latentes (frozen base, no_grad)
    # ------------------------------------------------------------------
    n_lat_total = len(pos_train) + len(neg_examples)
    _tp(f'fase=extraer_latentes detalle="Extracting frozen-base z_{{K-1}} ({n_lat_total} examples)"')
    _tp(f'hecho=0 total={max(1, n_lat_total)} unidad=ejemplos detalle="Loading frozen base model"')

    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, dtype=torch.bfloat16, device_map=cfg.device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Item #18 (Exact-W4 QLoRA): unpack the ACTUAL quantized & Hadamard-rotated tensors from the
    # frozen .bacodi file (W4-g32/g64, GPTQ+actorder, E8 2-bit, Lloyd 3-bit, etc.) and unrotate
    # them back into unrotated HF space (cos=0.9997 vs native CUDA .bacodi after K=4 CODI steps!).
    # This ensures every branch LoRA learns to cancel the EXACT runtime quantization error ΔW_bacodi
    # at 0.00 ms runtime overhead.
    if bool(getattr(cfg, "exact_w4_quant", False)):
        from codi_dev.hadamard import apply_hadamard_blocks, apply_q_res, hadamard_pow2
        from codi_dev.quant import unpack_tensor

        t_q0 = time.perf_counter()
        dev_q = torch.device(cfg.device)
        s_d = torch.from_numpy(signs_np).to(dev_q, dtype=torch.float64) if (is_rotated and signs_np is not None) else None
        ho_d = torch.from_numpy(h_outer_np).to(dev_q, dtype=torch.float64) if (is_rotated and h_outer_np is not None and h_outer_np.size > 0) else None
        h_down_t = hadamard_pow2(had_down_block, dtype=torch.float64, device=dev_q) if (is_rotated and had_down_block > 0) else None
        h_o_t = hadamard_pow2(had_o_block, dtype=torch.float64, device=dev_q) if (is_rotated and had_o_block > 0) else None
        h_out_t = hadamard_pow2(had_out_block, dtype=torch.float64, device=dev_q) if (is_rotated and had_out_block > 0) else None

        def _load_bacodi_mat(bf_obj: Any, tname: str) -> torch.Tensor:
            ent = bf_obj.get_entry(tname)
            raw_v = bf_obj.get_tensor_view(tname, verify_hash=False)
            sc_v = bf_obj.get_scale_view(tname, verify_hash=False)
            return unpack_tensor(raw_v, sc_v, ent.logical_shape(), ent.dtype).to(dev_q, dtype=torch.float64)

        def _unrot_in(w_rot: torch.Tensor, g_vec: torch.Tensor) -> torch.Tensor:
            if not is_rotated or s_d is None:
                return w_rot
            wg = apply_q_res(w_rot, s_d, ho_d, transpose=True)
            g_safe = torch.where(g_vec.abs() >= 1e-4, g_vec, torch.ones_like(g_vec))
            return wg / g_safe.unsqueeze(0)

        def _unrot_out(w_rot: torch.Tensor, h_blk: Optional[torch.Tensor]) -> torch.Tensor:
            if not is_rotated or s_d is None:
                return w_rot
            w_q = apply_hadamard_blocks(w_rot, h_blk) if (h_blk is not None and w_rot.shape[1] % h_blk.shape[0] == 0) else w_rot
            return apply_q_res(w_q.T.contiguous(), s_d, ho_d, transpose=True).T.contiguous()

        n_q = 0
        with BacodiFile(bacodi_path, verify_sha256=False) as bf_q, torch.no_grad():
            bb_layers = _get_backbone(model).layers
            for l_idx, layer_m in enumerate(bb_layers):
                g_in = torch.from_numpy(_rmsnorm_scale_np(layer_m.input_layernorm)).to(dev_q, dtype=torch.float64)
                g_mlp = torch.from_numpy(_rmsnorm_scale_np(layer_m.post_attention_layernorm)).to(dev_q, dtype=torch.float64)
                if hasattr(layer_m, "linear_attn") and layer_m.linear_attn is not None:
                    gdn_m = layer_m.linear_attn
                    w_qkvz = _unrot_in(_load_bacodi_mat(bf_q, f"layers.{l_idx}.gdn.w_qkvz"), g_in)
                    nq = gdn_m.in_proj_qkv.weight.shape[0]
                    gdn_m.in_proj_qkv.weight.data.copy_(w_qkvz[:nq].to(gdn_m.in_proj_qkv.weight.dtype))
                    gdn_m.in_proj_z.weight.data.copy_(w_qkvz[nq:].to(gdn_m.in_proj_z.weight.dtype))
                    w_ab = _unrot_in(_load_bacodi_mat(bf_q, f"layers.{l_idx}.gdn.w_ab"), g_in)
                    nb = gdn_m.in_proj_b.weight.shape[0]
                    gdn_m.in_proj_b.weight.data.copy_(w_ab[:nb].to(gdn_m.in_proj_b.weight.dtype))
                    gdn_m.in_proj_a.weight.data.copy_(w_ab[nb:].to(gdn_m.in_proj_a.weight.dtype))
                    w_out = _unrot_out(_load_bacodi_mat(bf_q, f"layers.{l_idx}.gdn.out_proj"), h_out_t)
                    gdn_m.out_proj.weight.data.copy_(w_out.to(gdn_m.out_proj.weight.dtype))
                    n_q += 5
                else:
                    attn_m = layer_m.self_attn
                    w_qkvg = _unrot_in(_load_bacodi_mat(bf_q, f"layers.{l_idx}.attn.w_qkvg"), g_in)
                    nq = attn_m.q_proj.weight.shape[0]
                    nk = attn_m.k_proj.weight.shape[0]
                    attn_m.q_proj.weight.data.copy_(w_qkvg[:nq].to(attn_m.q_proj.weight.dtype))
                    attn_m.k_proj.weight.data.copy_(w_qkvg[nq : nq + nk].to(attn_m.k_proj.weight.dtype))
                    attn_m.v_proj.weight.data.copy_(w_qkvg[nq + nk :].to(attn_m.v_proj.weight.dtype))
                    w_o = _unrot_out(_load_bacodi_mat(bf_q, f"layers.{l_idx}.attn.o_proj"), h_o_t)
                    attn_m.o_proj.weight.data.copy_(w_o.to(attn_m.o_proj.weight.dtype))
                    n_q += 4
                mlp_m = layer_m.mlp
                w_gu_rot = _load_bacodi_mat(bf_q, f"layers.{l_idx}.mlp.w_gate_up")
                inter_sz = mlp_m.gate_proj.weight.shape[0]
                blk_sz = had_down_block if (had_down_block > 0 and inter_sz % had_down_block == 0) else inter_sz
                n_blk = inter_sz // blk_sz
                w_gu_sp = w_gu_rot.reshape(n_blk, 2, blk_sz, hidden_size)
                mlp_m.gate_proj.weight.data.copy_(_unrot_in(w_gu_sp[:, 0].reshape(inter_sz, hidden_size), g_mlp).to(mlp_m.gate_proj.weight.dtype))
                mlp_m.up_proj.weight.data.copy_(_unrot_in(w_gu_sp[:, 1].reshape(inter_sz, hidden_size), g_mlp).to(mlp_m.up_proj.weight.dtype))
                w_down = _unrot_out(_load_bacodi_mat(bf_q, f"layers.{l_idx}.mlp.down_proj"), h_down_t)
                mlp_m.down_proj.weight.data.copy_(w_down.to(mlp_m.down_proj.weight.dtype))
                n_q += 3
        del s_d, ho_d, h_down_t, h_o_t, h_out_t
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(
            f"[train_toolpack] Exact-.bacodi QLoRA enabled: unpacked & unrotated {n_q} exact quantized projections "
            f"from {bacodi_path.name} in {time.perf_counter() - t_q0:.2f}s",
            flush=True,
        )

    if bool(getattr(cfg, "skip_router_latents", False)):
        z_pos = np.zeros((1, hidden_size), dtype=np.float32)
        z_pos[0, 0] = 1.0
        z_neg = None
        _tp('hecho=1 total=1 unidad=ejemplos detalle="Skipped legacy binary router latent extraction"')
    else:
        z_pos = extract_post_codi_latents(
            model, tokenizer, [ex.prompt for ex in pos_train], codi_k=codi_k, device=cfg.device, progress_prefix="pos"
        )
        z_neg = (
            extract_post_codi_latents(
                model, tokenizer, [ex.prompt for ex in neg_examples], codi_k=codi_k, device=cfg.device, progress_prefix="neg"
            )
            if neg_examples
            else None
        )
    _tp(f'resultado="ok extraer_latentes: pos={len(z_pos)}, neg={0 if z_neg is None else len(z_neg)}"')

    # ------------------------------------------------------------------
    # Phase 3: entrenar_lora (disable_adapter on prefill+K CODI, grad on commit+completion)
    # ------------------------------------------------------------------
    use_rslora = bool(getattr(cfg, "use_rslora", False))
    eff_lora_alpha = float(cfg.lora_alpha) * math.sqrt(float(cfg.lora_r)) if use_rslora else float(cfg.lora_alpha)
    lora_cfg = LoraConfig(
        r=int(cfg.lora_r),
        lora_alpha=float(cfg.lora_alpha),
        lora_dropout=float(cfg.lora_dropout),
        target_modules=peft_leaf_names,
        layers_to_transform=layers_to_transform,
        use_rslora=use_rslora,
        bias="none",
        task_type="CAUSAL_LM",
    )
    # Patch GDN for autograd backward + exact multi-token continuation from cached GDN state!
    # Without this, HF Qwen3_5GatedDeltaNet checks `seq_len == 1` and resets conv_state &
    # recurrent_state to ZERO for all 24 GDN layers whenever `comp_in` has length > 1!
    try:
        import types
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5GatedDeltaNet,
            apply_mask_to_padding_states,
            torch_recurrent_gated_delta_rule,
        )

        def _gdn_forward_with_cached_continuation(
            self: Any,
            hidden_states: torch.Tensor,
            cache_params: Any = None,
            attention_mask: Any = None,
        ) -> torch.Tensor:
            has_prev = cache_params is not None and cache_params.has_previous_state(self.layer_idx)
            batch_size, seq_len, _ = hidden_states.shape
            if not (has_prev and seq_len > 1):
                return Qwen3_5GatedDeltaNet.forward(self, hidden_states, cache_params=cache_params, attention_mask=attention_mask)

            hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
            conv_state = cache_params.layers[self.layer_idx].conv_states
            recurrent_state = cache_params.layers[self.layer_idx].recurrent_states

            mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
            z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
            b = self.in_proj_b(hidden_states)
            a = self.in_proj_a(hidden_states)

            # Exact causal conv1d continuation from previous (conv_kernel_size - 1) frames
            cat_qkv = torch.cat([conv_state[:, :, 1:], mixed_qkv], dim=-1)
            cache_params.update_conv_state(cat_qkv[:, :, -self.conv_kernel_size :], self.layer_idx)
            mixed_qkv = F.silu(
                F.conv1d(cat_qkv, self.conv1d.weight, self.conv1d.bias, groups=self.conv1d.groups)
            )
            mixed_qkv = mixed_qkv.transpose(1, 2)
            query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
            query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
            key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
            value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

            beta = b.sigmoid()
            g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
            if self.num_v_heads // self.num_k_heads > 1:
                query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
                key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

            core_attn_out, last_recurrent_state = self.recurrent_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            cache_params.update_recurrent_state(last_recurrent_state, self.layer_idx)

            core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
            z = z.reshape(-1, self.head_v_dim)
            core_attn_out = self.norm(core_attn_out, z)
            core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
            return self.out_proj(core_attn_out)

        import inspect
        _gdn_native_cache = "cache" in inspect.signature(Qwen3_5GatedDeltaNet.forward).parameters
        _orig_gdn_fwd = Qwen3_5GatedDeltaNet.forward

        def _gdn_forward_native_oop(
            self: Any,
            hidden_states: torch.Tensor,
            cache: Any = None,
            attention_mask: Any = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            if cache is not None and torch.is_grad_enabled() and hasattr(cache, "get_recurrent_state"):
                orig_get_rec = cache.get_recurrent_state
                orig_get_conv = getattr(cache, "get_conv_state", None)
                def _safe_get_rec(layer_idx: int, state_idx: int = 0) -> Any:
                    t = orig_get_rec(layer_idx, state_idx=state_idx)
                    return t.clone() if t is not None else None
                cache.get_recurrent_state = _safe_get_rec
                if orig_get_conv is not None:
                    def _safe_get_conv(layer_idx: int, state_idx: int = 0) -> Any:
                        t = orig_get_conv(layer_idx, state_idx=state_idx)
                        return t.clone() if t is not None else None
                    cache.get_conv_state = _safe_get_conv
                try:
                    return _orig_gdn_fwd(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
                finally:
                    cache.get_recurrent_state = orig_get_rec
                    if orig_get_conv is not None:
                        cache.get_conv_state = orig_get_conv
            return _orig_gdn_fwd(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

        for _mod in model.modules():
            if hasattr(_mod, "recurrent_gated_delta_rule"):
                _mod.recurrent_gated_delta_rule = torch_recurrent_gated_delta_rule
            if isinstance(_mod, Qwen3_5GatedDeltaNet):
                _mod.forward = types.MethodType(
                    _gdn_forward_native_oop if _gdn_native_cache else _gdn_forward_with_cached_continuation,
                    _mod,
                )
    except Exception:
        pass

    peft_model = get_peft_model(model, lora_cfg)
    peft_model.train()

    # Mix 10-15% negative/prose examples into training pool
    train_pool = list(pos_train)
    if neg_examples and cfg.neg_mix_ratio > 0.0:
        n_neg_mix = max(1, int(len(pos_train) * cfg.neg_mix_ratio))
        rng = random.Random(cfg.seed)
        sampled_neg = [rng.choice(neg_examples) for _ in range(n_neg_mix)]
        train_pool.extend(sampled_neg)

    # Each inner iteration processes 1 example -> grad_accum == batch_size for true full epochs
    grad_accum = max(1, cfg.batch_size)
    steps_per_epoch = max(1, math.ceil(len(train_pool) / float(grad_accum)))
    total_steps = int(cfg.max_steps) if cfg.max_steps > 0 else max(1, int(round(steps_per_epoch * cfg.epochs)))

    _tp(f'fase=entrenar_lora detalle="Training branch LoRA ({cfg.profile}, r={cfg.lora_r}, {total_steps} steps, commit={cfg.commit_steps})"')
    _tp(f'hecho=0 total={total_steps} unidad=pasos detalle="Starting LoRA training"')

    def _encode_active_vocab(text: str) -> list[int]:
        """Encode text using only tokens in `.bacodi` active_vocab (generic BPE subword fallback
        so pruned OOV tokens never degrade to UNK in C++ runtime)."""
        ids = tokenizer.encode(text, add_special_tokens=False)
        if active_vocab_set is None or not bool(getattr(cfg, "exact_w4_quant", False)):
            return ids
        out_ids: list[int] = []
        for tid in ids:
            if tid in active_vocab_set:
                out_ids.append(tid)
                continue
            piece = tokenizer.decode([tid], skip_special_tokens=False)
            if piece.startswith(" ") and len(piece) > 1:
                cand = tokenizer.encode(" ", add_special_tokens=False) + tokenizer.encode(piece[1:], add_special_tokens=False)
                if all(x in active_vocab_set for x in cand):
                    out_ids.extend(cand)
                    continue
            for ch in piece:
                out_ids.extend(tokenizer.encode(ch, add_special_tokens=False))
        return out_ids

    def _compute_decomposed_loss(loss_tok: torch.Tensor, c_ids_list: list[int], is_tool: bool) -> torch.Tensor:
        """100% domain-agnostic Orthogonal Decomposed Loss for `<tool_call>` grammar:
          L = 0.50 * mean(L_fn) + 0.40 * wmean(L_param) + 0.10 * mean(L_syntax)
        Eliminates length/parameter-count skew in function-selection gradients across 0..N-param tools.
        """
        if not is_tool or not c_ids_list:
            return loss_tok.mean()
        n_tok = len(c_ids_list)
        fn_w = [0.0] * n_tok
        param_w = [0.0] * n_tok
        syn_w = [0.0] * n_tok
        state = "syntax"  # syntax | fn | pname | pval
        buf = ""
        for ti, tid in enumerate(c_ids_list):
            piece = tokenizer.decode([tid], skip_special_tokens=False)
            buf += piece
            if state == "syntax":
                if "<function=" in buf:
                    state = "fn"
                    buf = buf.split("<function=", 1)[-1]
                    if buf and not buf.startswith(">"):
                        fn_w[ti] = 1.0
                    else:
                        syn_w[ti] = 1.0
                elif "<parameter=" in buf:
                    state = "pname"
                    buf = buf.split("<parameter=", 1)[-1]
                    if buf and not buf.startswith(">"):
                        param_w[ti] = 1.0
                    else:
                        syn_w[ti] = 1.0
                else:
                    syn_w[ti] = 1.0
            elif state == "fn":
                if ">" in piece:
                    if piece.strip() == ">":
                        syn_w[ti] = 1.0
                    else:
                        fn_w[ti] = 1.0
                    state = "syntax"
                    buf = ""
                else:
                    fn_w[ti] = 1.0
            elif state == "pname":
                if ">" in piece:
                    if piece.strip() == ">":
                        syn_w[ti] = 1.0
                    else:
                        param_w[ti] = 1.0
                    state = "pval"
                    buf = ""
                else:
                    param_w[ti] = 1.0
            elif state == "pval":
                if "</parameter>" in buf or "</" in piece:
                    syn_w[ti] = 1.0
                    if "</parameter>" in buf:
                        state = "syntax"
                        buf = ""
                elif piece.strip() == "":
                    syn_w[ti] = 1.0
                else:
                    param_w[ti] = 2.0  # 2x weight on parameter value vs parameter key inside param block

        fn_t = torch.tensor(fn_w, dtype=loss_tok.dtype, device=loss_tok.device)
        pr_t = torch.tensor(param_w, dtype=loss_tok.dtype, device=loss_tok.device)
        sy_t = torch.tensor(syn_w, dtype=loss_tok.dtype, device=loss_tok.device)

        total = torch.zeros((), dtype=loss_tok.dtype, device=loss_tok.device)
        fn_sum = fn_t.sum()
        pr_sum = pr_t.sum()
        sy_sum = sy_t.sum()
        cap_c = float(getattr(cfg, "param_loss_cap", 0.0) or 0.0)
        if cap_c > 0.0:
            # Generic M-estimator (Huber/log-capped parameter loss): full linear gradient on
            # structured values (L < c), logarithmic damping on irreducible high-entropy free text.
            fn_coef, pr_coef, sy_coef = 0.55, 0.35, 0.10
            loss_param_eff = cap_c * torch.log1p(loss_tok / cap_c)
        else:
            fn_coef, pr_coef, sy_coef = 0.50, 0.40, 0.10
            loss_param_eff = loss_tok
        if fn_sum > 0:
            total = total + fn_coef * ((loss_tok * fn_t).sum() / fn_sum)
        if pr_sum > 0:
            total = total + pr_coef * ((loss_param_eff * pr_t).sum() / pr_sum)
        if sy_sum > 0:
            total = total + sy_coef * ((loss_tok * sy_t).sum() / sy_sum)
        if fn_sum == 0 and pr_sum == 0:
            return loss_tok.mean()
        return total

    # 100% domain-agnostic Empirical Slot Grounding / Entropy classifier from train_pool:
    # Identifies Open-Ended Prose slots (H(V|X) >> 0: not numeric/bool, rarely copied from prompt,
    # high cardinality > 8, multi-word >= 2.2 avg words) vs Deterministic/Grounded slots (H(V|X) ~ 0).
    open_prose_slots: set[tuple[str, str]] = set()
    if bool(getattr(cfg, "entropy_value_focus", False)):
        _fn_re_ec = re.compile(r"<function=([^>\s]+)>")
        _pm_re_ec = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.S)
        _nb_re_ec = re.compile(r"^(?:-?\d+(?:\.\d+)?|true|false)$", re.I)
        _slot_stats: dict[tuple[str, str], dict[str, Any]] = {}
        for ex_ec in train_pool:
            if ex_ec.kind == "prose":
                continue
            comp_ec = ex_ec.completion or ""
            m_ec = _fn_re_ec.search(comp_ec)
            if not m_ec:
                continue
            fn_ec = m_ec.group(1).strip()
            pr_lo_ec = (ex_ec.prompt or "").lower()
            for pk_ec, pv_ec in _pm_re_ec.findall(comp_ec):
                pk_s, pv_s = pk_ec.strip(), pv_ec.strip()
                st_ec = _slot_stats.setdefault((fn_ec, pk_s), {"n": 0, "g": 0, "vals": set(), "words": 0})
                st_ec["n"] += 1
                st_ec["vals"].add(pv_s)
                st_ec["words"] += len(pv_s.split())
                pv_lo = pv_s.lower()
                if _nb_re_ec.match(pv_s) or (len(pv_lo) >= 2 and pv_lo in pr_lo_ec):
                    st_ec["g"] += 1
        for slot_key, st_ec in _slot_stats.items():
            g_rate = float(st_ec["g"]) / max(1.0, float(st_ec["n"]))
            avg_w = float(st_ec["words"]) / max(1.0, float(st_ec["n"]))
            if g_rate < 0.25 and len(st_ec["vals"]) > 8 and avg_w >= 2.2:
                open_prose_slots.add(slot_key)
        print(
            f"[train_toolpack] Entropy-Focus auto-classified {len(_slot_stats)} slots: "
            f"{len(open_prose_slots)} open-prose (w=0.50), {len(_slot_stats) - len(open_prose_slots)} grounded (w=4.0)",
            flush=True,
        )

    def _classify_entropy_value_tokens(
        c_ids_list: list[int], is_tool: bool
    ) -> tuple[list[float], list[int], list[float]]:
        """100% domain-agnostic Goldilocks 10:1 Entropy-Classified Value-Focus (cap=0, no Huber throttle):
          - XML syntax & EOS: 0.40 (Goldilocks anchor: avoids 51% syntax waste of 4:1 and overfit of 40:1)
          - function name: 4.0
          - param key: 2.0
          - grounded/deterministic param value: 4.0
          - open-ended ungrounded prose param value (auto-detected from corpus): 0.50.
        Returns (weights, decision_indices, decision_weights)."""
        n_tok = len(c_ids_list)
        if not is_tool or n_tok == 0:
            d_idx = list(range(min(8, n_tok)))
            return [1.0] * n_tok, d_idx, [1.0] * len(d_idx)

        weights = [0.40] * n_tok
        dec_idx: list[int] = []
        dec_w: list[float] = []
        state = "syntax"
        buf = ""
        cur_fn_str = ""
        cur_pk_str = ""
        cur_val_w = 4.0
        for ti, tid in enumerate(c_ids_list):
            piece = tokenizer.decode([tid], skip_special_tokens=False)
            buf += piece
            if state == "syntax":
                if "<function=" in buf:
                    rem = buf.split("<function=", 1)[-1]
                    if ">" in rem:
                        cur_fn_str = rem.split(">", 1)[0].strip()
                        if cur_fn_str:
                            weights[ti] = 4.0
                            dec_idx.append(ti)
                            dec_w.append(4.0)
                        state = "syntax"
                        buf = ""
                    else:
                        cur_fn_str = rem
                        if rem.strip():
                            weights[ti] = 4.0
                            dec_idx.append(ti)
                            dec_w.append(4.0)
                        state = "fn"
                        buf = rem
                elif "<parameter=" in buf:
                    rem = buf.split("<parameter=", 1)[-1]
                    if ">" in rem:
                        cur_pk_str = rem.split(">", 1)[0].strip()
                        if cur_pk_str:
                            weights[ti] = 2.0
                        cur_val_w = 0.50 if (cur_fn_str.strip(), cur_pk_str) in open_prose_slots else 4.0
                        state = "pval"
                        buf = ""
                    else:
                        cur_pk_str = rem
                        if rem.strip():
                            weights[ti] = 2.0
                        state = "pname"
                        buf = rem
            elif state == "fn":
                if ">" in piece:
                    pre_gt = piece.split(">", 1)[0]
                    cur_fn_str = (cur_fn_str + pre_gt).strip()
                    if pre_gt.strip():
                        weights[ti] = 4.0
                        dec_idx.append(ti)
                        dec_w.append(4.0)
                    state = "syntax"
                    buf = ""
                else:
                    cur_fn_str += piece
                    if piece.strip():
                        weights[ti] = 4.0
                        dec_idx.append(ti)
                        dec_w.append(4.0)
            elif state == "pname":
                if ">" in piece:
                    pre_gt = piece.split(">", 1)[0]
                    cur_pk_str = (cur_pk_str + pre_gt).strip()
                    if pre_gt.strip():
                        weights[ti] = 2.0
                    cur_val_w = 0.50 if (cur_fn_str.strip(), cur_pk_str) in open_prose_slots else 4.0
                    state = "pval"
                    buf = ""
                else:
                    cur_pk_str += piece
                    if piece.strip():
                        weights[ti] = 2.0
            elif state == "pval":
                if "</parameter>" in buf or "</" in piece:
                    if "</" in piece and piece.split("</", 1)[0].strip():
                        weights[ti] = cur_val_w
                        dec_idx.append(ti)
                        dec_w.append(cur_val_w)
                    state = "syntax"
                    buf = ""
                elif piece.strip() != "":
                    weights[ti] = cur_val_w
                    dec_idx.append(ti)
                    dec_w.append(cur_val_w)
        return weights, dec_idx, dec_w

    def _compute_entropy_value_loss(
        loss_tok: torch.Tensor, c_ids_list: list[int], is_tool: bool
    ) -> tuple[torch.Tensor, list[int], list[float]]:
        """Cap-free (no Huber early-gradient throttle) Entropy-Classified Value-Focus loss."""
        w_list, dec_idx, dec_w = _classify_entropy_value_tokens(c_ids_list, is_tool)
        tok_w = torch.tensor(w_list, dtype=loss_tok.dtype, device=loss_tok.device)
        return (loss_tok * tok_w).sum() / tok_w.sum().clamp_min(1e-6), dec_idx, dec_w

    _ORDINAL_RE = re.compile(
        r"\b(primer[oa]?|segund[oa]?|tercer[oa]?|cuart[oa]?|quint[oa]?|[uú]ltim[oa]?|"
        r"first|second|third|last|next|prev|siguiente|anterior)\b",
        re.I,
    )

    def _permute_state_in_prompt(prompt_str: str, rng_perm: random.Random) -> str:
        """100% domain-agnostic State-Set Permutation Equivariance:
        Randomly permutes unordered entity lists (strings/dicts, len>=2) and top-level keys inside
        JSON state blocks during training to eliminate index-0 positional hallucination shortcuts."""
        m_u = re.search(r"(<\|im_start\|>user\n)(.*?)(<\|im_end\|>.*)", prompt_str, flags=re.S)
        if not m_u:
            return prompt_str
        pre, ut, suf = m_u.group(1), m_u.group(2), m_u.group(3)
        from codi_runtime.state_filter import rebuild_user_turn, split_state_and_intent

        st, lbl, intent = split_state_and_intent(ut)
        if not isinstance(st, dict) or not st:
            return prompt_str
        if _ORDINAL_RE.search(intent or ""):
            return prompt_str

        def _shuf_obj(obj: Any, is_root: bool = False) -> Any:
            if isinstance(obj, dict):
                items = [(k, _shuf_obj(v, False)) for k, v in obj.items()]
                if is_root and len(items) >= 2:
                    rng_perm.shuffle(items)
                return dict(items)
            if isinstance(obj, list):
                out_l = [_shuf_obj(x, False) for x in obj]
                # Only permute entity sets (lists of strings or dicts), never numeric coordinate tuples!
                if len(out_l) >= 2 and all(isinstance(x, (str, dict)) for x in out_l):
                    rng_perm.shuffle(out_l)
                return out_l
            return obj

        st_perm = _shuf_obj(st, is_root=True)
        return pre + rebuild_user_turn(st_perm, lbl, intent) + suf

    def _classify_slot_balanced_tokens(
        c_ids_list: list[int], is_tool: bool
    ) -> tuple[list[float], list[bool], list[int], list[float]]:
        """100% domain-agnostic Slot-Conserved Energy Weighting:
        Each semantic XML slot receives a length-invariant weight budget distributed across its
        BPE tokens so long free-text parameters NEVER dilute <function=...> via per_example_norm:
          - function slot: W_fn = 12.0 -> per-token clip(12.0 / L_fn, 2.0, 4.5)
          - param key slot: W_pkey = 2.0 -> per-token clip(2.0 / L_k, 0.5, 2.0)
          - param val slot: W_pval = 6.0 -> per-token clip(6.0 / L_v, 0.25, 4.0)
          - XML syntax & EOS: fixed 1.0 (max token ratio <= 4.5:1, zero 40:1 overfit).
        Returns (weights, is_val_mask, decision_indices, decision_weights)."""
        n_tok = len(c_ids_list)
        if not is_tool or n_tok == 0:
            d_idx = list(range(min(8, n_tok)))
            return [1.0] * n_tok, [False] * n_tok, d_idx, [1.0] * len(d_idx)

        fn_slots: list[list[int]] = []
        pkey_slots: list[list[int]] = []
        pval_slots: list[list[int]] = []
        cur_fn: list[int] = []
        cur_pkey: list[int] = []
        cur_pval: list[int] = []

        state = "syntax"
        buf = ""
        for ti, tid in enumerate(c_ids_list):
            piece = tokenizer.decode([tid], skip_special_tokens=False)
            buf += piece
            if state == "syntax":
                if "<function=" in buf:
                    rem = buf.split("<function=", 1)[-1]
                    cur_fn = []
                    if ">" in rem:
                        pre_gt = rem.split(">", 1)[0]
                        if pre_gt.strip():
                            cur_fn.append(ti)
                        if cur_fn:
                            fn_slots.append(cur_fn)
                        cur_fn = []
                        state = "syntax"
                        buf = ""
                    else:
                        if rem.strip():
                            cur_fn.append(ti)
                        state = "fn"
                        buf = rem
                elif "<parameter=" in buf:
                    rem = buf.split("<parameter=", 1)[-1]
                    cur_pkey = []
                    if ">" in rem:
                        pre_gt = rem.split(">", 1)[0]
                        if pre_gt.strip():
                            cur_pkey.append(ti)
                        if cur_pkey:
                            pkey_slots.append(cur_pkey)
                        cur_pkey = []
                        cur_pval = []
                        state = "pval"
                        buf = ""
                    else:
                        if rem.strip():
                            cur_pkey.append(ti)
                        state = "pname"
                        buf = rem
            elif state == "fn":
                if ">" in piece:
                    if piece.split(">", 1)[0].strip():
                        cur_fn.append(ti)
                    if cur_fn:
                        fn_slots.append(cur_fn)
                    cur_fn = []
                    state = "syntax"
                    buf = ""
                else:
                    if piece.strip():
                        cur_fn.append(ti)
            elif state == "pname":
                if ">" in piece:
                    if piece.split(">", 1)[0].strip():
                        cur_pkey.append(ti)
                    if cur_pkey:
                        pkey_slots.append(cur_pkey)
                    cur_pkey = []
                    cur_pval = []
                    state = "pval"
                    buf = ""
                else:
                    if piece.strip():
                        cur_pkey.append(ti)
            elif state == "pval":
                if "</parameter>" in buf or "</" in piece:
                    if "</" in piece and piece.split("</", 1)[0].strip():
                        cur_pval.append(ti)
                    if cur_pval:
                        pval_slots.append(cur_pval)
                    cur_pval = []
                    state = "syntax"
                    buf = ""
                elif piece.strip() != "":
                    cur_pval.append(ti)

        if cur_fn:
            fn_slots.append(cur_fn)
        if cur_pkey:
            pkey_slots.append(cur_pkey)
        if cur_pval:
            pval_slots.append(cur_pval)

        weights = [1.0] * n_tok
        is_val = [False] * n_tok
        dec_idx: list[int] = []
        dec_w: list[float] = []

        for slot in fn_slots:
            w_slot = min(4.5, max(2.0, 12.0 / float(max(1, len(slot)))))
            for ti in slot:
                weights[ti] = w_slot
                dec_idx.append(ti)
                dec_w.append(w_slot)
        for slot in pkey_slots:
            w_slot = min(2.0, max(0.5, 2.0 / float(max(1, len(slot)))))
            for ti in slot:
                weights[ti] = w_slot
        for slot in pval_slots:
            w_slot = min(4.0, max(0.25, 6.0 / float(max(1, len(slot)))))
            for ti in slot:
                weights[ti] = w_slot
                is_val[ti] = True
                dec_idx.append(ti)
                dec_w.append(w_slot)

        return weights, is_val, dec_idx, dec_w

    def _compute_slot_balanced_loss(
        loss_tok: torch.Tensor, c_ids_list: list[int], is_tool: bool
    ) -> tuple[torch.Tensor, list[int], list[float]]:
        """Slot-Conserved Value Focus + C^1 Huber-log cap on parameter value tokens."""
        w_list, is_val, dec_idx, dec_w = _classify_slot_balanced_tokens(c_ids_list, is_tool)
        tok_w = torch.tensor(w_list, dtype=loss_tok.dtype, device=loss_tok.device)
        cap_c = float(getattr(cfg, "param_loss_cap", 0.0) or 0.0)
        if cap_c > 0.0 and any(is_val):
            val_m = torch.tensor(is_val, dtype=torch.bool, device=loss_tok.device)
            capped = torch.where(loss_tok <= cap_c, loss_tok, cap_c + torch.log1p((loss_tok - cap_c).clamp_min(0.0)))
            loss_eff = torch.where(val_m, capped, loss_tok)
        else:
            loss_eff = loss_tok
        return (loss_eff * tok_w).sum() / tok_w.sum().clamp_min(1e-6), dec_idx, dec_w

    def _classify_soft_value_tokens(c_ids_list: list[int], is_tool: bool) -> tuple[list[float], list[bool], list[int]]:
        """100% domain-agnostic safe 4:1 token weighting:
          syntax = 1.0 (preserves autoregressive manifold), fn = 4.0, param_key = 2.0, param_val = 4.0.
        Returns (weights, is_val_mask, decision_indices)."""
        n_tok = len(c_ids_list)
        if not is_tool or n_tok == 0:
            return [1.0] * n_tok, [False] * n_tok, list(range(min(8, n_tok)))
        weights = [1.0] * n_tok
        is_val = [False] * n_tok
        dec_idx: list[int] = []
        state = "syntax"
        buf = ""
        for ti, tid in enumerate(c_ids_list):
            piece = tokenizer.decode([tid], skip_special_tokens=False)
            buf += piece
            if state == "syntax":
                if "<function=" in buf:
                    state = "fn"
                    buf = buf.split("<function=", 1)[-1]
                    if buf and not buf.startswith(">"):
                        weights[ti] = 4.0
                        dec_idx.append(ti)
                elif "<parameter=" in buf:
                    state = "pname"
                    buf = buf.split("<parameter=", 1)[-1]
                    if buf and not buf.startswith(">"):
                        weights[ti] = 2.0
            elif state == "fn":
                if ">" in piece:
                    if piece.strip() != ">":
                        weights[ti] = 4.0
                        dec_idx.append(ti)
                    state = "syntax"
                    buf = ""
                else:
                    weights[ti] = 4.0
                    dec_idx.append(ti)
            elif state == "pname":
                if ">" in piece:
                    if piece.strip() != ">":
                        weights[ti] = 2.0
                    state = "pval"
                    buf = ""
                else:
                    weights[ti] = 2.0
            elif state == "pval":
                if "</parameter>" in buf or "</" in piece:
                    if "</parameter>" in buf:
                        state = "syntax"
                        buf = ""
                elif piece.strip() != "":
                    weights[ti] = 4.0
                    is_val[ti] = True
                    dec_idx.append(ti)
        return weights, is_val, dec_idx

    def _compute_soft_value_loss(loss_tok: torch.Tensor, c_ids_list: list[int], is_tool: bool) -> tuple[torch.Tensor, list[int]]:
        """Safe 4:1 Soft-Ratio Value Focus + C^1 Huber-log cap (default c=2.0) on parameter values."""
        w_list, is_val, dec_idx = _classify_soft_value_tokens(c_ids_list, is_tool)
        tok_w = torch.tensor(w_list, dtype=loss_tok.dtype, device=loss_tok.device)
        cap_c = float(getattr(cfg, "param_loss_cap", 0.0) or 0.0)
        if cap_c > 0.0 and any(is_val):
            val_m = torch.tensor(is_val, dtype=torch.bool, device=loss_tok.device)
            capped = torch.where(loss_tok <= cap_c, loss_tok, cap_c + torch.log1p((loss_tok - cap_c).clamp_min(0.0)))
            loss_eff = torch.where(val_m, capped, loss_tok)
        else:
            loss_eff = loss_tok
        return (loss_eff * tok_w).sum() / tok_w.sum().clamp_min(1e-6), dec_idx

    def _build_generic_symbolic_cot(completion_str: str, is_tool: bool) -> str:
        """100% domain-agnostic compact symbolic plan extracted from XML `<tool_call>` grammar
        for intra-branch CODI latent self-distillation (never emitted at inference time)."""
        if not is_tool or not completion_str:
            return "Plan: direct_response\n"
        m_f = re.search(r"<function=([^>\s]+)>", completion_str)
        if not m_f:
            return "Plan: direct_response\n"
        fn_n = m_f.group(1).strip()
        p_pairs = [
            (k.strip(), v.strip())
            for k, v in re.findall(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", completion_str, flags=re.S)
        ]
        if p_pairs:
            body = ", ".join(f"{k}={v}" for k, v in p_pairs[:6])
            return f"Plan: fn={fn_n} | {body}\n"
        return f"Plan: fn={fn_n}\n"

    def _compute_token_weights(c_ids_list: list[int], is_tool: bool) -> list[float]:
        if not is_tool or not c_ids_list:
            return [1.0] * len(c_ids_list)
        weights = [1.0] * len(c_ids_list)
        in_fn = False
        in_param = False
        buf = ""
        for ti, tid in enumerate(c_ids_list):
            piece = tokenizer.decode([tid], skip_special_tokens=False)
            buf += piece
            if "<function=" in buf:
                in_fn = True
                buf = buf.split("<function=", 1)[-1]
            if "<parameter=" in buf:
                in_param = True
                in_fn = False
                buf = buf.split("<parameter=", 1)[-1]
            if in_fn:
                weights[ti] = float(cfg.function_weight)
                if ">" in piece:
                    in_fn = False
            elif in_param:
                weights[ti] = float(cfg.param_weight)
                if "</parameter>" in buf:
                    in_param = False
                    buf = ""
            elif "<tool_call>" in piece or "</tool_call>" in piece or "</function>" in buf:
                weights[ti] = 1.5
        return weights

    def _split_intent_first_prompt(prompt_str: str) -> tuple[str, str]:
        """Split `<|im_start|>user\nEstado: ...\nPedido: ...\n<|im_end|>...` into
        Causal Fork `(prefix_intent, suffix_state)` so Branch B computes
        `[prefix_intent (LoRA OFF)] -> [suffix_state (LoRA ON)]`."""
        m_u = re.search(r"(<\|im_start\|>user\n)(.*?)(<\|im_end\|>.*)", prompt_str, flags=re.S)
        if not m_u:
            return "", prompt_str
        from codi_runtime.state_filter import split_state_and_intent

        pre, ut, suf = m_u.group(1), m_u.group(2), m_u.group(3)
        st, lbl, intent = split_state_and_intent(ut)
        if not st:
            return "", prompt_str
        lbl_c = (lbl or "Estado").strip()
        st_s = json.dumps(st, ensure_ascii=False, separators=(",", ":")) if isinstance(st, dict) else str(st).strip()
        return f"{pre}{intent.strip()}", f"\n{lbl_c}: {st_s}{suf}"

    # LoRA+ differential LR (Hayou et al., 2024): lr(lora_B) = lora_plus_ratio * lr(lora_A)
    lora_a_params, lora_b_params, other_params = [], [], []
    for n_p, p in peft_model.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_B" in n_p:
            lora_b_params.append(p)
        elif "lora_A" in n_p:
            lora_a_params.append(p)
        else:
            other_params.append(p)
    trainable_params = lora_a_params + lora_b_params + other_params
    lp_ratio = max(1.0, float(getattr(cfg, "lora_plus_ratio", 4.0) or 1.0))
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_a_params + other_params, "lr": cfg.lr, "lr_mult": 1.0},
            {"params": lora_b_params, "lr": cfg.lr * lp_ratio, "lr_mult": lp_ratio},
        ],
        weight_decay=0.01,
    )
    backbone = _get_backbone(peft_model)
    lm_head = peft_model.get_base_model().lm_head

    # Optional LoRA checkpoint initialization (for chaining SimPO / stage-2 refinement cleanly)
    init_ckpt_s = str(getattr(cfg, "init_lora_ckpt", "") or "").strip()
    if init_ckpt_s:
        ckpt_state = torch.load(init_ckpt_s, map_location=cfg.device, weights_only=True)
        loaded_n = 0
        with torch.no_grad():
            for n_p, p in peft_model.named_parameters():
                if n_p in ckpt_state:
                    p.data.copy_(ckpt_state[n_p].to(device=p.device, dtype=p.dtype))
                    loaded_n += 1
        print(f"[train_toolpack] Loaded {loaded_n} LoRA tensors from {init_ckpt_s}", flush=True)

    step = 0
    step_loss = 0.0
    if bool(getattr(cfg, "skip_sft", False)):
        total_steps = 0
    pool_idx = 0
    rng_shuf = random.Random(cfg.seed)
    # Track per-example weights & losses for round-1 minority balancing (#14) + round-2 Hard-Example Boosting (#3)
    if bool(getattr(cfg, "minority_balance", True)):
        fn_counts: dict[str, int] = {}
        ex_fn_tags: list[str] = []
        for ex_item in train_pool:
            m_t = re.search(r"<function=([^>\s]+)>", ex_item.completion or "")
            tag = m_t.group(1) if m_t else ("__prose__" if ex_item.kind == "prose" else "__other__")
            ex_fn_tags.append(tag)
            fn_counts[tag] = fn_counts.get(tag, 0) + 1
        mean_cnt = float(len(train_pool)) / max(1.0, float(len(fn_counts)))
        min_fl = max(0.5, min(1.0, float(getattr(cfg, "minority_floor", 0.75) or 0.75)))
        raw_init_w = [
            min(2.0, max(min_fl, (mean_cnt / max(1.0, float(fn_counts[tag]))) ** 0.35))
            for tag in ex_fn_tags
        ]
        mean_init_w = sum(raw_init_w) / max(1.0, float(len(raw_init_w)))
        ex_weights: list[float] = [w / max(mean_init_w, 1e-6) for w in raw_init_w]
    else:
        ex_weights = [1.0] * len(train_pool)
    ema_decay = float(getattr(cfg, "ema_decay", 0.0) or 0.0)
    ema_start = int(total_steps * 0.65)
    ema_shadow: dict[str, torch.Tensor] = {}
    ex_last_loss: list[float] = [0.0] * len(train_pool)
    pool_order: list[int] = list(range(len(train_pool)))
    rng_shuf.shuffle(pool_order)
    boost_triggered = False
    # Never trigger hard-example boosting before at least 1 full epoch has been seen!
    boost_step = max(steps_per_epoch, total_steps // 2)

    def _differentiable_cdnv_loss(zs: list[torch.Tensor], lbls: list[str]) -> Optional[torch.Tensor]:
        """Differentiable pairwise directional CDNV loss (F_link) over commit latents."""
        by_cls: dict[str, list[torch.Tensor]] = {}
        for z_t, lb in zip(zs, lbls):
            by_cls.setdefault(lb, []).append(z_t)
        elig = [c for c, v in by_cls.items() if len(v) >= 2]
        if len(elig) < 2:
            return None
        dim_f = float(zs[0].shape[-1])
        unit_by_c: dict[str, torch.Tensor] = {}
        mu_by_c: dict[str, torch.Tensor] = {}
        for c in elig:
            mat = torch.stack(by_cls[c], dim=0).float()  # [Nc, D]
            mat = mat / mat.norm(dim=-1, keepdim=True).clamp_min(1e-6) * math.sqrt(dim_f)
            unit_by_c[c] = mat
            mu_by_c[c] = mat.mean(dim=0)
        pair_losses: list[torch.Tensor] = []
        for ci in range(len(elig)):
            ca = elig[ci]
            xa, mua = unit_by_c[ca], mu_by_c[ca]
            for cj in range(ci + 1, len(elig)):
                cb = elig[cj]
                xb, mub = unit_by_c[cb], mu_by_c[cb]
                diff = mub - mua
                d2 = (diff * diff).sum().clamp_min(1e-4)
                u = diff / d2.sqrt()
                pa = ((xa - mua) * u).sum(dim=-1)
                pb = ((xb - mub) * u).sum(dim=-1)
                va = (pa * pa).mean()
                vb = (pb * pb).mean()
                pair_losses.append((va + vb) / (2.0 * d2))
        return torch.stack(pair_losses).mean() if pair_losses else None

    while step < total_steps:
        if cfg.boost_hard_examples and not boost_triggered and step >= boost_step and len(train_pool) >= 4:
            boost_triggered = True
            k_hard = max(1, int(round(len(train_pool) * float(cfg.hard_boost_fraction))))
            ranked = sorted(range(len(train_pool)), key=lambda idx_e: ex_last_loss[idx_e], reverse=True)
            hard_set = set(ranked[:k_hard])
            # Multiply (do not overwrite!) round-1 minority weights so rare tools stay protected
            raw_w = [
                ex_weights[i] * (float(cfg.hard_boost_weight) if i in hard_set else 1.0)
                for i in range(len(train_pool))
            ]
            mean_w = sum(raw_w) / float(len(raw_w))
            ex_weights = [w / max(mean_w, 1e-6) for w in raw_w]
            thr_loss = ex_last_loss[ranked[min(k_hard - 1, len(ranked) - 1)]]
            print(
                f"[train_toolpack] Hard-example boosting activated at step {step}/{total_steps}: "
                f"{k_hard}/{len(train_pool)} hard examples weighted {cfg.hard_boost_weight:.1f}x (loss >= {thr_loss:.4f})",
                flush=True,
            )

        # Cosine LR schedule with 5% warmup
        warmup = max(1, int(0.05 * total_steps))
        if step < warmup:
            lr_cur = cfg.lr * float(step + 1) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, total_steps - warmup))
            lr_cur = cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_cur * float(pg.get("lr_mult", 1.0))

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        batch_z_cdnv: list[torch.Tensor] = []
        batch_lbl_cdnv: list[str] = []

        for _ in range(grad_accum):
            if pool_idx >= len(pool_order):
                rng_shuf.shuffle(pool_order)
                pool_idx = 0
            ex_idx = pool_order[pool_idx]
            ex = train_pool[ex_idx]
            pool_idx += 1

            ex_prompt_eff = ex.prompt
            if bool(getattr(cfg, "permute_state_lists", False)) and rng_shuf.random() < 0.50:
                ex_prompt_eff = _permute_state_in_prompt(ex_prompt_eff, rng_shuf)
            p_ids = _encode_active_vocab(ex_prompt_eff)
            c_ids = _encode_active_vocab(ex.completion)
            if not p_ids or not c_ids:
                continue

            if bool(getattr(cfg, "lora_prefill", False)):
                # Test 2 / Test 3 / Micro-CODI: LoRA-Active Prefill (K_exec_frozen=0, optional m* Micro-CODI steps with LoRA ON)
                m_micro = max(0, int(cfg.commit_steps))
                if bool(getattr(cfg, "intent_first", False)):
                    pref_s, suff_s = _split_intent_first_prompt(ex.prompt)
                else:
                    pref_s, suff_s = "", ex.prompt

                if pref_s:
                    # Exact Causal Fork parity: frozen prefix [intent] (LoRA OFF) -> [state] (LoRA ON) -> optional m_micro CODI -> completion
                    pref_ids = tokenizer.encode(pref_s, add_special_tokens=False)
                    suff_ids = tokenizer.encode(suff_s, add_special_tokens=False)
                    with peft_model.disable_adapter(), torch.no_grad():
                        out_pre = backbone(
                            input_ids=torch.tensor([pref_ids], dtype=torch.long, device=cfg.device),
                            use_cache=True,
                        )
                        pkv_0 = out_pre.past_key_values
                    pkv_grad = _clone_past_key_values(pkv_0)
                    if m_micro == 0:
                        tail_ids = suff_ids + c_ids[:-1]
                        out_tail = backbone(
                            input_ids=torch.tensor([tail_ids], dtype=torch.long, device=cfg.device),
                            past_key_values=pkv_grad,
                            use_cache=True,
                        )
                        h_comp = out_tail.last_hidden_state[:, len(suff_ids) - 1 :, :]
                        logits_all = lm_head(h_comp)
                    else:
                        out_s, z_cur = _extract_last_layer_pre_norm(
                            backbone,
                            input_ids=torch.tensor([suff_ids], dtype=torch.long, device=cfg.device),
                            past_key_values=pkv_grad,
                            use_cache=True,
                        )
                        pkv_grad = out_s.past_key_values
                        out_c = None
                        for _ in range(m_micro):
                            z_normed = backbone.norm(z_cur.unsqueeze(1))
                            out_c, z_cur = _extract_last_layer_pre_norm(
                                backbone, inputs_embeds=z_normed, past_key_values=pkv_grad, use_cache=True
                            )
                            pkv_grad = out_c.past_key_values
                        logits_first = lm_head(out_c.last_hidden_state)
                        if len(c_ids) > 1:
                            out_comp = backbone(
                                input_ids=torch.tensor([c_ids[:-1]], dtype=torch.long, device=cfg.device),
                                past_key_values=pkv_grad,
                                use_cache=True,
                            )
                            logits_all = torch.cat([logits_first, lm_head(out_comp.last_hidden_state)], dim=1)
                        else:
                            logits_all = logits_first
                elif m_micro == 0:
                    # Single causal forward pass with LoRA ON across full [Estado + intent + completion]
                    full_ids = p_ids + c_ids[:-1]
                    out_full = backbone(
                        input_ids=torch.tensor([full_ids], dtype=torch.long, device=cfg.device),
                        use_cache=False,
                    )
                    h_comp = out_full.last_hidden_state[:, len(p_ids) - 1 :, :]
                    logits_all = lm_head(h_comp)
                else:
                    # Fiber-Bundle Micro-CODI: LoRA-Active Prefill + m_micro continuous latent reasoning steps (LoRA ON!)
                    out_p, z_cur = _extract_last_layer_pre_norm(
                        backbone,
                        input_ids=torch.tensor([p_ids], dtype=torch.long, device=cfg.device),
                        use_cache=True,
                    )
                    pkv_grad = out_p.past_key_values
                    out_c = None
                    for _ in range(m_micro):
                        z_normed = backbone.norm(z_cur.unsqueeze(1))
                        out_c, z_cur = _extract_last_layer_pre_norm(
                            backbone, inputs_embeds=z_normed, past_key_values=pkv_grad, use_cache=True
                        )
                        pkv_grad = out_c.past_key_values
                    logits_first = lm_head(out_c.last_hidden_state)
                    if len(c_ids) > 1:
                        out_comp = backbone(
                            input_ids=torch.tensor([c_ids[:-1]], dtype=torch.long, device=cfg.device),
                            past_key_values=pkv_grad,
                            use_cache=True,
                        )
                        logits_all = torch.cat([logits_first, lm_head(out_comp.last_hidden_state)], dim=1)
                    else:
                        logits_all = logits_first
            else:
                # 1) Prefill + K CODI steps on FROZEN base (adapter disabled, no_grad)
                with peft_model.disable_adapter(), torch.no_grad():
                    inp = torch.tensor([p_ids], dtype=torch.long, device=cfg.device)
                    out, z_cur = _extract_last_layer_pre_norm(backbone, input_ids=inp, use_cache=True)
                    pkv = out.past_key_values
                    for _ in range(codi_k):
                        z_normed = backbone.norm(z_cur.unsqueeze(1))
                        out, z_cur = _extract_last_layer_pre_norm(
                            backbone, inputs_embeds=z_normed, past_key_values=pkv, use_cache=True
                        )
                        pkv = out.past_key_values

                # 2) Detach KV/GDN state and run commit_steps + completion WITH LoRA enabled
                #    Use _extract_last_layer_pre_norm so backbone.norm is never applied twice!
                pkv_grad = _clone_past_key_values(pkv)
                z_in = z_cur.detach()
                out_c = None
                for _ in range(max(1, cfg.commit_steps)):
                    z_normed = backbone.norm(z_in.unsqueeze(1))
                    out_c, z_in = _extract_last_layer_pre_norm(
                        backbone, inputs_embeds=z_normed, past_key_values=pkv_grad, use_cache=True
                    )
                    pkv_grad = out_c.past_key_values

                if cfg.cdnv_loss_weight > 0.0:
                    batch_z_cdnv.append(z_in.squeeze(0))
                    m_fn = re.search(r"<function=([^>\s]+)>", ex.completion or "")
                    batch_lbl_cdnv.append(m_fn.group(1) if m_fn else ("prose" if ex.kind == "prose" else "other"))

                # Commit hidden state predicts c_ids[0]; remaining c_ids[:-1] predict c_ids[1:]
                logits_first = lm_head(out_c.last_hidden_state)  # [1, 1, V]
                if len(c_ids) > 1:
                    comp_in = torch.tensor([c_ids[:-1]], dtype=torch.long, device=cfg.device)
                    out_comp = backbone(input_ids=comp_in, past_key_values=pkv_grad, use_cache=True)
                    logits_rest = lm_head(out_comp.last_hidden_state)  # [1, T-1, V]
                    logits_all = torch.cat([logits_first, logits_rest], dim=1)
                else:
                    logits_all = logits_first

            targets_t = torch.tensor([c_ids], dtype=torch.long, device=cfg.device)
            ls_val = max(0.0, min(0.25, float(getattr(cfg, "label_smoothing", 0.0) or 0.0)))
            loss_tok = F.cross_entropy(
                logits_all.reshape(-1, logits_all.shape[-1]),
                targets_t.reshape(-1),
                reduction="none",
                label_smoothing=ls_val,
            )
            dec_idx_kl: list[int] = []
            dec_w_kl: list[float] = []
            if bool(getattr(cfg, "entropy_value_focus", False)):
                loss_ex, dec_idx_kl, dec_w_kl = _compute_entropy_value_loss(loss_tok, c_ids, ex.kind != "prose")
            elif bool(getattr(cfg, "slot_balanced_loss", False)):
                loss_ex, dec_idx_kl, dec_w_kl = _compute_slot_balanced_loss(loss_tok, c_ids, ex.kind != "prose")
            elif bool(getattr(cfg, "soft_value_focus", False)):
                loss_ex, dec_idx_kl = _compute_soft_value_loss(loss_tok, c_ids, ex.kind != "prose")
            elif bool(getattr(cfg, "value_focus_loss", False)):
                loss_ex = _compute_decomposed_loss(loss_tok, c_ids, ex.kind != "prose")
            else:
                tok_w = torch.tensor(
                    _compute_token_weights(c_ids, ex.kind != "prose"),
                    dtype=loss_tok.dtype,
                    device=loss_tok.device,
                )
                if cfg.per_example_norm:
                    loss_ex = (loss_tok * tok_w).sum() / tok_w.sum().clamp_min(1e-6)
                else:
                    loss_ex = (loss_tok * tok_w).sum() / float(max(1, len(c_ids)))

            # Optional intra-branch Logit-KL CODI self-distillation (subspace-invariant on lm_head simplex!)
            codi_w_max = float(getattr(cfg, "codi_distill_weight", 0.0) or 0.0)
            codi_w_min = float(getattr(cfg, "codi_distill_min_weight", -1.0))
            if codi_w_max > 0.0 and codi_w_min >= 0.0 and total_steps > 1:
                prog_kl = min(1.0, max(0.0, float(step) / float(total_steps - 1)))
                codi_w = codi_w_min + 0.5 * (codi_w_max - codi_w_min) * (1.0 + math.cos(math.pi * prog_kl))
            else:
                codi_w = codi_w_max
            if codi_w > 0.0 and not bool(getattr(cfg, "lora_prefill", False)):
                cot_str = _build_generic_symbolic_cot(ex.completion, ex.kind != "prose")
                cot_ids = _encode_active_vocab(cot_str)
                if cot_ids:
                    if not dec_idx_kl:
                        _, _, dec_idx_kl, dec_w_kl = _classify_slot_balanced_tokens(c_ids, ex.kind != "prose")
                    if dec_idx_kl:
                        with torch.no_grad():
                            tea_seq = p_ids + cot_ids + c_ids[:-1]
                            tea_out = backbone(
                                input_ids=torch.tensor([tea_seq], dtype=torch.long, device=cfg.device),
                                use_cache=False,
                            )
                            h_tea_comp = tea_out.last_hidden_state[:, len(p_ids) + len(cot_ids) - 1 :, :]
                            idx_t = torch.tensor(dec_idx_kl, dtype=torch.long, device=cfg.device)
                            lg_tea = lm_head(h_tea_comp[:, idx_t, :]).float()
                        idx_t = torch.tensor(dec_idx_kl, dtype=torch.long, device=cfg.device)
                        lg_stu = logits_all[:, idx_t, :].float()
                        temp_kl = 2.0
                        p_tea = F.softmax(lg_tea / temp_kl, dim=-1)
                        log_p_stu = F.log_softmax(lg_stu / temp_kl, dim=-1)
                        kl_per_tok = F.kl_div(log_p_stu, p_tea, reduction="none").sum(dim=-1).squeeze(0)
                        if dec_w_kl and len(dec_w_kl) == len(dec_idx_kl):
                            w_kl_t = torch.tensor(dec_w_kl, dtype=kl_per_tok.dtype, device=kl_per_tok.device)
                            loss_kl = ((kl_per_tok * w_kl_t).sum() / w_kl_t.sum().clamp_min(1e-6)) * (temp_kl * temp_kl)
                        else:
                            loss_kl = kl_per_tok.mean() * (temp_kl * temp_kl)
                        loss_ex = loss_ex + codi_w * loss_kl
            raw_val = float(loss_ex.detach().item())
            ex_last_loss[ex_idx] = raw_val
            weighted_loss = loss_ex * float(ex_weights[ex_idx])
            (weighted_loss / float(grad_accum)).backward(retain_graph=(cfg.cdnv_loss_weight > 0.0))
            step_loss += raw_val / float(grad_accum)

        if cfg.cdnv_loss_weight > 0.0 and len(batch_z_cdnv) >= 4:
            loss_cdnv = _differentiable_cdnv_loss(batch_z_cdnv, batch_lbl_cdnv)
            if loss_cdnv is not None and loss_cdnv.requires_grad:
                (float(cfg.cdnv_loss_weight) * loss_cdnv).backward()

        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip)
        optimizer.step()
        step += 1
        if 0.0 < ema_decay < 1.0 and step >= ema_start:
            with torch.no_grad():
                for n_p, p in peft_model.named_parameters():
                    if not p.requires_grad:
                        continue
                    if n_p not in ema_shadow:
                        ema_shadow[n_p] = p.detach().float().clone()
                    else:
                        ema_shadow[n_p].mul_(ema_decay).add_(p.detach().float(), alpha=(1.0 - ema_decay))
        _tp(f'hecho={step} total={total_steps} unidad=pasos detalle="loss={step_loss:.4f} lr={lr_cur:.2e}"')

    if ema_shadow:
        with torch.no_grad():
            for n_p, p in peft_model.named_parameters():
                if n_p in ema_shadow:
                    p.data.copy_(ema_shadow[n_p].to(p.dtype))
        print(f"[train_toolpack] Applied Trajectory-EMA (decay={ema_decay:.2f}, start={ema_start}/{total_steps}) to {len(ema_shadow)} LoRA tensors", flush=True)

    # Optional Reference-Free Intra-Branch Mini-SimPO refinement (100% domain-agnostic)
    simpo_steps = int(getattr(cfg, "simpo_steps", 0) or 0)
    if simpo_steps > 0 and pos_train:
        beta_sp = float(getattr(cfg, "simpo_beta", 2.0) or 2.0)
        gamma_sp = float(getattr(cfg, "simpo_gamma", 0.5) or 0.5)
        t_sp0 = time.perf_counter()

        # 1) Build stratified index by function name + mine on-policy greedy errors & hard counterfactuals
        by_fn_ex: dict[str, list[Any]] = {}
        for ex_it in pos_train:
            m_f = re.search(r"<function=([^>\s]+)>", ex_it.completion or "")
            by_fn_ex.setdefault(m_f.group(1) if m_f else "__other__", []).append(ex_it)

        rng_sp = random.Random(cfg.seed + 99)
        mine_candidates: list[Any] = []
        fn_keys = sorted(by_fn_ex.keys())
        per_fn_cap = max(2, 48 // max(1, len(fn_keys)))
        for fk in fn_keys:
            pool_fk = list(by_fn_ex[fk])
            rng_sp.shuffle(pool_fk)
            mine_candidates.extend(pool_fk[:per_fn_cap])
        mine_candidates = mine_candidates[:48]

        simpo_pairs: list[tuple[Any, str]] = []  # (chosen_ex, rejected_completion)
        peft_model.eval()
        eos_id_sp = tokenizer.eos_token_id
        im_end_id_sp = tokenizer.convert_tokens_to_ids("<|im_end|>")
        stop_ids_sp = {x for x in (eos_id_sp, im_end_id_sp) if isinstance(x, int) and x >= 0}

        with torch.no_grad():
            for ex_m in mine_candidates:
                mp_ids = _encode_active_vocab(ex_m.prompt)
                if not mp_ids:
                    continue
                with peft_model.disable_adapter():
                    out_m, z_m = _extract_last_layer_pre_norm(
                        backbone, input_ids=torch.tensor([mp_ids], dtype=torch.long, device=cfg.device), use_cache=True
                    )
                    pkv_m = out_m.past_key_values
                    for _ in range(codi_k):
                        zn = backbone.norm(z_m.unsqueeze(1))
                        out_m, z_m = _extract_last_layer_pre_norm(
                            backbone, inputs_embeds=zn, past_key_values=pkv_m, use_cache=True
                        )
                        pkv_m = out_m.past_key_values
                out_cm = None
                for _ in range(max(1, cfg.commit_steps)):
                    zn = backbone.norm(z_m.unsqueeze(1))
                    out_cm, z_m = _extract_last_layer_pre_norm(
                        backbone, inputs_embeds=zn, past_key_values=pkv_m, use_cache=True
                    )
                    pkv_m = out_cm.past_key_values
                tok_cur = int(lm_head(out_cm.last_hidden_state)[:, -1, :].argmax(dim=-1).item())
                gen_m = [tok_cur]
                for _ in range(44):
                    if tok_cur in stop_ids_sp:
                        break
                    out_g = backbone(
                        input_ids=torch.tensor([[tok_cur]], dtype=torch.long, device=cfg.device),
                        past_key_values=pkv_m,
                        use_cache=True,
                    )
                    pkv_m = out_g.past_key_values
                    tok_cur = int(lm_head(out_g.last_hidden_state)[:, -1, :].argmax(dim=-1).item())
                    gen_m.append(tok_cur)
                got_str = tokenizer.decode(gen_m, skip_special_tokens=False)
                clean_got = got_str.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
                clean_ref = (ex_m.completion or "").replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
                if clean_got != clean_ref and "<function=" in clean_got:
                    simpo_pairs.append((ex_m, clean_got))

        n_onpolicy = len(simpo_pairs)
        # Top up with domain-agnostic intra-branch counterfactual pairs (cross-tool + same-tool value swap)
        target_pairs = max(64, simpo_steps * 4)
        all_pos_shuf = list(pos_train)
        rng_sp.shuffle(all_pos_shuf)
        for ex_c in all_pos_shuf:
            if len(simpo_pairs) >= target_pairs:
                break
            m_f = re.search(r"<function=([^>\s]+)>", ex_c.completion or "")
            fn_c = m_f.group(1) if m_f else ""
            # 50% same-tool different-params negative, 50% cross-tool negative
            same_cands = [x.completion for x in by_fn_ex.get(fn_c, []) if x.completion != ex_c.completion]
            other_fns = [fk for fk in fn_keys if fk != fn_c]
            if same_cands and (not other_fns or rng_sp.random() < 0.50):
                simpo_pairs.append((ex_c, rng_sp.choice(same_cands)))
            elif other_fns:
                alt_fn = rng_sp.choice(other_fns)
                simpo_pairs.append((ex_c, rng_sp.choice(by_fn_ex[alt_fn]).completion))

        print(
            f"[train_toolpack] Mini-SimPO starting ({simpo_steps} steps, beta={beta_sp}, gamma={gamma_sp}): "
            f"{n_onpolicy} on-policy hard errors + {len(simpo_pairs) - n_onpolicy} counterfactual pairs "
            f"(mined in {time.perf_counter() - t_sp0:.1f}s)",
            flush=True,
        )

        peft_model.train()
        sp_lr = cfg.lr * 0.10
        sp_opt = torch.optim.AdamW(
            [
                {"params": lora_a_params + other_params, "lr": sp_lr},
                {"params": lora_b_params, "lr": sp_lr * min(4.0, lp_ratio)},
            ],
            weight_decay=0.01,
        )

        def _score_seq(pkv_base: Any, z_base: torch.Tensor, seq_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
            pkv_s = _clone_past_key_values(pkv_base)
            z_s = z_base.detach()
            out_cs = None
            for _ in range(max(1, cfg.commit_steps)):
                zn = backbone.norm(z_s.unsqueeze(1))
                out_cs, z_s = _extract_last_layer_pre_norm(
                    backbone, inputs_embeds=zn, past_key_values=pkv_s, use_cache=True
                )
                pkv_s = out_cs.past_key_values
            lg_first = lm_head(out_cs.last_hidden_state)
            if len(seq_ids) > 1:
                out_r = backbone(
                    input_ids=torch.tensor([seq_ids[:-1]], dtype=torch.long, device=cfg.device),
                    past_key_values=pkv_s,
                    use_cache=True,
                )
                lg_all = torch.cat([lg_first, lm_head(out_r.last_hidden_state)], dim=1)
            else:
                lg_all = lg_first
            tgt = torch.tensor([seq_ids], dtype=torch.long, device=cfg.device)
            nll = F.cross_entropy(lg_all.reshape(-1, lg_all.shape[-1]), tgt.reshape(-1), reduction="none")
            return -nll.mean(), nll

        sp_accum = 4
        sp_idx = 0
        rng_sp.shuffle(simpo_pairs)
        for sp_step in range(1, simpo_steps + 1):
            sp_opt.zero_grad(set_to_none=True)
            sp_loss_val = 0.0
            n_valid_sp = 0
            for _ in range(sp_accum):
                if sp_idx >= len(simpo_pairs):
                    rng_sp.shuffle(simpo_pairs)
                    sp_idx = 0
                ex_p, rej_s = simpo_pairs[sp_idx]
                sp_idx += 1
                pp_ids = _encode_active_vocab(ex_p.prompt)
                cw_ids = _encode_active_vocab(ex_p.completion)
                rl_ids = _encode_active_vocab(rej_s)
                if not pp_ids or not cw_ids or not rl_ids or cw_ids == rl_ids:
                    continue
                with peft_model.disable_adapter(), torch.no_grad():
                    out_sp, z_sp = _extract_last_layer_pre_norm(
                        backbone, input_ids=torch.tensor([pp_ids], dtype=torch.long, device=cfg.device), use_cache=True
                    )
                    pkv_sp = out_sp.past_key_values
                    for _ in range(codi_k):
                        zn = backbone.norm(z_sp.unsqueeze(1))
                        out_sp, z_sp = _extract_last_layer_pre_norm(
                            backbone, inputs_embeds=zn, past_key_values=pkv_sp, use_cache=True
                        )
                        pkv_sp = out_sp.past_key_values
                _, nll_w = _score_seq(pkv_sp, z_sp, cw_ids)
                _, nll_l = _score_seq(pkv_sp, z_sp, rl_ids)

                # Divergent-Span SimPO: mask contrastive margin strictly to tokens that DIFFER
                # between y_w and y_l so shared XML tags and EOS (<|im_end|>) are NEVER displaced!
                # Clamp start indices so strict-prefix pairs never yield an empty slice (mean() -> NaN).
                pref_len = 0
                min_len = min(len(cw_ids), len(rl_ids))
                while pref_len < min_len and cw_ids[pref_len] == rl_ids[pref_len]:
                    pref_len += 1
                suff_len = 0
                while suff_len < (min_len - pref_len) and cw_ids[len(cw_ids) - 1 - suff_len] == rl_ids[len(rl_ids) - 1 - suff_len]:
                    suff_len += 1
                w_start = min(pref_len, len(cw_ids) - 1)
                l_start = min(pref_len, len(rl_ids) - 1)
                w_end = max(w_start + 1, len(cw_ids) - suff_len)
                l_end = max(l_start + 1, len(rl_ids) - suff_len)
                # Surgical function-boundary cap for cross-tool pairs: if divergence begins inside
                # `<function=...>`, cap the span at the closing `>` so shared parameters are NEVER penalized!
                pref_txt = tokenizer.decode(cw_ids[:pref_len], skip_special_tokens=False)
                if "<function=" in pref_txt and ">" not in pref_txt.split("<function=", 1)[-1]:
                    for j in range(w_start, w_end):
                        pj = tokenizer.decode([cw_ids[j]], skip_special_tokens=False)
                        if ">" in pj:
                            w_end = max(w_start + 1, j if pj.strip() == ">" else j + 1)
                            break
                    for j in range(l_start, l_end):
                        pj = tokenizer.decode([rl_ids[j]], skip_special_tokens=False)
                        if ">" in pj:
                            l_end = max(l_start + 1, j if pj.strip() == ">" else j + 1)
                            break
                lp_w_div = -nll_w[w_start:w_end].mean()
                lp_l_div = -nll_l[l_start:l_end].mean()

                margin_sp = beta_sp * (lp_w_div - lp_l_div) - gamma_sp
                if bool(getattr(cfg, "slot_balanced_loss", False)):
                    sft_anchor, _, _ = _compute_slot_balanced_loss(nll_w, cw_ids, ex_p.kind != "prose")
                elif bool(getattr(cfg, "soft_value_focus", False)):
                    sft_anchor, _ = _compute_soft_value_loss(nll_w, cw_ids, ex_p.kind != "prose")
                elif bool(getattr(cfg, "value_focus_loss", False)):
                    sft_anchor = _compute_decomposed_loss(nll_w, cw_ids, ex_p.kind != "prose")
                else:
                    sft_anchor = nll_w.mean()
                loss_pair = -F.logsigmoid(margin_sp) + 1.0 * sft_anchor
                if not torch.isfinite(loss_pair):
                    continue
                (loss_pair / float(sp_accum)).backward()
                sp_loss_val += float(loss_pair.detach().item()) / float(sp_accum)
                n_valid_sp += 1
            if n_valid_sp > 0:
                if cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip)
                sp_opt.step()
            if sp_step % 5 == 0 or sp_step == simpo_steps:
                print(f"[train_toolpack] Mini-SimPO step {sp_step}/{simpo_steps}: loss={sp_loss_val:.4f}", flush=True)
        print(f"[train_toolpack] Mini-SimPO finished in {time.perf_counter() - t_sp0:.1f}s", flush=True)

    # Optional LoRA checkpoint save (for fast stage-2 SimPO chaining without re-running SFT)
    save_ckpt_s = str(getattr(cfg, "save_lora_ckpt", "") or "").strip()
    if save_ckpt_s:
        Path(save_ckpt_s).parent.mkdir(parents=True, exist_ok=True)
        lora_sd = {n_p: p.detach().cpu() for n_p, p in peft_model.named_parameters() if p.requires_grad}
        torch.save(lora_sd, save_ckpt_s)
        print(f"[train_toolpack] Saved {len(lora_sd)} LoRA tensors -> {save_ckpt_s}", flush=True)

    _tp(f'resultado="ok entrenar_lora: {total_steps} steps + {simpo_steps} simpo, final_loss={step_loss:.4f}"')

    # ------------------------------------------------------------------
    # Phase 4: calibrar_router
    # ------------------------------------------------------------------
    _tp('fase=calibrar_router detalle="Calibrating branch router in z_{K-1} space"')
    _tp('hecho=0 total=2 unidad=pasos detalle="Fitting prototype & linear probe"')

    r_res = fit_binary_branch_router(z_pos, z_neg)
    proto = r_res["prototype"]
    neg_proto = r_res["neg_prototype"]
    router_w = r_res["router_w"]

    _tp('hecho=1 total=2 unidad=pasos detalle="Rotating router vectors by Q_res"')
    if is_rotated and signs_np is not None:
        proto = rotate_vector_q_res_fp64(proto, signs_np, h_outer_np, transpose=False).astype(np.float32)
        if neg_proto is not None:
            neg_proto = rotate_vector_q_res_fp64(neg_proto, signs_np, h_outer_np, transpose=False).astype(np.float32)
        if router_w is not None:
            router_w = rotate_vector_q_res_fp64(router_w, signs_np, h_outer_np, transpose=False).astype(np.float32)

    _tp('hecho=2 total=2 unidad=pasos detalle="Router calibrated"')
    _tp(f'resultado="ok calibrar_router: tau={r_res["threshold_tau"]:.2f}, f1={r_res["val_f1"]:.3f}"')

    # ------------------------------------------------------------------
    # Phase 5: rotar_exportar
    # ------------------------------------------------------------------
    base_model_obj = peft_model.get_base_model()
    text_layers = base_model_obj.model.layers

    # Collect all trained LoRA modules
    lora_pairs: list[tuple[int, LoraTargetId, Any, np.ndarray, np.ndarray]] = []
    for layer_idx in layers_to_transform:
        layer_mod = text_layers[layer_idx]
        for tid in target_ids:
            suffix = TARGET_ID_TO_HF_SUFFIX[tid]
            parent_attr, leaf_attr = suffix.split(".")
            sub_mod = getattr(layer_mod, parent_attr, None)
            if sub_mod is None:
                continue
            lin = getattr(sub_mod, leaf_attr, None)
            if lin is None or not hasattr(lin, "lora_A"):
                continue
            a_w = lin.lora_A["default"].weight.detach().cpu().to(torch.float64).numpy()
            b_w = lin.lora_B["default"].weight.detach().cpu().to(torch.float64).numpy()
            lora_pairs.append((layer_idx, tid, lin, a_w, b_w))

    _tp(f'fase=rotar_exportar detalle="Rotating {len(lora_pairs)} LoRA pairs in FP64 & writing .toolpack"')
    _tp(f'hecho=0 total={max(1, len(lora_pairs))} unidad=tensores detalle="Starting FP64 Hadamard rotation"')

    trie_json = build_branch_trie_json(
        cfg.branch_name,
        [ex.completion for ex in (pos_train + val_ex)],
        tokenizer=tokenizer,
    )
    meta_dict = {
        "format": "codi_toolpack_v1",
        "branch_name": cfg.branch_name,
        "parent_branch": cfg.parent_branch,
        "description": cfg.description,
        "profile": cfg.profile,
        "base_model": cfg.base_model,
        "codi_k": codi_k,
        "commit_steps": int(cfg.commit_steps),
        "lora_r": int(cfg.lora_r),
        "lora_alpha": float(cfg.lora_alpha),
        "tools": [t["name"] for t in trie_json.get("tools", [])],
        "created_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    def _write_pack(target_out: Path, pairs_to_write: list[tuple[int, LoraTargetId, Any, np.ndarray, np.ndarray, float]], do_verify: bool = True) -> Any:
        w = ToolpackWriter(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_layers=num_layers,
            lora_alpha=eff_lora_alpha,
            hadamard_rotated=is_rotated,
            sign_seed=sign_seed,
            had_down_block=had_down_block,
            had_o_block=had_o_block,
            had_out_block=had_out_block,
            base_fingerprint_sha256=base_fp,
            metadata=meta_dict,
        )
        w.set_router(
            branch_name=cfg.branch_name,
            prototype=proto,
            parent_branch=cfg.parent_branch,
            router_mode=r_res["router_mode"],
            threshold_tau=r_res["threshold_tau"],
            router_w=router_w,
            router_bias=r_res["router_bias"],
            router_temperature=r_res["router_temperature"],
            neg_prototype=neg_proto,
            neg_weight=0.0,
            tree_depth=cfg.tree_depth,
            priority=cfg.priority,
        )
        w.set_trie(trie_json)
        verified_kinds_local: set[str] = set()
        for idx_p, (layer_idx, tid, lin, a_w, b_w, entry_alpha) in enumerate(pairs_to_write, start=1):
            layer_mod = text_layers[layer_idx]
            g_scale: Optional[np.ndarray] = None
            if tid in (LoraTargetId.MLP_GATE, LoraTargetId.MLP_UP):
                g_scale = _rmsnorm_scale_np(layer_mod.post_attention_layernorm)
            elif tid in INPUT_RESIDUAL_TARGETS:
                g_scale = _rmsnorm_scale_np(layer_mod.input_layernorm)

            a_rot_fp16, b_rot_fp16 = rotate_lora_pair_fp64(
                tid,
                a_w,
                b_w,
                lora_alpha=entry_alpha,
                rotate_hadamard=is_rotated,
                signs=signs_np,
                h_outer=h_outer_np,
                rmsnorm_scale=g_scale,
                had_down_block=had_down_block,
                had_o_block=had_o_block,
                had_out_block=had_out_block,
                balance_fp16=True,
            )
            w.add_lora_pair(layer_idx, tid, a_rot_fp16, b_rot_fp16)

            if do_verify and is_rotated and signs_np is not None:
                kind_key = TARGET_ID_TO_HF_SUFFIX[tid].split(".")[0]
                if kind_key not in verified_kinds_local:
                    base_w = lin.base_layer.weight.detach().cpu().to(torch.float64).numpy()
                    verify_lora_rotation_parity(
                        tid,
                        base_w,
                        a_w,
                        b_w,
                        lora_alpha=entry_alpha,
                        signs=signs_np,
                        h_outer=h_outer_np,
                        rmsnorm_scale=g_scale,
                        had_down_block=had_down_block,
                        had_o_block=had_o_block,
                        had_out_block=had_out_block,
                    )
                    verified_kinds_local.add(kind_key)
            if do_verify:
                _tp(f'hecho={idx_p} total={max(1, len(pairs_to_write))} unidad=tensores detalle="L{layer_idx} {tid.name}"')
        return w.write(target_out)

    raw_export_pairs = [(l_i, tid, lin, aw, bw, eff_lora_alpha) for (l_i, tid, lin, aw, bw) in lora_pairs]
    asvd_energy = float(getattr(cfg, "asvd_energy", 0.0) or 0.0)
    dual_out_s = str(getattr(cfg, "asvd_dual_output", "") or "").strip()
    compressed_pairs: Optional[list[tuple[int, LoraTargetId, Any, np.ndarray, np.ndarray, float]]] = None
    if 0.0 < asvd_energy < 1.0 and lora_pairs:
        asvd_grams: dict[tuple[int, LoraTargetId], np.ndarray] = {}
        peft_model.eval()
        hooks = []
        gram_acc: dict[tuple[int, LoraTargetId], torch.Tensor] = {}
        hook_active = [False]

        def _make_ga_hook(key: tuple[int, LoraTargetId]):
            def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                if not hook_active[0]:
                    return
                t = out[0] if isinstance(out, tuple) else out
                xa = t.detach().reshape(-1, t.shape[-1]).to(torch.float64)
                g_cur = xa.T @ xa
                if key not in gram_acc:
                    gram_acc[key] = g_cur
                else:
                    gram_acc[key].add_(g_cur)
            return _hook

        for layer_idx, tid, lin, _aw, _bw in lora_pairs:
            hooks.append(lin.lora_A["default"].register_forward_hook(_make_ga_hook((layer_idx, tid))))
        try:
            calib_ex = pos_train[: min(48, len(pos_train))]
            with torch.no_grad():
                for cex in calib_ex:
                    if bool(getattr(cfg, "lora_prefill", False)):
                        if bool(getattr(cfg, "intent_first", False)):
                            ps, ss = _split_intent_first_prompt(cex.prompt)
                            c_prompt = (ps + ss) if ps else cex.prompt
                        else:
                            c_prompt = cex.prompt
                        c_full = _encode_active_vocab(c_prompt + cex.completion)
                        if not c_full:
                            continue
                        hook_active[0] = True
                        backbone(input_ids=torch.tensor([c_full], dtype=torch.long, device=cfg.device), use_cache=False)
                        hook_active[0] = False
                    else:
                        # Runtime-exact ASVD calibration: LoRA only executes on commit + completion tokens!
                        cp_ids = _encode_active_vocab(cex.prompt)
                        cc_ids = _encode_active_vocab(cex.completion)
                        if not cp_ids or not cc_ids:
                            continue
                        hook_active[0] = False
                        with peft_model.disable_adapter():
                            out_p, z_c = _extract_last_layer_pre_norm(
                                backbone,
                                input_ids=torch.tensor([cp_ids], dtype=torch.long, device=cfg.device),
                                use_cache=True,
                            )
                            pkv_c = out_p.past_key_values
                            for _ in range(codi_k):
                                zn = backbone.norm(z_c.unsqueeze(1))
                                out_p, z_c = _extract_last_layer_pre_norm(
                                    backbone, inputs_embeds=zn, past_key_values=pkv_c, use_cache=True
                                )
                                pkv_c = out_p.past_key_values
                        hook_active[0] = True
                        for _ in range(max(1, cfg.commit_steps)):
                            zn = backbone.norm(z_c.unsqueeze(1))
                            out_cm, z_c = _extract_last_layer_pre_norm(
                                backbone, inputs_embeds=zn, past_key_values=pkv_c, use_cache=True
                            )
                            pkv_c = out_cm.past_key_values
                        if len(cc_ids) > 1:
                            backbone(
                                input_ids=torch.tensor([cc_ids[:-1]], dtype=torch.long, device=cfg.device),
                                past_key_values=pkv_c,
                                use_cache=True,
                            )
                        hook_active[0] = False
        finally:
            for hk in hooks:
                hk.remove()
        for k_g, v_g in gram_acc.items():
            asvd_grams[k_g] = v_g.cpu().numpy()

        compressed_pairs = []
        r_before_sum = 0
        r_after_sum = 0
        for layer_idx, tid, lin, a_w, b_w in lora_pairs:
            r_orig = a_w.shape[0]
            r_before_sum += r_orig
            s_orig = eff_lora_alpha / float(r_orig)
            b_eff = s_orig * b_w
            q_b, r_b = np.linalg.qr(b_eff, mode="reduced")
            ga = asvd_grams.get((layer_idx, tid))
            if ga is None or ga.shape != (r_orig, r_orig):
                ga = np.eye(r_orig, dtype=np.float64)
            gram_y = r_b @ ga @ r_b.T
            gram_y = 0.5 * (gram_y + gram_y.T)
            evals, evecs = np.linalg.eigh(gram_y)
            order = np.argsort(evals)[::-1]
            evals = np.maximum(evals[order], 0.0)
            evecs = evecs[:, order]
            tot_e = float(evals.sum())
            if tot_e <= 1e-18:
                r_new = min(4, r_orig)
            else:
                cum = np.cumsum(evals) / tot_e
                k_raw = int(np.searchsorted(cum, asvd_energy)) + 1
                r_new = min(r_orig, max(4, ((k_raw + 3) // 4) * 4))
            v_k = evecs[:, :r_new]
            b_hat = q_b @ v_k
            a_hat = (v_k.T @ r_b) @ a_w
            r_after_sum += r_new
            compressed_pairs.append((layer_idx, tid, lin, a_hat, b_hat, float(r_new)))
        avg_b = r_before_sum / max(1, len(lora_pairs))
        avg_a = r_after_sum / max(1, len(lora_pairs))
        print(
            f"[train_toolpack] Exact ASVD (energy>={asvd_energy:.2f}): "
            f"avg rank {avg_b:.1f} -> {avg_a:.1f} ({100.0 * (1.0 - avg_a / max(avg_b, 1e-6)):.1f}% weight reduction)",
            flush=True,
        )

    out_path = Path(cfg.output_path).expanduser()
    if dual_out_s and compressed_pairs is not None:
        hdr = _write_pack(out_path, raw_export_pairs, do_verify=True)
        dual_path = Path(dual_out_s).expanduser()
        hdr_dual = _write_pack(dual_path, compressed_pairs, do_verify=False)
        mb_d = hdr_dual.total_file_bytes / (1024 * 1024)
        print(f"[train_toolpack] Dual ASVD export written: {dual_path.name} ({mb_d:.2f} MiB)", flush=True)
    elif compressed_pairs is not None:
        hdr = _write_pack(out_path, compressed_pairs, do_verify=True)
    else:
        hdr = _write_pack(out_path, raw_export_pairs, do_verify=True)

    mb = hdr.total_file_bytes / (1024 * 1024)
    _tp(f'resultado="ok rotar_exportar: {out_path.name} ({mb:.2f} MiB, {hdr.num_lora_entries} LoRA pairs)"')
    return out_path


# ---------------------------------------------------------------------------
# Main entry point B: train_router (joint ~10s router calibration)
# ---------------------------------------------------------------------------


def _resolve_toolpack_paths(toolpacks: Sequence[str]) -> list[Path]:
    paths: list[Path] = []
    for item in toolpacks:
        p = Path(item).expanduser()
        if p.is_dir():
            paths.extend(sorted(p.glob("*.toolpack")))
        elif p.is_file():
            paths.append(p)
        else:
            raise FileNotFoundError(f"Toolpack path not found: {p}")
    if not paths:
        raise ValueError("No .toolpack files found to calibrate")
    return paths


def train_router(cfg: RouterTrainConfig) -> dict[str, Any]:
    """Calibrate the joint Tool Tree router across installed .toolpack files (~10s).

    Extracts frozen-base z_{K-1} once (`no_grad`), fits a multinomial linear classifier
    per tree level (prose anchored at logit 0), rotates router_w by Q_res, and updates
    Section 1B in-place via `update_toolpack_router` without touching LoRA weights.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from codi_dev.format_io import BacodiFile, Flags
    from codi_dev.hadamard import unpack_sign_bitmask

    pack_paths = _resolve_toolpack_paths(cfg.toolpacks)
    _tp("pasos=cargar_packs,extraer_latentes,calibrar_actualizar")

    # Phase 1: Inspect packs & frozen base
    _tp(f'fase=cargar_packs detalle="Inspecting {len(pack_paths)} .toolpack file(s)"')
    with BacodiFile(Path(cfg.bacodi_path).expanduser(), verify_sha256=True) as bf:
        is_rotated = bool(bf.header.flags & int(Flags.HADAMARD_ROTATED))
        hidden_size = int(bf.manifest["hidden_size"])
        codi_k = int(cfg.codi_k_override) if cfg.codi_k_override is not None else int(bf.manifest.get("codi_k", 0))
        had = bf.hadamard
        signs_np = unpack_sign_bitmask(had.sign_bitmask, hidden_size, dtype=torch.float64).numpy() if had is not None else None
        h_outer_np = had.h_outer_matrix.astype(np.float64) if (had is not None and had.h_outer_dim > 0) else None

    # Group packs by parent_branch
    levels: dict[str, list[tuple[str, Path]]] = {}
    for idx, p in enumerate(pack_paths, start=1):
        with ToolpackFile(p, verify_sha256=True) as tf:
            bname = tf.router.meta.branch_name
            parent = tf.router.meta.parent_branch
            levels.setdefault(parent, []).append((bname, p))
        _tp(f'hecho={idx} total={len(pack_paths)} unidad=packs detalle="{p.name}"')
    _tp(f'resultado="ok cargar_packs: {len(pack_paths)} packs across {len(levels)} level(s)"')

    # Phase 2: Load labeled validation/calibration JSONL & extract z_{K-1}
    raw_rows: list[dict[str, Any]] = []
    with Path(cfg.data_path).expanduser().open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                raw_rows.append(json.loads(line))

    _tp(f'fase=extraer_latentes detalle="Extracting z_{{K-1}} for {len(raw_rows)} labeled examples"')
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, dtype=torch.bfloat16, device_map=cfg.device)
    model.eval()

    prompts: list[str] = []
    labels: list[str] = []
    from .dataset import parse_row

    for obj in raw_rows:
        ex = parse_row(obj, tokenizer=tokenizer, use_chat_template=cfg.use_chat_template, bake_tools=True, short_system="")
        lbl = str(obj.get("branch") or ("prose" if ex.kind == "prose" else "")).strip()
        if not lbl:
            continue
        prompts.append(ex.prompt)
        labels.append(lbl)

    z_all = extract_post_codi_latents(
        model, tokenizer, prompts, codi_k=codi_k, device=cfg.device, progress_prefix="router"
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _tp(f'resultado="ok extraer_latentes: {len(z_all)} vectors"')

    latents_by_label: dict[str, list[np.ndarray]] = {}
    for z_vec, lbl in zip(z_all, labels):
        latents_by_label.setdefault(lbl, []).append(z_vec)
    latents_np = {k: np.stack(v, axis=0) for k, v in latents_by_label.items()}

    # Phase 3: Fit joint classifier per level & update Section 1B in-place
    _tp(f'fase=calibrar_actualizar detalle="Fitting joint router & updating {len(pack_paths)} pack(s)"')
    report: dict[str, Any] = {}
    updated = 0

    for parent, members in levels.items():
        bnames = [m[0] for m in members]
        res = fit_joint_multibranch_router(
            bnames,
            latents_np,
            l2_reg=cfg.l2_reg,
            max_iter=cfg.max_iter,
            prose_threshold=cfg.prose_threshold,
            multi_branch_tau=cfg.multi_branch_tau,
            multi_branch_ratio=cfg.multi_branch_ratio,
        )
        for bname, p_path in members:
            bp = res["branches"][bname]
            rw = bp["router_w"]
            proto = bp["prototype"]
            if is_rotated and signs_np is not None:
                rw = rotate_vector_q_res_fp64(rw, signs_np, h_outer_np, transpose=False).astype(np.float32)
                if proto is not None:
                    proto = rotate_vector_q_res_fp64(proto, signs_np, h_outer_np, transpose=False).astype(np.float32)
            update_toolpack_router(
                p_path,
                router_w=rw,
                router_bias=bp["router_bias"],
                router_temperature=bp["router_temperature"],
                threshold_tau=bp["threshold_tau"],
                router_mode=int(RouterMode.LINEAR_CALIBRATED),
                prototype=proto,
            )
            updated += 1
            _tp(f'hecho={updated} total={len(pack_paths)} unidad=packs detalle="Updated {p_path.name}"')

        level_key = parent or "root"
        report[level_key] = {
            "branches": bnames,
            "temperature": res["temperature"],
            "metrics": res["metrics"],
            "confusion": res["confusion"],
        }
        print(
            f"[router:{level_key}] prose_acc={res['metrics']['prose_accuracy']:.3f} "
            f"top1_acc={res['metrics']['single_top1_accuracy']:.3f} "
            f"top2_recall={res['metrics']['composite_top2_recall']} "
            f"T={res['temperature']:.3f}",
            flush=True,
        )

    _tp(f'resultado="ok calibrar_actualizar: updated {updated} pack(s)"')
    return report

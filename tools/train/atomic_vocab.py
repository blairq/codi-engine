#!/usr/bin/env python3
"""Atomic tool-calling syntax tokens, Fast Vocabulary Transfer (FVT), and L0..L3 state reader.

Domain-agnostic vocabulary optimization for structured tool-calling models:
  - Adds universal XML tool-call syntax tokens and JSON state punctuation tokens
    as indivisible `AddedToken(..., normalized=False, lstrip=False, rstrip=False)`.
  - Eliminates BPE `=` merge asymmetry (`<function=f...>` vs `<function=m...>`)
    without ever atomizing concrete tool names or multi-digit numbers.
  - Initializes newly added embedding and untied lm_head rows via Fast Vocabulary
    Transfer (mean of original sub-token vectors rescaled to existing vocab L2 norm).
  - Provides a lightweight low-layer (`L0..L3`) PEFT LoRA + gradient-masked row
    updater for training only the new atomic token rows and low-layer state reader
    before merging cleanly back into base weights (`0.00 ms` runtime overhead).
"""
from __future__ import annotations

import inspect
import re
from typing import Any, Optional, Sequence

try:
    from transformers import AddedToken
except Exception:  # pragma: no cover - fallback when only tokenizers is installed
    from tokenizers import AddedToken  # type: ignore

# Universal, 100% modular syntax tokens.
# Concrete tool names and multi-digit numbers are NEVER atomized.
ATOMIC_XML_TOKENS: list[str] = [
    "<tool_call>",
    "<function=",
    "<parameter=",
    "</parameter>",
    "</function>",
    "</tool_call>",
]

ATOMIC_JSON_TOKENS: list[str] = [
    '{"',
    '":"',
    '","',
    '":[',
    '"}]',
    '":true',
    '":false',
    "State: ",
    "Estado: ",
]

_LOW_LAYER_PROJECTIONS: tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "linear_attn.in_proj_qkv",
    "linear_attn.out_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)

_FN_CALL_RE = re.compile(r"<function=([^>\s]+)>")


def _fvt_init_weight_matrix(
    weight: Any,
    old_vocab_size: int,
    new_token_sub_ids: Sequence[tuple[int, Sequence[int]]],
) -> int:
    """Apply Fast Vocabulary Transfer (FVT) in-place to an embedding/lm_head matrix.

    For each `(new_id, orig_sub_ids)` pair, initializes `weight[new_id]` to the
    FP32 mean of `weight[orig_sub_ids]`, rescaled to match the mean L2 norm of
    existing vocabulary rows (`weight[:old_vocab_size]`), then casts back to the
    matrix's original dtype.
    """
    import torch

    if not new_token_sub_ids or weight is None:
        return 0

    initialized = 0
    with torch.no_grad():
        w_fp32 = weight.detach().float()
        existing_count = min(int(old_vocab_size), int(w_fp32.shape[0]))
        if existing_count <= 0:
            return 0

        existing_norms = torch.linalg.vector_norm(w_fp32[:existing_count], dim=-1)
        pos_norms = existing_norms[existing_norms > 0]
        if pos_norms.numel() > 0:
            target_norm = pos_norms.mean().clamp_min(1e-8)
        else:
            target_norm = existing_norms.mean().clamp_min(1e-8)

        for new_id, orig_sub_ids in new_token_sub_ids:
            if not (0 <= int(new_id) < int(w_fp32.shape[0])):
                continue
            valid_subs = [int(i) for i in orig_sub_ids if 0 <= int(i) < existing_count]
            if valid_subs:
                mean_vec = w_fp32[valid_subs].mean(dim=0)
            else:
                mean_vec = w_fp32[:existing_count].mean(dim=0)

            vec_norm = torch.linalg.vector_norm(mean_vec)
            if float(vec_norm.item()) > 1e-8:
                init_vec = mean_vec * (target_norm / vec_norm)
            else:
                init_vec = mean_vec

            weight[int(new_id)].copy_(init_vec.to(dtype=weight.dtype, device=weight.device))
            initialized += 1

    return initialized


def _resize_model_embeddings(
    model: Any,
    new_num_tokens: int,
    pad_to_multiple_of: Optional[int],
) -> None:
    """Resize model embeddings, passing pad_to_multiple_of when supported."""
    resize_fn = model.resize_token_embeddings
    if pad_to_multiple_of is not None and int(pad_to_multiple_of) > 0:
        try:
            sig = inspect.signature(resize_fn)
            if "pad_to_multiple_of" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                resize_fn(int(new_num_tokens), pad_to_multiple_of=int(pad_to_multiple_of))
                return
        except (TypeError, ValueError):
            pass
    resize_fn(int(new_num_tokens))


def add_atomic_tool_tokens(
    tokenizer: Any,
    model: Any = None,
    *,
    include_json: bool = True,
    pad_to_multiple_of: int = 64,
) -> dict[str, Any]:
    """Add universal atomic XML/JSON syntax tokens and FVT-initialize embeddings.

    Tokens that are already represented as a single token in `tokenizer` are
    preserved untouched. Newly added tokens are registered with
    `AddedToken(tok, special=False, normalized=False, lstrip=False, rstrip=False)`
    so `<function=` is always tokenized as one indivisible token and never merges
    with the first character of any tool name.
    """
    target_tokens = list(ATOMIC_XML_TOKENS)
    if include_json:
        target_tokens.extend(ATOMIC_JSON_TOKENS)

    old_vocab_size = len(tokenizer)

    # Record original sub-token decompositions BEFORE modifying the tokenizer.
    orig_sub_ids_map: dict[str, list[int]] = {}
    tokens_to_add: list[str] = []
    seen_targets: set[str] = set()
    for tok in target_tokens:
        if tok in seen_targets:
            continue
        seen_targets.add(tok)
        orig_ids = list(tokenizer.encode(tok, add_special_tokens=False))
        orig_sub_ids_map[tok] = orig_ids
        if len(orig_ids) != 1:
            tokens_to_add.append(tok)

    added_tokens: list[str] = []
    if tokens_to_add:
        added_objs = [
            AddedToken(
                tok,
                special=False,
                normalized=False,
                lstrip=False,
                rstrip=False,
            )
            for tok in tokens_to_add
        ]
        tokenizer.add_tokens(added_objs)
        added_tokens = list(tokens_to_add)

    new_vocab_size = len(tokenizer)

    token_id_map: dict[str, int] = {}
    for tok in seen_targets:
        ids = tokenizer.encode(tok, add_special_tokens=False)
        if len(ids) == 1:
            token_id_map[tok] = int(ids[0])

    # Preserve deterministic order in token_id_map matching target_tokens.
    ordered_token_id_map: dict[str, int] = {
        tok: token_id_map[tok] for tok in target_tokens if tok in token_id_map
    }

    fvt_initialized = False
    if model is not None and added_tokens:
        in_emb_before = model.get_input_embeddings()
        old_emb_rows = (
            int(in_emb_before.weight.shape[0])
            if in_emb_before is not None and hasattr(in_emb_before, "weight")
            else old_vocab_size
        )
        fvt_ref_rows = min(old_vocab_size, old_emb_rows)

        _resize_model_embeddings(model, new_vocab_size, pad_to_multiple_of=pad_to_multiple_of)

        new_token_sub_ids: list[tuple[int, Sequence[int]]] = [
            (ordered_token_id_map[tok], orig_sub_ids_map[tok])
            for tok in added_tokens
            if tok in ordered_token_id_map
        ]

        in_emb = model.get_input_embeddings()
        out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None

        n_in = 0
        if in_emb is not None and hasattr(in_emb, "weight") and in_emb.weight is not None:
            n_in = _fvt_init_weight_matrix(in_emb.weight, fvt_ref_rows, new_token_sub_ids)

        if (
            out_emb is not None
            and hasattr(out_emb, "weight")
            and out_emb.weight is not None
            and (
                in_emb is None
                or not hasattr(in_emb, "weight")
                or in_emb.weight is None
                or out_emb.weight.data_ptr() != in_emb.weight.data_ptr()
            )
        ):
            _fvt_init_weight_matrix(out_emb.weight, fvt_ref_rows, new_token_sub_ids)

        fvt_initialized = n_in == len(new_token_sub_ids) and n_in > 0

    return {
        "added_tokens": added_tokens,
        "token_id_map": ordered_token_id_map,
        "old_vocab_size": int(old_vocab_size),
        "new_vocab_size": int(new_vocab_size),
        "fvt_initialized": bool(fvt_initialized),
    }


def measure_token_savings(
    tokenizer_before: Any,
    tokenizer_after: Any,
    xml_samples: Sequence[str],
    json_samples: Optional[Sequence[str]] = None,
) -> dict[str, float]:
    """Measure XML decode and JSON prefill token savings and verify 100% BPE symmetry."""
    xml_before = sum(len(tokenizer_before.encode(s, add_special_tokens=False)) for s in xml_samples)
    xml_after = sum(len(tokenizer_after.encode(s, add_special_tokens=False)) for s in xml_samples)
    xml_reduction_pct = (
        100.0 * (xml_before - xml_after) / xml_before if xml_before > 0 else 0.0
    )

    json_before = 0
    json_after = 0
    json_reduction_pct = 0.0
    if json_samples:
        json_before = sum(
            len(tokenizer_before.encode(s, add_special_tokens=False)) for s in json_samples
        )
        json_after = sum(
            len(tokenizer_after.encode(s, add_special_tokens=False)) for s in json_samples
        )
        json_reduction_pct = (
            100.0 * (json_before - json_after) / json_before if json_before > 0 else 0.0
        )

    fn_prefix_ids = tokenizer_after.encode("<function=", add_special_tokens=False)
    fn_prefix_single = len(fn_prefix_ids) == 1
    fn_prefix_id = int(fn_prefix_ids[0]) if fn_prefix_single else -1

    checked = 0
    passed = 0
    for sample in xml_samples:
        for match in _FN_CALL_RE.finditer(sample):
            checked += 1
            tool_name = match.group(1)
            span = f"<function={tool_name}>"
            ids = tokenizer_after.encode(span, add_special_tokens=False)
            if (
                fn_prefix_single
                and len(ids) >= 2
                and int(ids[0]) == fn_prefix_id
                and tokenizer_after.decode(ids[1:]) == f"{tool_name}>"
            ):
                passed += 1

    bpe_symmetry_pct = 100.0 * passed / checked if checked > 0 else (100.0 if fn_prefix_single else 0.0)

    return {
        "xml_tokens_before": float(xml_before),
        "xml_tokens_after": float(xml_after),
        "xml_reduction_pct": float(xml_reduction_pct),
        "json_tokens_before": float(json_before),
        "json_tokens_after": float(json_after),
        "json_reduction_pct": float(json_reduction_pct),
        "bpe_symmetry_checked": float(checked),
        "bpe_symmetry_passed": float(passed),
        "bpe_symmetry_pct": float(bpe_symmetry_pct),
    }


def get_low_layer_state_reader_targets(
    num_layers: int,
    layer_end: int = 3,
) -> list[str]:
    """Return layer-scoped projection suffixes for the L0..L{layer_end} state reader."""
    if num_layers <= 0 or layer_end < 0:
        return []
    last_idx = min(int(num_layers) - 1, int(layer_end))
    targets: list[str] = []
    for idx in range(0, last_idx + 1):
        for proj in _LOW_LAYER_PROJECTIONS:
            targets.append(f"layers.{idx}.{proj}")
    return targets


def _make_row_grad_mask_hook(allowed_ids: Sequence[int]):
    """Create a tensor backward hook that zeroes gradients for all rows outside allowed_ids."""
    import torch

    unique_ids = sorted({int(i) for i in allowed_ids if int(i) >= 0})
    mask_cache: dict[tuple[Any, int], torch.Tensor] = {}

    def _hook(grad: torch.Tensor) -> torch.Tensor:
        if grad is None:
            return grad
        key = (grad.device, int(grad.shape[0]))
        mask = mask_cache.get(key)
        if mask is None:
            mask = torch.zeros((grad.shape[0], 1), device=grad.device, dtype=torch.float32)
            valid = [i for i in unique_ids if i < grad.shape[0]]
            if valid:
                mask[valid] = 1.0
            mask_cache[key] = mask
        return grad * mask.to(dtype=grad.dtype)

    return _hook


def _infer_num_layers(model: Any) -> int:
    cfg = getattr(model, "config", None)
    for attr in ("num_hidden_layers", "n_layer", "num_layers"):
        val = getattr(cfg, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    # Fallback: scan module names for `layers.<idx>.`
    max_idx = -1
    layer_re = re.compile(r"(?:^|\.)layers\.(\d+)\.")
    for name, _ in model.named_modules():
        m = layer_re.search(name)
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


def attach_low_layer_state_reader_lora(
    model: Any,
    layer_end: int = 3,
    r: int = 16,
    alpha: int = 32,
    train_new_token_ids: Sequence[int] = (),
) -> Any:
    """Attach a lightweight L0..L{layer_end} PEFT LoRA + masked new-token row updates.

    Only layers `0..layer_end` receive LoRA adapters, and only `train_new_token_ids`
    rows in `embed_tokens` and untied `lm_head` receive non-zero gradients so all
    existing vocabulary rows remain 100% frozen. The resulting PEFT model merges
    cleanly back into base weights via `merge_and_unload()` with zero runtime overhead.
    """
    import torch.nn as nn
    from peft import LoraConfig, get_peft_model

    num_layers = _infer_num_layers(model)
    candidate_targets = get_low_layer_state_reader_targets(num_layers, layer_end=layer_end)

    # Filter targets to actual nn.Linear modules present in `model` so hybrid
    # architectures (self_attn + linear_attn) and minimal test models both work.
    linear_names = [name for name, mod in model.named_modules() if isinstance(mod, nn.Linear)]
    matched_targets = [
        t for t in candidate_targets if any(name.endswith(t) for name in linear_names)
    ]
    if not matched_targets:
        raise ValueError(
            f"No nn.Linear modules matched low-layer targets for layer_end={layer_end} "
            f"(inferred num_layers={num_layers})."
        )

    lora_cfg = LoraConfig(
        r=int(r),
        lora_alpha=int(alpha),
        target_modules=matched_targets,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_cfg)

    grad_hooks: list[Any] = []
    allowed_ids = sorted({int(i) for i in train_new_token_ids if int(i) >= 0})
    if allowed_ids:
        in_emb = peft_model.get_input_embeddings()
        out_emb = (
            peft_model.get_output_embeddings()
            if hasattr(peft_model, "get_output_embeddings")
            else None
        )
        if in_emb is not None and hasattr(in_emb, "weight") and in_emb.weight is not None:
            in_emb.weight.requires_grad_(True)
            grad_hooks.append(in_emb.weight.register_hook(_make_row_grad_mask_hook(allowed_ids)))

        if (
            out_emb is not None
            and hasattr(out_emb, "weight")
            and out_emb.weight is not None
            and (
                in_emb is None
                or not hasattr(in_emb, "weight")
                or in_emb.weight is None
                or out_emb.weight.data_ptr() != in_emb.weight.data_ptr()
            )
        ):
            out_emb.weight.requires_grad_(True)
            grad_hooks.append(out_emb.weight.register_hook(_make_row_grad_mask_hook(allowed_ids)))

    peft_model._atomic_vocab_grad_hooks = grad_hooks
    return peft_model

#!/usr/bin/env python3
"""Prepare and export a clean, frozen base .bacodi model for hot-plug .toolpack branches.

Guarantees:
  - 0 <tools> definitions in the prompt.
  - 0 default system prompt (no prefix snapshot by default).
  - Broad pruned active vocabulary (default 49,152 tokens) protecting all bytes,
    special tokens, <tool_call>/<function>/<parameter> syntax, JSON/code punctuation,
    and frequent BPE merges so future .toolpack branches work without re-exporting.
  - Writes `base_meta.json` with `base_fingerprint_sha256` and Hadamard parameters
    consumed by `train_toolpack.py`.
"""
from __future__ import annotations

import collections
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from .dataset import CorpusExample, load_splits
from .toolpack_io import compute_base_fingerprint


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


# Neutral, domain-agnostic calibration texts used when --data is omitted.
_NEUTRAL_CALIB_TEXTS: tuple[str, ...] = (
    "<|im_start|>user\nSummarize the key differences between TCP and UDP in three concise bullet points.<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>user\nWrite a Python function that computes the Fibonacci sequence iteratively.<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>user\nExplain how binary search achieves O(log n) time complexity on sorted arrays.<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>user\nConvert 72 degrees Fahrenheit to Celsius and show the formula.<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>user\nList five best practices for designing RESTful HTTP APIs.<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>user\nTranslate the phrase 'good morning, how are you?' into Spanish, French, and German.<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>user\nWhat is the difference between a process and a thread in modern operating systems?<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>user\nFormat a JSON object with fields id, name, tags, and active set to true.<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>user\nCheck the status of service alpha.<|im_end|>\n<|im_start|>assistant\n<tool_call>\n<function=get_status>\n<parameter=name>alpha</parameter>\n</function>\n</tool_call><|im_end|>",
    "<|im_start|>user\nCreate an item with title report and priority 2.<|im_end|>\n<|im_start|>assistant\n<tool_call>\n<function=create_item>\n<parameter=title>report</parameter>\n<parameter=priority>2</parameter>\n</function>\n</tool_call><|im_end|>",
    "<|im_start|>user\nExplain what a hash table collision is and how chaining resolves it.<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>user\nDescribe the water cycle in four simple stages.<|im_end|>\n<|im_start|>assistant\n",
)


@dataclass
class PrepareBaseConfig:
    base_model: str = "Qwen/Qwen3.5-4B"
    output_dir: str = "./runs/base-model"
    model_prefix: str = "base"
    profiles: list[str] = field(default_factory=lambda: ["w4_lm8_g32", "e8_mlp_w3_gdn"])
    vocab_max: int = 49152
    codi_steps: int = 4
    data_path: Optional[str] = None
    vocab_corpus: Optional[str] = None
    no_prefix_snapshot: bool = True
    n_calib: int = 12
    rotate_hadamard: bool = True
    had_down_block: int = 512
    had_o_block: int = 256
    had_out_block: int = 128
    sign_seed: int = 20260924
    device: str = "cuda:0"
    use_chat_template: bool = False
    atomic_tool_tokens: bool = False
    atomic_json_tokens: bool = True
    # Optional lightweight generic CODI pre-tuning hyperparameters (only if data_path is given)
    pretune_epochs: float = 1.0
    pretune_lr: float = 1e-4
    pretune_lora_r: int = 16
    pretune_batch_size: int = 8
    pretune_micro_batch: int = 2
    seed: int = 7


def _build_general_active_vocab(
    tokenizer: Any,
    vocab_max: int,
    extra_examples: Optional[Sequence[CorpusExample]] = None,
) -> list[int]:
    """Build a broad, domain-agnostic active vocabulary for a frozen base .bacodi.

    Protects:
      1. First 256 byte tokens.
      2. All tokenizer special IDs.
      3. Tool-calling XML syntax (<tool_call>, <function=, <parameter=, ChatML tags).
      4. JSON/YAML/code punctuation, ASCII digits and letters.
      5. Any tokens present in optional `extra_examples`.
      6. Lowest-ID BPE merges (highest frequency in BPE training) up to `vocab_max`.
    """
    full_vocab = max(int(getattr(tokenizer, "vocab_size", 0) or 0), len(tokenizer))
    target_v = min(int(vocab_max), full_vocab) if full_vocab > 0 else int(vocab_max)

    must_have: set[int] = set(range(min(256, target_v)))
    for tid in getattr(tokenizer, "all_special_ids", []) or []:
        if tid is not None and 0 <= int(tid) < full_vocab:
            must_have.add(int(tid))
    for tid in (getattr(tokenizer, "added_tokens_decoder", {}) or {}).keys():
        if tid is not None and 0 <= int(tid) < full_vocab:
            must_have.add(int(tid))

    protected_snippets = (
        "<tool_call>",
        "</tool_call>",
        "<function=",
        "</function>",
        "<parameter=",
        "</parameter>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "true",
        "false",
        "null",
        "0123456789",
        "{}[]():,.;\"'\\/-_=+*<>!?@#%^&|~`\n\t ",
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
    )
    for txt in protected_snippets:
        for tid in tokenizer.encode(txt, add_special_tokens=False):
            if 0 <= int(tid) < full_vocab:
                must_have.add(int(tid))

    counts: collections.Counter[int] = collections.Counter()
    if extra_examples:
        for ex in extra_examples:
            for tid in tokenizer.encode(ex.prompt + ex.completion, add_special_tokens=False):
                if 0 <= int(tid) < full_vocab:
                    counts[int(tid)] += 1

    selected = sorted(must_have)
    seen = set(selected)

    for tid, _ in counts.most_common():
        if len(selected) >= target_v:
            break
        if tid not in seen:
            selected.append(int(tid))
            seen.add(int(tid))

    # Fill remainder with lowest BPE token IDs (most frequent BPE merges)
    nxt = 0
    while len(selected) < target_v and nxt < full_vocab:
        if nxt not in seen:
            selected.append(nxt)
            seen.add(nxt)
        nxt += 1

    selected.sort()
    return selected


def _calibrate_base_hessians(
    model: Any,
    tokenizer: Any,
    calib_texts: Sequence[str],
    *,
    had_down_block: int,
    had_o_block: int,
    had_out_block: int,
    rotate_hadamard: bool,
    device: str,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    from codi_dev.hadamard import apply_hadamard_blocks, hadamard_pow2

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    h_down = hadamard_pow2(had_down_block, dtype=torch.bfloat16, device=device) if (rotate_hadamard and had_down_block > 0) else None
    h_o = hadamard_pow2(had_o_block, dtype=torch.bfloat16, device=device) if (rotate_hadamard and had_o_block > 0) else None
    h_out = hadamard_pow2(had_out_block, dtype=torch.bfloat16, device=device) if (rotate_hadamard and had_out_block > 0) else None

    hess: dict[str, torch.Tensor] = {}
    hooks = []
    targets = (
        ".linear_attn.in_proj_qkv",
        ".linear_attn.out_proj",
        ".self_attn.q_proj",
        ".self_attn.o_proj",
        ".mlp.gate_proj",
        ".mlp.down_proj",
    )

    for name, mod in base.named_modules():
        if not isinstance(mod, nn.Linear) or not name.endswith(targets):
            continue
        hb = None
        if name.endswith(".mlp.down_proj"):
            hb = h_down
        elif name.endswith(".self_attn.o_proj"):
            hb = h_o
        elif name.endswith(".linear_attn.out_proj"):
            hb = h_out

        def _hook(_m, inp, _name=name, _hb=hb):
            x = inp[0]
            if _hb is not None and x.shape[-1] % _hb.shape[0] == 0:
                x = apply_hadamard_blocks(x, _hb)
            x2 = x.reshape(-1, x.shape[-1]).float()
            h_loc = (x2.T @ x2).cpu()
            hess[_name] = hess[_name] + h_loc if _name in hess else h_loc

        hooks.append(mod.register_forward_pre_hook(_hook))

    try:
        with torch.no_grad():
            for txt in calib_texts:
                ids = tokenizer.encode(txt, add_special_tokens=False)[:1024]
                if not ids:
                    continue
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                model(input_ids=inp, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    return hess


def prepare_base_model(cfg: PrepareBaseConfig) -> dict[str, Any]:
    """Prepare and export a clean frozen base .bacodi model + base_meta.json."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from codi_dev import exporter as exp_mod
    from codi_dev.hadamard import rotate_qwen35_model

    out_dir = Path(cfg.output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    _tp("pasos=preparar_vocab,pretuning_codi,exportar_base")

    # ------------------------------------------------------------------
    # Phase 1: Prepare general active vocabulary
    # ------------------------------------------------------------------
    _tp(f'fase=preparar_vocab tope=120 detalle="Building general active vocab (max={cfg.vocab_max})"')
    _tp('hecho=0 total=2 unidad=pasos detalle="Loading tokenizer"')
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)

    effective_base_model = cfg.base_model
    atomic_audit: Optional[dict[str, Any]] = None
    atomic_savings: Optional[dict[str, float]] = None
    if cfg.atomic_tool_tokens:
        from .atomic_vocab import add_atomic_tool_tokens, measure_token_savings

        tokenizer_before = AutoTokenizer.from_pretrained(cfg.base_model)
        model_atomic = AutoModelForCausalLM.from_pretrained(
            cfg.base_model, dtype=torch.bfloat16, device_map="cpu"
        )
        atomic_audit = add_atomic_tool_tokens(
            tokenizer,
            model_atomic,
            include_json=bool(cfg.atomic_json_tokens),
        )
        sample_xml = [t for t in _NEUTRAL_CALIB_TEXTS if "<tool_call>" in t]
        sample_json = [
            'State: {"active":true,"locked":false,"items":[{"id":"a","ok":true},{"id":"b","ok":false}]}',
            'Estado: {"ready":true,"busy":false,"nodes":[{"name":"n1","on":true},{"name":"n2","on":false}]}',
        ]
        atomic_savings = measure_token_savings(
            tokenizer_before,
            tokenizer,
            sample_xml,
            json_samples=sample_json if cfg.atomic_json_tokens else None,
        )
        print(
            f"[prepare-base] Atomic vocab: +{len(atomic_audit['added_tokens'])} tokens "
            f"({atomic_audit['old_vocab_size']} -> {atomic_audit['new_vocab_size']}, "
            f"fvt={atomic_audit['fvt_initialized']}, "
            f"xml_save={atomic_savings['xml_reduction_pct']:.1f}%, "
            f"json_save={atomic_savings['json_reduction_pct']:.1f}%, "
            f"bpe_sym={atomic_savings['bpe_symmetry_pct']:.1f}%)",
            flush=True,
        )
        base_atomic_dir = out_dir / "base_atomic"
        base_atomic_dir.mkdir(parents=True, exist_ok=True)
        model_atomic.save_pretrained(str(base_atomic_dir))
        tokenizer.save_pretrained(str(base_atomic_dir))
        del model_atomic
        effective_base_model = str(base_atomic_dir)

    extra_examples: list[CorpusExample] = []
    vocab_src = cfg.vocab_corpus or cfg.data_path
    if vocab_src:
        tr_ex, va_ex, _, _ = load_splits(
            vocab_src,
            prefer_codi=(cfg.codi_steps > 0),
            tokenizer=tokenizer,
            use_chat_template=cfg.use_chat_template,
            bake_tools=True,
            short_system="",
        )
        extra_examples = tr_ex + va_ex

    _tp('hecho=1 total=2 unidad=pasos detalle="Selecting protected active vocabulary"')
    active_vocab = _build_general_active_vocab(tokenizer, cfg.vocab_max, extra_examples=extra_examples)
    _tp(f'hecho=2 total=2 unidad=pasos detalle="V_act={len(active_vocab)}"')
    _tp(f'resultado="ok preparar_vocab: V_act={len(active_vocab)}"')

    # ------------------------------------------------------------------
    # Phase 2: Optional neutral CODI pre-tuning -> base_merged/
    # ------------------------------------------------------------------
    _tp('fase=pretuning_codi tope=3600 detalle="Optional neutral CODI pre-tuning"')
    base_merged_dir = out_dir / "base_merged"
    hf_source_for_export = effective_base_model

    if cfg.data_path and cfg.codi_steps > 0:
        from peft import PeftModel
        from .trainer_codi import TrainConfig, train_lora

        _tp('hecho=0 total=2 unidad=pasos detalle="Training neutral CODI LoRA"')
        tmp_adapter_dir = out_dir / "pretune_adapter"
        tcfg = TrainConfig(
            base_model=effective_base_model,
            data_path=cfg.data_path,
            output_dir=str(tmp_adapter_dir),
            codi_steps=cfg.codi_steps,
            epochs=cfg.pretune_epochs,
            lr=cfg.pretune_lr,
            lora_r=cfg.pretune_lora_r,
            batch_size=cfg.pretune_batch_size,
            micro_batch=cfg.pretune_micro_batch,
            seed=cfg.seed,
            bake_tools=True,
            use_chat_template=cfg.use_chat_template,
        )
        adapter_out = train_lora(tcfg)
        _tp('hecho=1 total=2 unidad=pasos detalle="Merging neutral CODI LoRA into base_merged/"')
        model_m = AutoModelForCausalLM.from_pretrained(effective_base_model, dtype=torch.bfloat16, device_map="cpu")
        model_m = PeftModel.from_pretrained(model_m, str(adapter_out))
        model_m = model_m.merge_and_unload()
        base_merged_dir.mkdir(parents=True, exist_ok=True)
        model_m.save_pretrained(str(base_merged_dir))
        tokenizer.save_pretrained(str(base_merged_dir))
        del model_m
        hf_source_for_export = str(base_merged_dir)
        _tp('hecho=2 total=2 unidad=pasos detalle="Saved base_merged/"')
        _tp('resultado="ok pretuning_codi: merged into base_merged/"')
    else:
        _tp('hecho=1 total=1 unidad=pasos detalle="Skipped (frozen base exported directly)"')
        _tp('resultado="ok pretuning_codi: skipped (clean base)"')

    # ------------------------------------------------------------------
    # Phase 3: Export .bacodi profiles (0 <tools>, 0 system prompt)
    # ------------------------------------------------------------------
    calib_texts: list[str] = []
    if extra_examples:
        for ex in extra_examples[: cfg.n_calib]:
            calib_texts.append(ex.prompt + ex.completion)
    if len(calib_texts) < cfg.n_calib:
        for txt in _NEUTRAL_CALIB_TEXTS:
            calib_texts.append(txt)
            if len(calib_texts) >= cfg.n_calib:
                break

    total_profiles = max(1, len(cfg.profiles))
    _tp(f'fase=exportar_base tope=900 detalle="Exporting {total_profiles} frozen base .bacodi profile(s)"')
    _tp(f'hecho=0 total={total_profiles} unidad=perfiles detalle="Starting export"')

    exported_files: list[str] = []
    fingerprint_hex = ""

    for idx, profile in enumerate(cfg.profiles, start=1):
        t0 = time.perf_counter()
        out_bacodi = out_dir / f"{cfg.model_prefix}-{profile}.bacodi"
        print(f"[prepare-base {idx}/{total_profiles}] Exporting {profile} -> {out_bacodi}", flush=True)

        model = AutoModelForCausalLM.from_pretrained(
            hf_source_for_export, dtype=torch.bfloat16, device_map=cfg.device
        )
        model.eval()

        rot_meta = None
        if cfg.rotate_hadamard:
            rot_meta = rotate_qwen35_model(
                model,
                seed=cfg.sign_seed,
                had_down_block=cfg.had_down_block,
                had_o_block=cfg.had_o_block,
                had_out_block=cfg.had_out_block,
            )

        hess = _calibrate_base_hessians(
            model,
            tokenizer,
            calib_texts,
            had_down_block=cfg.had_down_block,
            had_o_block=cfg.had_o_block,
            had_out_block=cfg.had_out_block,
            rotate_hadamard=cfg.rotate_hadamard,
            device=cfg.device,
        )

        orig_rot = exp_mod.rotate_qwen35_model
        if rot_meta is not None:
            exp_mod.rotate_qwen35_model = lambda *a, **kw: rot_meta
        try:
            exp_mod.export_model_to_bacodi(
                model,
                out_path=str(out_bacodi),
                profile=profile,
                codi_k=int(cfg.codi_steps),
                rotate_hadamard=cfg.rotate_hadamard,
                active_vocab_ids=active_vocab,
                hessians=hess,
                prefix_token_ids=None,  # 0 system prompt, 0 <tools>
                actorder=True,
                inplace=True,
            )
        finally:
            exp_mod.rotate_qwen35_model = orig_rot

        del model, hess
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        fp = compute_base_fingerprint(out_bacodi).hex()
        if not fingerprint_hex:
            fingerprint_hex = fp
        exported_files.append(str(out_bacodi))
        dt = time.perf_counter() - t0
        mb = out_bacodi.stat().st_size / (1024 * 1024)
        print(f"[prepare-base] Done {out_bacodi.name}: {mb:.1f} MiB ({dt:.1f}s)", flush=True)
        _tp(f'hecho={idx} total={total_profiles} unidad=perfiles detalle="{out_bacodi.name} ({mb:.1f} MiB)"')

    base_meta = {
        "format": "codi_base_meta_v1",
        "base_model": cfg.base_model,
        "hf_source": hf_source_for_export,
        "bacodi_files": exported_files,
        "profiles": list(cfg.profiles),
        "base_fingerprint_sha256": fingerprint_hex,
        "rotate_hadamard": bool(cfg.rotate_hadamard),
        "sign_seed": int(cfg.sign_seed),
        "had_down_block": int(cfg.had_down_block),
        "had_o_block": int(cfg.had_o_block),
        "had_out_block": int(cfg.had_out_block),
        "codi_k": int(cfg.codi_steps),
        "active_vocab_size": len(active_vocab),
        "prefix_snapshot": not bool(cfg.no_prefix_snapshot),
        "atomic_tool_tokens": bool(cfg.atomic_tool_tokens),
        "atomic_json_tokens": bool(cfg.atomic_json_tokens),
    }
    if atomic_audit is not None:
        base_meta["atomic_vocab_audit"] = atomic_audit
    if atomic_savings is not None:
        base_meta["atomic_vocab_savings"] = atomic_savings
    meta_path = out_dir / "base_meta.json"
    meta_path.write_text(json.dumps(base_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _tp(f'resultado="ok exportar_base: {len(exported_files)} profile(s) -> {meta_path.name}"')
    return base_meta

#!/usr/bin/env python3
"""Domain-agnostic .bacodi exporter wrapping codi_dev.exporter.

Exports one or more quantization profiles (default: w4_lm8_g32,e8_mlp_w3_gdn)
with language-aware vocabulary pruning, FP64 Hadamard rotation, rotated-Hessian
GPTQ calibration, and hybrid prefix state snapshots. Optionally runs live CUDA
verification if `build/libcodi.so` is present.
"""
from __future__ import annotations

import collections
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from .dataset import CorpusExample, detect_common_prefix, load_corpus_file, load_splits


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


@dataclass
class ExportConfig:
    base_model: str = "Qwen/Qwen3.5-4B"
    adapter_dir: str = ""
    data_path: str = ""
    output_dir: Optional[str] = None
    model_prefix: Optional[str] = None
    profiles: list[str] = field(default_factory=lambda: ["w4_lm8_g32", "e8_mlp_w3_gdn"])
    vocab_max: int = 32768
    n_calib: int = 12
    codi_k: Optional[int] = None
    verify_live: bool = True
    n_verify_cases: int = 6
    device: str = "cuda:0"
    use_chat_template: bool = False
    bake_tools: bool = True


def _infer_codi_k(adapter_dir: Path, override: Optional[int]) -> int:
    if override is not None:
        return int(override)
    codi_json = adapter_dir / "codi.json"
    if codi_json.is_file():
        try:
            meta = json.loads(codi_json.read_text(encoding="utf-8"))
            if meta.get("make_codi") or meta.get("codi_steps") or meta.get("codi_pasos"):
                return int(meta.get("codi_steps", meta.get("codi_pasos", 4)))
        except (OSError, ValueError):
            pass
    return 0


def _collect_vocab_and_prefix(
    data_path: Path,
    tokenizer,
    vocab_max: int,
    use_chat_template: bool = False,
    bake_tools: bool = True,
) -> tuple[str, list[int], list[int], list[CorpusExample]]:
    """Extract common prefix and build the active pruned vocabulary from all JSONL files."""
    train_ex, val_ex, _, _ = load_splits(
        data_path, prefer_codi=True, tokenizer=tokenizer,
        use_chat_template=use_chat_template, bake_tools=bake_tools,
    )
    all_examples: list[CorpusExample] = list(train_ex) + list(val_ex)

    # Also scan any extra .jsonl files in the directory to protect active vocabulary
    if data_path.is_dir():
        loaded_names = set()
        for p in sorted(data_path.glob("*.jsonl")):
            if p.name in loaded_names:
                continue
            loaded_names.add(p.name)
            try:
                all_examples.extend(
                    load_corpus_file(
                        p, tokenizer=tokenizer,
                        use_chat_template=use_chat_template, bake_tools=bake_tools,
                    )
                )
            except ValueError:
                pass

    prefix_text = detect_common_prefix([ex.prompt for ex in (val_ex or train_ex)])
    prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False) if prefix_text else []

    counts: collections.Counter[int] = collections.Counter()
    for tid in prefix_ids:
        counts[tid] += 10000

    lp = len(prefix_text)
    for ex in all_examples:
        suf = ex.prompt[lp:] if (lp and ex.prompt.startswith(prefix_text)) else ex.prompt
        if suf:
            for tid in tokenizer.encode(suf, add_special_tokens=False):
                counts[tid] += 1
        if ex.completion:
            for tid in tokenizer.encode(ex.completion, add_special_tokens=False):
                counts[tid] += 5
        if ex.user_text:
            for tid in tokenizer.encode(ex.user_text, add_special_tokens=False):
                counts[tid] += 2

    must_have: set[int] = set(range(256))
    must_have.update(int(t) for t in prefix_ids)
    for tid in getattr(tokenizer, "all_special_ids", []) or []:
        if tid is not None and tid >= 0:
            must_have.add(int(tid))
    for special_txt in (
        "<tool_call>",
        "</tool_call>",
        "<function=",
        "</function>",
        "<parameter=",
        "</parameter>",
        "<|im_start|>",
        "<|im_end|>",
    ):
        for tid in tokenizer.encode(special_txt, add_special_tokens=False):
            must_have.add(int(tid))

    selected = sorted(must_have)
    seen = set(selected)
    for tid, _ in counts.most_common():
        if len(selected) >= vocab_max:
            break
        if tid not in seen:
            selected.append(int(tid))
            seen.add(int(tid))
    nxt = 0
    while len(selected) < vocab_max:
        if nxt not in seen:
            selected.append(nxt)
            seen.add(nxt)
        nxt += 1
    selected.sort()
    print(
        f"[export] Scanned {len(all_examples)} examples -> {len(counts)} unique tokens, "
        f"V_act={len(selected)}, prefix={len(prefix_ids)} tok",
        flush=True,
    )
    return prefix_text, prefix_ids, selected, (val_ex or train_ex)


def _calibrate_rotated_hessians(
    model,
    tokenizer,
    examples: Sequence[CorpusExample],
    prefix_text: str,
    n_calib: int,
    device: str,
):
    import torch
    import torch.nn as nn
    from codi_dev.hadamard import apply_hadamard_blocks, hadamard_pow2

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    h_down = hadamard_pow2(512, dtype=torch.bfloat16, device=device)
    h_o = hadamard_pow2(256, dtype=torch.bfloat16, device=device)
    h_out = hadamard_pow2(128, dtype=torch.bfloat16, device=device)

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
            if _hb is not None:
                x = apply_hadamard_blocks(x, _hb)
            x2 = x.reshape(-1, x.shape[-1]).float()
            h_loc = (x2.T @ x2).cpu()
            hess[_name] = hess[_name] + h_loc if _name in hess else h_loc

        hooks.append(mod.register_forward_pre_hook(_hook))

    tool_ex = [ex for ex in examples if ex.kind == "tool"]
    other_ex = [ex for ex in examples if ex.kind != "tool"]
    calib = tool_ex[: max(1, n_calib - 3)] + other_ex[:3]
    if len(calib) < n_calib:
        seen_ids = {id(x) for x in calib}
        for ex in examples:
            if id(ex) not in seen_ids:
                calib.append(ex)
                seen_ids.add(id(ex))
                if len(calib) >= n_calib:
                    break
    calib = calib[:n_calib]

    _tp(f'fase=calibrar tope=300 detalle="Calibrating rotated Hessians ({len(calib)} cases)"')
    _tp(f'hecho=0 total={len(calib)} unidad=casos detalle="Starting calibration"')
    lp = len(prefix_text)
    try:
        with torch.no_grad():
            for i, ex in enumerate(calib, start=1):
                if i == 1:
                    ids = tokenizer.encode(ex.prompt + ex.completion, add_special_tokens=False)[:1536]
                else:
                    suf = ex.prompt[lp:] if (lp and ex.prompt.startswith(prefix_text)) else ex.prompt
                    ids = tokenizer.encode(suf + ex.completion, add_special_tokens=False)[:512]
                if not ids:
                    continue
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                model(input_ids=inp, use_cache=False)
                _tp(f'hecho={i} total={len(calib)} unidad=casos detalle="Calibrated {i}/{len(calib)} ({len(ids)} tok)"')
    finally:
        for h in hooks:
            h.remove()

    _tp(f'resultado="ok calibrar: {len(hess)} Hessians"')
    return hess


def _write_prefix_snapshot(out_path: Path, prefix_ids: list[int], device: str) -> int:
    import torch
    from codi_dev.format_io import BacodiFile, BacodiWriter, Dtype, Flags
    from codi_dev.oracle import CodiOracle
    from codi_dev.quant import pack_tensor

    _tp(f'fase=snapshot tope=300 detalle="Computing hybrid prefix snapshot ({len(prefix_ids)} tok)"')
    _tp(f'hecho=0 total={max(1, len(prefix_ids))} unidad=tokens detalle="Loading CodiOracle on {device}"')

    with CodiOracle(str(out_path), mode="float_ref", device=device) as oracle:
        st = oracle.new_empty_state()
        chunk = 256
        for start in range(0, len(prefix_ids), chunk):
            end = min(start + chunk, len(prefix_ids))
            oracle.prefill(prefix_ids[start:end], st)
            _tp(f'hecho={end} total={len(prefix_ids)} unidad=tokens detalle="Prefix {end}/{len(prefix_ids)}"')

        with BacodiFile(str(out_path), verify_sha256=False) as bf:
            writer = BacodiWriter(manifest=dict(bf.manifest), flags=bf.header.flags)
            if bf.hadamard is not None:
                writer.set_hadamard(bf.hadamard)
            if bf.vocab is not None:
                writer.set_vocab(bf.vocab, pruned=bool(bf.header.flags & Flags.PRUNED_LM_HEAD))
            for e in bf.entries:
                if e.name.startswith("snapshot."):
                    continue
                sc_name = bf.entries[e.scale_tensor_idx].name if e.scale_tensor_idx < len(bf.entries) else None
                writer.add_tensor(
                    e.name,
                    bytes(bf.get_tensor_view(e.name, verify_hash=False)),
                    shape=e.logical_shape(),
                    dtype=e.dtype,
                    group_size=e.group_size,
                    scale_name=sc_name,
                )
            writer.set_snapshot_prefix(prefix_ids)
            for l, ltype in enumerate(oracle.layer_types):
                if ltype == "linear_attention":
                    gs = st.gdn_states[l]
                    raw_c, _, _, _ = pack_tensor(gs.conv_state, Dtype.FP32)
                    raw_r, _, _, _ = pack_tensor(gs.recurrent_state, Dtype.FP32)
                    writer.add_tensor(f"snapshot.layers.{l}.gdn.conv_state", raw_c, tuple(gs.conv_state.shape), Dtype.FP32, section="snapshot")
                    writer.add_tensor(f"snapshot.layers.{l}.gdn.recurrent_state", raw_r, tuple(gs.recurrent_state.shape), Dtype.FP32, section="snapshot")
                else:
                    ast = st.attn_states[l]
                    assert ast.k_cache is not None and ast.v_cache is not None
                    raw_k, _, _, _ = pack_tensor(ast.k_cache, Dtype.INT8)
                    raw_v, _, _, _ = pack_tensor(ast.v_cache, Dtype.INT8)
                    raw_ks, _, _, _ = pack_tensor(ast.k_scales, Dtype.FP16)
                    raw_vs, _, _, _ = pack_tensor(ast.v_scales, Dtype.FP16)
                    writer.add_tensor(f"snapshot.layers.{l}.attn.k_cache", raw_k, tuple(ast.k_cache.shape), Dtype.INT8, section="snapshot")
                    writer.add_tensor(f"snapshot.layers.{l}.attn.v_cache", raw_v, tuple(ast.v_cache.shape), Dtype.INT8, section="snapshot")
                    writer.add_tensor(f"snapshot.layers.{l}.attn.k_scales", raw_ks, tuple(ast.k_scales.shape), Dtype.FP16, section="snapshot")
                    writer.add_tensor(f"snapshot.layers.{l}.attn.v_scales", raw_vs, tuple(ast.v_scales.shape), Dtype.FP16, section="snapshot")

        tmp_out = Path(f"{out_path}.tmp")
        hdr = writer.write(tmp_out)
        tmp_out.replace(out_path)
    return int(hdr.total_file_bytes)


def _verify_live_cuda(
    bacodi_path: Path,
    tokenizer,
    examples: Sequence[CorpusExample],
    prefix_text: str,
    lib_so: Path,
    n_cases: int = 6,
    device_index: int = 0,
    max_tokens: int = 64,
) -> bool:
    """Run live CUDA verification via libcodi.so when available."""
    from codi_dev.cuda_bridge import CudaCodiEngine

    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    eos_ids = {im_end_id, tokenizer.eos_token_id}
    lp = len(prefix_text)
    cases = [ex for ex in examples if (not lp or ex.prompt.startswith(prefix_text))][:n_cases]
    if not cases:
        return True

    t_open = time.perf_counter()
    with CudaCodiEngine(str(lib_so), str(bacodi_path), device_index=device_index) as eng:
        open_ms = (time.perf_counter() - t_open) * 1000.0
        print(
            f"[live] Opened {bacodi_path.name} in {open_ms:.1f} ms | "
            f"VRAM weights={eng.info.vram_weights_bytes / (1024**2):.1f} MB, "
            f"prefix={eng.info.prefix_num_tokens} tok, V_act={eng.info.active_vocab_size}",
            flush=True,
        )
        eng.reset_session(restore_prefix=True)
        eng.prefill([1, 2])
        tok0 = eng.run_codi_and_sample_graph(eng.info.codi_k)
        eng.decode_step_graph(tok0)

        ttfts, tps_list = [], []
        for idx, ex in enumerate(cases, start=1):
            suffix = ex.prompt[lp:] if lp else ex.prompt
            suf_ids = tokenizer.encode(suffix, add_special_tokens=False)
            t0 = time.perf_counter()
            eng.reset_session(restore_prefix=True)
            if suf_ids:
                eng.prefill(suf_ids)
            first_tok = eng.run_codi_and_sample_graph(eng.info.codi_k)
            ttfts.append((time.perf_counter() - t0) * 1000.0)

            gen = [first_tok]
            cur = first_tok
            t_dec = time.perf_counter()
            while len(gen) < max_tokens and cur not in eos_ids:
                cur = eng.decode_step_graph(cur)
                if cur in eos_ids:
                    break
                gen.append(cur)
            dt = time.perf_counter() - t_dec
            tps_list.append(max(1, len(gen) - 1) / dt if dt > 0 else 0.0)
            out_txt = tokenizer.decode(gen, skip_special_tokens=False).strip()
            print(
                f"  case {idx}/{len(cases)} [{ex.kind}] TTFT={ttfts[-1]:.1f}ms -> {out_txt[:140]}",
                flush=True,
            )

        print(
            f"[live] OK {bacodi_path.name}: cases={len(cases)}, "
            f"avg_TTFT={sum(ttfts)/len(ttfts):.1f} ms, avg_decode={sum(tps_list)/len(tps_list):.1f} tok/s",
            flush=True,
        )
    return True


def export_bacodi_profiles(cfg: ExportConfig) -> list[Path]:
    """Export one or more .bacodi profiles from a base model + LoRA adapter."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from codi_dev import exporter as exp_mod
    from codi_dev.hadamard import rotate_qwen35_model

    adapter_dir = Path(cfg.adapter_dir).expanduser()
    data_path = Path(cfg.data_path).expanduser()
    out_dir = (
        Path(cfg.output_dir).expanduser()
        if cfg.output_dir
        else (adapter_dir.parent if adapter_dir.name in ("adapter", "adaptador") else adapter_dir)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    model_prefix = cfg.model_prefix or (out_dir.name if out_dir.name else "model")
    codi_k = _infer_codi_k(adapter_dir, cfg.codi_k)
    lib_so = ROOT / "build" / "libcodi.so"

    tok_src = str(adapter_dir) if (adapter_dir / "tokenizer_config.json").exists() else cfg.base_model
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    prefix_text, prefix_ids, active_vocab, eval_examples = _collect_vocab_and_prefix(
        data_path, tokenizer, vocab_max=cfg.vocab_max,
        use_chat_template=cfg.use_chat_template, bake_tools=cfg.bake_tools,
    )

    exported: list[Path] = []
    _tp("pasos=cargar_rotar,calibrar,cuantizar_escribir,snapshot")

    for idx, profile in enumerate(cfg.profiles, start=1):
        t_start = time.perf_counter()
        out_bacodi = out_dir / f"{model_prefix}-{profile}.bacodi"
        print(f"\n[export {idx}/{len(cfg.profiles)}] Exporting profile '{profile}' -> {out_bacodi}", flush=True)
        _tp(f'fase=cargar_rotar tope=240 detalle="Loading {cfg.base_model} + LoRA ({profile})"')
        _tp('hecho=0 total=3 unidad=pasos detalle="Loading base model"')

        model = AutoModelForCausalLM.from_pretrained(cfg.base_model, dtype=torch.bfloat16, device_map=cfg.device)
        _tp('hecho=1 total=3 unidad=pasos detalle="Merging LoRA adapter"')
        if (adapter_dir / "adapter_config.json").exists():
            model = PeftModel.from_pretrained(model, str(adapter_dir))
            model = model.merge_and_unload()
        model.eval()
        _tp('hecho=2 total=3 unidad=pasos detalle="Applying FP64 Hadamard rotation"')
        rot_meta = rotate_qwen35_model(model, had_down_block=512, had_o_block=256, had_out_block=128)
        _tp('hecho=3 total=3 unidad=pasos detalle="Hadamard rotation complete"')
        _tp(f'resultado="ok cargar_rotar ({time.perf_counter() - t_start:.1f}s)"')

        hess = _calibrate_rotated_hessians(
            model, tokenizer, eval_examples, prefix_text, n_calib=cfg.n_calib, device=cfg.device
        )

        _tp(f'fase=cuantizar_escribir tope=600 detalle="Quantizing ({profile}) and writing .bacodi"')
        _tp('hecho=0 total=32 unidad=capas detalle="Starting layer quantization"')

        orig_rot = exp_mod.rotate_qwen35_model
        exp_mod.rotate_qwen35_model = lambda *a, **kw: rot_meta
        try:
            res = exp_mod.export_model_to_bacodi(
                model,
                out_path=str(out_bacodi),
                profile=profile,
                codi_k=codi_k,
                rotate_hadamard=True,
                active_vocab_ids=active_vocab,
                hessians=hess,
                prefix_token_ids=None,
                actorder=True,
                inplace=True,
                progress_cb=lambda done, tot: _tp(
                    f'hecho={done} total={tot} unidad=capas detalle="Layer {done}/{tot} quantized"'
                ),
            )
        finally:
            exp_mod.rotate_qwen35_model = orig_rot

        _tp(f'resultado="ok cuantizar_escribir: {res["total_file_bytes"] / (1024**2):.1f} MB"')

        del model, hess
        torch.cuda.empty_cache()

        if prefix_ids:
            total_bytes = _write_prefix_snapshot(out_bacodi, prefix_ids, device=cfg.device)
            Path(f"{out_bacodi}.prefix.txt").write_text(prefix_text, encoding="utf-8")
            total_mb = total_bytes / (1024 * 1024)
            _tp(f'resultado="ok snapshot: {total_mb:.1f} MB ({len(prefix_ids)} tok)"')
        else:
            total_mb = out_bacodi.stat().st_size / (1024 * 1024)

        print(f"[export] Done: {out_bacodi} ({total_mb:.2f} MB, {time.perf_counter() - t_start:.1f}s)", flush=True)
        exported.append(out_bacodi)

        if cfg.verify_live and lib_so.is_file():
            dev_idx = int(cfg.device.split(":")[1]) if ":" in cfg.device else 0
            try:
                _verify_live_cuda(
                    out_bacodi,
                    tokenizer,
                    eval_examples,
                    prefix_text,
                    lib_so=lib_so,
                    n_cases=cfg.n_verify_cases,
                    device_index=dev_idx,
                )
            except Exception as exc:
                print(f"[export] Warning: live CUDA verification failed for {profile}: {exc}", flush=True)

    return exported

"""Exportador de modelos Qwen3.5 (+ LoRA opcional + prefijo) al formato binario .bacodi."""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .format_io import (
    BacodiWriter,
    Dtype,
    Flags,
    HadamardCodiSection,
    VocabSection,
)
from .hadamard import (
    DEFAULT_SIGN_SEED,
    pack_sign_bitmask,
    rotate_qwen35_model,
)
from .oracle import CodiOracle
from .quant import pack_tensor


# Perfiles de precisión mixta quirúrgica
PROFILES: dict[str, dict[str, Any]] = {
    "fp32_ref": {
        "mlp": Dtype.FP32,
        "gdn_qkvz": Dtype.FP32,
        "gdn_ab": Dtype.FP32,
        "gdn_out": Dtype.FP32,
        "attn_qkvg": Dtype.FP32,
        "attn_o": Dtype.FP32,
        "lm_head": Dtype.FP32,
        "embed": Dtype.FP32,
        "sensitive_layers": set(),
        "kv_int8": False,
    },
    "fp16_ref": {
        "mlp": Dtype.W16_FP16,
        "gdn_qkvz": Dtype.W16_FP16,
        "gdn_ab": Dtype.W16_FP16,
        "gdn_out": Dtype.W16_FP16,
        "attn_qkvg": Dtype.W16_FP16,
        "attn_o": Dtype.W16_FP16,
        "lm_head": Dtype.W16_FP16,
        "embed": Dtype.FP16,
        "sensitive_layers": set(),
        "kv_int8": False,
    },
    "w4_lm8_g64": {
        "mlp": Dtype.W4_SYM_G64,
        "gdn_qkvz": Dtype.W4_SYM_G64,
        "gdn_ab": Dtype.W16_FP16,
        "gdn_out": Dtype.W4_SYM_G64,
        "attn_qkvg": Dtype.W4_SYM_G64,
        "attn_o": Dtype.W4_SYM_G64,
        "lm_head": Dtype.W8_SYM_PC,
        "embed": Dtype.W8_SYM_PC,
        "prune_embed": True,
        "sensitive_layers": set(),
        "kv_int8": True,
    },
    "w4_lm8_g32": {
        # Perfil ganador medido en v10-codi-es: W4_SYM_G32 + actorder en capas,
        # lm_head y embed_tokens podados en W8_SYM_PC, in_proj_a/b en W16_FP16, KV INT8 H256
        "mlp": Dtype.W4_SYM_G32,
        "gdn_qkvz": Dtype.W4_SYM_G32,
        "gdn_ab": Dtype.W16_FP16,
        "gdn_out": Dtype.W4_SYM_G32,
        "attn_qkvg": Dtype.W4_SYM_G32,
        "attn_o": Dtype.W4_SYM_G32,
        "lm_head": Dtype.W8_SYM_PC,
        "embed": Dtype.W8_SYM_PC,
        "prune_embed": True,
        "sensitive_layers": set(),
        "kv_int8": True,
    },
    "w4_smart_mix": {
        # Precisión mixta quirúrgica:
        # - MLPs y GDN principales en W4_SYM_G64
        # - in_proj_a / in_proj_b de GDN en FP16 (W16_FP16)
        # - Full-Attention (q/k/v/o_proj), lm_head/embed podados y capas sensibles (0 y última) en W8_SYM_PC
        "mlp": Dtype.W4_SYM_G64,
        "gdn_qkvz": Dtype.W4_SYM_G64,
        "gdn_ab": Dtype.W16_FP16,
        "gdn_out": Dtype.W4_SYM_G64,
        "attn_qkvg": Dtype.W8_SYM_PC,
        "attn_o": Dtype.W8_SYM_PC,
        "lm_head": Dtype.W8_SYM_PC,
        "embed": Dtype.W8_SYM_PC,
        "prune_embed": True,
        "sensitive_layers": "first_and_last",
        "kv_int8": True,
    },
    "w4_smart_mix_g32": {
        "mlp": Dtype.W4_SYM_G32,
        "gdn_qkvz": Dtype.W4_SYM_G32,
        "gdn_ab": Dtype.W16_FP16,
        "gdn_out": Dtype.W4_SYM_G32,
        "attn_qkvg": Dtype.W8_SYM_PC,
        "attn_o": Dtype.W8_SYM_PC,
        "lm_head": Dtype.W8_SYM_PC,
        "embed": Dtype.W8_SYM_PC,
        "prune_embed": True,
        "sensitive_layers": "first_and_last",
        "kv_int8": True,
    },
    "e8_mlp_w3_gdn": {
        # Perfil ultra-liviano (~1.24 GB/tok, FnTop1=98.78%, FnExact=96.30% en PTQ):
        # - MLPs en retículo vectorial E8 2-bit (W2_E8_G64)
        # - GDN en W3_LLOYD_G64 + w_ab en W16_FP16
        # - Full-Attn y capas sensibles (0 y última) en W4_SYM_G64
        # - lm_head y embed_tokens podados en W8_SYM_PC + KV INT8 H256
        "mlp": Dtype.W2_E8_G64,
        "gdn_qkvz": Dtype.W3_LLOYD_G64,
        "gdn_ab": Dtype.W16_FP16,
        "gdn_out": Dtype.W3_LLOYD_G64,
        "attn_qkvg": Dtype.W4_SYM_G64,
        "attn_o": Dtype.W4_SYM_G64,
        "lm_head": Dtype.W8_SYM_PC,
        "embed": Dtype.W8_SYM_PC,
        "prune_embed": True,
        "sensitive_layers": "first_and_last",
        "sensitive_dtype": Dtype.W4_SYM_G64,
        "kv_int8": True,
    },
    "w2mlp": {
        "mlp": Dtype.W2_LLOYD_G64,
        "gdn_qkvz": Dtype.W3_LLOYD_G64,
        "gdn_ab": Dtype.W16_FP16,
        "gdn_out": Dtype.W3_LLOYD_G64,
        "attn_qkvg": Dtype.W4_SYM_G64,
        "attn_o": Dtype.W4_SYM_G64,
        "lm_head": Dtype.W8_SYM_PC,
        "embed": Dtype.FP16,
        "sensitive_layers": "first_and_last",
        "kv_int8": True,
    },
}


def _effective_rmsnorm_weight(norm_mod: nn.Module) -> torch.Tensor:
    w = norm_mod.weight.detach().float()
    cls_name = type(norm_mod).__name__
    if getattr(norm_mod, "unit_offset", False) or "Qwen3_5" in cls_name or "Gemma" in cls_name:
        return 1.0 + w
    return w


def _interleave_gate_up(w_gate: torch.Tensor, w_up: torch.Tensor, block_size: int) -> torch.Tensor:
    """Intercala [gate_blk0; up_blk0; gate_blk1; up_blk1; ...] según Sección 2.2.1."""
    inter, d = w_gate.shape
    blk = block_size if (block_size > 0 and inter % block_size == 0) else inter
    n_blk = inter // blk
    g = w_gate.reshape(n_blk, blk, d)
    u = w_up.reshape(n_blk, blk, d)
    return torch.stack([g, u], dim=1).reshape(2 * inter, d)


def _add_quantized_tensor(
    writer: BacodiWriter,
    name: str,
    tensor: torch.Tensor,
    dtype: Dtype,
    H: torch.Tensor | None = None,
    actorder: bool = True,
) -> None:
    raw, sc_raw, sc_shape, group_size = pack_tensor(tensor, dtype, H=H, actorder=actorder)
    scale_name = None
    if sc_raw is not None and sc_shape is not None:
        scale_name = f"{name}.scales"
        writer.add_tensor(scale_name, sc_raw, shape=sc_shape, dtype=Dtype.FP16, group_size=0, scale_name=None)
    writer.add_tensor(
        name,
        raw,
        shape=tuple(tensor.shape),
        dtype=dtype,
        group_size=group_size,
        scale_name=scale_name,
    )


@torch.no_grad()
def export_model_to_bacodi(
    model: nn.Module,
    out_path: str | Path,
    profile: str = "w4_smart_mix",
    codi_k: int = 4,
    rotate_hadamard: bool = True,
    sign_seed: int = DEFAULT_SIGN_SEED,
    had_down_block: int = 512,
    had_o_block: int = 256,
    had_out_block: int = 128,
    active_vocab_ids: list[int] | np.ndarray | None = None,
    hessians: dict[str, torch.Tensor] | None = None,
    prefix_token_ids: list[int] | None = None,
    actorder: bool = True,
    inplace: bool = False,
    snapshot_device: str = "cpu",
    progress_cb: Any = None,
    override_sensitive_layers: set[int] | None = None,
) -> dict[str, Any]:
    """Exporta un modelo Qwen3.5 (HF o sintético compatible) a un archivo binario .bacodi."""
    if profile not in PROFILES:
        raise ValueError(f"Perfil desconocido: {profile!r}. Opciones: {sorted(PROFILES)}")
    prof = PROFILES[profile]

    work_model = model if inplace else copy.deepcopy(model)
    base = work_model.get_base_model() if hasattr(work_model, "get_base_model") else work_model
    text = base.model
    cfg = base.config

    hidden_size = int(text.embed_tokens.weight.shape[1])
    full_vocab_size = int(text.embed_tokens.weight.shape[0])
    num_layers = len(text.layers)
    intermediate_size = int(text.layers[0].mlp.gate_proj.weight.shape[0])

    # Ajustar bloques Hadamard si el modelo es sintético pequeño
    eff_down = had_down_block if (had_down_block > 0 and intermediate_size % had_down_block == 0) else 0
    if rotate_hadamard and eff_down == 0 and (intermediate_size & (intermediate_size - 1)) == 0:
        eff_down = intermediate_size

    head_dim = int(getattr(cfg, "head_dim", 256))
    eff_o = had_o_block if (had_o_block > 0 and head_dim % had_o_block == 0) else (head_dim if (head_dim & (head_dim - 1)) == 0 else 0)
    gdn_head_v_dim = int(getattr(cfg, "linear_value_head_dim", 128))
    eff_out = had_out_block if (had_out_block > 0 and gdn_head_v_dim % had_out_block == 0) else (gdn_head_v_dim if (gdn_head_v_dim & (gdn_head_v_dim - 1)) == 0 else 0)

    rot_meta = None
    if rotate_hadamard:
        rot_meta = rotate_qwen35_model(
            work_model,
            seed=sign_seed,
            had_down_block=eff_down,
            had_o_block=eff_o,
            had_out_block=eff_out,
        )

    # Detectar tipos de capa
    layer_types: list[str] = []
    for layer in text.layers:
        if hasattr(layer, "linear_attn") and layer.linear_attn is not None:
            layer_types.append("linear_attention")
        else:
            layer_types.append("full_attention")

    # Sensibilidad de capas
    if override_sensitive_layers is not None:
        sensitive_layers = set(override_sensitive_layers)
    else:
        sens_cfg = prof["sensitive_layers"]
        if sens_cfg == "first_and_last":
            sensitive_layers = {0, num_layers - 1}
        else:
            sensitive_layers = set(sens_cfg)

    # Vocabulario podado (lm_head + opcionalmente embed_tokens)
    pruned = active_vocab_ids is not None
    if pruned:
        act_to_orig = np.ascontiguousarray(active_vocab_ids, dtype="<u4")
        orig_to_act = np.full(full_vocab_size, -1, dtype="<i4")
        for idx_act, idx_orig in enumerate(act_to_orig):
            orig_to_act[int(idx_orig)] = idx_act
        act_idx_t = torch.from_numpy(act_to_orig.astype(np.int64)).to(base.lm_head.weight.device)
        lm_head_w = base.lm_head.weight.data[act_idx_t]
        if prof.get("prune_embed", False):
            embed_w = text.embed_tokens.weight.data[act_idx_t.to(text.embed_tokens.weight.device)]
        else:
            embed_w = text.embed_tokens.weight.data
    else:
        act_to_orig = np.arange(full_vocab_size, dtype="<u4")
        orig_to_act = np.arange(full_vocab_size, dtype="<i4")
        lm_head_w = base.lm_head.weight.data
        embed_w = text.embed_tokens.weight.data

    manifest = {
        "architecture": "qwen3_5_hybrid",
        "profile": profile,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_layers": num_layers,
        "layer_types": layer_types,
        "num_attention_heads": int(getattr(cfg, "num_attention_heads", 16)),
        "num_key_value_heads": int(getattr(cfg, "num_key_value_heads", 4)),
        "head_dim": head_dim,
        "attn_output_gate": bool(getattr(cfg, "attn_output_gate", True)),
        "partial_rotary_factor": float(getattr(cfg, "partial_rotary_factor", 0.25)),
        "rope_theta": float(getattr(cfg, "rope_theta", 10000000.0)),
        "rms_norm_eps": float(getattr(cfg, "rms_norm_eps", 1e-6)),
        "linear_num_key_heads": int(getattr(cfg, "linear_num_key_heads", 16)),
        "linear_num_value_heads": int(getattr(cfg, "linear_num_value_heads", 32)),
        "linear_key_head_dim": int(getattr(cfg, "linear_key_head_dim", 128)),
        "linear_value_head_dim": gdn_head_v_dim,
        "linear_conv_kernel_dim": int(getattr(cfg, "linear_conv_kernel_dim", 4)),
        "full_vocab_size": full_vocab_size,
        "active_vocab_size": int(act_to_orig.size),
        "codi_k": int(codi_k),
        "kv_int8_hadamard": bool(prof["kv_int8"]),
    }

    writer = BacodiWriter(manifest=manifest, flags=int(Flags.NONE))

    if rot_meta is not None:
        h_outer = rot_meta["h_outer"]
        h_outer_np = h_outer.numpy().astype(np.float32) if h_outer is not None else np.empty((0, 0), dtype=np.float32)
        h_outer_dim = int(h_outer_np.shape[0]) if h_outer is not None else 0
        writer.set_hadamard(
            HadamardCodiSection(
                hidden_size=hidden_size,
                had_down_block=eff_down,
                had_o_block=eff_o,
                had_out_block=eff_out,
                codi_k=int(codi_k),
                sign_seed=int(sign_seed),
                rms_norm_eps=float(manifest["rms_norm_eps"]),
                h_outer_dim=h_outer_dim,
                sign_bitmask=pack_sign_bitmask(rot_meta["signs"]),
                h_outer_matrix=h_outer_np,
                gamma_final=rot_meta["gamma_final"].numpy().astype(np.float32),
            )
        )

    writer.set_vocab(
        VocabSection(full_vocab_size=full_vocab_size, act_to_orig=act_to_orig, orig_to_act=orig_to_act),
        pruned=pruned,
    )

    hess = hessians or {}

    # Embed y lm_head
    _add_quantized_tensor(writer, "embed_tokens", embed_w, prof["embed"])
    _add_quantized_tensor(writer, "lm_head", lm_head_w, prof["lm_head"])
    if not rotate_hadamard:
        _add_quantized_tensor(writer, "norm.weight", _effective_rmsnorm_weight(text.norm), Dtype.FP32)

    for l, layer in enumerate(text.layers):
        is_sens = l in sensitive_layers
        sens_dt = prof.get("sensitive_dtype", Dtype.W8_SYM_PC)
        if not rotate_hadamard:
            _add_quantized_tensor(writer, f"layers.{l}.input_layernorm.weight", _effective_rmsnorm_weight(layer.input_layernorm), Dtype.FP32)
            _add_quantized_tensor(writer, f"layers.{l}.post_attention_layernorm.weight", _effective_rmsnorm_weight(layer.post_attention_layernorm), Dtype.FP32)

        if layer_types[l] == "linear_attention":
            gdn = layer.linear_attn
            w_qkvz = torch.cat([gdn.in_proj_qkv.weight.data, gdn.in_proj_z.weight.data], dim=0)
            w_ab = torch.cat([gdn.in_proj_b.weight.data, gdn.in_proj_a.weight.data], dim=0)

            dt_qkvz = sens_dt if (is_sens and prof["gdn_qkvz"] not in (Dtype.FP32, Dtype.W16_FP16)) else prof["gdn_qkvz"]
            dt_out = sens_dt if (is_sens and prof["gdn_out"] not in (Dtype.FP32, Dtype.W16_FP16)) else prof["gdn_out"]

            _add_quantized_tensor(writer, f"layers.{l}.gdn.w_qkvz", w_qkvz, dt_qkvz, H=hess.get(f"model.layers.{l}.linear_attn.in_proj_qkv"), actorder=actorder)
            _add_quantized_tensor(writer, f"layers.{l}.gdn.w_ab", w_ab, prof["gdn_ab"])
            _add_quantized_tensor(writer, f"layers.{l}.gdn.conv1d.weight", gdn.conv1d.weight.data.squeeze(1), Dtype.FP32)
            if gdn.conv1d.bias is not None:
                _add_quantized_tensor(writer, f"layers.{l}.gdn.conv1d.bias", gdn.conv1d.bias.data, Dtype.FP32)
            _add_quantized_tensor(writer, f"layers.{l}.gdn.A_log", gdn.A_log.data, Dtype.FP32)
            _add_quantized_tensor(writer, f"layers.{l}.gdn.dt_bias", gdn.dt_bias.data, Dtype.FP32)
            _add_quantized_tensor(writer, f"layers.{l}.gdn.norm.weight", gdn.norm.weight.data, Dtype.FP32)
            _add_quantized_tensor(writer, f"layers.{l}.gdn.out_proj", gdn.out_proj.weight.data, dt_out, H=hess.get(f"model.layers.{l}.linear_attn.out_proj"), actorder=actorder)
            if gdn.out_proj.bias is not None:
                _add_quantized_tensor(writer, f"layers.{l}.gdn.out_proj.bias", gdn.out_proj.bias.data, Dtype.FP32)
        else:
            attn = layer.self_attn
            w_qkvg = torch.cat([attn.q_proj.weight.data, attn.k_proj.weight.data, attn.v_proj.weight.data], dim=0)
            dt_qkvg = sens_dt if (is_sens and prof["attn_qkvg"] not in (Dtype.FP32, Dtype.W16_FP16)) else prof["attn_qkvg"]
            dt_o = sens_dt if (is_sens and prof["attn_o"] not in (Dtype.FP32, Dtype.W16_FP16)) else prof["attn_o"]

            _add_quantized_tensor(writer, f"layers.{l}.attn.w_qkvg", w_qkvg, dt_qkvg, H=hess.get(f"model.layers.{l}.self_attn.q_proj"), actorder=actorder)
            _add_quantized_tensor(writer, f"layers.{l}.attn.q_norm.weight", _effective_rmsnorm_weight(attn.q_norm), Dtype.FP32)
            _add_quantized_tensor(writer, f"layers.{l}.attn.k_norm.weight", _effective_rmsnorm_weight(attn.k_norm), Dtype.FP32)
            _add_quantized_tensor(writer, f"layers.{l}.attn.o_proj", attn.o_proj.weight.data, dt_o, H=hess.get(f"model.layers.{l}.self_attn.o_proj"), actorder=actorder)
            if attn.o_proj.bias is not None:
                _add_quantized_tensor(writer, f"layers.{l}.attn.o_proj.bias", attn.o_proj.bias.data, Dtype.FP32)

        # MLP
        mlp = layer.mlp
        w_gu = _interleave_gate_up(mlp.gate_proj.weight.data, mlp.up_proj.weight.data, eff_down)
        dt_mlp = sens_dt if (is_sens and prof["mlp"] not in (Dtype.FP32, Dtype.W16_FP16)) else prof["mlp"]
        _add_quantized_tensor(writer, f"layers.{l}.mlp.w_gate_up", w_gu, dt_mlp, H=hess.get(f"model.layers.{l}.mlp.gate_proj"), actorder=actorder)
        _add_quantized_tensor(writer, f"layers.{l}.mlp.down_proj", mlp.down_proj.weight.data, dt_mlp, H=hess.get(f"model.layers.{l}.mlp.down_proj"), actorder=actorder)
        if mlp.down_proj.bias is not None:
            _add_quantized_tensor(writer, f"layers.{l}.mlp.down_proj.bias", mlp.down_proj.bias.data, Dtype.FP32)

        if progress_cb is not None:
            progress_cb(l + 1, num_layers)

    out_path = Path(out_path)
    header = writer.write(out_path)

    # Si se pidió snapshot de prefijo, correr CodiOracle sobre el archivo recién escrito y re-escribir con Sección 5
    if prefix_token_ids:
        with CodiOracle(out_path, mode="float_ref", device=snapshot_device) as oracle:
            st = oracle.new_empty_state()
            oracle.prefill(prefix_token_ids, st)
            writer.set_snapshot_prefix(prefix_token_ids)
            for l, ltype in enumerate(layer_types):
                if ltype == "linear_attention":
                    gs = st.gdn_states[l]
                    raw_c, _, _, _ = pack_tensor(gs.conv_state, Dtype.FP32)
                    raw_r, _, _, _ = pack_tensor(gs.recurrent_state, Dtype.FP32)
                    writer.add_tensor(f"snapshot.layers.{l}.gdn.conv_state", raw_c, tuple(gs.conv_state.shape), Dtype.FP32, section="snapshot")
                    writer.add_tensor(f"snapshot.layers.{l}.gdn.recurrent_state", raw_r, tuple(gs.recurrent_state.shape), Dtype.FP32, section="snapshot")
                else:
                    ast = st.attn_states[l]
                    assert ast.k_cache is not None and ast.v_cache is not None
                    if oracle.kv_int8:
                        raw_k, _, _, _ = pack_tensor(ast.k_cache, Dtype.INT8)
                        raw_v, _, _, _ = pack_tensor(ast.v_cache, Dtype.INT8)
                        raw_ks, _, _, _ = pack_tensor(ast.k_scales, Dtype.FP16)
                        raw_vs, _, _, _ = pack_tensor(ast.v_scales, Dtype.FP16)
                        writer.add_tensor(f"snapshot.layers.{l}.attn.k_cache", raw_k, tuple(ast.k_cache.shape), Dtype.INT8, section="snapshot")
                        writer.add_tensor(f"snapshot.layers.{l}.attn.v_cache", raw_v, tuple(ast.v_cache.shape), Dtype.INT8, section="snapshot")
                        writer.add_tensor(f"snapshot.layers.{l}.attn.k_scales", raw_ks, tuple(ast.k_scales.shape), Dtype.FP16, section="snapshot")
                        writer.add_tensor(f"snapshot.layers.{l}.attn.v_scales", raw_vs, tuple(ast.v_scales.shape), Dtype.FP16, section="snapshot")
                    else:
                        raw_k, _, _, _ = pack_tensor(ast.k_cache, Dtype.FP32)
                        raw_v, _, _, _ = pack_tensor(ast.v_cache, Dtype.FP32)
                        writer.add_tensor(f"snapshot.layers.{l}.attn.k_cache", raw_k, tuple(ast.k_cache.shape), Dtype.FP32, section="snapshot")
                        writer.add_tensor(f"snapshot.layers.{l}.attn.v_cache", raw_v, tuple(ast.v_cache.shape), Dtype.FP32, section="snapshot")
        header = writer.write(out_path)

    return {
        "path": str(out_path),
        "total_file_bytes": header.total_file_bytes,
        "num_tensors": header.num_tensors,
        "profile": profile,
        "manifest": manifest,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exportador HF + LoRA -> .bacodi para codi-engine")
    parser.add_argument("--base", required=True, help="Modelo base HuggingFace (p.ej. Qwen/Qwen3.5-4B)")
    parser.add_argument("--lora", default=None, help="Directorio del adaptador LoRA (opcional)")
    parser.add_argument("--perfil", default="w4_smart_mix", choices=sorted(PROFILES.keys()))
    parser.add_argument("--codi-k", type=int, default=4)
    parser.add_argument("--prefijo-txt", default=None, help="Archivo de texto del prefijo para generar snapshot")
    parser.add_argument("--vocab-ids-npy", default=None, help="Archivo .npy con IDs de vocabulario activo podado")
    parser.add_argument("--sin-rotacion", action="store_true")
    parser.add_argument("--device", default="cuda:1", help="Dispositivo para cargar/rotar el modelo")
    parser.add_argument("--out", required=True, help="Ruta de salida .bacodi")
    args = parser.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[exporter] Cargando modelo base {args.base} en {args.device}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, device_map=args.device)

    if args.lora:
        from peft import PeftModel

        print(f"[exporter] Fusionando adaptador LoRA {args.lora}...", flush=True)
        model = PeftModel.from_pretrained(model, args.lora)
        model = model.merge_and_unload()

    active_vocab = None
    if args.vocab_ids_npy:
        active_vocab = np.load(args.vocab_ids_npy)

    prefix_ids = None
    if args.prefijo_txt:
        txt = Path(args.prefijo_txt).read_text(encoding="utf-8")
        prefix_ids = tok.encode(txt, add_special_tokens=False)

    res = export_model_to_bacodi(
        model,
        out_path=args.out,
        profile=args.perfil,
        codi_k=args.codi_k,
        rotate_hadamard=not args.sin_rotacion,
        active_vocab_ids=active_vocab,
        prefix_token_ids=prefix_ids,
        inplace=True,
    )
    print(f"[exporter] Listo: {res['path']} ({res['total_file_bytes'] / (1024**2):.2f} MB, {res['num_tensors']} tensores)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

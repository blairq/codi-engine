#!/usr/bin/env python3
"""Exporta Qwen/Qwen3.5-4B + adaptador LoRA v10-codi-es a .bacodi (w4_lm8_g32) con progreso lineal @@TP."""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from codi_dev.exporter import export_model_to_bacodi
from codi_dev.hadamard import apply_hadamard_blocks, hadamard_pow2, rotate_qwen35_model


def tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def extract_prefix_and_vocab(corpus_path: Path, tok, vocab_max: int = 32768) -> tuple[str, list[int], list[int], list[dict]]:
    # Cargar filas de validación para calibración y prefijo común
    rows = []
    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))

    p0 = rows[0]["prompt"]
    marker = "<|im_end|>\n<|im_start|>user\n"
    idx = p0.find(marker)
    if idx < 0:
        raise RuntimeError("No se encontró delimitador de prefijo de sistema en el corpus")
    prefix_text = p0[: idx + len(marker)]
    prefix_ids = tok.encode(prefix_text, add_special_tokens=False)

    # Escanear TODOS los archivos del corpus español para blindar el vocabulario activo (32.768 tokens)
    corpus_dir = corpus_path.parent
    scan_files = [
        corpus_dir / "entrenar_codi.jsonl",
        corpus_dir / "validar_codi.jsonl",
        corpus_dir / "prueba.jsonl",
        corpus_dir / "charla-prueba.jsonl",
    ]
    counts: collections.Counter[int] = collections.Counter()
    for tid in prefix_ids:
        counts[tid] += 10000

    total_scanned = 0
    for sf in scan_files:
        if not sf.exists():
            continue
        with open(sf, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                total_scanned += 1
                p = r.get("prompt", "")
                if p.startswith(prefix_text):
                    p = p[len(prefix_text) :]
                if p:
                    for tid in tok.encode(p, add_special_tokens=False):
                        counts[tid] += 1
                comp = r.get("completion", "")
                if comp:
                    for tid in tok.encode(comp, add_special_tokens=False):
                        counts[tid] += 5
                frase = r.get("frase", "")
                if frase:
                    for tid in tok.encode(frase, add_special_tokens=False):
                        counts[tid] += 2

    must_have: set[int] = set(range(256))  # 256 byte-fallback garantizados
    for tid in prefix_ids:
        must_have.add(int(tid))
    for tid in tok.all_special_ids:
        if tid is not None and tid >= 0:
            must_have.add(int(tid))
    for special_txt in ("<tool_call>", "</tool_call>", "<function=", "</function>", "<parameter=", "</parameter>", "<|im_start|>", "<|im_end|>"):
        for tid in tok.encode(special_txt, add_special_tokens=False):
            must_have.add(int(tid))

    selected = list(sorted(must_have))
    seen = set(selected)
    # Incluir TODOS los tokens observados en todo el corpus español por frecuencia
    for tid, _ in counts.most_common():
        if len(selected) >= vocab_max:
            break
        if tid not in seen:
            selected.append(int(tid))
            seen.add(int(tid))
    # Rellenar hasta vocab_max (32.768) con tokens base ASCII/frecuentes
    nxt = 0
    while len(selected) < vocab_max:
        if nxt not in seen:
            selected.append(nxt)
            seen.add(nxt)
        nxt += 1
    selected.sort()
    print(f"[vocab] Escaneadas {total_scanned} filas del corpus es -> {len(counts)} tokens únicos, V_act={len(selected)}", flush=True)
    return prefix_text, prefix_ids, selected, rows


@torch.no_grad()
def calibrate_rotated_hessians(
    model: nn.Module,
    tok,
    rows: list[dict],
    prefix_text: str,
    n_calib: int = 12,
    device: str = "cuda:0",
) -> dict[str, torch.Tensor]:
    """Acumula H = X^T X en base rotada (H_down=512, H_o=256, H_out=128) sobre casos reales."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    h_down = hadamard_pow2(512, dtype=torch.bfloat16, device=device)
    h_o = hadamard_pow2(256, dtype=torch.bfloat16, device=device)
    h_out = hadamard_pow2(128, dtype=torch.bfloat16, device=device)

    hess: dict[str, torch.Tensor] = {}
    hooks = []

    # Solo necesitamos Hessianas de las proyecciones que pasan por GPTQ W4
    targets = (
        ".linear_attn.in_proj_qkv",
        ".linear_attn.out_proj",
        ".self_attn.q_proj",
        ".self_attn.o_proj",
        ".mlp.gate_proj",
        ".mlp.down_proj",
    )

    for name, mod in base.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if not name.endswith(targets):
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
            if _name in hess:
                hess[_name] += h_loc
            else:
                hess[_name] = h_loc

        hooks.append(mod.register_forward_pre_hook(_hook))

    # Elegir n_calib ejemplos variados (mezcla herramientas + charla)
    calib_rows = [r for r in rows if r.get("tipo") == "herramienta"][: max(1, n_calib - 3)]
    calib_rows += [r for r in rows if r.get("tipo") != "herramienta"][:3]
    calib_rows = calib_rows[:n_calib]

    tp(f'fase=calibrar tope=300 detalle="Calibrando Hessianas rotadas ({len(calib_rows)} casos)"')
    tp(f'hecho=0 total={len(calib_rows)} unidad=casos detalle="Iniciando calibración"')
    try:
        for i, r in enumerate(calib_rows, start=1):
            # Usar prefijo recortado + sufijo completo + respuesta para no exceder VRAM ni tiempo
            suffix_and_ans = r["prompt"][len(prefix_text) :] + r.get("completion", "")
            # En el primer caso incluir también el prefijo entero (recortado a 1536 tok) para cubrir tokens de herramientas
            if i == 1:
                ids = tok.encode(r["prompt"] + r.get("completion", ""), add_special_tokens=False)[:1536]
            else:
                ids = tok.encode(suffix_and_ans, add_special_tokens=False)[:512]
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            model(input_ids=inp, use_cache=False)
            tp(f'hecho={i} total={len(calib_rows)} unidad=casos detalle="Calibrado {i}/{len(calib_rows)} ({len(ids)} tok)"')
    finally:
        for h in hooks:
            h.remove()

    tp(f'resultado="ok calibrar: {len(hess)} Hessianas"')
    return hess


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--lora", default="/home/usuario/entrenamientos/fabrica/v10-codi-es/adaptador")
    parser.add_argument("--corpus", default="/home/usuario/entrenamientos/corpus/es/validar_codi.jsonl")
    parser.add_argument("--out", default="/home/usuario/entrenamientos/fabrica/v10-codi-es/v10-codi-es-w4lm8g32.bacodi")
    parser.add_argument("--perfil", default="w4_lm8_g32")
    parser.add_argument("--vocab-max", type=int, default=32768)
    parser.add_argument("--n-calib", type=int, default=12)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    tp("pasos=cargar_rotar,calibrar,cuantizar_escribir,snapshot")

    t_start = time.perf_counter()
    tp('fase=cargar_rotar tope=240 detalle="Cargando Qwen3.5-4B + LoRA v10-codi-es y rotando Hadamard"')
    tp('hecho=0 total=4 unidad=pasos detalle="Cargando tokenizer y extrayendo vocabulario/prefijo"')

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.lora)
    prefix_text, prefix_ids, active_vocab, rows = extract_prefix_and_vocab(Path(args.corpus), tok, vocab_max=args.vocab_max)
    tp(f'hecho=1 total=4 unidad=pasos detalle="Prefijo={len(prefix_ids)} tok, V_act={len(active_vocab)}"')

    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, device_map=args.device)
    tp('hecho=2 total=4 unidad=pasos detalle="Fusionando adaptador LoRA"')
    model = PeftModel.from_pretrained(model, args.lora)
    model = model.merge_and_unload()
    model.eval()
    tp('hecho=3 total=4 unidad=pasos detalle="Aplicando rotación Hadamard FP64"')

    # Rotar una sola vez antes de calibrar Hessianas (luego export_model_to_bacodi usará rotate_hadamard=False?
    # No: export_model_to_bacodi necesita rot_meta para escribir HadamardCodiSection! Así que rotamos aquí
    # con una copia temporal? No, mejor: calibramos sobre el modelo rotado y pasamos rotate_hadamard=False?
    # Mejor aún: calibremos Hessianas en el modelo ya rotado, y pasemos rot_meta directamente!)
    rot_meta = rotate_qwen35_model(model, had_down_block=512, had_o_block=256, had_out_block=128)
    tp('hecho=4 total=4 unidad=pasos detalle="Rotación Hadamard completa"')
    tp(f'resultado="ok cargar_rotar ({time.perf_counter()-t_start:.1f}s)"')

    hess = calibrate_rotated_hessians(model, tok, rows, prefix_text, n_calib=args.n_calib, device=args.device)

    tp('fase=cuantizar_escribir tope=600 detalle="Cuantizando GPTQ actorder (w4_lm8_g32) y escribiendo .bacodi"')
    tp('hecho=0 total=32 unidad=capas detalle="Iniciando cuantización de 32 capas"')

    # Usamos un pequeño wrapper interno para no volver a rotar el modelo ya rotado
    from codi_dev import exporter as exp_mod

    orig_rot = exp_mod.rotate_qwen35_model
    exp_mod.rotate_qwen35_model = lambda *a, **kw: rot_meta  # ya rotado en FP64!
    try:
        res = export_model_to_bacodi(
            model,
            out_path=args.out,
            profile=args.perfil,
            codi_k=4,
            rotate_hadamard=True,
            active_vocab_ids=active_vocab,
            hessians=hess,
            prefix_token_ids=None,  # snapshot lo calculamos en paso 4 con progreso @@TP
            actorder=True,
            inplace=True,
            progress_cb=lambda done, tot: tp(f'hecho={done} total={tot} unidad=capas detalle="Capa {done}/{tot} cuantizada"'),
        )
    finally:
        exp_mod.rotate_qwen35_model = orig_rot

    tp(f'resultado="ok cuantizar_escribir: {res["total_file_bytes"]/(1024**2):.1f} MB"')

    # Paso 4: calcular snapshot del prefijo en GPU y guardarlo en Sección 5 del .bacodi
    tp(f'fase=snapshot tope=300 detalle="Calculando snapshot híbrido del prefijo ({len(prefix_ids)} tok)"')
    tp(f'hecho=0 total={len(prefix_ids)} unidad=tokens detalle="Liberando modelo HF y cargando CodiOracle en {args.device}"')
    del model
    torch.cuda.empty_cache()

    from codi_dev.format_io import BacodiFile, BacodiWriter, Dtype, Flags
    from codi_dev.oracle import CodiOracle
    from codi_dev.quant import pack_tensor

    # Calcular estado del prefijo en chunks de 256 tokens en GPU para emitir progreso lineal @@TP
    with CodiOracle(args.out, mode="float_ref", device=args.device) as oracle:
        st = oracle.new_empty_state()
        chunk = 256
        for start in range(0, len(prefix_ids), chunk):
            end = min(start + chunk, len(prefix_ids))
            oracle.prefill(prefix_ids[start:end], st)
            tp(f'hecho={end} total={len(prefix_ids)} unidad=tokens detalle="Prefijo {end}/{len(prefix_ids)}"')

        # Re-escribir .bacodi añadiendo Sección 5 (snapshot) sin recomputar pesos!
        with BacodiFile(args.out, verify_sha256=False) as bf:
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

        tmp_out = Path(str(args.out) + ".tmp")
        hdr = writer.write(tmp_out)
        tmp_out.replace(args.out)

    # Guardar el prefijo exacto al lado para los scripts de prueba en vivo
    Path(str(args.out) + ".prefix.txt").write_text(prefix_text, encoding="utf-8")
    total_mb = hdr.total_file_bytes / (1024 * 1024)
    tp(f'resultado="ok snapshot: {total_mb:.1f} MB totales ({len(prefix_ids)} tok)"')
    print(f"\n[export_v10_es] COMPLETADO: {args.out} ({total_mb:.2f} MB, {time.perf_counter()-t_start:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

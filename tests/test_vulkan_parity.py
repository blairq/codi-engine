#!/usr/bin/env python3
"""Test de paridad Vulkan 1.2+ (RADV RAPHAEL iGPU) vs CodiOracle + benchmark real v10-codi-es."""
from __future__ import annotations

import argparse
import ctypes
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tests"))

from codi_dev.cuda_bridge import CudaCodiEngine
from codi_dev.exporter import export_model_to_bacodi
from codi_dev.format_io import BacodiFile, BacodiWriter, Dtype, Flags
from codi_dev.oracle import CodiOracle
from codi_dev.quant import pack_tensor
from test_hadamard_codi_oracle import MiniQwen35

DEFAULT_LIB = ROOT / "build-vulkan" / "libcodi_vulkan.so"
DEFAULT_REAL_W4 = Path("/home/usuario/entrenamientos/fabrica/v10-codi-es/v10-codi-es-w4lm8g32.bacodi")
DEFAULT_REAL_E8 = Path("/home/usuario/entrenamientos/fabrica/v10-codi-es/v10-codi-es-e8mlp.bacodi")


def get_vulkan_device_info(eng: CudaCodiEngine) -> tuple[str, int, bool, int, bool]:
    fn = eng._lib.codi_vulkan_get_device_info
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    fn.restype = ctypes.c_int
    name_buf = ctypes.create_string_buffer(256)
    sg = ctypes.c_uint32(0)
    fp16 = ctypes.c_uint32(0)
    dev_type = ctypes.c_uint32(0)
    coop = ctypes.c_uint32(0)
    rc = fn(
        eng._handle,
        name_buf,
        len(name_buf),
        ctypes.byref(sg),
        ctypes.byref(fp16),
        ctypes.byref(dev_type),
        ctypes.byref(coop),
    )
    if rc != 0:
        raise RuntimeError("codi_vulkan_get_device_info falló")
    return name_buf.value.decode("utf-8", errors="replace"), int(sg.value), bool(fp16.value), int(dev_type.value), bool(coop.value)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    if denom == 0.0:
        return 0.0
    return float(np.dot(af, bf) / denom)


def kl_div(logits_ref: np.ndarray, logits_got: np.ndarray) -> float:
    p_t = torch.from_numpy(logits_ref.astype(np.float32))
    q_t = torch.from_numpy(logits_got.astype(np.float32))
    log_p = F.log_softmax(p_t, dim=-1)
    log_q = F.log_softmax(q_t, dim=-1)
    return float((log_p.exp() * (log_p - log_q)).sum().item())


def verify_case(
    lib_path: Path,
    bacodi_path: Path,
    prompt_ids: list[int],
    label: str,
    device_index: int = -1,
    use_prefix_snapshot: bool = False,
    suffix_ids: list[int] | None = None,
    check_determinism: bool = True,
) -> dict:
    with CodiOracle(bacodi_path, mode="bit_exact", device="cpu") as oracle:
        if use_prefix_snapshot and suffix_ids is not None:
            st, _ = oracle.reset_to_prefix()
            h = oracle.prefill(suffix_ids, st)
            tok_ref, lg_ref_t = oracle.greedy_next_token(oracle.run_codi_loop(h[-1], st, k=oracle.codi_k))
            eval_ids = suffix_ids
        else:
            st = oracle.new_empty_state()
            h = oracle.prefill(prompt_ids, st)
            tok_ref, lg_ref_t = oracle.greedy_next_token(oracle.run_codi_loop(h[-1], st, k=oracle.codi_k))
            eval_ids = prompt_ids
        lg_ref = lg_ref_t.detach().cpu().numpy()

    with CudaCodiEngine(lib_path, bacodi_path, device_index=device_index) as vk_eng:
        dev_name, sg_size, fp16_ok, dev_type, coop_ok = get_vulkan_device_info(vk_eng)
        lg_vk = vk_eng.eval_logits(eval_ids, run_codi=True, use_prefix_snapshot=use_prefix_snapshot)

        # Also check greedy token via graph
        vk_eng.reset_session(restore_prefix=use_prefix_snapshot)
        vk_eng.prefill(eval_ids)
        tok_vk = vk_eng.run_codi_and_sample_graph(vk_eng.info.codi_k)

        det_ok = 0
        if check_determinism:
            first_seq = None
            for _ in range(10):
                vk_eng.reset_session(restore_prefix=use_prefix_snapshot)
                vk_eng.prefill(eval_ids)
                t0 = vk_eng.run_codi_and_sample_graph(vk_eng.info.codi_k)
                t1 = vk_eng.decode_step_graph(t0)
                t2 = vk_eng.decode_step_graph(t1)
                seq = (t0, t1, t2)
                if first_seq is None:
                    first_seq = seq
                if seq == first_seq:
                    det_ok += 1

        # Hibernate / wake test on first case
        if label == "fp16_ref":
            vk_eng.hibernate()
            assert vk_eng.is_hibernated(), "Expected hibernated=True"
            vk_eng.wake()
            assert not vk_eng.is_hibernated(), "Expected hibernated=False after wake"
            lg_wake = vk_eng.eval_logits(eval_ids, run_codi=True, use_prefix_snapshot=use_prefix_snapshot)
            assert np.allclose(lg_vk, lg_wake, atol=1e-5), "Wake logits diverged!"

    cos = cosine_sim(lg_ref, lg_vk)
    kl = kl_div(lg_ref, lg_vk)
    max_err = float(np.max(np.abs(lg_ref - lg_vk)))
    top1_ok = (int(np.argmax(lg_ref)) == int(np.argmax(lg_vk))) and (tok_vk == tok_ref)

    print(
        f"  [{label}] dev={dev_name} (wave={sg_size}, fp16={fp16_ok}, coop={coop_ok}, type={dev_type}) | "
        f"cos={cos:.6f} KL={kl:.2e} max_err={max_err:.2e} top1={tok_vk}=={tok_ref} ({'OK' if top1_ok else 'FAIL'}) "
        f"det={det_ok}/10",
        flush=True,
    )
    if "RAPHAEL" in dev_name.upper():
        assert sg_size == 32, f"Expected Wave32 on RDNA2 RAPHAEL, got wave={sg_size}"
    assert np.isfinite(lg_vk).all(), f"{label}: NaN/Inf in Vulkan logits!"
    assert cos >= 0.9998, f"{label}: cos={cos:.6f} < 0.9998"
    assert kl < 1e-3, f"{label}: KL={kl:.2e} >= 1e-3"
    assert top1_ok, f"{label}: top1 mismatch tok_vk={tok_vk} != tok_ref={tok_ref}"
    if check_determinism:
        assert det_ok == 10, f"{label}: determinism {det_ok}/10 != 10/10"

    return {
        "label": label,
        "device": dev_name,
        "subgroup_size": sg_size,
        "fp16": fp16_ok,
        "cos": cos,
        "kl": kl,
        "max_err": max_err,
        "top1_ok": top1_ok,
        "det": det_ok,
    }


def build_pruned_w8_embed_bacodi(src_path: Path, dst_path: Path) -> None:
    """Re-empaqueta un .bacodi existente reemplazando embed_tokens por [V_act, D] cuantizado en W8_SYM_PC."""
    with BacodiFile(src_path, verify_sha256=True) as bf:
        assert bf.vocab is not None
        act_to_orig = np.asarray(bf.vocab.act_to_orig, dtype=np.int64)
        e_emb = bf.get_entry("embed_tokens")
        raw_emb = bf.get_tensor_view("embed_tokens")
        if e_emb.dtype == Dtype.FP32:
            emb_np = np.frombuffer(raw_emb, dtype="<f4").reshape(e_emb.logical_shape()).copy()
        else:
            emb_np = np.frombuffer(raw_emb, dtype="<f2").astype(np.float32).reshape(e_emb.logical_shape()).copy()
        embed_pruned = torch.from_numpy(emb_np[act_to_orig])  # [V_act, D]
        raw_w8, sc_w8, sc_shape, gs = pack_tensor(embed_pruned, Dtype.W8_SYM_PC)

        writer = BacodiWriter(manifest=bf.manifest)
        writer.flags = bf.header.flags
        if bf.hadamard is not None:
            writer.set_hadamard(bf.hadamard)
        writer.set_vocab(bf.vocab, pruned=bool(bf.header.flags & int(Flags.PRUNED_LM_HEAD)))

        skip_names = {"embed_tokens", "embed_tokens.scales"}
        for e in bf.entries:
            if e.name in skip_names or e.name.endswith(".scales"):
                continue
            raw = bytes(bf.get_tensor_view(e.name))
            sc_raw = None
            sc_sh = None
            if e.scale_tensor_idx != 0xFFFFFFFFFFFFFFFF:
                se = bf.entries[e.scale_tensor_idx]
                sc_raw = bytes(bf.get_tensor_view(se.name))
                sc_sh = se.logical_shape()
            writer.add_tensor(
                name=e.name,
                raw_bytes=raw,
                shape=e.logical_shape(),
                dtype=e.dtype,
                group_size=e.group_size,
                scale_bytes=sc_raw,
                scale_shape=sc_sh,
            )

        writer.add_tensor(
            name="embed_tokens",
            raw_bytes=raw_w8,
            shape=tuple(embed_pruned.shape),
            dtype=Dtype.W8_SYM_PC,
            group_size=gs,
            scale_bytes=sc_w8,
            scale_shape=sc_shape,
        )
        writer.write(dst_path)


def verify_pruned_w8_embed(lib_path: Path, fp16_bacodi: Path, w4_bacodi: Path, active_ids: list[int], device_index: int) -> dict:
    """Verifica embed_tokens podado [V_act, D] en W8_SYM_PC + orig_to_act + fallback seguro OOB."""
    with BacodiFile(w4_bacodi, verify_sha256=True) as bf:
        e_emb = bf.get_entry("embed_tokens")
        already_pruned_w8 = (e_emb.dtype == Dtype.W8_SYM_PC) and (e_emb.logical_shape()[0] == len(active_ids))

    prompt = active_ids[:6]
    oob_tok = next(i for i in range(256) if i not in set(active_ids))

    if already_pruned_w8:
        with CodiOracle(w4_bacodi, mode="bit_exact", device="cpu") as oracle:
            st = oracle.new_empty_state()
            h = oracle.prefill(prompt, st)
            _, lg_ref_t = oracle.greedy_next_token(oracle.run_codi_loop(h[-1], st, k=oracle.codi_k))
            lg_ref = lg_ref_t.detach().cpu().numpy()
        with CudaCodiEngine(lib_path, w4_bacodi, device_index=device_index) as eng_w8:
            lg_w8 = eng_w8.eval_logits(prompt, run_codi=True, use_prefix_snapshot=False)
            lg_oob = eng_w8.eval_logits(prompt + [oob_tok], run_codi=True, use_prefix_snapshot=False)
            assert np.isfinite(lg_oob).all(), "OOB token produced NaN/Inf in pruned W8 embed_lookup!"
        cos = cosine_sim(lg_ref, lg_w8)
        kl = kl_div(lg_ref, lg_w8)
        print(
            f"  [embed_w8_pruned] native_exporter_w8=True shape=({len(active_ids)},320) "
            f"cos_vs_oracle={cos:.6f} KL={kl:.2e} oob_safe=OK",
            flush=True,
        )
        assert cos >= 0.9998, f"embed_w8_pruned cos={cos:.6f} < 0.9998"
        return {"label": "embed_w8_pruned", "cos": cos, "kl": kl}

    with tempfile.TemporaryDirectory() as tmp:
        w8_path = Path(tmp) / "mini_embed_w8_pruned.bacodi"
        build_pruned_w8_embed_bacodi(w4_bacodi, w8_path)
        with CudaCodiEngine(lib_path, w4_bacodi, device_index=device_index) as eng_ref, \
             CudaCodiEngine(lib_path, w8_path, device_index=device_index) as eng_w8:
            lg_ref = eng_ref.eval_logits(prompt, run_codi=True, use_prefix_snapshot=False)
            lg_w8 = eng_w8.eval_logits(prompt, run_codi=True, use_prefix_snapshot=False)
            lg_oob = eng_w8.eval_logits(prompt + [oob_tok], run_codi=True, use_prefix_snapshot=False)
            assert np.isfinite(lg_oob).all(), "OOB token produced NaN/Inf in pruned W8 embed_lookup!"
        cos = cosine_sim(lg_ref, lg_w8)
        kl = kl_div(lg_ref, lg_w8)
        print(f"  [embed_w8_pruned] cos_vs_ref={cos:.6f} KL={kl:.2e} oob_safe=OK", flush=True)
        assert cos >= 0.999, f"embed_w8_pruned cos={cos:.6f} < 0.999"
        return {"label": "embed_w8_pruned", "cos": cos, "kl": kl}


def run_real_model_benchmark(lib_path: Path, model_path: Path, device_index: int, decode_tokens: int = 8, tag: str = "") -> dict:
    t_open0 = time.perf_counter()
    with CudaCodiEngine(lib_path, model_path, device_index=device_index) as eng:
        t_open1 = time.perf_counter()
        dev_name, sg_size, fp16_ok, dev_type, coop_ok = get_vulkan_device_info(eng)
        info = eng.info
        lbl = tag or model_path.stem
        print(
            f"  [bench:{lbl}] Opened {model_path.name} on {dev_name} (wave={sg_size}, fp16={fp16_ok}, coop={coop_ok}) in "
            f"{(t_open1 - t_open0):.2f}s | weights={info.vram_weights_bytes / (1024**3):.2f} GiB, "
            f"state={info.vram_state_bytes / (1024**3):.2f} GiB, prefix={info.prefix_num_tokens}",
            flush=True,
        )

        # Reset to prefix snapshot if available, prefill 4 tokens, run CODI K=4, decode N tokens
        use_snap = bool(info.has_prefix_snapshot and info.prefix_num_tokens > 0)
        eng.reset_session(restore_prefix=use_snap)
        eng.prefill([151644, 872, 198, 3838])

        # Warmup CODI K=4
        tok0 = eng.run_codi_and_sample_graph(info.codi_k)
        # Timed CODI K=4
        eng.reset_session(restore_prefix=use_snap)
        eng.prefill([151644, 872, 198, 3838])
        t_c0 = time.perf_counter()
        tok = eng.run_codi_and_sample_graph(info.codi_k)
        t_c1 = time.perf_counter()
        codi_ms = (t_c1 - t_c0) * 1000.0

        # Warmup 1 decode step
        tok = eng.decode_step_graph(tok)

        # Timed decode loop
        gen_tokens = [tok]
        t_d0 = time.perf_counter()
        for step in range(decode_tokens):
            tok = eng.decode_step_graph(tok)
            gen_tokens.append(tok)
            print(
                f"@@TP hecho={step + 1} total={decode_tokens} unidad=tokens detalle=\"{lbl} wave={sg_size} tok={tok}\"",
                flush=True,
            )
        t_d1 = time.perf_counter()
        dec_s = t_d1 - t_d0
        tok_s = decode_tokens / dec_s if dec_s > 0 else 0.0
        ms_per_tok = (dec_s * 1000.0) / decode_tokens

        print(
            f"  [bench:{lbl}] open={(t_open1 - t_open0):.2f}s | CODI K={info.codi_k}: {codi_ms:.1f} ms | "
            f"Decode ({decode_tokens} toks): {tok_s:.2f} tok/s ({ms_per_tok:.1f} ms/tok) | "
            f"first_toks={gen_tokens[:6]}",
            flush=True,
        )
        return {
            "label": lbl,
            "device": dev_name,
            "subgroup_size": sg_size,
            "coop_mat": coop_ok,
            "open_s": t_open1 - t_open0,
            "codi_k4_ms": codi_ms,
            "decode_tok_s": tok_s,
            "decode_ms_per_tok": ms_per_tok,
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", type=Path, default=DEFAULT_LIB)
    ap.add_argument("--device", type=int, default=-1, help="-1 = auto integrated GPU (GPU0 RADV RAPHAEL)")
    ap.add_argument("--skip-real", action="store_true")
    ap.add_argument("--real-w4", type=Path, default=DEFAULT_REAL_W4)
    ap.add_argument("--real-e8", type=Path, default=DEFAULT_REAL_E8)
    ap.add_argument("--decode-tokens", type=int, default=8)
    args = ap.parse_args()

    print("@@TP pasos=export,parity,bench_w4,bench_e8", flush=True)
    print("@@TP fase=export tope=120 detalle=\"Exportando mini-Qwen3.5 (fp16_ref, w4_lm8_g32, w4_smart_mix, e8_mlp_w3_gdn)\"", flush=True)

    torch.manual_seed(20260924)
    model = MiniQwen35().eval()
    prefix = [1, 5, 9, 12, 20]
    suffix = [33, 44, 55]
    prompt = prefix + suffix

    logits_ref = model.forward_codi_ref(prompt, codi_k=4)
    top_tok = int(logits_ref.argmax().item())
    active_ids = sorted(set(list(range(63)) + [top_tok]))
    if len(active_ids) < 64:
        active_ids.append(63)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        p_fp16 = tmp_dir / "mini_fp16_ref.bacodi"
        p_w4g32 = tmp_dir / "mini_w4_lm8_g32.bacodi"
        p_w4mix = tmp_dir / "mini_w4_smart_mix.bacodi"
        p_e8mlp = tmp_dir / "mini_e8_mlp_w3_gdn.bacodi"

        export_model_to_bacodi(
            model, out_path=p_fp16, profile="fp16_ref", codi_k=4,
            rotate_hadamard=True, had_down_block=128, had_o_block=64, had_out_block=32,
        )
        print("@@TP hecho=1 total=4 unidad=modelos detalle=\"fp16_ref exportado\"", flush=True)

        export_model_to_bacodi(
            model, out_path=p_w4g32, profile="w4_lm8_g32", codi_k=4,
            rotate_hadamard=True, had_down_block=128, had_o_block=64, had_out_block=32,
            active_vocab_ids=active_ids, prefix_token_ids=prefix,
        )
        print("@@TP hecho=2 total=4 unidad=modelos detalle=\"w4_lm8_g32 exportado\"", flush=True)

        export_model_to_bacodi(
            model, out_path=p_w4mix, profile="w4_smart_mix", codi_k=4,
            rotate_hadamard=True, had_down_block=128, had_o_block=64, had_out_block=32,
            active_vocab_ids=active_ids, prefix_token_ids=prefix,
        )
        print("@@TP hecho=3 total=4 unidad=modelos detalle=\"w4_smart_mix exportado\"", flush=True)

        export_model_to_bacodi(
            model, out_path=p_e8mlp, profile="e8_mlp_w3_gdn", codi_k=4,
            rotate_hadamard=True, had_down_block=128, had_o_block=64, had_out_block=32,
            active_vocab_ids=active_ids, prefix_token_ids=prefix,
        )
        print("@@TP hecho=4 total=4 unidad=modelos detalle=\"e8_mlp_w3_gdn exportado\"", flush=True)

        print("@@TP fase=parity tope=180 detalle=\"Paridad Vulkan RADV Wave32 vs CodiOracle\"", flush=True)
        verify_case(args.lib, p_fp16, prompt, "fp16_ref", device_index=args.device)
        print("@@TP hecho=1 total=6 unidad=casos detalle=\"fp16_ref OK\"", flush=True)

        verify_case(args.lib, p_w4g32, prompt, "w4_lm8_g32", device_index=args.device)
        print("@@TP hecho=2 total=6 unidad=casos detalle=\"w4_lm8_g32 OK\"", flush=True)

        verify_case(
            args.lib, p_w4g32, prompt, "w4_lm8_g32_snap",
            device_index=args.device, use_prefix_snapshot=True, suffix_ids=suffix,
        )
        print("@@TP hecho=3 total=6 unidad=casos detalle=\"w4_lm8_g32_snap OK\"", flush=True)

        verify_case(args.lib, p_w4mix, prompt, "w4_smart_mix", device_index=args.device)
        print("@@TP hecho=4 total=6 unidad=casos detalle=\"w4_smart_mix OK\"", flush=True)

        verify_case(args.lib, p_e8mlp, prompt, "e8_mlp_w3_gdn", device_index=args.device)
        print("@@TP hecho=5 total=6 unidad=casos detalle=\"e8_mlp_w3_gdn OK\"", flush=True)

        verify_pruned_w8_embed(args.lib, p_fp16, p_w4g32, active_ids, device_index=args.device)
        print("@@TP hecho=6 total=6 unidad=casos detalle=\"embed_w8_pruned OK\"", flush=True)

    if not args.skip_real and args.real_w4.exists():
        print("@@TP fase=bench_w4 tope=180 detalle=\"Benchmark real v10-codi-es-w4lm8g32 en RADV RAPHAEL Wave32\"", flush=True)
        run_real_model_benchmark(args.lib, args.real_w4, device_index=args.device, decode_tokens=args.decode_tokens, tag="w4_lm8_g32")
    else:
        print("@@TP fase=bench_w4 tope=10 detalle=\"Benchmark w4 omitido\"", flush=True)
        print("@@TP hecho=1 total=1 unidad=items detalle=\"omitido\"", flush=True)

    if not args.skip_real and args.real_e8.exists():
        print("@@TP fase=bench_e8 tope=180 detalle=\"Benchmark real v10-codi-es-e8mlp en RADV RAPHAEL Wave32\"", flush=True)
        run_real_model_benchmark(args.lib, args.real_e8, device_index=args.device, decode_tokens=args.decode_tokens, tag="e8_mlp_w3_gdn")
    else:
        print("@@TP fase=bench_e8 tope=10 detalle=\"Benchmark e8 omitido\"", flush=True)
        print("@@TP hecho=1 total=1 unidad=items detalle=\"omitido\"", flush=True)

    print("@@TP resultado=\"ok paridad Vulkan RADV Wave32 + W4/E8 benchmarks completos\"", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Verification suite for Bloque 4C — Modular Readout Residual Adapter (READOUT_HEAD = 12).

Tests:
  1. Pure FP64 Hadamard rotation parity for LoraTargetId.READOUT_HEAD (unrotated PyTorch
     vs rotated Hadamard + FP16 Frobenius-balanced A_rot/B_rot).
  2. Backward compatibility: loading & executing an existing .toolpack (without READOUT_HEAD)
     on real CUDA runtime produces valid, finite logits with zero regressions.
  3. Exact CUDA <-> PyTorch FP64 parity on real base-k4-w4_lm8_g32.bacodi:
     - Synthesize a .toolpack containing ONLY a rank-32 READOUT_HEAD adapter (< 0.5 MiB).
     - Load on CodiRuntime(backend="cuda"), run CODI readout, single-token decode, and
       speculative verify_tokens paths.
     - Verify logit delta (logits_adapter - logits_base) matches exact PyTorch FP64 reference
       against the .bacodi's dequantized lm_head (cos > 0.999).
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_ROOT = REPO_ROOT / "python"
for _p in (str(REPO_ROOT), str(PY_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from codi_dev.format_io import BacodiFile, Dtype  # noqa: E402
from codi_dev.hadamard import apply_q_res, build_q_res, unpack_sign_bitmask  # noqa: E402
from codi_dev.quant import unpack_tensor  # noqa: E402
from codi_runtime.engine import CodiRuntime  # noqa: E402
from tools.train.toolpack_io import (  # noqa: E402
    LoraTargetId,
    ToolpackFile,
    ToolpackWriter,
    compute_base_fingerprint,
    rotate_lora_pair_fp64,
)

REAL_BACODI_PATH = Path(
    os.environ.get(
        "CODI_REAL_BACODI",
        "/home/usuario/entrenamientos/tooltree-es/v5_codi_k4/base/base-k4-w4_lm8_g32.bacodi",
    )
)
EXISTING_TP_DIR = Path(
    os.environ.get(
        "CODI_EXISTING_TOOLPACK_DIR",
        "/home/usuario/entrenamientos/tooltree-es/v5_codi_k4/exp_bloque3b_full",
    )
)


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def _unpack_lm_head_f32(bf: BacodiFile) -> np.ndarray:
    """Dequantize lm_head [V_act, D] directly from a .bacodi file into float32."""
    desc = bf.get_entry("lm_head")
    raw = bf.get_tensor_view("lm_head", verify_hash=False)
    scales_raw = bf.get_scale_view("lm_head", verify_hash=False)
    try:
        w = unpack_tensor(
            raw,
            scales_raw,
            desc.logical_shape(),
            Dtype(desc.dtype),
        )
        return w.detach().cpu().numpy().astype(np.float32)
    finally:
        raw.release()
        if scales_raw is not None:
            scales_raw.release()


def test_fp64_rotation_parity() -> dict[str, float]:
    """Verify exact Hadamard rotation math for READOUT_HEAD in FP64 -> FP16."""
    rng = np.random.default_rng(2026)
    d = 2560
    r = 32
    v = 512
    scale = 2.0
    lora_alpha = scale * r

    q_res, signs_t, h_outer_t = build_q_res(d, seed=20260924, dtype=torch.float64)
    signs_np = signs_t.numpy()
    h_outer_np = h_outer_t.numpy() if h_outer_t is not None else None

    h_pre = rng.standard_normal((4, d)).astype(np.float64)
    gamma = (1.0 + 0.15 * rng.standard_normal(d)).astype(np.float64)
    w_lm = (0.04 * rng.standard_normal((v, d))).astype(np.float64)
    a_w = (0.03 * rng.standard_normal((r, d))).astype(np.float64)
    b_w = (0.03 * rng.standard_normal((d, r))).astype(np.float64)

    # Unrotated PyTorch reference:
    #   u = rms_norm_unit(h_pre)
    #   u_out = u + scale * ((u @ A^T) @ B^T)
    #   logits_ref = (u_out * gamma) @ W_lm^T
    u = h_pre / np.sqrt(np.mean(h_pre * h_pre, axis=-1, keepdims=True) + 1e-6)
    u_out = u + scale * ((u @ a_w.T) @ b_w.T)
    logits_ref = (u_out * gamma[None, :]) @ w_lm.T
    logits_base_ref = (u * gamma[None, :]) @ w_lm.T
    delta_ref = logits_ref - logits_base_ref

    # Rotated runtime reference (matching .bacodi + .toolpack FP16):
    #   x_res_rot = h_pre @ Q_res
    #   x_norm_rot = rms_norm_unit(x_res_rot)  (d_norm_w == nullptr in rotated mode)
    #   x_norm_out = x_norm_rot + (x_norm_rot @ A_rot^T) @ B_rot^T
    #   W_lm_rot = (W_lm * gamma) @ Q_res
    #   logits_rot = x_norm_out @ W_lm_rot^T
    a_rot_fp16, b_rot_fp16 = rotate_lora_pair_fp64(
        LoraTargetId.READOUT_HEAD,
        a_w,
        b_w,
        lora_alpha=lora_alpha,
        rotate_hadamard=True,
        signs=signs_np,
        h_outer=h_outer_np,
        balance_fp16=True,
    )
    a_rot = a_rot_fp16.astype(np.float64)
    b_rot = b_rot_fp16.astype(np.float64)

    x_res_rot = apply_q_res(torch.from_numpy(h_pre), signs_t, h_outer_t, transpose=False).numpy()
    x_norm_rot = x_res_rot / np.sqrt(np.mean(x_res_rot * x_res_rot, axis=-1, keepdims=True) + 1e-6)
    x_norm_out = x_norm_rot + (x_norm_rot @ a_rot.T) @ b_rot.T
    w_lm_rot = apply_q_res(torch.from_numpy(w_lm * gamma[None, :]), signs_t, h_outer_t, transpose=False).numpy()
    logits_rot = x_norm_out @ w_lm_rot.T
    delta_rot = logits_rot - (x_norm_rot @ w_lm_rot.T)

    cos_full = _cosine(logits_ref, logits_rot)
    cos_delta = _cosine(delta_ref, delta_rot)
    rel_err = float(np.linalg.norm(delta_ref - delta_rot) / (np.linalg.norm(delta_ref) + 1e-12))

    assert cos_full > 0.9999, f"Full logits cosine too low: {cos_full:.6f}"
    assert cos_delta > 0.9999, f"Delta logits cosine too low: {cos_delta:.6f}"
    assert rel_err < 2e-3, f"Delta relative error too high: {rel_err:.6f}"
    return {"cos_full": cos_full, "cos_delta": cos_delta, "rel_err": rel_err}


def _find_existing_toolpack() -> Path | None:
    env_p = os.environ.get("CODI_EXISTING_TOOLPACK", "").strip()
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    if EXISTING_TP_DIR.is_dir():
        cands = sorted(EXISTING_TP_DIR.glob("*.toolpack"))
        if cands:
            return cands[0]
    return None


def test_cuda_backward_compat_and_parity() -> dict[str, float]:
    assert REAL_BACODI_PATH.is_file(), f"Real .bacodi not found: {REAL_BACODI_PATH}"

    with BacodiFile(str(REAL_BACODI_PATH), verify_sha256=False) as bf:
        manifest = bf.manifest
        d = int(manifest["hidden_size"])
        inter = int(manifest["intermediate_size"])
        num_layers = int(manifest["num_layers"])
        codi_k = int(manifest.get("codi_k", 4))
        rms_eps = float(manifest.get("rms_norm_eps", 1e-6))
        is_rotated = bf.hadamard is not None
        assert is_rotated, "Expected Hadamard-rotated .bacodi"
        hd = bf.hadamard
        signs_np = unpack_sign_bitmask(hd.sign_bitmask, d, dtype=torch.float64).numpy()
        h_outer_np = hd.h_outer_matrix.astype(np.float64) if hd.h_outer_matrix is not None and hd.h_outer_matrix.size > 0 else None
        sign_seed = int(hd.sign_seed)
        had_down_block = int(hd.had_down_block)
        had_o_block = int(hd.had_o_block)
        had_out_block = int(hd.had_out_block)
        w_lm_rot = _unpack_lm_head_f32(bf)
        act_to_orig = bf.vocab.act_to_orig.tolist() if bf.vocab is not None else list(range(w_lm_rot.shape[0]))
    base_fp = compute_base_fingerprint(REAL_BACODI_PATH)

    # Pick deterministic in-vocab prompt tokens
    prompt_ids = [int(act_to_orig[i]) for i in (10, 25, 42, 77, 128, 200)]

    rt = CodiRuntime(
        model_path=str(REAL_BACODI_PATH),
        tokenizer=os.environ.get("CODI_TOKENIZER", "Qwen/Qwen3.5-4B"),
        backend="cuda",
        max_slots=2,
    )
    try:
        # 2. Backward compatibility with existing .toolpack (no READOUT_HEAD)
        existing_tp = _find_existing_toolpack()
        if existing_tp is not None:
            info_old = rt.load_toolpack(existing_tp)
            rt.reset_slot(0, restore_prefix=False)
            rt.prefill_slot(0, prompt_ids)
            rt.step_codi_batch([0], num_steps=codi_k)
            rt.set_slot_toolpacks(0, [info_old.pack_id], [1.0])
            tok_old = rt.run_codi_batch([0], num_steps=1)[0]
            lg_old = np.asarray(rt.copy_last_logits(), dtype=np.float32)
            assert np.all(np.isfinite(lg_old)), "Existing .toolpack produced non-finite logits"
            assert tok_old >= 0
            rt.set_slot_toolpacks(0, [], [])
            rt.unload_toolpack(info_old.pack_id)
            print(f"[test_readout_adapter] Backward compat OK: {existing_tp.name} (tok={tok_old})", flush=True)

        # 3. Synthesize READOUT_HEAD-only .toolpack (rank=32, scale=2.0)
        rng = np.random.default_rng(1337)
        rank = 32
        scale = 2.0
        lora_alpha = scale * rank
        a_w = (0.04 * rng.standard_normal((rank, d))).astype(np.float64)
        b_w = (0.04 * rng.standard_normal((d, rank))).astype(np.float64)

        a_rot_fp16, b_rot_fp16 = rotate_lora_pair_fp64(
            LoraTargetId.READOUT_HEAD,
            a_w,
            b_w,
            lora_alpha=lora_alpha,
            rotate_hadamard=True,
            signs=signs_np,
            h_outer=h_outer_np,
            balance_fp16=True,
        )

        with tempfile.TemporaryDirectory(prefix="codi_readout_test_") as tmpd:
            tp_path = Path(tmpd) / "readout_only_r32.toolpack"
            writer = ToolpackWriter(
                hidden_size=d,
                intermediate_size=inter,
                num_layers=num_layers,
                lora_alpha=lora_alpha,
                hadamard_rotated=True,
                sign_seed=sign_seed,
                had_down_block=had_down_block,
                had_o_block=had_o_block,
                had_out_block=had_out_block,
                base_fingerprint_sha256=base_fp,
                metadata={"branch_name": "readout_test", "readout_rank": rank},
            )
            proto = rng.standard_normal(d).astype(np.float32)
            proto /= float(np.linalg.norm(proto) + 1e-8)
            writer.set_router("readout_test", proto, tree_depth=1)
            writer.add_lora_pair(num_layers - 1, LoraTargetId.READOUT_HEAD, a_rot_fp16, b_rot_fp16)
            hdr = writer.write(tp_path)

            tp_bytes = tp_path.stat().st_size
            tp_mib = tp_bytes / (1024.0 * 1024.0)
            assert tp_mib < 0.5, f"READOUT_HEAD-only .toolpack too large: {tp_mib:.3f} MiB"
            assert hdr.num_lora_entries == 1

            # Verify binary roundtrip via ToolpackFile
            with ToolpackFile(tp_path, verify_sha256=True) as tf:
                assert len(tf.lora_entries) == 1
                assert tf.lora_entries[0].target_id == int(LoraTargetId.READOUT_HEAD)
                assert tf.lora_entries[0].layer_idx == num_layers - 1
                assert tf.lora_entries[0].rank == rank

            # Load into CUDA runtime
            info_ro = rt.load_toolpack(tp_path)

            # Base readout (no adapter active)
            rt.set_slot_toolpacks(0, [], [])
            rt.reset_slot(0, restore_prefix=False)
            rt.prefill_slot(0, prompt_ids)
            tok_base = rt.run_codi_batch([0], num_steps=codi_k)[0]
            logits_base = np.asarray(rt.copy_last_logits(), dtype=np.float32).copy()
            x_res_rot = np.asarray(rt.copy_slot_x_res(0), dtype=np.float32).copy()

            # Adapter readout on the EXACT SAME prompt + CODI state:
            # Since READOUT_HEAD only runs right before lm_head (not in layers 0..L-1),
            # activating READOUT_HEAD after reset_slot leaves x_res identical and applies
            # READOUT_HEAD strictly to x_norm right before lm_head!
            rt.reset_slot(0, restore_prefix=False)
            rt.prefill_slot(0, prompt_ids)
            rt.set_slot_toolpacks(0, [info_ro.pack_id], [1.0])
            tok_ro = rt.run_codi_batch([0], num_steps=codi_k)[0]
            logits_ro = np.asarray(rt.copy_last_logits(), dtype=np.float32).copy()
            x_res_rot_ro = np.asarray(rt.copy_slot_x_res(0), dtype=np.float32).copy()

            x_res_diff = float(np.max(np.abs(x_res_rot - x_res_rot_ro)))
            assert x_res_diff < 1e-5, f"READOUT_HEAD mutated backbone x_res! max_diff={x_res_diff}"

            delta_cuda = logits_ro - logits_base
            assert float(np.linalg.norm(delta_cuda)) > 1e-2, "READOUT_HEAD produced zero logit delta!"

            # Exact PyTorch FP64 mathematical reference on the exact x_res_rot:
            #   u_rot = rms_norm_unit(x_res_rot)
            #   u_unrot = u_rot @ Q_res^T
            #   delta_unrot = scale * ((u_unrot @ A^T) @ B^T)
            #   delta_rot = delta_unrot @ Q_res
            #   delta_logits_ref = delta_rot @ W_lm_rot^T
            xr64 = x_res_rot.astype(np.float64)
            u_rot = xr64 / np.sqrt(np.mean(xr64 * xr64) + rms_eps)
            signs_t = torch.from_numpy(signs_np)
            h_outer_t = torch.from_numpy(h_outer_np) if h_outer_np is not None else None
            u_unrot = apply_q_res(torch.from_numpy(u_rot), signs_t, h_outer_t, transpose=True).numpy()
            delta_unrot = scale * ((u_unrot @ a_w.T) @ b_w.T)
            delta_rot = apply_q_res(torch.from_numpy(delta_unrot), signs_t, h_outer_t, transpose=False).numpy()
            delta_ref = (delta_rot @ w_lm_rot.astype(np.float64).T).astype(np.float64)

            cos_cuda = _cosine(delta_cuda, delta_ref)
            rel_err_cuda = float(np.linalg.norm(delta_cuda - delta_ref) / (np.linalg.norm(delta_ref) + 1e-12))

            assert cos_cuda > 0.999, f"CUDA <-> PyTorch parity cosine too low: {cos_cuda:.6f}"
            assert rel_err_cuda < 2e-2, f"CUDA <-> PyTorch relative error too high: {rel_err_cuda:.6f}"

            # Also verify single-token decode_batch & speculative verify_tokens paths run cleanly
            tok_dec = rt.decode_batch([0], [tok_ro])[0]
            assert tok_dec >= 0
            acc_toks = rt.verify_tokens([tok_dec, int(act_to_orig[15]), int(act_to_orig[20])])
            assert len(acc_toks) >= 1

            rt.set_slot_toolpacks(0, [], [])
            rt.unload_toolpack(info_ro.pack_id)

            return {
                "tp_kb": tp_bytes / 1024.0,
                "tp_mib": tp_mib,
                "cos_cuda": cos_cuda,
                "rel_err_cuda": rel_err_cuda,
                "x_res_diff": x_res_diff,
                "tok_base": float(tok_base),
                "tok_ro": float(tok_ro),
            }
    finally:
        rt.close()


def main() -> int:
    _tp("pasos=fp64_parity,cuda_parity")

    _tp('fase=fp64_parity detalle="Verifying FP64 Hadamard rotation parity for READOUT_HEAD"')
    _tp('hecho=0 total=2 unidad=casos detalle="Running FP64 rotation parity"')
    m_fp64 = test_fp64_rotation_parity()
    _tp(
        f'hecho=1 total=2 unidad=casos detalle="FP64 parity cos={m_fp64["cos_delta"]:.6f} rel_err={m_fp64["rel_err"]:.2e}"'
    )
    print(
        f"[test_readout_adapter] FP64 parity OK: cos_full={m_fp64['cos_full']:.6f} "
        f"cos_delta={m_fp64['cos_delta']:.6f} rel_err={m_fp64['rel_err']:.2e}",
        flush=True,
    )

    _tp('fase=cuda_parity detalle="Verifying backward compat + real CUDA <-> PyTorch parity"')
    m_cuda = test_cuda_backward_compat_and_parity()
    _tp(
        f'hecho=2 total=2 unidad=casos detalle="CUDA parity cos={m_cuda["cos_cuda"]:.6f} size={m_cuda["tp_kb"]:.1f}KB"'
    )
    print(
        f"[test_readout_adapter] CUDA parity OK: size={m_cuda['tp_kb']:.1f} KB ({m_cuda['tp_mib']:.3f} MiB), "
        f"cos={m_cuda['cos_cuda']:.6f}, rel_err={m_cuda['rel_err_cuda']:.2e}, x_res_diff={m_cuda['x_res_diff']:.1e}",
        flush=True,
    )
    _tp(
        f'resultado="ok readout_adapter: size={m_cuda["tp_kb"]:.1f}KB cos={m_cuda["cos_cuda"]:.6f} rel_err={m_cuda["rel_err_cuda"]:.2e}"'
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

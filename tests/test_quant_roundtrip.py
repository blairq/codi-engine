"""Tests de round-trip empaquetado/desempaquetado, GPTQ+actorder y KV INT8 H256."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from codi_dev.format_io import Dtype
from codi_dev.hadamard import hadamard_pow2
from codi_dev.quant import (
    dequant_kv_int8_hadamard,
    gptq_e8_quantize,
    gptq_quantize,
    pack_tensor,
    quant_kv_int8_hadamard,
    unpack_tensor,
)


class TestQuantRoundtrip(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(20260924)

    def _assert_bit_exact_roundtrip(self, dtype: Dtype, shape: tuple[int, int] = (64, 256)) -> None:
        w = torch.randn(shape, dtype=torch.float32) * 0.15
        raw, sc_raw, sc_shape, group_size = pack_tensor(w, dtype, H=None, actorder=False)
        w_unpacked = unpack_tensor(raw, sc_raw, shape, dtype)
        self.assertEqual(tuple(w_unpacked.shape), shape)

        # Verificar que re-empaquetar w_unpacked produce exactamente los mismos bytes o valores idénticos
        if dtype == Dtype.W16_FP16:
            self.assertLess((w_unpacked - w.half().float()).abs().max().item(), 1e-6)
        elif dtype == Dtype.W8_SYM_PC:
            _, _, w_ref = gptq_quantize(w, None, bits=8)
            self.assertEqual((w_unpacked - w_ref).abs().max().item(), 0.0)
            self.assertLess((w_unpacked - w).abs().max().item(), 0.01)
        elif dtype == Dtype.W4_SYM_G64:
            self.assertEqual(group_size, 64)
            _, _, w_ref = gptq_quantize(w, None, bits=4, group_size=64, lloyd=False)
            self.assertEqual((w_unpacked - w_ref).abs().max().item(), 0.0)
        elif dtype == Dtype.W4_SYM_G32:
            self.assertEqual(group_size, 32)
            _, _, w_ref = gptq_quantize(w, None, bits=4, group_size=32, lloyd=False)
            self.assertEqual((w_unpacked - w_ref).abs().max().item(), 0.0)
        elif dtype == Dtype.W2_LLOYD_G64:
            self.assertEqual(group_size, 64)
            _, _, w_ref = gptq_quantize(w, None, bits=2, group_size=64, lloyd=True)
            self.assertEqual((w_unpacked - w_ref).abs().max().item(), 0.0)
        elif dtype == Dtype.W3_LLOYD_G64:
            self.assertEqual(group_size, 64)
            _, _, w_ref = gptq_quantize(w, None, bits=3, group_size=64, lloyd=True)
            self.assertEqual((w_unpacked - w_ref).abs().max().item(), 0.0)

    def test_w4_sym_g64_roundtrip(self) -> None:
        self._assert_bit_exact_roundtrip(Dtype.W4_SYM_G64)

    def test_w4_sym_g32_roundtrip(self) -> None:
        self._assert_bit_exact_roundtrip(Dtype.W4_SYM_G32)

    def test_w8_sym_pc_roundtrip(self) -> None:
        self._assert_bit_exact_roundtrip(Dtype.W8_SYM_PC)

    def test_w16_fp16_roundtrip(self) -> None:
        self._assert_bit_exact_roundtrip(Dtype.W16_FP16)

    def test_w2_and_w3_lloyd_g64_roundtrip(self) -> None:
        self._assert_bit_exact_roundtrip(Dtype.W2_LLOYD_G64)
        self._assert_bit_exact_roundtrip(Dtype.W3_LLOYD_G64)

    def test_w2_e8_g64_roundtrip_and_block_gptq(self) -> None:
        shape = (64, 256)
        w = torch.randn(shape, dtype=torch.float32) * 0.15
        raw, sc_raw, _, group_size = pack_tensor(w, Dtype.W2_E8_G64, H=None)
        self.assertEqual(group_size, 64)
        self.assertEqual(len(raw), shape[0] * (shape[1] // 8) * 2)  # 2.0 bpw exactos
        w_unpacked = unpack_tensor(raw, sc_raw, shape, Dtype.W2_E8_G64)
        _, _, w_ref = gptq_e8_quantize(w, None, group_size=64)
        self.assertEqual((w_unpacked - w_ref).abs().max().item(), 0.0)

        # Block-GPTQ E8 con Hessiana correlacionada debe mejorar MSE sobre RTN
        u = torch.randn(512, shape[1])
        x = (u + 0.5 * u.roll(1, dims=-1)) * torch.linspace(0.3, 4.0, shape[1])
        H = x.T @ x
        raw_g, sc_g, _, _ = pack_tensor(w, Dtype.W2_E8_G64, H=H)
        w_gptq = unpack_tensor(raw_g, sc_g, shape, Dtype.W2_E8_G64)
        y_ref = x @ w.T
        err_rtn = (x @ w_unpacked.T - y_ref).pow(2).mean().item()
        err_gptq = (x @ w_gptq.T - y_ref).pow(2).mean().item()
        self.assertLess(err_gptq, err_rtn)

    def test_gptq_actorder_beats_rtn_on_correlated_hessian(self) -> None:
        # Activaciones con columnas de distinta varianza (outliers) -> GPTQ+actorder debe reducir MSE de salida
        out_f, in_f, n_samples = 64, 128, 512
        w = torch.randn(out_f, in_f) * 0.2
        col_scale = torch.linspace(0.2, 5.0, in_f)
        # Añadir correlación entre columnas
        u = torch.randn(n_samples, in_f)
        x = (u + 0.5 * u.roll(1, dims=-1)) * col_scale
        H = x.T @ x

        _, _, w_rtn = gptq_quantize(w, None, bits=4, group_size=64, lloyd=False)
        raw, sc_raw, _, _ = pack_tensor(w, Dtype.W4_SYM_G64, H=H, actorder=True)
        w_gptq = unpack_tensor(raw, sc_raw, (out_f, in_f), Dtype.W4_SYM_G64)

        y_ref = x @ w.T
        err_rtn = (x @ w_rtn.T - y_ref).pow(2).mean().item()
        err_gptq = (x @ w_gptq.T - y_ref).pow(2).mean().item()
        self.assertLess(err_gptq, err_rtn, f"GPTQ+actorder ({err_gptq:.6f}) no superó a RTN ({err_rtn:.6f})")

    def test_kv_int8_h256_roundtrip_and_dot_product(self) -> None:
        L, H_kv, D = 32, 4, 256
        h256 = hadamard_pow2(D, dtype=torch.float32)
        q = torch.randn(L, H_kv, D)
        k = torch.randn(L, H_kv, D)
        # Inyectar un outlier fuerte en k para probar que H256 lo suaviza
        k[:, :, 0] *= 15.0

        k_q8, k_sc = quant_kv_int8_hadamard(k, h256)
        self.assertEqual(k_q8.dtype, torch.int8)
        self.assertEqual(k_sc.dtype, torch.float16)

        k_rec = dequant_kv_int8_hadamard(k_q8, k_sc, h256, unrotate=True)
        rel_err = (k_rec - k).norm() / k.norm()
        self.assertLess(rel_err.item(), 0.02)

        # Producto punto en base rotada == producto punto en base des-rotada
        q_rot = torch.matmul(q, h256)
        k_rot = dequant_kv_int8_hadamard(k_q8, k_sc, h256, unrotate=False)
        dot_rot = (q_rot * k_rot).sum(dim=-1)
        dot_unrot = (q * k_rec).sum(dim=-1)
        self.assertLess((dot_rot - dot_unrot).abs().max().item(), 1e-3)


if __name__ == "__main__":
    unittest.main()

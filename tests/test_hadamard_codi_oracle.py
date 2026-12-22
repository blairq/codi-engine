"""Test de invariancia Hadamard + puente CODI K=4 en mini-modelo sintético Qwen3.5 (1 GDN + 1 Full-Attn)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from codi_dev.exporter import export_model_to_bacodi
from codi_dev.format_io import BacodiFile, Dtype, Flags
from codi_dev.hadamard import (
    DEFAULT_SIGN_SEED,
    build_q_res,
    codi_kronecker_bridge,
    hadamard_20,
    hadamard_pow2,
)
from codi_dev.oracle import CodiOracle, apply_partial_rope


# ---------------------------------------------------------------------------
# Mini-modelo sintético Qwen3.5 (1 capa GDN + 1 capa Full-Attn con output gate)
# ---------------------------------------------------------------------------

class Qwen3_5RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.unit_offset = True
        self.weight = nn.Parameter(torch.randn(dim) * 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rrms * (1.0 + self.weight.float())).to(x.dtype)


class MiniGDN(nn.Module):
    def __init__(self, cfg: SimpleNamespace):
        super().__init__()
        self.num_k_heads = cfg.linear_num_key_heads
        self.num_v_heads = cfg.linear_num_value_heads
        self.head_k_dim = cfg.linear_key_head_dim
        self.head_v_dim = cfg.linear_value_head_dim
        self.conv_kernel = cfg.linear_conv_kernel_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.val_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = 2 * self.key_dim + self.val_dim
        self.eps = cfg.rms_norm_eps

        self.in_proj_qkv = nn.Linear(cfg.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(cfg.hidden_size, self.val_dim, bias=False)
        self.in_proj_b = nn.Linear(cfg.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(cfg.hidden_size, self.num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, self.conv_kernel, groups=self.conv_dim, bias=False)
        self.A_log = nn.Parameter(torch.randn(self.num_v_heads) * 0.2 - 1.0)
        self.dt_bias = nn.Parameter(torch.randn(self.num_v_heads) * 0.1)
        self.norm = nn.Module()
        self.norm.weight = nn.Parameter(torch.ones(self.head_v_dim) + torch.randn(self.head_v_dim) * 0.05)
        self.out_proj = nn.Linear(self.val_dim, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, state: dict) -> torch.Tensor:
        L = x.shape[0]
        mixed = self.in_proj_qkv(x)
        z = self.in_proj_z(x).reshape(L, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(x)
        a = self.in_proj_a(x)

        x_c = mixed.transpose(0, 1)
        x_cat = torch.cat([state["conv"], x_c], dim=1)
        state["conv"] = x_cat[:, -(self.conv_kernel - 1) :].clone()
        conv_out = F.conv1d(x_cat.unsqueeze(0), self.conv1d.weight, groups=self.conv_dim).squeeze(0).transpose(0, 1)
        conv_out = F.silu(conv_out)

        q = conv_out[:, : self.key_dim].reshape(L, self.num_k_heads, self.head_k_dim)
        k = conv_out[:, self.key_dim : 2 * self.key_dim].reshape(L, self.num_k_heads, self.head_k_dim)
        v = conv_out[:, 2 * self.key_dim :].reshape(L, self.num_v_heads, self.head_v_dim)

        q = q / (q.pow(2).sum(dim=-1, keepdim=True) + 1e-6).sqrt()
        k = k / (k.pow(2).sum(dim=-1, keepdim=True) + 1e-6).sqrt()
        if self.num_v_heads > self.num_k_heads:
            rep = self.num_v_heads // self.num_k_heads
            q = q.repeat_interleave(rep, dim=1)
            k = k.repeat_interleave(rep, dim=1)
        q = q * (self.head_k_dim**-0.5)

        beta = torch.sigmoid(b)
        g = -torch.exp(self.A_log).unsqueeze(0) * F.softplus(a + self.dt_bias.unsqueeze(0))

        S = state["S"]
        outs = []
        for t in range(L):
            S = S * torch.exp(g[t]).unsqueeze(-1).unsqueeze(-1)
            kv_mem = (S * k[t].unsqueeze(-1)).sum(dim=1)
            delta = (v[t] - kv_mem) * beta[t].unsqueeze(-1)
            S = S + k[t].unsqueeze(-1) * delta.unsqueeze(1)
            outs.append((S * q[t].unsqueeze(-1)).sum(dim=1))
        state["S"] = S
        o = torch.stack(outs, dim=0)

        rrms = torch.rsqrt(o.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        o_gated = (o * rrms * self.norm.weight * F.silu(z)).reshape(L, self.val_dim)
        return self.out_proj(o_gated)


class MiniFullAttn(nn.Module):
    def __init__(self, cfg: SimpleNamespace):
        super().__init__()
        self.num_q_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.attn_output_gate = cfg.attn_output_gate
        self.rotary_dim = int(round(self.head_dim * cfg.partial_rotary_factor))
        self.rope_theta = cfg.rope_theta
        q_out = (2 if self.attn_output_gate else 1) * self.num_q_heads * self.head_dim
        kv_out = self.num_kv_heads * self.head_dim

        self.q_proj = nn.Linear(cfg.hidden_size, q_out, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, kv_out, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, kv_out, bias=False)
        self.q_norm = Qwen3_5RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.k_norm = Qwen3_5RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.o_proj = nn.Linear(self.num_q_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor, state: dict) -> torch.Tensor:
        L = x.shape[0]
        q_raw = self.q_proj(x)
        k = self.k_proj(x).reshape(L, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(L, self.num_kv_heads, self.head_dim)

        if self.attn_output_gate:
            qg = q_raw.reshape(L, self.num_q_heads, 2 * self.head_dim)
            q, gate = qg[..., : self.head_dim], qg[..., self.head_dim :]
        else:
            q, gate = q_raw.reshape(L, self.num_q_heads, self.head_dim), None

        q = apply_partial_rope(self.q_norm(q), positions, self.rotary_dim, self.rope_theta)
        k = apply_partial_rope(self.k_norm(k), positions, self.rotary_dim, self.rope_theta)

        if state["k"] is None:
            state["k"], state["v"] = k, v
        else:
            state["k"] = torch.cat([state["k"], k], dim=0)
            state["v"] = torch.cat([state["v"], v], dim=0)

        kf, vf = state["k"], state["v"]
        T = kf.shape[0]
        if self.num_q_heads > self.num_kv_heads:
            rep = self.num_q_heads // self.num_kv_heads
            kf = kf.repeat_interleave(rep, dim=1)
            vf = vf.repeat_interleave(rep, dim=1)

        scores = torch.matmul(q.transpose(0, 1), kf.permute(1, 2, 0)) * (self.head_dim**-0.5)
        q_pos = torch.arange(T - L, T).unsqueeze(1)
        k_pos = torch.arange(T).unsqueeze(0)
        scores = scores.masked_fill((k_pos > q_pos).unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out = torch.matmul(probs, vf.transpose(0, 1)).transpose(0, 1)
        if gate is not None:
            out = out * torch.sigmoid(gate)
        return self.o_proj(out.reshape(L, self.num_q_heads * self.head_dim))


class MiniMLP(nn.Module):
    def __init__(self, cfg: SimpleNamespace):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MiniLayer(nn.Module):
    def __init__(self, cfg: SimpleNamespace, layer_type: str):
        super().__init__()
        self.layer_type = layer_type
        self.input_layernorm = Qwen3_5RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = Qwen3_5RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        if layer_type == "linear_attention":
            self.linear_attn = MiniGDN(cfg)
            self.self_attn = None
        else:
            self.self_attn = MiniFullAttn(cfg)
            self.linear_attn = None
        self.mlp = MiniMLP(cfg)


class MiniQwen35(nn.Module):
    """Mini-modelo Qwen3.5 sintético con exactamente 2 capas (0=GDN, 1=Full-Attn) y D=160 (20*8)."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=320,  # 20 * 16 -> ejercita H_20 Paley (no simétrica) ⊗ H_16 y es múltiplo de 64!
            intermediate_size=256,  # múltiplo de 64 y 128
            num_layers=2,
            layer_types=["linear_attention", "full_attention"],
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,  # potencia de 2, divisible por 64
            attn_output_gate=True,
            partial_rotary_factor=0.25,
            rope_theta=10000000.0,
            rms_norm_eps=1e-6,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_conv_kernel_dim=4,
            vocab_size=256,
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(self.config.vocab_size, self.config.hidden_size)
        self.model.layers = nn.ModuleList([
            MiniLayer(self.config, "linear_attention"),
            MiniLayer(self.config, "full_attention"),
        ])
        self.model.norm = Qwen3_5RMSNorm(self.config.hidden_size, self.config.rms_norm_eps)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)

    @torch.no_grad()
    def forward_codi_ref(self, token_ids: list[int], codi_k: int = 4) -> torch.Tensor:
        """Forward de referencia sin rotar (prefill + K pasos CODI + logits finales)."""
        cfg = self.config
        conv_dim = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + cfg.linear_num_value_heads * cfg.linear_value_head_dim
        states = [
            {
                "conv": torch.zeros(conv_dim, cfg.linear_conv_kernel_dim - 1),
                "S": torch.zeros(cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
            },
            {"k": None, "v": None},
        ]
        cur_pos = 0

        def _run(embeds: torch.Tensor) -> torch.Tensor:
            nonlocal cur_pos
            x = embeds.float()
            L = x.shape[0]
            pos = torch.arange(cur_pos, cur_pos + L)
            for l, layer in enumerate(self.model.layers):
                xn = layer.input_layernorm(x)
                if layer.linear_attn is not None:
                    h = layer.linear_attn(xn, states[l])
                else:
                    h = layer.self_attn(xn, pos, states[l])
                x = x + h
                x = x + layer.mlp(layer.post_attention_layernorm(x))
            cur_pos += L
            return x

        h = _run(self.model.embed_tokens(torch.tensor(token_ids, dtype=torch.long)))
        h_last = h[-1:]
        for _ in range(codi_k):
            h_in = self.model.norm(h_last)
            h_last = _run(h_in)
        return self.lm_head(self.model.norm(h_last)).squeeze(0)


def _kl_div_logits(logits_p: torch.Tensor, logits_q: torch.Tensor) -> float:
    log_p = F.log_softmax(logits_p.float(), dim=-1)
    log_q = F.log_softmax(logits_q.float(), dim=-1)
    p = log_p.exp()
    return float((p * (log_p - log_q)).sum().item())


class TestHadamardCodiOracle(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(20260924)

    def test_q_res_2560_orthogonality_and_kronecker_bridge(self) -> None:
        """Verifica Q_res (2560 = 20*128) ortogonal y puente Kronecker CODI exacto contra denso."""
        q_res, signs, h20 = build_q_res(2560, seed=DEFAULT_SIGN_SEED, dtype=torch.float64)
        self.assertIsNotNone(h20)
        assert h20 is not None
        # Verificar ortogonalidad en muestra de filas/columnas
        eye_err = (h20 @ h20.T - torch.eye(20, dtype=torch.float64)).abs().max().item()
        self.assertLess(eye_err, 1e-12)

        x = torch.randn(2, 2560, dtype=torch.float32)
        gamma = torch.randn(2560, dtype=torch.float32) * 0.3 + 1.0
        # Puente denso de referencia: ((rrms(x) @ Q^T) * gamma) @ Q
        qf = q_res.float()
        x_norm = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        ref = ((x_norm @ qf.T) * gamma) @ qf
        got = codi_kronecker_bridge(x, signs.float(), gamma, h20.float(), rms_norm_eps=1e-6, apply_rrms=True)
        self.assertLess((ref - got).abs().max().item(), 1e-5)

    def test_hadamard_invariance_codi_k4_fp32(self) -> None:
        """Mini-Qwen3.5 (1 GDN + 1 Full-Attn) exportado rotado a .bacodi vs referencia sin rotar:
        max_abs_err < 1e-4 en FP32, KL < 1e-3."""
        model = MiniQwen35().eval()
        prompt = [1, 7, 13, 42, 99, 3, 18]
        logits_ref = model.forward_codi_ref(prompt, codi_k=4)

        with tempfile.TemporaryDirectory() as tmp:
            bacodi_path = Path(tmp) / "mini_fp32_rot.bacodi"
            export_model_to_bacodi(
                model,
                out_path=bacodi_path,
                profile="fp32_ref",
                codi_k=4,
                rotate_hadamard=True,
                had_down_block=128,
                had_o_block=64,
                had_out_block=32,
            )
            with CodiOracle(bacodi_path, mode="float_ref", device="cpu") as oracle:
                st = oracle.new_empty_state()
                h = oracle.prefill(prompt, st)
                h_anchor = oracle.run_codi_loop(h[-1], st, k=4)
                logits_rot = oracle.logits(h_anchor)

        max_abs_err = (logits_ref - logits_rot).abs().max().item()
        kl = _kl_div_logits(logits_ref, logits_rot)
        self.assertLess(max_abs_err, 1e-4, f"max_abs_err={max_abs_err} >= 1e-4")
        self.assertLess(kl, 1e-3, f"KL={kl} >= 1e-3")
        self.assertEqual(int(logits_ref.argmax()), int(logits_rot.argmax()))

    def test_smart_mix_pruned_lm_head_snapshot_and_bit_exact(self) -> None:
        """Verifica exportación w4_smart_mix + lm_head podado + snapshot de prefijo + CodiOracle bit_exact."""
        model = MiniQwen35().eval()
        prefix = [1, 5, 9, 12, 20]
        suffix = [33, 44, 55]
        # Subconjunto activo de 64 tokens incluyendo el argmax de referencia
        logits_ref = model.forward_codi_ref(prefix + suffix, codi_k=4)
        top_tok = int(logits_ref.argmax().item())
        active_ids = sorted(set(list(range(63)) + [top_tok]))
        if len(active_ids) < 64:
            active_ids.append(63)

        with tempfile.TemporaryDirectory() as tmp:
            bacodi_path = Path(tmp) / "mini_smart_mix.bacodi"
            export_model_to_bacodi(
                model,
                out_path=bacodi_path,
                profile="w4_smart_mix",
                codi_k=4,
                rotate_hadamard=True,
                had_down_block=128,
                had_o_block=64,
                had_out_block=32,
                active_vocab_ids=active_ids,
                prefix_token_ids=prefix,
            )

            # Verificar dtypes quirúrgicos en el directorio del .bacodi
            with BacodiFile(bacodi_path, verify_sha256=True) as bf:
                self.assertTrue(bool(bf.header.flags & Flags.HADAMARD_ROTATED))
                self.assertTrue(bool(bf.header.flags & Flags.HAS_CODI_BRIDGE))
                self.assertTrue(bool(bf.header.flags & Flags.PRUNED_LM_HEAD))
                self.assertTrue(bool(bf.header.flags & Flags.HAS_PREFIX_SNAP))
                self.assertEqual(bf.get_entry("layers.0.gdn.w_ab").dtype, Dtype.W16_FP16)
                self.assertEqual(bf.get_entry("layers.1.attn.w_qkvg").dtype, Dtype.W8_SYM_PC)
                self.assertEqual(bf.get_entry("lm_head").dtype, Dtype.W8_SYM_PC)
                self.assertEqual(bf.get_entry("lm_head").logical_shape()[0], len(active_ids))

            # Verificar que snapshot + suffix == fresh(prefix + suffix) en float_ref
            with CodiOracle(bacodi_path, mode="float_ref", device="cpu") as oracle:
                st_full = oracle.new_empty_state()
                h_full = oracle.prefill(prefix + suffix, st_full)
                lg_full = oracle.logits(oracle.run_codi_loop(h_full[-1], st_full, k=4))

                st_snap, pref_loaded = oracle.reset_to_prefix()
                self.assertEqual(pref_loaded, prefix)
                h_snap = oracle.prefill(suffix, st_snap)
                lg_snap = oracle.logits(oracle.run_codi_loop(h_snap[-1], st_snap, k=4))

                self.assertLess((lg_full - lg_snap).abs().max().item(), 1e-5)

            # Verificar modo bit_exact ejecutable sin NaNs y con remapeo de vocabulario activo
            with CodiOracle(bacodi_path, mode="bit_exact", device="cpu") as oracle_be:
                st_be, _ = oracle_be.reset_to_prefix()
                h_be = oracle_be.prefill(suffix, st_be)
                tok_id, lg_be = oracle_be.greedy_next_token(oracle_be.run_codi_loop(h_be[-1], st_be, k=4))
                self.assertTrue(torch.isfinite(lg_be).all().item())
                self.assertIn(tok_id, active_ids)


if __name__ == "__main__":
    unittest.main()

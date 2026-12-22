"""Oráculo de referencia CodiOracle (modos float_ref y bit_exact) sobre archivos .bacodi."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F

from .format_io import BacodiFile, Dtype, Flags
from .hadamard import (
    apply_hadamard_blocks,
    codi_kronecker_bridge,
    hadamard_pow2,
    rms_norm_unit,
    unpack_sign_bitmask,
)
from .quant import dequant_kv_int8_hadamard, quant_kv_int8_hadamard, unpack_tensor


# ---------------------------------------------------------------------------
# Primitivas deterministas para modo bit_exact (fronteras pactadas con PTX)
# ---------------------------------------------------------------------------

def exp_det_f32(x: torch.Tensor) -> torch.Tensor:
    """Exponencial determinista IEEE-754 FP32 (rango reducido base-2 + polinomio grado 5)."""
    xf = x.float().clamp(-88.0, 88.0)
    inv_ln2 = 1.4426950408889634
    ln2 = 0.6931471805599453
    n = torch.round(xf * inv_ln2)
    r = xf - n * ln2
    # Polinomio minimax / Taylor grado 5 en [-ln2/2, ln2/2] (error < 1e-6)
    p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0)))))
    return torch.ldexp(p, n.to(torch.int32))


def rec_det_f32(x: torch.Tensor) -> torch.Tensor:
    return 1.0 / x.float()


def sigmoid_det_f32(x: torch.Tensor) -> torch.Tensor:
    return rec_det_f32(1.0 + exp_det_f32(-x.float()))


def silu_det_f32(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return xf * sigmoid_det_f32(xf)


def softplus_det_f32(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return torch.where(xf > 20.0, xf, torch.log1p(exp_det_f32(xf.clamp(max=20.0))))


def quant_act_per_token_i8(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=2.0**-14)
    sc = (amax / 127.0).half().float().clamp(min=2.0**-14)
    return torch.round(xf / sc).clamp(-127.0, 127.0) * sc


def apply_partial_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    rotary_dim: int,
    rope_theta: float,
) -> torch.Tensor:
    """Aplica RoPE estándar (estilo NeoX / Qwen3.5) a las primeras rotary_dim dimensiones de x [L, H, D]."""
    if rotary_dim <= 0:
        return x
    xf = x.float()
    x_rot = xf[..., :rotary_dim]
    x_pass = xf[..., rotary_dim:]

    half = rotary_dim // 2
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, rotary_dim, 2, device=x.device, dtype=torch.float32) / rotary_dim))
    freqs = torch.outer(positions.float(), inv_freq)  # [L, half]
    cos = torch.cos(freqs).unsqueeze(1)  # [L, 1, half]
    sin = torch.sin(freqs).unsqueeze(1)  # [L, 1, half]

    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    out_rot = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return torch.cat([out_rot, x_pass], dim=-1).to(x.dtype)


@dataclass
class GdnLayerState:
    conv_state: torch.Tensor  # [conv_dim, conv_kernel - 1] float32
    recurrent_state: torch.Tensor  # [num_v_heads, head_k_dim, head_v_dim] float32


@dataclass
class AttnLayerState:
    # En modo kv_int8: k_cache/v_cache son int8 [L, num_kv_heads, head_dim] en base H_{head_dim}, con escalas fp16
    # En modo kv_fp32: k_cache/v_cache son float32 [L, num_kv_heads, head_dim] sin rotar
    k_cache: torch.Tensor | None = None
    k_scales: torch.Tensor | None = None
    v_cache: torch.Tensor | None = None
    v_scales: torch.Tensor | None = None


@dataclass
class SessionState:
    cur_pos: int = 0
    gdn_states: dict[int, GdnLayerState] = field(default_factory=dict)
    attn_states: dict[int, AttnLayerState] = field(default_factory=dict)

    def clone(self) -> "SessionState":
        gdn = {
            k: GdnLayerState(v.conv_state.clone(), v.recurrent_state.clone())
            for k, v in self.gdn_states.items()
        }
        attn = {
            k: AttnLayerState(
                None if v.k_cache is None else v.k_cache.clone(),
                None if v.k_scales is None else v.k_scales.clone(),
                None if v.v_cache is None else v.v_cache.clone(),
                None if v.v_scales is None else v.v_scales.clone(),
            )
            for k, v in self.attn_states.items()
        }
        return SessionState(cur_pos=self.cur_pos, gdn_states=gdn, attn_states=attn)


class CodiOracle:
    """Oráculo ejecutable en Python (float_ref o bit_exact) leyendo directamente un .bacodi."""

    def __init__(
        self,
        bacodi_path: str | Path,
        mode: Literal["float_ref", "bit_exact"] = "float_ref",
        device: str | torch.device = "cpu",
        kv_int8: bool | None = None,
    ):
        self.path = Path(bacodi_path)
        self.mode = mode
        self.device = torch.device(device)
        self._file = BacodiFile(self.path, verify_sha256=True)
        self.manifest = self._file.manifest
        self.flags = Flags(self._file.header.flags)
        self.hadamard = self._file.hadamard
        self.vocab = self._file.vocab

        # Parámetros geométricos
        self.hidden_size = int(self.manifest["hidden_size"])
        self.intermediate_size = int(self.manifest["intermediate_size"])
        self.num_layers = int(self.manifest["num_layers"])
        self.layer_types: list[str] = list(self.manifest["layer_types"])
        self.num_q_heads = int(self.manifest["num_attention_heads"])
        self.num_kv_heads = int(self.manifest["num_key_value_heads"])
        self.head_dim = int(self.manifest["head_dim"])
        self.attn_output_gate = bool(self.manifest.get("attn_output_gate", True))
        self.partial_rotary_factor = float(self.manifest.get("partial_rotary_factor", 0.25))
        self.rotary_dim = int(round(self.head_dim * self.partial_rotary_factor))
        self.rope_theta = float(self.manifest.get("rope_theta", 10000000.0))
        self.rms_norm_eps = float(self.manifest.get("rms_norm_eps", 1e-6))

        # GDN
        self.gdn_num_k_heads = int(self.manifest.get("linear_num_key_heads", 16))
        self.gdn_num_v_heads = int(self.manifest.get("linear_num_value_heads", 32))
        self.gdn_head_k_dim = int(self.manifest.get("linear_key_head_dim", 128))
        self.gdn_head_v_dim = int(self.manifest.get("linear_value_head_dim", 128))
        self.gdn_conv_kernel = int(self.manifest.get("linear_conv_kernel_dim", 4))
        self.codi_k = int(self.manifest.get("codi_k", 0))

        # KV INT8 por defecto según manifest o modo bit_exact
        if kv_int8 is None:
            self.kv_int8 = bool(self.manifest.get("kv_int8_hadamard", mode == "bit_exact"))
        else:
            self.kv_int8 = kv_int8

        # Matrices Hadamard cacheadas
        self.is_rotated = bool(self.flags & Flags.HADAMARD_ROTATED)
        self.had_down_block = self.hadamard.had_down_block if self.hadamard else 0
        self.had_o_block = self.hadamard.had_o_block if self.hadamard else 0
        self.had_out_block = self.hadamard.had_out_block if self.hadamard else 0

        self.h_down = (
            hadamard_pow2(self.had_down_block, dtype=torch.float32, device=self.device)
            if self.is_rotated and self.had_down_block > 0
            else None
        )
        self.h_o = (
            hadamard_pow2(self.had_o_block, dtype=torch.float32, device=self.device)
            if self.is_rotated and self.had_o_block > 0
            else None
        )
        self.h_out = (
            hadamard_pow2(self.had_out_block, dtype=torch.float32, device=self.device)
            if self.is_rotated and self.had_out_block > 0
            else None
        )
        self.h_kv = hadamard_pow2(self.head_dim, dtype=torch.float32, device=self.device)

        if self.hadamard is not None:
            self.signs = unpack_sign_bitmask(self.hadamard.sign_bitmask, self.hidden_size, dtype=torch.float32).to(self.device)
            self.h_outer = (
                torch.from_numpy(self.hadamard.h_outer_matrix).to(self.device)
                if self.hadamard.h_outer_dim > 0
                else None
            )
            self.gamma_final = torch.from_numpy(self.hadamard.gamma_final).to(self.device)
        else:
            self.signs = None
            self.h_outer = None
            self.gamma_final = None

        self._weights: dict[str, torch.Tensor] = {}
        self._load_all_weights()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "CodiOracle":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _load_tensor(self, name: str) -> torch.Tensor:
        e = self._file.get_entry(name)
        raw = self._file.get_tensor_view(name, verify_hash=True)
        sc = self._file.get_scale_view(name, verify_hash=True)
        t = unpack_tensor(raw, sc, e.logical_shape(), e.dtype)
        return t.to(self.device)

    def _load_all_weights(self) -> None:
        for e in self._file.entries:
            if e.name.startswith("snapshot."):
                continue
            if e.name.endswith(".scales"):
                continue
            self._weights[e.name] = self._load_tensor(e.name)

    def _silu(self, x: torch.Tensor) -> torch.Tensor:
        return silu_det_f32(x) if self.mode == "bit_exact" else F.silu(x)

    def _sigmoid(self, x: torch.Tensor) -> torch.Tensor:
        return sigmoid_det_f32(x) if self.mode == "bit_exact" else torch.sigmoid(x)

    def _softplus(self, x: torch.Tensor) -> torch.Tensor:
        return softplus_det_f32(x) if self.mode == "bit_exact" else F.softplus(x)

    def _exp(self, x: torch.Tensor) -> torch.Tensor:
        return exp_det_f32(x) if self.mode == "bit_exact" else torch.exp(x)

    def _linear(self, x: torch.Tensor, weight_name: str, bias_name: str | None = None) -> torch.Tensor:
        w = self._weights[weight_name].float()
        xf = x.float()
        if self.mode == "bit_exact":
            e = self._file.get_entry(weight_name)
            if e.dtype in (Dtype.W4_SYM_G64, Dtype.W4_SYM_G32, Dtype.W8_SYM_PC):
                xf = quant_act_per_token_i8(xf)
        out = F.linear(xf, w)
        if bias_name is not None and bias_name in self._weights:
            out = out + self._weights[bias_name].float()
        return out

    def new_empty_state(self) -> SessionState:
        st = SessionState(cur_pos=0)
        conv_dim = 2 * self.gdn_num_k_heads * self.gdn_head_k_dim + self.gdn_num_v_heads * self.gdn_head_v_dim
        for l, ltype in enumerate(self.layer_types):
            if ltype == "linear_attention":
                st.gdn_states[l] = GdnLayerState(
                    conv_state=torch.zeros((conv_dim, self.gdn_conv_kernel - 1), dtype=torch.float32, device=self.device),
                    recurrent_state=torch.zeros(
                        (self.gdn_num_v_heads, self.gdn_head_k_dim, self.gdn_head_v_dim),
                        dtype=torch.float32,
                        device=self.device,
                    ),
                )
            else:
                st.attn_states[l] = AttnLayerState()
        return st

    def reset_to_prefix(self) -> tuple[SessionState, list[int]]:
        """Restaura el estado desde la Sección 5 (snapshot) si existe; si no, estado vacío."""
        if not (self.flags & Flags.HAS_PREFIX_SNAP) or not self._file.has_tensor("snapshot.prefix_tokens"):
            return self.new_empty_state(), []

        pref_ids = self._load_tensor("snapshot.prefix_tokens").cpu().tolist()
        st = SessionState(cur_pos=len(pref_ids))
        for l, ltype in enumerate(self.layer_types):
            if ltype == "linear_attention":
                cs = self._load_tensor(f"snapshot.layers.{l}.gdn.conv_state").float()
                rs = self._load_tensor(f"snapshot.layers.{l}.gdn.recurrent_state").float()
                st.gdn_states[l] = GdnLayerState(conv_state=cs, recurrent_state=rs)
            else:
                k_name = f"snapshot.layers.{l}.attn.k_cache"
                v_name = f"snapshot.layers.{l}.attn.v_cache"
                kc = self._load_tensor(k_name)
                vc = self._load_tensor(v_name)
                ks = self._load_tensor(f"snapshot.layers.{l}.attn.k_scales").half() if self._file.has_tensor(f"snapshot.layers.{l}.attn.k_scales") else None
                vs = self._load_tensor(f"snapshot.layers.{l}.attn.v_scales").half() if self._file.has_tensor(f"snapshot.layers.{l}.attn.v_scales") else None
                st.attn_states[l] = AttnLayerState(k_cache=kc, k_scales=ks, v_cache=vc, v_scales=vs)
        return st, [int(x) for x in pref_ids]

    def _forward_gdn(self, l: int, x_norm: torch.Tensor, st: GdnLayerState) -> torch.Tensor:
        """Capa Gated DeltaNet [L, D] -> [L, D]."""
        L = x_norm.shape[0]
        key_dim = self.gdn_num_k_heads * self.gdn_head_k_dim
        val_dim = self.gdn_num_v_heads * self.gdn_head_v_dim
        conv_dim = 2 * key_dim + val_dim

        # Proyecciones: w_qkvz + w_ab (perfil mixto) o w_qkvzba (monolítico)
        if f"layers.{l}.gdn.w_qkvz" in self._weights:
            qkvz = self._linear(x_norm, f"layers.{l}.gdn.w_qkvz")
            mixed_qkv = qkvz[:, :conv_dim]
            z = qkvz[:, conv_dim : conv_dim + val_dim]
            ab = self._linear(x_norm, f"layers.{l}.gdn.w_ab")
            b = ab[:, : self.gdn_num_v_heads]
            a = ab[:, self.gdn_num_v_heads :]
        else:
            qkvzba = self._linear(x_norm, f"layers.{l}.gdn.w_qkvzba")
            mixed_qkv = qkvzba[:, :conv_dim]
            z = qkvzba[:, conv_dim : conv_dim + val_dim]
            b = qkvzba[:, conv_dim + val_dim : conv_dim + val_dim + self.gdn_num_v_heads]
            a = qkvzba[:, conv_dim + val_dim + self.gdn_num_v_heads :]

        # Causal depthwise conv1d de ancho K sobre [C, L] con estado previo [C, K-1]
        conv_w = self._weights[f"layers.{l}.gdn.conv1d.weight"].float()  # [C, K]
        conv_b = self._weights.get(f"layers.{l}.gdn.conv1d.bias")
        x_c = mixed_qkv.transpose(0, 1)  # [C, L]
        x_cat = torch.cat([st.conv_state, x_c], dim=1)  # [C, K-1+L]
        st.conv_state = x_cat[:, -(self.gdn_conv_kernel - 1) :].clone()
        conv_out = F.conv1d(
            x_cat.unsqueeze(0),
            conv_w.unsqueeze(1),
            bias=conv_b.float() if conv_b is not None else None,
            groups=conv_dim,
        ).squeeze(0).transpose(0, 1)  # [L, C]
        conv_out = self._silu(conv_out)

        q = conv_out[:, :key_dim].reshape(L, self.gdn_num_k_heads, self.gdn_head_k_dim)
        k = conv_out[:, key_dim : 2 * key_dim].reshape(L, self.gdn_num_k_heads, self.gdn_head_k_dim)
        v = conv_out[:, 2 * key_dim :].reshape(L, self.gdn_num_v_heads, self.gdn_head_v_dim)
        z = z.reshape(L, self.gdn_num_v_heads, self.gdn_head_v_dim)

        # L2-norm por cabeza sobre q y k
        q = q / (q.pow(2).sum(dim=-1, keepdim=True) + 1e-6).sqrt()
        k = k / (k.pow(2).sum(dim=-1, keepdim=True) + 1e-6).sqrt()

        if self.gdn_num_v_heads > self.gdn_num_k_heads:
            rep = self.gdn_num_v_heads // self.gdn_num_k_heads
            q = q.repeat_interleave(rep, dim=1)
            k = k.repeat_interleave(rep, dim=1)

        q = q * (self.gdn_head_k_dim**-0.5)

        A_log = self._weights[f"layers.{l}.gdn.A_log"].float()
        dt_bias = self._weights[f"layers.{l}.gdn.dt_bias"].float()
        beta = self._sigmoid(b)  # [L, Hv]
        g = -self._exp(A_log).unsqueeze(0) * self._softplus(a + dt_bias.unsqueeze(0))  # [L, Hv]

        S = st.recurrent_state  # [Hv, Dk, Dv]
        outs = []
        for t in range(L):
            decay = self._exp(g[t]).unsqueeze(-1).unsqueeze(-1)
            S = S * decay
            kt = k[t]  # [Hv, Dk]
            vt = v[t]  # [Hv, Dv]
            qt = q[t]  # [Hv, Dk]
            kv_mem = (S * kt.unsqueeze(-1)).sum(dim=1)  # [Hv, Dv]
            delta = (vt - kv_mem) * beta[t].unsqueeze(-1)  # [Hv, Dv]
            S = S + kt.unsqueeze(-1) * delta.unsqueeze(1)
            ot = (S * qt.unsqueeze(-1)).sum(dim=1)  # [Hv, Dv]
            outs.append(ot)
        st.recurrent_state = S
        o = torch.stack(outs, dim=0)  # [L, Hv, Dv]

        # RMSNormGated: rms_norm(o) * norm_w * silu(z)
        norm_w = self._weights[f"layers.{l}.gdn.norm.weight"].float()
        o_norm = rms_norm_unit(o, eps=self.rms_norm_eps) * norm_w
        o_gated = (o_norm * self._silu(z)).reshape(L, val_dim)

        if self.h_out is not None and val_dim % self.had_out_block == 0:
            o_gated = apply_hadamard_blocks(o_gated, self.h_out)

        return self._linear(o_gated, f"layers.{l}.gdn.out_proj", f"layers.{l}.gdn.out_proj.bias")

    def _forward_attn(self, l: int, x_norm: torch.Tensor, positions: torch.Tensor, st: AttnLayerState) -> torch.Tensor:
        """Capa Full-Attention GQA + attn_output_gate + mRoPE parcial + KV INT8 H256."""
        L = x_norm.shape[0]
        q_dim = self.num_q_heads * self.head_dim
        q_proj_out = 2 * q_dim if self.attn_output_gate else q_dim
        kv_dim = self.num_kv_heads * self.head_dim

        qkvg = self._linear(x_norm, f"layers.{l}.attn.w_qkvg")
        q_raw = qkvg[:, :q_proj_out]
        k = qkvg[:, q_proj_out : q_proj_out + kv_dim].reshape(L, self.num_kv_heads, self.head_dim)
        v = qkvg[:, q_proj_out + kv_dim :].reshape(L, self.num_kv_heads, self.head_dim)

        if self.attn_output_gate:
            qg = q_raw.reshape(L, self.num_q_heads, 2 * self.head_dim)
            q = qg[..., : self.head_dim]
            gate = qg[..., self.head_dim :]
        else:
            q = q_raw.reshape(L, self.num_q_heads, self.head_dim)
            gate = None

        # q_norm y k_norm (en .bacodi se almacena la escala efectiva ya con +1 aplicado si corresponde)
        qn_w = self._weights[f"layers.{l}.attn.q_norm.weight"].float()
        kn_w = self._weights[f"layers.{l}.attn.k_norm.weight"].float()
        q = rms_norm_unit(q, eps=self.rms_norm_eps) * qn_w
        k = rms_norm_unit(k, eps=self.rms_norm_eps) * kn_w

        # mRoPE parcial
        q = apply_partial_rope(q, positions, self.rotary_dim, self.rope_theta)
        k = apply_partial_rope(k, positions, self.rotary_dim, self.rope_theta)

        if self.kv_int8:
            k_q8, k_sc = quant_kv_int8_hadamard(k, self.h_kv)
            v_q8, v_sc = quant_kv_int8_hadamard(v, self.h_kv)
            if st.k_cache is None:
                st.k_cache, st.k_scales = k_q8, k_sc
                st.v_cache, st.v_scales = v_q8, v_sc
            else:
                st.k_cache = torch.cat([st.k_cache, k_q8], dim=0)
                st.k_scales = torch.cat([st.k_scales, k_sc], dim=0)
                st.v_cache = torch.cat([st.v_cache, v_q8], dim=0)
                st.v_scales = torch.cat([st.v_scales, v_sc], dim=0)
            # Atención en base rotada H_{head_dim}: (Q @ H)(K @ H)^T = Q K^T
            q_work = torch.matmul(q, self.h_kv)
            k_full = dequant_kv_int8_hadamard(st.k_cache, st.k_scales, self.h_kv, unrotate=False)  # [T, Hkv, D]
            v_full = dequant_kv_int8_hadamard(st.v_cache, st.v_scales, self.h_kv, unrotate=False)  # [T, Hkv, D]
        else:
            if st.k_cache is None:
                st.k_cache, st.v_cache = k.float(), v.float()
            else:
                st.k_cache = torch.cat([st.k_cache, k.float()], dim=0)
                st.v_cache = torch.cat([st.v_cache, v.float()], dim=0)
            q_work = q.float()
            k_full = st.k_cache
            v_full = st.v_cache

        T = k_full.shape[0]
        if self.num_q_heads > self.num_kv_heads:
            rep = self.num_q_heads // self.num_kv_heads
            k_full = k_full.repeat_interleave(rep, dim=1)
            v_full = v_full.repeat_interleave(rep, dim=1)

        # [Hq, L, D] @ [Hq, D, T] -> [Hq, L, T]
        scores = torch.matmul(q_work.transpose(0, 1), k_full.permute(1, 2, 0)) * (self.head_dim**-0.5)
        # Máscara causal para tokens en posiciones [T - L .. T - 1]
        q_pos = torch.arange(T - L, T, device=self.device).unsqueeze(1)
        k_pos = torch.arange(T, device=self.device).unsqueeze(0)
        causal_mask = k_pos > q_pos
        scores = scores.masked_fill(causal_mask.unsqueeze(0), float("-inf"))

        if self.mode == "bit_exact":
            m = scores.amax(dim=-1, keepdim=True)
            ex = exp_det_f32(scores - m)
            probs = ex * rec_det_f32(ex.sum(dim=-1, keepdim=True))
        else:
            probs = torch.softmax(scores, dim=-1)

        out = torch.matmul(probs, v_full.transpose(0, 1)).transpose(0, 1)  # [L, Hq, D]

        if self.kv_int8:
            # Des-rotar H_{head_dim} antes de aplicar attn_output_gate (no conmuta con sigmoide)
            out = torch.matmul(out, self.h_kv.T)

        if gate is not None:
            out = out * self._sigmoid(gate)

        out = out.reshape(L, q_dim)
        if self.h_o is not None and q_dim % self.had_o_block == 0:
            out = apply_hadamard_blocks(out, self.h_o)

        return self._linear(out, f"layers.{l}.attn.o_proj", f"layers.{l}.attn.o_proj.bias")

    def _forward_mlp(self, l: int, x_norm: torch.Tensor) -> torch.Tensor:
        """MLP SwiGLU con w_gate_up intercalado por bloques de had_down_block y H_down online."""
        gu = self._linear(x_norm, f"layers.{l}.mlp.w_gate_up")  # [L, 2 * inter]
        L = gu.shape[0]
        blk = self.had_down_block if (self.had_down_block > 0 and self.intermediate_size % self.had_down_block == 0) else self.intermediate_size
        n_blk = self.intermediate_size // blk
        gu = gu.reshape(L, n_blk, 2, blk)
        gate = gu[:, :, 0, :]
        up = gu[:, :, 1, :]
        act = (self._silu(gate) * up).reshape(L, self.intermediate_size)
        if self.h_down is not None and self.intermediate_size % self.had_down_block == 0:
            act = apply_hadamard_blocks(act, self.h_down)
        return self._linear(act, f"layers.{l}.mlp.down_proj", f"layers.{l}.mlp.down_proj.bias")

    @torch.no_grad()
    def forward_embeds(
        self,
        embeds: torch.Tensor,
        state: SessionState,
        dump_dir: str | Path | None = None,
    ) -> torch.Tensor:
        """Ejecuta las N capas sobre embeds [L, D] actualizando state in-place. Retorna hidden [L, D] pre-norm-final."""
        x = embeds.to(self.device).float()
        L = x.shape[0]
        positions = torch.arange(state.cur_pos, state.cur_pos + L, device=self.device, dtype=torch.long)

        dump_path = Path(dump_dir) if dump_dir is not None else None
        if dump_path is not None:
            dump_path.mkdir(parents=True, exist_ok=True)

        for l, ltype in enumerate(self.layer_types):
            x_in = rms_norm_unit(x, eps=self.rms_norm_eps)
            if not self.is_rotated and f"layers.{l}.input_layernorm.weight" in self._weights:
                x_in = x_in * self._weights[f"layers.{l}.input_layernorm.weight"].float()

            if ltype == "linear_attention":
                h_mix = self._forward_gdn(l, x_in, state.gdn_states[l])
            else:
                h_mix = self._forward_attn(l, x_in, positions, state.attn_states[l])
            x = x + h_mix

            x_mlp_in = rms_norm_unit(x, eps=self.rms_norm_eps)
            if not self.is_rotated and f"layers.{l}.post_attention_layernorm.weight" in self._weights:
                x_mlp_in = x_mlp_in * self._weights[f"layers.{l}.post_attention_layernorm.weight"].float()

            h_mlp = self._forward_mlp(l, x_mlp_in)
            x = x + h_mlp

            if dump_path is not None:
                np.save(dump_path / f"layer_{l:02d}_out.npy", x.detach().cpu().numpy())

        state.cur_pos += L
        return x

    @torch.no_grad()
    def prefill(
        self,
        token_ids: list[int] | torch.Tensor,
        state: SessionState,
        dump_dir: str | Path | None = None,
    ) -> torch.Tensor:
        emb = self._weights["embed_tokens"]
        ids_list = token_ids.tolist() if isinstance(token_ids, torch.Tensor) else list(token_ids)
        if self.vocab is not None and (self.flags & Flags.PRUNED_LM_HEAD) and emb.shape[0] == self.vocab.act_to_orig.size:
            o2a = self.vocab.orig_to_act
            fb = int(o2a[220]) if (o2a.size > 220 and o2a[220] >= 0) else 0
            mapped = [int(o2a[t]) if (0 <= t < o2a.size and o2a[t] >= 0) else fb for t in ids_list]
            ids = torch.as_tensor(mapped, dtype=torch.long, device=self.device)
        else:
            ids = torch.as_tensor(ids_list, dtype=torch.long, device=self.device)
        embeds = emb[ids]
        return self.forward_embeds(embeds, state, dump_dir=dump_dir)

    @torch.no_grad()
    def run_codi_loop(
        self,
        h_last: torch.Tensor,
        state: SessionState,
        k: int | None = None,
    ) -> torch.Tensor:
        """Ejecuta K pasos latentes continuos CODI sin pasar por lm_head."""
        steps = self.codi_k if k is None else k
        h = h_last.reshape(1, self.hidden_size).to(self.device).float()
        for _ in range(steps):
            if self.is_rotated:
                assert self.signs is not None and self.gamma_final is not None
                h_in = codi_kronecker_bridge(
                    h,
                    self.signs,
                    self.gamma_final,
                    self.h_outer,
                    rms_norm_eps=self.rms_norm_eps,
                    apply_rrms=True,
                )
            else:
                h_in = rms_norm_unit(h, eps=self.rms_norm_eps)
                if "norm.weight" in self._weights:
                    h_in = h_in * self._weights["norm.weight"].float()
            h = self.forward_embeds(h_in, state)
        return h[-1]

    @torch.no_grad()
    def logits(self, h_anchor: torch.Tensor) -> torch.Tensor:
        """Calcula logits sobre el vocabulario activo [V_act] desde el hidden final [D]."""
        h = h_anchor.reshape(1, self.hidden_size).to(self.device).float()
        h_norm = rms_norm_unit(h, eps=self.rms_norm_eps)
        if not self.is_rotated and "norm.weight" in self._weights:
            h_norm = h_norm * self._weights["norm.weight"].float()
        return self._linear(h_norm, "lm_head").squeeze(0)

    def map_active_to_orig(self, active_idx: int) -> int:
        if self.vocab is not None and (self.flags & Flags.PRUNED_LM_HEAD):
            return int(self.vocab.act_to_orig[active_idx])
        return int(active_idx)

    @torch.no_grad()
    def greedy_next_token(self, h_anchor: torch.Tensor) -> tuple[int, torch.Tensor]:
        lg = self.logits(h_anchor)
        act_id = int(torch.argmax(lg).item())
        return self.map_active_to_orig(act_id), lg

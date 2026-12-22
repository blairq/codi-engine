"""Álgebra Hadamard (H_pow2, H_20 Paley, H_2560, bloques 512/256/128), rotación Qwen3.5 y puente CODI."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn

DEFAULT_SIGN_SEED = 20260924


def hadamard_pow2(n: int, dtype: torch.dtype = torch.float64, device: torch.device | str = "cpu") -> torch.Tensor:
    """Matriz Walsh-Hadamard ortonormal H_n (H @ H.T = I) para n potencia de 2."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"{n} no es potencia de 2")
    h = torch.ones((1, 1), dtype=dtype, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


def hadamard_20(dtype: torch.dtype = torch.float64, device: torch.device | str = "cpu") -> torch.Tensor:
    """Matriz Hadamard de Paley de orden 20 normalizada (/sqrt(20)), H @ H.T = I."""
    p = 19
    quad = {(x * x) % p for x in range(1, p)}
    chi = [0] + [1 if i in quad else -1 for i in range(1, p)]
    h = torch.ones((20, 20), dtype=dtype, device=device)
    for i in range(p):
        for j in range(p):
            h[i + 1, j + 1] = -1.0 if i == j else float(chi[(j - i) % p])
    h = h / math.sqrt(20.0)
    return h


def make_sign_vector(dim: int, seed: int = DEFAULT_SIGN_SEED, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Vector determinista de signos {+1, -1}^dim con semilla fija (20260924)."""
    gen = torch.Generator().manual_seed(seed)
    return torch.where(torch.randint(0, 2, (dim,), generator=gen) == 1, 1.0, -1.0).to(dtype)


def pack_sign_bitmask(signs: torch.Tensor | np.ndarray) -> bytes:
    """Empaqueta signos {+1, -1} en bitmask LSB-first (bit=1 -> +1.0, bit=0 -> -1.0)."""
    arr = signs.detach().cpu().numpy() if isinstance(signs, torch.Tensor) else np.asarray(signs)
    dim = arr.size
    nbytes = (dim + 7) // 8
    out = bytearray(nbytes)
    for i in range(dim):
        if arr[i] >= 0:
            out[i >> 3] |= 1 << (i & 7)
    return bytes(out)


def unpack_sign_bitmask(bitmask: bytes, dim: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Desempaqueta bitmask LSB-first a tensor de signos {+1.0, -1.0}."""
    arr = np.empty(dim, dtype=np.float32)
    for i in range(dim):
        arr[i] = 1.0 if ((bitmask[i >> 3] >> (i & 7)) & 1) else -1.0
    return torch.from_numpy(arr).to(dtype)


def build_q_res(
    dim: int,
    seed: int = DEFAULT_SIGN_SEED,
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Construye Q_res = diag(s) @ H_res, devolviendo (Q_res, signs, h_outer_or_None).

    - Si dim es potencia de 2: H_res = H_dim, h_outer = None.
    - Si dim == 20 * 2^k (incluyendo 2560 = 20 * 128): H_res = H_20 ⊗ H_{2^k}, h_outer = H_20.
    """
    signs = make_sign_vector(dim, seed=seed, dtype=dtype)
    if (dim & (dim - 1)) == 0:
        h_outer = None
        h_full = hadamard_pow2(dim, dtype=dtype)
    elif dim % 20 == 0 and ((dim // 20) & ((dim // 20) - 1)) == 0:
        h_outer = hadamard_20(dtype=dtype)
        h_inner = hadamard_pow2(dim // 20, dtype=dtype)
        h_full = torch.kron(h_outer, h_inner)
    else:
        raise ValueError(f"dim={dim} no soportada para Q_res (requiere 2^k o 20*2^k)")
    q_res = signs.unsqueeze(1) * h_full
    return q_res, signs, h_outer


def apply_hadamard_blocks(x: torch.Tensor, h_block: torch.Tensor) -> torch.Tensor:
    """Aplica H_b por bloques contiguos sobre la última dimensión de x."""
    b = h_block.shape[0]
    orig_shape = x.shape
    y = x.reshape(-1, orig_shape[-1] // b, b)
    y = torch.matmul(y, h_block.to(device=x.device, dtype=x.dtype))
    return y.reshape(orig_shape)


def apply_q_res(
    x: torch.Tensor,
    signs: torch.Tensor,
    h_outer: torch.Tensor | None = None,
    transpose: bool = False,
) -> torch.Tensor:
    """Aplica x @ Q_res (transpose=False) o x @ Q_res^T (transpose=True) usando factorización Kronecker.

    Con Q_res = diag(s) @ (H_outer ⊗ H_inner):
      - x @ Q_res   = ((x * s) en [..., M, N]) -> H_outer^T @ Y @ H_inner
      - x @ Q_res^T = (X en [..., M, N] -> H_outer @ X @ H_inner) * s
    Nota: H_20 de Paley no es simétrica (H_20^T != H_20), por eso se respeta estrictamente H_outer vs H_outer^T.
    """
    orig_shape = x.shape
    dim = orig_shape[-1]
    s = signs.to(device=x.device, dtype=x.dtype)

    if h_outer is None or h_outer.numel() == 0:
        h_full = hadamard_pow2(dim, dtype=x.dtype, device=x.device)
        if not transpose:
            return torch.matmul(x * s, h_full)
        return torch.matmul(x, h_full) * s

    m = h_outer.shape[0]
    n = dim // m
    ho = h_outer.to(device=x.device, dtype=x.dtype)
    hi = hadamard_pow2(n, dtype=x.dtype, device=x.device)

    if not transpose:
        y = (x * s).reshape(-1, m, n)
        # (H_outer^T @ Y) @ H_inner
        y = torch.matmul(ho.T.unsqueeze(0), y)
        y = torch.matmul(y, hi)
        return y.reshape(orig_shape)
    else:
        y = x.reshape(-1, m, n)
        # (H_outer @ Y) @ H_inner^T  (H_inner es simétrica)
        y = torch.matmul(ho.unsqueeze(0), y)
        y = torch.matmul(y, hi)
        return y.reshape(orig_shape) * s


def rms_norm_unit(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Normalización RMS sin pesos (tras absorber gamma en la matriz siguiente)."""
    xf = x.float()
    rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rrms).to(x.dtype)


def codi_kronecker_bridge(
    h_rot: torch.Tensor,
    signs: torch.Tensor,
    gamma_final: torch.Tensor,
    h_outer: torch.Tensor | None = None,
    rms_norm_eps: float = 1e-6,
    apply_rrms: bool = True,
) -> torch.Tensor:
    """Puente exacto CODI en base rotada Hadamard:
    h_{k+1}^in = ((rrms(h_k) @ Q_res^T) * gamma_final) @ Q_res
    """
    xf = h_rot.float()
    if apply_rrms:
        xf = rms_norm_unit(xf, eps=rms_norm_eps)
    s = signs.to(device=xf.device, dtype=torch.float32)
    ho = h_outer.to(device=xf.device, dtype=torch.float32) if (h_outer is not None and h_outer.numel() > 0) else None
    g = gamma_final.to(device=xf.device, dtype=torch.float32)

    h_unrot = apply_q_res(xf, s, ho, transpose=True)
    h_scaled = h_unrot * g
    h_re = apply_q_res(h_scaled, s, ho, transpose=False)
    return h_re.to(h_rot.dtype)


def _rmsnorm_scale(norm_mod: nn.Module) -> torch.Tensor:
    w = norm_mod.weight.data.to(torch.float64)
    cls_name = type(norm_mod).__name__
    if getattr(norm_mod, "unit_offset", False) or "Qwen3_5" in cls_name or "Gemma" in cls_name:
        return 1.0 + w
    return w


def _set_rmsnorm_identity(norm_mod: nn.Module) -> None:
    cls_name = type(norm_mod).__name__
    if getattr(norm_mod, "unit_offset", False) or "Qwen3_5" in cls_name or "Gemma" in cls_name:
        norm_mod.weight.data.zero_()
    else:
        norm_mod.weight.data.fill_(1.0)


@torch.no_grad()
def rotate_qwen35_model(
    model: nn.Module,
    seed: int = DEFAULT_SIGN_SEED,
    had_down_block: int = 512,
    had_o_block: int = 256,
    had_out_block: int = 128,
) -> dict[str, Any]:
    """Absorción total de RMSNorm + rotación ortogonal Hadamard en FP64 para Qwen3.5.

    Invariante exacta (antes de cuantizar):
      - embed_tokens: E' = E @ Q_res
      - q_proj (incluyendo attn_output_gate), k_proj, v_proj: W' = (W * g_in) @ Q_res
      - in_proj_qkv, in_proj_z, in_proj_a, in_proj_b: W' = (W * g_in) @ Q_res
      - o_proj: W' = (Q_res^T @ W) @ diag(H_o)
      - out_proj (GDN): W' = (Q_res^T @ W) @ diag(H_out)
      - gate_proj, up_proj: W' = (W * g_mlp) @ Q_res
      - down_proj: W' = (Q_res^T @ W) @ diag(H_down)
      - lm_head: W' = (W * gamma_final) @ Q_res
      - Todas las RMSNorm del flujo residual pasan a identidad.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    text = base.model
    dev = text.embed_tokens.weight.device
    dtype = text.embed_tokens.weight.dtype
    hidden_size = int(text.embed_tokens.weight.shape[1])

    q_res, signs, h_outer = build_q_res(hidden_size, seed=seed, dtype=torch.float64)
    q = q_res.to(device=dev, dtype=torch.float64)

    # Desacoplar tie_word_embeddings si aplica
    if base.lm_head.weight.data_ptr() == text.embed_tokens.weight.data_ptr():
        base.lm_head.weight = nn.Parameter(base.lm_head.weight.data.clone())

    # Rotar embed_tokens por chunks en FP64 para evitar picos de VRAM (>4.7 GB en V=248k)
    emb_w = text.embed_tokens.weight.data
    chunk_v = 16384
    for i0 in range(0, emb_w.shape[0], chunk_v):
        i1 = min(i0 + chunk_v, emb_w.shape[0])
        emb_w[i0:i1].copy_((emb_w[i0:i1].to(torch.float64) @ q).to(dtype))

    h_down = hadamard_pow2(had_down_block, dtype=torch.float64, device=dev) if had_down_block > 0 else None
    h_o = hadamard_pow2(had_o_block, dtype=torch.float64, device=dev) if had_o_block > 0 else None
    h_out = hadamard_pow2(had_out_block, dtype=torch.float64, device=dev) if had_out_block > 0 else None

    def _rot_in_blocks(w: torch.Tensor, hb: torch.Tensor) -> torch.Tensor:
        b = hb.shape[0]
        out_f, in_f = w.shape
        return torch.matmul(w.reshape(out_f, in_f // b, b), hb).reshape(out_f, in_f)

    for layer in text.layers:
        g_in = _rmsnorm_scale(layer.input_layernorm).to(dev)
        _set_rmsnorm_identity(layer.input_layernorm)

        if hasattr(layer, "self_attn") and layer.self_attn is not None:
            attn = layer.self_attn
            for nombre in ("q_proj", "k_proj", "v_proj"):
                lin = getattr(attn, nombre)
                w = lin.weight.data.to(torch.float64) * g_in.unsqueeze(0)
                lin.weight.data.copy_((w @ q).to(dtype))
            wo = q.T @ attn.o_proj.weight.data.to(torch.float64)
            if h_o is not None and wo.shape[1] % had_o_block == 0:
                wo = _rot_in_blocks(wo, h_o)
            attn.o_proj.weight.data.copy_(wo.to(dtype))
            if attn.o_proj.bias is not None:
                attn.o_proj.bias.data.copy_((q.T @ attn.o_proj.bias.data.to(torch.float64)).to(dtype))

        if hasattr(layer, "linear_attn") and layer.linear_attn is not None:
            gdn = layer.linear_attn
            for nombre in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"):
                if hasattr(gdn, nombre):
                    lin = getattr(gdn, nombre)
                    w = lin.weight.data.to(torch.float64) * g_in.unsqueeze(0)
                    lin.weight.data.copy_((w @ q).to(dtype))
            wo = q.T @ gdn.out_proj.weight.data.to(torch.float64)
            if h_out is not None and wo.shape[1] % had_out_block == 0:
                wo = _rot_in_blocks(wo, h_out)
            gdn.out_proj.weight.data.copy_(wo.to(dtype))
            if gdn.out_proj.bias is not None:
                gdn.out_proj.bias.data.copy_((q.T @ gdn.out_proj.bias.data.to(torch.float64)).to(dtype))

        g_mlp = _rmsnorm_scale(layer.post_attention_layernorm).to(dev)
        _set_rmsnorm_identity(layer.post_attention_layernorm)
        mlp = layer.mlp
        for nombre in ("gate_proj", "up_proj"):
            lin = getattr(mlp, nombre)
            w = lin.weight.data.to(torch.float64) * g_mlp.unsqueeze(0)
            lin.weight.data.copy_((w @ q).to(dtype))

        wd = q.T @ mlp.down_proj.weight.data.to(torch.float64)
        if h_down is not None and wd.shape[1] % had_down_block == 0:
            wd = _rot_in_blocks(wd, h_down)
        mlp.down_proj.weight.data.copy_(wd.to(dtype))
        if mlp.down_proj.bias is not None:
            mlp.down_proj.bias.data.copy_((q.T @ mlp.down_proj.bias.data.to(torch.float64)).to(dtype))

    g_fin = _rmsnorm_scale(text.norm).to(dev)
    _set_rmsnorm_identity(text.norm)
    lm_w = base.lm_head.weight.data
    for i0 in range(0, lm_w.shape[0], chunk_v):
        i1 = min(i0 + chunk_v, lm_w.shape[0])
        w_chunk = lm_w[i0:i1].to(torch.float64) * g_fin.unsqueeze(0)
        lm_w[i0:i1].copy_((w_chunk @ q).to(dtype))

    return {
        "hidden_size": hidden_size,
        "sign_seed": seed,
        "signs": signs.cpu().to(torch.float32),
        "h_outer": h_outer.cpu().to(torch.float32) if h_outer is not None else None,
        "q_res": q_res.cpu().to(torch.float32),
        "gamma_final": g_fin.cpu().to(torch.float32),
        "had_down_block": had_down_block,
        "had_o_block": had_o_block,
        "had_out_block": had_out_block,
    }

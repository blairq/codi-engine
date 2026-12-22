"""Cuantización GPTQ con actorder, retículo vectorial E8P 2-bit, empaquetado/desempaquetado bit-exacto y KV INT8 H256."""
from __future__ import annotations

import itertools

import numpy as np
import torch

from .format_io import Dtype
from .hadamard import hadamard_pow2

# Centroides óptimos de Lloyd-Max para N(0, 1) (pesos rotados con Hadamard son Gaussianos)
LLOYD_2B = torch.tensor([-1.5104176, -0.4527800, 0.4527800, 1.5104176], dtype=torch.float32)
LLOYD_3B = torch.tensor(
    [-2.1519457, -1.3439093, -0.7560053, -0.2450942, 0.2450942, 0.7560053, 1.3439093, 2.1519457],
    dtype=torch.float32,
)


def _build_e8_abs_codebook() -> torch.Tensor:
    """Tabla canónica de 256 vectores no negativos de E8 (idéntica al bit a kernels/cuda/e8_codebook.cuh)."""
    vecs: list[list[float]] = []
    vecs.append([0.0] * 8)  # 1
    for i, j in itertools.combinations(range(8), 2):  # 28
        v = [0.0] * 8
        v[i] = 1.0
        v[j] = 1.0
        vecs.append(v)
    vecs.append([0.5] * 8)  # 1
    for i in range(8):  # 8
        v = [0.5] * 8
        v[i] = 1.5
        vecs.append(v)
    for i, j in itertools.combinations(range(8), 2):  # 28
        v = [0.5] * 8
        v[i] = 1.5
        v[j] = 1.5
        vecs.append(v)
    for comb in itertools.combinations(range(8), 3):  # 56
        v = [0.5] * 8
        for idx in comb:
            v[idx] = 1.5
        vecs.append(v)
    for i in range(8):  # 8
        v = [0.5] * 8
        v[i] = 2.5
        vecs.append(v)
    for comb in itertools.combinations(range(8), 4):  # 70
        v = [0.5] * 8
        for idx in comb:
            v[idx] = 1.5
        vecs.append(v)
    for i in range(8):  # 56
        for j in range(8):
            if i == j:
                continue
            v = [0.5] * 8
            v[i] = 2.5
            v[j] = 1.5
            vecs.append(v)
    assert len(vecs) == 256
    return torch.tensor(vecs, dtype=torch.float32)


E8_ABS_CODEBOOK = _build_e8_abs_codebook()  # [256, 8]
_E8_CB_NORM2 = E8_ABS_CODEBOOK.pow(2).sum(dim=-1)  # [256]
_SIGN_BIT_WEIGHTS = torch.tensor([1 << k for k in range(8)], dtype=torch.int32)

MIN_FP16_SCALE = 2.0**-14


def _safe_fp16_scale(s: torch.Tensor) -> torch.Tensor:
    return s.float().clamp(min=MIN_FP16_SCALE).half()


@torch.no_grad()
def gptq_quantize(
    W_in: torch.Tensor,
    H_in: torch.Tensor | None,
    bits: int,
    group_size: int = 64,
    lloyd: bool = False,
    damp: float = 0.01,
    block_size: int = 128,
    actorder: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cuantiza W [out_f, in_f] con GPTQ (Cholesky + actorder estático) o RTN si H_in is None.

    Retorna:
      - q_int: int8/uint8 [out_f, in_f]
          * bits==8: int8 en [-127, 127]
          * bits==4 (simétrico): int8 en [-8, 7]
          * lloyd 2b/3b: uint8 en [0, 3] o [0, 7]
      - scales_fp16: float16 [out_f] (si bits==8) o [out_f, in_f // g]
      - w_dequant: float32 [out_f, in_f] reconstrucción exacta
    """
    W = W_in.float().clone()
    out_f, in_f = W.shape
    dev = W.device

    if bits == 8:
        amax = W.abs().amax(dim=-1, keepdim=True)
        sc_fp16 = _safe_fp16_scale(amax / 127.0)
        sc_f32 = sc_fp16.float()
        q = torch.round(W / sc_f32).clamp(-127.0, 127.0).to(torch.int8)
        wq = q.float() * sc_f32
        return q, sc_fp16.squeeze(-1), wq

    if in_f % group_size != 0:
        raise ValueError(f"in_f={in_f} no divisible por group_size={group_size}")
    g = group_size
    n_groups = in_f // g

    niveles = None
    if lloyd and bits in (2, 3):
        niveles = (LLOYD_2B if bits == 2 else LLOYD_3B).to(dev)
    else:
        qmin = -(1 << (bits - 1))
        qmax = (1 << (bits - 1)) - 1
        div = (1 << (bits - 1)) - 0.5  # 7.5 para 4b

    # Sin Hessiana -> RTN directo
    if H_in is None:
        Wg = W.reshape(out_f, n_groups, g)
        if niveles is not None:
            sc_fp16 = _safe_fp16_scale(Wg.std(dim=-1, keepdim=True))
            sc_f32 = sc_fp16.float()
            wn = Wg / sc_f32
            idx = (wn.unsqueeze(-1) - niveles).abs().argmin(dim=-1).to(torch.uint8)
            wq = (niveles[idx.long()] * sc_f32).reshape(out_f, in_f)
            return idx.reshape(out_f, in_f), sc_fp16.squeeze(-1), wq
        else:
            sc_fp16 = _safe_fp16_scale(Wg.abs().amax(dim=-1, keepdim=True) / div)
            sc_f32 = sc_fp16.float()
            q = torch.round(Wg / sc_f32).clamp(qmin, qmax).to(torch.int8)
            wq = (q.float() * sc_f32).reshape(out_f, in_f)
            return q.reshape(out_f, in_f), sc_fp16.squeeze(-1), wq

    # Con Hessiana -> GPTQ Cholesky
    H = H_in.to(device=dev, dtype=torch.float32).clone()
    if not torch.isfinite(H).all():
        return gptq_quantize(W_in, None, bits=bits, group_size=group_size, lloyd=lloyd, actorder=actorder)

    H = 0.5 * (H + H.T)
    d = H.diagonal()
    dead = d <= 0
    d[dead] = 1.0
    W[:, dead] = 0.0
    scale_d = max(float(d.mean().item()), 1e-4)

    # Fijar escalas por grupo contiguo antes de permutar si actorder=True
    Wg_orig = W.reshape(out_f, n_groups, g)
    if niveles is not None:
        S_orig_fp16 = _safe_fp16_scale(Wg_orig.std(dim=-1))  # [out, n_groups]
    else:
        S_orig_fp16 = _safe_fp16_scale(Wg_orig.abs().amax(dim=-1) / div)  # [out, n_groups]

    perm = None
    Sp_f32 = None
    if actorder:
        perm = torch.argsort(H.diagonal(), descending=True, stable=True)
        W = W[:, perm]
        H = H[perm][:, perm]
        Sp_f32 = S_orig_fp16.float()[:, perm // g]  # [out, in_f]

    Hinv = None
    for mult in (1.0, 5.0, 25.0, 100.0):
        H_try = H.clone()
        H_try.diagonal().add_(mult * damp * scale_d)
        try:
            L = torch.linalg.cholesky(H_try)
            Hinv = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)
            break
        except RuntimeError:
            continue
    if Hinv is None:
        return gptq_quantize(W_in, None, bits=bits, group_size=group_size, lloyd=lloyd, actorder=actorder)

    q_dtype = torch.uint8 if niveles is not None else torch.int8
    Q_out = torch.zeros((out_f, in_f), dtype=q_dtype, device=dev)
    Wq = torch.zeros_like(W)
    scales_dyn_fp16 = torch.empty((out_f, n_groups), dtype=torch.float16, device=dev)
    sc_cur = None

    for i1 in range(0, in_f, block_size):
        i2 = min(i1 + block_size, in_f)
        W1 = W[:, i1:i2].clone()
        E1 = torch.zeros_like(W1)
        Hi1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if Sp_f32 is not None:
                sc_cur = Sp_f32[:, col]
            elif col % g == 0:
                grp = torch.cat([W1[:, i:], W[:, i2 : col + g]], dim=-1)[:, :g]
                if niveles is not None:
                    sc_h = _safe_fp16_scale(grp.std(dim=-1))
                else:
                    sc_h = _safe_fp16_scale(grp.abs().amax(dim=-1) / div)
                scales_dyn_fp16[:, col // g] = sc_h
                sc_cur = sc_h.float()
            w = W1[:, i]
            if niveles is not None:
                idx = ((w / sc_cur).unsqueeze(-1) - niveles).abs().argmin(dim=-1)
                wq = niveles[idx] * sc_cur
                Q_out[:, col] = idx.to(torch.uint8)
            else:
                q = torch.round(w / sc_cur).clamp(qmin, qmax)
                wq = q * sc_cur
                Q_out[:, col] = q.to(torch.int8)
            Wq[:, col] = wq
            err = (w - wq) / Hi1[i, i]
            W1[:, i:] -= err.unsqueeze(-1) * Hi1[i, i:].unsqueeze(0)
            E1[:, i] = err
        if i2 < in_f:
            W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]

    if perm is not None:
        Q_unperm = torch.empty_like(Q_out)
        Q_unperm[:, perm] = Q_out
        Wq_unperm = torch.empty_like(Wq)
        Wq_unperm[:, perm] = Wq
        return Q_unperm, S_orig_fp16, Wq_unperm
    return Q_out, scales_dyn_fp16, Wq


def _quant_e8_vec8(w8: torch.Tensor, scale: torch.Tensor, cb: torch.Tensor, cb_n2: torch.Tensor, bit_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cuantiza bloques de 8 pesos [..., 8] contra E8_ABS_CODEBOOK (256 vectores + 8 bits de signo).
    Retorna: (codes_u16 [...], w_dequant [..., 8]).
    """
    xs = w8 / scale.clamp(min=MIN_FP16_SCALE)
    neg = xs < 0.0
    ax = xs.abs()
    # d^2(ax, cb_j) = ||ax||^2 - 2 * ax @ cb^T + ||cb_j||^2  -> minimizar (-2 * ax @ cb^T + cb_n2)
    orig_shape = ax.shape[:-1]
    ax2 = ax.reshape(-1, 8)
    scores = -2.0 * (ax2 @ cb.T) + cb_n2.unsqueeze(0)
    cb_idx = scores.argmin(dim=-1)  # [N]
    signs_int = (neg.reshape(-1, 8).to(torch.int32) * bit_w.unsqueeze(0)).sum(dim=-1)  # [N] in 0..255
    codes = (cb_idx.to(torch.int32) | (signs_int << 8)).to(torch.uint16).reshape(orig_shape)

    c_abs = cb[cb_idx].reshape(ax.shape)
    c_signed = torch.where(neg, -c_abs, c_abs)
    return codes, c_signed * scale


@torch.no_grad()
def gptq_e8_quantize(
    W_in: torch.Tensor,
    H_in: torch.Tensor | None,
    group_size: int = 64,
    damp: float = 0.01,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Block-GPTQ de 8 columnas sobre el retículo vectorial E8P 2-bit (uint16 = cb8 | signs8).
    Retorna: (codes_u16 [out_f, in_f // 8], scales_fp16 [out_f, in_f // g], w_dequant_f32 [out_f, in_f]).
    """
    W = W_in.float().clone()
    out_f, in_f = W.shape
    if in_f % group_size != 0 or group_size % 8 != 0:
        raise ValueError(f"in_f={in_f} y group_size={group_size} deben ser múltiplos de 8")
    g = group_size
    n_groups = in_f // g
    dev = W.device

    cb = E8_ABS_CODEBOOK.to(dev)
    cb_n2 = _E8_CB_NORM2.to(dev)
    bit_w = _SIGN_BIT_WEIGHTS.to(dev)

    if H_in is None:
        Wg = W.reshape(out_f, n_groups, g)
        sc_fp16 = _safe_fp16_scale(Wg.std(dim=-1, keepdim=True) * 1.05)
        sc_f32 = sc_fp16.float()
        codes, wq = _quant_e8_vec8(Wg.reshape(out_f, n_groups, g // 8, 8), sc_f32.unsqueeze(-1), cb, cb_n2, bit_w)
        return codes.reshape(out_f, in_f // 8), sc_fp16.squeeze(-1), wq.reshape(out_f, in_f)

    H = H_in.to(device=dev, dtype=torch.float32).clone()
    if not torch.isfinite(H).all():
        return gptq_e8_quantize(W_in, None, group_size=group_size)
    H = 0.5 * (H + H.T)
    d = H.diagonal()
    dead = d <= 0
    d[dead] = 1.0
    W[:, dead] = 0.0
    scale_d = max(float(d.mean().item()), 1e-4)

    Hinv = None
    for mult in (1.0, 5.0, 25.0, 100.0):
        H_try = H.clone()
        H_try.diagonal().add_(mult * damp * scale_d)
        try:
            L = torch.linalg.cholesky(H_try)
            Hinv = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)
            break
        except RuntimeError:
            continue
    if Hinv is None:
        return gptq_e8_quantize(W_in, None, group_size=group_size)

    codes_out = torch.zeros((out_f, in_f // 8), dtype=torch.uint16, device=dev)
    scales_fp16 = torch.empty((out_f, n_groups), dtype=torch.float16, device=dev)
    Wq = torch.zeros_like(W)
    sc_cur = None

    for i1 in range(0, in_f, block_size):
        i2 = min(i1 + block_size, in_f)
        W1 = W[:, i1:i2].clone()
        E1 = torch.zeros_like(W1)
        Hi1 = Hinv[i1:i2, i1:i2]
        for i in range(0, i2 - i1, 8):
            col = i1 + i
            if col % g == 0:
                grp = torch.cat([W1[:, i:], W[:, i2 : col + g]], dim=-1)[:, :g]
                sc_h = _safe_fp16_scale(grp.std(dim=-1) * 1.05)
                scales_fp16[:, col // g] = sc_h
                sc_cur = sc_h.float().unsqueeze(-1)  # [out_f, 1]
            w8 = W1[:, i : i + 8]
            c8, wq8 = _quant_e8_vec8(w8, sc_cur, cb, cb_n2, bit_w)
            codes_out[:, col // 8] = c8
            Wq[:, col : col + 8] = wq8
            hb = Hi1[i : i + 8, i : i + 8]
            err8 = torch.linalg.solve_triangular(hb.T, (w8 - wq8).T, upper=False).T
            if i + 8 < (i2 - i1):
                W1[:, i + 8 :] -= err8 @ Hi1[i : i + 8, i + 8 :]
            E1[:, i : i + 8] = err8
        if i2 < in_f:
            W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]

    return codes_out, scales_fp16, Wq


def pack_w2_e8_from_codes(codes_u16: torch.Tensor) -> bytes:
    arr = np.ascontiguousarray(codes_u16.detach().cpu().numpy(), dtype="<u2")
    return arr.tobytes()


def unpack_w2_e8(raw: bytes | memoryview, scales_raw: bytes | memoryview, shape: tuple[int, int], group_size: int = 64) -> torch.Tensor:
    out_f, in_f = shape
    n_groups = in_f // group_size
    codes = np.frombuffer(raw, dtype="<u2").reshape(out_f, in_f // 8)
    cb_idx = codes & 0xFF
    sign_mask = (codes >> 8) & 0xFF
    cb_np = E8_ABS_CODEBOOK.numpy()  # [256, 8]
    vecs = cb_np[cb_idx]  # [out_f, in_f // 8, 8]
    # Aplicar 8 bits de signo: bit k == 1 -> negativo
    bits = ((sign_mask[..., None] >> np.arange(8, dtype=np.uint16)) & 1).astype(np.bool_)
    vecs = np.where(bits, -vecs, vecs)
    vecs = vecs.reshape(out_f, n_groups, group_size)
    scales = np.frombuffer(scales_raw, dtype="<f2").astype(np.float32).reshape(out_f, n_groups, 1)
    return torch.from_numpy((vecs * scales).reshape(out_f, in_f).astype(np.float32))


# ---------------------------------------------------------------------------
# Empaquetado / Desempaquetado bit-exacto (contrato Sección 2.2.1)
# ---------------------------------------------------------------------------

def pack_w4_sym_from_q(q_i8: torch.Tensor, group_size: int) -> bytes:
    """Empaqueta q_i8 [out_f, in_f] en [-8, 7] con bias +8:
    byte[b] = (q[b] + 8) | ((q[b + g//2] + 8) << 4) para b in [0, g//2).
    """
    out_f, in_f = q_i8.shape
    assert in_f % group_size == 0
    half = group_size // 2
    q_u8 = (q_i8.detach().cpu().numpy().astype(np.int16) + 8).astype(np.uint8)
    q_u8 = q_u8.reshape(out_f, in_f // group_size, group_size)
    lo = q_u8[:, :, :half] & 0x0F
    hi = (q_u8[:, :, half:] & 0x0F) << 4
    packed = (lo | hi).astype(np.uint8)
    return np.ascontiguousarray(packed).tobytes()


def unpack_w4_sym(raw: bytes | memoryview, scales_raw: bytes | memoryview, shape: tuple[int, int], group_size: int) -> torch.Tensor:
    out_f, in_f = shape
    n_groups = in_f // group_size
    half = group_size // 2
    packed = np.frombuffer(raw, dtype=np.uint8).reshape(out_f, n_groups, half)
    lo = (packed & 0x0F).astype(np.int16) - 8
    hi = ((packed >> 4) & 0x0F).astype(np.int16) - 8
    q = np.concatenate([lo, hi], axis=-1).astype(np.float32)  # [out_f, n_groups, group_size]
    scales = np.frombuffer(scales_raw, dtype="<f2").astype(np.float32).reshape(out_f, n_groups, 1)
    return torch.from_numpy((q * scales).reshape(out_f, in_f))


def pack_w2_lloyd_from_idx(idx_u8: torch.Tensor) -> bytes:
    """Empaqueta índices 2-bit [out_f, in_f] (group_size=64):
    byte[b] = idx[b] | (idx[b+16]<<2) | (idx[b+32]<<4) | (idx[b+48]<<6), b in 0..15.
    """
    out_f, in_f = idx_u8.shape
    assert in_f % 64 == 0
    arr = idx_u8.detach().cpu().numpy().astype(np.uint8).reshape(out_f, in_f // 64, 64)
    p = (
        (arr[:, :, 0:16] & 0x03)
        | ((arr[:, :, 16:32] & 0x03) << 2)
        | ((arr[:, :, 32:48] & 0x03) << 4)
        | ((arr[:, :, 48:64] & 0x03) << 6)
    ).astype(np.uint8)
    return np.ascontiguousarray(p).tobytes()


def unpack_w2_lloyd(raw: bytes | memoryview, scales_raw: bytes | memoryview, shape: tuple[int, int]) -> torch.Tensor:
    out_f, in_f = shape
    n_groups = in_f // 64
    p = np.frombuffer(raw, dtype=np.uint8).reshape(out_f, n_groups, 16)
    idx = np.concatenate(
        [p & 0x03, (p >> 2) & 0x03, (p >> 4) & 0x03, (p >> 6) & 0x03],
        axis=-1,
    )
    lut = LLOYD_2B.numpy()
    scales = np.frombuffer(scales_raw, dtype="<f2").astype(np.float32).reshape(out_f, n_groups, 1)
    w = lut[idx] * scales
    return torch.from_numpy(w.reshape(out_f, in_f).astype(np.float32))


def pack_w3_lloyd_from_idx(idx_u8: torch.Tensor) -> bytes:
    """Empaqueta índices 3-bit [out_f, in_f] (group_size=64):
    24 bytes por grupo: 16 B lo2 (mismo layout que W2) + 8 B hi1 (uint64 LE, bit k = bit2 del peso k).
    """
    out_f, in_f = idx_u8.shape
    assert in_f % 64 == 0
    n_groups = in_f // 64
    arr = idx_u8.detach().cpu().numpy().astype(np.uint8).reshape(out_f, n_groups, 64)
    lo2 = arr & 0x03
    p_lo = (
        lo2[:, :, 0:16]
        | (lo2[:, :, 16:32] << 2)
        | (lo2[:, :, 32:48] << 4)
        | (lo2[:, :, 48:64] << 6)
    ).astype(np.uint8)  # [out_f, n_groups, 16]

    hi1_bits = ((arr >> 2) & 0x01).astype(np.uint8)  # [out_f, n_groups, 64]
    p_hi = np.packbits(hi1_bits, axis=-1, bitorder="little")  # [out_f, n_groups, 8]
    packed = np.concatenate([p_lo, p_hi], axis=-1)  # [out_f, n_groups, 24]
    return np.ascontiguousarray(packed).tobytes()


def unpack_w3_lloyd(raw: bytes | memoryview, scales_raw: bytes | memoryview, shape: tuple[int, int]) -> torch.Tensor:
    out_f, in_f = shape
    n_groups = in_f // 64
    packed = np.frombuffer(raw, dtype=np.uint8).reshape(out_f, n_groups, 24)
    p_lo = packed[:, :, :16]
    p_hi = packed[:, :, 16:24]
    lo2 = np.concatenate(
        [p_lo & 0x03, (p_lo >> 2) & 0x03, (p_lo >> 4) & 0x03, (p_lo >> 6) & 0x03],
        axis=-1,
    )
    hi1 = np.unpackbits(p_hi, axis=-1, bitorder="little")  # [out_f, n_groups, 64]
    idx = lo2 | (hi1 << 2)
    lut = LLOYD_3B.numpy()
    scales = np.frombuffer(scales_raw, dtype="<f2").astype(np.float32).reshape(out_f, n_groups, 1)
    w = lut[idx] * scales
    return torch.from_numpy(w.reshape(out_f, in_f).astype(np.float32))


def pack_tensor(
    w: torch.Tensor,
    dtype: Dtype,
    H: torch.Tensor | None = None,
    actorder: bool = True,
) -> tuple[bytes, bytes | None, tuple[int, ...] | None, int]:
    """Empaqueta un tensor 2D (o genérico para FP32/FP16/BF16/INT8/UINT32) según Dtype.

    Retorna: (raw_bytes, scale_bytes_or_None, scale_shape_or_None, group_size).
    """
    dtype = Dtype(dtype)
    if dtype == Dtype.FP32:
        arr = np.ascontiguousarray(w.detach().cpu().float().numpy(), dtype="<f4")
        return arr.tobytes(), None, None, 0
    if dtype in (Dtype.FP16, Dtype.W16_FP16):
        arr = np.ascontiguousarray(w.detach().cpu().half().numpy(), dtype="<f2")
        return arr.tobytes(), None, None, 0
    if dtype == Dtype.BF16:
        arr = w.detach().cpu().to(torch.bfloat16).view(torch.uint16).numpy()
        return np.ascontiguousarray(arr, dtype="<u2").tobytes(), None, None, 0
    if dtype == Dtype.UINT32:
        arr = np.ascontiguousarray(w.detach().cpu().numpy(), dtype="<u4")
        return arr.tobytes(), None, None, 0
    if dtype == Dtype.INT8:
        arr = np.ascontiguousarray(w.detach().cpu().to(torch.int8).numpy(), dtype=np.int8)
        return arr.tobytes(), None, None, 0

    if w.ndim != 2:
        raise ValueError(f"Dtype cuantizado {dtype.name} requiere tensor 2D, recibido shape={tuple(w.shape)}")

    if dtype == Dtype.W8_SYM_PC:
        q_i8, sc_fp16, _ = gptq_quantize(w, None, bits=8)
        raw = np.ascontiguousarray(q_i8.detach().cpu().numpy(), dtype=np.int8).tobytes()
        sc = np.ascontiguousarray(sc_fp16.detach().cpu().numpy(), dtype="<f2").tobytes()
        return raw, sc, tuple(sc_fp16.shape), 0

    if dtype == Dtype.W4_SYM_G64:
        q_i8, sc_fp16, _ = gptq_quantize(w, H, bits=4, group_size=64, lloyd=False, actorder=actorder)
        raw = pack_w4_sym_from_q(q_i8, group_size=64)
        sc = np.ascontiguousarray(sc_fp16.detach().cpu().numpy(), dtype="<f2").tobytes()
        return raw, sc, tuple(sc_fp16.shape), 64

    if dtype == Dtype.W4_SYM_G32:
        q_i8, sc_fp16, _ = gptq_quantize(w, H, bits=4, group_size=32, lloyd=False, actorder=actorder)
        raw = pack_w4_sym_from_q(q_i8, group_size=32)
        sc = np.ascontiguousarray(sc_fp16.detach().cpu().numpy(), dtype="<f2").tobytes()
        return raw, sc, tuple(sc_fp16.shape), 32

    if dtype == Dtype.W2_E8_G64:
        codes_u16, sc_fp16, _ = gptq_e8_quantize(w, H, group_size=64)
        raw = pack_w2_e8_from_codes(codes_u16)
        sc = np.ascontiguousarray(sc_fp16.detach().cpu().numpy(), dtype="<f2").tobytes()
        return raw, sc, tuple(sc_fp16.shape), 64

    if dtype == Dtype.W2_LLOYD_G64:
        idx_u8, sc_fp16, _ = gptq_quantize(w, H, bits=2, group_size=64, lloyd=True, actorder=actorder)
        raw = pack_w2_lloyd_from_idx(idx_u8)
        sc = np.ascontiguousarray(sc_fp16.detach().cpu().numpy(), dtype="<f2").tobytes()
        return raw, sc, tuple(sc_fp16.shape), 64

    if dtype == Dtype.W3_LLOYD_G64:
        idx_u8, sc_fp16, _ = gptq_quantize(w, H, bits=3, group_size=64, lloyd=True, actorder=actorder)
        raw = pack_w3_lloyd_from_idx(idx_u8)
        sc = np.ascontiguousarray(sc_fp16.detach().cpu().numpy(), dtype="<f2").tobytes()
        return raw, sc, tuple(sc_fp16.shape), 64

    raise NotImplementedError(f"pack_tensor no soportado para {dtype}")


def unpack_tensor(
    raw: bytes | memoryview,
    scale_raw: bytes | memoryview | None,
    shape: tuple[int, ...],
    dtype: Dtype,
) -> torch.Tensor:
    """Desempaqueta un tensor desde bytes crudos del .bacodi a torch.Tensor (float32 para cuantizados)."""
    dtype = Dtype(dtype)
    if dtype == Dtype.FP32:
        return torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy().reshape(shape))
    if dtype in (Dtype.FP16, Dtype.W16_FP16):
        return torch.from_numpy(np.frombuffer(raw, dtype="<f2").copy().reshape(shape)).float()
    if dtype == Dtype.BF16:
        u16 = torch.from_numpy(np.frombuffer(raw, dtype="<u2").copy().reshape(shape))
        return u16.view(torch.bfloat16).float()
    if dtype == Dtype.UINT32:
        return torch.from_numpy(np.frombuffer(raw, dtype="<u4").copy().reshape(shape).astype(np.int64))
    if dtype == Dtype.INT8:
        return torch.from_numpy(np.frombuffer(raw, dtype=np.int8).copy().reshape(shape))

    assert len(shape) == 2 and scale_raw is not None
    sh2 = (shape[0], shape[1])
    if dtype == Dtype.W8_SYM_PC:
        q = np.frombuffer(raw, dtype=np.int8).reshape(sh2).astype(np.float32)
        sc = np.frombuffer(scale_raw, dtype="<f2").astype(np.float32).reshape(sh2[0], 1)
        return torch.from_numpy(q * sc)
    if dtype == Dtype.W4_SYM_G64:
        return unpack_w4_sym(raw, scale_raw, sh2, group_size=64)
    if dtype == Dtype.W4_SYM_G32:
        return unpack_w4_sym(raw, scale_raw, sh2, group_size=32)
    if dtype == Dtype.W2_E8_G64:
        return unpack_w2_e8(raw, scale_raw, sh2, group_size=64)
    if dtype == Dtype.W2_LLOYD_G64:
        return unpack_w2_lloyd(raw, scale_raw, sh2)
    if dtype == Dtype.W3_LLOYD_G64:
        return unpack_w3_lloyd(raw, scale_raw, sh2)
    raise NotImplementedError(f"unpack_tensor no soportado para {dtype}")


# ---------------------------------------------------------------------------
# KV-cache INT8 per-token per-head con rotación Hadamard (H256 / H_{head_dim})
# ---------------------------------------------------------------------------

def quant_kv_int8_hadamard(
    t: torch.Tensor,
    h_head: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cuantiza K o V [..., head_dim] en INT8 per-token per-head tras rotar con H_{head_dim}.

    Retorna: (q_i8 [..., head_dim], scale_fp16 [..., 1]) en base rotada H_{head_dim}.
    """
    tf = t.float()
    if h_head is None:
        h_head = hadamard_pow2(tf.shape[-1], dtype=torch.float32, device=tf.device)
    else:
        h_head = h_head.to(device=tf.device, dtype=torch.float32)
    tr = torch.matmul(tf, h_head)
    amax = tr.abs().amax(dim=-1, keepdim=True)
    sc_fp16 = _safe_fp16_scale(amax / 127.0)
    q = torch.round(tr / sc_fp16.float()).clamp(-127.0, 127.0).to(torch.int8)
    return q, sc_fp16


def dequant_kv_int8_hadamard(
    q_i8: torch.Tensor,
    scale_fp16: torch.Tensor,
    h_head: torch.Tensor | None = None,
    unrotate: bool = True,
) -> torch.Tensor:
    """Descuantiza K o V desde INT8 + escala FP16; si unrotate=True deshace H_{head_dim}."""
    tr = q_i8.float() * scale_fp16.float()
    if not unrotate:
        return tr
    if h_head is None:
        h_head = hadamard_pow2(tr.shape[-1], dtype=torch.float32, device=tr.device)
    else:
        h_head = h_head.to(device=tr.device, dtype=torch.float32)
    return torch.matmul(tr, h_head.T)

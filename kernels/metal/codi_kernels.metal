// kernels/metal/codi_kernels.metal — Kernels Apple Silicon Metal (MSL 3.0+) para codi-engine
// Optimizado para Apple GPU (SIMD width = 32, simd_sum/simd_max, threadgroup <= 32 KB,
// Zero-Copy Unified Memory, FP32 residual/norms/GDN-S, simdgroup_half8x8 para prefill W4).

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

// ---------------------------------------------------------------------------
// Structs de parámetros (compartidos 1:1 con src/engine_metal.mm via setBytes)
// ---------------------------------------------------------------------------

struct EmbedParams {
    uint hidden_size;
    uint mode;            // 0 = FP32, 1 = FP16/W16_FP16, 2 = W8_SYM_PC
    uint is_pruned;       // 1 if embed_tokens is [V_act, D] with orig_to_act
    uint num_rows;        // embed_tokens.out_f
    uint full_vocab_size; // length of orig_to_act
    uint batch_size;      // number of tokens B
};

struct RmsNormParams {
    uint  hidden_size;
    float eps;
    uint  has_weight;
    uint  batch_size;
};

struct GemvW4Params {
    uint out_f;
    uint in_f;
    uint group_size;      // 32 or 64
    uint has_bias;
    uint add_residual;
    uint batch_size;      // B tokens (1 for decode, >1 for prefill/verify)
};

struct FusedRmsW4Params {
    uint  out_f;
    uint  in_f;
    uint  group_size;     // 32 or 64
    uint  has_norm_w;
    uint  has_bias;
    uint  add_residual;
    float eps;
};

struct GemvW8Params {
    uint out_f;
    uint in_f;
    uint has_bias;
    uint add_residual;
    uint batch_size;
};

struct GemvFpParams {
    uint out_f;
    uint in_f;
    uint has_bias;
    uint add_residual;
    uint batch_size;
};

struct GemvLloydParams {
    uint out_f;
    uint in_f;
    uint bits;            // 2 or 3
    uint has_bias;
    uint add_residual;
    uint batch_size;
};

struct GdnConvParams {
    uint conv_dim;
    uint conv_k;
    uint has_bias;
    uint batch_size;      // B tokens
    uint qkvz_stride;     // stride in floats between tokens in mixed_qkv (w_qkvz.out_f)
};

struct GdnDeltaParams {
    uint num_k_heads;
    uint num_v_heads;
    uint head_k_dim;
    uint head_v_dim;
    uint batch_size;      // B tokens
    uint conv_dim;        // stride in floats between tokens in conv_out
    uint ab_stride;       // stride in floats between tokens in ab_all (2 * num_v_heads)
};

struct GdnNormParams {
    uint  head_v_dim;
    uint  num_v_heads;
    uint  z_offset;       // conv_dim offset inside each token's qkvz slice
    uint  qkvz_stride;    // w_qkvz.out_f
    uint  had_out_block;
    float eps;
    uint  batch_size;
};

struct QsaPrepParams {
    uint  num_q_heads;
    uint  num_kv_heads;
    uint  head_dim;
    uint  attn_output_gate;
    uint  rotary_dim;
    float rope_theta;
    float eps;
    uint  kv_int8;
    uint  batch_size;
    uint  qkvg_stride;    // w_qkvg.out_f
};

struct QsaDecodeParams {
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint num_splits;
    uint kv_int8;
    uint batch_size;
};

struct QsaReduceParams {
    uint num_q_heads;
    uint head_dim;
    uint num_splits;
    uint has_gate;
    uint had_o_block;
    uint kv_int8;
    uint batch_size;
};

struct MlpParams {
    uint blk;             // had_down_block if do_hadamard != 0, else intermediate_size
    uint intermediate_size;
    uint do_hadamard;
    uint batch_size;
};

struct CodiBridgeParams {
    uint  hidden_size;
    uint  h_outer_dim;
    float eps;
    uint  is_rotated;
    uint  has_gamma;
};

struct Argmax1Params {
    uint vocab_size;
    uint num_blocks;
    uint batch_size;
};

struct Argmax2Params {
    uint num_blocks;
    uint has_act_to_orig;
    uint batch_size;
};

struct ResidualAddParams {
    uint n;
};

// ---------------------------------------------------------------------------
// Constantes Lloyd-Max 2-bit y 3-bit
// ---------------------------------------------------------------------------

constant float LLOYD_2B[4] = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};

constant float LLOYD_3B[8] = {
    -2.1519457f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519457f
};

// ---------------------------------------------------------------------------
// Helpers comunes
// ---------------------------------------------------------------------------

static inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

static inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float softplus_f32(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

static inline float dot4_nibble_pair(uint word, float4 x_lo, float4 x_hi) {
    float4 q_lo = float4(
        float(int(word & 0xFu) - 8),
        float(int((word >> 8u) & 0xFu) - 8),
        float(int((word >> 16u) & 0xFu) - 8),
        float(int((word >> 24u) & 0xFu) - 8)
    );
    float4 q_hi = float4(
        float(int((word >> 4u) & 0xFu) - 8),
        float(int((word >> 12u) & 0xFu) - 8),
        float(int((word >> 20u) & 0xFu) - 8),
        float(int((word >> 28u) & 0xFu) - 8)
    );
    return dot(q_lo, x_lo) + dot(q_hi, x_hi);
}

static inline float dot4_i8(uint word, float4 xv) {
    float4 wv = float4(
        float(int8_t(word & 0xFFu)),
        float(int8_t((word >> 8u) & 0xFFu)),
        float(int8_t((word >> 16u) & 0xFFu)),
        float(int8_t((word >> 24u) & 0xFFu))
    );
    return dot(wv, xv);
}

static inline float4 load_x4_tg(const threadgroup half* s_x, uint base) {
    return float4(float(s_x[base + 0u]), float(s_x[base + 1u]),
                  float(s_x[base + 2u]), float(s_x[base + 3u]));
}

static inline void fwht_tg(threadgroup float* s_vec, uint n, uint tid, uint nt) {
    for (uint len = 1u; len < n; len <<= 1u) {
        uint step = len << 1u;
        for (uint idx = tid; idx < (n >> 1u); idx += nt) {
            uint blk = idx / len;
            uint off = idx - blk * len;
            uint i0 = blk * step + off;
            uint i1 = i0 + len;
            float a = s_vec[i0];
            float b = s_vec[i1];
            s_vec[i0] = a + b;
            s_vec[i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sqrt_n = rsqrt(float(n));
    for (uint i = tid; i < n; i += nt) {
        s_vec[i] *= inv_sqrt_n;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ---------------------------------------------------------------------------
// 1. embed_lookup (1 token o batch B tokens; FP32, FP16/W16_FP16, W8_SYM_PC)
//    Grid: (ceil(D/256), B, 1), TG: (256, 1, 1)
// ---------------------------------------------------------------------------

kernel void embed_lookup(
    device const uint*  embed_u32       [[buffer(0)]],
    device const half*  embed_scales    [[buffer(1)]],
    device const int*   orig_to_act     [[buffer(2)]],
    device const uint*  in_tokens       [[buffer(3)]],
    device float*       out_x           [[buffer(4)]],
    constant EmbedParams& pc            [[buffer(5)]],
    uint2 gid                           [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint t = gid.y;
    if (i >= pc.hidden_size || t >= pc.batch_size) return;

    uint out_idx = t * pc.hidden_size + i;
    uint tok = in_tokens[t];
    uint row = tok;
    if (pc.is_pruned != 0u) {
        int mapped = (tok < pc.full_vocab_size) ? orig_to_act[tok] : -1;
        if (mapped < 0 || uint(mapped) >= pc.num_rows) {
            out_x[out_idx] = 0.0f;
            return;
        }
        row = uint(mapped);
    } else if (row >= pc.num_rows) {
        out_x[out_idx] = 0.0f;
        return;
    }

    if (pc.mode == 0u) {
        uint idx = row * pc.hidden_size + i;
        out_x[out_idx] = as_type<float>(embed_u32[idx]);
    } else if (pc.mode == 1u) {
        uint elem = row * pc.hidden_size + i;
        half2 h = as_type<half2>(embed_u32[elem >> 1u]);
        out_x[out_idx] = float(((elem & 1u) == 0u) ? h.x : h.y);
    } else {
        uint elem = row * pc.hidden_size + i;
        uint word = embed_u32[elem >> 2u];
        int8_t q = int8_t((word >> ((elem & 3u) * 8u)) & 0xFFu);
        float sc = float(embed_scales[row]);
        out_x[out_idx] = float(q) * sc;
    }
}

// ---------------------------------------------------------------------------
// 2. rmsnorm (1 token o batch B tokens; FP32, simd_sum)
//    Grid: (B, 1, 1), TG: (256, 1, 1)
// ---------------------------------------------------------------------------

kernel void rmsnorm(
    device const float4* x4             [[buffer(0)]],
    device const float4* w4             [[buffer(1)]],
    device float4*       out4           [[buffer(2)]],
    constant RmsNormParams& pc          [[buffer(3)]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg_id                          [[simdgroup_index_in_threadgroup]],
    uint t                              [[threadgroup_position_in_grid]]
) {
    if (t >= pc.batch_size) return;
    threadgroup float s_red[8]; // 256 / 32 = 8 simdgroups

    uint d4 = pc.hidden_size >> 2u;
    uint base = t * d4;

    float sum_sq = 0.0f;
    for (uint i = tid; i < d4; i += 256u) {
        float4 v = x4[base + i];
        sum_sq += dot(v, v);
    }

    float sg = simd_sum(sum_sq);
    if (lane == 0u) s_red[sg_id] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float tot = 0.0f;
        for (uint s = 0u; s < 8u; ++s) tot += s_red[s];
        s_red[0] = rsqrt(tot / float(pc.hidden_size) + pc.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rrms = s_red[0];
    if (pc.has_weight != 0u) {
        for (uint i = tid; i < d4; i += 256u) {
            out4[base + i] = x4[base + i] * rrms * w4[i];
        }
    } else {
        for (uint i = tid; i < d4; i += 256u) {
            out4[base + i] = x4[base + i] * rrms;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. rmsnorm_hadamard_w4_matvec (Fused RMSNorm + W4_SYM_G32/G64 GEMV, B=1)
//    Evita escribir/leer x_norm en DRAM cuando la capa usa W4 directamente!
//    Grid: (ceil(out_f/8), 1, 1), TG: (32, 8, 1) -> 20.1 KB threadgroup
// ---------------------------------------------------------------------------

static inline float4 load_norm_x4(device const float4* x_res4,
                                  device const float4* norm_w4,
                                  uint idx, float rrms, uint has_norm_w) {
    float4 v = x_res4[idx] * rrms;
    if (has_norm_w != 0u) v *= norm_w4[idx];
    return v;
}

kernel void rmsnorm_hadamard_w4_matvec(
    device const float4* x_res4         [[buffer(0)]],
    device const float4* norm_w4        [[buffer(1)]],
    device const uint4*  w128           [[buffer(2)]],
    device const half*   scales         [[buffer(3)]],
    device const float*  bias           [[buffer(4)]],
    device float*        y              [[buffer(5)]],
    constant FusedRmsW4Params& pc       [[buffer(6)]],
    uint2 lid                           [[thread_position_in_threadgroup]],
    uint  wg_x                          [[threadgroup_position_in_grid]]
) {
    uint tx  = lid.x; // 0..31 (1 simdgroup = 1 row)
    uint ty  = lid.y; // 0..7
    uint tid = ty * 32u + tx;
    uint row = wg_x * 8u + ty;

    threadgroup half  s_x[10240]; // 20 KB (covers in_f up to 10240)
    threadgroup float s_red[8];

    // 1. Compute RMSNorm of x_res and cache normalized vector in s_x (FP16)
    uint n_x4 = pc.in_f >> 2u;
    float sum_sq = 0.0f;
    for (uint i = tid; i < n_x4; i += 256u) {
        float4 v = x_res4[i];
        sum_sq += dot(v, v);
    }
    float sg = simd_sum(sum_sq);
    if (tx == 0u) s_red[ty] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float tot = 0.0f;
        for (uint s = 0u; s < 8u; ++s) tot += s_red[s];
        s_red[0] = rsqrt(tot / float(pc.in_f) + pc.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rrms = s_red[0];
    bool use_tg = (pc.in_f <= 10240u);
    if (use_tg) {
        for (uint i = tid; i < n_x4; i += 256u) {
            float4 v = x_res4[i] * rrms;
            if (pc.has_norm_w != 0u) v *= norm_w4[i];
            uint b = i << 2u;
            s_x[b + 0u] = half(v.x);
            s_x[b + 1u] = half(v.y);
            s_x[b + 2u] = half(v.z);
            s_x[b + 3u] = half(v.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. W4 GEMV (G=32 or G=64)
    float acc = 0.0f;
    if (row < pc.out_f) {
        uint n_u4 = pc.in_f >> 5u; // 16 B = 32 weights
        uint row_w_base = row * n_u4;
        if (pc.group_size == 32u) {
            uint row_s_base = row * n_u4;
            for (uint g = tx; g < n_u4; g += 32u) {
                uint4 w4 = w128[row_w_base + g];
                float sc = float(scales[row_s_base + g]);
                float p;
                if (use_tg) {
                    uint xb = g << 5u;
                    p  = dot4_nibble_pair(w4.x, load_x4_tg(s_x, xb + 0u),  load_x4_tg(s_x, xb + 16u));
                    p += dot4_nibble_pair(w4.y, load_x4_tg(s_x, xb + 4u),  load_x4_tg(s_x, xb + 20u));
                    p += dot4_nibble_pair(w4.z, load_x4_tg(s_x, xb + 8u),  load_x4_tg(s_x, xb + 24u));
                    p += dot4_nibble_pair(w4.w, load_x4_tg(s_x, xb + 12u), load_x4_tg(s_x, xb + 28u));
                } else {
                    uint xb = g << 3u;
                    p  = dot4_nibble_pair(w4.x, load_norm_x4(x_res4, norm_w4, xb + 0u, rrms, pc.has_norm_w),
                                                load_norm_x4(x_res4, norm_w4, xb + 4u, rrms, pc.has_norm_w));
                    p += dot4_nibble_pair(w4.y, load_norm_x4(x_res4, norm_w4, xb + 1u, rrms, pc.has_norm_w),
                                                load_norm_x4(x_res4, norm_w4, xb + 5u, rrms, pc.has_norm_w));
                    p += dot4_nibble_pair(w4.z, load_norm_x4(x_res4, norm_w4, xb + 2u, rrms, pc.has_norm_w),
                                                load_norm_x4(x_res4, norm_w4, xb + 6u, rrms, pc.has_norm_w));
                    p += dot4_nibble_pair(w4.w, load_norm_x4(x_res4, norm_w4, xb + 3u, rrms, pc.has_norm_w),
                                                load_norm_x4(x_res4, norm_w4, xb + 7u, rrms, pc.has_norm_w));
                }
                acc = fma(p, sc, acc);
            }
        } else {
            uint n_groups = pc.in_f >> 6u;
            uint row_s_base = row * n_groups;
            for (uint idx = tx; idx < n_u4; idx += 32u) {
                uint4 w4 = w128[row_w_base + idx];
                uint g = idx >> 1u;
                uint half_sel = idx & 1u;
                float sc = float(scales[row_s_base + g]);
                float p;
                if (use_tg) {
                    uint xb = (g << 6u) + (half_sel << 4u);
                    p  = dot4_nibble_pair(w4.x, load_x4_tg(s_x, xb + 0u),  load_x4_tg(s_x, xb + 32u));
                    p += dot4_nibble_pair(w4.y, load_x4_tg(s_x, xb + 4u),  load_x4_tg(s_x, xb + 36u));
                    p += dot4_nibble_pair(w4.z, load_x4_tg(s_x, xb + 8u),  load_x4_tg(s_x, xb + 40u));
                    p += dot4_nibble_pair(w4.w, load_x4_tg(s_x, xb + 12u), load_x4_tg(s_x, xb + 44u));
                } else {
                    uint xb = (g << 4u) + (half_sel << 2u);
                    p  = dot4_nibble_pair(w4.x, load_norm_x4(x_res4, norm_w4, xb + 0u, rrms, pc.has_norm_w),
                                                load_norm_x4(x_res4, norm_w4, xb + 8u, rrms, pc.has_norm_w));
                    p += dot4_nibble_pair(w4.y, load_norm_x4(x_res4, norm_w4, xb + 1u, rrms, pc.has_norm_w),
                                                load_norm_x4(x_res4, norm_w4, xb + 9u, rrms, pc.has_norm_w));
                    p += dot4_nibble_pair(w4.z, load_norm_x4(x_res4, norm_w4, xb + 2u, rrms, pc.has_norm_w),
                                                load_norm_x4(x_res4, norm_w4, xb + 10u, rrms, pc.has_norm_w));
                    p += dot4_nibble_pair(w4.w, load_norm_x4(x_res4, norm_w4, xb + 3u, rrms, pc.has_norm_w),
                                                load_norm_x4(x_res4, norm_w4, xb + 11u, rrms, pc.has_norm_w));
                }
                acc = fma(p, sc, acc);
            }
        }
    }

    float tot = simd_sum(acc);
    if (tx == 0u && row < pc.out_f) {
        if (pc.has_bias != 0u) tot += bias[row];
        y[row] = (pc.add_residual != 0u) ? (y[row] + tot) : tot;
    }
}

// ---------------------------------------------------------------------------
// 4. w4_matvec (Canonical W4_SYM_G32 / W4_SYM_G64, B=1 decode)
//    Grid: (ceil(out_f/8), 1, 1), TG: (32, 8, 1) -> 20 KB threadgroup
// ---------------------------------------------------------------------------

kernel void w4_matvec(
    device const float4* x4             [[buffer(0)]],
    device const uint4*  w128           [[buffer(1)]],
    device const half*   scales         [[buffer(2)]],
    device const float*  bias           [[buffer(3)]],
    device float*        y              [[buffer(4)]],
    constant GemvW4Params& pc           [[buffer(5)]],
    uint2 lid                           [[thread_position_in_threadgroup]],
    uint  wg_x                          [[threadgroup_position_in_grid]]
) {
    uint tx  = lid.x; // 0..31
    uint ty  = lid.y; // 0..7
    uint tid = ty * 32u + tx;
    uint row = wg_x * 8u + ty;

    threadgroup half s_x[10240]; // 20 KB (8x reuse across 8 rows/TG)
    uint n_x4 = pc.in_f >> 2u;
    bool use_tg = (pc.in_f <= 10240u);
    if (use_tg) {
        for (uint i = tid; i < n_x4; i += 256u) {
            float4 v = x4[i];
            uint b = i << 2u;
            s_x[b + 0u] = half(v.x);
            s_x[b + 1u] = half(v.y);
            s_x[b + 2u] = half(v.z);
            s_x[b + 3u] = half(v.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float acc = 0.0f;
    if (row < pc.out_f) {
        uint n_u4 = pc.in_f >> 5u;
        uint row_w_base = row * n_u4;
        if (pc.group_size == 32u) {
            uint row_s_base = row * n_u4;
            for (uint g = tx; g < n_u4; g += 32u) {
                uint4 w4 = w128[row_w_base + g];
                float sc = float(scales[row_s_base + g]);
                float p;
                if (use_tg) {
                    uint xb = g << 5u;
                    p  = dot4_nibble_pair(w4.x, load_x4_tg(s_x, xb + 0u),  load_x4_tg(s_x, xb + 16u));
                    p += dot4_nibble_pair(w4.y, load_x4_tg(s_x, xb + 4u),  load_x4_tg(s_x, xb + 20u));
                    p += dot4_nibble_pair(w4.z, load_x4_tg(s_x, xb + 8u),  load_x4_tg(s_x, xb + 24u));
                    p += dot4_nibble_pair(w4.w, load_x4_tg(s_x, xb + 12u), load_x4_tg(s_x, xb + 28u));
                } else {
                    uint xb = g << 3u;
                    p  = dot4_nibble_pair(w4.x, x4[xb + 0u], x4[xb + 4u]);
                    p += dot4_nibble_pair(w4.y, x4[xb + 1u], x4[xb + 5u]);
                    p += dot4_nibble_pair(w4.z, x4[xb + 2u], x4[xb + 6u]);
                    p += dot4_nibble_pair(w4.w, x4[xb + 3u], x4[xb + 7u]);
                }
                acc = fma(p, sc, acc);
            }
        } else {
            uint n_groups = pc.in_f >> 6u;
            uint row_s_base = row * n_groups;
            for (uint idx = tx; idx < n_u4; idx += 32u) {
                uint4 w4 = w128[row_w_base + idx];
                uint g = idx >> 1u;
                uint half_sel = idx & 1u;
                float sc = float(scales[row_s_base + g]);
                float p;
                if (use_tg) {
                    uint xb = (g << 6u) + (half_sel << 4u);
                    p  = dot4_nibble_pair(w4.x, load_x4_tg(s_x, xb + 0u),  load_x4_tg(s_x, xb + 32u));
                    p += dot4_nibble_pair(w4.y, load_x4_tg(s_x, xb + 4u),  load_x4_tg(s_x, xb + 36u));
                    p += dot4_nibble_pair(w4.z, load_x4_tg(s_x, xb + 8u),  load_x4_tg(s_x, xb + 40u));
                    p += dot4_nibble_pair(w4.w, load_x4_tg(s_x, xb + 12u), load_x4_tg(s_x, xb + 44u));
                } else {
                    uint xb = (g << 4u) + (half_sel << 2u);
                    p  = dot4_nibble_pair(w4.x, x4[xb + 0u], x4[xb + 8u]);
                    p += dot4_nibble_pair(w4.y, x4[xb + 1u], x4[xb + 9u]);
                    p += dot4_nibble_pair(w4.z, x4[xb + 2u], x4[xb + 10u]);
                    p += dot4_nibble_pair(w4.w, x4[xb + 3u], x4[xb + 11u]);
                }
                acc = fma(p, sc, acc);
            }
        }
    }

    float tot = simd_sum(acc);
    if (tx == 0u && row < pc.out_f) {
        if (pc.has_bias != 0u) tot += bias[row];
        y[row] = (pc.add_residual != 0u) ? (y[row] + tot) : tot;
    }
}

// ---------------------------------------------------------------------------
// 4b. w4_gemm_batch (Register-tiled batched W4 GEMM for B in 1..16)
//     Reads each weight uint4 ONCE and amortizes across up to 8 tokens/tile!
//     Grid: (ceil(out_f/4), ceil(B/8), 1), TG: (32, 4, 1) -> 0 B threadgroup
// ---------------------------------------------------------------------------

kernel void w4_gemm_batch(
    device const float4* x4             [[buffer(0)]],
    device const uint4*  w128           [[buffer(1)]],
    device const half*   scales         [[buffer(2)]],
    device const float*  bias           [[buffer(3)]],
    device float*        y              [[buffer(4)]],
    constant GemvW4Params& pc           [[buffer(5)]],
    uint2 lid                           [[thread_position_in_threadgroup]],
    uint2 wg                            [[threadgroup_position_in_grid]]
) {
    uint tx  = lid.x; // 0..31
    uint ty  = lid.y; // 0..3
    uint row = wg.x * 4u + ty;
    uint t0  = wg.y * 8u;
    uint tn  = min(8u, pc.batch_size - t0);
    if (t0 >= pc.batch_size) return;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint n_x4 = pc.in_f >> 2u;

    if (row < pc.out_f) {
        uint n_u4 = pc.in_f >> 5u;
        uint row_w_base = row * n_u4;
        if (pc.group_size == 32u) {
            uint row_s_base = row * n_u4;
            for (uint g = tx; g < n_u4; g += 32u) {
                uint4 w4 = w128[row_w_base + g];
                float sc = float(scales[row_s_base + g]);
                uint xb = g << 3u;
                for (uint bt = 0u; bt < tn; ++bt) {
                    uint x_off = (t0 + bt) * n_x4 + xb;
                    float p  = dot4_nibble_pair(w4.x, x4[x_off + 0u], x4[x_off + 4u]);
                    p       += dot4_nibble_pair(w4.y, x4[x_off + 1u], x4[x_off + 5u]);
                    p       += dot4_nibble_pair(w4.z, x4[x_off + 2u], x4[x_off + 6u]);
                    p       += dot4_nibble_pair(w4.w, x4[x_off + 3u], x4[x_off + 7u]);
                    acc[bt] = fma(p, sc, acc[bt]);
                }
            }
        } else {
            uint n_groups = pc.in_f >> 6u;
            uint row_s_base = row * n_groups;
            for (uint idx = tx; idx < n_u4; idx += 32u) {
                uint4 w4 = w128[row_w_base + idx];
                uint g = idx >> 1u;
                uint half_sel = idx & 1u;
                float sc = float(scales[row_s_base + g]);
                uint xb = (g << 4u) + (half_sel << 2u);
                for (uint bt = 0u; bt < tn; ++bt) {
                    uint x_off = (t0 + bt) * n_x4 + xb;
                    float p  = dot4_nibble_pair(w4.x, x4[x_off + 0u], x4[x_off + 8u]);
                    p       += dot4_nibble_pair(w4.y, x4[x_off + 1u], x4[x_off + 9u]);
                    p       += dot4_nibble_pair(w4.z, x4[x_off + 2u], x4[x_off + 10u]);
                    p       += dot4_nibble_pair(w4.w, x4[x_off + 3u], x4[x_off + 11u]);
                    acc[bt] = fma(p, sc, acc[bt]);
                }
            }
        }
    }

    float b_val = (pc.has_bias != 0u && row < pc.out_f) ? bias[row] : 0.0f;
    for (uint bt = 0u; bt < tn; ++bt) {
        float tot = simd_sum(acc[bt]);
        if (tx == 0u && row < pc.out_f) {
            tot += b_val;
            uint y_idx = (t0 + bt) * pc.out_f + row;
            y[y_idx] = (pc.add_residual != 0u) ? (y[y_idx] + tot) : tot;
        }
    }
}

// ---------------------------------------------------------------------------
// 4c. w4_gemm_simdgroup (Hardware simdgroup_half8x8 -> simdgroup_float8x8)
//     Usado en prefill cuando B >= 8, out_f % 8 == 0, in_f % 64 == 0.
//     Tile por TG: 32 rows (4 simdgroups x 8) x 8 tokens x BK=32 (5 KB TGEM!)
//     Grid: (ceil(out_f/32), ceil(B/8), 1), TG: (32, 4, 1)
// ---------------------------------------------------------------------------

kernel void w4_gemm_simdgroup(
    device const float*  x              [[buffer(0)]],
    device const uint4*  w128           [[buffer(1)]],
    device const half*   scales         [[buffer(2)]],
    device const float*  bias           [[buffer(3)]],
    device float*        y              [[buffer(4)]],
    constant GemvW4Params& pc           [[buffer(5)]],
    uint2 lid                           [[thread_position_in_threadgroup]],
    uint2 wg                            [[threadgroup_position_in_grid]]
) {
    uint tx  = lid.x; // 0..31 (lane in simdgroup)
    uint sg  = lid.y; // 0..3  (4 simdgroups -> 32 output rows)
    uint tid = sg * 32u + tx;

    uint row_tg = wg.x * 32u;
    uint t0     = wg.y * 8u;
    if (row_tg >= pc.out_f || t0 >= pc.batch_size) return;

    threadgroup half  s_W[32 * 32]; // 2 KB: 32 rows x 32 cols
    threadgroup half  s_X[32 * 8];  // 512 B: 32 cols x 8 tokens
    threadgroup float s_C[32 * 8];  // 1 KB: 32 rows x 8 tokens

    simdgroup_float8x8 c_frag = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint n_u4 = pc.in_f >> 5u; // 32 weights per uint4
    uint n_groups = (pc.group_size == 32u) ? n_u4 : (pc.in_f >> 6u);

    for (uint k_blk = 0u; k_blk < n_u4; ++k_blk) {
        // 1. Cooperative load of s_X[32][8] (256 elements, 128 threads -> 2 elems/thread)
        for (uint e = tid; e < 256u; e += 128u) {
            uint k_local = e >> 3u; // 0..31
            uint bt      = e & 7u;  // 0..7
            uint tok_idx = t0 + bt;
            float xv = (tok_idx < pc.batch_size) ? x[tok_idx * pc.in_f + (k_blk << 5u) + k_local] : 0.0f;
            s_X[e] = half(xv);
        }

        // 2. Cooperative dequant of s_W[32][32] (32 rows x 32 weights = 1024 halfs)
        //    Each threadgroup has 128 threads = 32 rows x 4 uint32 words!
        uint r_loc = tid >> 2u;     // 0..31
        uint w_loc = tid & 3u;      // 0..3 (4 uint32 words per uint4)
        uint row   = row_tg + r_loc;
        if (row < pc.out_f) {
            if (pc.group_size == 32u) {
                uint4 w4 = w128[row * n_u4 + k_blk];
                float sc = float(scales[row * n_groups + k_blk]);
                uint ww = (w_loc == 0u) ? w4.x : ((w_loc == 1u) ? w4.y : ((w_loc == 2u) ? w4.z : w4.w));
                uint base_lo = r_loc * 32u + (w_loc << 2u);
                uint base_hi = base_lo + 16u;
                s_W[base_lo + 0u] = half(float(int(ww & 0xFu) - 8) * sc);
                s_W[base_lo + 1u] = half(float(int((ww >> 8u) & 0xFu) - 8) * sc);
                s_W[base_lo + 2u] = half(float(int((ww >> 16u) & 0xFu) - 8) * sc);
                s_W[base_lo + 3u] = half(float(int((ww >> 24u) & 0xFu) - 8) * sc);
                s_W[base_hi + 0u] = half(float(int((ww >> 4u) & 0xFu) - 8) * sc);
                s_W[base_hi + 1u] = half(float(int((ww >> 12u) & 0xFu) - 8) * sc);
                s_W[base_hi + 2u] = half(float(int((ww >> 20u) & 0xFu) - 8) * sc);
                s_W[base_hi + 3u] = half(float(int((ww >> 28u) & 0xFu) - 8) * sc);
            } else {
                uint g = k_blk >> 1u;
                uint half_sel = k_blk & 1u;
                uint4 w_a = w128[row * n_u4 + (g << 1u) + 0u];
                uint4 w_b = w128[row * n_u4 + (g << 1u) + 1u];
                float sc = float(scales[row * n_groups + g]);
                uint wa = (w_loc == 0u) ? w_a.x : ((w_loc == 1u) ? w_a.y : ((w_loc == 2u) ? w_a.z : w_a.w));
                uint wb = (w_loc == 0u) ? w_b.x : ((w_loc == 1u) ? w_b.y : ((w_loc == 2u) ? w_b.z : w_b.w));
                uint shift = half_sel << 2u; // 0 for lo, 4 for hi
                uint base_a = r_loc * 32u + (w_loc << 2u);
                uint base_b = base_a + 16u;
                s_W[base_a + 0u] = half(float(int((wa >> (0u  + shift)) & 0xFu) - 8) * sc);
                s_W[base_a + 1u] = half(float(int((wa >> (8u  + shift)) & 0xFu) - 8) * sc);
                s_W[base_a + 2u] = half(float(int((wa >> (16u + shift)) & 0xFu) - 8) * sc);
                s_W[base_a + 3u] = half(float(int((wa >> (24u + shift)) & 0xFu) - 8) * sc);
                s_W[base_b + 0u] = half(float(int((wb >> (0u  + shift)) & 0xFu) - 8) * sc);
                s_W[base_b + 1u] = half(float(int((wb >> (8u  + shift)) & 0xFu) - 8) * sc);
                s_W[base_b + 2u] = half(float(int((wb >> (16u + shift)) & 0xFu) - 8) * sc);
                s_W[base_b + 3u] = half(float(int((wb >> (24u + shift)) & 0xFu) - 8) * sc);
            }
        } else {
            uint base_lo = r_loc * 32u + (w_loc << 2u);
            for (uint j = 0u; j < 4u; ++j) {
                s_W[base_lo + j] = half(0.0f);
                s_W[base_lo + 16u + j] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. 4x simdgroup_multiply_accumulate over K=32 (4 chunks of 8)
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a_frag;
            simdgroup_half8x8 b_frag;
            simdgroup_load(a_frag, &s_W[sg * 8u * 32u + ks], 32);
            simdgroup_load(b_frag, &s_X[ks * 8u], 8);
            simdgroup_multiply_accumulate(c_frag, a_frag, b_frag, c_frag);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c_frag, &s_C[sg * 64u], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < 256u; e += 128u) {
        uint r_loc = e >> 3u;
        uint bt    = e & 7u;
        uint row   = row_tg + r_loc;
        uint tok   = t0 + bt;
        if (row < pc.out_f && tok < pc.batch_size) {
            float val = s_C[e];
            if (pc.has_bias != 0u) val += bias[row];
            uint y_idx = tok * pc.out_f + row;
            y[y_idx] = (pc.add_residual != 0u) ? (y[y_idx] + val) : val;
        }
    }
}

// ---------------------------------------------------------------------------
// 5. w2_e8_matvec & w2_e8_gemm_batch (Retículo E8P 2-bit, group_size=64)
//    4 KB E8 codebook in threadgroup memory -> 1 uint4 = 64 weights
// ---------------------------------------------------------------------------

static inline float dot8_e8_f4(uint code16, const threadgroup uint4* s_cb,
                               device const float4* x4, uint xb_v4) {
    uint cb_idx = code16 & 0xFFu;
    uint s = code16 >> 8u;
    uint4 c = s_cb[cb_idx];
    uint m0 = ((s & 0x01u) << 15u) | ((s & 0x02u) << 30u);
    uint m1 = ((s & 0x04u) << 13u) | ((s & 0x08u) << 28u);
    uint m2 = ((s & 0x10u) << 11u) | ((s & 0x20u) << 26u);
    uint m3 = ((s & 0x40u) << 9u)  | ((s & 0x80u) << 24u);
    float4 xa = x4[xb_v4 + 0u];
    float4 xb = x4[xb_v4 + 1u];
    float d = dot(float2(as_type<half2>(c.x ^ m0)), xa.xy);
    d += dot(float2(as_type<half2>(c.y ^ m1)), xa.zw);
    d += dot(float2(as_type<half2>(c.z ^ m2)), xb.xy);
    d += dot(float2(as_type<half2>(c.w ^ m3)), xb.zw);
    return d;
}

kernel void w2_e8_matvec(
    device const float4* x4             [[buffer(0)]],
    device const uint4*  w128           [[buffer(1)]],
    device const half*   scales         [[buffer(2)]],
    device const float*  bias           [[buffer(3)]],
    device float*        y              [[buffer(4)]],
    constant uint4*      cb_u4          [[buffer(5)]],
    constant GemvFpParams& pc           [[buffer(6)]],
    uint2 lid                           [[thread_position_in_threadgroup]],
    uint  wg_x                          [[threadgroup_position_in_grid]]
) {
    uint tx  = lid.x; // 0..31
    uint ty  = lid.y; // 0..7
    uint tid = ty * 32u + tx;

    threadgroup uint4 s_cb[256]; // 4 KB
    s_cb[tid] = cb_u4[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = wg_x * 8u + ty;
    float acc = 0.0f;
    if (row < pc.out_f) {
        uint n_groups = pc.in_f >> 6u;
        uint row_base = row * n_groups;
        for (uint g = tx; g < n_groups; g += 32u) {
            uint4 blk = w128[row_base + g];
            float sc = float(scales[row_base + g]);
            uint xb = g << 4u;
            float p = dot8_e8_f4(blk.x & 0xFFFFu, s_cb, x4, xb + 0u)
                    + dot8_e8_f4(blk.x >> 16u,    s_cb, x4, xb + 2u)
                    + dot8_e8_f4(blk.y & 0xFFFFu, s_cb, x4, xb + 4u)
                    + dot8_e8_f4(blk.y >> 16u,    s_cb, x4, xb + 6u)
                    + dot8_e8_f4(blk.z & 0xFFFFu, s_cb, x4, xb + 8u)
                    + dot8_e8_f4(blk.z >> 16u,    s_cb, x4, xb + 10u)
                    + dot8_e8_f4(blk.w & 0xFFFFu, s_cb, x4, xb + 12u)
                    + dot8_e8_f4(blk.w >> 16u,    s_cb, x4, xb + 14u);
            acc = fma(p, sc, acc);
        }
    }

    float tot = simd_sum(acc);
    if (tx == 0u && row < pc.out_f) {
        if (pc.has_bias != 0u) tot += bias[row];
        y[row] = (pc.add_residual != 0u) ? (y[row] + tot) : tot;
    }
}

kernel void w2_e8_gemm_batch(
    device const float4* x4             [[buffer(0)]],
    device const uint4*  w128           [[buffer(1)]],
    device const half*   scales         [[buffer(2)]],
    device const float*  bias           [[buffer(3)]],
    device float*        y              [[buffer(4)]],
    constant uint4*      cb_u4          [[buffer(5)]],
    constant GemvFpParams& pc           [[buffer(6)]],
    uint2 lid                           [[thread_position_in_threadgroup]],
    uint2 wg                            [[threadgroup_position_in_grid]]
) {
    uint tx  = lid.x;
    uint ty  = lid.y; // 0..3
    uint tid = ty * 32u + tx;

    threadgroup uint4 s_cb[256]; // 4 KB
    s_cb[tid]        = cb_u4[tid];
    s_cb[tid + 128u] = cb_u4[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = wg.x * 4u + ty;
    uint t0  = wg.y * 8u;
    uint tn  = min(8u, pc.batch_size - t0);
    if (t0 >= pc.batch_size) return;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint n_x4 = pc.in_f >> 2u;

    if (row < pc.out_f) {
        uint n_groups = pc.in_f >> 6u;
        uint row_base = row * n_groups;
        for (uint g = tx; g < n_groups; g += 32u) {
            uint4 blk = w128[row_base + g];
            float sc = float(scales[row_base + g]);
            uint xb = g << 4u;
            for (uint bt = 0u; bt < tn; ++bt) {
                uint xo = (t0 + bt) * n_x4 + xb;
                float p = dot8_e8_f4(blk.x & 0xFFFFu, s_cb, x4, xo + 0u)
                        + dot8_e8_f4(blk.x >> 16u,    s_cb, x4, xo + 2u)
                        + dot8_e8_f4(blk.y & 0xFFFFu, s_cb, x4, xo + 4u)
                        + dot8_e8_f4(blk.y >> 16u,    s_cb, x4, xo + 6u)
                        + dot8_e8_f4(blk.z & 0xFFFFu, s_cb, x4, xo + 8u)
                        + dot8_e8_f4(blk.z >> 16u,    s_cb, x4, xo + 10u)
                        + dot8_e8_f4(blk.w & 0xFFFFu, s_cb, x4, xo + 12u)
                        + dot8_e8_f4(blk.w >> 16u,    s_cb, x4, xo + 14u);
                acc[bt] = fma(p, sc, acc[bt]);
            }
        }
    }

    float b_val = (pc.has_bias != 0u && row < pc.out_f) ? bias[row] : 0.0f;
    for (uint bt = 0u; bt < tn; ++bt) {
        float tot = simd_sum(acc[bt]);
        if (tx == 0u && row < pc.out_f) {
            tot += b_val;
            uint y_idx = (t0 + bt) * pc.out_f + row;
            y[y_idx] = (pc.add_residual != 0u) ? (y[y_idx] + tot) : tot;
        }
    }
}

// ---------------------------------------------------------------------------
// 6. w3_lloyd_matvec & w3_lloyd_gemm_batch (W2_LLOYD_G64 / W3_LLOYD_G64)
// ---------------------------------------------------------------------------

kernel void w3_lloyd_matvec(
    device const float4* x4             [[buffer(0)]],
    device const uint*   w_u32          [[buffer(1)]],
    device const half*   scales         [[buffer(2)]],
    device const float*  bias           [[buffer(3)]],
    device float*        y              [[buffer(4)]],
    constant GemvLloydParams& pc        [[buffer(5)]],
    uint2 lid                           [[thread_position_in_threadgroup]],
    uint2 wg                            [[threadgroup_position_in_grid]]
) {
    uint tx  = lid.x; // 0..31
    uint ty  = lid.y; // 0..7 (when B=1) or 0..3 (batched)
    uint rows_per_tg = (pc.batch_size == 1u) ? 8u : 4u;
    uint row = wg.x * rows_per_tg + ty;
    uint t0  = wg.y * 8u;
    uint tn  = min(8u, pc.batch_size - t0);
    if (t0 >= pc.batch_size) return;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint n_x4 = pc.in_f >> 2u;

    if (row < pc.out_f) {
        uint n_groups = pc.in_f >> 6u;
        uint words_per_g = (pc.bits == 3u) ? 6u : 4u;
        uint row_w_base = row * n_groups * words_per_g;
        uint row_s_base = row * n_groups;

        for (uint g = tx; g < n_groups; g += 32u) {
            float sc = float(scales[row_s_base + g]);
            uint g_base = row_w_base + g * words_per_g;

            if (pc.bits == 2u) {
                for (uint w = 0u; w < 4u; ++w) {
                    uint lw = w_u32[g_base + w];
                    uint b0 = lw & 0xFFu;
                    uint b1 = (lw >> 8u) & 0xFFu;
                    uint b2 = (lw >> 16u) & 0xFFu;
                    uint b3 = (lw >> 24u) & 0xFFu;
                    float4 v0 = float4(LLOYD_2B[b0 & 3u], LLOYD_2B[b1 & 3u], LLOYD_2B[b2 & 3u], LLOYD_2B[b3 & 3u]);
                    float4 v1 = float4(LLOYD_2B[(b0 >> 2u) & 3u], LLOYD_2B[(b1 >> 2u) & 3u], LLOYD_2B[(b2 >> 2u) & 3u], LLOYD_2B[(b3 >> 2u) & 3u]);
                    float4 v2 = float4(LLOYD_2B[(b0 >> 4u) & 3u], LLOYD_2B[(b1 >> 4u) & 3u], LLOYD_2B[(b2 >> 4u) & 3u], LLOYD_2B[(b3 >> 4u) & 3u]);
                    float4 v3 = float4(LLOYD_2B[(b0 >> 6u) & 3u], LLOYD_2B[(b1 >> 6u) & 3u], LLOYD_2B[(b2 >> 6u) & 3u], LLOYD_2B[(b3 >> 6u) & 3u]);
                    uint xb = (g << 4u) + w;
                    for (uint bt = 0u; bt < tn; ++bt) {
                        uint xo = (t0 + bt) * n_x4 + xb;
                        float p = dot(v0, x4[xo + 0u]) + dot(v1, x4[xo + 4u]) + dot(v2, x4[xo + 8u]) + dot(v3, x4[xo + 12u]);
                        acc[bt] = fma(p, sc, acc[bt]);
                    }
                }
            } else {
                uint hi0 = w_u32[g_base + 4u];
                uint hi1 = w_u32[g_base + 5u];
                for (uint w = 0u; w < 4u; ++w) {
                    uint lw = w_u32[g_base + w];
                    uint sh0 = w << 2u;
                    uint sh1 = sh0 + 16u;
                    uint b0 = lw & 0xFFu;
                    uint b1 = (lw >> 8u) & 0xFFu;
                    uint b2 = (lw >> 16u) & 0xFFu;
                    uint b3 = (lw >> 24u) & 0xFFu;
                    float4 v0 = float4(
                        LLOYD_3B[(b0 & 3u) | (((hi0 >> (sh0 + 0u)) & 1u) << 2u)],
                        LLOYD_3B[(b1 & 3u) | (((hi0 >> (sh0 + 1u)) & 1u) << 2u)],
                        LLOYD_3B[(b2 & 3u) | (((hi0 >> (sh0 + 2u)) & 1u) << 2u)],
                        LLOYD_3B[(b3 & 3u) | (((hi0 >> (sh0 + 3u)) & 1u) << 2u)]
                    );
                    float4 v1 = float4(
                        LLOYD_3B[((b0 >> 2u) & 3u) | (((hi0 >> (sh1 + 0u)) & 1u) << 2u)],
                        LLOYD_3B[((b1 >> 2u) & 3u) | (((hi0 >> (sh1 + 1u)) & 1u) << 2u)],
                        LLOYD_3B[((b2 >> 2u) & 3u) | (((hi0 >> (sh1 + 2u)) & 1u) << 2u)],
                        LLOYD_3B[((b3 >> 2u) & 3u) | (((hi0 >> (sh1 + 3u)) & 1u) << 2u)]
                    );
                    float4 v2 = float4(
                        LLOYD_3B[((b0 >> 4u) & 3u) | (((hi1 >> (sh0 + 0u)) & 1u) << 2u)],
                        LLOYD_3B[((b1 >> 4u) & 3u) | (((hi1 >> (sh0 + 1u)) & 1u) << 2u)],
                        LLOYD_3B[((b2 >> 4u) & 3u) | (((hi1 >> (sh0 + 2u)) & 1u) << 2u)],
                        LLOYD_3B[((b3 >> 4u) & 3u) | (((hi1 >> (sh0 + 3u)) & 1u) << 2u)]
                    );
                    float4 v3 = float4(
                        LLOYD_3B[((b0 >> 6u) & 3u) | (((hi1 >> (sh1 + 0u)) & 1u) << 2u)],
                        LLOYD_3B[((b1 >> 6u) & 3u) | (((hi1 >> (sh1 + 1u)) & 1u) << 2u)],
                        LLOYD_3B[((b2 >> 6u) & 3u) | (((hi1 >> (sh1 + 2u)) & 1u) << 2u)],
                        LLOYD_3B[((b3 >> 6u) & 3u) | (((hi1 >> (sh1 + 3u)) & 1u) << 2u)]
                    );
                    uint xb = (g << 4u) + w;
                    for (uint bt = 0u; bt < tn; ++bt) {
                        uint xo = (t0 + bt) * n_x4 + xb;
                        float p = dot(v0, x4[xo + 0u]) + dot(v1, x4[xo + 4u]) + dot(v2, x4[xo + 8u]) + dot(v3, x4[xo + 12u]);
                        acc[bt] = fma(p, sc, acc[bt]);
                    }
                }
            }
        }
    }

    float b_val = (pc.has_bias != 0u && row < pc.out_f) ? bias[row] : 0.0f;
    for (uint bt = 0u; bt < tn; ++bt) {
        float tot = simd_sum(acc[bt]);
        if (tx == 0u && row < pc.out_f) {
            tot += b_val;
            uint y_idx = (t0 + bt) * pc.out_f + row;
            y[y_idx] = (pc.add_residual != 0u) ? (y[y_idx] + tot) : tot;
        }
    }
}

// ---------------------------------------------------------------------------
// 7. w8_matvec & w8_gemm_batch (W8_SYM_PC — lm_head, Full-Attn, L0/L31)
// ---------------------------------------------------------------------------

kernel void w8_matvec(
    device const float4* x4             [[buffer(0)]],
    device const uint4*  w128           [[buffer(1)]],
    device const half*   scales         [[buffer(2)]],
    device const float*  bias           [[buffer(3)]],
    device float*        y              [[buffer(4)]],
    constant GemvW8Params& pc           [[buffer(5)]],
    uint2 lid                           [[thread_position_in_threadgroup]],
    uint  wg_x                          [[threadgroup_position_in_grid]]
) {
    uint tx  = lid.x; // 0..31
    uint ty  = lid.y; // 0..7
    uint tid = ty * 32u + tx;
    uint row = wg_x * 8u + ty;

    threadgroup half s_x[10240]; // 20 KB
    bool use_tg = (pc.in_f <= 10240u);
    if (use_tg) {
        uint n_x4 = pc.in_f >> 2u;
        for (uint i = tid; i < n_x4; i += 256u) {
            float4 v = x4[i];
            uint b = i << 2u;
            s_x[b + 0u] = half(v.x);
            s_x[b + 1u] = half(v.y);
            s_x[b + 2u] = half(v.z);
            s_x[b + 3u] = half(v.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float acc = 0.0f;
    if (row < pc.out_f) {
        uint k16 = pc.in_f >> 4u;
        uint row_base = row * k16;
        for (uint i = tx; i < k16; i += 32u) {
            uint4 blk = w128[row_base + i];
            if (use_tg) {
                uint xb = i << 4u;
                acc += dot4_i8(blk.x, load_x4_tg(s_x, xb + 0u));
                acc += dot4_i8(blk.y, load_x4_tg(s_x, xb + 4u));
                acc += dot4_i8(blk.z, load_x4_tg(s_x, xb + 8u));
                acc += dot4_i8(blk.w, load_x4_tg(s_x, xb + 12u));
            } else {
                uint xb = i << 2u;
                acc += dot4_i8(blk.x, x4[xb + 0u]);
                acc += dot4_i8(blk.y, x4[xb + 1u]);
                acc += dot4_i8(blk.z, x4[xb + 2u]);
                acc += dot4_i8(blk.w, x4[xb + 3u]);
            }
        }
    }

    float tot = simd_sum(acc);
    if (tx == 0u && row < pc.out_f) {
        tot *= float(scales[row]);
        if (pc.has_bias != 0u) tot += bias[row];
        y[row] = (pc.add_residual != 0u) ? (y[row] + tot) : tot;
    }
}

kernel void w8_gemm_batch(
    device const float4* x4             [[buffer(0)]],
    device const uint4*  w128           [[buffer(1)]],
    device const half*   scales         [[buffer(2)]],
    device const float*  bias           [[buffer(3)]],
    device float*        y              [[buffer(4)]],
    constant GemvW8Params& pc           [[buffer(5)]],
    uint2 lid                           [[thread_position_in_threadgroup]],
    uint2 wg                            [[threadgroup_position_in_grid]]
) {
    uint tx  = lid.x; // 0..31
    uint ty  = lid.y; // 0..3
    uint row = wg.x * 4u + ty;
    uint t0  = wg.y * 8u;
    uint tn  = min(8u, pc.batch_size - t0);
    if (t0 >= pc.batch_size) return;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint n_x4 = pc.in_f >> 2u;

    if (row < pc.out_f) {
        uint k16 = pc.in_f >> 4u;
        uint row_base = row * k16;
        for (uint i = tx; i < k16; i += 32u) {
            uint4 blk = w128[row_base + i];
            uint xb = i << 2u;
            for (uint bt = 0u; bt < tn; ++bt) {
                uint xo = (t0 + bt) * n_x4 + xb;
                float p = dot4_i8(blk.x, x4[xo + 0u])
                        + dot4_i8(blk.y, x4[xo + 1u])
                        + dot4_i8(blk.z, x4[xo + 2u])
                        + dot4_i8(blk.w, x4[xo + 3u]);
                acc[bt] += p;
            }
        }
    }

    float sc    = (row < pc.out_f) ? float(scales[row]) : 0.0f;
    float b_val = (pc.has_bias != 0u && row < pc.out_f) ? bias[row] : 0.0f;
    for (uint bt = 0u; bt < tn; ++bt) {
        float tot = simd_sum(acc[bt]);
        if (tx == 0u && row < pc.out_f) {
            tot = fma(tot, sc, b_val);
            uint y_idx = (t0 + bt) * pc.out_f + row;
            y[y_idx] = (pc.add_residual != 0u) ? (y[y_idx] + tot) : tot;
        }
    }
}

// ---------------------------------------------------------------------------
// 8. w16_matvec & fp32_matvec (FP16/W16_FP16 para w_ab/fp16_ref, FP32 fallback)
//    Soporta B=1 y B>1 (batched)
// ---------------------------------------------------------------------------

kernel void w16_matvec(
    device const float4* x4             [[buffer(0)]],
    device const half4*  w4             [[buffer(1)]],
    device const float*  bias           [[buffer(2)]],
    device float*        y              [[buffer(3)]],
    constant GemvFpParams& pc           [[buffer(4)]],
    uint2 lid                           [[thread_position_in_threadgroup]],
    uint2 wg                            [[threadgroup_position_in_grid]]
) {
    uint tx  = lid.x; // 0..31
    uint ty  = lid.y; // 0..7 (B=1) or 0..3 (B>1)
    uint rows_per_tg = (pc.batch_size == 1u) ? 8u : 4u;
    uint row = wg.x * rows_per_tg + ty;
    uint t0  = wg.y * 8u;
    uint tn  = min(8u, pc.batch_size - t0);
    if (t0 >= pc.batch_size) return;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint k4 = pc.in_f >> 2u;

    if (row < pc.out_f) {
        uint row_base = row * k4;
        for (uint i = tx; i < k4; i += 32u) {
            float4 wv = float4(w4[row_base + i]);
            for (uint bt = 0u; bt < tn; ++bt) {
                acc[bt] += dot(wv, x4[(t0 + bt) * k4 + i]);
            }
        }
    }

    float b_val = (pc.has_bias != 0u && row < pc.out_f) ? bias[row] : 0.0f;
    for (uint bt = 0u; bt < tn; ++bt) {
        float tot = simd_sum(acc[bt]);
        if (tx == 0u && row < pc.out_f) {
            tot += b_val;
            uint y_idx = (t0 + bt) * pc.out_f + row;
            y[y_idx] = (pc.add_residual != 0u) ? (y[y_idx] + tot) : tot;
        }
    }
}

kernel void fp32_matvec(
    device const float4* x4             [[buffer(0)]],
    device const float4* w4             [[buffer(1)]],
    device const float*  bias           [[buffer(2)]],
    device float*        y              [[buffer(3)]],
    constant GemvFpParams& pc           [[buffer(4)]],
    uint2 lid                           [[thread_position_in_threadgroup]],
    uint2 wg                            [[threadgroup_position_in_grid]]
) {
    uint tx  = lid.x;
    uint ty  = lid.y;
    uint rows_per_tg = (pc.batch_size == 1u) ? 8u : 4u;
    uint row = wg.x * rows_per_tg + ty;
    uint t0  = wg.y * 8u;
    uint tn  = min(8u, pc.batch_size - t0);
    if (t0 >= pc.batch_size) return;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint k4 = pc.in_f >> 2u;

    if (row < pc.out_f) {
        uint row_base = row * k4;
        for (uint i = tx; i < k4; i += 32u) {
            float4 wv = w4[row_base + i];
            for (uint bt = 0u; bt < tn; ++bt) {
                acc[bt] += dot(wv, x4[(t0 + bt) * k4 + i]);
            }
        }
    }

    float b_val = (pc.has_bias != 0u && row < pc.out_f) ? bias[row] : 0.0f;
    for (uint bt = 0u; bt < tn; ++bt) {
        float tot = simd_sum(acc[bt]);
        if (tx == 0u && row < pc.out_f) {
            tot += b_val;
            uint y_idx = (t0 + bt) * pc.out_f + row;
            y[y_idx] = (pc.add_residual != 0u) ? (y[y_idx] + tot) : tot;
        }
    }
}

// ---------------------------------------------------------------------------
// 9. GDN: conv1d causal + SiLU (1 token o multi-token B en secuencia!)
//    Grid: (ceil(conv_dim/256), 1, 1), TG: (256, 1, 1)
// ---------------------------------------------------------------------------

kernel void gdn_conv1d_silu(
    device const float* mixed_qkv       [[buffer(0)]],
    device const float* conv_w          [[buffer(1)]],
    device const float* conv_b          [[buffer(2)]],
    device float*       conv_state      [[buffer(3)]],
    device float*       conv_out        [[buffer(4)]],
    constant GdnConvParams& pc          [[buffer(5)]],
    uint c                              [[thread_position_in_grid]]
) {
    if (c >= pc.conv_dim) return;

    uint km1 = pc.conv_k - 1u;
    uint st_base = c * km1;
    uint cw_base = c * pc.conv_k;

    float b_val = (pc.has_bias != 0u) ? conv_b[c] : 0.0f;
    float w0 = (km1 > 0u) ? conv_w[cw_base + 0u] : 0.0f;
    float w1 = (km1 > 1u) ? conv_w[cw_base + 1u] : 0.0f;
    float w2 = (km1 > 2u) ? conv_w[cw_base + 2u] : 0.0f;
    float w_cur = conv_w[cw_base + km1];

    float s0 = (km1 > 0u) ? conv_state[st_base + 0u] : 0.0f;
    float s1 = (km1 > 1u) ? conv_state[st_base + 1u] : 0.0f;
    float s2 = (km1 > 2u) ? conv_state[st_base + 2u] : 0.0f;

    for (uint t = 0u; t < pc.batch_size; ++t) {
        float x_new = mixed_qkv[t * pc.qkvz_stride + c];
        float acc = b_val;
        if (km1 == 3u) {
            acc = fma(s0, w0, acc);
            acc = fma(s1, w1, acc);
            acc = fma(s2, w2, acc);
            acc = fma(x_new, w_cur, acc);
            s0 = s1;
            s1 = s2;
            s2 = x_new;
        } else {
            for (uint j = 0u; j < km1; ++j) {
                acc = fma(conv_state[st_base + j], conv_w[cw_base + j], acc);
            }
            acc = fma(x_new, w_cur, acc);
            for (uint j = 0u; j + 1u < km1; ++j) {
                conv_state[st_base + j] = conv_state[st_base + j + 1u];
            }
            if (km1 > 0u) conv_state[st_base + km1 - 1u] = x_new;
        }
        conv_out[t * pc.conv_dim + c] = silu_f32(acc);
    }

    if (km1 == 3u) {
        conv_state[st_base + 0u] = s0;
        conv_state[st_base + 1u] = s1;
        conv_state[st_base + 2u] = s2;
    }
}

// ---------------------------------------------------------------------------
// 10. GDN: Delta Rule FP32 (1 token o multi-token B amortizando S en TGEM!)
//     Grid: (num_v_heads, head_v_dim / 32, 1), TG: (32, 1, 1) -> 17.4 KB TGEM
//     Lee S_all UNA sola vez para los B tokens, actualiza en TGEM, escribe 1 vez!
// ---------------------------------------------------------------------------

kernel void gdn_delta(
    device const float* conv_out        [[buffer(0)]],
    device const float* ab_all          [[buffer(1)]],
    device const float* A_log           [[buffer(2)]],
    device const float* dt_bias         [[buffer(3)]],
    device float*       S_all           [[buffer(4)]],
    device float*       out_raw         [[buffer(5)]],
    constant GdnDeltaParams& pc         [[buffer(6)]],
    uint  lane                          [[thread_index_in_threadgroup]],
    uint2 wg                            [[threadgroup_position_in_grid]]
) {
    uint hv     = wg.x;
    uint v_tile = wg.y;
    uint v_idx  = v_tile * 32u + lane;

    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_S[128 * 32]; // 16 KB

    uint rep     = pc.num_v_heads / pc.num_k_heads;
    uint hk      = hv / rep;
    uint key_dim = pc.num_k_heads * pc.head_k_dim;
    uint val_dim = pc.num_v_heads * pc.head_v_dim;
    uint S_base  = hv * pc.head_k_dim * pc.head_v_dim;

    float a_log_exp = exp(A_log[hv]);
    float dt_b      = dt_bias[hv];
    float inv_sqrt_dk = rsqrt(float(pc.head_k_dim));

    // Load S tile [Dk][32] once into threadgroup memory
    for (uint k_idx = 0u; k_idx < pc.head_k_dim; ++k_idx) {
        s_S[k_idx * 32u + lane] = S_all[S_base + k_idx * pc.head_v_dim + v_idx];
    }

    for (uint t = 0u; t < pc.batch_size; ++t) {
        uint c_off  = t * pc.conv_dim;
        uint q_base = c_off + hk * pc.head_k_dim;
        uint k_base = c_off + key_dim + hk * pc.head_k_dim;
        uint v_base = c_off + 2u * key_dim + hv * pc.head_v_dim;

        // L2-norm of q (with 1/sqrt(Dk)) and k using 1-instruction simd_sum
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        for (uint i = lane; i < pc.head_k_dim; i += 32u) {
            float qv = conv_out[q_base + i];
            float kv = conv_out[k_base + i];
            s_q[i] = qv;
            s_k[i] = kv;
            q_sq = fma(qv, qv, q_sq);
            k_sq = fma(kv, kv, k_sq);
        }
        float q_scale = rsqrt(simd_sum(q_sq) + 1e-6f) * inv_sqrt_dk;
        float k_scale = rsqrt(simd_sum(k_sq) + 1e-6f);
        for (uint i = lane; i < pc.head_k_dim; i += 32u) {
            s_q[i] *= q_scale;
            s_k[i] *= k_scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint ab_off = t * pc.ab_stride;
        float b_val = ab_all[ab_off + hv];
        float a_val = ab_all[ab_off + pc.num_v_heads + hv];
        float beta  = sigmoid_f32(b_val);
        float g     = -a_log_exp * softplus_f32(a_val + dt_b);
        float decay = exp(g);

        // Pass 1: decay S in TGEM & compute kv_mem
        float kv_mem = 0.0f;
        for (uint k_idx = 0u; k_idx < pc.head_k_dim; ++k_idx) {
            float s_val = s_S[k_idx * 32u + lane] * decay;
            s_S[k_idx * 32u + lane] = s_val;
            kv_mem = fma(s_val, s_k[k_idx], kv_mem);
        }

        float delta = (conv_out[v_base + v_idx] - kv_mem) * beta;

        // Pass 2: rank-1 update in TGEM & compute o_val
        float o_val = 0.0f;
        for (uint k_idx = 0u; k_idx < pc.head_k_dim; ++k_idx) {
            float s_new = fma(s_k[k_idx], delta, s_S[k_idx * 32u + lane]);
            s_S[k_idx * 32u + lane] = s_new;
            o_val = fma(s_new, s_q[k_idx], o_val);
        }

        out_raw[t * val_dim + hv * pc.head_v_dim + v_idx] = o_val;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write final S tile back to device memory once
    for (uint k_idx = 0u; k_idx < pc.head_k_dim; ++k_idx) {
        S_all[S_base + k_idx * pc.head_v_dim + v_idx] = s_S[k_idx * 32u + lane];
    }
}

// ---------------------------------------------------------------------------
// 11. GDN: RMSNormGated(o, z) = rrms(o) * norm_w * SiLU(z) + H_out FWHT
//     Grid: (num_v_heads, B, 1), TG: (128, 1, 1) -> 1 KB TGEM
// ---------------------------------------------------------------------------

kernel void gdn_norm_gate_had(
    device float*       out_buf         [[buffer(0)]],
    device const float* qkvz            [[buffer(1)]],
    device const float* norm_w          [[buffer(2)]],
    constant GdnNormParams& pc          [[buffer(3)]],
    uint  tid                           [[thread_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sg_id                         [[simdgroup_index_in_threadgroup]],
    uint2 wg                            [[threadgroup_position_in_grid]]
) {
    uint hv = wg.x;
    uint t  = wg.y;
    if (t >= pc.batch_size) return;

    threadgroup float s_o[256];
    threadgroup float s_red[4]; // 128 / 32 = 4 simdgroups

    uint val_dim = pc.num_v_heads * pc.head_v_dim;
    uint out_base = t * val_dim + hv * pc.head_v_dim;
    uint z_base   = t * pc.qkvz_stride + pc.z_offset + hv * pc.head_v_dim;

    float sq = 0.0f;
    for (uint i = tid; i < pc.head_v_dim; i += 128u) {
        float v = out_buf[out_base + i];
        s_o[i] = v;
        sq = fma(v, v, sq);
    }

    float sg = simd_sum(sq);
    if (lane == 0u) s_red[sg_id] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_red[0] = rsqrt(tot / float(pc.head_v_dim) + pc.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rrms = s_red[0];
    for (uint i = tid; i < pc.head_v_dim; i += 128u) {
        float z = qkvz[z_base + i];
        s_o[i] = s_o[i] * rrms * norm_w[i] * silu_f32(z);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (pc.had_out_block > 0u && pc.had_out_block == pc.head_v_dim) {
        fwht_tg(s_o, pc.head_v_dim, tid, 128u);
    }

    for (uint i = tid; i < pc.head_v_dim; i += 128u) {
        out_buf[out_base + i] = s_o[i];
    }
}

// ---------------------------------------------------------------------------
// 12. QSA Prep + Write KV (q/k RMSNorm + partial mRoPE + H_D + KV INT8/FP32)
//     Grid: (num_q_heads + 2 * num_kv_heads, B, 1), TG: (64, 1, 1) -> 1 KB TGEM
// ---------------------------------------------------------------------------

kernel void qsa_prep_write(
    device const float* qkvg            [[buffer(0)]],
    device const float* q_norm_w        [[buffer(1)]],
    device const float* k_norm_w        [[buffer(2)]],
    device const int*   cur_pos         [[buffer(3)]],
    device float*       q_work          [[buffer(4)]],
    device float*       gate_out        [[buffer(5)]],
    device uint*        k_cache         [[buffer(6)]],
    device float*       k_scales        [[buffer(7)]],
    device uint*        v_cache         [[buffer(8)]],
    device float*       v_scales        [[buffer(9)]],
    constant QsaPrepParams& pc          [[buffer(10)]],
    uint  tid                           [[thread_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sg_id                         [[simdgroup_index_in_threadgroup]],
    uint2 wg                            [[threadgroup_position_in_grid]]
) {
    uint bid = wg.x;
    uint t   = wg.y;
    if (t >= pc.batch_size) return;

    threadgroup float s_vec[256];
    threadgroup float s_red[2]; // 64 / 32 = 2 simdgroups

    uint q_dim      = pc.num_q_heads * pc.head_dim;
    uint q_proj_out = ((pc.attn_output_gate != 0u) ? 2u : 1u) * q_dim;
    uint kv_dim     = pc.num_kv_heads * pc.head_dim;
    uint pos        = uint(cur_pos[0]) + t;
    uint qkvg_base  = t * pc.qkvg_stride;

    bool is_q = (bid < pc.num_q_heads);
    bool is_k = (!is_q && bid < pc.num_q_heads + pc.num_kv_heads);
    uint h    = is_q ? bid : (is_k ? (bid - pc.num_q_heads) : (bid - pc.num_q_heads - pc.num_kv_heads));

    // 1. Load Q/K/V into threadgroup
    if (is_q) {
        if (pc.attn_output_gate != 0u) {
            uint base = qkvg_base + h * (2u * pc.head_dim);
            uint g_dst = t * q_dim + h * pc.head_dim;
            for (uint i = tid; i < pc.head_dim; i += 64u) {
                s_vec[i] = qkvg[base + i];
                gate_out[g_dst + i] = qkvg[base + pc.head_dim + i];
            }
        } else {
            uint base = qkvg_base + h * pc.head_dim;
            for (uint i = tid; i < pc.head_dim; i += 64u) {
                s_vec[i] = qkvg[base + i];
            }
        }
    } else if (is_k) {
        uint base = qkvg_base + q_proj_out + h * pc.head_dim;
        for (uint i = tid; i < pc.head_dim; i += 64u) {
            s_vec[i] = qkvg[base + i];
        }
    } else {
        uint base = qkvg_base + q_proj_out + kv_dim + h * pc.head_dim;
        for (uint i = tid; i < pc.head_dim; i += 64u) {
            s_vec[i] = qkvg[base + i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Q & K: RMSNorm + partial mRoPE (NeoX rotate_half)
    if (is_q || is_k) {
        float sq = 0.0f;
        for (uint i = tid; i < pc.head_dim; i += 64u) {
            sq = fma(s_vec[i], s_vec[i], sq);
        }
        float sg = simd_sum(sq);
        if (lane == 0u) s_red[sg_id] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            s_red[0] = rsqrt((s_red[0] + s_red[1]) / float(pc.head_dim) + pc.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float rrms = s_red[0];
        if (is_q) {
            for (uint i = tid; i < pc.head_dim; i += 64u) {
                s_vec[i] = s_vec[i] * rrms * q_norm_w[i];
            }
        } else {
            for (uint i = tid; i < pc.head_dim; i += 64u) {
                s_vec[i] = s_vec[i] * rrms * k_norm_w[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint half_r = pc.rotary_dim >> 1u;
        for (uint i = tid; i < half_r; i += 64u) {
            float inv_freq = pow(pc.rope_theta, -float(2u * i) / float(pc.rotary_dim));
            float ang = float(pos) * inv_freq;
            float c = cos(ang);
            float s = sin(ang);
            float x1 = s_vec[i];
            float x2 = s_vec[i + half_r];
            s_vec[i] = x1 * c - x2 * s;
            s_vec[i + half_r] = x2 * c + x1 * s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Hadamard H_{head_dim} for KV INT8
    if (pc.kv_int8 != 0u) {
        fwht_tg(s_vec, pc.head_dim, tid, 64u);
    }

    // 4. Write Q or KV cache
    if (is_q) {
        uint q_dst = t * q_dim + h * pc.head_dim;
        for (uint i = tid; i < pc.head_dim; i += 64u) {
            q_work[q_dst + i] = s_vec[i];
        }
        return;
    }

    uint scale_idx = pos * pc.num_kv_heads + h;
    if (pc.kv_int8 != 0u) {
        float av = 0.0f;
        for (uint i = tid; i < pc.head_dim; i += 64u) {
            av = max(av, abs(s_vec[i]));
        }
        float sg = simd_max(av);
        if (lane == 0u) s_red[sg_id] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float mx = max(s_red[0], s_red[1]);
            float raw_sc = max(mx / 127.0f, 6.103515625e-5f); // 2^-14
            float sc_f16 = float(half(raw_sc));
            s_red[0] = sc_f16;
            if (is_k) k_scales[scale_idx] = sc_f16;
            else      v_scales[scale_idx] = sc_f16;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv_sc = 1.0f / s_red[0];
        uint d4 = pc.head_dim >> 2u;
        uint cache_u32_base = scale_idx * d4;
        for (uint j = tid; j < d4; j += 64u) {
            int q0 = clamp(int(rint(s_vec[j * 4u + 0u] * inv_sc)), -127, 127);
            int q1 = clamp(int(rint(s_vec[j * 4u + 1u] * inv_sc)), -127, 127);
            int q2 = clamp(int(rint(s_vec[j * 4u + 2u] * inv_sc)), -127, 127);
            int q3 = clamp(int(rint(s_vec[j * 4u + 3u] * inv_sc)), -127, 127);
            uint packed = (uint(q0) & 0xFFu)
                        | ((uint(q1) & 0xFFu) << 8u)
                        | ((uint(q2) & 0xFFu) << 16u)
                        | ((uint(q3) & 0xFFu) << 24u);
            if (is_k) k_cache[cache_u32_base + j] = packed;
            else      v_cache[cache_u32_base + j] = packed;
        }
    } else {
        uint cache_f32_base = scale_idx * pc.head_dim;
        for (uint i = tid; i < pc.head_dim; i += 64u) {
            uint bits = as_type<uint>(s_vec[i]);
            if (is_k) k_cache[cache_f32_base + i] = bits;
            else      v_cache[cache_f32_base + i] = bits;
        }
    }
}

// ---------------------------------------------------------------------------
// 13. QSA FlashDecoding Split-K (causal multi-token B, zero barriers!)
//     Grid: (num_q_heads, num_splits, B), TG: (32, 1, 1) -> 0 B TGEM
// ---------------------------------------------------------------------------

kernel void qsa_decode_splitk(
    device const float* q_work          [[buffer(0)]],
    device const uint*  k_cache         [[buffer(1)]],
    device const float* k_scales        [[buffer(2)]],
    device const uint*  v_cache         [[buffer(3)]],
    device const float* v_scales        [[buffer(4)]],
    device const int*   cur_pos         [[buffer(5)]],
    device float*       part_o          [[buffer(6)]],
    device float*       part_ml         [[buffer(7)]],
    constant QsaDecodeParams& pc        [[buffer(8)]],
    uint  tx                            [[thread_index_in_threadgroup]],
    uint3 wg                            [[threadgroup_position_in_grid]]
) {
    uint hq    = wg.x;
    uint split = wg.y;
    uint tok   = wg.z;
    if (tok >= pc.batch_size) return;

    uint rep = pc.num_q_heads / pc.num_kv_heads;
    uint hkv = hq / rep;
    uint E   = pc.head_dim >> 5u; // 2 (D=64), 4 (D=128), 8 (D=256)

    // Causal seq_len for token `tok`: attends to 0 .. cur_pos + tok inclusive
    uint seq_len = uint(cur_pos[0]) + tok + 1u;
    uint chunk   = (seq_len + pc.num_splits - 1u) / pc.num_splits;
    uint t_start = split * chunk;
    uint t_end   = min(seq_len, t_start + chunk);

    uint slot   = (tok * pc.num_q_heads + hq) * pc.num_splits + split;
    uint ml_idx = slot * 2u;
    uint o_base = slot * pc.head_dim;

    if (t_start >= t_end) {
        if (tx == 0u) {
            part_ml[ml_idx + 0u] = -1e30f;
            part_ml[ml_idx + 1u] = 0.0f;
        }
        for (uint e = 0u; e < E; ++e) {
            part_o[o_base + tx * E + e] = 0.0f;
        }
        return;
    }

    float scale = rsqrt(float(pc.head_dim));
    float q_reg[8];
    float o_acc[8];
    uint q_base = (tok * pc.num_q_heads + hq) * pc.head_dim + tx * E;
    for (uint e = 0u; e < E; ++e) {
        q_reg[e] = q_work[q_base + e] * scale;
        o_acc[e] = 0.0f;
    }

    float m_run = -1e30f;
    float l_run = 0.0f;

    if (pc.kv_int8 != 0u) {
        uint d4 = pc.head_dim >> 2u;
        for (uint t = t_start; t < t_end; ++t) {
            uint sc_off = t * pc.num_kv_heads + hkv;
            float k_sc = k_scales[sc_off];
            float v_sc = v_scales[sc_off];
            uint kv_u32_base = sc_off * d4;

            float dot_local = 0.0f;
            if (E == 8u) {
                uint kw0 = k_cache[kv_u32_base + tx * 2u + 0u];
                uint kw1 = k_cache[kv_u32_base + tx * 2u + 1u];
                dot_local = fma(q_reg[0], float(int8_t(kw0 & 0xFFu)), dot_local);
                dot_local = fma(q_reg[1], float(int8_t((kw0 >> 8u) & 0xFFu)), dot_local);
                dot_local = fma(q_reg[2], float(int8_t((kw0 >> 16u) & 0xFFu)), dot_local);
                dot_local = fma(q_reg[3], float(int8_t((kw0 >> 24u) & 0xFFu)), dot_local);
                dot_local = fma(q_reg[4], float(int8_t(kw1 & 0xFFu)), dot_local);
                dot_local = fma(q_reg[5], float(int8_t((kw1 >> 8u) & 0xFFu)), dot_local);
                dot_local = fma(q_reg[6], float(int8_t((kw1 >> 16u) & 0xFFu)), dot_local);
                dot_local = fma(q_reg[7], float(int8_t((kw1 >> 24u) & 0xFFu)), dot_local);
            } else if (E == 4u) {
                uint kw = k_cache[kv_u32_base + tx];
                dot_local = fma(q_reg[0], float(int8_t(kw & 0xFFu)), dot_local);
                dot_local = fma(q_reg[1], float(int8_t((kw >> 8u) & 0xFFu)), dot_local);
                dot_local = fma(q_reg[2], float(int8_t((kw >> 16u) & 0xFFu)), dot_local);
                dot_local = fma(q_reg[3], float(int8_t((kw >> 24u) & 0xFFu)), dot_local);
            } else {
                for (uint e = 0u; e < E; ++e) {
                    uint elem = tx * E + e;
                    uint kw = k_cache[kv_u32_base + (elem >> 2u)];
                    dot_local = fma(q_reg[e], float(int8_t((kw >> ((elem & 3u) * 8u)) & 0xFFu)), dot_local);
                }
            }

            float score = simd_sum(dot_local) * k_sc;
            float m_new = max(m_run, score);
            float alpha = exp(m_run - m_new);
            float p     = exp(score - m_new);
            float pv_sc = p * v_sc;

            if (E == 8u) {
                uint vw0 = v_cache[kv_u32_base + tx * 2u + 0u];
                uint vw1 = v_cache[kv_u32_base + tx * 2u + 1u];
                o_acc[0] = fma(pv_sc, float(int8_t(vw0 & 0xFFu)), o_acc[0] * alpha);
                o_acc[1] = fma(pv_sc, float(int8_t((vw0 >> 8u) & 0xFFu)), o_acc[1] * alpha);
                o_acc[2] = fma(pv_sc, float(int8_t((vw0 >> 16u) & 0xFFu)), o_acc[2] * alpha);
                o_acc[3] = fma(pv_sc, float(int8_t((vw0 >> 24u) & 0xFFu)), o_acc[3] * alpha);
                o_acc[4] = fma(pv_sc, float(int8_t(vw1 & 0xFFu)), o_acc[4] * alpha);
                o_acc[5] = fma(pv_sc, float(int8_t((vw1 >> 8u) & 0xFFu)), o_acc[5] * alpha);
                o_acc[6] = fma(pv_sc, float(int8_t((vw1 >> 16u) & 0xFFu)), o_acc[6] * alpha);
                o_acc[7] = fma(pv_sc, float(int8_t((vw1 >> 24u) & 0xFFu)), o_acc[7] * alpha);
            } else if (E == 4u) {
                uint vw = v_cache[kv_u32_base + tx];
                o_acc[0] = fma(pv_sc, float(int8_t(vw & 0xFFu)), o_acc[0] * alpha);
                o_acc[1] = fma(pv_sc, float(int8_t((vw >> 8u) & 0xFFu)), o_acc[1] * alpha);
                o_acc[2] = fma(pv_sc, float(int8_t((vw >> 16u) & 0xFFu)), o_acc[2] * alpha);
                o_acc[3] = fma(pv_sc, float(int8_t((vw >> 24u) & 0xFFu)), o_acc[3] * alpha);
            } else {
                for (uint e = 0u; e < E; ++e) {
                    uint elem = tx * E + e;
                    uint vw = v_cache[kv_u32_base + (elem >> 2u)];
                    o_acc[e] = fma(pv_sc, float(int8_t((vw >> ((elem & 3u) * 8u)) & 0xFFu)), o_acc[e] * alpha);
                }
            }

            l_run = l_run * alpha + p;
            m_run = m_new;
        }
    } else {
        for (uint t = t_start; t < t_end; ++t) {
            uint kv_base = (t * pc.num_kv_heads + hkv) * pc.head_dim + tx * E;
            float dot_local = 0.0f;
            for (uint e = 0u; e < E; ++e) {
                dot_local = fma(q_reg[e], as_type<float>(k_cache[kv_base + e]), dot_local);
            }
            float score = simd_sum(dot_local);
            float m_new = max(m_run, score);
            float alpha = exp(m_run - m_new);
            float p     = exp(score - m_new);
            for (uint e = 0u; e < E; ++e) {
                o_acc[e] = fma(p, as_type<float>(v_cache[kv_base + e]), o_acc[e] * alpha);
            }
            l_run = l_run * alpha + p;
            m_run = m_new;
        }
    }

    if (tx == 0u) {
        part_ml[ml_idx + 0u] = m_run;
        part_ml[ml_idx + 1u] = l_run;
    }
    for (uint e = 0u; e < E; ++e) {
        part_o[o_base + tx * E + e] = o_acc[e];
    }
}

// ---------------------------------------------------------------------------
// 14. QSA Reduce + H_D inverse + sigmoid(gate) + H_o FWHT
//     Grid: (num_q_heads, B, 1), TG: (64, 1, 1) -> 1 KB TGEM
// ---------------------------------------------------------------------------

kernel void qsa_reduce_gate_had(
    device const float* part_o          [[buffer(0)]],
    device const float* part_ml         [[buffer(1)]],
    device const float* gate_in         [[buffer(2)]],
    device float*       attn_out        [[buffer(3)]],
    constant QsaReduceParams& pc        [[buffer(4)]],
    uint  tid                           [[thread_index_in_threadgroup]],
    uint2 wg                            [[threadgroup_position_in_grid]]
) {
    uint hq  = wg.x;
    uint tok = wg.y;
    if (tok >= pc.batch_size) return;

    threadgroup float s_vec[256];
    uint slot_base = (tok * pc.num_q_heads + hq) * pc.num_splits;

    float m_tot = -1e30f;
    for (uint s = 0u; s < pc.num_splits; ++s) {
        uint ml_idx = (slot_base + s) * 2u;
        float l_s = part_ml[ml_idx + 1u];
        if (l_s > 0.0f) {
            m_tot = max(m_tot, part_ml[ml_idx + 0u]);
        }
    }

    for (uint i = tid; i < pc.head_dim; i += 64u) {
        float l_tot = 0.0f;
        float o_tot = 0.0f;
        for (uint s = 0u; s < pc.num_splits; ++s) {
            uint ml_idx = (slot_base + s) * 2u;
            float l_s = part_ml[ml_idx + 1u];
            if (l_s > 0.0f) {
                float w = exp(part_ml[ml_idx + 0u] - m_tot);
                l_tot += l_s * w;
                uint o_idx = (slot_base + s) * pc.head_dim + i;
                o_tot = fma(part_o[o_idx], w, o_tot);
            }
        }
        s_vec[i] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (pc.kv_int8 != 0u) {
        fwht_tg(s_vec, pc.head_dim, tid, 64u);
    }

    uint out_base = (tok * pc.num_q_heads + hq) * pc.head_dim;
    if (pc.has_gate != 0u) {
        for (uint i = tid; i < pc.head_dim; i += 64u) {
            s_vec[i] *= sigmoid_f32(gate_in[out_base + i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (pc.had_o_block > 0u && pc.had_o_block == pc.head_dim) {
        fwht_tg(s_vec, pc.head_dim, tid, 64u);
    }

    for (uint i = tid; i < pc.head_dim; i += 64u) {
        attn_out[out_base + i] = s_vec[i];
    }
}

// ---------------------------------------------------------------------------
// 15. swiglu_hadamard (MLP SwiGLU + H_blk FWHT, 1 token o batch B tokens)
//     Grid: (do_hadamard ? inter/blk : ceil(inter/256), B, 1), TG: (256, 1, 1) -> 2 KB TGEM
// ---------------------------------------------------------------------------

kernel void swiglu_hadamard(
    device const float* gate_up         [[buffer(0)]],
    device float*       mlp_act         [[buffer(1)]],
    constant MlpParams& pc              [[buffer(2)]],
    uint  tid                           [[thread_index_in_threadgroup]],
    uint2 wg                            [[threadgroup_position_in_grid]]
) {
    uint tok = wg.y;
    if (tok >= pc.batch_size) return;

    uint gu_tok_base  = tok * (2u * pc.intermediate_size);
    uint act_tok_base = tok * pc.intermediate_size;

    if (pc.do_hadamard == 0u) {
        uint i = wg.x * 256u + tid;
        if (i < pc.intermediate_size) {
            mlp_act[act_tok_base + i] = silu_f32(gate_up[gu_tok_base + i]) *
                                        gate_up[gu_tok_base + pc.intermediate_size + i];
        }
        return;
    }

    threadgroup float s_act[512]; // 2 KB
    uint b_idx  = wg.x;
    uint g_base = gu_tok_base + b_idx * (2u * pc.blk);
    uint u_base = g_base + pc.blk;

    for (uint i = tid; i < pc.blk; i += 256u) {
        s_act[i] = silu_f32(gate_up[g_base + i]) * gate_up[u_base + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    fwht_tg(s_act, pc.blk, tid, 256u);

    uint out_base = act_tok_base + b_idx * pc.blk;
    for (uint i = tid; i < pc.blk; i += 256u) {
        mlp_act[out_base + i] = s_act[i];
    }
}

// ---------------------------------------------------------------------------
// 16. residual_add (utilidad vectorizada)
// ---------------------------------------------------------------------------

kernel void residual_add(
    device float*       dst             [[buffer(0)]],
    device const float* src             [[buffer(1)]],
    constant ResidualAddParams& pc      [[buffer(2)]],
    uint i                              [[thread_position_in_grid]]
) {
    if (i < pc.n) {
        dst[i] += src[i];
    }
}

// ---------------------------------------------------------------------------
// 17. codi_bridge (Kronecker H_outer @ X @ H_inner -> * gamma -> H_outer^T @ V @ H_inner)
//     Grid: (1, 1, 1), TG: (256, 1, 1) -> 30.8 KB TGEM (estricto <= 32 KB en M1!)
// ---------------------------------------------------------------------------

kernel void codi_bridge(
    device float*       x_res           [[buffer(0)]],
    device const float* h_outer         [[buffer(1)]],
    device const float* gamma_final     [[buffer(2)]],
    constant CodiBridgeParams& pc       [[buffer(3)]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg_id                          [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float s_a[3840]; // 15 KB (cubre D hasta 3840, incl. 2560 y 320)
    threadgroup float s_b[3840]; // 15 KB
    threadgroup float s_red[8];  // 32 B -> total 30.03 KB <= 32 KB!

    uint D = pc.hidden_size;

    // 1. Unit RMSNorm
    float sq = 0.0f;
    for (uint i = tid; i < D; i += 256u) {
        float v = x_res[i];
        s_a[i] = v;
        sq = fma(v, v, sq);
    }
    float sg = simd_sum(sq);
    if (lane == 0u) s_red[sg_id] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint s = 0u; s < 8u; ++s) tot += s_red[s];
        s_red[0] = rsqrt(tot / float(D) + pc.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rrms = s_red[0];
    for (uint i = tid; i < D; i += 256u) {
        s_a[i] *= rrms;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (pc.is_rotated == 0u) {
        for (uint i = tid; i < D; i += 256u) {
            x_res[i] = (pc.has_gamma != 0u) ? (s_a[i] * gamma_final[i]) : s_a[i];
        }
        return;
    }

    if (pc.h_outer_dim == 0u) {
        fwht_tg(s_a, D, tid, 256u);
        for (uint i = tid; i < D; i += 256u) {
            s_a[i] *= gamma_final[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        fwht_tg(s_a, D, tid, 256u);
        for (uint i = tid; i < D; i += 256u) {
            x_res[i] = s_a[i];
        }
        return;
    }

    // Kronecker D = M * N (e.g., 2560 = 20 * 128)
    uint M = pc.h_outer_dim;
    uint N = D / M;
    uint pairs_per_row = N >> 1u;
    uint total_pairs = M * pairs_per_row;
    float inv_sqrt_n = rsqrt(float(N));

    // 2a. H_inner on each row
    for (uint len = 1u; len < N; len <<= 1u) {
        uint step = len << 1u;
        for (uint idx = tid; idx < total_pairs; idx += 256u) {
            uint row = idx / pairs_per_row;
            uint p   = idx - row * pairs_per_row;
            uint blk = p / len;
            uint off = p - blk * len;
            uint i0  = row * N + blk * step + off;
            uint i1  = i0 + len;
            float a = s_a[i0];
            float b = s_a[i1];
            s_a[i0] = a + b;
            s_a[i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = tid; i < D; i += 256u) s_a[i] *= inv_sqrt_n;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2b. Un-rotate: H_outer @ s_a (NOT transposed!) * gamma_final
    for (uint idx = tid; idx < D; idx += 256u) {
        uint r = idx / N;
        uint c = idx - r * N;
        float acc = 0.0f;
        uint ho_base = r * M;
        for (uint k = 0u; k < M; ++k) {
            acc = fma(h_outer[ho_base + k], s_a[k * N + c], acc);
        }
        s_b[idx] = acc * gamma_final[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3a. Re-rotate: H_outer^T @ s_b (TRANSPOSED!)
    for (uint idx = tid; idx < D; idx += 256u) {
        uint r = idx / N;
        uint c = idx - r * N;
        float acc = 0.0f;
        for (uint k = 0u; k < M; ++k) {
            acc = fma(h_outer[k * M + r], s_b[k * N + c], acc);
        }
        s_a[idx] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3b. H_inner on each row
    for (uint len = 1u; len < N; len <<= 1u) {
        uint step = len << 1u;
        for (uint idx = tid; idx < total_pairs; idx += 256u) {
            uint row = idx / pairs_per_row;
            uint p   = idx - row * pairs_per_row;
            uint blk = p / len;
            uint off = p - blk * len;
            uint i0  = row * N + blk * step + off;
            uint i1  = i0 + len;
            float a = s_a[i0];
            float b = s_a[i1];
            s_a[i0] = a + b;
            s_a[i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = tid; i < D; i += 256u) {
        x_res[i] = s_a[i] * inv_sqrt_n;
    }
}

// ---------------------------------------------------------------------------
// 18. argmax_logits_stage1 & argmax_logits_stage2 (Determinista, 1..B tokens)
//     Escribe uint32_t directo en MTLResourceStorageModeShared (0 descarga logits!)
// ---------------------------------------------------------------------------

kernel void argmax_logits_stage1(
    device const float* logits          [[buffer(0)]],
    device float*       block_vals      [[buffer(1)]],
    device uint*        block_idxs      [[buffer(2)]],
    constant Argmax1Params& pc          [[buffer(3)]],
    uint  tid                           [[thread_index_in_threadgroup]],
    uint2 wg                            [[threadgroup_position_in_grid]]
) {
    uint bid = wg.x;
    uint tok = wg.y;
    if (tok >= pc.batch_size) return;

    threadgroup float s_val[256];
    threadgroup uint  s_idx[256];

    uint stride   = 256u * pc.num_blocks;
    uint tok_base = tok * pc.vocab_size;

    float best_v = -3.402823466e+38f;
    uint  best_i = 0xFFFFFFFFu;

    for (uint i = bid * 256u + tid; i < pc.vocab_size; i += stride) {
        float v = logits[tok_base + i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float ov = s_val[tid + s];
            uint  oi = s_idx[tid + s];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        uint out_slot = tok * pc.num_blocks + bid;
        block_vals[out_slot] = s_val[0];
        block_idxs[out_slot] = s_idx[0];
    }
}

kernel void argmax_logits_stage2(
    device const float* block_vals      [[buffer(0)]],
    device const uint*  block_idxs      [[buffer(1)]],
    device const uint*  act_to_orig     [[buffer(2)]],
    device uint*        out_tokens      [[buffer(3)]],
    constant Argmax2Params& pc          [[buffer(4)]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint tok                            [[threadgroup_position_in_grid]]
) {
    if (tok >= pc.batch_size) return;

    threadgroup float s_val[64];
    threadgroup uint  s_idx[64];

    uint base = tok * pc.num_blocks;
    if (tid < pc.num_blocks) {
        s_val[tid] = block_vals[base + tid];
        s_idx[tid] = block_idxs[base + tid];
    } else {
        s_val[tid] = -3.402823466e+38f;
        s_idx[tid] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float ov = s_val[tid + s];
            uint  oi = s_idx[tid + s];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        uint fi = s_idx[0];
        out_tokens[tok] = (pc.has_act_to_orig != 0u) ? act_to_orig[fi] : fi;
    }
}

// ---------------------------------------------------------------------------
// 19. increment_pos (cur_pos += delta en GPU, sin sync CPU)
// ---------------------------------------------------------------------------

kernel void increment_pos(
    device int*    cur_pos              [[buffer(0)]],
    constant int&  delta                [[buffer(1)]],
    uint tid                            [[thread_position_in_grid]]
) {
    if (tid == 0u) {
        cur_pos[0] += delta;
    }
}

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

static inline float dot4_nibble_pair_h(uint word, half4 x_lo, half4 x_hi) {
    half4 q_lo = half4(
        half(int(word & 0xFu) - 8),
        half(int((word >> 8u) & 0xFu) - 8),
        half(int((word >> 16u) & 0xFu) - 8),
        half(int((word >> 24u) & 0xFu) - 8)
    );
    half4 q_hi = half4(
        half(int((word >> 4u) & 0xFu) - 8),
        half(int((word >> 12u) & 0xFu) - 8),
        half(int((word >> 20u) & 0xFu) - 8),
        half(int((word >> 28u) & 0xFu) - 8)
    );
    return float(dot(q_lo, x_lo) + dot(q_hi, x_hi));
}

static inline void unpack_w4_word_h(uint word, thread half4& q_lo, thread half4& q_hi) {
    q_lo = half4(
        half(int(word & 0xFu) - 8),
        half(int((word >> 8u) & 0xFu) - 8),
        half(int((word >> 16u) & 0xFu) - 8),
        half(int((word >> 24u) & 0xFu) - 8)
    );
    q_hi = half4(
        half(int((word >> 4u) & 0xFu) - 8),
        half(int((word >> 12u) & 0xFu) - 8),
        half(int((word >> 20u) & 0xFu) - 8),
        half(int((word >> 28u) & 0xFu) - 8)
    );
}

static inline half4 unpack_i8_word_h(uint word) {
    return half4(
        half(int8_t(word & 0xFFu)),
        half(int8_t((word >> 8u) & 0xFFu)),
        half(int8_t((word >> 16u) & 0xFFu)),
        half(int8_t((word >> 24u) & 0xFFu))
    );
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
    uint2 wg                            [[threadgroup_position_in_grid]]
) {
    uint tx  = lid.x; // 0..31 (1 simdgroup = 1 row)
    uint ty  = lid.y; // 0..7
    uint tid = ty * 32u + tx;
    uint row = wg.x * 8u + ty;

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
//    4 rows per simdgroup (llama.cpp/MLX trick): carga x4 UNA vez en registros
//    y emite 4 loads independientes de w128 en paralelo -> 4x MLP, 0 B TGEM!
//    Grid: (ceil(out_f/8), 1, 1), TG: (32, 2, 1) -> 0 B threadgroup
// ---------------------------------------------------------------------------

kernel void w4_matvec(
    device const float4* x4             [[buffer(0)]],
    device const uint4*  w128           [[buffer(1)]],
    device const half*   scales         [[buffer(2)]],
    device const float*  bias           [[buffer(3)]],
    device float*        y              [[buffer(4)]],
    constant GemvW4Params& pc           [[buffer(5)]],
    uint2 lid                           [[thread_position_in_threadgroup]],
    uint2 wg                            [[threadgroup_position_in_grid]]
) {
    uint tx   = lid.x; // 0..31
    uint sg   = lid.y; // 0..1 (2 simdgroups x 4 rows = 8 rows/TG)
    uint row0 = wg.x * 8u + sg * 4u;
    if (row0 >= pc.out_f) return;

    uint n_u4 = pc.in_f >> 5u;
    uint n_groups = (pc.group_size == 32u) ? n_u4 : (pc.in_f >> 6u);
    uint hi_off   = (pc.group_size == 32u) ? 4u : 8u;

    uint r0 = row0;
    uint r1 = min(row0 + 1u, pc.out_f - 1u);
    uint r2 = min(row0 + 2u, pc.out_f - 1u);
    uint r3 = min(row0 + 3u, pc.out_f - 1u);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint idx = tx; idx < n_u4; idx += 32u) {
        uint g  = (pc.group_size == 32u) ? idx : (idx >> 1u);
        uint xb = (pc.group_size == 32u) ? (idx << 3u) : ((g << 4u) + ((idx & 1u) << 2u));

        // Load x ONCE into half4 registers and reuse across 4 rows!
        half4 xl0 = half4(x4[xb + 0u]);
        half4 xl1 = half4(x4[xb + 1u]);
        half4 xl2 = half4(x4[xb + 2u]);
        half4 xl3 = half4(x4[xb + 3u]);
        half4 xh0 = half4(x4[xb + hi_off + 0u]);
        half4 xh1 = half4(x4[xb + hi_off + 1u]);
        half4 xh2 = half4(x4[xb + hi_off + 2u]);
        half4 xh3 = half4(x4[xb + hi_off + 3u]);

        uint4 w0 = w128[r0 * n_u4 + idx];
        uint4 w1 = w128[r1 * n_u4 + idx];
        uint4 w2 = w128[r2 * n_u4 + idx];
        uint4 w3 = w128[r3 * n_u4 + idx];

        float sc0 = float(scales[r0 * n_groups + g]);
        float sc1 = float(scales[r1 * n_groups + g]);
        float sc2 = float(scales[r2 * n_groups + g]);
        float sc3 = float(scales[r3 * n_groups + g]);

        float p0 = dot4_nibble_pair_h(w0.x, xl0, xh0) + dot4_nibble_pair_h(w0.y, xl1, xh1)
                 + dot4_nibble_pair_h(w0.z, xl2, xh2) + dot4_nibble_pair_h(w0.w, xl3, xh3);
        float p1 = dot4_nibble_pair_h(w1.x, xl0, xh0) + dot4_nibble_pair_h(w1.y, xl1, xh1)
                 + dot4_nibble_pair_h(w1.z, xl2, xh2) + dot4_nibble_pair_h(w1.w, xl3, xh3);
        float p2 = dot4_nibble_pair_h(w2.x, xl0, xh0) + dot4_nibble_pair_h(w2.y, xl1, xh1)
                 + dot4_nibble_pair_h(w2.z, xl2, xh2) + dot4_nibble_pair_h(w2.w, xl3, xh3);
        float p3 = dot4_nibble_pair_h(w3.x, xl0, xh0) + dot4_nibble_pair_h(w3.y, xl1, xh1)
                 + dot4_nibble_pair_h(w3.z, xl2, xh2) + dot4_nibble_pair_h(w3.w, xl3, xh3);

        acc0 = fma(p0, sc0, acc0);
        acc1 = fma(p1, sc1, acc1);
        acc2 = fma(p2, sc2, acc2);
        acc3 = fma(p3, sc3, acc3);
    }

    float t0 = simd_sum(acc0);
    float t1 = simd_sum(acc1);
    float t2 = simd_sum(acc2);
    float t3 = simd_sum(acc3);

    if (tx == 0u) {
        if (row0 + 0u < pc.out_f) {
            if (pc.has_bias != 0u) t0 += bias[row0 + 0u];
            y[row0 + 0u] = (pc.add_residual != 0u) ? (y[row0 + 0u] + t0) : t0;
        }
        if (row0 + 1u < pc.out_f) {
            if (pc.has_bias != 0u) t1 += bias[row0 + 1u];
            y[row0 + 1u] = (pc.add_residual != 0u) ? (y[row0 + 1u] + t1) : t1;
        }
        if (row0 + 2u < pc.out_f) {
            if (pc.has_bias != 0u) t2 += bias[row0 + 2u];
            y[row0 + 2u] = (pc.add_residual != 0u) ? (y[row0 + 2u] + t2) : t2;
        }
        if (row0 + 3u < pc.out_f) {
            if (pc.has_bias != 0u) t3 += bias[row0 + 3u];
            y[row0 + 3u] = (pc.add_residual != 0u) ? (y[row0 + 3u] + t3) : t3;
        }
    }
}

// ---------------------------------------------------------------------------
// 4b. w4_gemm_batch (4 rows/simdgroup x up to 6 tokens, 0 B TGEM, 0 barriers!)
//     Exact same 100% coalesced 512-byte w128 loads & 4x x-reuse as w4_matvec!
//     Grid: (ceil(out_f/8), ceil(B/6), 1), TG: (32, 2, 1) -> 0 B threadgroup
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
    uint tx   = lid.x; // 0..31
    uint sg   = lid.y; // 0..1 (2 simdgroups x 4 rows = 8 rows/TG)
    uint row0 = wg.x * 8u + sg * 4u;
    uint t0   = wg.y * 6u;
    if (row0 >= pc.out_f || t0 >= pc.batch_size) return;
    uint tn   = min(6u, pc.batch_size - t0);

    uint r0 = row0;
    uint r1 = min(row0 + 1u, pc.out_f - 1u);
    uint r2 = min(row0 + 2u, pc.out_f - 1u);
    uint r3 = min(row0 + 3u, pc.out_f - 1u);

    float a00 = 0.0f, a10 = 0.0f, a20 = 0.0f, a30 = 0.0f;
    float a01 = 0.0f, a11 = 0.0f, a21 = 0.0f, a31 = 0.0f;
    float a02 = 0.0f, a12 = 0.0f, a22 = 0.0f, a32 = 0.0f;
    float a03 = 0.0f, a13 = 0.0f, a23 = 0.0f, a33 = 0.0f;
    float a04 = 0.0f, a14 = 0.0f, a24 = 0.0f, a34 = 0.0f;
    float a05 = 0.0f, a15 = 0.0f, a25 = 0.0f, a35 = 0.0f;

    uint n_x4     = pc.in_f >> 2u;
    uint n_u4     = pc.in_f >> 5u;
    uint n_groups = (pc.group_size == 32u) ? n_u4 : (pc.in_f >> 6u);
    uint hi_off   = (pc.group_size == 32u) ? 4u : 8u;

    for (uint idx = tx; idx < n_u4; idx += 32u) {
        uint g  = (pc.group_size == 32u) ? idx : (idx >> 1u);
        uint xb = (pc.group_size == 32u) ? (idx << 3u) : ((g << 4u) + ((idx & 1u) << 2u));

        // 100% coalesced 512-byte weight loads for 4 rows (identical to w4_matvec!)
        uint4 w0 = w128[r0 * n_u4 + idx];
        uint4 w1 = w128[r1 * n_u4 + idx];
        uint4 w2 = w128[r2 * n_u4 + idx];
        uint4 w3 = w128[r3 * n_u4 + idx];

        float sc0 = float(scales[r0 * n_groups + g]);
        float sc1 = float(scales[r1 * n_groups + g]);
        float sc2 = float(scales[r2 * n_groups + g]);
        float sc3 = float(scales[r3 * n_groups + g]);

        #define W4_4R_TOK(BT, A0, A1, A2, A3) do { \
            uint xo = (t0 + (BT)) * n_x4 + xb; \
            half4 xl0 = half4(x4[xo + 0u]); \
            half4 xl1 = half4(x4[xo + 1u]); \
            half4 xl2 = half4(x4[xo + 2u]); \
            half4 xl3 = half4(x4[xo + 3u]); \
            half4 xh0 = half4(x4[xo + hi_off + 0u]); \
            half4 xh1 = half4(x4[xo + hi_off + 1u]); \
            half4 xh2 = half4(x4[xo + hi_off + 2u]); \
            half4 xh3 = half4(x4[xo + hi_off + 3u]); \
            float p0 = dot4_nibble_pair_h(w0.x, xl0, xh0) + dot4_nibble_pair_h(w0.y, xl1, xh1) \
                     + dot4_nibble_pair_h(w0.z, xl2, xh2) + dot4_nibble_pair_h(w0.w, xl3, xh3); \
            float p1 = dot4_nibble_pair_h(w1.x, xl0, xh0) + dot4_nibble_pair_h(w1.y, xl1, xh1) \
                     + dot4_nibble_pair_h(w1.z, xl2, xh2) + dot4_nibble_pair_h(w1.w, xl3, xh3); \
            float p2 = dot4_nibble_pair_h(w2.x, xl0, xh0) + dot4_nibble_pair_h(w2.y, xl1, xh1) \
                     + dot4_nibble_pair_h(w2.z, xl2, xh2) + dot4_nibble_pair_h(w2.w, xl3, xh3); \
            float p3 = dot4_nibble_pair_h(w3.x, xl0, xh0) + dot4_nibble_pair_h(w3.y, xl1, xh1) \
                     + dot4_nibble_pair_h(w3.z, xl2, xh2) + dot4_nibble_pair_h(w3.w, xl3, xh3); \
            (A0) = fma(p0, sc0, (A0)); \
            (A1) = fma(p1, sc1, (A1)); \
            (A2) = fma(p2, sc2, (A2)); \
            (A3) = fma(p3, sc3, (A3)); \
        } while (0)

        W4_4R_TOK(0u, a00, a10, a20, a30);
        if (tn > 1u) W4_4R_TOK(1u, a01, a11, a21, a31);
        if (tn > 2u) W4_4R_TOK(2u, a02, a12, a22, a32);
        if (tn > 3u) W4_4R_TOK(3u, a03, a13, a23, a33);
        if (tn > 4u) W4_4R_TOK(4u, a04, a14, a24, a34);
        if (tn > 5u) W4_4R_TOK(5u, a05, a15, a25, a35);
        #undef W4_4R_TOK
    }

    float b0 = (pc.has_bias != 0u) ? bias[r0] : 0.0f;
    float b1 = (pc.has_bias != 0u && row0 + 1u < pc.out_f) ? bias[r1] : 0.0f;
    float b2 = (pc.has_bias != 0u && row0 + 2u < pc.out_f) ? bias[r2] : 0.0f;
    float b3 = (pc.has_bias != 0u && row0 + 3u < pc.out_f) ? bias[r3] : 0.0f;

    #define W4_4R_STORE(BT, A0, A1, A2, A3) do { \
        float s0 = simd_sum(A0); \
        float s1 = simd_sum(A1); \
        float s2 = simd_sum(A2); \
        float s3 = simd_sum(A3); \
        if (tx == 0u) { \
            uint yb = (t0 + (BT)) * pc.out_f + row0; \
            if (row0 + 0u < pc.out_f) y[yb + 0u] = (pc.add_residual != 0u) ? (y[yb + 0u] + s0 + b0) : (s0 + b0); \
            if (row0 + 1u < pc.out_f) y[yb + 1u] = (pc.add_residual != 0u) ? (y[yb + 1u] + s1 + b1) : (s1 + b1); \
            if (row0 + 2u < pc.out_f) y[yb + 2u] = (pc.add_residual != 0u) ? (y[yb + 2u] + s2 + b2) : (s2 + b2); \
            if (row0 + 3u < pc.out_f) y[yb + 3u] = (pc.add_residual != 0u) ? (y[yb + 3u] + s3 + b3) : (s3 + b3); \
        } \
    } while (0)

    W4_4R_STORE(0u, a00, a10, a20, a30);
    if (tn > 1u) W4_4R_STORE(1u, a01, a11, a21, a31);
    if (tn > 2u) W4_4R_STORE(2u, a02, a12, a22, a32);
    if (tn > 3u) W4_4R_STORE(3u, a03, a13, a23, a33);
    if (tn > 4u) W4_4R_STORE(4u, a04, a14, a24, a34);
    if (tn > 5u) W4_4R_STORE(5u, a05, a15, a25, a35);
    #undef W4_4R_STORE
}

// ---------------------------------------------------------------------------
// 4c. w4_gemm_simdgroup (Hardware simdgroup_half8x8 -> 2x simdgroup_float8x8)
//     Usado para B >= 2 (verify_tokens M=2..8 y prefill) cuando in_f % 64 == 0!
//     BM = 32 (2 simdgroups x 16 rows = 2 acumuladores c0, c1 -> 2x ILP!),
//     BK = 64, BN = 8 tokens -> SOLO 6 KB TGEM (5 TGs/core en M1 Pro!).
//     64 threads = 32 rows x 2 uint4s (0 redundancia) + coalesced float4 s_X!
//     Grid: (ceil(out_f/32), ceil(B/8), 1), TG: (32, 2, 1)
// ---------------------------------------------------------------------------

kernel void w4_gemm_simdgroup(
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
    uint sg  = lid.y; // 0..1 (2 simdgroups x 16 rows = 32 output rows)
    uint tid = sg * 32u + tx; // 0..63

    uint row_tg = wg.x * 32u;
    uint t0     = wg.y * 8u;
    if (row_tg >= pc.out_f || t0 >= pc.batch_size) return;

    threadgroup half  s_W[32 * 64]; // 4 KB: 32 rows x 64 cols
    threadgroup half  s_X[64 * 8];  // 1 KB: 64 cols x 8 tokens
    threadgroup float s_C[32 * 8];  // 1 KB: 32 rows x 8 tokens (total 6 KB!)

    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint n_x4     = pc.in_f >> 2u;
    uint n_u4     = pc.in_f >> 5u; // 32 weights per uint4
    uint n_k64    = pc.in_f >> 6u; // 64 weights per BK iteration
    uint n_groups = (pc.group_size == 32u) ? n_u4 : n_k64;

    uint r_loc = tid >> 1u; // 0..31
    uint g_loc = tid & 1u;  // 0..1
    uint row   = row_tg + r_loc;

    uint k4    = tid & 15u; // 0..15 (16 contiguous float4s = 64 floats = 256 B coalesced!)
    uint bt0   = tid >> 4u; // 0..3
    uint bt1   = bt0 + 4u;  // 4..7

    for (uint kb = 0u; kb < n_k64; ++kb) {
        // 1. Load & dequant s_W[32][64] (64 threads = 32 rows x 2 uint4s, 0 redundant reads!)
        if (row < pc.out_f) {
            uint u4_idx = (kb << 1u) + g_loc;
            uint4 w4 = w128[row * n_u4 + u4_idx];
            uint g   = (pc.group_size == 32u) ? u4_idx : kb;
            half sc  = scales[row * n_groups + g];
            half4 ql0, qh0, ql1, qh1, ql2, qh2, ql3, qh3;
            unpack_w4_word_h(w4.x, ql0, qh0);
            unpack_w4_word_h(w4.y, ql1, qh1);
            unpack_w4_word_h(w4.z, ql2, qh2);
            unpack_w4_word_h(w4.w, ql3, qh3);
            ql0 *= sc; qh0 *= sc; ql1 *= sc; qh1 *= sc;
            ql2 *= sc; qh2 *= sc; ql3 *= sc; qh3 *= sc;

            uint b_lo = (pc.group_size == 32u) ? (r_loc * 64u + g_loc * 32u) : (r_loc * 64u + g_loc * 16u);
            uint b_hi = (pc.group_size == 32u) ? (b_lo + 16u) : (b_lo + 32u);
            *(threadgroup half4*)(&s_W[b_lo + 0u])  = ql0;
            *(threadgroup half4*)(&s_W[b_lo + 4u])  = ql1;
            *(threadgroup half4*)(&s_W[b_lo + 8u])  = ql2;
            *(threadgroup half4*)(&s_W[b_lo + 12u]) = ql3;
            *(threadgroup half4*)(&s_W[b_hi + 0u])  = qh0;
            *(threadgroup half4*)(&s_W[b_hi + 4u])  = qh1;
            *(threadgroup half4*)(&s_W[b_hi + 8u])  = qh2;
            *(threadgroup half4*)(&s_W[b_hi + 12u]) = qh3;
        } else {
            uint b0 = r_loc * 64u + g_loc * 32u;
            for (uint j = 0u; j < 32u; j += 4u) {
                *(threadgroup half4*)(&s_W[b0 + j]) = half4(0.0h);
            }
        }

        // 2. Coalesced float4 load of s_X[64][8] (64 threads x 2 float4s = 512 halfs)
        uint k_base = (kb << 4u) + k4;
        uint k_dst  = (k4 << 2u) * 8u;
        half4 xv0 = (t0 + bt0 < pc.batch_size) ? half4(x4[(t0 + bt0) * n_x4 + k_base]) : half4(0.0h);
        half4 xv1 = (t0 + bt1 < pc.batch_size) ? half4(x4[(t0 + bt1) * n_x4 + k_base]) : half4(0.0h);
        s_X[k_dst + 0u  + bt0] = xv0.x;
        s_X[k_dst + 8u  + bt0] = xv0.y;
        s_X[k_dst + 16u + bt0] = xv0.z;
        s_X[k_dst + 24u + bt0] = xv0.w;
        s_X[k_dst + 0u  + bt1] = xv1.x;
        s_X[k_dst + 8u  + bt1] = xv1.y;
        s_X[k_dst + 16u + bt1] = xv1.z;
        s_X[k_dst + 24u + bt1] = xv1.w;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. 8x interleaved 2-accumulator simdgroup_multiply_accumulate over BK=64
        uint w_sg0 = (sg * 16u + 0u) * 64u;
        uint w_sg1 = (sg * 16u + 8u) * 64u;
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b_frag;
            simdgroup_load(b_frag, &s_X[ks * 8u], 8);
            simdgroup_load(a0, &s_W[w_sg0 + ks], 64);
            simdgroup_load(a1, &s_W[w_sg1 + ks], 64);
            simdgroup_multiply_accumulate(c0, a0, b_frag, c0);
            simdgroup_multiply_accumulate(c1, a1, b_frag, c1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c0, &s_C[(sg * 16u + 0u) * 8u], 8);
    simdgroup_store(c1, &s_C[(sg * 16u + 8u) * 8u], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < 256u; e += 64u) {
        uint r_loc2 = e >> 3u;
        uint bt     = e & 7u;
        uint r2     = row_tg + r_loc2;
        uint tok    = t0 + bt;
        if (r2 < pc.out_f && tok < pc.batch_size) {
            float val = s_C[e];
            if (pc.has_bias != 0u) val += bias[r2];
            uint y_idx = tok * pc.out_f + r2;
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
    uint2 wg                            [[threadgroup_position_in_grid]]
) {
    uint tx  = lid.x; // 0..31
    uint ty  = lid.y; // 0..7
    uint tid = ty * 32u + tx;

    threadgroup uint4 s_cb[256]; // 4 KB
    s_cb[tid] = cb_u4[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = wg.x * 8u + ty;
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
// 7. w8_matvec & w8_gemm_simdgroup & w8_gemm_batch (W8_SYM_PC — lm_head, Full-Attn, L0/L31)
//    w8_matvec: 0 B TGEM -> máxima ocupación! Grid: (ceil(out_f/4), 1, 1), TG: (32, 4, 1)
//    w8_gemm_simdgroup: hardware simdgroup_half8x8 -> float8x8 para B >= 2!
// ---------------------------------------------------------------------------

kernel void w8_matvec(
    device const float4* x4             [[buffer(0)]],
    device const uint4*  w128           [[buffer(1)]],
    device const half*   scales         [[buffer(2)]],
    device const float*  bias           [[buffer(3)]],
    device float*        y              [[buffer(4)]],
    constant GemvW8Params& pc           [[buffer(5)]],
    uint2 lid                           [[thread_position_in_threadgroup]],
    uint2 wg                            [[threadgroup_position_in_grid]]
) {
    uint tx   = lid.x; // 0..31
    uint sg   = lid.y; // 0..1 (2 simdgroups x 4 rows = 8 rows/TG)
    uint row0 = wg.x * 8u + sg * 4u;
    if (row0 >= pc.out_f) return;

    uint k16 = pc.in_f >> 4u;
    uint r0 = row0;
    uint r1 = min(row0 + 1u, pc.out_f - 1u);
    uint r2 = min(row0 + 2u, pc.out_f - 1u);
    uint r3 = min(row0 + 3u, pc.out_f - 1u);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint i = tx; i < k16; i += 32u) {
        uint xb = i << 2u;
        half4 x0 = half4(x4[xb + 0u]);
        half4 x1 = half4(x4[xb + 1u]);
        half4 x2 = half4(x4[xb + 2u]);
        half4 x3 = half4(x4[xb + 3u]);

        uint4 b0 = w128[r0 * k16 + i];
        uint4 b1 = w128[r1 * k16 + i];
        uint4 b2 = w128[r2 * k16 + i];
        uint4 b3 = w128[r3 * k16 + i];

        acc0 += float(dot(unpack_i8_word_h(b0.x), x0) + dot(unpack_i8_word_h(b0.y), x1)
                    + dot(unpack_i8_word_h(b0.z), x2) + dot(unpack_i8_word_h(b0.w), x3));
        acc1 += float(dot(unpack_i8_word_h(b1.x), x0) + dot(unpack_i8_word_h(b1.y), x1)
                    + dot(unpack_i8_word_h(b1.z), x2) + dot(unpack_i8_word_h(b1.w), x3));
        acc2 += float(dot(unpack_i8_word_h(b2.x), x0) + dot(unpack_i8_word_h(b2.y), x1)
                    + dot(unpack_i8_word_h(b2.z), x2) + dot(unpack_i8_word_h(b2.w), x3));
        acc3 += float(dot(unpack_i8_word_h(b3.x), x0) + dot(unpack_i8_word_h(b3.y), x1)
                    + dot(unpack_i8_word_h(b3.z), x2) + dot(unpack_i8_word_h(b3.w), x3));
    }

    float t0 = simd_sum(acc0);
    float t1 = simd_sum(acc1);
    float t2 = simd_sum(acc2);
    float t3 = simd_sum(acc3);

    if (tx == 0u) {
        if (row0 + 0u < pc.out_f) {
            t0 *= float(scales[row0 + 0u]);
            if (pc.has_bias != 0u) t0 += bias[row0 + 0u];
            y[row0 + 0u] = (pc.add_residual != 0u) ? (y[row0 + 0u] + t0) : t0;
        }
        if (row0 + 1u < pc.out_f) {
            t1 *= float(scales[row0 + 1u]);
            if (pc.has_bias != 0u) t1 += bias[row0 + 1u];
            y[row0 + 1u] = (pc.add_residual != 0u) ? (y[row0 + 1u] + t1) : t1;
        }
        if (row0 + 2u < pc.out_f) {
            t2 *= float(scales[row0 + 2u]);
            if (pc.has_bias != 0u) t2 += bias[row0 + 2u];
            y[row0 + 2u] = (pc.add_residual != 0u) ? (y[row0 + 2u] + t2) : t2;
        }
        if (row0 + 3u < pc.out_f) {
            t3 *= float(scales[row0 + 3u]);
            if (pc.has_bias != 0u) t3 += bias[row0 + 3u];
            y[row0 + 3u] = (pc.add_residual != 0u) ? (y[row0 + 3u] + t3) : t3;
        }
    }
}

kernel void w8_gemm_simdgroup(
    device const float*  x              [[buffer(0)]],
    device const uint4*  w128           [[buffer(1)]],
    device const half*   scales         [[buffer(2)]],
    device const float*  bias           [[buffer(3)]],
    device float*        y              [[buffer(4)]],
    constant GemvW8Params& pc           [[buffer(5)]],
    uint2 lid                           [[thread_position_in_threadgroup]],
    uint2 wg                            [[threadgroup_position_in_grid]]
) {
    uint tx  = lid.x; // 0..31
    uint sg  = lid.y; // 0..3 (4 simdgroups -> 32 output rows)
    uint tid = sg * 32u + tx;

    uint row_tg = wg.x * 32u;
    uint t0     = wg.y * 8u;
    if (row_tg >= pc.out_f || t0 >= pc.batch_size) return;

    threadgroup half  s_W[32 * 32]; // 2 KB: 32 rows x 32 cols
    threadgroup half  s_X[32 * 8];  // 512 B: 32 cols x 8 tokens
    threadgroup float s_C[32 * 8];  // 1 KB: 32 rows x 8 tokens

    simdgroup_float8x8 c_frag = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint k16 = pc.in_f >> 4u;
    uint k32 = pc.in_f >> 5u;

    for (uint kb = 0u; kb < k32; ++kb) {
        for (uint e = tid; e < 256u; e += 128u) {
            uint k_local = e >> 3u;
            uint bt      = e & 7u;
            uint tok_idx = t0 + bt;
            float xv = (tok_idx < pc.batch_size) ? x[tok_idx * pc.in_f + (kb << 5u) + k_local] : 0.0f;
            s_X[e] = half(xv);
        }

        uint r_loc = tid >> 2u; // 0..31
        uint c_loc = tid & 3u;  // 0..3 (each loads 2 uint32 = 8 int8s)
        uint row   = row_tg + r_loc;
        uint base  = r_loc * 32u + (c_loc << 3u);
        if (row < pc.out_f) {
            uint4 blk = w128[row * k16 + (kb << 1u) + (c_loc >> 1u)];
            uint w0 = ((c_loc & 1u) == 0u) ? blk.x : blk.z;
            uint w1 = ((c_loc & 1u) == 0u) ? blk.y : blk.w;
            s_W[base + 0u] = half(int8_t(w0 & 0xFFu));
            s_W[base + 1u] = half(int8_t((w0 >> 8u) & 0xFFu));
            s_W[base + 2u] = half(int8_t((w0 >> 16u) & 0xFFu));
            s_W[base + 3u] = half(int8_t((w0 >> 24u) & 0xFFu));
            s_W[base + 4u] = half(int8_t(w1 & 0xFFu));
            s_W[base + 5u] = half(int8_t((w1 >> 8u) & 0xFFu));
            s_W[base + 6u] = half(int8_t((w1 >> 16u) & 0xFFu));
            s_W[base + 7u] = half(int8_t((w1 >> 24u) & 0xFFu));
        } else {
            for (uint j = 0u; j < 8u; ++j) s_W[base + j] = half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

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
            float val = s_C[e] * float(scales[row]);
            if (pc.has_bias != 0u) val += bias[row];
            uint y_idx = tok * pc.out_f + row;
            y[y_idx] = (pc.add_residual != 0u) ? (y[y_idx] + val) : val;
        }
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
    if (t0 >= pc.batch_size) return;
    uint tn  = min(8u, pc.batch_size - t0);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    uint n_x4 = pc.in_f >> 2u;

    if (row < pc.out_f) {
        uint k16 = pc.in_f >> 4u;
        uint row_base = row * k16;
        for (uint i = tx; i < k16; i += 32u) {
            uint4 blk = w128[row_base + i];
            uint xb = i << 2u;
            half4 w0 = unpack_i8_word_h(blk.x);
            half4 w1 = unpack_i8_word_h(blk.y);
            half4 w2 = unpack_i8_word_h(blk.z);
            half4 w3 = unpack_i8_word_h(blk.w);

            #define W8_DOT_TOK(BT, ACC) do { \
                uint xo = (t0 + (BT)) * n_x4 + xb; \
                half p = dot(w0, half4(x4[xo + 0u])) + dot(w1, half4(x4[xo + 1u])) \
                       + dot(w2, half4(x4[xo + 2u])) + dot(w3, half4(x4[xo + 3u])); \
                (ACC) += float(p); \
            } while (0)

            W8_DOT_TOK(0u, acc0);
            if (tn > 1u) W8_DOT_TOK(1u, acc1);
            if (tn > 2u) W8_DOT_TOK(2u, acc2);
            if (tn > 3u) W8_DOT_TOK(3u, acc3);
            if (tn > 4u) W8_DOT_TOK(4u, acc4);
            if (tn > 5u) W8_DOT_TOK(5u, acc5);
            if (tn > 6u) W8_DOT_TOK(6u, acc6);
            if (tn > 7u) W8_DOT_TOK(7u, acc7);
            #undef W8_DOT_TOK
        }
    }

    float sc    = (row < pc.out_f) ? float(scales[row]) : 0.0f;
    float b_val = (pc.has_bias != 0u && row < pc.out_f) ? bias[row] : 0.0f;
    #define W8_STORE_TOK(BT, ACC) do { \
        float tot = simd_sum(ACC); \
        if (tx == 0u && row < pc.out_f) { \
            uint yi = (t0 + (BT)) * pc.out_f + row; \
            float v = fma(tot, sc, b_val); \
            y[yi] = (pc.add_residual != 0u) ? (y[yi] + v) : v; \
        } \
    } while (0)

    W8_STORE_TOK(0u, acc0);
    if (tn > 1u) W8_STORE_TOK(1u, acc1);
    if (tn > 2u) W8_STORE_TOK(2u, acc2);
    if (tn > 3u) W8_STORE_TOK(3u, acc3);
    if (tn > 4u) W8_STORE_TOK(4u, acc4);
    if (tn > 5u) W8_STORE_TOK(5u, acc5);
    if (tn > 6u) W8_STORE_TOK(6u, acc6);
    if (tn > 7u) W8_STORE_TOK(7u, acc7);
    #undef W8_STORE_TOK
}

// ---------------------------------------------------------------------------
// 8. w16_matvec & fp32_matvec (FP16/W16_FP16 para w_ab/fp16_ref, FP32 fallback)
//    Explicit scalar accumulators acc0..acc3 (0 spills!), tiles of 4 tokens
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
    uint ty  = lid.y; // 0..3
    uint row = wg.x * 4u + ty;
    uint t0  = wg.y * 4u;
    if (t0 >= pc.batch_size) return;
    uint tn  = min(4u, pc.batch_size - t0);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint k4 = pc.in_f >> 2u;

    if (row < pc.out_f) {
        uint row_base = row * k4;
        for (uint i = tx; i < k4; i += 32u) {
            float4 wv = float4(w4[row_base + i]);
            acc0 += dot(wv, x4[(t0 + 0u) * k4 + i]);
            if (tn > 1u) acc1 += dot(wv, x4[(t0 + 1u) * k4 + i]);
            if (tn > 2u) acc2 += dot(wv, x4[(t0 + 2u) * k4 + i]);
            if (tn > 3u) acc3 += dot(wv, x4[(t0 + 3u) * k4 + i]);
        }
    }

    float b_val = (pc.has_bias != 0u && row < pc.out_f) ? bias[row] : 0.0f;
    float s0 = simd_sum(acc0);
    float s1 = (tn > 1u) ? simd_sum(acc1) : 0.0f;
    float s2 = (tn > 2u) ? simd_sum(acc2) : 0.0f;
    float s3 = (tn > 3u) ? simd_sum(acc3) : 0.0f;
    if (tx == 0u && row < pc.out_f) {
        uint y0 = (t0 + 0u) * pc.out_f + row;
        y[y0] = (pc.add_residual != 0u) ? (y[y0] + s0 + b_val) : (s0 + b_val);
        if (tn > 1u) {
            uint y1 = (t0 + 1u) * pc.out_f + row;
            y[y1] = (pc.add_residual != 0u) ? (y[y1] + s1 + b_val) : (s1 + b_val);
        }
        if (tn > 2u) {
            uint y2 = (t0 + 2u) * pc.out_f + row;
            y[y2] = (pc.add_residual != 0u) ? (y[y2] + s2 + b_val) : (s2 + b_val);
        }
        if (tn > 3u) {
            uint y3 = (t0 + 3u) * pc.out_f + row;
            y[y3] = (pc.add_residual != 0u) ? (y[y3] + s3 + b_val) : (s3 + b_val);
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
    uint row = wg.x * 4u + ty;
    uint t0  = wg.y * 4u;
    if (t0 >= pc.batch_size) return;
    uint tn  = min(4u, pc.batch_size - t0);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint k4 = pc.in_f >> 2u;

    if (row < pc.out_f) {
        uint row_base = row * k4;
        for (uint i = tx; i < k4; i += 32u) {
            float4 wv = w4[row_base + i];
            acc0 += dot(wv, x4[(t0 + 0u) * k4 + i]);
            if (tn > 1u) acc1 += dot(wv, x4[(t0 + 1u) * k4 + i]);
            if (tn > 2u) acc2 += dot(wv, x4[(t0 + 2u) * k4 + i]);
            if (tn > 3u) acc3 += dot(wv, x4[(t0 + 3u) * k4 + i]);
        }
    }

    float b_val = (pc.has_bias != 0u && row < pc.out_f) ? bias[row] : 0.0f;
    float s0 = simd_sum(acc0);
    float s1 = (tn > 1u) ? simd_sum(acc1) : 0.0f;
    float s2 = (tn > 2u) ? simd_sum(acc2) : 0.0f;
    float s3 = (tn > 3u) ? simd_sum(acc3) : 0.0f;
    if (tx == 0u && row < pc.out_f) {
        uint y0 = (t0 + 0u) * pc.out_f + row;
        y[y0] = (pc.add_residual != 0u) ? (y[y0] + s0 + b_val) : (s0 + b_val);
        if (tn > 1u) {
            uint y1 = (t0 + 1u) * pc.out_f + row;
            y[y1] = (pc.add_residual != 0u) ? (y[y1] + s1 + b_val) : (s1 + b_val);
        }
        if (tn > 2u) {
            uint y2 = (t0 + 2u) * pc.out_f + row;
            y[y2] = (pc.add_residual != 0u) ? (y[y2] + s2 + b_val) : (s2 + b_val);
        }
        if (tn > 3u) {
            uint y3 = (t0 + 3u) * pc.out_f + row;
            y[y3] = (pc.add_residual != 0u) ? (y[y3] + s3 + b_val) : (s3 + b_val);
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
// 10. GDN: Delta Rule FP32 (Register-resident Split-K: 1.5 KB TGEM, ZERO s_S!)
//     Grid: (num_v_heads, head_v_dim / 32, 1), TG: (32, 4, 1) -> 128 threads/TG
//     Cada hilo mantiene solo Dk/4 (<=32) floats de S en REGISTROS puros para
//     todos los B tokens (1 lectura + 1 escritura DRAM, 0 tráfico TGEM de S!).
// ---------------------------------------------------------------------------

kernel void gdn_delta(
    device const float* conv_out        [[buffer(0)]],
    device const float* ab_all          [[buffer(1)]],
    device const float* A_log           [[buffer(2)]],
    device const float* dt_bias         [[buffer(3)]],
    device float*       S_all           [[buffer(4)]],
    device float*       out_raw         [[buffer(5)]],
    constant GdnDeltaParams& pc         [[buffer(6)]],
    uint2 lid                           [[thread_position_in_threadgroup]],
    uint2 wg                            [[threadgroup_position_in_grid]]
) {
    uint lane   = lid.x; // 0..31 (v column within tile)
    uint k_sg   = lid.y; // 0..3  (splits K into 4 chunks of Dk/4 <= 32)
    uint tid    = k_sg * 32u + lane;
    uint hv     = wg.x;
    uint v_tile = wg.y;
    uint v_idx  = v_tile * 32u + lane;

    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_part[4][32]; // 512 B: cross-simdgroup reduction for kv_mem & o_val
    threadgroup float s_red_q[4];
    threadgroup float s_red_k[4];

    uint rep     = pc.num_v_heads / pc.num_k_heads;
    uint hk      = hv / rep;
    uint key_dim = pc.num_k_heads * pc.head_k_dim;
    uint val_dim = pc.num_v_heads * pc.head_v_dim;
    uint S_base  = hv * pc.head_k_dim * pc.head_v_dim;

    uint k_chunk = pc.head_k_dim >> 2u; // 32 for Dk=128, 8 for Dk=32
    uint k_start = k_sg * k_chunk;

    float a_log_exp   = exp(A_log[hv]);
    float dt_b        = dt_bias[hv];
    float inv_sqrt_dk = rsqrt(float(pc.head_k_dim));

    // Load S slice [k_start .. k_start+k_chunk-1][v_idx] ONCE into registers!
    float s_reg[32];
    if (k_chunk == 32u) {
        #pragma unroll
        for (uint j = 0u; j < 32u; ++j) {
            s_reg[j] = S_all[S_base + (k_start + j) * pc.head_v_dim + v_idx];
        }
    } else {
        for (uint j = 0u; j < k_chunk; ++j) {
            s_reg[j] = S_all[S_base + (k_start + j) * pc.head_v_dim + v_idx];
        }
    }

    for (uint t = 0u; t < pc.batch_size; ++t) {
        uint c_off  = t * pc.conv_dim;
        uint q_base = c_off + hk * pc.head_k_dim;
        uint k_base = c_off + key_dim + hk * pc.head_k_dim;
        uint v_base = c_off + 2u * key_dim + hv * pc.head_v_dim;

        // 1. Cooperative L2-norm of q (with 1/sqrt(Dk)) and k across 128 threads
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        if (tid < pc.head_k_dim) {
            float qv = conv_out[q_base + tid];
            float kv = conv_out[k_base + tid];
            s_q[tid] = qv;
            s_k[tid] = kv;
            q_sq = qv * qv;
            k_sq = kv * kv;
        }
        float sq_sum = simd_sum(q_sq);
        float sk_sum = simd_sum(k_sq);
        if (lane == 0u) {
            s_red_q[k_sg] = sq_sum;
            s_red_k[k_sg] = sk_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float q_scale = rsqrt(s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3] + 1e-6f) * inv_sqrt_dk;
        float k_scale = rsqrt(s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3] + 1e-6f);
        if (tid < pc.head_k_dim) {
            s_q[tid] *= q_scale;
            s_k[tid] *= k_scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint ab_off = t * pc.ab_stride;
        float b_val = ab_all[ab_off + hv];
        float a_val = ab_all[ab_off + pc.num_v_heads + hv];
        float beta  = sigmoid_f32(b_val);
        float g     = -a_log_exp * softplus_f32(a_val + dt_b);
        float decay = exp(g);

        // 2. Pass 1 (registers!): decay S & partial kv_mem
        float kv_part = 0.0f;
        if (k_chunk == 32u) {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) {
                float sv = s_reg[j] * decay;
                s_reg[j] = sv;
                kv_part  = fma(sv, s_k[k_start + j], kv_part);
            }
        } else {
            for (uint j = 0u; j < k_chunk; ++j) {
                float sv = s_reg[j] * decay;
                s_reg[j] = sv;
                kv_part  = fma(sv, s_k[k_start + j], kv_part);
            }
        }
        s_part[k_sg][lane] = kv_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kv_mem = s_part[0][lane] + s_part[1][lane] + s_part[2][lane] + s_part[3][lane];
        float delta  = (conv_out[v_base + v_idx] - kv_mem) * beta;

        // 3. Pass 2 (registers!): rank-1 update & partial o_val
        float o_part = 0.0f;
        if (k_chunk == 32u) {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) {
                float s_new = fma(s_k[k_start + j], delta, s_reg[j]);
                s_reg[j] = s_new;
                o_part   = fma(s_new, s_q[k_start + j], o_part);
            }
        } else {
            for (uint j = 0u; j < k_chunk; ++j) {
                float s_new = fma(s_k[k_start + j], delta, s_reg[j]);
                s_reg[j] = s_new;
                o_part   = fma(s_new, s_q[k_start + j], o_part);
            }
        }
        s_part[k_sg][lane] = o_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k_sg == 0u) {
            float o_tot = s_part[0][lane] + s_part[1][lane] + s_part[2][lane] + s_part[3][lane];
            out_raw[t * val_dim + hv * pc.head_v_dim + v_idx] = o_tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write final S slice back to device memory ONCE
    if (k_chunk == 32u) {
        #pragma unroll
        for (uint j = 0u; j < 32u; ++j) {
            S_all[S_base + (k_start + j) * pc.head_v_dim + v_idx] = s_reg[j];
        }
    } else {
        for (uint j = 0u; j < k_chunk; ++j) {
            S_all[S_base + (k_start + j) * pc.head_v_dim + v_idx] = s_reg[j];
        }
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
// 13. QSA FlashDecoding Split-K (Zero-TGEM, Zero-Barrier, half4 ALU!)
//     Grid: (num_kv_heads, num_splits, ceil(B/4)), TG: (32, rep * min(4, B), 1)
//     half4 dot products -> 2x ALU speed on M1 Pro!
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
    uint3 lid                           [[thread_position_in_threadgroup]],
    uint3 wg                            [[threadgroup_position_in_grid]]
) {
    uint tx    = lid.x; // 0..31 (1 simdgroup per (tok, hq))
    uint rep   = pc.num_q_heads / pc.num_kv_heads;
    uint hkv   = wg.x;
    uint split = wg.y;
    uint tok_local = lid.y / rep;
    uint gqa_local = lid.y - tok_local * rep;
    uint tok   = wg.z * 4u + tok_local;
    uint hq    = hkv * rep + gqa_local;
    if (tok >= pc.batch_size || hq >= pc.num_q_heads) return;

    uint E = pc.head_dim >> 5u; // 2 (D=64), 4 (D=128), 8 (D=256)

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
        half4 qh0 = half4(q_reg[0], q_reg[1], q_reg[2], q_reg[3]);
        half4 qh1 = (E == 8u) ? half4(q_reg[4], q_reg[5], q_reg[6], q_reg[7]) : half4(0.0h);

        for (uint t = t_start; t < t_end; ++t) {
            uint sc_off = t * pc.num_kv_heads + hkv;
            float k_sc = k_scales[sc_off];
            float v_sc = v_scales[sc_off];
            uint kv_u32_base = sc_off * d4;

            float dot_local = 0.0f;
            if (E == 8u) {
                uint kw0 = k_cache[kv_u32_base + tx * 2u + 0u];
                uint kw1 = k_cache[kv_u32_base + tx * 2u + 1u];
                dot_local = float(dot(qh0, unpack_i8_word_h(kw0)) + dot(qh1, unpack_i8_word_h(kw1)));
            } else if (E == 4u) {
                uint kw = k_cache[kv_u32_base + tx];
                dot_local = float(dot(qh0, unpack_i8_word_h(kw)));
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
                float4 vf0 = float4(unpack_i8_word_h(vw0));
                float4 vf1 = float4(unpack_i8_word_h(vw1));
                o_acc[0] = fma(pv_sc, vf0.x, o_acc[0] * alpha);
                o_acc[1] = fma(pv_sc, vf0.y, o_acc[1] * alpha);
                o_acc[2] = fma(pv_sc, vf0.z, o_acc[2] * alpha);
                o_acc[3] = fma(pv_sc, vf0.w, o_acc[3] * alpha);
                o_acc[4] = fma(pv_sc, vf1.x, o_acc[4] * alpha);
                o_acc[5] = fma(pv_sc, vf1.y, o_acc[5] * alpha);
                o_acc[6] = fma(pv_sc, vf1.z, o_acc[6] * alpha);
                o_acc[7] = fma(pv_sc, vf1.w, o_acc[7] * alpha);
            } else if (E == 4u) {
                uint vw = v_cache[kv_u32_base + tx];
                float4 vf = float4(unpack_i8_word_h(vw));
                o_acc[0] = fma(pv_sc, vf.x, o_acc[0] * alpha);
                o_acc[1] = fma(pv_sc, vf.y, o_acc[1] * alpha);
                o_acc[2] = fma(pv_sc, vf.z, o_acc[2] * alpha);
                o_acc[3] = fma(pv_sc, vf.w, o_acc[3] * alpha);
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

// kernels/cuda/sk_gemv_w4_w8.cu — Super-Kernel 1: GEMV optimizado (uint4, x_h2, E8P 2b, W3, W8) + GEMM batcheado prefill (M<=16)
#include "common.cuh"
#include "e8_codebook.cuh"

namespace codi::cuda_kernels {
namespace {

__constant__ float c_lloyd_2b[4] = {-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f};
__constant__ float c_lloyd_3b[8] = {
    -2.1519457f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519457f
};

// Repacking GPU W4 canónico -> half2-ready por fila (<3 ms en open)
__global__ void k_repack_w4_canonical_to_h2(const uint8_t* __restrict__ src,
                                            const __half* __restrict__ src_scales,
                                            uint32_t* __restrict__ dst,
                                            __half* __restrict__ dst_scales,
                                            int out_f, int in_f, int group_size) {
    int total_words = out_f * (in_f >> 3);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_words) return;

    int words_per_row = in_f >> 3;
    int words_per_g = group_size >> 3;
    int n_groups = in_f / group_size;

    int row = idx / words_per_row;
    int w_in_row = idx % words_per_row;
    int g = w_in_row / words_per_g;
    int w_in_g = w_in_row % words_per_g;
    int off_in_g = w_in_g * 8;
    int half = group_size >> 1;

    const uint8_t* g_ptr = src + static_cast<size_t>(row) * (in_f >> 1) + g * half;

    uint32_t u[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int pos = off_in_g + i;
        u[i] = (pos < half) ? (g_ptr[pos] & 0x0Fu) : ((g_ptr[pos - half] >> 4) & 0x0Fu);
    }

    dst[idx] = (u[0]) | (u[2] << 4) | (u[4] << 8) | (u[6] << 12) |
               (u[1] << 16) | (u[3] << 20) | (u[5] << 24) | (u[7] << 28);

    if (w_in_g == 0) {
        size_t s_idx = static_cast<size_t>(row) * n_groups + g;
        dst_scales[s_idx] = src_scales[s_idx];
    }
}

// ---------------------------------------------------------------------------
// Embed lookup (M=1 y batcheado M<=kPrefillTile) con soporte W8_SYM_PC podado
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t resolve_embed_row(uint32_t tok, const int32_t* orig_to_act,
                                                      uint32_t full_vocab_size, uint32_t fallback_act_id) {
    if (orig_to_act == nullptr) return tok;
    if (tok >= full_vocab_size) return fallback_act_id;
    int32_t act = orig_to_act[tok];
    return (act >= 0) ? static_cast<uint32_t>(act) : fallback_act_id;
}

__global__ void k_embed_lookup_f32(const float* __restrict__ w, const uint32_t* __restrict__ d_toks,
                                   const int32_t* __restrict__ orig_to_act, uint32_t full_v, uint32_t fb,
                                   float* __restrict__ out, int D) {
    int m = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        uint32_t row = resolve_embed_row(d_toks[m], orig_to_act, full_v, fb);
        out[static_cast<size_t>(m) * D + i] = w[static_cast<size_t>(row) * D + i];
    }
}

__global__ void k_embed_lookup_f16(const __half* __restrict__ w, const uint32_t* __restrict__ d_toks,
                                   const int32_t* __restrict__ orig_to_act, uint32_t full_v, uint32_t fb,
                                   float* __restrict__ out, int D) {
    int m = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        uint32_t row = resolve_embed_row(d_toks[m], orig_to_act, full_v, fb);
        out[static_cast<size_t>(m) * D + i] = __half2float(w[static_cast<size_t>(row) * D + i]);
    }
}

__global__ void k_embed_lookup_w8(const int8_t* __restrict__ w, const __half* __restrict__ scales,
                                  const uint32_t* __restrict__ d_toks,
                                  const int32_t* __restrict__ orig_to_act, uint32_t full_v, uint32_t fb,
                                  float* __restrict__ out, int D) {
    int m = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        uint32_t row = resolve_embed_row(d_toks[m], orig_to_act, full_v, fb);
        float sc = __half2float(scales[row]);
        out[static_cast<size_t>(m) * D + i] = static_cast<float>(w[static_cast<size_t>(row) * D + i]) * sc;
    }
}

// ---------------------------------------------------------------------------
// RMSNorm (M=1 con salida opcional __half2, y batcheado grid=M)
// ---------------------------------------------------------------------------

__global__ void k_rmsnorm_f32(const float* __restrict__ x, const float* __restrict__ w,
                              float* __restrict__ out, __half2* __restrict__ out_h2,
                              int D, float eps) {
    __shared__ float s_warp[16];
    int m = blockIdx.x;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int d4 = D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * D);
    float4* out4 = reinterpret_cast<float4*>(out + static_cast<size_t>(m) * D);
    uint2* out_h2_2 = (out_h2 != nullptr) ? reinterpret_cast<uint2*>(out_h2 + static_cast<size_t>(m) * (D >> 1)) : nullptr;
    const float4* w4 = (w != nullptr) ? reinterpret_cast<const float4*>(w) : nullptr;

    int lane = tid & 31;
    int wid = tid >> 5;

    // Fast path register-cached para D = 2560 (bdim = 320 -> exact 2 float4/hilo, 1 sola lectura de x!)
    if (d4 == 2 * bdim) {
        float4 v0 = x4[tid];
        float4 v1 = x4[tid + bdim];
        float sum_sq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
        sum_sq = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, sum_sq))));
        sum_sq = warp_reduce_sum(sum_sq);
        if (lane == 0) s_warp[wid] = sum_sq;
        __syncthreads();

        if (wid == 0) {
            int nwarps = bdim >> 5;
            float total = (lane < nwarps) ? s_warp[lane] : 0.0f;
            total = warp_reduce_sum(total);
            if (lane == 0) s_warp[0] = rsqrtf(total / static_cast<float>(D) + eps);
        }
        __syncthreads();
        float rrms = s_warp[0];

        float4 r0, r1;
        if (w4 != nullptr) {
            float4 gw0 = w4[tid];
            float4 gw1 = w4[tid + bdim];
            r0 = make_float4(v0.x * rrms * gw0.x, v0.y * rrms * gw0.y, v0.z * rrms * gw0.z, v0.w * rrms * gw0.w);
            r1 = make_float4(v1.x * rrms * gw1.x, v1.y * rrms * gw1.y, v1.z * rrms * gw1.z, v1.w * rrms * gw1.w);
        } else {
            r0 = make_float4(v0.x * rrms, v0.y * rrms, v0.z * rrms, v0.w * rrms);
            r1 = make_float4(v1.x * rrms, v1.y * rrms, v1.z * rrms, v1.w * rrms);
        }
        out4[tid] = r0;
        out4[tid + bdim] = r1;
        if (out_h2_2 != nullptr) {
            uint2 hpack0, hpack1;
            __half2* ph0 = reinterpret_cast<__half2*>(&hpack0);
            ph0[0] = __floats2half2_rn(r0.x, r0.y);
            ph0[1] = __floats2half2_rn(r0.z, r0.w);
            out_h2_2[tid] = hpack0;
            __half2* ph1 = reinterpret_cast<__half2*>(&hpack1);
            ph1[0] = __floats2half2_rn(r1.x, r1.y);
            ph1[1] = __floats2half2_rn(r1.z, r1.w);
            out_h2_2[tid + bdim] = hpack1;
        }
        return;
    }

    float sum_sq = 0.0f;
    for (int i = tid; i < d4; i += bdim) {
        float4 v = x4[i];
        sum_sq = fmaf(v.x, v.x, sum_sq);
        sum_sq = fmaf(v.y, v.y, sum_sq);
        sum_sq = fmaf(v.z, v.z, sum_sq);
        sum_sq = fmaf(v.w, v.w, sum_sq);
    }
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) s_warp[wid] = sum_sq;
    __syncthreads();

    if (wid == 0) {
        int nwarps = bdim >> 5;
        float total = (lane < nwarps) ? s_warp[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) s_warp[0] = rsqrtf(total / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float rrms = s_warp[0];

    for (int i = tid; i < d4; i += bdim) {
        float4 v = x4[i];
        float4 r;
        if (w4 != nullptr) {
            float4 gw = w4[i];
            r = make_float4(v.x * rrms * gw.x, v.y * rrms * gw.y, v.z * rrms * gw.z, v.w * rrms * gw.w);
        } else {
            r = make_float4(v.x * rrms, v.y * rrms, v.z * rrms, v.w * rrms);
        }
        out4[i] = r;
        if (out_h2_2 != nullptr) {
            uint2 hpack;
            __half2* ph = reinterpret_cast<__half2*>(&hpack);
            ph[0] = __floats2half2_rn(r.x, r.y);
            ph[1] = __floats2half2_rn(r.z, r.w);
            out_h2_2[i] = hpack;
        }
    }
}

// ---------------------------------------------------------------------------
// Primitivas de desempaquetado sin ramas (W4 lop3 + E8P XOR signo)
// ---------------------------------------------------------------------------

__device__ __forceinline__ __half2 unpack_u4_to_h2(uint32_t shifted_word) {
    uint32_t raw;
    asm("lop3.b32 %0, %1, 0x000F000F, 0x64006400, 0xEA;" : "=r"(raw) : "r"(shifted_word));
    __half2 h = *reinterpret_cast<const __half2*>(&raw);
    return __hsub2(h, __float2half2_rn(1032.0f));
}

__device__ __forceinline__ float dot32_w4_lds128(
    uint4 v, const uint4& x0, const uint4& x1, const uint4& x2, const uint4& x3) {
    const __half2* h0 = reinterpret_cast<const __half2*>(&x0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&x1);
    const __half2* h2 = reinterpret_cast<const __half2*>(&x2);
    const __half2* h3 = reinterpret_cast<const __half2*>(&x3);

    __half2 acc0 = __hmul2(unpack_u4_to_h2(v.x), h0[0]);
    acc0 = __hfma2(unpack_u4_to_h2(v.x >> 4),  h0[1], acc0);
    acc0 = __hfma2(unpack_u4_to_h2(v.x >> 8),  h0[2], acc0);
    acc0 = __hfma2(unpack_u4_to_h2(v.x >> 12), h0[3], acc0);
    acc0 = __hfma2(unpack_u4_to_h2(v.y),       h1[0], acc0);
    acc0 = __hfma2(unpack_u4_to_h2(v.y >> 4),  h1[1], acc0);
    acc0 = __hfma2(unpack_u4_to_h2(v.y >> 8),  h1[2], acc0);
    acc0 = __hfma2(unpack_u4_to_h2(v.y >> 12), h1[3], acc0);

    __half2 acc1 = __hmul2(unpack_u4_to_h2(v.z), h2[0]);
    acc1 = __hfma2(unpack_u4_to_h2(v.z >> 4),  h2[1], acc1);
    acc1 = __hfma2(unpack_u4_to_h2(v.z >> 8),  h2[2], acc1);
    acc1 = __hfma2(unpack_u4_to_h2(v.z >> 12), h2[3], acc1);
    acc1 = __hfma2(unpack_u4_to_h2(v.w),       h3[0], acc1);
    acc1 = __hfma2(unpack_u4_to_h2(v.w >> 4),  h3[1], acc1);
    acc1 = __hfma2(unpack_u4_to_h2(v.w >> 8),  h3[2], acc1);
    acc1 = __hfma2(unpack_u4_to_h2(v.w >> 12), h3[3], acc1);

    __half2 tot = __hadd2(acc0, acc1);
    return __half2float(__low2half(tot)) + __half2float(__high2half(tot));
}

__device__ __forceinline__ void load_x_to_smem_h2_soa(const float* __restrict__ x,
                                                      const __half2* __restrict__ x_h2,
                                                      uint4* __restrict__ s_x_soa,
                                                      int in_f, int s_stride, int tid, int bdim) {
    int n_x8 = in_f >> 3;
    if (x_h2 != nullptr) {
        const uint4* src = reinterpret_cast<const uint4*>(x_h2);
        for (int i = tid; i < n_x8; i += bdim) {
            s_x_soa[(i & 3) * s_stride + (i >> 2)] = src[i];
        }
    } else {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int i = tid; i < n_x8; i += bdim) {
            float4 a = x4[i * 2];
            float4 b = x4[i * 2 + 1];
            uint4 packed;
            __half2* ph = reinterpret_cast<__half2*>(&packed);
            ph[0] = __floats2half2_rn(a.x, a.y);
            ph[1] = __floats2half2_rn(a.z, a.w);
            ph[2] = __floats2half2_rn(b.x, b.y);
            ph[3] = __floats2half2_rn(b.z, b.w);
            s_x_soa[(i & 3) * s_stride + (i >> 2)] = packed;
        }
    }
}

__device__ __forceinline__ float dot8_e8_ldg(uint32_t code16, const uint4& x_raw) {
    uint32_t cb_idx = code16 & 0xFFu;
    uint32_t s = code16 >> 8;
    uint32_t m0 = ((s & 0x01u) << 15) | ((s & 0x02u) << 30);
    uint32_t m1 = ((s & 0x04u) << 13) | ((s & 0x08u) << 28);
    uint32_t m2 = ((s & 0x10u) << 11) | ((s & 0x20u) << 26);
    uint32_t m3 = ((s & 0x40u) << 9)  | ((s & 0x80u) << 24);
    uint4 cb = __ldg(reinterpret_cast<const uint4*>(c_e8_abs_cb_u32[cb_idx]));
    uint32_t w0 = cb.x ^ m0;
    uint32_t w1 = cb.y ^ m1;
    uint32_t w2 = cb.z ^ m2;
    uint32_t w3 = cb.w ^ m3;
    const __half2* x_h2 = reinterpret_cast<const __half2*>(&x_raw);
    __half2 acc = __hmul2(*reinterpret_cast<const __half2*>(&w0), x_h2[0]);
    acc = __hfma2(*reinterpret_cast<const __half2*>(&w1), x_h2[1], acc);
    acc = __hfma2(*reinterpret_cast<const __half2*>(&w2), x_h2[2], acc);
    acc = __hfma2(*reinterpret_cast<const __half2*>(&w3), x_h2[3], acc);
    return __half2float(__low2half(acc)) + __half2float(__high2half(acc));
}

__device__ __forceinline__ void load_x_to_smem_h2(const float* __restrict__ x,
                                                  const __half2* __restrict__ x_h2,
                                                  uint4* __restrict__ s_x_u4,
                                                  int in_f, int tid, int bdim) {
    int n_x8 = in_f >> 3;
    if (x_h2 != nullptr) {
        const uint4* src = reinterpret_cast<const uint4*>(x_h2);
        for (int i = tid; i < n_x8; i += bdim) {
            s_x_u4[i] = src[i];
        }
    } else {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int i = tid; i < n_x8; i += bdim) {
            float4 a = x4[i * 2];
            float4 b = x4[i * 2 + 1];
            uint4 packed;
            __half2* ph = reinterpret_cast<__half2*>(&packed);
            ph[0] = __floats2half2_rn(a.x, a.y);
            ph[1] = __floats2half2_rn(a.z, a.w);
            ph[2] = __floats2half2_rn(b.x, b.y);
            ph[3] = __floats2half2_rn(b.z, b.w);
            s_x_u4[i] = packed;
        }
    }
}

// ---------------------------------------------------------------------------
// GEMV M=1 optimizados (uint4 + x_h2 directo + 0 bank conflicts + 0 spills)
// ---------------------------------------------------------------------------

// Zero-smem Half-Warp 2-Row W4 GEMV (16 hilos/par de filas, 0 __syncthreads__, 100% ocupación sm_86,
// 0 lanes ociosos en in_f = 2560/4096/9216, x_h2 desde L1 __ldg reutilizado en 2 filas!)
template <int GROUP_SIZE>
__global__ void k_gemv_w4_hw2(const __half2* __restrict__ x_h2,
                              const uint32_t* __restrict__ w_rep,
                              const __half* __restrict__ scales,
                              const float* __restrict__ bias,
                              float* __restrict__ y,
                              int out_f, int in_f, bool add_residual) {
    int tid = threadIdx.x;       // 0..127 (8 half-warps = 16 filas/CTA)
    int hwid = tid >> 4;         // 0..7
    int hlane = tid & 15;        // 0..15
    int row0 = blockIdx.x * 16 + hwid * 2;
    if (row0 >= out_f) return;
    int row1 = row0 + 1;

    int n_groups = in_f / GROUP_SIZE;
    int words_per_row = in_f >> 3;
    int n_u4 = words_per_row >> 2;
    const uint4* w128_0 = reinterpret_cast<const uint4*>(w_rep + static_cast<size_t>(row0) * words_per_row);
    const uint4* w128_1 = reinterpret_cast<const uint4*>(w_rep + static_cast<size_t>(row1) * words_per_row);
    const __half* s_row0 = scales + static_cast<size_t>(row0) * n_groups;
    const __half* s_row1 = scales + static_cast<size_t>(row1) * n_groups;
    const uint4* x128 = reinterpret_cast<const uint4*>(x_h2);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int idx = hlane; idx < n_u4; idx += 16) {
        int xb = idx * 4;
        uint4 x0 = __ldg(x128 + xb + 0);
        uint4 x1 = __ldg(x128 + xb + 1);
        uint4 x2 = __ldg(x128 + xb + 2);
        uint4 x3 = __ldg(x128 + xb + 3);
        int g = (GROUP_SIZE == 32) ? idx : (idx >> 1);

        uint4 v0 = __ldcs(w128_0 + idx);
        float sc0 = __half2float(__ldg(s_row0 + g));
        acc0 = fmaf(dot32_w4_lds128(v0, x0, x1, x2, x3), sc0, acc0);

        uint4 v1 = __ldcs(w128_1 + idx);
        float sc1 = __half2float(__ldg(s_row1 + g));
        acc1 = fmaf(dot32_w4_lds128(v1, x0, x1, x2, x3), sc1, acc1);
    }

    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, offset);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, offset);
    }
    if (hlane == 0) {
        if (bias != nullptr) {
            acc0 += bias[row0];
            acc1 += bias[row1];
        }
        y[row0] = add_residual ? (y[row0] + acc0) : acc0;
        y[row1] = add_residual ? (y[row1] + acc1) : acc1;
    }
}

template <int GROUP_SIZE>
__global__ void k_gemv_w4_repacked(const float* __restrict__ x,
                                   const __half2* __restrict__ x_h2,
                                   const uint32_t* __restrict__ w_rep,
                                   const __half* __restrict__ scales,
                                   const float* __restrict__ bias,
                                   float* __restrict__ y,
                                   int out_f, int in_f, bool add_residual) {
    extern __shared__ uint4 s_x_soa[]; // [4 * (in_f / 32 + 1)] -> 0 bank conflicts on LDS.128!

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_u4 = in_f >> 5;
    int s_stride = n_u4 + 1;

    load_x_to_smem_h2_soa(x, x_h2, s_x_soa, in_f, s_stride, tid, blockDim.x);
    __syncthreads();

    int row = blockIdx.x * 8 + wid;
    if (row >= out_f) return;

    int n_groups = in_f / GROUP_SIZE;
    int words_per_row = in_f >> 3;
    const uint4* w128 = reinterpret_cast<const uint4*>(w_rep + static_cast<size_t>(row) * words_per_row);
    const __half* s_row = scales + static_cast<size_t>(row) * n_groups;

    const uint4* sx0 = s_x_soa;
    const uint4* sx1 = s_x_soa + s_stride;
    const uint4* sx2 = s_x_soa + 2 * s_stride;
    const uint4* sx3 = s_x_soa + 3 * s_stride;

    float acc = 0.0f;
    for (int idx = lane; idx < n_u4; idx += 32) {
        uint4 v = __ldcs(w128 + idx);
        int g = (GROUP_SIZE == 32) ? idx : (idx >> 1);
        float sc = __half2float(__ldg(s_row + g));
        float p = dot32_w4_lds128(v, sx0[idx], sx1[idx], sx2[idx], sx3[idx]);
        acc = fmaf(p, sc, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias != nullptr) acc += bias[row];
        y[row] = add_residual ? (y[row] + acc) : acc;
    }
}

// GEMV W2_E8_G64: cargas uint4 (16 B = 8 códigos uint16 = 64 pesos = 1 grupo completo por lane!),
// s_cb[256] en smem (4 KB, evita serialización 32-way del constant cache en índices divergentes),
// s_x_pad con padding +1 cada 8 uint4 (stride = 9 uint4 -> gcd(9,32)=1 -> 0 bank conflicts en x!).
__global__ void k_gemv_w2_e8(const float* __restrict__ x,
                             const __half2* __restrict__ x_h2,
                             const uint16_t* __restrict__ w_codes,
                             const __half* __restrict__ scales,
                             const float* __restrict__ bias,
                             float* __restrict__ y,
                             int out_f, int in_f, bool add_residual) {
    extern __shared__ uint4 s_x_pad[]; // [(in_f / 64) * 9]

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    int n_x8 = in_f >> 3;
    if (x_h2 != nullptr) {
        const uint4* src = reinterpret_cast<const uint4*>(x_h2);
        for (int i = tid; i < n_x8; i += blockDim.x) {
            int g = i >> 3;
            int k = i & 7;
            s_x_pad[g * 9 + k] = src[i];
        }
    } else {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int i = tid; i < n_x8; i += blockDim.x) {
            float4 a = x4[i * 2];
            float4 b = x4[i * 2 + 1];
            uint4 packed;
            __half2* ph = reinterpret_cast<__half2*>(&packed);
            ph[0] = __floats2half2_rn(a.x, a.y);
            ph[1] = __floats2half2_rn(a.z, a.w);
            ph[2] = __floats2half2_rn(b.x, b.y);
            ph[3] = __floats2half2_rn(b.z, b.w);
            int g = i >> 3;
            int k = i & 7;
            s_x_pad[g * 9 + k] = packed;
        }
    }
    __syncthreads();

    int row = blockIdx.x * 8 + wid;
    if (row >= out_f) return;

    int n_groups = in_f >> 6; // group_size = 64 -> 1 uint4 = 1 grupo entero!
    const uint4* w128 = reinterpret_cast<const uint4*>(w_codes + static_cast<size_t>(row) * (in_f >> 3));
    const __half* s_row = scales + static_cast<size_t>(row) * n_groups;

    float acc = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {
        uint4 blk = __ldcs(w128 + g);
        float sc = __half2float(__ldg(s_row + g));
        int xb = g * 9;
        float p = dot8_e8_ldg(blk.x & 0xFFFFu, s_x_pad[xb + 0])
                + dot8_e8_ldg(blk.x >> 16,     s_x_pad[xb + 1])
                + dot8_e8_ldg(blk.y & 0xFFFFu, s_x_pad[xb + 2])
                + dot8_e8_ldg(blk.y >> 16,     s_x_pad[xb + 3])
                + dot8_e8_ldg(blk.z & 0xFFFFu, s_x_pad[xb + 4])
                + dot8_e8_ldg(blk.z >> 16,     s_x_pad[xb + 5])
                + dot8_e8_ldg(blk.w & 0xFFFFu, s_x_pad[xb + 6])
                + dot8_e8_ldg(blk.w >> 16,     s_x_pad[xb + 7]);
        acc = fmaf(p, sc, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias != nullptr) acc += bias[row];
        y[row] = add_residual ? (y[row] + acc) : acc;
    }
}

// Zero-smem half-warp 2-row W8 GEMV (B=1): 4 warps = 8 half-warps = 16 rows/block.
// Reads x (float4 __ldg) ONCE for 2 consecutive rows -> 2x ILP & half x L1 traffic on 147k lm_head!
__global__ void __launch_bounds__(128)
k_gemv_w8_hw2(const float* __restrict__ x,
              const int8_t* __restrict__ w,
              const __half* __restrict__ scales,
              const float* __restrict__ bias,
              float* __restrict__ y,
              int out_f, int in_f, bool add_residual) {
    int hw_id = threadIdx.x >> 4;   // 0..7
    int hlane = threadIdx.x & 15;   // 0..15
    int row0 = blockIdx.x * 16 + hw_id * 2;
    if (row0 >= out_f) return;
    int row1 = row0 + 1;
    bool has1 = (row1 < out_f);

    const int4* w0_16 = reinterpret_cast<const int4*>(w + static_cast<size_t>(row0) * in_f);
    const int4* w1_16 = has1 ? reinterpret_cast<const int4*>(w + static_cast<size_t>(row1) * in_f) : nullptr;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    int k16 = in_f >> 4;
    for (int i = hlane; i < k16; i += 16) {
        int4 b0 = __ldcs(w0_16 + i);
        int4 b1 = has1 ? __ldcs(w1_16 + i) : make_int4(0, 0, 0, 0);
        const int32_t w0_words[4] = {b0.x, b0.y, b0.z, b0.w};
        const int32_t w1_words[4] = {b1.x, b1.y, b1.z, b1.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 xv = __ldg(x4 + i * 4 + j);
            char4 c0 = *reinterpret_cast<const char4*>(&w0_words[j]);
            acc0 = fmaf(static_cast<float>(c0.x), xv.x, acc0);
            acc0 = fmaf(static_cast<float>(c0.y), xv.y, acc0);
            acc0 = fmaf(static_cast<float>(c0.z), xv.z, acc0);
            acc0 = fmaf(static_cast<float>(c0.w), xv.w, acc0);
            if (has1) {
                char4 c1 = *reinterpret_cast<const char4*>(&w1_words[j]);
                acc1 = fmaf(static_cast<float>(c1.x), xv.x, acc1);
                acc1 = fmaf(static_cast<float>(c1.y), xv.y, acc1);
                acc1 = fmaf(static_cast<float>(c1.z), xv.z, acc1);
                acc1 = fmaf(static_cast<float>(c1.w), xv.w, acc1);
            }
        }
    }

    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, off, 16);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, off, 16);
    }

    if (hlane == 0) {
        float v0 = acc0 * __half2float(__ldg(scales + row0));
        if (bias != nullptr) v0 += bias[row0];
        y[row0] = add_residual ? (y[row0] + v0) : v0;
        if (has1) {
            float v1 = acc1 * __half2float(__ldg(scales + row1));
            if (bias != nullptr) v1 += bias[row1];
            y[row1] = add_residual ? (y[row1] + v1) : v1;
        }
    }
}

__global__ void k_gemv_w8_pc(const float* __restrict__ x,
                             const int8_t* __restrict__ w,
                             const __half* __restrict__ scales,
                             const float* __restrict__ bias,
                             float* __restrict__ y,
                             int out_f, int in_f, bool add_residual) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= out_f) return;

    const int8_t* w_row = w + static_cast<size_t>(row) * in_f;
    float sc = __half2float(__ldg(scales + row));
    float acc = 0.0f;

    int k16 = in_f >> 4;
    const int4* w16 = reinterpret_cast<const int4*>(w_row);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i = lane; i < k16; i += 32) {
        int4 blk = __ldcs(w16 + i);
        const int32_t words[4] = {blk.x, blk.y, blk.z, blk.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            char4 wv = *reinterpret_cast<const char4*>(&words[j]);
            float4 xv = __ldg(x4 + i * 4 + j);
            acc = fmaf(static_cast<float>(wv.x), xv.x, acc);
            acc = fmaf(static_cast<float>(wv.y), xv.y, acc);
            acc = fmaf(static_cast<float>(wv.z), xv.z, acc);
            acc = fmaf(static_cast<float>(wv.w), xv.w, acc);
        }
    }
    acc = warp_reduce_sum(acc) * sc;
    if (lane == 0) {
        if (bias != nullptr) acc += bias[row];
        y[row] = add_residual ? (y[row] + acc) : acc;
    }
}

__global__ void k_gemv_fp16(const float* __restrict__ x,
                            const __half* __restrict__ w,
                            const float* __restrict__ bias,
                            float* __restrict__ y,
                            int out_f, int in_f, bool add_residual) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= out_f) return;

    const __half* w_row = w + static_cast<size_t>(row) * in_f;
    float acc = 0.0f;
    int k4 = in_f >> 2;
    const uint2* w4 = reinterpret_cast<const uint2*>(w_row);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i = lane; i < k4; i += 32) {
        uint2 raw = __ldcs(w4 + i);
        __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);
        __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);
        float4 xv = __ldg(x4 + i);
        acc = fmaf(__half2float(__low2half(h0)), xv.x, acc);
        acc = fmaf(__half2float(__high2half(h0)), xv.y, acc);
        acc = fmaf(__half2float(__low2half(h1)), xv.z, acc);
        acc = fmaf(__half2float(__high2half(h1)), xv.w, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias != nullptr) acc += bias[row];
        y[row] = add_residual ? (y[row] + acc) : acc;
    }
}

__global__ void k_gemv_fp32(const float* __restrict__ x,
                            const float* __restrict__ w,
                            const float* __restrict__ bias,
                            float* __restrict__ y,
                            int out_f, int in_f, bool add_residual) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= out_f) return;

    const float* w_row = w + static_cast<size_t>(row) * in_f;
    float acc = 0.0f;
    for (int k = lane; k < in_f; k += 32) {
        acc = fmaf(w_row[k], x[k], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias != nullptr) acc += bias[row];
        y[row] = add_residual ? (y[row] + acc) : acc;
    }
}

__global__ void k_gemv_w2_lloyd(const float* __restrict__ x,
                                const uint8_t* __restrict__ w_packed,
                                const __half* __restrict__ scales,
                                const float* __restrict__ bias,
                                float* __restrict__ y,
                                int out_f, int in_f, bool add_residual) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    if (row >= out_f) return;

    int n_groups = in_f / 64;
    const uint8_t* w_row = w_packed + static_cast<size_t>(row) * (in_f / 4);
    const __half* s_row = scales + static_cast<size_t>(row) * n_groups;

    float acc = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        if (lane < 16) {
            uint8_t byte = w_row[g * 16 + lane];
            float sc = __half2float(s_row[g]);
            int base_k = g * 64 + lane;
            acc = fmaf(c_lloyd_2b[byte & 3u] * sc, x[base_k], acc);
            acc = fmaf(c_lloyd_2b[(byte >> 2) & 3u] * sc, x[base_k + 16], acc);
            acc = fmaf(c_lloyd_2b[(byte >> 4) & 3u] * sc, x[base_k + 32], acc);
            acc = fmaf(c_lloyd_2b[(byte >> 6) & 3u] * sc, x[base_k + 48], acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias != nullptr) acc += bias[row];
        y[row] = add_residual ? (y[row] + acc) : acc;
    }
}

// W3_LLOYD_G64 optimizado: s_x_u4 (__half2 en smem) + 4 lanes/grupo (stride 16 B -> 0 bank conflicts!)
__global__ void k_gemv_w3_lloyd(const float* __restrict__ x,
                                const __half2* __restrict__ x_h2,
                                const uint8_t* __restrict__ w_packed,
                                const __half* __restrict__ scales,
                                const float* __restrict__ bias,
                                float* __restrict__ y,
                                int out_f, int in_f, bool add_residual) {
    extern __shared__ uint4 s_x_u4[]; // [in_f / 8]
    __shared__ float s_l3[8];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    if (tid < 8) s_l3[tid] = c_lloyd_3b[tid];
    load_x_to_smem_h2(x, x_h2, s_x_u4, in_f, tid, blockDim.x);
    __syncthreads();

    int row = blockIdx.x * 8 + wid;
    if (row >= out_f) return;

    int n_groups = in_f >> 6;
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_packed + static_cast<size_t>(row) * (n_groups * 24));
    const __half* s_row = scales + static_cast<size_t>(row) * n_groups;
    const __half* s_x_h = reinterpret_cast<const __half*>(s_x_u4);

    float acc = 0.0f;
    int total_sub = n_groups * 4;
    for (int sub = lane; sub < total_sub; sub += 32) {
        int g = sub >> 2;
        int wi = sub & 3;
        const uint32_t* gp = w32 + g * 6;
        uint32_t lw = __ldcs(gp + wi);
        uint32_t hi_lo = __ldcs(gp + 4);
        uint32_t hi_hi = __ldcs(gp + 5);
        float sc = __half2float(__ldg(s_row + g));
        const __half* xp = s_x_h + g * 64 + wi * 4;

        float g_acc = 0.0f;
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            int b = wi * 4 + bi;
            uint32_t byte = (lw >> (bi * 8)) & 0xFFu;
            int i0 = (byte & 3u) | (((hi_lo >> b) & 1u) << 2);
            int i1 = ((byte >> 2) & 3u) | (((hi_lo >> (b + 16)) & 1u) << 2);
            int i2 = ((byte >> 4) & 3u) | (((hi_hi >> b) & 1u) << 2);
            int i3 = ((byte >> 6) & 3u) | (((hi_hi >> (b + 16)) & 1u) << 2);
            g_acc = fmaf(s_l3[i0], __half2float(xp[bi]), g_acc);
            g_acc = fmaf(s_l3[i1], __half2float(xp[bi + 16]), g_acc);
            g_acc = fmaf(s_l3[i2], __half2float(xp[bi + 32]), g_acc);
            g_acc = fmaf(s_l3[i3], __half2float(xp[bi + 48]), g_acc);
        }
        acc = fmaf(g_acc, sc, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias != nullptr) acc += bias[row];
        y[row] = add_residual ? (y[row] + acc) : acc;
    }
}

// ---------------------------------------------------------------------------
// GEMM batcheado para Prefill (M <= kPrefillTile = 16): lee cada peso 1 SOLA VEZ para los M tokens!
// ---------------------------------------------------------------------------

// Helper: carga un tile de x_batch[0..M-1, k0..k0+tile_k-1] a s_x_tile[M][64] en __half2
// con permutación (k8>>1) + (k8&1)*32 para lectura contigua sin conflictos de banco (lane + wi*32)!
__device__ __forceinline__ void load_x_batch_tile_h2(const float* __restrict__ x_batch,
                                                     uint4 s_x_tile[kPrefillTile][64],
                                                     int in_f, int M, int k0, int tile_u4,
                                                     int tid, int bdim, bool permute_even_odd) {
    int total = M * tile_u4;
    for (int i = tid; i < total; i += bdim) {
        int m = i / tile_u4;
        int k8 = i - m * tile_u4;
        const float* xp = x_batch + static_cast<size_t>(m) * in_f + k0 + k8 * 8;
        float4 a = __ldg(reinterpret_cast<const float4*>(xp));
        float4 b = __ldg(reinterpret_cast<const float4*>(xp + 4));
        uint4 packed;
        __half2* ph = reinterpret_cast<__half2*>(&packed);
        ph[0] = __floats2half2_rn(a.x, a.y);
        ph[1] = __floats2half2_rn(a.z, a.w);
        ph[2] = __floats2half2_rn(b.x, b.y);
        ph[3] = __floats2half2_rn(b.z, b.w);
        int dst = permute_even_odd ? ((k8 >> 1) + (k8 & 1) * 32) : k8;
        s_x_tile[m][dst] = packed;
    }
}

// Helper: carga un tile de x_batch[0..M-1, k0..k0+tile_k-1] a s_x_tile[M][33] en __half2 (TILE_K = 256, +1 uint4 pad -> 0 bank conflicts!)
__device__ __forceinline__ void load_x_batch_tile256_h2(const float* __restrict__ x_batch,
                                                        uint4 s_x_tile[kPrefillTile][33],
                                                        int in_f, int M, int k0, int tile_u4,
                                                        int tid, int bdim) {
    int total = M * tile_u4;
    for (int i = tid; i < total; i += bdim) {
        int m = i / tile_u4;
        int k8 = i - m * tile_u4;
        const float* xp = x_batch + static_cast<size_t>(m) * in_f + k0 + k8 * 8;
        float4 a = __ldg(reinterpret_cast<const float4*>(xp));
        float4 b = __ldg(reinterpret_cast<const float4*>(xp + 4));
        uint4 packed;
        __half2* ph = reinterpret_cast<__half2*>(&packed);
        ph[0] = __floats2half2_rn(a.x, a.y);
        ph[1] = __floats2half2_rn(a.z, a.w);
        ph[2] = __floats2half2_rn(b.x, b.y);
        ph[3] = __floats2half2_rn(b.z, b.w);
        s_x_tile[m][k8] = packed;
    }
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
#else
    // Turing sm_75 Tensor Core nativo: 2x m16n8k8 con exactamente el mismo layout de fragmentos
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a2), "r"(a3), "r"(b1));
#endif
}

// GEMV multi-token optimizado (2 <= M <= 8): 0 bank conflicts (SoA s_x[4][M_STATIC][32]) +
// desempaqueta pesos W4 UNA SOLA VEZ por palabra y reutiliza contra todos los M tokens!
template <int GROUP_SIZE, int M_STATIC>
__global__ void k_gemv_w4_smallm(const float* __restrict__ x_batch,
                                 const uint32_t* __restrict__ w_rep,
                                 const __half* __restrict__ scales,
                                 const float* __restrict__ bias,
                                 float* __restrict__ y_batch,
                                 int out_f, int in_f, int M, bool add_residual) {
    __shared__ uint4 s_x[4][M_STATIC][32]; // 2 KB * M_STATIC -> 0 bank conflicts on LDS.128!
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + wid;

    int n_groups = in_f / GROUP_SIZE;
    int words_per_row = in_f >> 3;
    const uint4* w128 = (row < out_f)
        ? reinterpret_cast<const uint4*>(w_rep + static_cast<size_t>(row) * words_per_row)
        : nullptr;
    const __half* s_row = (row < out_f)
        ? (scales + static_cast<size_t>(row) * n_groups)
        : nullptr;

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    for (int k0 = 0; k0 < in_f; k0 += 1024) {
        int tile_k = (in_f - k0 < 1024) ? (in_f - k0) : 1024;
        int tile_u4 = tile_k >> 3; // <= 128
        int total = M * tile_u4;
        for (int i = tid; i < total; i += blockDim.x) {
            int m = i / tile_u4;
            int k8 = i - m * tile_u4;
            const float* xp = x_batch + static_cast<size_t>(m) * in_f + k0 + k8 * 8;
            float4 a = __ldg(reinterpret_cast<const float4*>(xp));
            float4 b = __ldg(reinterpret_cast<const float4*>(xp + 4));
            uint4 packed;
            __half2* ph = reinterpret_cast<__half2*>(&packed);
            ph[0] = __floats2half2_rn(a.x, a.y);
            ph[1] = __floats2half2_rn(a.z, a.w);
            ph[2] = __floats2half2_rn(b.x, b.y);
            ph[3] = __floats2half2_rn(b.z, b.w);
            s_x[k8 & 3][m][k8 >> 2] = packed;
        }
        __syncthreads();

        int n_u4 = tile_k >> 5; // <= 32 -> 1 uint4 (32 pesos) por lane!
        if (row < out_f && lane < n_u4) {
            uint4 v = __ldcs(w128 + (k0 >> 5) + lane);
            int g = (k0 + lane * 32) / GROUP_SIZE;
            float sc = __half2float(__ldg(s_row + g));

            __half2 h_acc[M_STATIC];
            const uint32_t words[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t word = words[c];
                __half2 w0 = unpack_u4_to_h2(word);
                __half2 w1 = unpack_u4_to_h2(word >> 4);
                __half2 w2 = unpack_u4_to_h2(word >> 8);
                __half2 w3 = unpack_u4_to_h2(word >> 12);
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    if (M_STATIC <= 4 || m < M) {
                        uint4 xv = s_x[c][m][lane];
                        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                        __half2 a = (c == 0) ? __hmul2(w0, xh[0]) : __hfma2(w0, xh[0], h_acc[m]);
                        a = __hfma2(w1, xh[1], a);
                        a = __hfma2(w2, xh[2], a);
                        h_acc[m] = __hfma2(w3, xh[3], a);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (M_STATIC <= 4 || m < M) {
                    float p = __half2float(__low2half(h_acc[m])) + __half2float(__high2half(h_acc[m]));
                    acc[m] = fmaf(p, sc, acc[m]);
                }
            }
        }
        __syncthreads();
    }

    if (row >= out_f) return;
    float bval = (bias != nullptr) ? bias[row] : 0.0f;
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if (M_STATIC <= 4 || m < M) {
            float val = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                val += bval;
                size_t y_idx = static_cast<size_t>(m) * out_f + row;
                y_batch[y_idx] = add_residual ? (y_batch[y_idx] + val) : val;
            }
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src) {
    uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_addr), "l"(gmem_src) : "memory");
}
__device__ __forceinline__ void cp_async_ca_8(void* smem_dst, const void* gmem_src) {
    uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(dst_addr), "l"(gmem_src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
#endif

template <int GROUP_SIZE>
__global__ void __launch_bounds__(128)
k_gemm_w4_repacked(const float* __restrict__ x_batch,
                   const uint32_t* __restrict__ w_rep,
                   const __half* __restrict__ scales,
                   const float* __restrict__ bias,
                   float* __restrict__ y_batch,
                   int out_f, int in_f, int M, bool add_residual) {
    // Tensor Core mma.sync.aligned.m16n8k16: 4 warps/bloque (128 hilos) = 32 filas x 16 tokens -> 80 bloques en out_f=2560!
    // Ampere/Ada (sm_80+): 2-stage cp.async pipelining sobre s_w_tile[2] (16.25 KB smem -> 4-6 CTAs/SM!).
    __shared__ uint4 s_x_tile[kPrefillTile][33]; // 8.25 KB (TILE_K = 256, stride 132 uint32/row)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint2 s_w_tile[2][4][8][16];      // 8 KB double-buffered para cp.async
#else
    __shared__ uint2 s_w_tile[4][8][16];         // 4 KB (Turing sm_75)
#endif
    int tid = threadIdx.x;
    int wid = tid >> 5;   // 0..3
    int lane = tid & 31;
    int gid = lane >> 2;  // 0..7
    int tid4 = lane & 3;  // 0..3

    int row_base = blockIdx.x * 32 + wid * 8;
    int row_b = row_base + gid;
    int n_groups = in_f / GROUP_SIZE;
    int words_per_row = in_f >> 3;
    const __half* s_row_b = (row_b < out_f)
        ? (scales + static_cast<size_t>(row_b) * n_groups)
        : nullptr;
    const uint32_t* s_x_h2 = reinterpret_cast<const uint32_t*>(s_x_tile); // stride 132 uint32/row

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    int sub_r = lane >> 4; // 0..1
    int sub_k = lane & 15; // 0..15

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Pre-zero OOB rows once and prefetch k0 = 0 into stage 0
    {
        int n_kt0 = ((in_f < 256) ? in_f : 256) >> 4;
        #pragma unroll
        for (int r2 = 0; r2 < 4; ++r2) {
            int r = r2 * 2 + sub_r;
            int rr = row_base + r;
            if (rr < out_f && sub_k < n_kt0) {
                const uint2* wr = reinterpret_cast<const uint2*>(w_rep + static_cast<size_t>(rr) * words_per_row);
                cp_async_ca_8(&s_w_tile[0][wid][r][sub_k], wr + sub_k);
            } else {
                s_w_tile[0][wid][r][sub_k] = make_uint2(0u, 0u);
                s_w_tile[1][wid][r][sub_k] = make_uint2(0u, 0u);
            }
        }
        cp_async_commit();
    }

    int stage = 0;
    for (int k0 = 0; k0 < in_f; k0 += 256, stage ^= 1) {
        int tile_k = (in_f - k0 < 256) ? (in_f - k0) : 256;
        int tile_u4 = tile_k >> 3;
        int n_kt = tile_k >> 4;
        load_x_batch_tile256_h2(x_batch, s_x_tile, in_f, M, k0, tile_u4, tid, blockDim.x);

        int next_k0 = k0 + 256;
        if (next_k0 < in_f) {
            int next_nkt = ((in_f - next_k0 < 256) ? (in_f - next_k0) : 256) >> 4;
            int nstage = stage ^ 1;
            if (sub_k < next_nkt) {
                #pragma unroll
                for (int r2 = 0; r2 < 4; ++r2) {
                    int r = r2 * 2 + sub_r;
                    int rr = row_base + r;
                    if (rr < out_f) {
                        const uint2* wr = reinterpret_cast<const uint2*>(w_rep + static_cast<size_t>(rr) * words_per_row);
                        cp_async_ca_8(&s_w_tile[nstage][wid][r][sub_k], wr + (next_k0 >> 4) + sub_k);
                    }
                }
            }
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        int shift = tid4 * 4;
        __half2 sc2 = __float2half2_rn(0.0f);
        constexpr int kt_per_g = GROUP_SIZE / 16;
        for (int kt = 0; kt < n_kt; ++kt) {
            int kp = kt * 8;
            uint32_t a0 = s_x_h2[gid * 132 + kp + tid4];
            uint32_t a1 = s_x_h2[(gid + 8) * 132 + kp + tid4];
            uint32_t a2 = s_x_h2[gid * 132 + kp + 4 + tid4];
            uint32_t a3 = s_x_h2[(gid + 8) * 132 + kp + 4 + tid4];

            uint32_t b0 = 0u, b1 = 0u;
            if (s_row_b != nullptr) {
                if ((kt & (kt_per_g - 1)) == 0) {
                    int g = (k0 + kt * 16) / GROUP_SIZE;
                    sc2 = __half2half2(__ldg(s_row_b + g));
                }
                uint2 wp = s_w_tile[stage][wid][gid][kt];
                __half2 hb0 = __hmul2(unpack_u4_to_h2(wp.x >> shift), sc2);
                __half2 hb1 = __hmul2(unpack_u4_to_h2(wp.y >> shift), sc2);
                b0 = *reinterpret_cast<const uint32_t*>(&hb0);
                b1 = *reinterpret_cast<const uint32_t*>(&hb1);
            }

            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }
#else
    for (int k0 = 0; k0 < in_f; k0 += 256) {
        int tile_k = (in_f - k0 < 256) ? (in_f - k0) : 256;
        int tile_u4 = tile_k >> 3;
        int n_kt = tile_k >> 4; // <= 16 pasos de K=16
        load_x_batch_tile256_h2(x_batch, s_x_tile, in_f, M, k0, tile_u4, tid, blockDim.x);

        if (sub_k < n_kt) {
            #pragma unroll
            for (int r2 = 0; r2 < 4; ++r2) {
                int r = r2 * 2 + sub_r;
                int rr = row_base + r;
                if (rr < out_f) {
                    const uint2* wr = reinterpret_cast<const uint2*>(w_rep + static_cast<size_t>(rr) * words_per_row);
                    s_w_tile[wid][r][sub_k] = __ldcs(wr + (k0 >> 4) + sub_k);
                } else {
                    s_w_tile[wid][r][sub_k] = make_uint2(0u, 0u);
                }
            }
        }
        __syncthreads();

        int shift = tid4 * 4;
        __half2 sc2 = __float2half2_rn(0.0f);
        constexpr int kt_per_g = GROUP_SIZE / 16;
        for (int kt = 0; kt < n_kt; ++kt) {
            int kp = kt * 8;
            uint32_t a0 = s_x_h2[gid * 132 + kp + tid4];
            uint32_t a1 = s_x_h2[(gid + 8) * 132 + kp + tid4];
            uint32_t a2 = s_x_h2[gid * 132 + kp + 4 + tid4];
            uint32_t a3 = s_x_h2[(gid + 8) * 132 + kp + 4 + tid4];

            uint32_t b0 = 0u, b1 = 0u;
            if (s_row_b != nullptr) {
                if ((kt & (kt_per_g - 1)) == 0) {
                    int g = (k0 + kt * 16) / GROUP_SIZE;
                    sc2 = __half2half2(__ldg(s_row_b + g));
                }
                uint2 wp = s_w_tile[wid][gid][kt];
                __half2 hb0 = __hmul2(unpack_u4_to_h2(wp.x >> shift), sc2);
                __half2 hb1 = __hmul2(unpack_u4_to_h2(wp.y >> shift), sc2);
                b0 = *reinterpret_cast<const uint32_t*>(&hb0);
                b1 = *reinterpret_cast<const uint32_t*>(&hb1);
            }

            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }
#endif

    int col0 = row_base + tid4 * 2;
    int col1 = col0 + 1;
    int m0 = gid;
    int m1 = gid + 8;
    float b0_val = (bias != nullptr && col0 < out_f) ? bias[col0] : 0.0f;
    float b1_val = (bias != nullptr && col1 < out_f) ? bias[col1] : 0.0f;
    if (m0 < M && col0 < out_f) {
        size_t idx = static_cast<size_t>(m0) * out_f + col0;
        y_batch[idx] = add_residual ? (y_batch[idx] + d0 + b0_val) : (d0 + b0_val);
    }
    if (m0 < M && col1 < out_f) {
        size_t idx = static_cast<size_t>(m0) * out_f + col1;
        y_batch[idx] = add_residual ? (y_batch[idx] + d1 + b1_val) : (d1 + b1_val);
    }
    if (m1 < M && col0 < out_f) {
        size_t idx = static_cast<size_t>(m1) * out_f + col0;
        y_batch[idx] = add_residual ? (y_batch[idx] + d2 + b0_val) : (d2 + b0_val);
    }
    if (m1 < M && col1 < out_f) {
        size_t idx = static_cast<size_t>(m1) * out_f + col1;
        y_batch[idx] = add_residual ? (y_batch[idx] + d3 + b1_val) : (d3 + b1_val);
    }
}

__global__ void k_gemm_w2_e8(const float* __restrict__ x_batch,
                             const uint16_t* __restrict__ w_codes,
                             const __half* __restrict__ scales,
                             const float* __restrict__ bias,
                             float* __restrict__ y_batch,
                             int out_f, int in_f, int M, bool add_residual) {
    // Tensor Core mma.sync.aligned.m16n8k16: 4 warps/bloque (128 hilos) = 32 filas x 16 tokens, 10.25 KB smem!
    __shared__ uint4 s_x_tile[kPrefillTile][33]; // 8.25 KB (TILE_K = 256, stride 132 uint32/row)
    __shared__ uint32_t s_w_tile[4][8][16];      // 2 KB (4 warps x 8 filas x 16 uint32 = 64 B coalesced!)
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;

    int row_base = blockIdx.x * 32 + wid * 8;
    int row_b = row_base + gid;
    int n_groups = in_f >> 6;
    const __half* s_row_b = (row_b < out_f)
        ? (scales + static_cast<size_t>(row_b) * n_groups)
        : nullptr;
    const uint32_t* s_x_h2 = reinterpret_cast<const uint32_t*>(s_x_tile);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    int sub_r = lane >> 4;
    int sub_k = lane & 15;

    for (int k0 = 0; k0 < in_f; k0 += 256) {
        int tile_k = (in_f - k0 < 256) ? (in_f - k0) : 256;
        int tile_u4 = tile_k >> 3;
        int n_kt = tile_k >> 4;
        load_x_batch_tile256_h2(x_batch, s_x_tile, in_f, M, k0, tile_u4, tid, blockDim.x);

        if (sub_k < n_kt) {
            #pragma unroll
            for (int r2 = 0; r2 < 4; ++r2) {
                int r = r2 * 2 + sub_r;
                int rr = row_base + r;
                if (rr < out_f) {
                    const uint32_t* wr = reinterpret_cast<const uint32_t*>(w_codes + static_cast<size_t>(rr) * (in_f >> 3));
                    s_w_tile[wid][r][sub_k] = __ldcs(wr + (k0 >> 4) + sub_k);
                } else {
                    s_w_tile[wid][r][sub_k] = 0u;
                }
            }
        }
        __syncthreads();

        int s_sh = tid4 * 2;
        for (int kt = 0; kt < n_kt; ++kt) {
            int kp = kt * 8;
            uint32_t a0 = s_x_h2[gid * 132 + kp + tid4];
            uint32_t a1 = s_x_h2[(gid + 8) * 132 + kp + tid4];
            uint32_t a2 = s_x_h2[gid * 132 + kp + 4 + tid4];
            uint32_t a3 = s_x_h2[(gid + 8) * 132 + kp + 4 + tid4];

            uint32_t b0 = 0u, b1 = 0u;
            if (s_row_b != nullptr) {
                uint32_t pair = s_w_tile[wid][gid][kt];
                int g = (k0 + kt * 16) >> 6;
                __half2 sc2 = __float2half2_rn(__half2float(__ldg(s_row_b + g)));

                uint32_t c0 = pair & 0xFFFFu;
                uint32_t s0 = c0 >> 8;
                uint32_t m0 = (((s0 >> s_sh) & 1u) << 15) | (((s0 >> (s_sh + 1)) & 1u) << 31);
                uint32_t w0 = __ldg(&c_e8_abs_cb_u32[c0 & 0xFFu][tid4]) ^ m0;

                uint32_t c1 = pair >> 16;
                uint32_t s1 = c1 >> 8;
                uint32_t m1 = (((s1 >> s_sh) & 1u) << 15) | (((s1 >> (s_sh + 1)) & 1u) << 31);
                uint32_t w1 = __ldg(&c_e8_abs_cb_u32[c1 & 0xFFu][tid4]) ^ m1;

                __half2 hb0 = __hmul2(*reinterpret_cast<const __half2*>(&w0), sc2);
                __half2 hb1 = __hmul2(*reinterpret_cast<const __half2*>(&w1), sc2);
                b0 = *reinterpret_cast<const uint32_t*>(&hb0);
                b1 = *reinterpret_cast<const uint32_t*>(&hb1);
            }

            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    int col0 = row_base + tid4 * 2;
    int col1 = col0 + 1;
    int m0 = gid;
    int m1 = gid + 8;
    float b0_val = (bias != nullptr && col0 < out_f) ? bias[col0] : 0.0f;
    float b1_val = (bias != nullptr && col1 < out_f) ? bias[col1] : 0.0f;
    if (m0 < M && col0 < out_f) {
        size_t idx = static_cast<size_t>(m0) * out_f + col0;
        y_batch[idx] = add_residual ? (y_batch[idx] + d0 + b0_val) : (d0 + b0_val);
    }
    if (m0 < M && col1 < out_f) {
        size_t idx = static_cast<size_t>(m0) * out_f + col1;
        y_batch[idx] = add_residual ? (y_batch[idx] + d1 + b1_val) : (d1 + b1_val);
    }
    if (m1 < M && col0 < out_f) {
        size_t idx = static_cast<size_t>(m1) * out_f + col0;
        y_batch[idx] = add_residual ? (y_batch[idx] + d2 + b0_val) : (d2 + b0_val);
    }
    if (m1 < M && col1 < out_f) {
        size_t idx = static_cast<size_t>(m1) * out_f + col1;
        y_batch[idx] = add_residual ? (y_batch[idx] + d3 + b1_val) : (d3 + b1_val);
    }
}

__global__ void k_gemm_w3_lloyd(const float* __restrict__ x_batch,
                                const uint8_t* __restrict__ w_packed,
                                const __half* __restrict__ scales,
                                const float* __restrict__ bias,
                                float* __restrict__ y_batch,
                                int out_f, int in_f, int M, bool add_residual) {
    __shared__ uint4 s_x_tile[kPrefillTile][64]; // 16 KB (TILE_K = 512)
    __shared__ float s_l3[8];
    int tid = threadIdx.x;
    if (tid < 8) s_l3[tid] = c_lloyd_3b[tid];

    int wid = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + wid;

    int n_groups = in_f >> 6;
    const uint32_t* w32 = (row < out_f)
        ? reinterpret_cast<const uint32_t*>(w_packed + static_cast<size_t>(row) * (n_groups * 24))
        : nullptr;
    const __half* s_row = (row < out_f)
        ? (scales + static_cast<size_t>(row) * n_groups)
        : nullptr;

    float acc[kPrefillTile];
    #pragma unroll
    for (int m = 0; m < kPrefillTile; ++m) acc[m] = 0.0f;

    for (int k0 = 0; k0 < in_f; k0 += 512) {
        int tile_k = (in_f - k0 < 512) ? (in_f - k0) : 512;
        int tile_u4 = tile_k >> 3;
        load_x_batch_tile_h2(x_batch, s_x_tile, in_f, M, k0, tile_u4, tid, blockDim.x, false);
        __syncthreads();

        int tile_sub = (tile_k >> 6) * 4; // <= 32 -> 1 sub-grupo por lane!
        if (row < out_f && lane < tile_sub) {
            int g_local = lane >> 2;
            int wi = lane & 3;
            int g = (k0 >> 6) + g_local;
            const uint32_t* gp = w32 + g * 6;
            uint32_t lw = __ldcs(gp + wi);
            uint32_t hi_lo = __ldcs(gp + 4);
            uint32_t hi_hi = __ldcs(gp + 5);
            float sc = __half2float(__ldg(s_row + g));

            #pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                int b = wi * 4 + bi;
                uint32_t byte = (lw >> (bi * 8)) & 0xFFu;
                float w0 = s_l3[(byte & 3u) | (((hi_lo >> b) & 1u) << 2)] * sc;
                float w1 = s_l3[((byte >> 2) & 3u) | (((hi_lo >> (b + 16)) & 1u) << 2)] * sc;
                float w2 = s_l3[((byte >> 4) & 3u) | (((hi_hi >> b) & 1u) << 2)] * sc;
                float w3 = s_l3[((byte >> 6) & 3u) | (((hi_hi >> (b + 16)) & 1u) << 2)] * sc;
                int ko = g_local * 64 + b;
                #pragma unroll
                for (int m = 0; m < kPrefillTile; ++m) {
                    const __half* xp = reinterpret_cast<const __half*>(s_x_tile[m]) + ko;
                    acc[m] = fmaf(w0, __half2float(xp[0]), acc[m]);
                    acc[m] = fmaf(w1, __half2float(xp[16]), acc[m]);
                    acc[m] = fmaf(w2, __half2float(xp[32]), acc[m]);
                    acc[m] = fmaf(w3, __half2float(xp[48]), acc[m]);
                }
            }
        }
        __syncthreads();
    }

    if (row >= out_f) return;
    float bval = (bias != nullptr) ? bias[row] : 0.0f;
    for (int m = 0; m < M; ++m) {
        float val = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            val += bval;
            size_t y_idx = static_cast<size_t>(m) * out_f + row;
            y_batch[y_idx] = add_residual ? (y_batch[y_idx] + val) : val;
        }
    }
}

// W8_SYM_PC multi-token rápido para M = 2..4 (lm_head 147k x 2560):
// 8 warps/CTA, TILE_K=512 en smem SoA (0 bank conflicts, 100% precisión FP32 en x, 1 lectura de peso para M tokens!)
template <int M_STATIC>
__global__ void k_gemm_w8_smallm(const float* __restrict__ x_batch,
                                 const int8_t* __restrict__ w,
                                 const __half* __restrict__ scales,
                                 const float* __restrict__ bias,
                                 float* __restrict__ y_batch,
                                 int out_f, int in_f, bool add_residual) {
    __shared__ float4 s_x[4][M_STATIC][32]; // 2 KB * M_STATIC (TILE_K = 512)
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + wid;

    const int4* w16 = (row < out_f)
        ? reinterpret_cast<const int4*>(w + static_cast<size_t>(row) * in_f)
        : nullptr;
    float sc = (row < out_f) ? __half2float(__ldg(scales + row)) : 0.0f;

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    for (int k0 = 0; k0 < in_f; k0 += 512) {
        int tile_k = (in_f - k0 < 512) ? (in_f - k0) : 512;
        int tile_f4 = tile_k >> 2; // <= 128
        int total = M_STATIC * tile_f4;
        for (int i = tid; i < total; i += blockDim.x) {
            int m = i / tile_f4;
            int k4 = i - m * tile_f4;
            const float4* x4 = reinterpret_cast<const float4*>(x_batch + static_cast<size_t>(m) * in_f + k0);
            s_x[k4 & 3][m][k4 >> 2] = __ldg(x4 + k4);
        }
        __syncthreads();

        int n_i4 = tile_k >> 4; // <= 32
        if (row < out_f && lane < n_i4) {
            int4 blk = __ldcs(w16 + (k0 >> 4) + lane);
            const int32_t words[4] = {blk.x, blk.y, blk.z, blk.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                char4 wv = *reinterpret_cast<const char4*>(&words[j]);
                float fw0 = static_cast<float>(wv.x);
                float fw1 = static_cast<float>(wv.y);
                float fw2 = static_cast<float>(wv.z);
                float fw3 = static_cast<float>(wv.w);
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    float4 xv = s_x[j][m][lane];
                    acc[m] = fmaf(fw0, xv.x, acc[m]);
                    acc[m] = fmaf(fw1, xv.y, acc[m]);
                    acc[m] = fmaf(fw2, xv.z, acc[m]);
                    acc[m] = fmaf(fw3, xv.w, acc[m]);
                }
            }
        }
        __syncthreads();
    }

    if (row >= out_f) return;
    float bval = (bias != nullptr) ? bias[row] : 0.0f;
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        float val = warp_reduce_sum(acc[m]) * sc + bval;
        if (lane == 0) {
            size_t y_idx = static_cast<size_t>(m) * out_f + row;
            y_batch[y_idx] = add_residual ? (y_batch[y_idx] + val) : val;
        }
    }
}

// W8_SYM_PC Tensor Core GEMM (5 <= M <= 16): mma.sync.aligned.m16n8k16 (int8 es exacto en FP16!)
// Ampere/Ada (sm_80+): 2-stage cp.async.cg 16B pipelining sobre s_w_tile[2] (24.25 KB smem -> 4 CTAs/SM!).
__global__ void __launch_bounds__(128)
k_gemm_w8_tc(const float* __restrict__ x_batch,
             const int8_t* __restrict__ w,
             const __half* __restrict__ scales,
             const float* __restrict__ bias,
             float* __restrict__ y_batch,
             int out_f, int in_f, int M, bool add_residual) {
    __shared__ uint4 s_x_tile[kPrefillTile][33]; // 8.25 KB (TILE_K = 256, stride 132 uint32/row)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint4 s_w_tile[2][4][8][16];      // 16 KB double-buffered para cp.async.cg 16B
#else
    __shared__ uint4 s_w_tile[4][8][16];         // 8 KB (Turing sm_75)
#endif
    int tid = threadIdx.x;
    int wid = tid >> 5;   // 0..3
    int lane = tid & 31;
    int gid = lane >> 2;  // 0..7
    int tid4 = lane & 3;  // 0..3

    int row_base = blockIdx.x * 32 + wid * 8;
    const uint32_t* s_x_h2 = reinterpret_cast<const uint32_t*>(s_x_tile);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    int sub_r = lane >> 4; // 0..1
    int sub_k = lane & 15; // 0..15

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    {
        int n_kt0 = ((in_f < 256) ? in_f : 256) >> 4;
        #pragma unroll
        for (int r2 = 0; r2 < 4; ++r2) {
            int r = r2 * 2 + sub_r;
            int rr = row_base + r;
            if (rr < out_f && sub_k < n_kt0) {
                const uint4* wr = reinterpret_cast<const uint4*>(w + static_cast<size_t>(rr) * in_f);
                cp_async_cg_16(&s_w_tile[0][wid][r][sub_k], wr + sub_k);
            } else {
                s_w_tile[0][wid][r][sub_k] = make_uint4(0u, 0u, 0u, 0u);
                s_w_tile[1][wid][r][sub_k] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
    }

    int stage = 0;
    for (int k0 = 0; k0 < in_f; k0 += 256, stage ^= 1) {
        int tile_k = (in_f - k0 < 256) ? (in_f - k0) : 256;
        int tile_u4 = tile_k >> 3;
        int n_kt = tile_k >> 4;
        load_x_batch_tile256_h2(x_batch, s_x_tile, in_f, M, k0, tile_u4, tid, blockDim.x);

        int next_k0 = k0 + 256;
        if (next_k0 < in_f) {
            int next_nkt = ((in_f - next_k0 < 256) ? (in_f - next_k0) : 256) >> 4;
            int nstage = stage ^ 1;
            if (sub_k < next_nkt) {
                #pragma unroll
                for (int r2 = 0; r2 < 4; ++r2) {
                    int r = r2 * 2 + sub_r;
                    int rr = row_base + r;
                    if (rr < out_f) {
                        const uint4* wr = reinterpret_cast<const uint4*>(w + static_cast<size_t>(rr) * in_f);
                        cp_async_cg_16(&s_w_tile[nstage][wid][r][sub_k], wr + (next_k0 >> 4) + sub_k);
                    }
                }
            }
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        for (int kt = 0; kt < n_kt; ++kt) {
            int kp = kt * 8;
            uint32_t a0 = s_x_h2[gid * 132 + kp + tid4];
            uint32_t a1 = s_x_h2[(gid + 8) * 132 + kp + tid4];
            uint32_t a2 = s_x_h2[gid * 132 + kp + 4 + tid4];
            uint32_t a3 = s_x_h2[(gid + 8) * 132 + kp + 4 + tid4];

            const int8_t* w8 = reinterpret_cast<const int8_t*>(&s_w_tile[stage][wid][gid][kt]);
            __half2 hb0 = __floats2half2_rn(static_cast<float>(w8[tid4 * 2]),     static_cast<float>(w8[tid4 * 2 + 1]));
            __half2 hb1 = __floats2half2_rn(static_cast<float>(w8[8 + tid4 * 2]), static_cast<float>(w8[8 + tid4 * 2 + 1]));
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&hb0);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&hb1);

            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }
#else
    for (int k0 = 0; k0 < in_f; k0 += 256) {
        int tile_k = (in_f - k0 < 256) ? (in_f - k0) : 256;
        int tile_u4 = tile_k >> 3;
        int n_kt = tile_k >> 4;
        load_x_batch_tile256_h2(x_batch, s_x_tile, in_f, M, k0, tile_u4, tid, blockDim.x);

        if (sub_k < n_kt) {
            #pragma unroll
            for (int r2 = 0; r2 < 4; ++r2) {
                int r = r2 * 2 + sub_r;
                int rr = row_base + r;
                if (rr < out_f) {
                    const uint4* wr = reinterpret_cast<const uint4*>(w + static_cast<size_t>(rr) * in_f);
                    s_w_tile[wid][r][sub_k] = __ldcs(wr + (k0 >> 4) + sub_k);
                } else {
                    s_w_tile[wid][r][sub_k] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        for (int kt = 0; kt < n_kt; ++kt) {
            int kp = kt * 8;
            uint32_t a0 = s_x_h2[gid * 132 + kp + tid4];
            uint32_t a1 = s_x_h2[(gid + 8) * 132 + kp + tid4];
            uint32_t a2 = s_x_h2[gid * 132 + kp + 4 + tid4];
            uint32_t a3 = s_x_h2[(gid + 8) * 132 + kp + 4 + tid4];

            const int8_t* w8 = reinterpret_cast<const int8_t*>(&s_w_tile[wid][gid][kt]);
            __half2 hb0 = __floats2half2_rn(static_cast<float>(w8[tid4 * 2]),     static_cast<float>(w8[tid4 * 2 + 1]));
            __half2 hb1 = __floats2half2_rn(static_cast<float>(w8[8 + tid4 * 2]), static_cast<float>(w8[8 + tid4 * 2 + 1]));
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&hb0);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&hb1);

            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }
#endif

    int col0 = row_base + tid4 * 2;
    int col1 = col0 + 1;
    int m0 = gid;
    int m1 = gid + 8;
    float sc0 = (col0 < out_f) ? __half2float(__ldg(scales + col0)) : 0.0f;
    float sc1 = (col1 < out_f) ? __half2float(__ldg(scales + col1)) : 0.0f;
    float b0_val = (bias != nullptr && col0 < out_f) ? bias[col0] : 0.0f;
    float b1_val = (bias != nullptr && col1 < out_f) ? bias[col1] : 0.0f;
    if (m0 < M && col0 < out_f) {
        size_t idx = static_cast<size_t>(m0) * out_f + col0;
        float v = fmaf(d0, sc0, b0_val);
        y_batch[idx] = add_residual ? (y_batch[idx] + v) : v;
    }
    if (m0 < M && col1 < out_f) {
        size_t idx = static_cast<size_t>(m0) * out_f + col1;
        float v = fmaf(d1, sc1, b1_val);
        y_batch[idx] = add_residual ? (y_batch[idx] + v) : v;
    }
    if (m1 < M && col0 < out_f) {
        size_t idx = static_cast<size_t>(m1) * out_f + col0;
        float v = fmaf(d2, sc0, b0_val);
        y_batch[idx] = add_residual ? (y_batch[idx] + v) : v;
    }
    if (m1 < M && col1 < out_f) {
        size_t idx = static_cast<size_t>(m1) * out_f + col1;
        float v = fmaf(d3, sc1, b1_val);
        y_batch[idx] = add_residual ? (y_batch[idx] + v) : v;
    }
}

__global__ void k_gemm_w8_pc(const float* __restrict__ x_batch,
                             const int8_t* __restrict__ w,
                             const __half* __restrict__ scales,
                             const float* __restrict__ bias,
                             float* __restrict__ y_batch,
                             int out_f, int in_f, int M, bool add_residual) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= out_f) return;

    const int8_t* w_row = w + static_cast<size_t>(row) * in_f;
    float sc = __half2float(__ldg(scales + row));
    float acc[kPrefillTile];
    #pragma unroll
    for (int m = 0; m < kPrefillTile; ++m) acc[m] = 0.0f;

    int k16 = in_f >> 4;
    const int4* w16 = reinterpret_cast<const int4*>(w_row);
    for (int i = lane; i < k16; i += 32) {
        int4 blk = __ldcs(w16 + i);
        const int32_t words[4] = {blk.x, blk.y, blk.z, blk.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            char4 wv = *reinterpret_cast<const char4*>(&words[j]);
            float fw0 = static_cast<float>(wv.x);
            float fw1 = static_cast<float>(wv.y);
            float fw2 = static_cast<float>(wv.z);
            float fw3 = static_cast<float>(wv.w);
            int ko = (i * 4 + j) * 4;
            for (int m = 0; m < M; ++m) {
                float4 xv = __ldg(reinterpret_cast<const float4*>(x_batch + static_cast<size_t>(m) * in_f + ko));
                acc[m] = fmaf(fw0, xv.x, acc[m]);
                acc[m] = fmaf(fw1, xv.y, acc[m]);
                acc[m] = fmaf(fw2, xv.z, acc[m]);
                acc[m] = fmaf(fw3, xv.w, acc[m]);
            }
        }
    }

    float bval = (bias != nullptr) ? bias[row] : 0.0f;
    for (int m = 0; m < M; ++m) {
        float val = warp_reduce_sum(acc[m]) * sc;
        if (lane == 0) {
            val += bval;
            size_t y_idx = static_cast<size_t>(m) * out_f + row;
            y_batch[y_idx] = add_residual ? (y_batch[y_idx] + val) : val;
        }
    }
}

__global__ void k_gemm_fp16(const float* __restrict__ x_batch,
                            const __half* __restrict__ w,
                            const float* __restrict__ bias,
                            float* __restrict__ y_batch,
                            int out_f, int in_f, int M, bool add_residual) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= out_f) return;

    const __half* w_row = w + static_cast<size_t>(row) * in_f;
    float acc[kPrefillTile];
    #pragma unroll
    for (int m = 0; m < kPrefillTile; ++m) acc[m] = 0.0f;

    int k4 = in_f >> 2;
    const uint2* w4 = reinterpret_cast<const uint2*>(w_row);
    for (int i = lane; i < k4; i += 32) {
        uint2 raw = __ldcs(w4 + i);
        __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);
        __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);
        float fw0 = __half2float(__low2half(h0));
        float fw1 = __half2float(__high2half(h0));
        float fw2 = __half2float(__low2half(h1));
        float fw3 = __half2float(__high2half(h1));
        int ko = i * 4;
        for (int m = 0; m < M; ++m) {
            float4 xv = __ldg(reinterpret_cast<const float4*>(x_batch + static_cast<size_t>(m) * in_f + ko));
            acc[m] = fmaf(fw0, xv.x, acc[m]);
            acc[m] = fmaf(fw1, xv.y, acc[m]);
            acc[m] = fmaf(fw2, xv.z, acc[m]);
            acc[m] = fmaf(fw3, xv.w, acc[m]);
        }
    }

    float bval = (bias != nullptr) ? bias[row] : 0.0f;
    for (int m = 0; m < M; ++m) {
        float val = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            val += bval;
            size_t y_idx = static_cast<size_t>(m) * out_f + row;
            y_batch[y_idx] = add_residual ? (y_batch[y_idx] + val) : val;
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Launchers públicos
// ---------------------------------------------------------------------------

void launch_repack_w4_for_gpu(const uint8_t* d_src_canonical, const __half* d_src_scales,
                              uint32_t* d_dst_repacked, __half* d_dst_scales,
                              int out_f, int in_f, int group_size, cudaStream_t stream) {
    int total_words = out_f * (in_f >> 3);
    int threads = 256;
    int blocks = (total_words + threads - 1) / threads;
    k_repack_w4_canonical_to_h2<<<blocks, threads, 0, stream>>>(
        d_src_canonical, d_src_scales, d_dst_repacked, d_dst_scales, out_f, in_f, group_size);
}

void launch_embed_lookup(const void* embed_w, const __half* embed_scales_or_null,
                         codi::fmt::Dtype embed_dtype,
                         const uint32_t* d_token_id,
                         const int32_t* d_orig_to_act_or_null,
                         uint32_t full_vocab_size, uint32_t fallback_act_id,
                         float* d_out_x, int hidden_size,
                         cudaStream_t stream) {
    launch_embed_lookup_batch(
        embed_w, embed_scales_or_null, embed_dtype, d_token_id,
        d_orig_to_act_or_null, full_vocab_size, fallback_act_id, d_out_x, hidden_size, 1, stream);
}

void launch_embed_lookup_batch(const void* embed_w, const __half* embed_scales_or_null,
                               codi::fmt::Dtype embed_dtype,
                               const uint32_t* d_token_ids,
                               const int32_t* d_orig_to_act_or_null,
                               uint32_t full_vocab_size, uint32_t fallback_act_id,
                               float* d_out_x, int hidden_size, int batch_m,
                               cudaStream_t stream) {
    int threads = 256;
    dim3 grid((hidden_size + threads - 1) / threads, batch_m);
    if (embed_dtype == codi::fmt::Dtype::W8_SYM_PC) {
        k_embed_lookup_w8<<<grid, threads, 0, stream>>>(
            static_cast<const int8_t*>(embed_w), embed_scales_or_null,
            d_token_ids, d_orig_to_act_or_null, full_vocab_size, fallback_act_id, d_out_x, hidden_size);
    } else if (embed_dtype == codi::fmt::Dtype::FP32) {
        k_embed_lookup_f32<<<grid, threads, 0, stream>>>(
            static_cast<const float*>(embed_w),
            d_token_ids, d_orig_to_act_or_null, full_vocab_size, fallback_act_id, d_out_x, hidden_size);
    } else {
        k_embed_lookup_f16<<<grid, threads, 0, stream>>>(
            static_cast<const __half*>(embed_w),
            d_token_ids, d_orig_to_act_or_null, full_vocab_size, fallback_act_id, d_out_x, hidden_size);
    }
}

void launch_rmsnorm(const float* d_x, const float* d_weight_or_null, float* d_out,
                    __half2* d_out_h2_or_null, int hidden_size, float eps, cudaStream_t stream) {
    int threads = (hidden_size == 2560) ? 320 : 256;
    k_rmsnorm_f32<<<1, threads, 0, stream>>>(d_x, d_weight_or_null, d_out, d_out_h2_or_null, hidden_size, eps);
}

void launch_rmsnorm_batch(const float* d_x, const float* d_weight_or_null, float* d_out,
                          int hidden_size, int batch_m, float eps, cudaStream_t stream) {
    int threads = (hidden_size == 2560) ? 320 : 256;
    k_rmsnorm_f32<<<batch_m, threads, 0, stream>>>(d_x, d_weight_or_null, d_out, nullptr, hidden_size, eps);
}

void launch_gemv(const float* d_x, const __half2* d_x_h2_or_null,
                 const void* d_w, const __half* d_scales_or_null,
                 const float* d_bias_or_null, float* d_y, int out_f, int in_f,
                 codi::fmt::Dtype dtype, bool add_residual, cudaStream_t stream) {
    int blocks4 = (out_f + 3) / 4;
    int blocks8 = (out_f + 7) / 8;
    int blocks16 = (out_f + 15) / 16;
    switch (dtype) {
        case codi::fmt::Dtype::W4_SYM_G64: {
            if (d_x_h2_or_null != nullptr && (in_f & 31) == 0 && (out_f & 3) == 0) {
                k_gemv_w4_hw2<64><<<blocks16, 128, 0, stream>>>(
                    d_x_h2_or_null, static_cast<const uint32_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, add_residual);
            } else {
                size_t smem = static_cast<size_t>(4 * ((in_f >> 5) + 1)) * sizeof(uint4);
                k_gemv_w4_repacked<64><<<blocks8, 256, smem, stream>>>(
                    d_x, d_x_h2_or_null, static_cast<const uint32_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, add_residual);
            }
            break;
        }
        case codi::fmt::Dtype::W4_SYM_G32: {
            if (d_x_h2_or_null != nullptr && (in_f & 31) == 0 && (out_f & 3) == 0) {
                k_gemv_w4_hw2<32><<<blocks16, 128, 0, stream>>>(
                    d_x_h2_or_null, static_cast<const uint32_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, add_residual);
            } else {
                size_t smem = static_cast<size_t>(4 * ((in_f >> 5) + 1)) * sizeof(uint4);
                k_gemv_w4_repacked<32><<<blocks8, 256, smem, stream>>>(
                    d_x, d_x_h2_or_null, static_cast<const uint32_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, add_residual);
            }
            break;
        }
        case codi::fmt::Dtype::W2_E8_G64: {
            size_t smem = static_cast<size_t>((in_f >> 6) * 9) * sizeof(uint4);
            k_gemv_w2_e8<<<blocks8, 256, smem, stream>>>(
                d_x, d_x_h2_or_null, static_cast<const uint16_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, add_residual);
            break;
        }
        case codi::fmt::Dtype::W8_SYM_PC:
            if ((in_f & 15) == 0 && in_f >= 256) {
                k_gemv_w8_hw2<<<blocks16, 128, 0, stream>>>(
                    d_x, static_cast<const int8_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, add_residual);
            } else {
                k_gemv_w8_pc<<<blocks4, 128, 0, stream>>>(
                    d_x, static_cast<const int8_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, add_residual);
            }
            break;
        case codi::fmt::Dtype::FP16:
        case codi::fmt::Dtype::W16_FP16:
            k_gemv_fp16<<<blocks4, 128, 0, stream>>>(
                d_x, static_cast<const __half*>(d_w), d_bias_or_null, d_y, out_f, in_f, add_residual);
            break;
        case codi::fmt::Dtype::FP32:
            k_gemv_fp32<<<blocks4, 128, 0, stream>>>(
                d_x, static_cast<const float*>(d_w), d_bias_or_null, d_y, out_f, in_f, add_residual);
            break;
        case codi::fmt::Dtype::W2_LLOYD_G64:
            k_gemv_w2_lloyd<<<blocks8, 256, 0, stream>>>(
                d_x, static_cast<const uint8_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, add_residual);
            break;
        case codi::fmt::Dtype::W3_LLOYD_G64: {
            size_t smem = static_cast<size_t>(in_f) * sizeof(__half);
            k_gemv_w3_lloyd<<<blocks8, 256, smem, stream>>>(
                d_x, d_x_h2_or_null, static_cast<const uint8_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, add_residual);
            break;
        }
        default:
            break;
    }
}

void launch_gemm_batch(const float* d_x, const void* d_w, const __half* d_scales_or_null,
                       const float* d_bias_or_null, float* d_y, int out_f, int in_f, int batch_m,
                       codi::fmt::Dtype dtype, bool add_residual, cudaStream_t stream) {
    if (batch_m <= 1) {
        launch_gemv(d_x, nullptr, d_w, d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, dtype, add_residual, stream);
        return;
    }
    int blocks4 = (out_f + 3) / 4;
    int blocks8 = (out_f + 7) / 8;
    int blocks32 = (out_f + 31) / 32;
    switch (dtype) {
        case codi::fmt::Dtype::W4_SYM_G64:
            if (batch_m == 2) {
                k_gemv_w4_smallm<64, 2><<<blocks8, 256, 0, stream>>>(
                    d_x, static_cast<const uint32_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, batch_m, add_residual);
            } else if (batch_m == 3) {
                k_gemv_w4_smallm<64, 3><<<blocks8, 256, 0, stream>>>(
                    d_x, static_cast<const uint32_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, batch_m, add_residual);
            } else if (batch_m == 4) {
                k_gemv_w4_smallm<64, 4><<<blocks8, 256, 0, stream>>>(
                    d_x, static_cast<const uint32_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, batch_m, add_residual);
            } else {
                k_gemm_w4_repacked<64><<<blocks32, 128, 0, stream>>>(
                    d_x, static_cast<const uint32_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, batch_m, add_residual);
            }
            break;
        case codi::fmt::Dtype::W4_SYM_G32:
            if (batch_m == 2) {
                k_gemv_w4_smallm<32, 2><<<blocks8, 256, 0, stream>>>(
                    d_x, static_cast<const uint32_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, batch_m, add_residual);
            } else if (batch_m == 3) {
                k_gemv_w4_smallm<32, 3><<<blocks8, 256, 0, stream>>>(
                    d_x, static_cast<const uint32_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, batch_m, add_residual);
            } else if (batch_m == 4) {
                k_gemv_w4_smallm<32, 4><<<blocks8, 256, 0, stream>>>(
                    d_x, static_cast<const uint32_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, batch_m, add_residual);
            } else {
                k_gemm_w4_repacked<32><<<blocks32, 128, 0, stream>>>(
                    d_x, static_cast<const uint32_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, batch_m, add_residual);
            }
            break;
        case codi::fmt::Dtype::W2_E8_G64:
            k_gemm_w2_e8<<<blocks32, 128, 0, stream>>>(
                d_x, static_cast<const uint16_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, batch_m, add_residual);
            break;
        case codi::fmt::Dtype::W3_LLOYD_G64:
            k_gemm_w3_lloyd<<<blocks8, 256, 0, stream>>>(
                d_x, static_cast<const uint8_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, batch_m, add_residual);
            break;
        case codi::fmt::Dtype::W8_SYM_PC:
            if ((in_f & 15) == 0 && batch_m == 2) {
                k_gemm_w8_smallm<2><<<blocks8, 256, 0, stream>>>(
                    d_x, static_cast<const int8_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, add_residual);
            } else if ((in_f & 15) == 0 && batch_m == 3) {
                k_gemm_w8_smallm<3><<<blocks8, 256, 0, stream>>>(
                    d_x, static_cast<const int8_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, add_residual);
            } else if ((in_f & 15) == 0 && batch_m == 4) {
                k_gemm_w8_smallm<4><<<blocks8, 256, 0, stream>>>(
                    d_x, static_cast<const int8_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, add_residual);
            } else if ((in_f & 15) == 0 && batch_m >= 5 && batch_m <= kPrefillTile) {
                k_gemm_w8_tc<<<blocks32, 128, 0, stream>>>(
                    d_x, static_cast<const int8_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, batch_m, add_residual);
            } else {
                k_gemm_w8_pc<<<blocks4, 128, 0, stream>>>(
                    d_x, static_cast<const int8_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, batch_m, add_residual);
            }
            break;
        case codi::fmt::Dtype::FP16:
        case codi::fmt::Dtype::W16_FP16:
            k_gemm_fp16<<<blocks4, 128, 0, stream>>>(
                d_x, static_cast<const __half*>(d_w), d_bias_or_null, d_y, out_f, in_f, batch_m, add_residual);
            break;
        default:
            for (int m = 0; m < batch_m; ++m) {
                launch_gemv(
                    d_x + static_cast<size_t>(m) * in_f, nullptr, d_w, d_scales_or_null, d_bias_or_null,
                    d_y + static_cast<size_t>(m) * out_f, out_f, in_f, dtype, add_residual, stream);
            }
            break;
    }
}

} // namespace codi::cuda_kernels

// kernels/cuda/sk_gemv_w4_w8.cu — Super-Kernel 1: Repacking GPU W4 + GEMV vectorizado (W4, W8, FP16, W2_E8, W3_LLOYD) + RMSNorm
#include "common.cuh"
#include "e8_codebook.cuh"

namespace codi::cuda_kernels {
namespace {

__constant__ float c_lloyd_2b[4] = {-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f};
__constant__ float c_lloyd_3b[8] = {
    -2.1519457f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519457f
};

// Convierte formato canónico .bacodi (byte[b] = u[b] | (u[b+half]<<4)) a formato óptimo por fila half2-ready:
// Cada uint32_t empaqueta 8 pesos contiguos u[0..7]:
//   word = u[0] | (u[2]<<4) | (u[4]<<8) | (u[6]<<12) | (u[1]<<16) | (u[3]<<20) | (u[5]<<24) | (u[7]<<28)
// Escalas permanecen contiguas por fila [out_f, n_groups] (sin transponer).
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
        if (pos < half) {
            u[i] = g_ptr[pos] & 0x0Fu;
        } else {
            u[i] = (g_ptr[pos - half] >> 4) & 0x0Fu;
        }
    }

    uint32_t packed = (u[0]) | (u[2] << 4) | (u[4] << 8) | (u[6] << 12) |
                      (u[1] << 16) | (u[3] << 20) | (u[5] << 24) | (u[7] << 28);
    dst[idx] = packed;

    if (w_in_g == 0) {
        size_t s_idx = static_cast<size_t>(row) * n_groups + g;
        dst_scales[s_idx] = src_scales[s_idx];
    }
}

__device__ __forceinline__ uint32_t resolve_embed_row(uint32_t tok, const int32_t* orig_to_act,
                                                      uint32_t full_vocab_size, uint32_t fallback_act_id) {
    if (orig_to_act == nullptr) return tok;
    if (tok >= full_vocab_size) return fallback_act_id;
    int32_t act = orig_to_act[tok];
    return (act >= 0) ? static_cast<uint32_t>(act) : fallback_act_id;
}

__global__ void k_embed_lookup_f32(const float* __restrict__ w, const uint32_t* __restrict__ d_tok,
                                   const int32_t* __restrict__ orig_to_act, uint32_t full_v, uint32_t fb,
                                   float* __restrict__ out, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        uint32_t row = resolve_embed_row(*d_tok, orig_to_act, full_v, fb);
        out[i] = w[static_cast<size_t>(row) * D + i];
    }
}

__global__ void k_embed_lookup_f16(const __half* __restrict__ w, const uint32_t* __restrict__ d_tok,
                                   const int32_t* __restrict__ orig_to_act, uint32_t full_v, uint32_t fb,
                                   float* __restrict__ out, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        uint32_t row = resolve_embed_row(*d_tok, orig_to_act, full_v, fb);
        out[i] = __half2float(w[static_cast<size_t>(row) * D + i]);
    }
}

__global__ void k_embed_lookup_w8(const int8_t* __restrict__ w, const __half* __restrict__ scales,
                                  const uint32_t* __restrict__ d_tok,
                                  const int32_t* __restrict__ orig_to_act, uint32_t full_v, uint32_t fb,
                                  float* __restrict__ out, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        uint32_t row = resolve_embed_row(*d_tok, orig_to_act, full_v, fb);
        float sc = __half2float(scales[row]);
        out[i] = static_cast<float>(w[static_cast<size_t>(row) * D + i]) * sc;
    }
}

__global__ void k_rmsnorm_f32(const float* __restrict__ x, const float* __restrict__ w,
                              float* __restrict__ out, int D, float eps) {
    __shared__ float s_warp[8];
    int tid = threadIdx.x;
    float sum_sq = 0.0f;

    int d4 = D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i = tid; i < d4; i += blockDim.x) {
        float4 v = x4[i];
        sum_sq = fmaf(v.x, v.x, sum_sq);
        sum_sq = fmaf(v.y, v.y, sum_sq);
        sum_sq = fmaf(v.z, v.z, sum_sq);
        sum_sq = fmaf(v.w, v.w, sum_sq);
    }
    sum_sq = warp_reduce_sum(sum_sq);
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) s_warp[wid] = sum_sq;
    __syncthreads();

    if (wid == 0) {
        int nwarps = blockDim.x >> 5;
        float total = (lane < nwarps) ? s_warp[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) s_warp[0] = rsqrtf(total / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float rrms = s_warp[0];

    float4* out4 = reinterpret_cast<float4*>(out);
    if (w != nullptr) {
        const float4* w4 = reinterpret_cast<const float4*>(w);
        for (int i = tid; i < d4; i += blockDim.x) {
            float4 v = x4[i];
            float4 gw = w4[i];
            out4[i] = make_float4(v.x * rrms * gw.x, v.y * rrms * gw.y, v.z * rrms * gw.z, v.w * rrms * gw.w);
        }
    } else {
        for (int i = tid; i < d4; i += blockDim.x) {
            float4 v = x4[i];
            out4[i] = make_float4(v.x * rrms, v.y * rrms, v.z * rrms, v.w * rrms);
        }
    }
}

__device__ __forceinline__ __half2 unpack_u4_to_h2(uint32_t shifted_word) {
    uint32_t raw;
    // lop3.b32: (a & b) | c  ->  (shifted_word & 0x000F000Fu) | 0x64006400u  (LUT = 0xEA)
    asm("lop3.b32 %0, %1, 0x000F000F, 0x64006400, 0xEA;" : "=r"(raw) : "r"(shifted_word));
    __half2 h = *reinterpret_cast<const __half2*>(&raw);
    return __hsub2(h, __float2half2_rn(1032.0f));
}

__device__ __forceinline__ float dot8_w4_lds128(uint32_t word, const uint4& x_raw) {
    const __half2* x_h2 = reinterpret_cast<const __half2*>(&x_raw);
    __half2 acc = __hmul2(unpack_u4_to_h2(word), x_h2[0]);
    acc = __hfma2(unpack_u4_to_h2(word >> 4), x_h2[1], acc);
    acc = __hfma2(unpack_u4_to_h2(word >> 8), x_h2[2], acc);
    acc = __hfma2(unpack_u4_to_h2(word >> 12), x_h2[3], acc);
    return __half2float(__low2half(acc)) + __half2float(__high2half(acc));
}

// Super-Kernel GEMV W4 repacked: 8 warps/CTA (256 hilos = 8 filas/CTA), x precargado en smem como __half2
// leído con LDS.128 (uint4), pesos leídos con ld.global.cs.v2.u32 (256 B/warp), cero atomicAdd!
template <int GROUP_SIZE>
__global__ void k_gemv_w4_repacked(const float* __restrict__ x,
                                   const uint32_t* __restrict__ w_rep,
                                   const __half* __restrict__ scales,
                                   const float* __restrict__ bias,
                                   float* __restrict__ y,
                                   int out_f, int in_f, bool add_residual) {
    extern __shared__ uint4 s_x_u4[]; // [in_f / 8]

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    int n_x8 = in_f >> 3;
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
        s_x_u4[i] = packed;
    }
    __syncthreads();

    int row = blockIdx.x * 8 + wid;
    if (row >= out_f) return;

    int n_groups = in_f / GROUP_SIZE;
    int words_per_row = in_f >> 3;
    const uint2* w64 = reinterpret_cast<const uint2*>(w_rep + static_cast<size_t>(row) * words_per_row);
    const __half* s_row = scales + static_cast<size_t>(row) * n_groups;
    int n_u2 = words_per_row >> 1; // in_f / 16

    float acc = 0.0f;
    if constexpr (GROUP_SIZE == 32) {
        for (int idx = lane; idx < n_u2; idx += 32) {
            uint2 v = __ldcs(w64 + idx);
            float sc = __half2float(__ldg(s_row + (idx >> 1)));
            uint4 x0 = s_x_u4[idx * 2];
            uint4 x1 = s_x_u4[idx * 2 + 1];
            float p = dot8_w4_lds128(v.x, x0) + dot8_w4_lds128(v.y, x1);
            acc = fmaf(p, sc, acc);
        }
    } else {
        for (int idx = lane; idx < n_u2; idx += 32) {
            uint2 v = __ldcs(w64 + idx);
            float sc = __half2float(__ldg(s_row + (idx >> 2)));
            uint4 x0 = s_x_u4[idx * 2];
            uint4 x1 = s_x_u4[idx * 2 + 1];
            float p = dot8_w4_lds128(v.x, x0) + dot8_w4_lds128(v.y, x1);
            acc = fmaf(p, sc, acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias != nullptr) acc += bias[row];
        y[row] = add_residual ? (y[row] + acc) : acc;
    }
}

// GEMV W8 per-channel con cargas vectorizadas int4 (16 B/lane = 512 B/warp), 0 smem (x en L1/L2)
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
        float4 xv = x4[i];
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

__device__ __forceinline__ float dot8_e8_h2(uint32_t code16, const uint4* __restrict__ s_cb, const uint4& x_raw) {
    uint32_t cb_idx = code16 & 0xFFu;
    uint32_t s = code16 >> 8;
    uint4 c_raw = s_cb[cb_idx];
    // Aplicar 8 bits de signo sin ramas: bit k de s -> XOR 0x8000 en half k (bit 15 de cada half!)
    uint32_t m0 = ((s & 0x01u) << 15) | ((s & 0x02u) << 30);
    uint32_t m1 = ((s & 0x04u) << 13) | ((s & 0x08u) << 28);
    uint32_t m2 = ((s & 0x10u) << 11) | ((s & 0x20u) << 26);
    uint32_t m3 = ((s & 0x40u) << 9)  | ((s & 0x80u) << 24);
    uint32_t w0 = c_raw.x ^ m0;
    uint32_t w1 = c_raw.y ^ m1;
    uint32_t w2 = c_raw.z ^ m2;
    uint32_t w3 = c_raw.w ^ m3;
    const __half2* x_h2 = reinterpret_cast<const __half2*>(&x_raw);
    __half2 acc = __hmul2(*reinterpret_cast<const __half2*>(&w0), x_h2[0]);
    acc = __hfma2(*reinterpret_cast<const __half2*>(&w1), x_h2[1], acc);
    acc = __hfma2(*reinterpret_cast<const __half2*>(&w2), x_h2[2], acc);
    acc = __hfma2(*reinterpret_cast<const __half2*>(&w3), x_h2[3], acc);
    return __half2float(__low2half(acc)) + __half2float(__high2half(acc));
}

// GEMV W2_E8_G64: tabla E8P 256x8 (4 KB) + s_x_u4 (in_f*2 B) en shared memory,
// 8 warps/CTA (256 hilos = 8 filas/CTA), 4 lanes por grupo g=64 (stride 32 B en s_x_u4 -> 0 bank conflicts en x!).
__global__ void k_gemv_w2_e8(const float* __restrict__ x,
                             const uint16_t* __restrict__ w_codes,
                             const __half* __restrict__ scales,
                             const float* __restrict__ bias,
                             float* __restrict__ y,
                             int out_f, int in_f, bool add_residual) {
    extern __shared__ uint4 smem_u4[];
    uint4* s_cb = smem_u4;          // [256] = 4096 B
    uint4* s_x_u4 = smem_u4 + 256;  // [in_f / 8]

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    s_cb[tid] = make_uint4(
        c_e8_abs_cb_u32[tid][0],
        c_e8_abs_cb_u32[tid][1],
        c_e8_abs_cb_u32[tid][2],
        c_e8_abs_cb_u32[tid][3]);

    int n_x8 = in_f >> 3;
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
        s_x_u4[i] = packed;
    }
    __syncthreads();

    int row = blockIdx.x * 8 + wid;
    if (row >= out_f) return;

    int n_groups = in_f >> 6; // group_size = 64
    int n_u32 = in_f >> 4;    // 2 códigos uint16 (16 pesos) por uint32_t -> 4 lanes/grupo
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_codes + static_cast<size_t>(row) * (in_f >> 3));
    const __half* s_row = scales + static_cast<size_t>(row) * n_groups;

    float acc = 0.0f;
    for (int idx = lane; idx < n_u32; idx += 32) {
        uint32_t pair = __ldcs(w32 + idx);
        float sc = __half2float(__ldg(s_row + (idx >> 2)));
        uint4 x0 = s_x_u4[idx * 2];
        uint4 x1 = s_x_u4[idx * 2 + 1];
        float p = dot8_e8_h2(pair & 0xFFFFu, s_cb, x0) + dot8_e8_h2(pair >> 16, s_cb, x1);
        acc = fmaf(p, sc, acc);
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

// W3_LLOYD_G64 sin bank conflicts: 0 smem (100% ocupación), x leído con __ldg desde L1/L2,
// 4 lanes por grupo de 64 pesos (cada lane lee 1 uint32_t de lo2 = 16 pesos + bits hi1 -> 128 B/warp coalescido!).
__global__ void k_gemv_w3_lloyd(const float* __restrict__ x,
                                const uint8_t* __restrict__ w_packed,
                                const __half* __restrict__ scales,
                                const float* __restrict__ bias,
                                float* __restrict__ y,
                                int out_f, int in_f, bool add_residual) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    if (row >= out_f) return;

    int n_groups = in_f >> 6;
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_packed + static_cast<size_t>(row) * (n_groups * 24));
    const __half* s_row = scales + static_cast<size_t>(row) * n_groups;

    // 4 lanes por grupo -> 8 grupos (512 pesos) por iteración de warp!
    float acc = 0.0f;
    int total_sub = n_groups * 4;
    for (int sub = lane; sub < total_sub; sub += 32) {
        int g = sub >> 2;
        int wi = sub & 3; // 0..3 -> bytes b = wi*4 .. wi*4+3
        const uint32_t* gp = w32 + g * 6;
        uint32_t lw = __ldcs(gp + wi);
        uint32_t hi_lo = __ldcs(gp + 4);
        uint32_t hi_hi = __ldcs(gp + 5);
        float sc = __half2float(__ldg(s_row + g));
        const float* xp = x + g * 64 + wi * 4;
        float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
        float4 x1 = __ldg(reinterpret_cast<const float4*>(xp + 16));
        float4 x2 = __ldg(reinterpret_cast<const float4*>(xp + 32));
        float4 x3 = __ldg(reinterpret_cast<const float4*>(xp + 48));
        const float xv0[4] = {x0.x, x0.y, x0.z, x0.w};
        const float xv1[4] = {x1.x, x1.y, x1.z, x1.w};
        const float xv2[4] = {x2.x, x2.y, x2.z, x2.w};
        const float xv3[4] = {x3.x, x3.y, x3.z, x3.w};

        float g_acc = 0.0f;
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            int b = wi * 4 + bi;
            uint32_t byte = (lw >> (bi * 8)) & 0xFFu;
            int i0 = (byte & 3u) | (((hi_lo >> b) & 1u) << 2);
            int i1 = ((byte >> 2) & 3u) | (((hi_lo >> (b + 16)) & 1u) << 2);
            int i2 = ((byte >> 4) & 3u) | (((hi_hi >> b) & 1u) << 2);
            int i3 = ((byte >> 6) & 3u) | (((hi_hi >> (b + 16)) & 1u) << 2);
            g_acc = fmaf(c_lloyd_3b[i0], xv0[bi], g_acc);
            g_acc = fmaf(c_lloyd_3b[i1], xv1[bi], g_acc);
            g_acc = fmaf(c_lloyd_3b[i2], xv2[bi], g_acc);
            g_acc = fmaf(c_lloyd_3b[i3], xv3[bi], g_acc);
        }
        acc = fmaf(g_acc, sc, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias != nullptr) acc += bias[row];
        y[row] = add_residual ? (y[row] + acc) : acc;
    }
}

} // namespace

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
    int threads = 256;
    int blocks = (hidden_size + threads - 1) / threads;
    if (embed_dtype == codi::fmt::Dtype::W8_SYM_PC) {
        k_embed_lookup_w8<<<blocks, threads, 0, stream>>>(
            static_cast<const int8_t*>(embed_w), embed_scales_or_null,
            d_token_id, d_orig_to_act_or_null, full_vocab_size, fallback_act_id, d_out_x, hidden_size);
    } else if (embed_dtype == codi::fmt::Dtype::FP32) {
        k_embed_lookup_f32<<<blocks, threads, 0, stream>>>(
            static_cast<const float*>(embed_w),
            d_token_id, d_orig_to_act_or_null, full_vocab_size, fallback_act_id, d_out_x, hidden_size);
    } else {
        k_embed_lookup_f16<<<blocks, threads, 0, stream>>>(
            static_cast<const __half*>(embed_w),
            d_token_id, d_orig_to_act_or_null, full_vocab_size, fallback_act_id, d_out_x, hidden_size);
    }
}

void launch_rmsnorm(const float* d_x, const float* d_weight_or_null, float* d_out,
                    int hidden_size, float eps, cudaStream_t stream) {
    k_rmsnorm_f32<<<1, 256, 0, stream>>>(d_x, d_weight_or_null, d_out, hidden_size, eps);
}

void launch_gemv(const float* d_x, const void* d_w, const __half* d_scales_or_null,
                 const float* d_bias_or_null, float* d_y, int out_f, int in_f,
                 codi::fmt::Dtype dtype, bool add_residual, cudaStream_t stream) {
    int blocks4 = (out_f + 3) / 4;
    int blocks8 = (out_f + 7) / 8;
    switch (dtype) {
        case codi::fmt::Dtype::W4_SYM_G64: {
            size_t smem = static_cast<size_t>(in_f) * sizeof(__half);
            k_gemv_w4_repacked<64><<<blocks8, 256, smem, stream>>>(
                d_x, static_cast<const uint32_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, add_residual);
            break;
        }
        case codi::fmt::Dtype::W4_SYM_G32: {
            size_t smem = static_cast<size_t>(in_f) * sizeof(__half);
            k_gemv_w4_repacked<32><<<blocks8, 256, smem, stream>>>(
                d_x, static_cast<const uint32_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, add_residual);
            break;
        }
        case codi::fmt::Dtype::W8_SYM_PC:
            k_gemv_w8_pc<<<blocks4, 128, 0, stream>>>(
                d_x, static_cast<const int8_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, add_residual);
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
        case codi::fmt::Dtype::W2_E8_G64: {
            size_t smem = 4096 + static_cast<size_t>(in_f) * sizeof(__half);
            k_gemv_w2_e8<<<blocks8, 256, smem, stream>>>(
                d_x, static_cast<const uint16_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, add_residual);
            break;
        }
        case codi::fmt::Dtype::W2_LLOYD_G64:
            k_gemv_w2_lloyd<<<blocks8, 256, 0, stream>>>(
                d_x, static_cast<const uint8_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, add_residual);
            break;
        case codi::fmt::Dtype::W3_LLOYD_G64:
            k_gemv_w3_lloyd<<<blocks8, 256, 0, stream>>>(
                d_x, static_cast<const uint8_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, add_residual);
            break;
        default:
            break;
    }
}

} // namespace codi::cuda_kernels

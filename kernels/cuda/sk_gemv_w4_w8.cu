// kernels/cuda/sk_gemv_w4_w8.cu — Super-Kernel 1: GEMV mixto (W4_G32/G64, W8_PC, FP16, FP32, W2/W3 Lloyd) + RMSNorm + Embed
#include "common.cuh"

namespace codi::cuda_kernels {

namespace {

__constant__ float c_lloyd_2b[4] = {-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f};
__constant__ float c_lloyd_3b[8] = {
    -2.1519457f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519457f
};

__global__ void k_embed_lookup_f32(const float* __restrict__ w, const uint32_t* __restrict__ d_tok,
                                   float* __restrict__ out, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        uint32_t tok = *d_tok;
        out[i] = w[static_cast<size_t>(tok) * D + i];
    }
}

__global__ void k_embed_lookup_f16(const __half* __restrict__ w, const uint32_t* __restrict__ d_tok,
                                   float* __restrict__ out, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        uint32_t tok = *d_tok;
        out[i] = __half2float(w[static_cast<size_t>(tok) * D + i]);
    }
}

__global__ void k_rmsnorm_f32(const float* __restrict__ x, const float* __restrict__ w,
                              float* __restrict__ out, int D, float eps) {
    __shared__ float s_warp[8];
    int tid = threadIdx.x;
    float sum_sq = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = x[i];
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) s_warp[wid] = sum_sq;
    __syncthreads();

    float total = 0.0f;
    if (wid == 0) {
        int nwarps = blockDim.x >> 5;
        total = (lane < nwarps) ? s_warp[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) s_warp[0] = rsqrtf(total / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float rrms = s_warp[0];

    for (int i = tid; i < D; i += blockDim.x) {
        float v = x[i] * rrms;
        if (w != nullptr) v *= w[i];
        out[i] = v;
    }
}

// 1 warp por fila de salida, 8 warps por bloque (256 hilos), cargas vectorizadas uint32_t (128 B/warp), cero atomicAdd
template <int GROUP_SIZE>
__global__ void k_gemv_w4_sym(const float* __restrict__ x,
                              const uint8_t* __restrict__ w_packed,
                              const __half* __restrict__ scales,
                              const float* __restrict__ bias,
                              float* __restrict__ y,
                              int out_f, int in_f, bool add_residual) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    if (row >= out_f) return;

    constexpr int HALF = GROUP_SIZE / 2;
    int n_groups = in_f / GROUP_SIZE;
    const uint8_t* w_row = w_packed + static_cast<size_t>(row) * (in_f / 2);
    const __half* s_row = scales + static_cast<size_t>(row) * n_groups;

    float acc = 0.0f;
    if constexpr (GROUP_SIZE == 32) {
        // Cada grupo de 32 pesos ocupa 16 bytes = 4 uint32_t.
        // 32 lanes * 4 bytes = 128 bytes/iteración = 8 grupos de 32 pesos (256 columnas K) contiguos!
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_row);
        int g = 0;
        for (; g + 7 < n_groups; g += 8) {
            uint32_t word = __ldcs(w32 + g * 4 + lane);
            int sub_g = lane >> 2;          // 0..7
            int b0 = (lane & 3) * 4;        // 0, 4, 8, 12
            float sc = __half2float(__ldg(s_row + g + sub_g));
            int base_k = (g + sub_g) * 32 + b0;
            float4 x_lo = *reinterpret_cast<const float4*>(x + base_k);
            float4 x_hi = *reinterpret_cast<const float4*>(x + base_k + 16);

            float p0 = static_cast<float>(static_cast<int>(word & 0x0Fu) - 8) * x_lo.x
                     + static_cast<float>(static_cast<int>((word >> 4) & 0x0Fu) - 8) * x_hi.x;
            float p1 = static_cast<float>(static_cast<int>((word >> 8) & 0x0Fu) - 8) * x_lo.y
                     + static_cast<float>(static_cast<int>((word >> 12) & 0x0Fu) - 8) * x_hi.y;
            float p2 = static_cast<float>(static_cast<int>((word >> 16) & 0x0Fu) - 8) * x_lo.z
                     + static_cast<float>(static_cast<int>((word >> 20) & 0x0Fu) - 8) * x_hi.z;
            float p3 = static_cast<float>(static_cast<int>((word >> 24) & 0x0Fu) - 8) * x_lo.w
                     + static_cast<float>(static_cast<int>((word >> 28) & 0x0Fu) - 8) * x_hi.w;
            acc = fmaf(p0 + p1 + p2 + p3, sc, acc);
        }
        for (; g < n_groups; ++g) {
            if (lane < HALF) {
                uint8_t byte = w_row[g * HALF + lane];
                float sc = __half2float(s_row[g]);
                int q0 = static_cast<int>(byte & 0x0Fu) - 8;
                int q1 = static_cast<int>((byte >> 4) & 0x0Fu) - 8;
                int base_k = g * 32 + lane;
                acc = fmaf(static_cast<float>(q0) * sc, x[base_k], acc);
                acc = fmaf(static_cast<float>(q1) * sc, x[base_k + 16], acc);
            }
        }
    } else {
        // GROUP_SIZE == 64: cada grupo ocupa 32 bytes = 8 uint32_t -> 4 grupos (256 columnas K) por iteración!
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_row);
        int g = 0;
        for (; g + 3 < n_groups; g += 4) {
            uint32_t word = __ldcs(w32 + g * 8 + lane);
            int sub_g = lane >> 3;          // 0..3
            int b0 = (lane & 7) * 4;        // 0, 4, .., 28
            float sc = __half2float(__ldg(s_row + g + sub_g));
            int base_k = (g + sub_g) * 64 + b0;
            float4 x_lo = *reinterpret_cast<const float4*>(x + base_k);
            float4 x_hi = *reinterpret_cast<const float4*>(x + base_k + 32);

            float p0 = static_cast<float>(static_cast<int>(word & 0x0Fu) - 8) * x_lo.x
                     + static_cast<float>(static_cast<int>((word >> 4) & 0x0Fu) - 8) * x_hi.x;
            float p1 = static_cast<float>(static_cast<int>((word >> 8) & 0x0Fu) - 8) * x_lo.y
                     + static_cast<float>(static_cast<int>((word >> 12) & 0x0Fu) - 8) * x_hi.y;
            float p2 = static_cast<float>(static_cast<int>((word >> 16) & 0x0Fu) - 8) * x_lo.z
                     + static_cast<float>(static_cast<int>((word >> 20) & 0x0Fu) - 8) * x_hi.z;
            float p3 = static_cast<float>(static_cast<int>((word >> 24) & 0x0Fu) - 8) * x_lo.w
                     + static_cast<float>(static_cast<int>((word >> 28) & 0x0Fu) - 8) * x_hi.w;
            acc = fmaf(p0 + p1 + p2 + p3, sc, acc);
        }
        for (; g < n_groups; ++g) {
            uint8_t byte = w_row[g * 32 + lane];
            float sc = __half2float(s_row[g]);
            int q0 = static_cast<int>(byte & 0x0Fu) - 8;
            int q1 = static_cast<int>((byte >> 4) & 0x0Fu) - 8;
            int base_k = g * 64 + lane;
            acc = fmaf(static_cast<float>(q0) * sc, x[base_k], acc);
            acc = fmaf(static_cast<float>(q1) * sc, x[base_k + 32], acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias != nullptr) acc += bias[row];
        y[row] = add_residual ? (y[row] + acc) : acc;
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
    int row = blockIdx.x * 8 + wid;
    if (row >= out_f) return;

    const int8_t* w_row = w + static_cast<size_t>(row) * in_f;
    float sc = __half2float(__ldg(scales + row));
    float acc = 0.0f;
    int k4 = in_f >> 2;
    const char4* w4 = reinterpret_cast<const char4*>(w_row);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i = lane; i < k4; i += 32) {
        char4 wv = __ldcs(w4 + i);
        float4 xv = x4[i];
        acc = fmaf(static_cast<float>(wv.x), xv.x, acc);
        acc = fmaf(static_cast<float>(wv.y), xv.y, acc);
        acc = fmaf(static_cast<float>(wv.z), xv.z, acc);
        acc = fmaf(static_cast<float>(wv.w), xv.w, acc);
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
    int row = blockIdx.x * 8 + wid;
    if (row >= out_f) return;

    const __half* w_row = w + static_cast<size_t>(row) * in_f;
    float acc = 0.0f;
    for (int k = lane; k < in_f; k += 32) {
        acc = fmaf(__half2float(w_row[k]), x[k], acc);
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
    int row = blockIdx.x * 8 + wid;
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

    int n_groups = in_f / 64;
    const uint8_t* w_row = w_packed + static_cast<size_t>(row) * (n_groups * 24);
    const __half* s_row = scales + static_cast<size_t>(row) * n_groups;

    float acc = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        if (lane < 16) {
            const uint8_t* gp = w_row + g * 24;
            uint8_t lo = gp[lane];
            uint64_t hi_bits = 0;
            #pragma unroll
            for (int b = 0; b < 8; ++b) hi_bits |= static_cast<uint64_t>(gp[16 + b]) << (b * 8);
            float sc = __half2float(s_row[g]);
            int base_k = g * 64 + lane;
            int i0 = (lo & 3u) | (static_cast<int>((hi_bits >> lane) & 1ULL) << 2);
            int i1 = ((lo >> 2) & 3u) | (static_cast<int>((hi_bits >> (lane + 16)) & 1ULL) << 2);
            int i2 = ((lo >> 4) & 3u) | (static_cast<int>((hi_bits >> (lane + 32)) & 1ULL) << 2);
            int i3 = ((lo >> 6) & 3u) | (static_cast<int>((hi_bits >> (lane + 48)) & 1ULL) << 2);
            acc = fmaf(c_lloyd_3b[i0] * sc, x[base_k], acc);
            acc = fmaf(c_lloyd_3b[i1] * sc, x[base_k + 16], acc);
            acc = fmaf(c_lloyd_3b[i2] * sc, x[base_k + 32], acc);
            acc = fmaf(c_lloyd_3b[i3] * sc, x[base_k + 48], acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias != nullptr) acc += bias[row];
        y[row] = add_residual ? (y[row] + acc) : acc;
    }
}

} // namespace

void launch_embed_lookup(const void* embed_w, codi::fmt::Dtype embed_dtype,
                         const uint32_t* d_token_id, float* d_out_x, int hidden_size,
                         cudaStream_t stream) {
    int threads = 256;
    int blocks = (hidden_size + threads - 1) / threads;
    if (embed_dtype == codi::fmt::Dtype::FP32) {
        k_embed_lookup_f32<<<blocks, threads, 0, stream>>>(
            static_cast<const float*>(embed_w), d_token_id, d_out_x, hidden_size);
    } else {
        k_embed_lookup_f16<<<blocks, threads, 0, stream>>>(
            static_cast<const __half*>(embed_w), d_token_id, d_out_x, hidden_size);
    }
}

void launch_rmsnorm(const float* d_x, const float* d_weight_or_null, float* d_out,
                    int hidden_size, float eps, cudaStream_t stream) {
    k_rmsnorm_f32<<<1, 256, 0, stream>>>(d_x, d_weight_or_null, d_out, hidden_size, eps);
}

void launch_gemv(const float* d_x, const void* d_w, const __half* d_scales_or_null,
                 const float* d_bias_or_null, float* d_y, int out_f, int in_f,
                 codi::fmt::Dtype dtype, bool add_residual, cudaStream_t stream) {
    int blocks = (out_f + 7) / 8;
    int threads = 256;
    switch (dtype) {
        case codi::fmt::Dtype::W4_SYM_G64:
            k_gemv_w4_sym<64><<<blocks, threads, 0, stream>>>(
                d_x, static_cast<const uint8_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, add_residual);
            break;
        case codi::fmt::Dtype::W4_SYM_G32:
            k_gemv_w4_sym<32><<<blocks, threads, 0, stream>>>(
                d_x, static_cast<const uint8_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, add_residual);
            break;
        case codi::fmt::Dtype::W8_SYM_PC:
            k_gemv_w8_pc<<<blocks, threads, 0, stream>>>(
                d_x, static_cast<const int8_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, add_residual);
            break;
        case codi::fmt::Dtype::FP16:
        case codi::fmt::Dtype::W16_FP16:
            k_gemv_fp16<<<blocks, threads, 0, stream>>>(
                d_x, static_cast<const __half*>(d_w), d_bias_or_null, d_y, out_f, in_f, add_residual);
            break;
        case codi::fmt::Dtype::FP32:
            k_gemv_fp32<<<blocks, threads, 0, stream>>>(
                d_x, static_cast<const float*>(d_w), d_bias_or_null, d_y, out_f, in_f, add_residual);
            break;
        case codi::fmt::Dtype::W2_LLOYD_G64:
            k_gemv_w2_lloyd<<<blocks, threads, 0, stream>>>(
                d_x, static_cast<const uint8_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, add_residual);
            break;
        case codi::fmt::Dtype::W3_LLOYD_G64:
            k_gemv_w3_lloyd<<<blocks, threads, 0, stream>>>(
                d_x, static_cast<const uint8_t*>(d_w), d_scales_or_null, d_bias_or_null, d_y, out_f, in_f, add_residual);
            break;
        default:
            break;
    }
}

} // namespace codi::cuda_kernels

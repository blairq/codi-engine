// kernels/cuda/sk_lm_head_sample.cu — Super-Kernel 6B: Argmax determinista en 2 pasos (cero atomicAdd) + act_to_orig
#include "common.cuh"

namespace codi::cuda_kernels {
namespace {

inline constexpr int kArgmaxBlocks = 64;

__global__ void k_argmax_stage1(const float* __restrict__ logits,
                                float* __restrict__ block_vals,
                                uint32_t* __restrict__ block_idxs,
                                int vocab_size) {
    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int stride = blockDim.x * gridDim.x;

    float best_v = -1e30f;
    uint32_t best_i = 0;

    for (int i = bid * blockDim.x + tid; i < vocab_size; i += stride) {
        float v = logits[i];
        if (v > best_v || (v == best_v && static_cast<uint32_t>(i) < best_i)) {
            best_v = v;
            best_i = static_cast<uint32_t>(i);
        }
    }

    // Reducción warp determinista (desempate por menor índice)
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0) {
        float v = (lane < 8) ? s_val[lane] : -1e30f;
        uint32_t idx = (lane < 8) ? s_idx[lane] : 0xffffffffu;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, offset);
            uint32_t oi = __shfl_xor_sync(0xffffffffu, idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            block_vals[bid] = v;
            block_idxs[bid] = idx;
        }
    }
}

__global__ void k_argmax_stage2(const float* __restrict__ block_vals,
                                const uint32_t* __restrict__ block_idxs,
                                const uint32_t* __restrict__ act_to_orig,
                                uint32_t* __restrict__ out_token_id,
                                int n_blocks) {
    int tid = threadIdx.x;
    float best_v = (tid < n_blocks) ? block_vals[tid] : -1e30f;
    uint32_t best_i = (tid < n_blocks) ? block_idxs[tid] : 0xffffffffu;

    __shared__ float s_val[4];
    __shared__ uint32_t s_idx[4];

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();

    if (tid == 0) {
        float fv = s_val[0];
        uint32_t fi = s_idx[0];
        int nwarps = blockDim.x >> 5;
        for (int w = 1; w < nwarps; ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) {
                fv = s_val[w];
                fi = s_idx[w];
            }
        }
        *out_token_id = (act_to_orig != nullptr) ? act_to_orig[fi] : fi;
    }
}

__global__ void k_argmax_stage1_batch(const float* __restrict__ logits_batch,
                                      float* __restrict__ block_vals_batch,
                                      uint32_t* __restrict__ block_idxs_batch,
                                      int vocab_size) {
    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int b = blockIdx.y;
    int stride = blockDim.x * gridDim.x;
    const float* logits = logits_batch + static_cast<size_t>(b) * vocab_size;

    float best_v = -1e30f;
    uint32_t best_i = 0;

    for (int i = bid * blockDim.x + tid; i < vocab_size; i += stride) {
        float v = logits[i];
        if (v > best_v || (v == best_v && static_cast<uint32_t>(i) < best_i)) {
            best_v = v;
            best_i = static_cast<uint32_t>(i);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0) {
        float v = (lane < 8) ? s_val[lane] : -1e30f;
        uint32_t idx = (lane < 8) ? s_idx[lane] : 0xffffffffu;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, offset);
            uint32_t oi = __shfl_xor_sync(0xffffffffu, idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            block_vals_batch[b * kArgmaxBlocks + bid] = v;
            block_idxs_batch[b * kArgmaxBlocks + bid] = idx;
        }
    }
}

__global__ void k_argmax_stage2_batch(const float* __restrict__ block_vals_batch,
                                      const uint32_t* __restrict__ block_idxs_batch,
                                      const uint32_t* __restrict__ act_to_orig,
                                      uint32_t* __restrict__ out_token_ids,
                                      int n_blocks) {
    int tid = threadIdx.x;
    int b = blockIdx.x;
    const float* block_vals = block_vals_batch + b * kArgmaxBlocks;
    const uint32_t* block_idxs = block_idxs_batch + b * kArgmaxBlocks;

    float best_v = (tid < n_blocks) ? block_vals[tid] : -1e30f;
    uint32_t best_i = (tid < n_blocks) ? block_idxs[tid] : 0xffffffffu;

    __shared__ float s_val[4];
    __shared__ uint32_t s_idx[4];

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();

    if (tid == 0) {
        float fv = s_val[0];
        uint32_t fi = s_idx[0];
        int nwarps = blockDim.x >> 5;
        for (int w = 1; w < nwarps; ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) {
                fv = s_val[w];
                fi = s_idx[w];
            }
        }
        out_token_ids[b] = (act_to_orig != nullptr) ? act_to_orig[fi] : fi;
    }
}

// ---------------------------------------------------------------------------
// Entropía exacta de Shannon en GPU (< 20 us, 0 copia de 590 KB logits a CPU!)
// ---------------------------------------------------------------------------

__global__ void k_logit_entropy_stage1(const float* __restrict__ logits,
                                       float* __restrict__ block_max,
                                       float* __restrict__ block_z,
                                       float* __restrict__ block_s,
                                       uint32_t* __restrict__ block_nan,
                                       int vocab_size) {
    __shared__ float s_max[8];
    __shared__ float s_z[8];
    __shared__ float s_s[8];
    __shared__ uint32_t s_nan[8];

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int stride = blockDim.x * gridDim.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    // Pass 1: máximo finito local + detección NaN/Inf
    float local_max = -1e30f;
    uint32_t local_nan = 0u;
    for (int i = bid * blockDim.x + tid; i < vocab_size; i += stride) {
        float v = logits[i];
        if (isfinite(v)) {
            local_max = fmaxf(local_max, v);
        } else {
            local_nan = 1u;
        }
    }
    local_max = warp_reduce_max(local_max);
    uint32_t warp_nan = (__ballot_sync(0xffffffffu, local_nan != 0u) != 0u) ? 1u : 0u;
    if (lane == 0) {
        s_max[wid] = local_max;
        s_nan[wid] = warp_nan;
    }
    __syncthreads();

    if (wid == 0) {
        float m = (lane < 8) ? s_max[lane] : -1e30f;
        uint32_t nf = (lane < 8) ? s_nan[lane] : 0u;
        m = warp_reduce_max(m);
        uint32_t any_n = (__ballot_sync(0xffffffffu, nf != 0u) != 0u) ? 1u : 0u;
        if (lane == 0) {
            s_max[0] = m;
            s_nan[0] = any_n;
        }
    }
    __syncthreads();

    // Pass 2: Z = sum(exp(v - m)) y S = sum((v - m) * exp(v - m)) (slice ~9 KB reside en L1!)
    float m_blk = s_max[0];
    float z_acc = 0.0f;
    float s_acc = 0.0f;
    for (int i = bid * blockDim.x + tid; i < vocab_size; i += stride) {
        float v = logits[i];
        if (isfinite(v)) {
            float d = v - m_blk;
            float e = expf(d);
            z_acc += e;
            s_acc = fmaf(d, e, s_acc);
        }
    }
    z_acc = warp_reduce_sum(z_acc);
    s_acc = warp_reduce_sum(s_acc);
    if (lane == 0) {
        s_z[wid] = z_acc;
        s_s[wid] = s_acc;
    }
    __syncthreads();

    if (wid == 0) {
        float tz = (lane < 8) ? s_z[lane] : 0.0f;
        float ts = (lane < 8) ? s_s[lane] : 0.0f;
        tz = warp_reduce_sum(tz);
        ts = warp_reduce_sum(ts);
        if (lane == 0) {
            block_max[bid] = m_blk;
            block_z[bid] = tz;
            block_s[bid] = ts;
            block_nan[bid] = s_nan[0];
        }
    }
}

__global__ void k_logit_entropy_stage2(const float* __restrict__ block_max,
                                       const float* __restrict__ block_z,
                                       const float* __restrict__ block_s,
                                       const uint32_t* __restrict__ block_nan,
                                       float* __restrict__ out_stats,
                                       int n_blocks) {
    if (threadIdx.x != 0) return;
    double m_max = -1e30;
    uint32_t any_nan = 0u;
    for (int b = 0; b < n_blocks; ++b) {
        any_nan |= block_nan[b];
        if (block_z[b] > 0.0f) {
            double mb = static_cast<double>(block_max[b]);
            if (mb > m_max) m_max = mb;
        }
    }
    double z_tot = 0.0;
    double s_tot = 0.0;
    for (int b = 0; b < n_blocks; ++b) {
        double zb = static_cast<double>(block_z[b]);
        if (zb > 0.0) {
            double dm = static_cast<double>(block_max[b]) - m_max;
            double w = exp(dm);
            double sb = static_cast<double>(block_s[b]);
            z_tot += zb * w;
            s_tot += (sb + dm * zb) * w;
        }
    }
    double h = (z_tot > 0.0) ? (log(z_tot) - s_tot / z_tot) : 0.0;
    if (h < 0.0) h = 0.0;
    out_stats[0] = static_cast<float>(h);
    out_stats[1] = (z_tot > 0.0) ? static_cast<float>(m_max) : 0.0f;
    out_stats[2] = any_nan ? 1.0f : 0.0f;
}

} // namespace

void launch_argmax_deterministic(const float* d_logits, const uint32_t* d_act_to_orig_or_null,
                                 float* d_block_vals, uint32_t* d_block_idxs,
                                 uint32_t* d_out_token_id, int vocab_size, cudaStream_t stream) {
    int n_blocks = (vocab_size + 255) / 256;
    if (n_blocks > kArgmaxBlocks) n_blocks = kArgmaxBlocks;
    if (n_blocks < 1) n_blocks = 1;
    k_argmax_stage1<<<n_blocks, 256, 0, stream>>>(d_logits, d_block_vals, d_block_idxs, vocab_size);
    k_argmax_stage2<<<1, 64, 0, stream>>>(d_block_vals, d_block_idxs, d_act_to_orig_or_null, d_out_token_id, n_blocks);
}

void launch_argmax_deterministic_batch(const float* d_logits_batch, const uint32_t* d_act_to_orig_or_null,
                                       float* d_block_vals_batch, uint32_t* d_block_idxs_batch,
                                       uint32_t* d_out_token_ids, int vocab_size, int batch_b, cudaStream_t stream) {
    int n_blocks = (vocab_size + 255) / 256;
    if (n_blocks > kArgmaxBlocks) n_blocks = kArgmaxBlocks;
    if (n_blocks < 1) n_blocks = 1;
    dim3 grid1(n_blocks, batch_b);
    k_argmax_stage1_batch<<<grid1, 256, 0, stream>>>(d_logits_batch, d_block_vals_batch, d_block_idxs_batch, vocab_size);
    k_argmax_stage2_batch<<<batch_b, 64, 0, stream>>>(d_block_vals_batch, d_block_idxs_batch, d_act_to_orig_or_null, d_out_token_ids, n_blocks);
}

void launch_logit_entropy_stats(const float* d_logits,
                                float* d_block_max, float* d_block_z, float* d_block_s,
                                uint32_t* d_block_nan, float* d_out_stats,
                                int vocab_size, cudaStream_t stream) {
    int n_blocks = (vocab_size + 255) / 256;
    if (n_blocks > kArgmaxBlocks) n_blocks = kArgmaxBlocks;
    if (n_blocks < 1) n_blocks = 1;
    k_logit_entropy_stage1<<<n_blocks, 256, 0, stream>>>(
        d_logits, d_block_max, d_block_z, d_block_s, d_block_nan, vocab_size);
    k_logit_entropy_stage2<<<1, 32, 0, stream>>>(
        d_block_max, d_block_z, d_block_s, d_block_nan, d_out_stats, n_blocks);
}

} // namespace codi::cuda_kernels

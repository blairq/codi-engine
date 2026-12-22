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

} // namespace codi::cuda_kernels

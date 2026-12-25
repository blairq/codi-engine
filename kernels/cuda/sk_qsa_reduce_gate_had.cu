// kernels/cuda/sk_qsa_reduce_gate_had.cu — Super-Kernel 4B: Reducción Split-K + H_D -> sigmoid(gate) -> H_o
#include "common.cuh"

namespace codi::cuda_kernels {
namespace {

// grid = num_q_heads, blockDim.x = head_dim (64..256)
__global__ void k_qsa_reduce_gate_had(const float* __restrict__ part_o,
                                      const float* __restrict__ part_ml,
                                      const float* __restrict__ gate_in,
                                      float* __restrict__ attn_out,
                                      __half2* __restrict__ attn_out_h2,
                                      int head_dim, int had_o_block, bool kv_int8) {
    extern __shared__ float smem[];
    float* s_vec = smem; // [head_dim]

    int hq = blockIdx.x;
    int tid = threadIdx.x;
    int bdim = blockDim.x;

    // 1. Reducción determinista online-softmax sobre los kQsaNumSplits parciales
    float m_tot = -1e30f;
    #pragma unroll
    for (int s = 0; s < kQsaNumSplits; ++s) {
        float l_s = part_ml[(static_cast<size_t>(hq) * kQsaNumSplits + s) * 2 + 1];
        if (l_s > 0.0f) {
            float m_s = part_ml[(static_cast<size_t>(hq) * kQsaNumSplits + s) * 2 + 0];
            m_tot = fmaxf(m_tot, m_s);
        }
    }

    float l_tot = 0.0f;
    float o_tot = 0.0f;
    #pragma unroll
    for (int s = 0; s < kQsaNumSplits; ++s) {
        size_t ml_idx = (static_cast<size_t>(hq) * kQsaNumSplits + s) * 2;
        float l_s = part_ml[ml_idx + 1];
        if (l_s > 0.0f) {
            float m_s = part_ml[ml_idx + 0];
            float w = expf(m_s - m_tot);
            l_tot += l_s * w;
            size_t o_idx = (static_cast<size_t>(hq) * kQsaNumSplits + s) * head_dim + tid;
            o_tot = fmaf(part_o[o_idx], w, o_tot);
        }
    }
    s_vec[tid] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    __syncthreads();

    // 2. Si kv_int8: des-rotar H_{head_dim} antes de aplicar attn_output_gate (H_D es simétrica)
    if (kv_int8) {
        fwht_smem_norm(s_vec, head_dim, tid, bdim);
    }

    // 3. Compuerta sigmoide de Qwen3.5 (attn_output_gate)
    if (gate_in != nullptr) {
        s_vec[tid] *= sigmoid_f32(gate_in[hq * head_dim + tid]);
        __syncthreads();
    }

    // 4. Rotación Hadamard H_{had_o_block} online antes de o_proj
    if (had_o_block > 0 && had_o_block == head_dim) {
        fwht_smem_norm(s_vec, head_dim, tid, bdim);
    }

    attn_out[hq * head_dim + tid] = s_vec[tid];
    if (attn_out_h2 != nullptr && tid < (head_dim >> 1)) {
        attn_out_h2[hq * (head_dim >> 1) + tid] = __floats2half2_rn(s_vec[tid * 2], s_vec[tid * 2 + 1]);
    }
}

// Variante batcheada: grid = (num_q_heads, batch_m), blockDim.x = head_dim
__global__ void k_qsa_reduce_gate_had_batch(const float* __restrict__ part_o_batch,
                                            const float* __restrict__ part_ml_batch,
                                            const float* __restrict__ gate_batch,
                                            float* __restrict__ attn_out_batch,
                                            int num_q_heads, int head_dim, int had_o_block, bool kv_int8) {
    extern __shared__ float smem[];
    float* s_vec = smem;

    int hq = blockIdx.x;
    int m = blockIdx.y;
    int tid = threadIdx.x;
    int bdim = blockDim.x;

    size_t ml_base = (static_cast<size_t>(m) * num_q_heads + hq) * kQsaNumSplits * 2;
    size_t o_base = (static_cast<size_t>(m) * num_q_heads + hq) * kQsaNumSplits * head_dim;

    float m_tot = -1e30f;
    #pragma unroll
    for (int s = 0; s < kQsaNumSplits; ++s) {
        float l_s = part_ml_batch[ml_base + s * 2 + 1];
        if (l_s > 0.0f) {
            float m_s = part_ml_batch[ml_base + s * 2 + 0];
            m_tot = fmaxf(m_tot, m_s);
        }
    }

    float l_tot = 0.0f;
    float o_tot = 0.0f;
    #pragma unroll
    for (int s = 0; s < kQsaNumSplits; ++s) {
        float l_s = part_ml_batch[ml_base + s * 2 + 1];
        if (l_s > 0.0f) {
            float m_s = part_ml_batch[ml_base + s * 2 + 0];
            float w = expf(m_s - m_tot);
            l_tot += l_s * w;
            o_tot = fmaf(part_o_batch[o_base + static_cast<size_t>(s) * head_dim + tid], w, o_tot);
        }
    }
    s_vec[tid] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    __syncthreads();

    if (kv_int8) {
        fwht_smem_norm(s_vec, head_dim, tid, bdim);
    }

    size_t out_off = (static_cast<size_t>(m) * num_q_heads + hq) * head_dim;
    if (gate_batch != nullptr) {
        s_vec[tid] *= sigmoid_f32(gate_batch[out_off + tid]);
        __syncthreads();
    }

    if (had_o_block > 0 && had_o_block == head_dim) {
        fwht_smem_norm(s_vec, head_dim, tid, bdim);
    }

    attn_out_batch[out_off + tid] = s_vec[tid];
}

} // namespace

void launch_qsa_reduce_gate_had_internal(const float* d_part_o, const float* d_part_ml,
                                         const float* d_gate_or_null, float* d_attn_out,
                                         __half2* d_attn_out_h2_or_null,
                                         int num_q_heads, int head_dim, int had_o_block,
                                         bool kv_int8, cudaStream_t stream) {
    size_t smem_bytes = static_cast<size_t>(head_dim) * sizeof(float);
    k_qsa_reduce_gate_had<<<num_q_heads, head_dim, smem_bytes, stream>>>(
        d_part_o, d_part_ml, d_gate_or_null, d_attn_out, d_attn_out_h2_or_null, head_dim, had_o_block, kv_int8);
}

void launch_qsa_reduce_gate_had_batch_internal(const float* d_part_o_batch, const float* d_part_ml_batch,
                                               const float* d_gate_batch_or_null, float* d_attn_out_batch,
                                               int num_q_heads, int head_dim, int had_o_block,
                                               int batch_m, bool kv_int8, cudaStream_t stream) {
    dim3 grid(num_q_heads, batch_m);
    size_t smem_bytes = static_cast<size_t>(head_dim) * sizeof(float);
    k_qsa_reduce_gate_had_batch<<<grid, head_dim, smem_bytes, stream>>>(
        d_part_o_batch, d_part_ml_batch, d_gate_batch_or_null, d_attn_out_batch,
        num_q_heads, head_dim, had_o_block, kv_int8);
}

} // namespace codi::cuda_kernels

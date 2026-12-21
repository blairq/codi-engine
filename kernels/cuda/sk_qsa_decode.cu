// kernels/cuda/sk_qsa_decode.cu — Super-Kernel 4A: Atención Split-K KV INT8 H256 / FP32 (cero atomicAdd)
#include "common.cuh"

namespace codi::cuda_kernels {
namespace {

// grid = (num_q_heads, kQsaNumSplits), blockDim.x = head_dim (64..256)
__global__ void k_qsa_decode_splitk(const float* __restrict__ q_work,
                                    const void* __restrict__ k_cache,
                                    const __half* __restrict__ k_scales,
                                    const void* __restrict__ v_cache,
                                    const __half* __restrict__ v_scales,
                                    const int32_t* __restrict__ d_cur_pos,
                                    float* __restrict__ part_o,
                                    float* __restrict__ part_ml,
                                    int num_q_heads, int num_kv_heads, int head_dim,
                                    bool kv_int8) {
    extern __shared__ float smem[];
    float* s_red = smem; // [8]

    int hq = blockIdx.x;
    int split = blockIdx.y;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = bdim >> 5;

    int seq_len = (*d_cur_pos) + 1;
    int chunk = (seq_len + kQsaNumSplits - 1) / kQsaNumSplits;
    int t_start = split * chunk;
    int t_end = min(seq_len, t_start + chunk);

    size_t ml_idx = (static_cast<size_t>(hq) * kQsaNumSplits + split) * 2;
    size_t o_base = (static_cast<size_t>(hq) * kQsaNumSplits + split) * head_dim;

    if (t_start >= t_end) {
        if (tid == 0) {
            part_ml[ml_idx + 0] = -1e30f;
            part_ml[ml_idx + 1] = 0.0f;
        }
        part_o[o_base + tid] = 0.0f;
        return;
    }

    int rep = num_q_heads / num_kv_heads;
    int hkv = hq / rep;
    float q_val = q_work[hq * head_dim + tid];
    float scale = rsqrtf(static_cast<float>(head_dim));

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o_acc = 0.0f;

    const int8_t* k_i8 = static_cast<const int8_t*>(k_cache);
    const int8_t* v_i8 = static_cast<const int8_t*>(v_cache);
    const float* k_f32 = static_cast<const float*>(k_cache);
    const float* v_f32 = static_cast<const float*>(v_cache);

    for (int t = t_start; t < t_end; ++t) {
        size_t kv_off = (static_cast<size_t>(t) * num_kv_heads + hkv) * head_dim + tid;
        size_t sc_off = static_cast<size_t>(t) * num_kv_heads + hkv;

        float kv_k = kv_int8 ? (static_cast<float>(k_i8[kv_off]) * __half2float(k_scales[sc_off])) : k_f32[kv_off];
        float prod = q_val * kv_k;
        prod = warp_reduce_sum(prod);
        if (lane == 0) s_red[wid] = prod;
        __syncthreads();
        if (wid == 0) {
            float dot = (lane < nwarps) ? s_red[lane] : 0.0f;
            dot = warp_reduce_sum(dot);
            if (lane == 0) s_red[0] = dot * scale;
        }
        __syncthreads();

        float score = s_red[0];
        float m_new = fmaxf(m_run, score);
        float alpha = expf(m_run - m_new);
        float p = expf(score - m_new);
        float kv_v = kv_int8 ? (static_cast<float>(v_i8[kv_off]) * __half2float(v_scales[sc_off])) : v_f32[kv_off];

        o_acc = fmaf(p, kv_v, o_acc * alpha);
        l_run = l_run * alpha + p;
        m_run = m_new;
    }

    if (tid == 0) {
        part_ml[ml_idx + 0] = m_run;
        part_ml[ml_idx + 1] = l_run;
    }
    part_o[o_base + tid] = o_acc;
}

} // namespace

// Declaración interna del reductor en sk_qsa_reduce_gate_had.cu
void launch_qsa_reduce_gate_had_internal(
    const float* d_part_o,
    const float* d_part_ml,
    const float* d_gate_or_null,
    float* d_attn_out,
    int num_q_heads,
    int head_dim,
    int had_o_block,
    bool kv_int8,
    cudaStream_t stream);

void launch_qsa_decode_and_reduce(const float* d_q_work, const float* d_gate_or_null,
                                   const void* d_k_cache, const __half* d_k_scales_or_null,
                                   const void* d_v_cache, const __half* d_v_scales_or_null,
                                   const int32_t* d_cur_pos, float* d_part_o, float* d_part_ml,
                                   float* d_attn_out, int num_q_heads, int num_kv_heads,
                                   int head_dim, int had_o_block, bool kv_int8,
                                   cudaStream_t stream) {
    dim3 grid(num_q_heads, kQsaNumSplits);
    k_qsa_decode_splitk<<<grid, head_dim, 8 * sizeof(float), stream>>>(
        d_q_work, d_k_cache, d_k_scales_or_null, d_v_cache, d_v_scales_or_null,
        d_cur_pos, d_part_o, d_part_ml, num_q_heads, num_kv_heads, head_dim, kv_int8);

    launch_qsa_reduce_gate_had_internal(
        d_part_o, d_part_ml, d_gate_or_null, d_attn_out,
        num_q_heads, head_dim, had_o_block, kv_int8, stream);
}

} // namespace codi::cuda_kernels

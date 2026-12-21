// kernels/cuda/sk_gdn_fused.cu — Super-Kernel 2: Conv1d k=4 + SiLU + Delta FP32 + RMSNormGated SiLU(z) + Hadamard H_out
#include "common.cuh"

namespace codi::cuda_kernels {
namespace {

// Actualiza estado causal conv1d [C, K-1] y emite SiLU(conv1d(x)) [C]
__global__ void k_gdn_conv1d_silu(const float* __restrict__ mixed_qkv,
                                  const float* __restrict__ conv_w,
                                  const float* __restrict__ conv_b,
                                  float* __restrict__ conv_state,
                                  float* __restrict__ conv_out,
                                  int conv_dim, int conv_k) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    int km1 = conv_k - 1;
    float* st = conv_state + static_cast<size_t>(c) * km1;
    const float* cw = conv_w + static_cast<size_t>(c) * conv_k;

    float x_new = mixed_qkv[c];
    float acc = (conv_b != nullptr) ? conv_b[c] : 0.0f;
    for (int j = 0; j < km1; ++j) {
        acc = fmaf(st[j], cw[j], acc);
    }
    acc = fmaf(x_new, cw[km1], acc);

    // Desplazar ventana causal
    for (int j = 0; j < km1 - 1; ++j) {
        st[j] = st[j + 1];
    }
    if (km1 > 0) st[km1 - 1] = x_new;

    conv_out[c] = silu_f32(acc);
}

// 1 bloque por cabeza V (hv = blockIdx.x), blockDim.x = head_v_dim (32..128)
// S[hv] tiene layout [head_k_dim, head_v_dim] en FP32 (cada hilo v maneja una columna completa de S!)
__global__ void k_gdn_delta_norm_had(const float* __restrict__ conv_out,
                                     const float* __restrict__ z_all,
                                     const float* __restrict__ ab_all,
                                     const float* __restrict__ A_log,
                                     const float* __restrict__ dt_bias,
                                     const float* __restrict__ norm_w,
                                     float* __restrict__ S_all,
                                     float* __restrict__ out_rot,
                                     int num_k_heads, int num_v_heads,
                                     int head_k_dim, int head_v_dim,
                                     int had_out_block, float eps) {
    extern __shared__ float smem[];
    // smem layout: s_q[head_k_dim], s_k[head_k_dim], s_o[head_v_dim], s_red[4]
    float* s_q = smem;
    float* s_k = s_q + head_k_dim;
    float* s_o = s_k + head_k_dim;
    float* s_red = s_o + head_v_dim;

    int hv = blockIdx.x;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int rep = num_v_heads / num_k_heads;
    int hk = hv / rep;

    int key_dim = num_k_heads * head_k_dim;
    const float* q_ptr = conv_out + hk * head_k_dim;
    const float* k_ptr = conv_out + key_dim + hk * head_k_dim;
    const float* v_ptr = conv_out + 2 * key_dim + hv * head_v_dim;
    const float* z_ptr = z_all + hv * head_v_dim;

    // 1. Cargar q y k en smem y calcular L2-norm + escala 1/sqrt(head_k_dim) para q
    float q_sq = 0.0f;
    float k_sq = 0.0f;
    for (int i = tid; i < head_k_dim; i += bdim) {
        float qv = q_ptr[i];
        float kv = k_ptr[i];
        s_q[i] = qv;
        s_k[i] = kv;
        q_sq += qv * qv;
        k_sq += kv * kv;
    }
    q_sq = warp_reduce_sum(q_sq);
    k_sq = warp_reduce_sum(k_sq);
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = bdim >> 5;
    if (lane == 0) {
        s_red[wid] = q_sq;
        s_red[4 + wid] = k_sq;
    }
    __syncthreads();

    if (wid == 0) {
        float tq = (lane < nwarps) ? s_red[lane] : 0.0f;
        float tk = (lane < nwarps) ? s_red[4 + lane] : 0.0f;
        tq = warp_reduce_sum(tq);
        tk = warp_reduce_sum(tk);
        if (lane == 0) {
            s_red[0] = rsqrtf(tq + 1e-6f) * rsqrtf(static_cast<float>(head_k_dim));
            s_red[1] = rsqrtf(tk + 1e-6f);
        }
    }
    __syncthreads();

    float q_scale = s_red[0];
    float k_scale = s_red[1];
    for (int i = tid; i < head_k_dim; i += bdim) {
        s_q[i] *= q_scale;
        s_k[i] *= k_scale;
    }
    __syncthreads();

    // 2. Parámetros escalares beta y decay = exp(g) para esta cabeza hv
    float b_val = ab_all[hv];
    float a_val = ab_all[num_v_heads + hv];
    float beta = sigmoid_f32(b_val);
    float g = -expf(A_log[hv]) * softplus_f32(a_val + dt_bias[hv]);
    float decay = expf(g);

    // 3. Regla Delta en FP32: cada hilo procesa su columna v de S[hv, :, v]
    float* S_h = S_all + static_cast<size_t>(hv) * head_k_dim * head_v_dim;
    if (tid < head_v_dim) {
        int v_idx = tid;
        float kv_mem = 0.0f;
        for (int k_idx = 0; k_idx < head_k_dim; ++k_idx) {
            float s_val = S_h[k_idx * head_v_dim + v_idx] * decay;
            S_h[k_idx * head_v_dim + v_idx] = s_val;
            kv_mem = fmaf(s_val, s_k[k_idx], kv_mem);
        }
        float delta = (v_ptr[v_idx] - kv_mem) * beta;
        float o_val = 0.0f;
        for (int k_idx = 0; k_idx < head_k_dim; ++k_idx) {
            float s_new = fmaf(s_k[k_idx], delta, S_h[k_idx * head_v_dim + v_idx]);
            S_h[k_idx * head_v_dim + v_idx] = s_new;
            o_val = fmaf(s_new, s_q[k_idx], o_val);
        }
        s_o[v_idx] = o_val;
    }
    __syncthreads();

    // 4. Qwen3_5RMSNormGated(o, z): rrms(o) * norm_w * SiLU(z) (weight directo SIN 1+!)
    float o_sq = (tid < head_v_dim) ? (s_o[tid] * s_o[tid]) : 0.0f;
    o_sq = warp_reduce_sum(o_sq);
    if (lane == 0) s_red[wid] = o_sq;
    __syncthreads();
    if (wid == 0) {
        float to = (lane < nwarps) ? s_red[lane] : 0.0f;
        to = warp_reduce_sum(to);
        if (lane == 0) s_red[0] = rsqrtf(to / static_cast<float>(head_v_dim) + eps);
    }
    __syncthreads();
    float o_rrms = s_red[0];

    if (tid < head_v_dim) {
        s_o[tid] = s_o[tid] * o_rrms * norm_w[tid] * silu_f32(z_ptr[tid]);
    }
    __syncthreads();

    // 5. Rotación Hadamard H_{had_out_block} online por cabeza (head_v_dim == had_out_block)
    if (had_out_block > 0 && had_out_block == head_v_dim) {
        fwht_smem_norm(s_o, head_v_dim, tid, bdim);
    }

    if (tid < head_v_dim) {
        out_rot[hv * head_v_dim + tid] = s_o[tid];
    }
}

} // namespace

void launch_gdn_fused(const float* d_qkvz, const float* d_ab,
                      const float* d_conv_w, const float* d_conv_b_or_null,
                      const float* d_A_log, const float* d_dt_bias, const float* d_norm_w,
                      float* d_conv_state, float* d_conv_out_scratch, float* d_recurrent_state,
                      float* d_out_rot, int num_k_heads, int num_v_heads,
                      int head_k_dim, int head_v_dim, int conv_kernel,
                      int had_out_block, float rms_norm_eps, cudaStream_t stream) {
    int conv_dim = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
    int threads_conv = 256;
    int blocks_conv = (conv_dim + threads_conv - 1) / threads_conv;
    k_gdn_conv1d_silu<<<blocks_conv, threads_conv, 0, stream>>>(
        d_qkvz, d_conv_w, d_conv_b_or_null, d_conv_state, d_conv_out_scratch, conv_dim, conv_kernel);

    int threads_delta = head_v_dim;
    if (threads_delta < 32) threads_delta = 32;
    size_t smem_bytes = static_cast<size_t>(2 * head_k_dim + head_v_dim + 8) * sizeof(float);
    const float* d_z = d_qkvz + conv_dim;
    k_gdn_delta_norm_had<<<num_v_heads, threads_delta, smem_bytes, stream>>>(
        d_conv_out_scratch, d_z, d_ab, d_A_log, d_dt_bias, d_norm_w,
        d_recurrent_state, d_out_rot, num_k_heads, num_v_heads,
        head_k_dim, head_v_dim, had_out_block, rms_norm_eps);
}

} // namespace codi::cuda_kernels

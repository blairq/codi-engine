// kernels/cuda/sk_gdn_fused.cu — Super-Kernel 2: Conv1d k=4 + Delta Split-V 128 bloques (1 pasada VRAM en smem) + RMSNormGated SiLU(z) + H_out
#include "common.cuh"

namespace codi::cuda_kernels {
namespace {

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

    for (int j = 0; j < km1 - 1; ++j) {
        st[j] = st[j + 1];
    }
    if (km1 > 0) st[km1 - 1] = x_new;

    conv_out[c] = silu_f32(acc);
}

// Split-V Delta Rule: grid = (num_v_heads, head_v_dim / 32) -> 128 bloques en Qwen3.5-4B (satura los 82 SMs!).
// blockDim.x = 32 (1 warp = 32 columnas v contiguas -> 128 bytes coalescidos por fila k).
// Mantiene el tile S[head_k_dim][32] (16 KB para Dk=128) en shared memory -> exactamente 1 lectura + 1 escritura VRAM!
__global__ void k_gdn_delta_splitv(const float* __restrict__ conv_out,
                                   const float* __restrict__ ab_all,
                                   const float* __restrict__ A_log,
                                   const float* __restrict__ dt_bias,
                                   float* __restrict__ S_all,
                                   float* __restrict__ out_raw,
                                   int num_k_heads, int num_v_heads,
                                   int head_k_dim, int head_v_dim) {
    extern __shared__ float smem[];
    // smem: s_q[head_k_dim], s_k[head_k_dim], s_S[head_k_dim * 32]
    float* s_q = smem;
    float* s_k = s_q + head_k_dim;
    float* s_S = s_k + head_k_dim;

    int hv = blockIdx.x;
    int v_tile = blockIdx.y;
    int lane = threadIdx.x; // 0..31
    int v_idx = v_tile * 32 + lane;
    int rep = num_v_heads / num_k_heads;
    int hk = hv / rep;

    int key_dim = num_k_heads * head_k_dim;
    const float* q_ptr = conv_out + hk * head_k_dim;
    const float* k_ptr = conv_out + key_dim + hk * head_k_dim;
    const float* v_ptr = conv_out + 2 * key_dim + hv * head_v_dim;

    // 1. L2-norm de q (con escala 1/sqrt(Dk)) y k en warp (32 hilos)
    float q_sq = 0.0f;
    float k_sq = 0.0f;
    for (int i = lane; i < head_k_dim; i += 32) {
        float qv = q_ptr[i];
        float kv = k_ptr[i];
        s_q[i] = qv;
        s_k[i] = kv;
        q_sq = fmaf(qv, qv, q_sq);
        k_sq = fmaf(kv, kv, k_sq);
    }
    q_sq = warp_reduce_sum(q_sq);
    k_sq = warp_reduce_sum(k_sq);
    float q_scale = rsqrtf(q_sq + 1e-6f) * rsqrtf(static_cast<float>(head_k_dim));
    float k_scale = rsqrtf(k_sq + 1e-6f);
    for (int i = lane; i < head_k_dim; i += 32) {
        s_q[i] *= q_scale;
        s_k[i] *= k_scale;
    }
    __syncwarp();

    float b_val = ab_all[hv];
    float a_val = ab_all[num_v_heads + hv];
    float beta = sigmoid_f32(b_val);
    float g = -expf(A_log[hv]) * softplus_f32(a_val + dt_bias[hv]);
    float decay = expf(g);

    float* S_h = S_all + static_cast<size_t>(hv) * head_k_dim * head_v_dim;
    // 2. Pasada 1: leer S desde VRAM -> decay -> guardar en smem y acumular kv_mem
    float kv_mem = 0.0f;
    for (int k_idx = 0; k_idx < head_k_dim; ++k_idx) {
        float s_val = __ldcs(S_h + k_idx * head_v_dim + v_idx) * decay;
        s_S[k_idx * 32 + lane] = s_val;
        kv_mem = fmaf(s_val, s_k[k_idx], kv_mem);
    }

    float delta = (v_ptr[v_idx] - kv_mem) * beta;

    // 3. Pasada 2: leer desde smem (0 tráfico VRAM), actualizar S_new, escribir 1 vez a VRAM y acumular o_val
    float o_val = 0.0f;
    for (int k_idx = 0; k_idx < head_k_dim; ++k_idx) {
        float s_new = fmaf(s_k[k_idx], delta, s_S[k_idx * 32 + lane]);
        __stcs(S_h + k_idx * head_v_dim + v_idx, s_new);
        o_val = fmaf(s_new, s_q[k_idx], o_val);
    }

    out_raw[hv * head_v_dim + v_idx] = o_val;
}

// Qwen3_5RMSNormGated(o, z): rrms(o) * norm_w * SiLU(z) (weight directo SIN 1+!) + H_out (+ __half2 opcional)
__global__ void k_gdn_norm_gate_had(float* __restrict__ out_buf,
                                    const float* __restrict__ z_all,
                                    const float* __restrict__ norm_w,
                                    __half2* __restrict__ out_h2,
                                    int head_v_dim, int had_out_block, float eps) {
    extern __shared__ float smem[];
    float* s_o = smem;
    float* s_red = smem + head_v_dim;

    int hv = blockIdx.x;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = bdim >> 5;

    float v = out_buf[hv * head_v_dim + tid];
    s_o[tid] = v;
    float o_sq = warp_reduce_sum(v * v);
    if (lane == 0) s_red[wid] = o_sq;
    __syncthreads();
    if (wid == 0) {
        float to = (lane < nwarps) ? s_red[lane] : 0.0f;
        to = warp_reduce_sum(to);
        if (lane == 0) s_red[0] = rsqrtf(to / static_cast<float>(head_v_dim) + eps);
    }
    __syncthreads();

    float z = z_all[hv * head_v_dim + tid];
    s_o[tid] = s_o[tid] * s_red[0] * norm_w[tid] * silu_f32(z);
    __syncthreads();

    if (had_out_block > 0 && had_out_block == head_v_dim) {
        fwht_smem_norm(s_o, head_v_dim, tid, bdim);
    }
    out_buf[hv * head_v_dim + tid] = s_o[tid];
    if (out_h2 != nullptr && tid < (head_v_dim >> 1)) {
        out_h2[hv * (head_v_dim >> 1) + tid] = __floats2half2_rn(s_o[tid * 2], s_o[tid * 2 + 1]);
    }
}

// ---------------------------------------------------------------------------
// Variantes batcheadas para Prefill (M <= kPrefillTile): 1 lectura + 1 escritura de S y conv_state!
// ---------------------------------------------------------------------------

__global__ void k_gdn_conv1d_silu_batch(const float* __restrict__ qkvz_batch,
                                        const float* __restrict__ conv_w,
                                        const float* __restrict__ conv_b,
                                        float* __restrict__ conv_state,
                                        float* __restrict__ conv_out_batch,
                                        int conv_dim, int qkvz_stride, int conv_k, int M) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    int km1 = conv_k - 1; // típico 3 (conv_k = 4)
    float* st_ptr = conv_state + static_cast<size_t>(c) * km1;
    const float* cw = conv_w + static_cast<size_t>(c) * conv_k;
    float b = (conv_b != nullptr) ? conv_b[c] : 0.0f;

    float st0 = (km1 > 0) ? st_ptr[0] : 0.0f;
    float st1 = (km1 > 1) ? st_ptr[1] : 0.0f;
    float st2 = (km1 > 2) ? st_ptr[2] : 0.0f;
    float w0 = (conv_k > 0) ? cw[0] : 0.0f;
    float w1 = (conv_k > 1) ? cw[1] : 0.0f;
    float w2 = (conv_k > 2) ? cw[2] : 0.0f;
    float w3 = (conv_k > 3) ? cw[3] : 0.0f;

    for (int t = 0; t < M; ++t) {
        float x_new = qkvz_batch[static_cast<size_t>(t) * qkvz_stride + c];
        float acc = b;
        if (conv_k == 4) {
            acc = fmaf(st0, w0, acc);
            acc = fmaf(st1, w1, acc);
            acc = fmaf(st2, w2, acc);
            acc = fmaf(x_new, w3, acc);
            st0 = st1;
            st1 = st2;
            st2 = x_new;
        } else {
            // Fallback genérico para otros conv_k
            for (int j = 0; j < km1; ++j) acc = fmaf(st_ptr[j], cw[j], acc);
            acc = fmaf(x_new, cw[km1], acc);
            for (int j = 0; j < km1 - 1; ++j) st_ptr[j] = st_ptr[j + 1];
            if (km1 > 0) st_ptr[km1 - 1] = x_new;
        }
        conv_out_batch[static_cast<size_t>(t) * conv_dim + c] = silu_f32(acc);
    }

    if (conv_k == 4) {
        st_ptr[0] = st0;
        st_ptr[1] = st1;
        st_ptr[2] = st2;
    }
}

__global__ void k_gdn_delta_splitv_batch(const float* __restrict__ conv_out_batch,
                                         const float* __restrict__ ab_batch,
                                         const float* __restrict__ A_log,
                                         const float* __restrict__ dt_bias,
                                         float* __restrict__ S_all,
                                         float* __restrict__ out_raw_batch,
                                         int num_k_heads, int num_v_heads,
                                         int head_k_dim, int head_v_dim, int M) {
    extern __shared__ float smem[];
    float* s_q = smem;
    float* s_k = s_q + head_k_dim;
    float* s_S = s_k + head_k_dim;

    int hv = blockIdx.x;
    int v_tile = blockIdx.y;
    int lane = threadIdx.x; // 0..31
    int v_idx = v_tile * 32 + lane;
    int rep = num_v_heads / num_k_heads;
    int hk = hv / rep;

    int key_dim = num_k_heads * head_k_dim;
    int v_dim = num_v_heads * head_v_dim;
    int conv_dim = 2 * key_dim + v_dim;
    int ab_stride = 2 * num_v_heads;

    float a_log_hv = A_log[hv];
    float neg_exp_A = -expf(a_log_hv);
    float dt_b = dt_bias[hv];
    float inv_sqrt_dk = rsqrtf(static_cast<float>(head_k_dim));

    // 1. Cargar S_h una SOLA vez desde VRAM a smem
    float* S_h = S_all + static_cast<size_t>(hv) * head_k_dim * head_v_dim;
    for (int k_idx = 0; k_idx < head_k_dim; ++k_idx) {
        s_S[k_idx * 32 + lane] = __ldcs(S_h + k_idx * head_v_dim + v_idx);
    }

    // 2. Iterar los M tokens 100% en shared memory (0 tráfico VRAM de S!)
    for (int t = 0; t < M; ++t) {
        const float* conv_t = conv_out_batch + static_cast<size_t>(t) * conv_dim;
        const float* q_ptr = conv_t + hk * head_k_dim;
        const float* k_ptr = conv_t + key_dim + hk * head_k_dim;
        const float* v_ptr = conv_t + 2 * key_dim + hv * head_v_dim;

        float q_sq = 0.0f;
        float k_sq = 0.0f;
        for (int i = lane; i < head_k_dim; i += 32) {
            float qv = q_ptr[i];
            float kv = k_ptr[i];
            s_q[i] = qv;
            s_k[i] = kv;
            q_sq = fmaf(qv, qv, q_sq);
            k_sq = fmaf(kv, kv, k_sq);
        }
        q_sq = warp_reduce_sum(q_sq);
        k_sq = warp_reduce_sum(k_sq);
        float q_scale = rsqrtf(q_sq + 1e-6f) * inv_sqrt_dk;
        float k_scale = rsqrtf(k_sq + 1e-6f);
        for (int i = lane; i < head_k_dim; i += 32) {
            s_q[i] *= q_scale;
            s_k[i] *= k_scale;
        }
        __syncwarp();

        const float* ab_t = ab_batch + static_cast<size_t>(t) * ab_stride;
        float beta = sigmoid_f32(ab_t[hv]);
        float decay = expf(neg_exp_A * softplus_f32(ab_t[num_v_heads + hv] + dt_b));

        float kv_mem = 0.0f;
        for (int k_idx = 0; k_idx < head_k_dim; ++k_idx) {
            float s_val = s_S[k_idx * 32 + lane] * decay;
            s_S[k_idx * 32 + lane] = s_val;
            kv_mem = fmaf(s_val, s_k[k_idx], kv_mem);
        }

        float delta = (v_ptr[v_idx] - kv_mem) * beta;

        float o_val = 0.0f;
        for (int k_idx = 0; k_idx < head_k_dim; ++k_idx) {
            float s_new = fmaf(s_k[k_idx], delta, s_S[k_idx * 32 + lane]);
            s_S[k_idx * 32 + lane] = s_new;
            o_val = fmaf(s_new, s_q[k_idx], o_val);
        }

        out_raw_batch[static_cast<size_t>(t) * v_dim + hv * head_v_dim + v_idx] = o_val;
    }

    // 3. Escribir S_h una SOLA vez de vuelta a VRAM
    for (int k_idx = 0; k_idx < head_k_dim; ++k_idx) {
        __stcs(S_h + k_idx * head_v_dim + v_idx, s_S[k_idx * 32 + lane]);
    }
}

__global__ void k_gdn_norm_gate_had_batch(float* __restrict__ out_buf_batch,
                                          const float* __restrict__ qkvz_batch,
                                          const float* __restrict__ norm_w,
                                          int num_v_heads, int head_v_dim,
                                          int conv_dim, int qkvz_stride,
                                          int had_out_block, float eps) {
    extern __shared__ float smem[];
    float* s_o = smem;
    float* s_red = smem + head_v_dim;

    int hv = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = bdim >> 5;

    size_t out_off = static_cast<size_t>(t) * (num_v_heads * head_v_dim) + hv * head_v_dim;
    float v = out_buf_batch[out_off + tid];
    s_o[tid] = v;
    float o_sq = warp_reduce_sum(v * v);
    if (lane == 0) s_red[wid] = o_sq;
    __syncthreads();
    if (wid == 0) {
        float to = (lane < nwarps) ? s_red[lane] : 0.0f;
        to = warp_reduce_sum(to);
        if (lane == 0) s_red[0] = rsqrtf(to / static_cast<float>(head_v_dim) + eps);
    }
    __syncthreads();

    float z = qkvz_batch[static_cast<size_t>(t) * qkvz_stride + conv_dim + hv * head_v_dim + tid];
    s_o[tid] = s_o[tid] * s_red[0] * norm_w[tid] * silu_f32(z);
    __syncthreads();

    if (had_out_block > 0 && had_out_block == head_v_dim) {
        fwht_smem_norm(s_o, head_v_dim, tid, bdim);
    }
    out_buf_batch[out_off + tid] = s_o[tid];
}

// ---------------------------------------------------------------------------
// Variantes Multi-Slot (1 launch para B slots independientes en paralelo!)
// ---------------------------------------------------------------------------

__global__ void k_gdn_conv1d_silu_multislot(const float* __restrict__ qkvz_batch,
                                            const float* __restrict__ conv_w,
                                            const float* __restrict__ conv_b,
                                            float* __restrict__ conv_state_slots,
                                            size_t conv_state_slot_stride,
                                            float* __restrict__ conv_out_batch,
                                            const uint32_t* __restrict__ d_slot_ids,
                                            int conv_dim, int qkvz_stride, int conv_k) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    int b = blockIdx.y;
    uint32_t sid = d_slot_ids[b];

    int km1 = conv_k - 1;
    float* st = conv_state_slots + static_cast<size_t>(sid) * conv_state_slot_stride + static_cast<size_t>(c) * km1;
    const float* cw = conv_w + static_cast<size_t>(c) * conv_k;

    float x_new = qkvz_batch[static_cast<size_t>(b) * qkvz_stride + c];
    float acc = (conv_b != nullptr) ? conv_b[c] : 0.0f;
    for (int j = 0; j < km1; ++j) {
        acc = fmaf(st[j], cw[j], acc);
    }
    acc = fmaf(x_new, cw[km1], acc);

    for (int j = 0; j < km1 - 1; ++j) {
        st[j] = st[j + 1];
    }
    if (km1 > 0) st[km1 - 1] = x_new;

    conv_out_batch[static_cast<size_t>(b) * conv_dim + c] = silu_f32(acc);
}

__global__ void k_gdn_delta_splitv_multislot(const float* __restrict__ conv_out_batch,
                                             const float* __restrict__ ab_batch,
                                             const float* __restrict__ A_log,
                                             const float* __restrict__ dt_bias,
                                             float* __restrict__ S_slots,
                                             size_t recurrent_state_slot_stride,
                                             float* __restrict__ out_raw_batch,
                                             const uint32_t* __restrict__ d_slot_ids,
                                             int num_k_heads, int num_v_heads,
                                             int head_k_dim, int head_v_dim) {
    extern __shared__ float smem[];
    float* s_q = smem;
    float* s_k = s_q + head_k_dim;
    float* s_S = s_k + head_k_dim;

    int hv = blockIdx.x;
    int v_tile = blockIdx.y;
    int b = blockIdx.z;
    int lane = threadIdx.x; // 0..31
    int v_idx = v_tile * 32 + lane;
    int rep = num_v_heads / num_k_heads;
    int hk = hv / rep;
    uint32_t sid = d_slot_ids[b];

    int key_dim = num_k_heads * head_k_dim;
    int v_dim = num_v_heads * head_v_dim;
    int conv_dim = 2 * key_dim + v_dim;

    const float* conv_out = conv_out_batch + static_cast<size_t>(b) * conv_dim;
    const float* ab_all = ab_batch + static_cast<size_t>(b) * (2 * num_v_heads);
    const float* q_ptr = conv_out + hk * head_k_dim;
    const float* k_ptr = conv_out + key_dim + hk * head_k_dim;
    const float* v_ptr = conv_out + 2 * key_dim + hv * head_v_dim;

    float q_sq = 0.0f;
    float k_sq = 0.0f;
    for (int i = lane; i < head_k_dim; i += 32) {
        float qv = q_ptr[i];
        float kv = k_ptr[i];
        s_q[i] = qv;
        s_k[i] = kv;
        q_sq = fmaf(qv, qv, q_sq);
        k_sq = fmaf(kv, kv, k_sq);
    }
    q_sq = warp_reduce_sum(q_sq);
    k_sq = warp_reduce_sum(k_sq);
    float q_scale = rsqrtf(q_sq + 1e-6f) * rsqrtf(static_cast<float>(head_k_dim));
    float k_scale = rsqrtf(k_sq + 1e-6f);
    for (int i = lane; i < head_k_dim; i += 32) {
        s_q[i] *= q_scale;
        s_k[i] *= k_scale;
    }
    __syncwarp();

    float b_val = ab_all[hv];
    float a_val = ab_all[num_v_heads + hv];
    float beta = sigmoid_f32(b_val);
    float g = -expf(A_log[hv]) * softplus_f32(a_val + dt_bias[hv]);
    float decay = expf(g);

    float* S_h = S_slots + static_cast<size_t>(sid) * recurrent_state_slot_stride +
                 static_cast<size_t>(hv) * head_k_dim * head_v_dim;
    float kv_mem = 0.0f;
    for (int k_idx = 0; k_idx < head_k_dim; ++k_idx) {
        float s_val = __ldcs(S_h + k_idx * head_v_dim + v_idx) * decay;
        s_S[k_idx * 32 + lane] = s_val;
        kv_mem = fmaf(s_val, s_k[k_idx], kv_mem);
    }

    float delta = (v_ptr[v_idx] - kv_mem) * beta;

    float o_val = 0.0f;
    for (int k_idx = 0; k_idx < head_k_dim; ++k_idx) {
        float s_new = fmaf(s_k[k_idx], delta, s_S[k_idx * 32 + lane]);
        __stcs(S_h + k_idx * head_v_dim + v_idx, s_new);
        o_val = fmaf(s_new, s_q[k_idx], o_val);
    }

    out_raw_batch[static_cast<size_t>(b) * v_dim + hv * head_v_dim + v_idx] = o_val;
}

// ---------------------------------------------------------------------------
// 8-Warp Zero-s_S-Smem GDN Delta Kernel para head_k_dim == 128 (8x más warps, s_reg[16] -> ~50 regs, 2 KB smem!)
// ---------------------------------------------------------------------------

__global__ void k_gdn_delta_splitv_k128(const float* __restrict__ conv_out,
                                        const float* __restrict__ ab_all,
                                        const float* __restrict__ A_log,
                                        const float* __restrict__ dt_bias,
                                        float* __restrict__ S_all,
                                        float* __restrict__ out_raw,
                                        int num_k_heads, int num_v_heads,
                                        int head_v_dim) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_part[8][32];
    __shared__ float s_rq[4];
    __shared__ float s_rk[4];

    int hv = blockIdx.x;
    int v_tile = blockIdx.y;
    int tid = threadIdx.x;  // 0..255 (8 warps)
    int wid = tid >> 5;     // 0..7
    int lane = tid & 31;    // 0..31
    int v_idx = v_tile * 32 + lane;
    int rep = num_v_heads / num_k_heads;
    int hk = hv / rep;

    int key_dim = num_k_heads * 128;
    const float* q_ptr = conv_out + hk * 128;
    const float* k_ptr = conv_out + key_dim + hk * 128;
    const float* v_ptr = conv_out + 2 * key_dim + hv * head_v_dim;

    float qv = 0.0f;
    float kv = 0.0f;
    if (wid < 4) {
        qv = q_ptr[tid];
        kv = k_ptr[tid];
        float q_sq = warp_reduce_sum(qv * qv);
        float k_sq = warp_reduce_sum(kv * kv);
        if (lane == 0) {
            s_rq[wid] = q_sq;
            s_rk[wid] = k_sq;
        }
    }
    __syncthreads();

    if (wid < 4) {
        float tot_q = s_rq[0] + s_rq[1] + s_rq[2] + s_rq[3];
        float tot_k = s_rk[0] + s_rk[1] + s_rk[2] + s_rk[3];
        s_q[tid] = qv * rsqrtf(tot_q + 1e-6f) * rsqrtf(128.0f);
        s_k[tid] = kv * rsqrtf(tot_k + 1e-6f);
    }
    __syncthreads();

    float b_val = ab_all[hv];
    float a_val = ab_all[num_v_heads + hv];
    float beta = sigmoid_f32(b_val);
    float g = -expf(A_log[hv]) * softplus_f32(a_val + dt_bias[hv]);
    float decay = expf(g);

    float* S_h = S_all + static_cast<size_t>(hv) * 128 * head_v_dim;
    int k_base = wid * 16;
    float s_reg[16];
    float kv_w = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int k_idx = k_base + j;
        float sv = __ldcs(S_h + k_idx * head_v_dim + v_idx) * decay;
        s_reg[j] = sv;
        kv_w = fmaf(sv, s_k[k_idx], kv_w);
    }
    s_part[wid][lane] = kv_w;
    __syncthreads();

    float kv_mem = (s_part[0][lane] + s_part[1][lane]) + (s_part[2][lane] + s_part[3][lane]) +
                   (s_part[4][lane] + s_part[5][lane]) + (s_part[6][lane] + s_part[7][lane]);
    float delta = (v_ptr[v_idx] - kv_mem) * beta;

    float o_w = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int k_idx = k_base + j;
        float s_new = fmaf(s_k[k_idx], delta, s_reg[j]);
        __stcs(S_h + k_idx * head_v_dim + v_idx, s_new);
        o_w = fmaf(s_new, s_q[k_idx], o_w);
    }
    s_part[wid][lane] = o_w;
    __syncthreads();

    if (wid == 0) {
        out_raw[hv * head_v_dim + v_idx] =
            (s_part[0][lane] + s_part[1][lane]) + (s_part[2][lane] + s_part[3][lane]) +
            (s_part[4][lane] + s_part[5][lane]) + (s_part[6][lane] + s_part[7][lane]);
    }
}

__global__ void k_gdn_delta_splitv_k128_multislot(const float* __restrict__ conv_out_batch,
                                                  const float* __restrict__ ab_batch,
                                                  const float* __restrict__ A_log,
                                                  const float* __restrict__ dt_bias,
                                                  float* __restrict__ S_slots,
                                                  size_t recurrent_state_slot_stride,
                                                  float* __restrict__ out_raw_batch,
                                                  const uint32_t* __restrict__ d_slot_ids,
                                                  int num_k_heads, int num_v_heads,
                                                  int head_v_dim) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_part[8][32];
    __shared__ float s_rq[4];
    __shared__ float s_rk[4];

    int hv = blockIdx.x;
    int v_tile = blockIdx.y;
    int b = blockIdx.z;
    int tid = threadIdx.x;  // 0..255 (8 warps)
    int wid = tid >> 5;
    int lane = tid & 31;
    int v_idx = v_tile * 32 + lane;
    int rep = num_v_heads / num_k_heads;
    int hk = hv / rep;
    uint32_t sid = d_slot_ids[b];

    int key_dim = num_k_heads * 128;
    int v_dim = num_v_heads * head_v_dim;
    int conv_dim = 2 * key_dim + v_dim;

    const float* conv_out = conv_out_batch + static_cast<size_t>(b) * conv_dim;
    const float* ab_all = ab_batch + static_cast<size_t>(b) * (2 * num_v_heads);
    const float* q_ptr = conv_out + hk * 128;
    const float* k_ptr = conv_out + key_dim + hk * 128;
    const float* v_ptr = conv_out + 2 * key_dim + hv * head_v_dim;

    float qv = 0.0f;
    float kv = 0.0f;
    if (wid < 4) {
        qv = q_ptr[tid];
        kv = k_ptr[tid];
        float q_sq = warp_reduce_sum(qv * qv);
        float k_sq = warp_reduce_sum(kv * kv);
        if (lane == 0) {
            s_rq[wid] = q_sq;
            s_rk[wid] = k_sq;
        }
    }
    __syncthreads();

    if (wid < 4) {
        float tot_q = s_rq[0] + s_rq[1] + s_rq[2] + s_rq[3];
        float tot_k = s_rk[0] + s_rk[1] + s_rk[2] + s_rk[3];
        s_q[tid] = qv * rsqrtf(tot_q + 1e-6f) * rsqrtf(128.0f);
        s_k[tid] = kv * rsqrtf(tot_k + 1e-6f);
    }
    __syncthreads();

    float b_val = ab_all[hv];
    float a_val = ab_all[num_v_heads + hv];
    float beta = sigmoid_f32(b_val);
    float g = -expf(A_log[hv]) * softplus_f32(a_val + dt_bias[hv]);
    float decay = expf(g);

    float* S_h = S_slots + static_cast<size_t>(sid) * recurrent_state_slot_stride +
                 static_cast<size_t>(hv) * 128 * head_v_dim;
    int k_base = wid * 16;
    float s_reg[16];
    float kv_w = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int k_idx = k_base + j;
        float sv = __ldcs(S_h + k_idx * head_v_dim + v_idx) * decay;
        s_reg[j] = sv;
        kv_w = fmaf(sv, s_k[k_idx], kv_w);
    }
    s_part[wid][lane] = kv_w;
    __syncthreads();

    float kv_mem = (s_part[0][lane] + s_part[1][lane]) + (s_part[2][lane] + s_part[3][lane]) +
                   (s_part[4][lane] + s_part[5][lane]) + (s_part[6][lane] + s_part[7][lane]);
    float delta = (v_ptr[v_idx] - kv_mem) * beta;

    float o_w = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int k_idx = k_base + j;
        float s_new = fmaf(s_k[k_idx], delta, s_reg[j]);
        __stcs(S_h + k_idx * head_v_dim + v_idx, s_new);
        o_w = fmaf(s_new, s_q[k_idx], o_w);
    }
    s_part[wid][lane] = o_w;
    __syncthreads();

    if (wid == 0) {
        out_raw_batch[static_cast<size_t>(b) * v_dim + hv * head_v_dim + v_idx] =
            (s_part[0][lane] + s_part[1][lane]) + (s_part[2][lane] + s_part[3][lane]) +
            (s_part[4][lane] + s_part[5][lane]) + (s_part[6][lane] + s_part[7][lane]);
    }
}

} // namespace

void launch_gdn_fused(const float* d_qkvz, const float* d_ab,
                      const float* d_conv_w, const float* d_conv_b_or_null,
                      const float* d_A_log, const float* d_dt_bias, const float* d_norm_w,
                      float* d_conv_state, float* d_conv_out_scratch, float* d_recurrent_state,
                      float* d_out_rot, int num_k_heads, int num_v_heads,
                      int head_k_dim, int head_v_dim, int conv_kernel,
                      int had_out_block, float rms_norm_eps, cudaStream_t stream,
                      __half2* d_out_rot_h2_or_null) {
    int conv_dim = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
    int threads_conv = 256;
    int blocks_conv = (conv_dim + threads_conv - 1) / threads_conv;
    k_gdn_conv1d_silu<<<blocks_conv, threads_conv, 0, stream>>>(
        d_qkvz, d_conv_w, d_conv_b_or_null, d_conv_state, d_conv_out_scratch, conv_dim, conv_kernel);

    int split_v = head_v_dim / 32;
    dim3 grid_delta(num_v_heads, split_v);
    if (head_k_dim == 128 && (head_v_dim & 31) == 0) {
        k_gdn_delta_splitv_k128<<<grid_delta, 256, 0, stream>>>(
            d_conv_out_scratch, d_ab, d_A_log, d_dt_bias, d_recurrent_state, d_out_rot,
            num_k_heads, num_v_heads, head_v_dim);
    } else {
        size_t smem_delta = static_cast<size_t>(2 * head_k_dim + head_k_dim * 32) * sizeof(float);
        k_gdn_delta_splitv<<<grid_delta, 32, smem_delta, stream>>>(
            d_conv_out_scratch, d_ab, d_A_log, d_dt_bias, d_recurrent_state, d_out_rot,
            num_k_heads, num_v_heads, head_k_dim, head_v_dim);
    }

    const float* d_z = d_qkvz + conv_dim;
    size_t smem_norm = static_cast<size_t>(head_v_dim + 8) * sizeof(float);
    k_gdn_norm_gate_had<<<num_v_heads, head_v_dim, smem_norm, stream>>>(
        d_out_rot, d_z, d_norm_w, d_out_rot_h2_or_null, head_v_dim, had_out_block, rms_norm_eps);
}

void launch_gdn_fused_batch(const float* d_qkvz_batch, const float* d_ab_batch,
                            const float* d_conv_w, const float* d_conv_b_or_null,
                            const float* d_A_log, const float* d_dt_bias, const float* d_norm_w,
                            float* d_conv_state, float* d_conv_out_scratch_batch, float* d_recurrent_state,
                            float* d_out_rot_batch, int num_k_heads, int num_v_heads,
                            int head_k_dim, int head_v_dim, int conv_kernel,
                            int had_out_block, int batch_m, float rms_norm_eps, cudaStream_t stream) {
    int v_dim = num_v_heads * head_v_dim;
    int conv_dim = 2 * num_k_heads * head_k_dim + v_dim;
    int qkvz_stride = conv_dim + v_dim;
    int threads_conv = 256;
    int blocks_conv = (conv_dim + threads_conv - 1) / threads_conv;
    k_gdn_conv1d_silu_batch<<<blocks_conv, threads_conv, 0, stream>>>(
        d_qkvz_batch, d_conv_w, d_conv_b_or_null, d_conv_state, d_conv_out_scratch_batch,
        conv_dim, qkvz_stride, conv_kernel, batch_m);

    int split_v = head_v_dim / 32;
    dim3 grid_delta(num_v_heads, split_v);
    size_t smem_delta = static_cast<size_t>(2 * head_k_dim + head_k_dim * 32) * sizeof(float);
    k_gdn_delta_splitv_batch<<<grid_delta, 32, smem_delta, stream>>>(
        d_conv_out_scratch_batch, d_ab_batch, d_A_log, d_dt_bias, d_recurrent_state, d_out_rot_batch,
        num_k_heads, num_v_heads, head_k_dim, head_v_dim, batch_m);

    dim3 grid_norm(num_v_heads, batch_m);
    size_t smem_norm = static_cast<size_t>(head_v_dim + 8) * sizeof(float);
    k_gdn_norm_gate_had_batch<<<grid_norm, head_v_dim, smem_norm, stream>>>(
        d_out_rot_batch, d_qkvz_batch, d_norm_w, num_v_heads, head_v_dim,
        conv_dim, qkvz_stride, had_out_block, rms_norm_eps);
}

void launch_gdn_fused_multislot(const float* d_qkvz_batch, const float* d_ab_batch,
                                const float* d_conv_w, const float* d_conv_b_or_null,
                                const float* d_A_log, const float* d_dt_bias, const float* d_norm_w,
                                float* d_conv_state_slots, size_t conv_state_slot_stride,
                                float* d_conv_out_scratch_batch,
                                float* d_recurrent_state_slots, size_t recurrent_state_slot_stride,
                                float* d_out_rot_batch, const uint32_t* d_slot_ids,
                                int num_k_heads, int num_v_heads,
                                int head_k_dim, int head_v_dim, int conv_kernel,
                                int had_out_block, int batch_b, float rms_norm_eps, cudaStream_t stream) {
    int v_dim = num_v_heads * head_v_dim;
    int conv_dim = 2 * num_k_heads * head_k_dim + v_dim;
    int qkvz_stride = conv_dim + v_dim;
    int threads_conv = 256;
    dim3 grid_conv((conv_dim + threads_conv - 1) / threads_conv, batch_b);
    k_gdn_conv1d_silu_multislot<<<grid_conv, threads_conv, 0, stream>>>(
        d_qkvz_batch, d_conv_w, d_conv_b_or_null, d_conv_state_slots, conv_state_slot_stride,
        d_conv_out_scratch_batch, d_slot_ids, conv_dim, qkvz_stride, conv_kernel);

    int split_v = head_v_dim / 32;
    dim3 grid_delta(num_v_heads, split_v, batch_b);
    if (head_k_dim == 128 && (head_v_dim & 31) == 0) {
        k_gdn_delta_splitv_k128_multislot<<<grid_delta, 256, 0, stream>>>(
            d_conv_out_scratch_batch, d_ab_batch, d_A_log, d_dt_bias,
            d_recurrent_state_slots, recurrent_state_slot_stride,
            d_out_rot_batch, d_slot_ids, num_k_heads, num_v_heads, head_v_dim);
    } else {
        size_t smem_delta = static_cast<size_t>(2 * head_k_dim + head_k_dim * 32) * sizeof(float);
        k_gdn_delta_splitv_multislot<<<grid_delta, 32, smem_delta, stream>>>(
            d_conv_out_scratch_batch, d_ab_batch, d_A_log, d_dt_bias,
            d_recurrent_state_slots, recurrent_state_slot_stride,
            d_out_rot_batch, d_slot_ids, num_k_heads, num_v_heads, head_k_dim, head_v_dim);
    }

    dim3 grid_norm(num_v_heads, batch_b);
    size_t smem_norm = static_cast<size_t>(head_v_dim + 8) * sizeof(float);
    k_gdn_norm_gate_had_batch<<<grid_norm, head_v_dim, smem_norm, stream>>>(
        d_out_rot_batch, d_qkvz_batch, d_norm_w, num_v_heads, head_v_dim,
        conv_dim, qkvz_stride, had_out_block, rms_norm_eps);
}

} // namespace codi::cuda_kernels

// kernels/cuda/sk_qsa_prep_write.cu — Super-Kernel 3: q/k norm + mRoPE parcial + H_D + escritura KV INT8/FP32
#include "common.cuh"

namespace codi::cuda_kernels {
namespace {

// grid = num_q_heads + num_kv_heads + num_kv_heads
//   [0 .. Hq-1]:            Q (y copia Gate si attn_output_gate)
//   [Hq .. Hq+Hkv-1]:       K -> norm + mRoPE + H_D + escritura k_cache[pos]
//   [Hq+Hkv .. Hq+2*Hkv-1]: V -> H_D + escritura v_cache[pos]
// blockDim.x = head_dim (64..256)
__global__ void k_qsa_prep_write(const float* __restrict__ qkvg,
                                 const float* __restrict__ q_norm_w,
                                 const float* __restrict__ k_norm_w,
                                 const int32_t* __restrict__ d_cur_pos,
                                 const int32_t* __restrict__ d_prefix_len,
                                 float* __restrict__ q_work,
                                 float* __restrict__ gate_out,
                                 void* __restrict__ k_cache,
                                 __half* __restrict__ k_scales,
                                 void* __restrict__ v_cache,
                                 __half* __restrict__ v_scales,
                                 int num_q_heads, int num_kv_heads, int head_dim,
                                 bool attn_output_gate, int rotary_dim,
                                 float rope_theta, float eps, bool kv_int8) {
    extern __shared__ float smem[];
    // smem[0..head_dim-1] = vector cabeza, smem[head_dim..head_dim+7] = scratch reducción
    float* s_vec = smem;
    float* s_red = smem + head_dim;

    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = bdim >> 5;

    int q_proj_out = (attn_output_gate ? 2 : 1) * num_q_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;
    int pos = *d_cur_pos;

    bool is_q = (bid < num_q_heads);
    bool is_k = (!is_q && bid < num_q_heads + num_kv_heads);
    int h = is_q ? bid : (is_k ? (bid - num_q_heads) : (bid - num_q_heads - num_kv_heads));

    // 1. Cargar vector en smem
    if (is_q) {
        if (attn_output_gate) {
            const float* base = qkvg + h * (2 * head_dim);
            s_vec[tid] = base[tid];
            if (gate_out != nullptr) {
                gate_out[h * head_dim + tid] = base[head_dim + tid];
            }
        } else {
            s_vec[tid] = qkvg[h * head_dim + tid];
        }
    } else if (is_k) {
        s_vec[tid] = qkvg[q_proj_out + h * head_dim + tid];
    } else {
        s_vec[tid] = qkvg[q_proj_out + kv_dim + h * head_dim + tid];
    }
    __syncthreads();

    // 2. Para Q y K: RMSNorm (escala efectiva ya con 1+w) + mRoPE parcial (NeoX rotate_half)
    if (is_q || is_k) {
        float sq = s_vec[tid] * s_vec[tid];
        sq = warp_reduce_sum(sq);
        if (lane == 0) s_red[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < nwarps) ? s_red[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
        }
        __syncthreads();
        const float* nw = is_q ? q_norm_w : k_norm_w;
        s_vec[tid] = s_vec[tid] * s_red[0] * nw[tid];
        __syncthreads();

        int half = rotary_dim >> 1;
        if (tid < half) {
            float inv_freq = powf(rope_theta, -static_cast<float>(2 * tid) / static_cast<float>(rotary_dim));
            float ang = static_cast<float>(pos) * inv_freq;
            float c, s;
            sincosf(ang, &s, &c);
            float x1 = s_vec[tid];
            float x2 = s_vec[tid + half];
            s_vec[tid] = x1 * c - x2 * s;
            s_vec[tid + half] = x2 * c + x1 * s;
        }
        __syncthreads();
    }

    // 3. Si kv_int8: rotar Q, K y V con H_{head_dim} en smem
    if (kv_int8) {
        fwht_smem_norm(s_vec, head_dim, tid, bdim);
    }

    // 4. Escribir resultado
    if (is_q) {
        q_work[h * head_dim + tid] = s_vec[tid];
        return;
    }

    int wpos = pos - (*d_prefix_len);
    size_t cache_idx = (static_cast<size_t>(wpos) * num_kv_heads + h) * head_dim + tid;
    size_t scale_idx = static_cast<size_t>(wpos) * num_kv_heads + h;

    if (kv_int8) {
        float av = fabsf(s_vec[tid]);
        av = warp_reduce_max(av);
        if (lane == 0) s_red[wid] = av;
        __syncthreads();
        if (wid == 0) {
            float mx = (lane < nwarps) ? s_red[lane] : 0.0f;
            mx = warp_reduce_max(mx);
            if (lane == 0) {
                float raw_sc = fmaxf(mx / 127.0f, 6.103515625e-5f); // 2^-14
                __half h_sc = __float2half(raw_sc);
                s_red[0] = __half2float(h_sc);
                if (is_k) k_scales[scale_idx] = h_sc;
                else      v_scales[scale_idx] = h_sc;
            }
        }
        __syncthreads();
        float sc = s_red[0];
        int qv = __float2int_rn(s_vec[tid] / sc);
        qv = max(-127, min(127, qv));
        int8_t* dst = static_cast<int8_t*>(is_k ? k_cache : v_cache);
        dst[cache_idx] = static_cast<int8_t>(qv);
    } else {
        float* dst = static_cast<float*>(is_k ? k_cache : v_cache);
        dst[cache_idx] = s_vec[tid];
    }
}

__global__ void k_qsa_prep_write_multislot(const float* __restrict__ qkvg_batch,
                                           const float* __restrict__ q_norm_w,
                                           const float* __restrict__ k_norm_w,
                                           const int32_t* __restrict__ d_cur_pos_slots,
                                           const int32_t* __restrict__ d_prefix_len_slots,
                                           const uint32_t* __restrict__ d_slot_ids,
                                           float* __restrict__ q_work_batch,
                                           float* __restrict__ gate_batch,
                                           void* __restrict__ k_cache_slots,
                                           __half* __restrict__ k_scales_slots,
                                           void* __restrict__ v_cache_slots,
                                           __half* __restrict__ v_scales_slots,
                                           size_t kv_slot_stride,
                                           size_t scale_slot_stride,
                                           int num_q_heads, int num_kv_heads, int head_dim,
                                           bool attn_output_gate, int rotary_dim,
                                           float rope_theta, float eps, bool kv_int8) {
    extern __shared__ float smem[];
    float* s_vec = smem;
    float* s_red = smem + head_dim;

    int bid = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = bdim >> 5;

    uint32_t sid = d_slot_ids[b];
    int pos = d_cur_pos_slots[sid];

    int q_dim = num_q_heads * head_dim;
    int q_proj_out = (attn_output_gate ? 2 : 1) * q_dim;
    int kv_dim = num_kv_heads * head_dim;
    int qkvg_stride = q_proj_out + 2 * kv_dim;

    const float* qkvg = qkvg_batch + static_cast<size_t>(b) * qkvg_stride;
    float* q_work = q_work_batch + static_cast<size_t>(b) * q_dim;
    float* gate_out = (gate_batch != nullptr) ? (gate_batch + static_cast<size_t>(b) * q_dim) : nullptr;

    bool is_q = (bid < num_q_heads);
    bool is_k = (!is_q && bid < num_q_heads + num_kv_heads);
    int h = is_q ? bid : (is_k ? (bid - num_q_heads) : (bid - num_q_heads - num_kv_heads));

    if (is_q) {
        if (attn_output_gate) {
            const float* base = qkvg + h * (2 * head_dim);
            s_vec[tid] = base[tid];
            if (gate_out != nullptr) {
                gate_out[h * head_dim + tid] = base[head_dim + tid];
            }
        } else {
            s_vec[tid] = qkvg[h * head_dim + tid];
        }
    } else if (is_k) {
        s_vec[tid] = qkvg[q_proj_out + h * head_dim + tid];
    } else {
        s_vec[tid] = qkvg[q_proj_out + kv_dim + h * head_dim + tid];
    }
    __syncthreads();

    if (is_q || is_k) {
        float sq = s_vec[tid] * s_vec[tid];
        sq = warp_reduce_sum(sq);
        if (lane == 0) s_red[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < nwarps) ? s_red[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
        }
        __syncthreads();
        const float* nw = is_q ? q_norm_w : k_norm_w;
        s_vec[tid] = s_vec[tid] * s_red[0] * nw[tid];
        __syncthreads();

        int half = rotary_dim >> 1;
        if (tid < half) {
            float inv_freq = powf(rope_theta, -static_cast<float>(2 * tid) / static_cast<float>(rotary_dim));
            float ang = static_cast<float>(pos) * inv_freq;
            float c, s;
            sincosf(ang, &s, &c);
            float x1 = s_vec[tid];
            float x2 = s_vec[tid + half];
            s_vec[tid] = x1 * c - x2 * s;
            s_vec[tid + half] = x2 * c + x1 * s;
        }
        __syncthreads();
    }

    if (kv_int8) {
        fwht_smem_norm(s_vec, head_dim, tid, bdim);
    }

    if (is_q) {
        q_work[h * head_dim + tid] = s_vec[tid];
        return;
    }

    int wpos = pos - d_prefix_len_slots[sid];
    size_t cache_idx = static_cast<size_t>(sid) * kv_slot_stride +
                       (static_cast<size_t>(wpos) * num_kv_heads + h) * head_dim + tid;
    size_t scale_idx = static_cast<size_t>(sid) * scale_slot_stride +
                       static_cast<size_t>(wpos) * num_kv_heads + h;

    if (kv_int8) {
        float av = fabsf(s_vec[tid]);
        av = warp_reduce_max(av);
        if (lane == 0) s_red[wid] = av;
        __syncthreads();
        if (wid == 0) {
            float mx = (lane < nwarps) ? s_red[lane] : 0.0f;
            mx = warp_reduce_max(mx);
            if (lane == 0) {
                float raw_sc = fmaxf(mx / 127.0f, 6.103515625e-5f);
                __half h_sc = __float2half(raw_sc);
                s_red[0] = __half2float(h_sc);
                if (is_k) k_scales_slots[scale_idx] = h_sc;
                else      v_scales_slots[scale_idx] = h_sc;
            }
        }
        __syncthreads();
        float sc = s_red[0];
        int qv = __float2int_rn(s_vec[tid] / sc);
        qv = max(-127, min(127, qv));
        int8_t* dst = static_cast<int8_t*>(is_k ? k_cache_slots : v_cache_slots);
        dst[cache_idx] = static_cast<int8_t>(qv);
    } else {
        float* dst = static_cast<float*>(is_k ? k_cache_slots : v_cache_slots);
        dst[cache_idx] = s_vec[tid];
    }
}

__global__ void k_qsa_prep_write_batch(const float* __restrict__ qkvg_batch,
                                       const float* __restrict__ q_norm_w,
                                       const float* __restrict__ k_norm_w,
                                       const int32_t* __restrict__ d_pos_batch,
                                       const int32_t* __restrict__ d_prefix_len,
                                       float* __restrict__ q_work_batch,
                                       float* __restrict__ gate_batch,
                                       void* __restrict__ k_cache,
                                       __half* __restrict__ k_scales,
                                       void* __restrict__ v_cache,
                                       __half* __restrict__ v_scales,
                                       int num_q_heads, int num_kv_heads, int head_dim,
                                       bool attn_output_gate, int rotary_dim,
                                       float rope_theta, float eps, bool kv_int8) {
    extern __shared__ float smem[];
    float* s_vec = smem;
    float* s_red = smem + head_dim;

    int bid = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = bdim >> 5;

    int q_dim = num_q_heads * head_dim;
    int q_proj_out = (attn_output_gate ? 2 : 1) * q_dim;
    int kv_dim = num_kv_heads * head_dim;
    int qkvg_stride = q_proj_out + 2 * kv_dim;
    int pos = d_pos_batch[t];

    const float* qkvg = qkvg_batch + static_cast<size_t>(t) * qkvg_stride;
    float* q_work = q_work_batch + static_cast<size_t>(t) * q_dim;
    float* gate_out = (gate_batch != nullptr) ? (gate_batch + static_cast<size_t>(t) * q_dim) : nullptr;

    bool is_q = (bid < num_q_heads);
    bool is_k = (!is_q && bid < num_q_heads + num_kv_heads);
    int h = is_q ? bid : (is_k ? (bid - num_q_heads) : (bid - num_q_heads - num_kv_heads));

    if (is_q) {
        if (attn_output_gate) {
            const float* base = qkvg + h * (2 * head_dim);
            s_vec[tid] = base[tid];
            if (gate_out != nullptr) {
                gate_out[h * head_dim + tid] = base[head_dim + tid];
            }
        } else {
            s_vec[tid] = qkvg[h * head_dim + tid];
        }
    } else if (is_k) {
        s_vec[tid] = qkvg[q_proj_out + h * head_dim + tid];
    } else {
        s_vec[tid] = qkvg[q_proj_out + kv_dim + h * head_dim + tid];
    }
    __syncthreads();

    if (is_q || is_k) {
        float sq = s_vec[tid] * s_vec[tid];
        sq = warp_reduce_sum(sq);
        if (lane == 0) s_red[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < nwarps) ? s_red[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
        }
        __syncthreads();
        const float* nw = is_q ? q_norm_w : k_norm_w;
        s_vec[tid] = s_vec[tid] * s_red[0] * nw[tid];
        __syncthreads();

        int half = rotary_dim >> 1;
        if (tid < half) {
            float inv_freq = powf(rope_theta, -static_cast<float>(2 * tid) / static_cast<float>(rotary_dim));
            float ang = static_cast<float>(pos) * inv_freq;
            float c, s;
            sincosf(ang, &s, &c);
            float x1 = s_vec[tid];
            float x2 = s_vec[tid + half];
            s_vec[tid] = x1 * c - x2 * s;
            s_vec[tid + half] = x2 * c + x1 * s;
        }
        __syncthreads();
    }

    if (kv_int8) {
        fwht_smem_norm(s_vec, head_dim, tid, bdim);
    }

    if (is_q) {
        q_work[h * head_dim + tid] = s_vec[tid];
        return;
    }

    int wpos = pos - (*d_prefix_len);
    size_t cache_idx = (static_cast<size_t>(wpos) * num_kv_heads + h) * head_dim + tid;
    size_t scale_idx = static_cast<size_t>(wpos) * num_kv_heads + h;

    if (kv_int8) {
        float av = fabsf(s_vec[tid]);
        av = warp_reduce_max(av);
        if (lane == 0) s_red[wid] = av;
        __syncthreads();
        if (wid == 0) {
            float mx = (lane < nwarps) ? s_red[lane] : 0.0f;
            mx = warp_reduce_max(mx);
            if (lane == 0) {
                float raw_sc = fmaxf(mx / 127.0f, 6.103515625e-5f);
                __half h_sc = __float2half(raw_sc);
                s_red[0] = __half2float(h_sc);
                if (is_k) k_scales[scale_idx] = h_sc;
                else      v_scales[scale_idx] = h_sc;
            }
        }
        __syncthreads();
        float sc = s_red[0];
        int qv = __float2int_rn(s_vec[tid] / sc);
        qv = max(-127, min(127, qv));
        int8_t* dst = static_cast<int8_t*>(is_k ? k_cache : v_cache);
        dst[cache_idx] = static_cast<int8_t>(qv);
    } else {
        float* dst = static_cast<float*>(is_k ? k_cache : v_cache);
        dst[cache_idx] = s_vec[tid];
    }
}

} // namespace

void launch_qsa_prep_write(const float* d_qkvg, const float* d_q_norm_w, const float* d_k_norm_w,
                           const int32_t* d_cur_pos, const int32_t* d_prefix_len,
                           float* d_q_work, float* d_gate_out_or_null,
                           void* d_k_cache, __half* d_k_scales_or_null,
                           void* d_v_cache, __half* d_v_scales_or_null,
                           int num_q_heads, int num_kv_heads, int head_dim,
                           bool attn_output_gate, int rotary_dim, float rope_theta,
                           float rms_norm_eps, bool kv_int8, cudaStream_t stream) {
    int blocks = num_q_heads + 2 * num_kv_heads;
    size_t smem_bytes = static_cast<size_t>(head_dim + 8) * sizeof(float);
    k_qsa_prep_write<<<blocks, head_dim, smem_bytes, stream>>>(
        d_qkvg, d_q_norm_w, d_k_norm_w, d_cur_pos, d_prefix_len, d_q_work, d_gate_out_or_null,
        d_k_cache, d_k_scales_or_null, d_v_cache, d_v_scales_or_null,
        num_q_heads, num_kv_heads, head_dim, attn_output_gate, rotary_dim,
        rope_theta, rms_norm_eps, kv_int8);
}

void launch_qsa_prep_write_batch(const float* d_qkvg_batch, const float* d_q_norm_w, const float* d_k_norm_w,
                                 const int32_t* d_pos_batch, const int32_t* d_prefix_len,
                                 float* d_q_work_batch, float* d_gate_batch_or_null,
                                 void* d_k_cache, __half* d_k_scales_or_null,
                                 void* d_v_cache, __half* d_v_scales_or_null,
                                 int num_q_heads, int num_kv_heads, int head_dim,
                                 bool attn_output_gate, int rotary_dim, float rope_theta,
                                 float rms_norm_eps, int batch_m, bool kv_int8, cudaStream_t stream) {
    dim3 grid(num_q_heads + 2 * num_kv_heads, batch_m);
    size_t smem_bytes = static_cast<size_t>(head_dim + 8) * sizeof(float);
    k_qsa_prep_write_batch<<<grid, head_dim, smem_bytes, stream>>>(
        d_qkvg_batch, d_q_norm_w, d_k_norm_w, d_pos_batch, d_prefix_len,
        d_q_work_batch, d_gate_batch_or_null,
        d_k_cache, d_k_scales_or_null, d_v_cache, d_v_scales_or_null,
        num_q_heads, num_kv_heads, head_dim, attn_output_gate, rotary_dim,
        rope_theta, rms_norm_eps, kv_int8);
}

void launch_qsa_prep_write_multislot(const float* d_qkvg_batch, const float* d_q_norm_w, const float* d_k_norm_w,
                                     const int32_t* d_cur_pos_slots, const int32_t* d_prefix_len_slots,
                                     const uint32_t* d_slot_ids,
                                     float* d_q_work_batch, float* d_gate_batch_or_null,
                                     void* d_k_cache_slots, __half* d_k_scales_slots_or_null,
                                     void* d_v_cache_slots, __half* d_v_scales_slots_or_null,
                                     size_t kv_slot_stride, size_t scale_slot_stride,
                                     int num_q_heads, int num_kv_heads, int head_dim,
                                     bool attn_output_gate, int rotary_dim, float rope_theta,
                                     float rms_norm_eps, int batch_b, bool kv_int8, cudaStream_t stream) {
    dim3 grid(num_q_heads + 2 * num_kv_heads, batch_b);
    size_t smem_bytes = static_cast<size_t>(head_dim + 8) * sizeof(float);
    k_qsa_prep_write_multislot<<<grid, head_dim, smem_bytes, stream>>>(
        d_qkvg_batch, d_q_norm_w, d_k_norm_w, d_cur_pos_slots, d_prefix_len_slots, d_slot_ids,
        d_q_work_batch, d_gate_batch_or_null,
        d_k_cache_slots, d_k_scales_slots_or_null, d_v_cache_slots, d_v_scales_slots_or_null,
        kv_slot_stride, scale_slot_stride,
        num_q_heads, num_kv_heads, head_dim, attn_output_gate, rotary_dim,
        rope_theta, rms_norm_eps, kv_int8);
}

} // namespace codi::cuda_kernels

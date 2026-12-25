// kernels/cuda/sk_qsa_decode.cu — Super-Kernel 4A: Atención Split-K warp-only con Prefix KV Zero-Copy (0 spills)
#include "common.cuh"

namespace codi::cuda_kernels {
namespace {

template <int HEAD_DIM>
__device__ __forceinline__ void qsa_decode_range_i8(
    const float (&q_reg)[HEAD_DIM / 32],
    const int8_t* __restrict__ k_i8,
    const __half* __restrict__ k_scales,
    const int8_t* __restrict__ v_i8,
    const __half* __restrict__ v_scales,
    int idx_start, int idx_end,
    int num_kv_heads, int hkv, int lane,
    float& m_run, float& l_run, float (&o_acc)[HEAD_DIM / 32]) {
    constexpr int E = HEAD_DIM / 32;
    for (int t = idx_start; t < idx_end; ++t) {
        size_t sc_off = static_cast<size_t>(t) * num_kv_heads + hkv;
        size_t kv_base = sc_off * HEAD_DIM + lane * E;
        float k_sc = __half2float(__ldg(k_scales + sc_off));
        float v_sc = __half2float(__ldg(v_scales + sc_off));

        float dot_local = 0.0f;
        if constexpr (E == 8) {
            uint2 k_raw = __ldcs(reinterpret_cast<const uint2*>(k_i8 + kv_base));
            char4 k0 = *reinterpret_cast<const char4*>(&k_raw.x);
            char4 k1 = *reinterpret_cast<const char4*>(&k_raw.y);
            dot_local = fmaf(q_reg[0], static_cast<float>(k0.x), dot_local);
            dot_local = fmaf(q_reg[1], static_cast<float>(k0.y), dot_local);
            dot_local = fmaf(q_reg[2], static_cast<float>(k0.z), dot_local);
            dot_local = fmaf(q_reg[3], static_cast<float>(k0.w), dot_local);
            dot_local = fmaf(q_reg[4], static_cast<float>(k1.x), dot_local);
            dot_local = fmaf(q_reg[5], static_cast<float>(k1.y), dot_local);
            dot_local = fmaf(q_reg[6], static_cast<float>(k1.z), dot_local);
            dot_local = fmaf(q_reg[7], static_cast<float>(k1.w), dot_local);
        } else {
            #pragma unroll
            for (int e = 0; e < E; ++e) {
                dot_local = fmaf(q_reg[e], static_cast<float>(__ldcs(k_i8 + kv_base + e)), dot_local);
            }
        }

        float score = warp_reduce_sum(dot_local) * k_sc;
        float m_new = fmaxf(m_run, score);
        float alpha = expf(m_run - m_new);
        float p = expf(score - m_new);
        float pv_sc = p * v_sc;

        if constexpr (E == 8) {
            uint2 v_raw = __ldcs(reinterpret_cast<const uint2*>(v_i8 + kv_base));
            char4 v0 = *reinterpret_cast<const char4*>(&v_raw.x);
            char4 v1 = *reinterpret_cast<const char4*>(&v_raw.y);
            o_acc[0] = fmaf(pv_sc, static_cast<float>(v0.x), o_acc[0] * alpha);
            o_acc[1] = fmaf(pv_sc, static_cast<float>(v0.y), o_acc[1] * alpha);
            o_acc[2] = fmaf(pv_sc, static_cast<float>(v0.z), o_acc[2] * alpha);
            o_acc[3] = fmaf(pv_sc, static_cast<float>(v0.w), o_acc[3] * alpha);
            o_acc[4] = fmaf(pv_sc, static_cast<float>(v1.x), o_acc[4] * alpha);
            o_acc[5] = fmaf(pv_sc, static_cast<float>(v1.y), o_acc[5] * alpha);
            o_acc[6] = fmaf(pv_sc, static_cast<float>(v1.z), o_acc[6] * alpha);
            o_acc[7] = fmaf(pv_sc, static_cast<float>(v1.w), o_acc[7] * alpha);
        } else {
            #pragma unroll
            for (int e = 0; e < E; ++e) {
                o_acc[e] = fmaf(pv_sc, static_cast<float>(__ldcs(v_i8 + kv_base + e)), o_acc[e] * alpha);
            }
        }

        l_run = l_run * alpha + p;
        m_run = m_new;
    }
}

template <int HEAD_DIM>
__device__ __forceinline__ void qsa_decode_range_f32(
    const float (&q_reg)[HEAD_DIM / 32],
    const float* __restrict__ k_f32,
    const float* __restrict__ v_f32,
    int idx_start, int idx_end,
    int num_kv_heads, int hkv, int lane,
    float& m_run, float& l_run, float (&o_acc)[HEAD_DIM / 32]) {
    constexpr int E = HEAD_DIM / 32;
    for (int t = idx_start; t < idx_end; ++t) {
        size_t kv_base = (static_cast<size_t>(t) * num_kv_heads + hkv) * HEAD_DIM + lane * E;
        float dot_local = 0.0f;
        #pragma unroll
        for (int e = 0; e < E; ++e) {
            dot_local = fmaf(q_reg[e], __ldcs(k_f32 + kv_base + e), dot_local);
        }
        float score = warp_reduce_sum(dot_local);
        float m_new = fmaxf(m_run, score);
        float alpha = expf(m_run - m_new);
        float p = expf(score - m_new);
        #pragma unroll
        for (int e = 0; e < E; ++e) {
            o_acc[e] = fmaf(p, __ldcs(v_f32 + kv_base + e), o_acc[e] * alpha);
        }
        l_run = l_run * alpha + p;
        m_run = m_new;
    }
}

// 1 warp (32 hilos) por (hq, split) -> 0 __syncthreads(), 0 smem, Prefix KV Zero-Copy (2 loops sin branches!)
template <int HEAD_DIM>
__global__ void k_qsa_decode_splitk_warp(const float* __restrict__ q_work,
                                         const void* __restrict__ shared_k_cache,
                                         const __half* __restrict__ shared_k_scales,
                                         const void* __restrict__ shared_v_cache,
                                         const __half* __restrict__ shared_v_scales,
                                         const void* __restrict__ k_cache,
                                         const __half* __restrict__ k_scales,
                                         const void* __restrict__ v_cache,
                                         const __half* __restrict__ v_scales,
                                         const int32_t* __restrict__ d_cur_pos,
                                         const int32_t* __restrict__ d_prefix_len,
                                         float* __restrict__ part_o,
                                         float* __restrict__ part_ml,
                                         int num_q_heads, int num_kv_heads,
                                         bool kv_int8) {
    constexpr int E = HEAD_DIM / 32;

    int hq = blockIdx.x;
    int split = blockIdx.y;
    int lane = threadIdx.x;
    int rep = num_q_heads / num_kv_heads;
    int hkv = hq / rep;

    int seq_len = (*d_cur_pos) + 1;
    int pfx = *d_prefix_len;
    int chunk = (seq_len + kQsaNumSplits - 1) / kQsaNumSplits;
    int t_start = split * chunk;
    int t_end = min(seq_len, t_start + chunk);

    size_t ml_idx = (static_cast<size_t>(hq) * kQsaNumSplits + split) * 2;
    size_t o_base = (static_cast<size_t>(hq) * kQsaNumSplits + split) * HEAD_DIM;

    if (t_start >= t_end) {
        if (lane == 0) {
            part_ml[ml_idx + 0] = -1e30f;
            part_ml[ml_idx + 1] = 0.0f;
        }
        #pragma unroll
        for (int e = 0; e < E; ++e) {
            part_o[o_base + lane * E + e] = 0.0f;
        }
        return;
    }

    float scale = rsqrtf(static_cast<float>(HEAD_DIM));
    float q_reg[E];
    const float* q_ptr = q_work + static_cast<size_t>(hq) * HEAD_DIM + lane * E;
    #pragma unroll
    for (int e = 0; e < E; ++e) {
        q_reg[e] = q_ptr[e] * scale;
    }

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o_acc[E];
    #pragma unroll
    for (int e = 0; e < E; ++e) o_acc[e] = 0.0f;

    int pfx_end = min(t_end, pfx);
    int sfx_start = max(t_start, pfx);

    if (kv_int8) {
        if (t_start < pfx_end) {
            qsa_decode_range_i8<HEAD_DIM>(
                q_reg,
                static_cast<const int8_t*>(shared_k_cache), shared_k_scales,
                static_cast<const int8_t*>(shared_v_cache), shared_v_scales,
                t_start, pfx_end, num_kv_heads, hkv, lane, m_run, l_run, o_acc);
        }
        if (sfx_start < t_end) {
            qsa_decode_range_i8<HEAD_DIM>(
                q_reg,
                static_cast<const int8_t*>(k_cache), k_scales,
                static_cast<const int8_t*>(v_cache), v_scales,
                sfx_start - pfx, t_end - pfx, num_kv_heads, hkv, lane, m_run, l_run, o_acc);
        }
    } else {
        if (t_start < pfx_end) {
            qsa_decode_range_f32<HEAD_DIM>(
                q_reg,
                static_cast<const float*>(shared_k_cache),
                static_cast<const float*>(shared_v_cache),
                t_start, pfx_end, num_kv_heads, hkv, lane, m_run, l_run, o_acc);
        }
        if (sfx_start < t_end) {
            qsa_decode_range_f32<HEAD_DIM>(
                q_reg,
                static_cast<const float*>(k_cache),
                static_cast<const float*>(v_cache),
                sfx_start - pfx, t_end - pfx, num_kv_heads, hkv, lane, m_run, l_run, o_acc);
        }
    }

    if (lane == 0) {
        part_ml[ml_idx + 0] = m_run;
        part_ml[ml_idx + 1] = l_run;
    }
    #pragma unroll
    for (int e = 0; e < E; ++e) {
        part_o[o_base + lane * E + e] = o_acc[e];
    }
}

// Prefill batcheado causal Split-K con Prefix KV Zero-Copy
template <int HEAD_DIM>
__global__ void k_qsa_prefill_splitk_warp(const float* __restrict__ q_work_batch,
                                          const void* __restrict__ shared_k_cache,
                                          const __half* __restrict__ shared_k_scales,
                                          const void* __restrict__ shared_v_cache,
                                          const __half* __restrict__ shared_v_scales,
                                          const void* __restrict__ k_cache,
                                          const __half* __restrict__ k_scales,
                                          const void* __restrict__ v_cache,
                                          const __half* __restrict__ v_scales,
                                          const int32_t* __restrict__ d_pos_0,
                                          const int32_t* __restrict__ d_prefix_len,
                                          float* __restrict__ part_o_batch,
                                          float* __restrict__ part_ml_batch,
                                          int num_q_heads, int num_kv_heads,
                                          int M, bool kv_int8) {
    constexpr int E = HEAD_DIM / 32;
    constexpr int TILE_T = 16;

    __shared__ int8_t s_k_i8[TILE_T][HEAD_DIM];
    __shared__ int8_t s_v_i8[TILE_T][HEAD_DIM];
    __shared__ float s_k_sc[TILE_T];
    __shared__ float s_v_sc[TILE_T];

    int hq = blockIdx.x;
    int split = blockIdx.y;
    int tid = threadIdx.x;
    int m = tid >> 5;
    int lane = tid & 31;
    int rep = num_q_heads / num_kv_heads;
    int hkv = hq / rep;

    int pos_0 = *d_pos_0;
    int pfx = *d_prefix_len;
    int max_seq = pos_0 + M;
    int chunk = (max_seq + kQsaNumSplits - 1) / kQsaNumSplits;
    int t_start = split * chunk;
    int t_end = min(max_seq, t_start + chunk);

    size_t ml_idx = ((static_cast<size_t>(m) * num_q_heads + hq) * kQsaNumSplits + split) * 2;
    size_t o_base = ((static_cast<size_t>(m) * num_q_heads + hq) * kQsaNumSplits + split) * HEAD_DIM;

    if (t_start >= t_end) {
        if (m < M) {
            if (lane == 0) {
                part_ml_batch[ml_idx + 0] = -1e30f;
                part_ml_batch[ml_idx + 1] = 0.0f;
            }
            #pragma unroll
            for (int e = 0; e < E; ++e) {
                part_o_batch[o_base + lane * E + e] = 0.0f;
            }
        }
        return;
    }

    float scale = rsqrtf(static_cast<float>(HEAD_DIM));
    float q_reg[E];
    float o_acc[E];
    #pragma unroll
    for (int e = 0; e < E; ++e) {
        q_reg[e] = 0.0f;
        o_acc[e] = 0.0f;
    }
    if (m < M) {
        const float* q_ptr = q_work_batch + (static_cast<size_t>(m) * num_q_heads + hq) * HEAD_DIM + lane * E;
        #pragma unroll
        for (int e = 0; e < E; ++e) q_reg[e] = q_ptr[e] * scale;
    }

    float m_run = -1e30f;
    float l_run = 0.0f;
    int max_t_for_m = pos_0 + m;

    const int8_t* sh_k_i8 = static_cast<const int8_t*>(shared_k_cache);
    const int8_t* sh_v_i8 = static_cast<const int8_t*>(shared_v_cache);
    const int8_t* sf_k_i8 = static_cast<const int8_t*>(k_cache);
    const int8_t* sf_v_i8 = static_cast<const int8_t*>(v_cache);

    if (kv_int8) {
        for (int t0 = t_start; t0 < t_end; t0 += TILE_T) {
            int tile_len = min(TILE_T, t_end - t0);

            if (m < tile_len) {
                int t_load = t0 + m;
                bool use_sh = (t_load < pfx);
                int idx_t = use_sh ? t_load : (t_load - pfx);
                const int8_t* k_src = use_sh ? sh_k_i8 : sf_k_i8;
                const int8_t* v_src = use_sh ? sh_v_i8 : sf_v_i8;
                const __half* ks_src = use_sh ? shared_k_scales : k_scales;
                const __half* vs_src = use_sh ? shared_v_scales : v_scales;

                size_t sc_off = static_cast<size_t>(idx_t) * num_kv_heads + hkv;
                size_t kv_base = sc_off * HEAD_DIM + lane * E;
                if (lane == 0) {
                    s_k_sc[m] = __half2float(__ldg(ks_src + sc_off));
                    s_v_sc[m] = __half2float(__ldg(vs_src + sc_off));
                }
                if constexpr (E == 8) {
                    *reinterpret_cast<uint2*>(&s_k_i8[m][lane * 8]) = __ldcs(reinterpret_cast<const uint2*>(k_src + kv_base));
                    *reinterpret_cast<uint2*>(&s_v_i8[m][lane * 8]) = __ldcs(reinterpret_cast<const uint2*>(v_src + kv_base));
                } else {
                    #pragma unroll
                    for (int e = 0; e < E; ++e) {
                        s_k_i8[m][lane * E + e] = __ldcs(k_src + kv_base + e);
                        s_v_i8[m][lane * E + e] = __ldcs(v_src + kv_base + e);
                    }
                }
            }
            __syncthreads();

            if (m < M) {
                for (int dt = 0; dt < tile_len; ++dt) {
                    if (t0 + dt > max_t_for_m) break;
                    float k_sc = s_k_sc[dt];
                    float v_sc = s_v_sc[dt];
                    float dot_local = 0.0f;
                    if constexpr (E == 8) {
                        uint2 k_raw = *reinterpret_cast<const uint2*>(&s_k_i8[dt][lane * 8]);
                        char4 k0 = *reinterpret_cast<const char4*>(&k_raw.x);
                        char4 k1 = *reinterpret_cast<const char4*>(&k_raw.y);
                        dot_local = fmaf(q_reg[0], static_cast<float>(k0.x), dot_local);
                        dot_local = fmaf(q_reg[1], static_cast<float>(k0.y), dot_local);
                        dot_local = fmaf(q_reg[2], static_cast<float>(k0.z), dot_local);
                        dot_local = fmaf(q_reg[3], static_cast<float>(k0.w), dot_local);
                        dot_local = fmaf(q_reg[4], static_cast<float>(k1.x), dot_local);
                        dot_local = fmaf(q_reg[5], static_cast<float>(k1.y), dot_local);
                        dot_local = fmaf(q_reg[6], static_cast<float>(k1.z), dot_local);
                        dot_local = fmaf(q_reg[7], static_cast<float>(k1.w), dot_local);
                    } else {
                        #pragma unroll
                        for (int e = 0; e < E; ++e) {
                            dot_local = fmaf(q_reg[e], static_cast<float>(s_k_i8[dt][lane * E + e]), dot_local);
                        }
                    }

                    float score = warp_reduce_sum(dot_local) * k_sc;
                    float m_new = fmaxf(m_run, score);
                    float alpha = expf(m_run - m_new);
                    float p = expf(score - m_new);
                    float pv_sc = p * v_sc;

                    if constexpr (E == 8) {
                        uint2 v_raw = *reinterpret_cast<const uint2*>(&s_v_i8[dt][lane * 8]);
                        char4 v0 = *reinterpret_cast<const char4*>(&v_raw.x);
                        char4 v1 = *reinterpret_cast<const char4*>(&v_raw.y);
                        o_acc[0] = fmaf(pv_sc, static_cast<float>(v0.x), o_acc[0] * alpha);
                        o_acc[1] = fmaf(pv_sc, static_cast<float>(v0.y), o_acc[1] * alpha);
                        o_acc[2] = fmaf(pv_sc, static_cast<float>(v0.z), o_acc[2] * alpha);
                        o_acc[3] = fmaf(pv_sc, static_cast<float>(v0.w), o_acc[3] * alpha);
                        o_acc[4] = fmaf(pv_sc, static_cast<float>(v1.x), o_acc[4] * alpha);
                        o_acc[5] = fmaf(pv_sc, static_cast<float>(v1.y), o_acc[5] * alpha);
                        o_acc[6] = fmaf(pv_sc, static_cast<float>(v1.z), o_acc[6] * alpha);
                        o_acc[7] = fmaf(pv_sc, static_cast<float>(v1.w), o_acc[7] * alpha);
                    } else {
                        #pragma unroll
                        for (int e = 0; e < E; ++e) {
                            o_acc[e] = fmaf(pv_sc, static_cast<float>(s_v_i8[dt][lane * E + e]), o_acc[e] * alpha);
                        }
                    }

                    l_run = l_run * alpha + p;
                    m_run = m_new;
                }
            }
            __syncthreads();
        }
    } else {
        if (m < M) {
            int t_lim = min(t_end, max_t_for_m + 1);
            int pfx_end = min(t_lim, pfx);
            int sfx_start = max(t_start, pfx);
            if (t_start < pfx_end) {
                qsa_decode_range_f32<HEAD_DIM>(
                    q_reg,
                    static_cast<const float*>(shared_k_cache),
                    static_cast<const float*>(shared_v_cache),
                    t_start, pfx_end, num_kv_heads, hkv, lane, m_run, l_run, o_acc);
            }
            if (sfx_start < t_lim) {
                qsa_decode_range_f32<HEAD_DIM>(
                    q_reg,
                    static_cast<const float*>(k_cache),
                    static_cast<const float*>(v_cache),
                    sfx_start - pfx, t_lim - pfx, num_kv_heads, hkv, lane, m_run, l_run, o_acc);
            }
        }
    }

    if (m < M) {
        if (lane == 0) {
            part_ml_batch[ml_idx + 0] = m_run;
            part_ml_batch[ml_idx + 1] = l_run;
        }
        #pragma unroll
        for (int e = 0; e < E; ++e) {
            part_o_batch[o_base + lane * E + e] = o_acc[e];
        }
    }
}

// Multi-Slot QSA Decode Split-K con Prefix KV Zero-Copy: grid = (Hq, kQsaNumSplits, B)
// Todos los slots comparten el mismo buffer read-only shared_k/v_cache -> mayor L2 hit rate!
template <int HEAD_DIM>
__global__ void k_qsa_decode_splitk_warp_multislot(const float* __restrict__ q_work_batch,
                                                   const void* __restrict__ shared_k_cache,
                                                   const __half* __restrict__ shared_k_scales,
                                                   const void* __restrict__ shared_v_cache,
                                                   const __half* __restrict__ shared_v_scales,
                                                   const void* __restrict__ k_cache_slots,
                                                   const __half* __restrict__ k_scales_slots,
                                                   const void* __restrict__ v_cache_slots,
                                                   const __half* __restrict__ v_scales_slots,
                                                   size_t kv_slot_stride,
                                                   size_t scale_slot_stride,
                                                   const int32_t* __restrict__ d_cur_pos_slots,
                                                   const int32_t* __restrict__ d_prefix_len_slots,
                                                   const uint32_t* __restrict__ d_slot_ids,
                                                   float* __restrict__ part_o_batch,
                                                   float* __restrict__ part_ml_batch,
                                                   int num_q_heads, int num_kv_heads,
                                                   bool kv_int8) {
    constexpr int E = HEAD_DIM / 32;

    int hq = blockIdx.x;
    int split = blockIdx.y;
    int b = blockIdx.z;
    int lane = threadIdx.x;
    int rep = num_q_heads / num_kv_heads;
    int hkv = hq / rep;
    uint32_t sid = d_slot_ids[b];

    int seq_len = d_cur_pos_slots[sid] + 1;
    int pfx = d_prefix_len_slots[sid];
    int chunk = (seq_len + kQsaNumSplits - 1) / kQsaNumSplits;
    int t_start = split * chunk;
    int t_end = min(seq_len, t_start + chunk);

    size_t ml_idx = ((static_cast<size_t>(b) * num_q_heads + hq) * kQsaNumSplits + split) * 2;
    size_t o_base = ((static_cast<size_t>(b) * num_q_heads + hq) * kQsaNumSplits + split) * HEAD_DIM;

    if (t_start >= t_end) {
        if (lane == 0) {
            part_ml_batch[ml_idx + 0] = -1e30f;
            part_ml_batch[ml_idx + 1] = 0.0f;
        }
        #pragma unroll
        for (int e = 0; e < E; ++e) {
            part_o_batch[o_base + lane * E + e] = 0.0f;
        }
        return;
    }

    float scale = rsqrtf(static_cast<float>(HEAD_DIM));
    float q_reg[E];
    const float* q_ptr = q_work_batch + (static_cast<size_t>(b) * num_q_heads + hq) * HEAD_DIM + lane * E;
    #pragma unroll
    for (int e = 0; e < E; ++e) {
        q_reg[e] = q_ptr[e] * scale;
    }

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o_acc[E];
    #pragma unroll
    for (int e = 0; e < E; ++e) o_acc[e] = 0.0f;

    int pfx_end = min(t_end, pfx);
    int sfx_start = max(t_start, pfx);

    if (kv_int8) {
        if (t_start < pfx_end) {
            qsa_decode_range_i8<HEAD_DIM>(
                q_reg,
                static_cast<const int8_t*>(shared_k_cache), shared_k_scales,
                static_cast<const int8_t*>(shared_v_cache), shared_v_scales,
                t_start, pfx_end, num_kv_heads, hkv, lane, m_run, l_run, o_acc);
        }
        if (sfx_start < t_end) {
            const int8_t* k_i8 = static_cast<const int8_t*>(k_cache_slots) + static_cast<size_t>(sid) * kv_slot_stride;
            const int8_t* v_i8 = static_cast<const int8_t*>(v_cache_slots) + static_cast<size_t>(sid) * kv_slot_stride;
            const __half* k_sc = k_scales_slots + static_cast<size_t>(sid) * scale_slot_stride;
            const __half* v_sc = v_scales_slots + static_cast<size_t>(sid) * scale_slot_stride;
            qsa_decode_range_i8<HEAD_DIM>(
                q_reg, k_i8, k_sc, v_i8, v_sc,
                sfx_start - pfx, t_end - pfx, num_kv_heads, hkv, lane, m_run, l_run, o_acc);
        }
    } else {
        if (t_start < pfx_end) {
            qsa_decode_range_f32<HEAD_DIM>(
                q_reg,
                static_cast<const float*>(shared_k_cache),
                static_cast<const float*>(shared_v_cache),
                t_start, pfx_end, num_kv_heads, hkv, lane, m_run, l_run, o_acc);
        }
        if (sfx_start < t_end) {
            const float* k_f32 = static_cast<const float*>(k_cache_slots) + static_cast<size_t>(sid) * kv_slot_stride;
            const float* v_f32 = static_cast<const float*>(v_cache_slots) + static_cast<size_t>(sid) * kv_slot_stride;
            qsa_decode_range_f32<HEAD_DIM>(
                q_reg, k_f32, v_f32,
                sfx_start - pfx, t_end - pfx, num_kv_heads, hkv, lane, m_run, l_run, o_acc);
        }
    }

    if (lane == 0) {
        part_ml_batch[ml_idx + 0] = m_run;
        part_ml_batch[ml_idx + 1] = l_run;
    }
    #pragma unroll
    for (int e = 0; e < E; ++e) {
        part_o_batch[o_base + lane * E + e] = o_acc[e];
    }
}

} // namespace

void launch_qsa_reduce_gate_had_internal(
    const float* d_part_o,
    const float* d_part_ml,
    const float* d_gate_or_null,
    float* d_attn_out,
    __half2* d_attn_out_h2_or_null,
    int num_q_heads,
    int head_dim,
    int had_o_block,
    bool kv_int8,
    cudaStream_t stream);

void launch_qsa_reduce_gate_had_batch_internal(
    const float* d_part_o_batch,
    const float* d_part_ml_batch,
    const float* d_gate_batch_or_null,
    float* d_attn_out_batch,
    int num_q_heads,
    int head_dim,
    int had_o_block,
    int batch_m,
    bool kv_int8,
    cudaStream_t stream);

void launch_qsa_decode_and_reduce(const float* d_q_work, const float* d_gate_or_null,
                                   const void* d_shared_k_cache, const __half* d_shared_k_scales_or_null,
                                   const void* d_shared_v_cache, const __half* d_shared_v_scales_or_null,
                                   const void* d_k_cache, const __half* d_k_scales_or_null,
                                   const void* d_v_cache, const __half* d_v_scales_or_null,
                                   const int32_t* d_cur_pos, const int32_t* d_prefix_len,
                                   float* d_part_o, float* d_part_ml,
                                   float* d_attn_out, int num_q_heads, int num_kv_heads,
                                   int head_dim, int had_o_block, bool kv_int8,
                                   cudaStream_t stream, __half2* d_attn_out_h2_or_null) {
    dim3 grid(num_q_heads, kQsaNumSplits);
    if (head_dim == 256) {
        k_qsa_decode_splitk_warp<256><<<grid, 32, 0, stream>>>(
            d_q_work, d_shared_k_cache, d_shared_k_scales_or_null, d_shared_v_cache, d_shared_v_scales_or_null,
            d_k_cache, d_k_scales_or_null, d_v_cache, d_v_scales_or_null,
            d_cur_pos, d_prefix_len, d_part_o, d_part_ml, num_q_heads, num_kv_heads, kv_int8);
    } else if (head_dim == 128) {
        k_qsa_decode_splitk_warp<128><<<grid, 32, 0, stream>>>(
            d_q_work, d_shared_k_cache, d_shared_k_scales_or_null, d_shared_v_cache, d_shared_v_scales_or_null,
            d_k_cache, d_k_scales_or_null, d_v_cache, d_v_scales_or_null,
            d_cur_pos, d_prefix_len, d_part_o, d_part_ml, num_q_heads, num_kv_heads, kv_int8);
    } else {
        k_qsa_decode_splitk_warp<64><<<grid, 32, 0, stream>>>(
            d_q_work, d_shared_k_cache, d_shared_k_scales_or_null, d_shared_v_cache, d_shared_v_scales_or_null,
            d_k_cache, d_k_scales_or_null, d_v_cache, d_v_scales_or_null,
            d_cur_pos, d_prefix_len, d_part_o, d_part_ml, num_q_heads, num_kv_heads, kv_int8);
    }

    launch_qsa_reduce_gate_had_internal(
        d_part_o, d_part_ml, d_gate_or_null, d_attn_out, d_attn_out_h2_or_null,
        num_q_heads, head_dim, had_o_block, kv_int8, stream);
}

void launch_qsa_prefill_batch(const float* d_q_work_batch, const float* d_gate_batch_or_null,
                              const void* d_shared_k_cache, const __half* d_shared_k_scales_or_null,
                              const void* d_shared_v_cache, const __half* d_shared_v_scales_or_null,
                              const void* d_k_cache, const __half* d_k_scales_or_null,
                              const void* d_v_cache, const __half* d_v_scales_or_null,
                              const int32_t* d_pos_0, const int32_t* d_prefix_len,
                              float* d_part_o_batch, float* d_part_ml_batch,
                              float* d_attn_out_batch, int num_q_heads, int num_kv_heads,
                              int head_dim, int had_o_block, int batch_m, bool kv_int8,
                              cudaStream_t stream) {
    dim3 grid(num_q_heads, kQsaNumSplits);
    if (head_dim == 256) {
        k_qsa_prefill_splitk_warp<256><<<grid, 512, 0, stream>>>(
            d_q_work_batch, d_shared_k_cache, d_shared_k_scales_or_null, d_shared_v_cache, d_shared_v_scales_or_null,
            d_k_cache, d_k_scales_or_null, d_v_cache, d_v_scales_or_null,
            d_pos_0, d_prefix_len, d_part_o_batch, d_part_ml_batch, num_q_heads, num_kv_heads, batch_m, kv_int8);
    } else if (head_dim == 128) {
        k_qsa_prefill_splitk_warp<128><<<grid, 512, 0, stream>>>(
            d_q_work_batch, d_shared_k_cache, d_shared_k_scales_or_null, d_shared_v_cache, d_shared_v_scales_or_null,
            d_k_cache, d_k_scales_or_null, d_v_cache, d_v_scales_or_null,
            d_pos_0, d_prefix_len, d_part_o_batch, d_part_ml_batch, num_q_heads, num_kv_heads, batch_m, kv_int8);
    } else {
        k_qsa_prefill_splitk_warp<64><<<grid, 512, 0, stream>>>(
            d_q_work_batch, d_shared_k_cache, d_shared_k_scales_or_null, d_shared_v_cache, d_shared_v_scales_or_null,
            d_k_cache, d_k_scales_or_null, d_v_cache, d_v_scales_or_null,
            d_pos_0, d_prefix_len, d_part_o_batch, d_part_ml_batch, num_q_heads, num_kv_heads, batch_m, kv_int8);
    }

    launch_qsa_reduce_gate_had_batch_internal(
        d_part_o_batch, d_part_ml_batch, d_gate_batch_or_null, d_attn_out_batch,
        num_q_heads, head_dim, had_o_block, batch_m, kv_int8, stream);
}

void launch_qsa_decode_and_reduce_multislot(const float* d_q_work_batch, const float* d_gate_batch_or_null,
                                            const void* d_shared_k_cache, const __half* d_shared_k_scales_or_null,
                                            const void* d_shared_v_cache, const __half* d_shared_v_scales_or_null,
                                            const void* d_k_cache_slots, const __half* d_k_scales_slots_or_null,
                                            const void* d_v_cache_slots, const __half* d_v_scales_slots_or_null,
                                            size_t kv_slot_stride, size_t scale_slot_stride,
                                            const int32_t* d_cur_pos_slots, const int32_t* d_prefix_len_slots,
                                            const uint32_t* d_slot_ids,
                                            float* d_part_o_batch, float* d_part_ml_batch,
                                            float* d_attn_out_batch, int num_q_heads, int num_kv_heads,
                                            int head_dim, int had_o_block, int batch_b, bool kv_int8,
                                            cudaStream_t stream) {
    dim3 grid(num_q_heads, kQsaNumSplits, batch_b);
    if (head_dim == 256) {
        k_qsa_decode_splitk_warp_multislot<256><<<grid, 32, 0, stream>>>(
            d_q_work_batch, d_shared_k_cache, d_shared_k_scales_or_null, d_shared_v_cache, d_shared_v_scales_or_null,
            d_k_cache_slots, d_k_scales_slots_or_null, d_v_cache_slots, d_v_scales_slots_or_null,
            kv_slot_stride, scale_slot_stride, d_cur_pos_slots, d_prefix_len_slots, d_slot_ids,
            d_part_o_batch, d_part_ml_batch, num_q_heads, num_kv_heads, kv_int8);
    } else if (head_dim == 128) {
        k_qsa_decode_splitk_warp_multislot<128><<<grid, 32, 0, stream>>>(
            d_q_work_batch, d_shared_k_cache, d_shared_k_scales_or_null, d_shared_v_cache, d_shared_v_scales_or_null,
            d_k_cache_slots, d_k_scales_slots_or_null, d_v_cache_slots, d_v_scales_slots_or_null,
            kv_slot_stride, scale_slot_stride, d_cur_pos_slots, d_prefix_len_slots, d_slot_ids,
            d_part_o_batch, d_part_ml_batch, num_q_heads, num_kv_heads, kv_int8);
    } else {
        k_qsa_decode_splitk_warp_multislot<64><<<grid, 32, 0, stream>>>(
            d_q_work_batch, d_shared_k_cache, d_shared_k_scales_or_null, d_shared_v_cache, d_shared_v_scales_or_null,
            d_k_cache_slots, d_k_scales_slots_or_null, d_v_cache_slots, d_v_scales_slots_or_null,
            kv_slot_stride, scale_slot_stride, d_cur_pos_slots, d_prefix_len_slots, d_slot_ids,
            d_part_o_batch, d_part_ml_batch, num_q_heads, num_kv_heads, kv_int8);
    }

    launch_qsa_reduce_gate_had_batch_internal(
        d_part_o_batch, d_part_ml_batch, d_gate_batch_or_null, d_attn_out_batch,
        num_q_heads, head_dim, had_o_block, batch_b, kv_int8, stream);
}

} // namespace codi::cuda_kernels

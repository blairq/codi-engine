// kernels/cuda/sk_qsa_decode.cu — Super-Kernel 4A: Atención Split-K warp-only (0 __syncthreads() en loop t, uint2 8B/lane)
#include "common.cuh"

namespace codi::cuda_kernels {
namespace {

// 1 warp (32 hilos) por (hq, split) -> 16*32 = 512 bloques en 82 SMs, 0 __syncthreads(), 0 smem, 100% determinista!
template <int HEAD_DIM>
__global__ void k_qsa_decode_splitk_warp(const float* __restrict__ q_work,
                                         const void* __restrict__ k_cache,
                                         const __half* __restrict__ k_scales,
                                         const void* __restrict__ v_cache,
                                         const __half* __restrict__ v_scales,
                                         const int32_t* __restrict__ d_cur_pos,
                                         float* __restrict__ part_o,
                                         float* __restrict__ part_ml,
                                         int num_q_heads, int num_kv_heads,
                                         bool kv_int8) {
    constexpr int E = HEAD_DIM / 32; // 8 para D=256, 2 para D=64

    int hq = blockIdx.x;
    int split = blockIdx.y;
    int lane = threadIdx.x; // 0..31
    int rep = num_q_heads / num_kv_heads;
    int hkv = hq / rep;

    int seq_len = (*d_cur_pos) + 1;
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

    // Cargar Q[hq, lane*E .. lane*E+E-1] en registros una sola vez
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

    const int8_t* k_i8 = static_cast<const int8_t*>(k_cache);
    const int8_t* v_i8 = static_cast<const int8_t*>(v_cache);
    const float* k_f32 = static_cast<const float*>(k_cache);
    const float* v_f32 = static_cast<const float*>(v_cache);

    if (kv_int8) {
        for (int t = t_start; t < t_end; ++t) {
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
    } else {
        for (int t = t_start; t < t_end; ++t) {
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

    if (lane == 0) {
        part_ml[ml_idx + 0] = m_run;
        part_ml[ml_idx + 1] = l_run;
    }
    #pragma unroll
    for (int e = 0; e < E; ++e) {
        part_o[o_base + lane * E + e] = o_acc[e];
    }
}

// Prefill batcheado causal Split-K: 16 warps (512 hilos) por bloque = hasta 16 tokens Q compartiendo
// 1 sola lectura de KV cache en shared memory (TILE_T = 16 -> 8 KB smem para INT8, 16x menos tráfico VRAM!).
template <int HEAD_DIM>
__global__ void k_qsa_prefill_splitk_warp(const float* __restrict__ q_work_batch,
                                          const void* __restrict__ k_cache,
                                          const __half* __restrict__ k_scales,
                                          const void* __restrict__ v_cache,
                                          const __half* __restrict__ v_scales,
                                          const int32_t* __restrict__ d_pos_0,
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
    int tid = threadIdx.x; // 0..511
    int m = tid >> 5;      // 0..15 (warp = token en el chunk)
    int lane = tid & 31;   // 0..31
    int rep = num_q_heads / num_kv_heads;
    int hkv = hq / rep;

    int pos_0 = *d_pos_0;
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

    const int8_t* k_i8 = static_cast<const int8_t*>(k_cache);
    const int8_t* v_i8 = static_cast<const int8_t*>(v_cache);
    const float* k_f32 = static_cast<const float*>(k_cache);
    const float* v_f32 = static_cast<const float*>(v_cache);

    if (kv_int8) {
        for (int t0 = t_start; t0 < t_end; t0 += TILE_T) {
            int tile_len = min(TILE_T, t_end - t0);

            if (m < tile_len) {
                int t_load = t0 + m;
                size_t sc_off = static_cast<size_t>(t_load) * num_kv_heads + hkv;
                size_t kv_base = sc_off * HEAD_DIM + lane * E;
                if (lane == 0) {
                    s_k_sc[m] = __half2float(__ldg(k_scales + sc_off));
                    s_v_sc[m] = __half2float(__ldg(v_scales + sc_off));
                }
                if constexpr (E == 8) {
                    *reinterpret_cast<uint2*>(&s_k_i8[m][lane * 8]) = __ldcs(reinterpret_cast<const uint2*>(k_i8 + kv_base));
                    *reinterpret_cast<uint2*>(&s_v_i8[m][lane * 8]) = __ldcs(reinterpret_cast<const uint2*>(v_i8 + kv_base));
                } else {
                    #pragma unroll
                    for (int e = 0; e < E; ++e) {
                        s_k_i8[m][lane * E + e] = __ldcs(k_i8 + kv_base + e);
                        s_v_i8[m][lane * E + e] = __ldcs(v_i8 + kv_base + e);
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
            for (int t = t_start; t < t_lim; ++t) {
                size_t kv_base = (static_cast<size_t>(t) * num_kv_heads + hkv) * HEAD_DIM + lane * E;
                float dot_local = 0.0f;
                #pragma unroll
                for (int e = 0; e < E; ++e) {
                    dot_local = fmaf(q_reg[e], __ldg(k_f32 + kv_base + e), dot_local);
                }
                float score = warp_reduce_sum(dot_local);
                float m_new = fmaxf(m_run, score);
                float alpha = expf(m_run - m_new);
                float p = expf(score - m_new);
                #pragma unroll
                for (int e = 0; e < E; ++e) {
                    o_acc[e] = fmaf(p, __ldg(v_f32 + kv_base + e), o_acc[e] * alpha);
                }
                l_run = l_run * alpha + p;
                m_run = m_new;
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

} // namespace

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
                                   const void* d_k_cache, const __half* d_k_scales_or_null,
                                   const void* d_v_cache, const __half* d_v_scales_or_null,
                                   const int32_t* d_cur_pos, float* d_part_o, float* d_part_ml,
                                   float* d_attn_out, int num_q_heads, int num_kv_heads,
                                   int head_dim, int had_o_block, bool kv_int8,
                                   cudaStream_t stream) {
    dim3 grid(num_q_heads, kQsaNumSplits);
    if (head_dim == 256) {
        k_qsa_decode_splitk_warp<256><<<grid, 32, 0, stream>>>(
            d_q_work, d_k_cache, d_k_scales_or_null, d_v_cache, d_v_scales_or_null,
            d_cur_pos, d_part_o, d_part_ml, num_q_heads, num_kv_heads, kv_int8);
    } else if (head_dim == 128) {
        k_qsa_decode_splitk_warp<128><<<grid, 32, 0, stream>>>(
            d_q_work, d_k_cache, d_k_scales_or_null, d_v_cache, d_v_scales_or_null,
            d_cur_pos, d_part_o, d_part_ml, num_q_heads, num_kv_heads, kv_int8);
    } else {
        k_qsa_decode_splitk_warp<64><<<grid, 32, 0, stream>>>(
            d_q_work, d_k_cache, d_k_scales_or_null, d_v_cache, d_v_scales_or_null,
            d_cur_pos, d_part_o, d_part_ml, num_q_heads, num_kv_heads, kv_int8);
    }

    launch_qsa_reduce_gate_had_internal(
        d_part_o, d_part_ml, d_gate_or_null, d_attn_out,
        num_q_heads, head_dim, had_o_block, kv_int8, stream);
}

void launch_qsa_prefill_batch(const float* d_q_work_batch, const float* d_gate_batch_or_null,
                              const void* d_k_cache, const __half* d_k_scales_or_null,
                              const void* d_v_cache, const __half* d_v_scales_or_null,
                              const int32_t* d_pos_0, float* d_part_o_batch, float* d_part_ml_batch,
                              float* d_attn_out_batch, int num_q_heads, int num_kv_heads,
                              int head_dim, int had_o_block, int batch_m, bool kv_int8,
                              cudaStream_t stream) {
    dim3 grid(num_q_heads, kQsaNumSplits);
    if (head_dim == 256) {
        k_qsa_prefill_splitk_warp<256><<<grid, 512, 0, stream>>>(
            d_q_work_batch, d_k_cache, d_k_scales_or_null, d_v_cache, d_v_scales_or_null,
            d_pos_0, d_part_o_batch, d_part_ml_batch, num_q_heads, num_kv_heads, batch_m, kv_int8);
    } else if (head_dim == 128) {
        k_qsa_prefill_splitk_warp<128><<<grid, 512, 0, stream>>>(
            d_q_work_batch, d_k_cache, d_k_scales_or_null, d_v_cache, d_v_scales_or_null,
            d_pos_0, d_part_o_batch, d_part_ml_batch, num_q_heads, num_kv_heads, batch_m, kv_int8);
    } else {
        k_qsa_prefill_splitk_warp<64><<<grid, 512, 0, stream>>>(
            d_q_work_batch, d_k_cache, d_k_scales_or_null, d_v_cache, d_v_scales_or_null,
            d_pos_0, d_part_o_batch, d_part_ml_batch, num_q_heads, num_kv_heads, batch_m, kv_int8);
    }

    launch_qsa_reduce_gate_had_batch_internal(
        d_part_o_batch, d_part_ml_batch, d_gate_batch_or_null, d_attn_out_batch,
        num_q_heads, head_dim, had_o_block, batch_m, kv_int8, stream);
}

} // namespace codi::cuda_kernels

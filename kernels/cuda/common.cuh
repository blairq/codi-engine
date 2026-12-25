// kernels/cuda/common.cuh — Primitivas CUDA/PTX comunes y declaraciones de los 6 super-kernels
#pragma once

#include "codi/format.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace codi::cuda_kernels {

inline constexpr int kQsaNumSplits = 32;
inline constexpr int kPrefillTile  = 16;

#ifdef __CUDACC__

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// Fast Walsh-Hadamard Transform normalizada (/sqrt(N)) in-place en shared memory para N potencia de 2.
// Requiere __syncthreads() seguro (todos los hilos del bloque participan).
__device__ __forceinline__ void fwht_smem_norm(float* smem, int n, int tid, int bdim) {
    for (int len = 1; len < n; len <<= 1) {
        int step = len << 1;
        for (int idx = tid; idx < (n >> 1); idx += bdim) {
            int blk = idx / len;
            int off = idx % len;
            int i0 = blk * step + off;
            int i1 = i0 + len;
            float a = smem[i0];
            float b = smem[i1];
            smem[i0] = a + b;
            smem[i1] = a - b;
        }
        __syncthreads();
    }
    float inv_sqrt_n = rsqrtf(static_cast<float>(n));
    for (int i = tid; i < n; i += bdim) {
        smem[i] *= inv_sqrt_n;
    }
    __syncthreads();
}

#endif // __CUDACC__

// 1) Super-Kernel GEMV + RMSNorm + Embed Lookup + Repacking GPU W4 transpuesto por warp (<3 ms en open)
void launch_repack_w4_for_gpu(
    const uint8_t* d_src_canonical,
    const __half* d_src_scales,
    uint32_t* d_dst_repacked,
    __half* d_dst_scales,
    int out_f,
    int in_f,
    int group_size,
    cudaStream_t stream);

void launch_embed_lookup(
    const void* embed_w,
    const __half* embed_scales_or_null,
    codi::fmt::Dtype embed_dtype,
    const uint32_t* d_token_id,
    const int32_t* d_orig_to_act_or_null,
    uint32_t full_vocab_size,
    uint32_t fallback_act_id,
    float* d_out_x,
    int hidden_size,
    cudaStream_t stream);

void launch_embed_lookup_batch(
    const void* embed_w,
    const __half* embed_scales_or_null,
    codi::fmt::Dtype embed_dtype,
    const uint32_t* d_token_ids,
    const int32_t* d_orig_to_act_or_null,
    uint32_t full_vocab_size,
    uint32_t fallback_act_id,
    float* d_out_x,
    int hidden_size,
    int batch_m,
    cudaStream_t stream);

void launch_rmsnorm(
    const float* d_x,
    const float* d_weight_or_null,
    float* d_out,
    __half2* d_out_h2_or_null,
    int hidden_size,
    float eps,
    cudaStream_t stream);

void launch_rmsnorm_batch(
    const float* d_x,
    const float* d_weight_or_null,
    float* d_out,
    int hidden_size,
    int batch_m,
    float eps,
    cudaStream_t stream);

void launch_gemv(
    const float* d_x,
    const __half2* d_x_h2_or_null,
    const void* d_w,
    const __half* d_scales_or_null,
    const float* d_bias_or_null,
    float* d_y,
    int out_f,
    int in_f,
    codi::fmt::Dtype dtype,
    bool add_residual,
    cudaStream_t stream);

void launch_gemm_batch(
    const float* d_x,
    const void* d_w,
    const __half* d_scales_or_null,
    const float* d_bias_or_null,
    float* d_y,
    int out_f,
    int in_f,
    int batch_m,
    codi::fmt::Dtype dtype,
    bool add_residual,
    cudaStream_t stream);

// 2) Super-Kernel GDN Fusionado (conv1d + SiLU + Delta FP32 + RMSNormGated SiLU(z) + H_out)
void launch_gdn_fused(
    const float* d_qkvz,
    const float* d_ab,
    const float* d_conv_w,
    const float* d_conv_b_or_null,
    const float* d_A_log,
    const float* d_dt_bias,
    const float* d_norm_w,
    float* d_conv_state,
    float* d_conv_out_scratch,
    float* d_recurrent_state,
    float* d_out_rot,
    int num_k_heads,
    int num_v_heads,
    int head_k_dim,
    int head_v_dim,
    int conv_kernel,
    int had_out_block,
    float rms_norm_eps,
    cudaStream_t stream,
    __half2* d_out_rot_h2_or_null = nullptr);

void launch_gdn_fused_batch(
    const float* d_qkvz_batch,
    const float* d_ab_batch,
    const float* d_conv_w,
    const float* d_conv_b_or_null,
    const float* d_A_log,
    const float* d_dt_bias,
    const float* d_norm_w,
    float* d_conv_state,
    float* d_conv_out_scratch_batch,
    float* d_recurrent_state,
    float* d_out_rot_batch,
    int num_k_heads,
    int num_v_heads,
    int head_k_dim,
    int head_v_dim,
    int conv_kernel,
    int had_out_block,
    int batch_m,
    float rms_norm_eps,
    cudaStream_t stream);

void launch_gdn_fused_multislot(
    const float* d_qkvz_batch,
    const float* d_ab_batch,
    const float* d_conv_w,
    const float* d_conv_b_or_null,
    const float* d_A_log,
    const float* d_dt_bias,
    const float* d_norm_w,
    float* d_conv_state_slots,
    size_t conv_state_slot_stride,
    float* d_conv_out_scratch_batch,
    float* d_recurrent_state_slots,
    size_t recurrent_state_slot_stride,
    float* d_out_rot_batch,
    const uint32_t* d_slot_ids,
    int num_k_heads,
    int num_v_heads,
    int head_k_dim,
    int head_v_dim,
    int conv_kernel,
    int had_out_block,
    int batch_b,
    float rms_norm_eps,
    cudaStream_t stream);

// 3) Super-Kernel QSA Prep + Write KV (q/k norm + mRoPE parcial + H_D + KV INT8/FP32)
void launch_qsa_prep_write(
    const float* d_qkvg,
    const float* d_q_norm_w,
    const float* d_k_norm_w,
    const int32_t* d_cur_pos,
    const int32_t* d_prefix_len,
    float* d_q_work,
    float* d_gate_out_or_null,
    void* d_k_cache,
    __half* d_k_scales_or_null,
    void* d_v_cache,
    __half* d_v_scales_or_null,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    bool attn_output_gate,
    int rotary_dim,
    float rope_theta,
    float rms_norm_eps,
    bool kv_int8,
    cudaStream_t stream);

void launch_qsa_prep_write_batch(
    const float* d_qkvg_batch,
    const float* d_q_norm_w,
    const float* d_k_norm_w,
    const int32_t* d_pos_batch,
    const int32_t* d_prefix_len,
    float* d_q_work_batch,
    float* d_gate_batch_or_null,
    void* d_k_cache,
    __half* d_k_scales_or_null,
    void* d_v_cache,
    __half* d_v_scales_or_null,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    bool attn_output_gate,
    int rotary_dim,
    float rope_theta,
    float rms_norm_eps,
    int batch_m,
    bool kv_int8,
    cudaStream_t stream);

void launch_qsa_prep_write_multislot(
    const float* d_qkvg_batch,
    const float* d_q_norm_w,
    const float* d_k_norm_w,
    const int32_t* d_cur_pos_slots,
    const int32_t* d_prefix_len_slots,
    const uint32_t* d_slot_ids,
    float* d_q_work_batch,
    float* d_gate_batch_or_null,
    void* d_k_cache_slots,
    __half* d_k_scales_slots_or_null,
    void* d_v_cache_slots,
    __half* d_v_scales_slots_or_null,
    size_t kv_slot_stride,
    size_t scale_slot_stride,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    bool attn_output_gate,
    int rotary_dim,
    float rope_theta,
    float rms_norm_eps,
    int batch_b,
    bool kv_int8,
    cudaStream_t stream);

// 4) Super-Kernel QSA Decode Split-K + Reduce + Gate + Hadamard (con Prefix KV Zero-Copy!)
void launch_qsa_decode_and_reduce(
    const float* d_q_work,
    const float* d_gate_or_null,
    const void* d_shared_k_cache,
    const __half* d_shared_k_scales_or_null,
    const void* d_shared_v_cache,
    const __half* d_shared_v_scales_or_null,
    const void* d_k_cache,
    const __half* d_k_scales_or_null,
    const void* d_v_cache,
    const __half* d_v_scales_or_null,
    const int32_t* d_cur_pos,
    const int32_t* d_prefix_len,
    float* d_part_o,
    float* d_part_ml,
    float* d_attn_out,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int had_o_block,
    bool kv_int8,
    cudaStream_t stream,
    __half2* d_attn_out_h2_or_null = nullptr);

void launch_qsa_prefill_batch(
    const float* d_q_work_batch,
    const float* d_gate_batch_or_null,
    const void* d_shared_k_cache,
    const __half* d_shared_k_scales_or_null,
    const void* d_shared_v_cache,
    const __half* d_shared_v_scales_or_null,
    const void* d_k_cache,
    const __half* d_k_scales_or_null,
    const void* d_v_cache,
    const __half* d_v_scales_or_null,
    const int32_t* d_pos_0,
    const int32_t* d_prefix_len,
    float* d_part_o_batch,
    float* d_part_ml_batch,
    float* d_attn_out_batch,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int had_o_block,
    int batch_m,
    bool kv_int8,
    cudaStream_t stream);

void launch_qsa_decode_and_reduce_multislot(
    const float* d_q_work_batch,
    const float* d_gate_batch_or_null,
    const void* d_shared_k_cache,
    const __half* d_shared_k_scales_or_null,
    const void* d_shared_v_cache,
    const __half* d_shared_v_scales_or_null,
    const void* d_k_cache_slots,
    const __half* d_k_scales_slots_or_null,
    const void* d_v_cache_slots,
    const __half* d_v_scales_slots_or_null,
    size_t kv_slot_stride,
    size_t scale_slot_stride,
    const int32_t* d_cur_pos_slots,
    const int32_t* d_prefix_len_slots,
    const uint32_t* d_slot_ids,
    float* d_part_o_batch,
    float* d_part_ml_batch,
    float* d_attn_out_batch,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int had_o_block,
    int batch_b,
    bool kv_int8,
    cudaStream_t stream);

// 5) Super-Kernel MLP SwiGLU + Hadamard H512/H_blk (M=1 y batcheado M<=kPrefillTile)
void launch_mlp_swiglu_had(
    const float* d_gate_up,
    float* d_mlp_act,
    int intermediate_size,
    int had_down_block,
    cudaStream_t stream,
    __half2* d_mlp_act_h2_or_null = nullptr);

void launch_mlp_swiglu_had_batch(
    const float* d_gate_up,
    float* d_mlp_act,
    int intermediate_size,
    int had_down_block,
    int batch_m,
    cudaStream_t stream);

void launch_silu_mul(
    const float* d_gate,
    const float* d_up,
    float* d_out,
    int n,
    cudaStream_t stream);

// 6) Super-Kernel Puente CODI Kronecker + Posiciones en dispositivo + Argmax Determinista
void launch_codi_bridge(
    float* d_x_res,
    const float* d_h_outer_or_null,
    const float* d_gamma_final,
    int32_t* d_cur_pos,
    int hidden_size,
    int h_outer_dim,
    float rms_norm_eps,
    bool is_rotated,
    cudaStream_t stream);

void launch_codi_bridge_batch(
    float* d_x_res_batch,
    const float* d_h_outer_or_null,
    const float* d_gamma_final,
    int hidden_size,
    int h_outer_dim,
    float rms_norm_eps,
    bool is_rotated,
    int batch_b,
    cudaStream_t stream);

void launch_gather_x_res_slots(
    const float* d_x_res_slots,
    const uint32_t* d_slot_ids,
    float* d_x_res_batch,
    int hidden_size,
    int batch_b,
    cudaStream_t stream);

void launch_scatter_x_res_slots(
    const float* d_x_res_batch,
    const uint32_t* d_slot_ids,
    float* d_x_res_slots,
    int hidden_size,
    int batch_b,
    cudaStream_t stream);

void launch_increment_pos(int32_t* d_cur_pos, cudaStream_t stream);
void launch_increment_pos_multislot(int32_t* d_cur_pos_slots, const uint32_t* d_slot_ids, int batch_b, cudaStream_t stream);
void launch_add_pos(int32_t* d_cur_pos, int32_t delta, cudaStream_t stream);
void launch_init_pos_range(const int32_t* d_cur_pos, int32_t* d_pos_arr, int batch_m, cudaStream_t stream);

void launch_argmax_deterministic(
    const float* d_logits,
    const uint32_t* d_act_to_orig_or_null,
    float* d_block_vals,
    uint32_t* d_block_idxs,
    uint32_t* d_out_token_id,
    int vocab_size,
    cudaStream_t stream);

void launch_argmax_deterministic_batch(
    const float* d_logits_batch,
    const uint32_t* d_act_to_orig_or_null,
    float* d_block_vals_batch,
    uint32_t* d_block_idxs_batch,
    uint32_t* d_out_token_ids,
    int vocab_size,
    int batch_b,
    cudaStream_t stream);

void launch_logit_entropy_stats(
    const float* d_logits,
    float* d_block_max,
    float* d_block_z,
    float* d_block_s,
    uint32_t* d_block_nan,
    float* d_out_stats,
    int vocab_size,
    cudaStream_t stream);

// 7) Super-Kernel LoRA ToolPack (CODITP01) — 0 spills, multi-slot heterogéneo, 100% capturable en CUDA Graph
struct LoraMatrixPairGpu {
    const __half* A;       // [rank, in_f] FP16 row-major (256B aligned; nullptr si ausente)
    const __half* B_T;     // [rank, out_f] FP16 row-major transpuesto (100% coalesced en Stage B)
    uint16_t      rank;    // 0 si no existe para esta (pack, layer, target)
    uint16_t      pad;
    uint32_t      in_f;
    uint32_t      out_f;
    uint32_t      dst_off; // Offset base en proj_buf/ab_buf (0 para salidas a x_res)
};

struct SlotLoraDescGpu {
    uint32_t n_packs;       // 0..4
    uint32_t pack_slot[4];  // Índice interno 0..63 en d_pack_table
    float    weight[4];     // g_p
};

void launch_transpose_fp16(
    const __half* d_src,
    __half* d_dst,
    int rows,
    int cols,
    cudaStream_t stream);

struct LoraMultiSpec {
    int n_targets;
    int target_id[3];
    int out_f[3];
    int dst_off[3];
    int mlp_blk[3];
    int max_rank[3];
};

void launch_lora_apply_batch(
    const float* d_x,
    int x_stride,
    float* d_y,
    int y_stride,
    const LoraMatrixPairGpu* d_pack_table,
    const SlotLoraDescGpu* d_slot_lora,
    const uint32_t* d_slot_ids_or_null,
    uint32_t fixed_slot_id,
    float* d_lora_mid_b,
    int num_layers,
    int layer_idx,
    int target_id,
    int out_f,
    int in_f,
    int dst_off,
    int mlp_interleave_blk,
    int max_rank,
    int batch_m,
    cudaStream_t stream,
    const __half2* d_x_h2_or_null = nullptr);

void launch_lora_apply_multi_batch(
    const float* d_x,
    const __half2* d_x_h2_or_null,
    int x_stride,
    float* d_y,
    int y_stride,
    const LoraMatrixPairGpu* d_pack_table,
    const SlotLoraDescGpu* d_slot_lora,
    const uint32_t* d_slot_ids_or_null,
    uint32_t fixed_slot_id,
    float* d_lora_mid_b,
    int num_layers,
    int layer_idx,
    int in_f,
    const LoraMultiSpec& spec,
    int batch_m,
    cudaStream_t stream);

} // namespace codi::cuda_kernels

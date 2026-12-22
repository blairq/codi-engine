// kernels/cuda/sk_lora_toolpack.cu — Super-Kernel 7: LoRA ToolPack (CODITP01) Zero-Spill Multi-Slot
// Optimizado: Stage A 1 warp/rank (32x menos bloques, 0 __syncthreads__), Stage B shared s_mid + half2/float2
#include "common.cuh"

namespace codi::cuda_kernels {
namespace {

constexpr int kLoraMaxActive = 4;
constexpr int kLoraMaxRank   = 64;
constexpr int kLoraTargets   = 12;

__global__ void k_transpose_fp16(const __half* __restrict__ src,
                                 __half* __restrict__ dst,
                                 int rows, int cols) {
    int c = blockIdx.x * 16 + threadIdx.x;
    int r = blockIdx.y * 16 + threadIdx.y;
    if (r < rows && c < cols) {
        dst[static_cast<size_t>(c) * rows + r] = src[static_cast<size_t>(r) * cols + c];
    }
}

// Stage A: mid[(b * 4 + p) * 64 + r] = dot(A[r, :], x[b, :])
// 1 warp (32 threads) per rank row, 8 warps/block (256 threads), loop over p < n_packs inside warp.
// grid = ((max_rank + 7) / 8, batch_m), block = 256 -> 32x fewer blocks, 0 __syncthreads__, 0 smem!
__global__ void k_lora_stage_a_batch(
    const float* __restrict__ d_x,
    int x_stride,
    const LoraMatrixPairGpu* __restrict__ d_pack_table,
    const SlotLoraDescGpu* __restrict__ d_slot_lora,
    const uint32_t* __restrict__ d_slot_ids_or_null,
    uint32_t fixed_slot_id,
    float* __restrict__ d_lora_mid_b,
    int num_layers,
    int layer_idx,
    int target_id,
    int in_f,
    int max_rank) {
    const int warp_id = threadIdx.x >> 5;   // 0..7
    const int lane_id = threadIdx.x & 31;   // 0..31
    const int r = blockIdx.x * 8 + warp_id;
    const int b = blockIdx.y;
    if (r >= max_rank) return;

    const uint32_t sid = (d_slot_ids_or_null != nullptr) ? d_slot_ids_or_null[b] : fixed_slot_id;
    const uint32_t n_packs = d_slot_lora[sid].n_packs;
    if (n_packs == 0) return;

    const float* x_row = d_x + static_cast<size_t>(b) * x_stride;
    const int n_vec = in_f >> 3;
    const float4* x_vec = reinterpret_cast<const float4*>(x_row);
    const int tail_start = n_vec << 3;

    for (uint32_t p = 0; p < n_packs; ++p) {
        const uint32_t pslot = d_slot_lora[sid].pack_slot[p];
        const size_t entry_idx = (static_cast<size_t>(pslot) * num_layers + layer_idx) * kLoraTargets + target_id;
        const LoraMatrixPairGpu e = d_pack_table[entry_idx];
        if (r >= static_cast<int>(e.rank) || e.A == nullptr) continue;

        const __half* a_row = e.A + static_cast<size_t>(r) * in_f;
        const uint4* a_vec = reinterpret_cast<const uint4*>(a_row);
        float sum = 0.0f;

        for (int i = lane_id; i < n_vec; i += 32) {
            uint4 av = __ldg(a_vec + i);
            float4 xv0 = x_vec[2 * i];
            float4 xv1 = x_vec[2 * i + 1];

            __half2 h0 = *reinterpret_cast<const __half2*>(&av.x);
            __half2 h1 = *reinterpret_cast<const __half2*>(&av.y);
            __half2 h2 = *reinterpret_cast<const __half2*>(&av.z);
            __half2 h3 = *reinterpret_cast<const __half2*>(&av.w);

            float2 f0 = __half22float2(h0);
            float2 f1 = __half22float2(h1);
            float2 f2 = __half22float2(h2);
            float2 f3 = __half22float2(h3);

            sum = fmaf(f0.x, xv0.x, sum);
            sum = fmaf(f0.y, xv0.y, sum);
            sum = fmaf(f1.x, xv0.z, sum);
            sum = fmaf(f1.y, xv0.w, sum);
            sum = fmaf(f2.x, xv1.x, sum);
            sum = fmaf(f2.y, xv1.y, sum);
            sum = fmaf(f3.x, xv1.z, sum);
            sum = fmaf(f3.y, xv1.w, sum);
        }

        for (int i = tail_start + lane_id; i < in_f; i += 32) {
            sum = fmaf(__half2float(a_row[i]), x_row[i], sum);
        }

        sum = warp_reduce_sum(sum);
        if (lane_id == 0) {
            d_lora_mid_b[(static_cast<size_t>(b) * kLoraMaxActive + p) * kLoraMaxRank + r] = sum;
        }
    }
}

// Stage B (vectorized half2/float2 + shared s_mid): 2 output rows per thread
// grid = (((out_f / 2) + 255) / 256, batch_m), block = 256
__global__ void k_lora_stage_b_batch_vec2(
    float* __restrict__ d_y,
    int y_stride,
    const LoraMatrixPairGpu* __restrict__ d_pack_table,
    const SlotLoraDescGpu* __restrict__ d_slot_lora,
    const uint32_t* __restrict__ d_slot_ids_or_null,
    uint32_t fixed_slot_id,
    const float* __restrict__ d_lora_mid_b,
    int num_layers,
    int layer_idx,
    int target_id,
    int out_f,
    int dst_off,
    int mlp_interleave_blk) {
    const int b = blockIdx.y;
    const uint32_t sid = (d_slot_ids_or_null != nullptr) ? d_slot_ids_or_null[b] : fixed_slot_id;
    const uint32_t n_packs = d_slot_lora[sid].n_packs;
    if (n_packs == 0) return;

    __shared__ float s_mid[kLoraMaxActive * kLoraMaxRank];
    const int tid = threadIdx.x;
    // Cooperatively load mid[b, 0..3, 0..63] (256 floats == blockDim.x!)
    s_mid[tid] = d_lora_mid_b[static_cast<size_t>(b) * (kLoraMaxActive * kLoraMaxRank) + tid];
    __syncthreads();

    const int pair_idx = blockIdx.x * 256 + tid;
    const int row0 = pair_idx * 2;
    if (row0 >= out_f) return;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t p = 0; p < n_packs; ++p) {
        const uint32_t pslot = d_slot_lora[sid].pack_slot[p];
        const float w = d_slot_lora[sid].weight[p];
        const size_t entry_idx = (static_cast<size_t>(pslot) * num_layers + layer_idx) * kLoraTargets + target_id;
        const LoraMatrixPairGpu e = d_pack_table[entry_idx];
        if (e.rank == 0 || e.B_T == nullptr) continue;

        const float* mid = s_mid + p * kLoraMaxRank;
        float sub0 = 0.0f;
        float sub1 = 0.0f;
        const int rank = static_cast<int>(e.rank);
        const __half2* bt_h2 = reinterpret_cast<const __half2*>(e.B_T);
        const int out_h2 = out_f >> 1;
        for (int r = 0; r < rank; ++r) {
            float m = mid[r];
            __half2 hv = __ldg(bt_h2 + static_cast<size_t>(r) * out_h2 + pair_idx);
            float2 fv = __half22float2(hv);
            sub0 = fmaf(fv.x, m, sub0);
            sub1 = fmaf(fv.y, m, sub1);
        }
        acc0 = fmaf(w, sub0, acc0);
        acc1 = fmaf(w, sub1, acc1);
    }

    int dst_row0 = dst_off + row0;
    if (target_id == 7 && mlp_interleave_blk > 0) {
        dst_row0 = (row0 / mlp_interleave_blk) * (2 * mlp_interleave_blk) + (row0 % mlp_interleave_blk);
    } else if (target_id == 8 && mlp_interleave_blk > 0) {
        dst_row0 = (row0 / mlp_interleave_blk) * (2 * mlp_interleave_blk) + mlp_interleave_blk + (row0 % mlp_interleave_blk);
    }

    float* y_ptr = d_y + static_cast<size_t>(b) * y_stride + dst_row0;
    float2 yv = *reinterpret_cast<float2*>(y_ptr);
    yv.x += acc0;
    yv.y += acc1;
    *reinterpret_cast<float2*>(y_ptr) = yv;
}

// Stage B scalar fallback for odd out_f / unaligned dst_off
__global__ void k_lora_stage_b_batch_scalar(
    float* __restrict__ d_y,
    int y_stride,
    const LoraMatrixPairGpu* __restrict__ d_pack_table,
    const SlotLoraDescGpu* __restrict__ d_slot_lora,
    const uint32_t* __restrict__ d_slot_ids_or_null,
    uint32_t fixed_slot_id,
    const float* __restrict__ d_lora_mid_b,
    int num_layers,
    int layer_idx,
    int target_id,
    int out_f,
    int dst_off,
    int mlp_interleave_blk) {
    const int row = blockIdx.x * 256 + threadIdx.x;
    if (row >= out_f) return;
    const int b = blockIdx.y;

    const uint32_t sid = (d_slot_ids_or_null != nullptr) ? d_slot_ids_or_null[b] : fixed_slot_id;
    const uint32_t n_packs = d_slot_lora[sid].n_packs;
    if (n_packs == 0) return;

    float acc = 0.0f;
    for (uint32_t p = 0; p < n_packs; ++p) {
        const uint32_t pslot = d_slot_lora[sid].pack_slot[p];
        const float w = d_slot_lora[sid].weight[p];
        const size_t entry_idx = (static_cast<size_t>(pslot) * num_layers + layer_idx) * kLoraTargets + target_id;
        const LoraMatrixPairGpu e = d_pack_table[entry_idx];
        if (e.rank == 0 || e.B_T == nullptr) continue;

        const float* mid = d_lora_mid_b + (static_cast<size_t>(b) * kLoraMaxActive + p) * kLoraMaxRank;
        float sub = 0.0f;
        const int rank = static_cast<int>(e.rank);
        for (int r = 0; r < rank; ++r) {
            sub = fmaf(__half2float(e.B_T[static_cast<size_t>(r) * out_f + row]), mid[r], sub);
        }
        acc = fmaf(w, sub, acc);
    }

    int dst_row = dst_off + row;
    if (target_id == 7 && mlp_interleave_blk > 0) {
        dst_row = (row / mlp_interleave_blk) * (2 * mlp_interleave_blk) + (row % mlp_interleave_blk);
    } else if (target_id == 8 && mlp_interleave_blk > 0) {
        dst_row = (row / mlp_interleave_blk) * (2 * mlp_interleave_blk) + mlp_interleave_blk + (row % mlp_interleave_blk);
    }

    d_y[static_cast<size_t>(b) * y_stride + dst_row] += acc;
}

} // namespace

void launch_transpose_fp16(const __half* d_src, __half* d_dst, int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    dim3 block(16, 16);
    dim3 grid((cols + 15) / 16, (rows + 15) / 16);
    k_transpose_fp16<<<grid, block, 0, stream>>>(d_src, d_dst, rows, cols);
}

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
    cudaStream_t stream) {
    if (max_rank <= 0 || batch_m <= 0 || out_f <= 0 || in_f <= 0) return;
    dim3 grid_a(static_cast<unsigned int>((max_rank + 7) / 8), static_cast<unsigned int>(batch_m));
    k_lora_stage_a_batch<<<grid_a, 256, 0, stream>>>(
        d_x, x_stride, d_pack_table, d_slot_lora, d_slot_ids_or_null, fixed_slot_id,
        d_lora_mid_b, num_layers, layer_idx, target_id, in_f, max_rank);

    const bool can_vec2 = ((out_f & 1) == 0) && ((dst_off & 1) == 0) &&
                          ((y_stride & 1) == 0) && ((mlp_interleave_blk & 1) == 0);
    if (can_vec2) {
        dim3 grid_b(static_cast<unsigned int>(((out_f >> 1) + 255) / 256), static_cast<unsigned int>(batch_m));
        k_lora_stage_b_batch_vec2<<<grid_b, 256, 0, stream>>>(
            d_y, y_stride, d_pack_table, d_slot_lora, d_slot_ids_or_null, fixed_slot_id,
            d_lora_mid_b, num_layers, layer_idx, target_id, out_f, dst_off, mlp_interleave_blk);
    } else {
        dim3 grid_b(static_cast<unsigned int>((out_f + 255) / 256), static_cast<unsigned int>(batch_m));
        k_lora_stage_b_batch_scalar<<<grid_b, 256, 0, stream>>>(
            d_y, y_stride, d_pack_table, d_slot_lora, d_slot_ids_or_null, fixed_slot_id,
            d_lora_mid_b, num_layers, layer_idx, target_id, out_f, dst_off, mlp_interleave_blk);
    }
}

} // namespace codi::cuda_kernels

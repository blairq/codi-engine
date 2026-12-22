// kernels/cuda/sk_lora_toolpack.cu — Super-Kernel 7: LoRA ToolPack (CODITP01) Zero-Spill Multi-Slot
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
// grid = (max_rank, 4, batch_m), block = 256 (8 warps)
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
    int in_f) {
    const int r = blockIdx.x;
    const uint32_t p = blockIdx.y;
    const int b = blockIdx.z;

    const uint32_t sid = (d_slot_ids_or_null != nullptr) ? d_slot_ids_or_null[b] : fixed_slot_id;
    const uint32_t n_packs = d_slot_lora[sid].n_packs;
    if (p >= n_packs) return;

    const uint32_t pslot = d_slot_lora[sid].pack_slot[p];
    const size_t entry_idx = (static_cast<size_t>(pslot) * num_layers + layer_idx) * kLoraTargets + target_id;
    const LoraMatrixPairGpu e = d_pack_table[entry_idx];
    if (r >= static_cast<int>(e.rank) || e.A == nullptr) return;

    const __half* a_row = e.A + static_cast<size_t>(r) * in_f;
    const float* x_row = d_x + static_cast<size_t>(b) * x_stride;

    const int tid = threadIdx.x;
    float sum = 0.0f;

    // Fast vectorized path: 8 FP16 (16B uint4) + 8 FP32 (2x float4) per iter
    const int n_vec = in_f >> 3;
    const uint4* a_vec = reinterpret_cast<const uint4*>(a_row);
    const float4* x_vec = reinterpret_cast<const float4*>(x_row);
    for (int i = tid; i < n_vec; i += 256) {
        uint4 av = a_vec[i];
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

    const int tail_start = n_vec << 3;
    for (int i = tail_start + tid; i < in_f; i += 256) {
        sum = fmaf(__half2float(a_row[i]), x_row[i], sum);
    }

    sum = warp_reduce_sum(sum);
    __shared__ float s_w[8];
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    if (lane_id == 0) s_w[warp_id] = sum;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane_id < 8) ? s_w[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane_id == 0) {
            d_lora_mid_b[(static_cast<size_t>(b) * kLoraMaxActive + p) * kLoraMaxRank + r] = val;
        }
    }
}

// Stage B: y[b, dst_row] += sum_p weight[p] * sum_r B_T[r, row] * mid[b, p, r]
// grid = ((out_f + 255) / 256, batch_m), block = 256
__global__ void k_lora_stage_b_batch(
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
    dim3 grid_a(static_cast<unsigned int>(max_rank), kLoraMaxActive, static_cast<unsigned int>(batch_m));
    k_lora_stage_a_batch<<<grid_a, 256, 0, stream>>>(
        d_x, x_stride, d_pack_table, d_slot_lora, d_slot_ids_or_null, fixed_slot_id,
        d_lora_mid_b, num_layers, layer_idx, target_id, in_f);

    dim3 grid_b(static_cast<unsigned int>((out_f + 255) / 256), static_cast<unsigned int>(batch_m));
    k_lora_stage_b_batch<<<grid_b, 256, 0, stream>>>(
        d_y, y_stride, d_pack_table, d_slot_lora, d_slot_ids_or_null, fixed_slot_id,
        d_lora_mid_b, num_layers, layer_idx, target_id, out_f, dst_off, mlp_interleave_blk);
}

} // namespace codi::cuda_kernels

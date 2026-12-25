// kernels/cuda/sk_mlp_swiglu_had.cu — Super-Kernel 5: SiLU(gate)*up + Hadamard H512/H_blk (M=1 y batcheado)
#include "common.cuh"

namespace codi::cuda_kernels {
namespace {

// grid = (intermediate_size / blk, batch_m), blockDim.x = min(blk, 512)
__global__ void k_mlp_swiglu_had(const float* __restrict__ gate_up,
                                 float* __restrict__ mlp_act,
                                 __half2* __restrict__ mlp_act_h2,
                                 int intermediate_size, int blk, bool do_hadamard) {
    extern __shared__ float s_act[];
    int b_idx = blockIdx.x;
    int m_idx = blockIdx.y;
    int tid = threadIdx.x;
    int bdim = blockDim.x;

    const float* g_ptr = gate_up + static_cast<size_t>(m_idx) * (2 * intermediate_size) + static_cast<size_t>(b_idx) * (2 * blk);
    const float* u_ptr = g_ptr + blk;

    for (int i = tid; i < blk; i += bdim) {
        s_act[i] = silu_f32(g_ptr[i]) * u_ptr[i];
    }
    __syncthreads();

    if (do_hadamard) {
        fwht_smem_norm(s_act, blk, tid, bdim);
    }

    float* out_ptr = mlp_act + static_cast<size_t>(m_idx) * intermediate_size + static_cast<size_t>(b_idx) * blk;
    for (int i = tid; i < blk; i += bdim) {
        out_ptr[i] = s_act[i];
    }
    if (mlp_act_h2 != nullptr && (blk & 1) == 0) {
        __half2* out_h2 = mlp_act_h2 + static_cast<size_t>(m_idx) * (intermediate_size >> 1) +
                          static_cast<size_t>(b_idx) * (blk >> 1);
        int half_blk = blk >> 1;
        for (int i = tid; i < half_blk; i += bdim) {
            out_h2[i] = __floats2half2_rn(s_act[i * 2], s_act[i * 2 + 1]);
        }
    }
}

__global__ void k_silu_mul(const float* __restrict__ gate,
                           const float* __restrict__ up,
                           float* __restrict__ out,
                           int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = silu_f32(gate[i]) * up[i];
    }
}

} // namespace

void launch_mlp_swiglu_had(const float* d_gate_up, float* d_mlp_act,
                           int intermediate_size, int had_down_block, cudaStream_t stream,
                           __half2* d_mlp_act_h2_or_null) {
    bool do_had = (had_down_block > 0 && (intermediate_size % had_down_block) == 0);
    int blk = do_had ? had_down_block : intermediate_size;
    int n_blk = intermediate_size / blk;
    int threads = (blk < 512) ? blk : 512;
    if (threads < 32) threads = 32;
    size_t smem_bytes = static_cast<size_t>(blk) * sizeof(float);
    dim3 grid(n_blk, 1);
    k_mlp_swiglu_had<<<grid, threads, smem_bytes, stream>>>(
        d_gate_up, d_mlp_act, d_mlp_act_h2_or_null, intermediate_size, blk, do_had);
}

void launch_mlp_swiglu_had_batch(const float* d_gate_up, float* d_mlp_act,
                                 int intermediate_size, int had_down_block, int batch_m, cudaStream_t stream) {
    bool do_had = (had_down_block > 0 && (intermediate_size % had_down_block) == 0);
    int blk = do_had ? had_down_block : intermediate_size;
    int n_blk = intermediate_size / blk;
    int threads = (blk < 512) ? blk : 512;
    if (threads < 32) threads = 32;
    size_t smem_bytes = static_cast<size_t>(blk) * sizeof(float);
    dim3 grid(n_blk, batch_m);
    k_mlp_swiglu_had<<<grid, threads, smem_bytes, stream>>>(
        d_gate_up, d_mlp_act, nullptr, intermediate_size, blk, do_had);
}

void launch_silu_mul(const float* d_gate, const float* d_up, float* d_out, int n, cudaStream_t stream) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    k_silu_mul<<<blocks, threads, 0, stream>>>(d_gate, d_up, d_out, n);
}

} // namespace codi::cuda_kernels

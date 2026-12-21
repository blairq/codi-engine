// kernels/cuda/sk_mlp_swiglu_had.cu — Super-Kernel 5: SiLU(gate)*up + Hadamard H512/H_blk en smem
#include "common.cuh"

namespace codi::cuda_kernels {
namespace {

// grid = intermediate_size / blk, blockDim.x = min(blk, 512)
// d_gate_up tiene layout intercalado por bloque: [gate_blk0(blk); up_blk0(blk); gate_blk1(blk); up_blk1(blk); ...]
__global__ void k_mlp_swiglu_had(const float* __restrict__ gate_up,
                                 float* __restrict__ mlp_act,
                                 int blk, bool do_hadamard) {
    extern __shared__ float s_act[];
    int b_idx = blockIdx.x;
    int tid = threadIdx.x;
    int bdim = blockDim.x;

    const float* g_ptr = gate_up + static_cast<size_t>(b_idx) * (2 * blk);
    const float* u_ptr = g_ptr + blk;

    for (int i = tid; i < blk; i += bdim) {
        s_act[i] = silu_f32(g_ptr[i]) * u_ptr[i];
    }
    __syncthreads();

    if (do_hadamard) {
        fwht_smem_norm(s_act, blk, tid, bdim);
    }

    float* out_ptr = mlp_act + static_cast<size_t>(b_idx) * blk;
    for (int i = tid; i < blk; i += bdim) {
        out_ptr[i] = s_act[i];
    }
}

} // namespace

void launch_mlp_swiglu_had(const float* d_gate_up, float* d_mlp_act,
                           int intermediate_size, int had_down_block, cudaStream_t stream) {
    bool do_had = (had_down_block > 0 && (intermediate_size % had_down_block) == 0);
    int blk = do_had ? had_down_block : intermediate_size;
    int n_blk = intermediate_size / blk;
    int threads = (blk < 512) ? blk : 512;
    if (threads < 32) threads = 32;
    size_t smem_bytes = static_cast<size_t>(blk) * sizeof(float);
    k_mlp_swiglu_had<<<n_blk, threads, smem_bytes, stream>>>(d_gate_up, d_mlp_act, blk, do_had);
}

} // namespace codi::cuda_kernels

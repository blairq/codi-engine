// kernels/cuda/sk_codi_bridge.cu — Super-Kernel 6A: Puente Kronecker CODI exacto (H20 asimétrica!) + inc cur_pos
#include "common.cuh"

namespace codi::cuda_kernels {
namespace {

// 1 bloque (256 hilos): calcula ((rrms(x) @ Q_res^T) * gamma_final) @ Q_res en smem
// Como Q_res = diag(s) @ (H_outer ⊗ H_inner) y diag(s)^2 = I, el signo se cancela exactamente:
//   1) x_norm = rrms(x)
//   2) Des-rotar: Y = H_outer @ (X @ H_inner)   (note H_outer NO transpuesta)
//   3) Escalar:   V = Y * gamma_final
//   4) Re-rotar:  Z = (H_outer^T @ V) @ H_inner (note H_outer TRANSPUESTA)
__global__ void k_codi_bridge(float* __restrict__ x_res_base,
                              const float* __restrict__ h_outer,
                              const float* __restrict__ gamma_final,
                              int hidden_size, int h_outer_dim,
                              float eps, bool is_rotated) {
    float* x_res = x_res_base + static_cast<size_t>(blockIdx.x) * hidden_size;
    extern __shared__ float smem[];
    // smem: s_a[hidden_size], s_b[hidden_size], s_red[8]
    float* s_a = smem;
    float* s_b = smem + hidden_size;
    float* s_red = s_b + hidden_size;

    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = bdim >> 5;

    // 1. RMSNorm unitaria de x_res
    float sq = 0.0f;
    for (int i = tid; i < hidden_size; i += bdim) {
        float v = x_res[i];
        s_a[i] = v;
        sq += v * v;
    }
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_red[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < nwarps) ? s_red[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();
    float rrms = s_red[0];

    for (int i = tid; i < hidden_size; i += bdim) {
        s_a[i] *= rrms;
    }
    __syncthreads();

    if (!is_rotated) {
        for (int i = tid; i < hidden_size; i += bdim) {
            x_res[i] = (gamma_final != nullptr) ? (s_a[i] * gamma_final[i]) : s_a[i];
        }
        return;
    }

    if (h_outer_dim == 0) {
        // hidden_size es potencia de 2: Q_res = diag(s) @ H_D -> puente = ((x_norm @ H_D) * gamma) @ H_D
        fwht_smem_norm(s_a, hidden_size, tid, bdim);
        for (int i = tid; i < hidden_size; i += bdim) {
            s_a[i] *= gamma_final[i];
        }
        __syncthreads();
        fwht_smem_norm(s_a, hidden_size, tid, bdim);
        for (int i = tid; i < hidden_size; i += bdim) {
            x_res[i] = s_a[i];
        }
        return;
    }

    // Caso Kronecker: hidden_size = M * N (p.ej. 2560 = 20 * 128, o 160 = 20 * 8)
    int M = h_outer_dim;
    int N = hidden_size / M;

    // 2a. Aplicar H_inner a cada una de las M filas de largo N (en paralelo sobre todas las filas)
    for (int len = 1; len < N; len <<= 1) {
        int step = len << 1;
        int pairs_per_row = N >> 1;
        int total_pairs = M * pairs_per_row;
        for (int idx = tid; idx < total_pairs; idx += bdim) {
            int row = idx / pairs_per_row;
            int p = idx % pairs_per_row;
            int blk = p / len;
            int off = p % len;
            int i0 = row * N + blk * step + off;
            int i1 = i0 + len;
            float a = s_a[i0];
            float b = s_a[i1];
            s_a[i0] = a + b;
            s_a[i1] = a - b;
        }
        __syncthreads();
    }
    float inv_sqrt_n = rsqrtf(static_cast<float>(N));
    for (int i = tid; i < hidden_size; i += bdim) {
        s_a[i] *= inv_sqrt_n;
    }
    __syncthreads();

    // 2b. Des-rotación H_outer @ s_a (H_outer NO transpuesta!) y multiplicación por gamma_final
    for (int idx = tid; idx < hidden_size; idx += bdim) {
        int r = idx / N;
        int c = idx % N;
        float acc = 0.0f;
        const float* ho_row = h_outer + r * M;
        for (int k = 0; k < M; ++k) {
            acc = fmaf(ho_row[k], s_a[k * N + c], acc);
        }
        s_b[idx] = acc * gamma_final[idx];
    }
    __syncthreads();

    // 3a. Re-rotación H_outer^T @ s_b (H_outer TRANSPUESTA!)
    for (int idx = tid; idx < hidden_size; idx += bdim) {
        int r = idx / N;
        int c = idx % N;
        float acc = 0.0f;
        for (int k = 0; k < M; ++k) {
            acc = fmaf(h_outer[k * M + r], s_b[k * N + c], acc);
        }
        s_a[idx] = acc;
    }
    __syncthreads();

    // 3b. Aplicar H_inner a cada una de las M filas de largo N
    for (int len = 1; len < N; len <<= 1) {
        int step = len << 1;
        int pairs_per_row = N >> 1;
        int total_pairs = M * pairs_per_row;
        for (int idx = tid; idx < total_pairs; idx += bdim) {
            int row = idx / pairs_per_row;
            int p = idx % pairs_per_row;
            int blk = p / len;
            int off = p % len;
            int i0 = row * N + blk * step + off;
            int i1 = i0 + len;
            float a = s_a[i0];
            float b = s_a[i1];
            s_a[i0] = a + b;
            s_a[i1] = a - b;
        }
        __syncthreads();
    }
    for (int i = tid; i < hidden_size; i += bdim) {
        x_res[i] = s_a[i] * inv_sqrt_n;
    }
}

__global__ void k_increment_pos(int32_t* d_cur_pos) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        (*d_cur_pos) += 1;
    }
}

__global__ void k_increment_pos_multislot(int32_t* d_cur_pos_slots, const uint32_t* d_slot_ids, int batch_b) {
    int i = threadIdx.x;
    if (i < batch_b) {
        d_cur_pos_slots[d_slot_ids[i]] += 1;
    }
}

__global__ void k_gather_x_res_slots(const float* __restrict__ d_x_res_slots,
                                     const uint32_t* __restrict__ d_slot_ids,
                                     float* __restrict__ d_x_res_batch,
                                     int hidden_size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden_size) return;
    int b = blockIdx.y;
    uint32_t sid = d_slot_ids[b];
    d_x_res_batch[static_cast<size_t>(b) * hidden_size + i] =
        d_x_res_slots[static_cast<size_t>(sid) * hidden_size + i];
}

__global__ void k_scatter_x_res_slots(const float* __restrict__ d_x_res_batch,
                                      const uint32_t* __restrict__ d_slot_ids,
                                      float* __restrict__ d_x_res_slots,
                                      int hidden_size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden_size) return;
    int b = blockIdx.y;
    uint32_t sid = d_slot_ids[b];
    d_x_res_slots[static_cast<size_t>(sid) * hidden_size + i] =
        d_x_res_batch[static_cast<size_t>(b) * hidden_size + i];
}

__global__ void k_add_pos(int32_t* d_cur_pos, int32_t delta) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        (*d_cur_pos) += delta;
    }
}

__global__ void k_init_pos_range(const int32_t* d_cur_pos, int32_t* d_pos_arr, int batch_m) {
    int i = threadIdx.x;
    if (i < batch_m) {
        d_pos_arr[i] = (*d_cur_pos) + i;
    }
}

} // namespace

void launch_codi_bridge(float* d_x_res, const float* d_h_outer_or_null, const float* d_gamma_final,
                        int32_t* /*d_cur_pos*/, int hidden_size, int h_outer_dim,
                        float rms_norm_eps, bool is_rotated, cudaStream_t stream) {
    size_t smem_bytes = static_cast<size_t>(2 * hidden_size + 8) * sizeof(float);
    k_codi_bridge<<<1, 256, smem_bytes, stream>>>(
        d_x_res, d_h_outer_or_null, d_gamma_final, hidden_size, h_outer_dim, rms_norm_eps, is_rotated);
}

void launch_codi_bridge_batch(float* d_x_res_batch, const float* d_h_outer_or_null, const float* d_gamma_final,
                              int hidden_size, int h_outer_dim,
                              float rms_norm_eps, bool is_rotated, int batch_b, cudaStream_t stream) {
    size_t smem_bytes = static_cast<size_t>(2 * hidden_size + 8) * sizeof(float);
    k_codi_bridge<<<batch_b, 256, smem_bytes, stream>>>(
        d_x_res_batch, d_h_outer_or_null, d_gamma_final, hidden_size, h_outer_dim, rms_norm_eps, is_rotated);
}

void launch_gather_x_res_slots(const float* d_x_res_slots, const uint32_t* d_slot_ids,
                               float* d_x_res_batch, int hidden_size, int batch_b, cudaStream_t stream) {
    dim3 grid((hidden_size + 255) / 256, batch_b);
    k_gather_x_res_slots<<<grid, 256, 0, stream>>>(d_x_res_slots, d_slot_ids, d_x_res_batch, hidden_size);
}

void launch_scatter_x_res_slots(const float* d_x_res_batch, const uint32_t* d_slot_ids,
                                float* d_x_res_slots, int hidden_size, int batch_b, cudaStream_t stream) {
    dim3 grid((hidden_size + 255) / 256, batch_b);
    k_scatter_x_res_slots<<<grid, 256, 0, stream>>>(d_x_res_batch, d_slot_ids, d_x_res_slots, hidden_size);
}

void launch_increment_pos(int32_t* d_cur_pos, cudaStream_t stream) {
    k_increment_pos<<<1, 1, 0, stream>>>(d_cur_pos);
}

void launch_increment_pos_multislot(int32_t* d_cur_pos_slots, const uint32_t* d_slot_ids, int batch_b, cudaStream_t stream) {
    k_increment_pos_multislot<<<1, 32, 0, stream>>>(d_cur_pos_slots, d_slot_ids, batch_b);
}

void launch_add_pos(int32_t* d_cur_pos, int32_t delta, cudaStream_t stream) {
    k_add_pos<<<1, 1, 0, stream>>>(d_cur_pos, delta);
}

void launch_init_pos_range(const int32_t* d_cur_pos, int32_t* d_pos_arr, int batch_m, cudaStream_t stream) {
    k_init_pos_range<<<1, 32, 0, stream>>>(d_cur_pos, d_pos_arr, batch_m);
}

} // namespace codi::cuda_kernels

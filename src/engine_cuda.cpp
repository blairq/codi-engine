// src/engine_cuda.cpp — Runtime C++20 CUDA (sm_86) con CUDA Graph Persistente y cero syncs en CODI K=4
#include "bacodi_mmap.hpp"
#include "codi/c_api.h"
#include "codi/engine.hpp"
#include "codi/toolpack.hpp"
#include "common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace codi {

namespace {

#define CUDA_CHECK(call)                                                                          \
    do {                                                                                          \
        cudaError_t _e = (call);                                                                  \
        if (_e != cudaSuccess) {                                                                  \
            if (err_out) *err_out = std::string("CUDA error: ") + cudaGetErrorString(_e);         \
            return false;                                                                         \
        }                                                                                         \
    } while (0)

uint32_t parse_env_u32(const char* name, uint32_t def_val, uint32_t lo, uint32_t hi) {
    const char* raw = std::getenv(name);
    if (!raw || raw[0] == '\0') return def_val;
    char* end = nullptr;
    unsigned long v = std::strtoul(raw, &end, 10);
    if (end == raw) return def_val;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return static_cast<uint32_t>(v);
}

struct GpuTensor {
    void* data = nullptr;
    __half* scales = nullptr;
    float* bias = nullptr;
    fmt::Dtype dtype = fmt::Dtype::FP32;
    uint32_t out_f = 0;
    uint32_t in_f = 0;
    uint64_t bytes = 0;
};

struct GdnLayerGpu {
    GpuTensor w_qkvz;
    GpuTensor w_ab;
    GpuTensor w_out;
    float* conv_w = nullptr;
    float* conv_b = nullptr;
    float* A_log = nullptr;
    float* dt_bias = nullptr;
    float* norm_w = nullptr;

    // Estado de trabajo en VRAM (FP32)
    float* conv_state = nullptr;      // [conv_dim, K-1]
    float* recurrent_state = nullptr; // [Hv, Dk, Dv]
    // Backup pre-alojado para rollback O(1) en verify_tokens especulativo (sin re-correr GEMMs ni QSA!)
    float* bak_conv_state = nullptr;
    float* bak_recurrent_state = nullptr;
    float* bak_qkvz = nullptr;        // [kPrefillTile, qkvz_out]
    float* bak_ab = nullptr;          // [kPrefillTile, 2 * Hv]
    // Copia maestra de solo lectura del snapshot de prefijo (si existe)
    float* snap_conv_state = nullptr;
    float* snap_recurrent_state = nullptr;
    size_t conv_state_elems = 0;
    size_t recurrent_state_elems = 0;
    size_t conv_state_bytes = 0;
    size_t recurrent_state_bytes = 0;
};

struct AttnLayerGpu {
    GpuTensor w_qkvg;
    GpuTensor w_o;
    float* q_norm_w = nullptr;
    float* k_norm_w = nullptr;

    // KV-cache de trabajo [max_slots, max_ctx, Hkv, D] (INT8 o FP32) + escalas [max_slots, max_ctx, Hkv]
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    __half* k_scales = nullptr;
    __half* v_scales = nullptr;
    size_t kv_slot_elems = 0;
    size_t kv_slot_bytes = 0;
    size_t scale_slot_elems = 0;
    size_t scale_slot_bytes = 0;

    // Copia maestra del snapshot de prefijo (primeros prefix_num_tokens)
    void* snap_k_cache = nullptr;
    void* snap_v_cache = nullptr;
    __half* snap_k_scales = nullptr;
    __half* snap_v_scales = nullptr;
    size_t snap_kv_bytes = 0;
    size_t snap_scale_bytes = 0;
};

struct MlpLayerGpu {
    GpuTensor w_gate_up;
    GpuTensor w_down;
};

struct LayerGpu {
    bool is_full_attn = false;
    float* in_norm_w = nullptr;
    float* post_norm_w = nullptr;
    GdnLayerGpu gdn;
    AttnLayerGpu attn;
    MlpLayerGpu mlp;
};

// Workspace pre-alojado en VRAM (100% FP32 en residual/activaciones + x_norm_h2 + buffers batcheados M<=kPrefillTile)
struct CodiGpuWorkspace {
    float* x_res = nullptr;           // [D]
    float* x_norm = nullptr;          // [D]
    __half2* x_norm_h2 = nullptr;     // [D/2] pre-convertido por k_rmsnorm_f32
    float* proj_buf = nullptr;        // [max(conv_dim+val_dim, qkvg_out, 2*inter)]
    float* ab_buf = nullptr;          // [2 * num_v_heads]
    float* conv_scratch = nullptr;    // [conv_dim]
    float* gdn_out = nullptr;         // [val_dim]
    __half2* gdn_out_h2 = nullptr;    // [val_dim/2] pre-convertido por k_gdn_norm_gate_had
    float* q_work = nullptr;          // [Hq * head_dim]
    float* gate_buf = nullptr;        // [Hq * head_dim]
    float* attn_part_o = nullptr;     // [Hq * kQsaNumSplits * head_dim]
    float* attn_part_ml = nullptr;    // [Hq * kQsaNumSplits * 2]
    float* attn_out = nullptr;        // [Hq * head_dim]
    __half2* attn_out_h2 = nullptr;   // [Hq * head_dim / 2] pre-convertido por k_qsa_reduce_gate_had
    float* mlp_act = nullptr;         // [inter]
    __half2* mlp_act_h2 = nullptr;    // [inter/2] pre-convertido por k_mlp_swiglu_had
    float* logits = nullptr;          // [V_act]
    float* argmax_vals = nullptr;     // [kPrefillTile * 64]
    uint32_t* argmax_idxs = nullptr;  // [kPrefillTile * 64]
    float* d_ent_max = nullptr;       // [64] entropía GPU stage1
    float* d_ent_z = nullptr;         // [64]
    float* d_ent_s = nullptr;         // [64]
    uint32_t* d_ent_nan = nullptr;    // [64]
    float* d_ent_out = nullptr;       // [4] [H_exact, logit_max, has_nan, pad]
    int32_t* d_cur_pos = nullptr;     // [max_slots] en GPU (permite CUDA Graph persistente!)
    int32_t* d_slot_prefix_len = nullptr; // [max_slots] en GPU (0 o prefix_num_tokens para Prefix KV Zero-Copy!)
    uint32_t* d_in_token = nullptr;   // [1] en GPU
    uint32_t* d_out_token = nullptr;  // [1] en GPU
    float* d_x_mid = nullptr;         // [D] captura en GPU tras slot_x_mid_layer (slot 0)

    // Buffers batcheados para Prefill (M <= kPrefillTile = 16, ~14 MB totales)
    float* x_res_b = nullptr;         // [M, D]
    float* x_norm_b = nullptr;        // [M, D]
    float* proj_buf_b = nullptr;      // [M, max_proj]
    float* ab_buf_b = nullptr;        // [M, 2 * Hv]
    float* conv_scratch_b = nullptr;  // [M, conv_dim]
    float* gdn_out_b = nullptr;       // [M, val_dim]
    float* q_work_b = nullptr;        // [M, q_dim]
    float* gate_buf_b = nullptr;      // [M, q_dim]
    float* attn_part_o_b = nullptr;   // [M, Hq * kQsaNumSplits * head_dim]
    float* attn_part_ml_b = nullptr;  // [M, Hq * kQsaNumSplits * 2]
    float* attn_out_b = nullptr;      // [M, q_dim]
    float* mlp_act_b = nullptr;       // [M, inter]
    float* logits_b = nullptr;        // [M, V_act] para verify_tokens
    uint32_t* d_in_tokens_b = nullptr;// [M]
    uint32_t* d_slot_ids_b = nullptr; // [M] para decode_batch / run_codi_batch
    int32_t* d_pos_b = nullptr;       // [M]
    int32_t* d_pos_bak = nullptr;     // [1] backup de d_cur_pos para verify_tokens
    uint32_t* d_verify_preds = nullptr;// [M] predicciones argmax en verify_tokens / batch

    // Buffers Tool Tree / LoRA (.toolpack CODITP01)
    cuda_kernels::LoraMatrixPairGpu* d_pack_table = nullptr; // [64 * num_layers * 12]
    cuda_kernels::SlotLoraDescGpu*   d_slot_lora  = nullptr; // [kMaxSupportedSlots]
    float*                           d_lora_mid_b = nullptr; // [kPrefillTile * 4 * 64]
};

struct CodiMtpHeader {
    char     magic[8];     // "CODIMTP1"
    uint32_t version;      // 1
    uint32_t hidden_size;  // D (ej. 2560)
    uint32_t inter_size;   // I (ej. 2560)
    uint32_t flags;        // 0 (pesos lineales FP16 [out, in], normas FP32 [D])
    float    rms_eps;      // 1e-6f
    uint8_t  reserved[36];
};
static_assert(sizeof(CodiMtpHeader) == 64);

struct MtpGpu {
    bool loaded = false;
    uint32_t hidden_size = 0;
    uint32_t inter_size = 0;
    float rms_eps = 1e-6f;
    // Pesos en VRAM
    float* norm_h = nullptr;
    float* norm_e = nullptr;
    void*  fc_fuse = nullptr;  // FP16 [D, 2*D]
    float* norm_ffn = nullptr;
    void*  w_gate = nullptr;   // FP16 [I, D]
    void*  w_up = nullptr;     // FP16 [I, D]
    void*  w_down = nullptr;   // FP16 [D, I]
    float* norm_out = nullptr;
    // Scratch exclusivo MTP (nunca modifica x_res ni GDN/KV del slot 0)
    float* h_cur = nullptr;    // [D]
    float* e = nullptr;        // [D]
    float* cat = nullptr;      // [2*D]
    float* u = nullptr;        // [D]
    float* gate = nullptr;     // [I]
    float* up = nullptr;       // [I]
    float* act = nullptr;      // [I]
    float* logits = nullptr;   // [V_act]
    uint32_t* d_tok = nullptr;        // [1]
    uint32_t* d_out_tokens = nullptr; // [8]
    std::vector<void*> allocs;
};

} // namespace

struct Engine::Impl {
    EngineConfig cfg;
    BacodiMmap file;
    int device_index = 0;
    cudaStream_t stream = nullptr;

    std::vector<void*> gpu_allocs;
    std::vector<void*> slot_allocs;
    std::vector<LayerGpu> layers;
    GpuTensor embed_tokens;
    GpuTensor lm_head;
    float* d_norm_w = nullptr;
    float* d_h_outer = nullptr;
    float* d_gamma_final = nullptr;
    uint32_t* d_act_to_orig = nullptr;
    int32_t* d_orig_to_act = nullptr;
    uint32_t embed_fallback_act_id = 0;
    CodiGpuWorkspace ws{};
    MtpGpu mtp{};
    std::string mtp_path_loaded;

    bool is_rotated = false;
    bool has_pruned_lm_head = false;
    bool has_prefix_snapshot = false;
    uint32_t max_ctx = 4096;
    uint32_t slot_kv_cap = 2048;
    uint32_t max_slots = 1;
    static constexpr uint32_t kMaxSupportedSlots = 32;
    uint32_t had_down_block = 0;
    uint32_t had_o_block = 0;
    uint32_t had_out_block = 0;
    uint32_t h_outer_dim = 0;
    uint32_t rotary_dim = 0;

    uint64_t vram_weights_bytes = 0;
    uint64_t vram_state_bytes = 0;
    uint64_t vram_slot_bytes = 0;
    uint64_t vram_reserve_bytes = 1536ull * 1024ull * 1024ull;
    const float* last_logits_ptr = nullptr;
    bool slot0_x_mid_on_gpu = false;
    std::atomic<bool> processing{false};
    bool hibernated = false;

    // CUDA Graphs persistentes
    cudaGraph_t codi_graph = nullptr;
    cudaGraphExec_t codi_graph_exec = nullptr;
    uint32_t codi_graph_k = 0;

    cudaGraph_t codi_step_graph = nullptr;
    cudaGraphExec_t codi_step_graph_exec = nullptr;
    uint32_t codi_step_graph_k = 0;

    cudaGraph_t decode_graph = nullptr;
    cudaGraphExec_t decode_graph_exec = nullptr;

    cudaGraph_t prefill_1_graph = nullptr;
    cudaGraphExec_t prefill_1_graph_exec = nullptr;

    cudaGraph_t prefill_chunk_graphs[cuda_kernels::kPrefillTile + 1]{};
    cudaGraphExec_t prefill_chunk_graph_execs[cuda_kernels::kPrefillTile + 1]{};

    cudaGraph_t verify_graphs[cuda_kernels::kPrefillTile + 1]{};
    cudaGraphExec_t verify_graph_execs[cuda_kernels::kPrefillTile + 1]{};

    cudaGraph_t decode_batch_graphs[cuda_kernels::kPrefillTile + 1]{};
    cudaGraphExec_t decode_batch_graph_execs[cuda_kernels::kPrefillTile + 1]{};

    // CUDA Graphs gemelos con LoRA activo (0 overhead en los grafos base cuando n_packs == 0!)
    cudaGraph_t codi_graph_lora = nullptr;
    cudaGraphExec_t codi_graph_lora_exec = nullptr;
    uint32_t codi_graph_lora_k = 0;

    cudaGraph_t codi_step_graph_lora = nullptr;
    cudaGraphExec_t codi_step_graph_lora_exec = nullptr;
    uint32_t codi_step_graph_lora_k = 0;

    // Split CUDA Graphs para step_codi_mid_route en slot 0 (0 lanzamientos eager!)
    cudaGraph_t mid_route_pre_graph = nullptr;
    cudaGraphExec_t mid_route_pre_graph_exec = nullptr;
    uint32_t mid_route_pre_rl = 0;

    cudaGraph_t mid_route_post_graph = nullptr;
    cudaGraphExec_t mid_route_post_graph_exec = nullptr;
    uint32_t mid_route_post_rl = 0;

    cudaGraph_t mid_route_post_graph_lora = nullptr;
    cudaGraphExec_t mid_route_post_graph_lora_exec = nullptr;
    uint32_t mid_route_post_lora_rl = 0;

    cudaGraph_t decode_graph_lora = nullptr;
    cudaGraphExec_t decode_graph_lora_exec = nullptr;

    cudaGraph_t verify_graphs_lora[cuda_kernels::kPrefillTile + 1]{};
    cudaGraphExec_t verify_graph_lora_execs[cuda_kernels::kPrefillTile + 1]{};

    cudaGraph_t decode_batch_graphs_lora[cuda_kernels::kPrefillTile + 1]{};
    cudaGraphExec_t decode_batch_graph_lora_execs[cuda_kernels::kPrefillTile + 1]{};

    // Registro Tool Tree / Hot-Plug .toolpack (hasta 64 packs)
    struct LoadedToolpackGpu {
        bool active = false;
        uint32_t pack_id = 0;
        uint32_t pack_slot = 0;
        codi::tp::ToolpackFile file;
        void* d_weights_blob = nullptr;
        uint64_t vram_bytes = 0;
        std::vector<uint16_t> site_rank; // [num_layers * 12]
    };
    struct HibernatedToolpack {
        uint32_t pack_id = 0;
        std::string path;
    };
    std::array<LoadedToolpackGpu, codi::tp::MAX_LOADED_TOOLPACKS> toolpacks{};
    uint32_t next_pack_id = 1;
    std::vector<uint16_t> max_rank_per_site; // [num_layers * 12]
    std::vector<cuda_kernels::SlotLoraDescGpu> host_slot_lora;
    std::vector<float> slot_last_top_conf;
    std::vector<float> slot_last_prose_score;
    std::vector<std::vector<float>> slot_x_mid;
    uint32_t slot_x_mid_layer = 0;
    codi::tp::RouterConfigInternal router_cfg{};
    codi::tp::MlpRouterTree mlp_router{};
    std::vector<HibernatedToolpack> hibernated_toolpacks;
    std::string hibernated_mtp_path;

    // Session Prefix Snapshot Cache (Host RAM LRU, 0 VRAM extra)
    struct HostSlotSnapshot {
        uint64_t state_id = 0;
        int32_t cur_pos = 0;
        int32_t prefix_len = 0;
        int32_t kv_tokens = 0;
        std::vector<float> x_res;
        struct GdnSnap {
            std::vector<float> conv;
            std::vector<float> rec;
        };
        struct KvSnap {
            std::vector<uint8_t> k_raw;
            std::vector<uint8_t> v_raw;
            std::vector<uint16_t> k_sc;
            std::vector<uint16_t> v_sc;
        };
        std::vector<GdnSnap> gdn_layers;
        std::vector<KvSnap> attn_layers;
        size_t total_bytes = 0;
    };
    std::deque<HostSlotSnapshot> slot_snapshots;
    uint64_t next_snapshot_id = 1;
    size_t snapshot_total_bytes = 0;
    static constexpr size_t kMaxSnapshots = 8;
    size_t max_snapshot_bytes = 512ull * 1024ull * 1024ull;

    ~Impl() {
        release_gpu_resources();
    }

    void* gpu_alloc(size_t bytes, bool is_state, std::string* err_out) {
        if (bytes == 0) return nullptr;
        void* ptr = nullptr;
        cudaError_t e = cudaMalloc(&ptr, bytes);
        if (e != cudaSuccess) {
            if (err_out) *err_out = std::string("cudaMalloc failed: ") + cudaGetErrorString(e);
            return nullptr;
        }
        gpu_allocs.push_back(ptr);
        if (is_state) vram_state_bytes += bytes;
        else          vram_weights_bytes += bytes;
        return ptr;
    }

    void* gpu_slot_alloc(size_t bytes, std::string* err_out) {
        if (bytes == 0) return nullptr;
        void* ptr = nullptr;
        cudaError_t e = cudaMalloc(&ptr, bytes);
        if (e != cudaSuccess) {
            if (err_out) *err_out = std::string("cudaMalloc (slot) failed: ") + cudaGetErrorString(e);
            return nullptr;
        }
        slot_allocs.push_back(ptr);
        vram_slot_bytes += bytes;
        vram_state_bytes += bytes;
        return ptr;
    }

    void release_slot_allocs() {
        destroy_graphs();
        if (stream) cudaStreamSynchronize(stream);
        for (void* p : slot_allocs) {
            cudaFree(p);
        }
        slot_allocs.clear();
        vram_state_bytes -= vram_slot_bytes;
        vram_slot_bytes = 0;
        ws.x_res = nullptr;
        ws.d_cur_pos = nullptr;
        ws.d_slot_prefix_len = nullptr;
        for (auto& lg : layers) {
            lg.gdn.conv_state = nullptr;
            lg.gdn.recurrent_state = nullptr;
            lg.attn.k_cache = nullptr;
            lg.attn.v_cache = nullptr;
            lg.attn.k_scales = nullptr;
            lg.attn.v_scales = nullptr;
        }
    }

    void* upload_bytes(const void* src, size_t bytes, bool is_state, std::string* err_out) {
        void* dst = gpu_alloc(bytes, is_state, err_out);
        if (!dst) return nullptr;
        cudaError_t e = cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            if (err_out) *err_out = std::string("cudaMemcpy H2D failed: ") + cudaGetErrorString(e);
            return nullptr;
        }
        return dst;
    }

    bool upload_named_tensor(const std::string& name, GpuTensor& out, std::string* err_out) {
        const auto* te = file.find_tensor(name);
        if (!te) {
            if (err_out) *err_out = "Missing tensor in .bacodi: " + name;
            return false;
        }
        out.dtype = te->dtype;
        out.out_f = te->shape[0];
        out.in_f = (te->ndim >= 2) ? te->shape[1] : 1;
        out.bytes = te->data_bytes;
        if (te->dtype == fmt::Dtype::W4_SYM_G32 || te->dtype == fmt::Dtype::W4_SYM_G64) {
            const auto* se = file.find_scale_tensor(*te);
            if (!se) {
                if (err_out) *err_out = "Missing scale tensor for W4: " + name;
                return false;
            }
            // Subir a staging temporal y repacking en GPU (<3 ms) a layout transpuesto por warp (32 filas/warp)
            uint8_t* d_tmp_w = nullptr;
            __half* d_tmp_s = nullptr;
            if (cudaMalloc(&d_tmp_w, te->data_bytes) != cudaSuccess ||
                cudaMalloc(&d_tmp_s, se->data_bytes) != cudaSuccess) {
                if (d_tmp_w) cudaFree(d_tmp_w);
                if (d_tmp_s) cudaFree(d_tmp_s);
                if (err_out) *err_out = "cudaMalloc staging failed for " + name;
                return false;
            }
            cudaMemcpyAsync(d_tmp_w, file.tensor_data(*te), te->data_bytes, cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_tmp_s, file.tensor_data(*se), se->data_bytes, cudaMemcpyHostToDevice, stream);
            out.data = gpu_alloc(te->data_bytes, false, err_out);
            out.scales = static_cast<__half*>(gpu_alloc(se->data_bytes, false, err_out));
            if (!out.data || !out.scales) { cudaFree(d_tmp_w); cudaFree(d_tmp_s); return false; }
            int gs = (te->dtype == fmt::Dtype::W4_SYM_G32) ? 32 : 64;
            cuda_kernels::launch_repack_w4_for_gpu(
                d_tmp_w, d_tmp_s, static_cast<uint32_t*>(out.data), out.scales,
                static_cast<int>(out.out_f), static_cast<int>(out.in_f), gs, stream);
            cudaStreamSynchronize(stream);
            cudaFree(d_tmp_w);
            cudaFree(d_tmp_s);
        } else {
            out.data = upload_bytes(file.tensor_data(*te), te->data_bytes, false, err_out);
            if (!out.data) return false;
            const auto* se = file.find_scale_tensor(*te);
            if (se) {
                out.scales = static_cast<__half*>(upload_bytes(file.tensor_data(*se), se->data_bytes, false, err_out));
                if (!out.scales) return false;
            }
        }
        const auto* be = file.find_tensor(name + ".bias");
        if (be) {
            out.bias = static_cast<float*>(upload_bytes(file.tensor_data(*be), be->data_bytes, false, err_out));
            if (!out.bias) return false;
        }
        return true;
    }

    float* upload_f32_opt(const std::string& name, bool required, std::string* err_out) {
        const auto* te = file.find_tensor(name);
        if (!te) {
            if (required && err_out) *err_out = "Missing f32 tensor: " + name;
            return nullptr;
        }
        return static_cast<float*>(upload_bytes(file.tensor_data(*te), te->data_bytes, false, err_out));
    }

    void destroy_lora_graphs() {
        if (codi_graph_lora_exec) { cudaGraphExecDestroy(codi_graph_lora_exec); codi_graph_lora_exec = nullptr; }
        if (codi_graph_lora) { cudaGraphDestroy(codi_graph_lora); codi_graph_lora = nullptr; }
        codi_graph_lora_k = 0;
        if (codi_step_graph_lora_exec) { cudaGraphExecDestroy(codi_step_graph_lora_exec); codi_step_graph_lora_exec = nullptr; }
        if (codi_step_graph_lora) { cudaGraphDestroy(codi_step_graph_lora); codi_step_graph_lora = nullptr; }
        codi_step_graph_lora_k = 0;
        if (mid_route_post_graph_lora_exec) { cudaGraphExecDestroy(mid_route_post_graph_lora_exec); mid_route_post_graph_lora_exec = nullptr; }
        if (mid_route_post_graph_lora) { cudaGraphDestroy(mid_route_post_graph_lora); mid_route_post_graph_lora = nullptr; }
        mid_route_post_lora_rl = 0;
        if (decode_graph_lora_exec) { cudaGraphExecDestroy(decode_graph_lora_exec); decode_graph_lora_exec = nullptr; }
        if (decode_graph_lora) { cudaGraphDestroy(decode_graph_lora); decode_graph_lora = nullptr; }
        for (int m = 0; m <= cuda_kernels::kPrefillTile; ++m) {
            if (verify_graph_lora_execs[m]) { cudaGraphExecDestroy(verify_graph_lora_execs[m]); verify_graph_lora_execs[m] = nullptr; }
            if (verify_graphs_lora[m]) { cudaGraphDestroy(verify_graphs_lora[m]); verify_graphs_lora[m] = nullptr; }
            if (decode_batch_graph_lora_execs[m]) { cudaGraphExecDestroy(decode_batch_graph_lora_execs[m]); decode_batch_graph_lora_execs[m] = nullptr; }
            if (decode_batch_graphs_lora[m]) { cudaGraphDestroy(decode_batch_graphs_lora[m]); decode_batch_graphs_lora[m] = nullptr; }
        }
    }

    void destroy_graphs() {
        if (codi_graph_exec) { cudaGraphExecDestroy(codi_graph_exec); codi_graph_exec = nullptr; }
        if (codi_graph) { cudaGraphDestroy(codi_graph); codi_graph = nullptr; }
        codi_graph_k = 0;
        if (codi_step_graph_exec) { cudaGraphExecDestroy(codi_step_graph_exec); codi_step_graph_exec = nullptr; }
        if (codi_step_graph) { cudaGraphDestroy(codi_step_graph); codi_step_graph = nullptr; }
        codi_step_graph_k = 0;
        if (mid_route_pre_graph_exec) { cudaGraphExecDestroy(mid_route_pre_graph_exec); mid_route_pre_graph_exec = nullptr; }
        if (mid_route_pre_graph) { cudaGraphDestroy(mid_route_pre_graph); mid_route_pre_graph = nullptr; }
        mid_route_pre_rl = 0;
        if (mid_route_post_graph_exec) { cudaGraphExecDestroy(mid_route_post_graph_exec); mid_route_post_graph_exec = nullptr; }
        if (mid_route_post_graph) { cudaGraphDestroy(mid_route_post_graph); mid_route_post_graph = nullptr; }
        mid_route_post_rl = 0;
        if (decode_graph_exec) { cudaGraphExecDestroy(decode_graph_exec); decode_graph_exec = nullptr; }
        if (decode_graph) { cudaGraphDestroy(decode_graph); decode_graph = nullptr; }
        if (prefill_1_graph_exec) { cudaGraphExecDestroy(prefill_1_graph_exec); prefill_1_graph_exec = nullptr; }
        if (prefill_1_graph) { cudaGraphDestroy(prefill_1_graph); prefill_1_graph = nullptr; }
        for (int m = 0; m <= cuda_kernels::kPrefillTile; ++m) {
            if (prefill_chunk_graph_execs[m]) { cudaGraphExecDestroy(prefill_chunk_graph_execs[m]); prefill_chunk_graph_execs[m] = nullptr; }
            if (prefill_chunk_graphs[m]) { cudaGraphDestroy(prefill_chunk_graphs[m]); prefill_chunk_graphs[m] = nullptr; }
            if (verify_graph_execs[m]) { cudaGraphExecDestroy(verify_graph_execs[m]); verify_graph_execs[m] = nullptr; }
            if (verify_graphs[m]) { cudaGraphDestroy(verify_graphs[m]); verify_graphs[m] = nullptr; }
            if (decode_batch_graph_execs[m]) { cudaGraphExecDestroy(decode_batch_graph_execs[m]); decode_batch_graph_execs[m] = nullptr; }
            if (decode_batch_graphs[m]) { cudaGraphDestroy(decode_batch_graphs[m]); decode_batch_graphs[m] = nullptr; }
        }
        destroy_lora_graphs();
    }

    void release_toolpack_resources() {
        for (auto& tp : toolpacks) {
            if (tp.d_weights_blob) {
                cudaFree(tp.d_weights_blob);
                tp.d_weights_blob = nullptr;
            }
            tp.file.close();
            tp.active = false;
            tp.pack_id = 0;
            tp.vram_bytes = 0;
            tp.site_rank.clear();
        }
        std::fill(max_rank_per_site.begin(), max_rank_per_site.end(), static_cast<uint16_t>(0));
    }

    void release_mtp_resources() {
        for (void* p : mtp.allocs) {
            cudaFree(p);
        }
        mtp = MtpGpu{};
    }

    void release_gpu_resources() {
        cudaSetDevice(device_index);
        release_slot_allocs();
        release_toolpack_resources();
        release_mtp_resources();
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
        for (void* p : gpu_allocs) {
            cudaFree(p);
        }
        gpu_allocs.clear();
        layers.clear();
        ws = CodiGpuWorkspace{};
        last_logits_ptr = nullptr;
        vram_weights_bytes = 0;
        vram_state_bytes = 0;
        vram_slot_bytes = 0;
    }

    bool init_gpu(std::string* err_out) {
        CUDA_CHECK(cudaSetDevice(device_index));
        CUDA_CHECK(cudaStreamCreate(&stream));

        const auto& m = file.manifest();
        const uint32_t flags = file.header().flags;
        is_rotated = (flags & fmt::FLAG_HADAMARD_ROTATED) != 0;
        has_pruned_lm_head = (flags & fmt::FLAG_PRUNED_LM_HEAD) != 0;
        has_prefix_snapshot = (flags & fmt::FLAG_HAS_PREFIX_SNAP) != 0;

        uint32_t req_ctx = parse_env_u32("CODI_MAX_CONTEXT", cfg.max_context, 512u, 32768u);
        uint32_t reserve_mb = parse_env_u32("CODI_VRAM_RESERVE_MB", 1536u, 128u, 8192u);
        uint32_t sess_mb = parse_env_u32("CODI_SESSION_CACHE_MB", 512u, 64u, 4096u);
        vram_reserve_bytes = static_cast<uint64_t>(reserve_mb) * 1024ull * 1024ull;
        max_snapshot_bytes = static_cast<size_t>(sess_mb) * 1024ull * 1024ull;
        max_ctx = std::max<uint32_t>(req_ctx, m.prefix_num_tokens + 1024u);
        if (max_ctx > 32768u) max_ctx = 32768u;
        // Prefix KV Zero-Copy: si existe snapshot de prefijo, cada slot solo aloja un sufijo privado!
        slot_kv_cap = (has_prefix_snapshot && m.prefix_num_tokens > 0) ? std::min<uint32_t>(2048u, max_ctx) : max_ctx;
        rotary_dim = static_cast<uint32_t>(static_cast<float>(m.head_dim) * m.partial_rotary_factor + 0.5f);

        if (file.has_hadamard()) {
            const auto& hd = file.hadamard();
            had_down_block = hd.meta.had_down_block;
            had_o_block = hd.meta.had_o_block;
            had_out_block = hd.meta.had_out_block;
            h_outer_dim = hd.meta.h_outer_dim;
            if (!hd.h_outer.empty()) {
                d_h_outer = static_cast<float*>(upload_bytes(hd.h_outer.data(), hd.h_outer.size() * sizeof(float), false, err_out));
                if (!d_h_outer) return false;
            }
            if (!hd.gamma_final.empty()) {
                d_gamma_final = static_cast<float*>(upload_bytes(hd.gamma_final.data(), hd.gamma_final.size() * sizeof(float), false, err_out));
                if (!d_gamma_final) return false;
            }
        }

        if (file.has_vocab() && has_pruned_lm_head) {
            const auto& v = file.vocab();
            d_act_to_orig = static_cast<uint32_t*>(
                upload_bytes(v.act_to_orig.data(), v.act_to_orig.size() * sizeof(uint32_t), false, err_out));
            if (!d_act_to_orig) return false;
        }

        if (!upload_named_tensor("embed_tokens", embed_tokens, err_out)) return false;
        if (!upload_named_tensor("lm_head", lm_head, err_out)) return false;
        if (file.has_vocab() && has_pruned_lm_head && embed_tokens.out_f == m.active_vocab_size) {
            const auto& v = file.vocab();
            d_orig_to_act = static_cast<int32_t*>(
                upload_bytes(v.orig_to_act.data(), v.orig_to_act.size() * sizeof(int32_t), false, err_out));
            if (!d_orig_to_act) return false;
            // Fallback seguro: token espacio (ASCII 32 -> orig_to_act[220] o 0 si no existe)
            embed_fallback_act_id = (v.orig_to_act.size() > 220 && v.orig_to_act[220] >= 0)
                                        ? static_cast<uint32_t>(v.orig_to_act[220])
                                        : 0u;
        }
        if (!is_rotated) {
            d_norm_w = upload_f32_opt("norm.weight", false, err_out);
        }

        const uint32_t conv_dim = 2 * m.linear_num_key_heads * m.linear_key_head_dim +
                                  m.linear_num_value_heads * m.linear_value_head_dim;
        const uint32_t val_dim = m.linear_num_value_heads * m.linear_value_head_dim;
        const uint32_t q_dim = m.num_attention_heads * m.head_dim;
        const uint32_t q_proj_out = (m.attn_output_gate ? 2 : 1) * q_dim;
        const uint32_t kv_dim = m.num_key_value_heads * m.head_dim;

        layers.resize(m.num_layers);
        for (uint32_t l = 0; l < m.num_layers; ++l) {
            auto& lg = layers[l];
            std::string pfx = "layers." + std::to_string(l) + ".";
            lg.is_full_attn = (l < m.is_full_attn.size()) ? (m.is_full_attn[l] != 0) : false;

            if (!is_rotated) {
                lg.in_norm_w = upload_f32_opt(pfx + "input_layernorm.weight", false, err_out);
                lg.post_norm_w = upload_f32_opt(pfx + "post_attention_layernorm.weight", false, err_out);
            }

            if (!lg.is_full_attn) {
                if (!upload_named_tensor(pfx + "gdn.w_qkvz", lg.gdn.w_qkvz, err_out)) return false;
                if (!upload_named_tensor(pfx + "gdn.w_ab", lg.gdn.w_ab, err_out)) return false;
                if (!upload_named_tensor(pfx + "gdn.out_proj", lg.gdn.w_out, err_out)) return false;
                lg.gdn.conv_w = upload_f32_opt(pfx + "gdn.conv1d.weight", true, err_out);
                if (!lg.gdn.conv_w) return false;
                lg.gdn.conv_b = upload_f32_opt(pfx + "gdn.conv1d.bias", false, err_out);
                lg.gdn.A_log = upload_f32_opt(pfx + "gdn.A_log", true, err_out);
                if (!lg.gdn.A_log) return false;
                lg.gdn.dt_bias = upload_f32_opt(pfx + "gdn.dt_bias", true, err_out);
                if (!lg.gdn.dt_bias) return false;
                lg.gdn.norm_w = upload_f32_opt(pfx + "gdn.norm.weight", true, err_out);
                if (!lg.gdn.norm_w) return false;

                lg.gdn.conv_state_elems = static_cast<size_t>(conv_dim) * (m.linear_conv_kernel_dim - 1);
                lg.gdn.recurrent_state_elems = static_cast<size_t>(m.linear_num_value_heads) *
                                               m.linear_key_head_dim * m.linear_value_head_dim;
                lg.gdn.conv_state_bytes = lg.gdn.conv_state_elems * sizeof(float);
                lg.gdn.recurrent_state_bytes = lg.gdn.recurrent_state_elems * sizeof(float);
                lg.gdn.bak_conv_state = static_cast<float*>(gpu_alloc(lg.gdn.conv_state_bytes, true, err_out));
                lg.gdn.bak_recurrent_state = static_cast<float*>(gpu_alloc(lg.gdn.recurrent_state_bytes, true, err_out));
                lg.gdn.bak_qkvz = static_cast<float*>(gpu_alloc(
                    static_cast<size_t>(cuda_kernels::kPrefillTile) * lg.gdn.w_qkvz.out_f * sizeof(float), true, err_out));
                lg.gdn.bak_ab = static_cast<float*>(gpu_alloc(
                    static_cast<size_t>(cuda_kernels::kPrefillTile) * lg.gdn.w_ab.out_f * sizeof(float), true, err_out));
                if (!lg.gdn.bak_conv_state || !lg.gdn.bak_recurrent_state ||
                    !lg.gdn.bak_qkvz || !lg.gdn.bak_ab) return false;

                if (has_prefix_snapshot) {
                    const auto* sc = file.find_tensor("snapshot." + pfx + "gdn.conv_state");
                    const auto* sr = file.find_tensor("snapshot." + pfx + "gdn.recurrent_state");
                    if (sc && sr) {
                        lg.gdn.snap_conv_state = static_cast<float*>(upload_bytes(file.tensor_data(*sc), sc->data_bytes, true, err_out));
                        lg.gdn.snap_recurrent_state = static_cast<float*>(upload_bytes(file.tensor_data(*sr), sr->data_bytes, true, err_out));
                        if (!lg.gdn.snap_conv_state || !lg.gdn.snap_recurrent_state) return false;
                    }
                }
            } else {
                if (!upload_named_tensor(pfx + "attn.w_qkvg", lg.attn.w_qkvg, err_out)) return false;
                if (!upload_named_tensor(pfx + "attn.o_proj", lg.attn.w_o, err_out)) return false;
                lg.attn.q_norm_w = upload_f32_opt(pfx + "attn.q_norm.weight", true, err_out);
                lg.attn.k_norm_w = upload_f32_opt(pfx + "attn.k_norm.weight", true, err_out);
                if (!lg.attn.q_norm_w || !lg.attn.k_norm_w) return false;

                size_t elem_sz = m.kv_int8_hadamard ? sizeof(int8_t) : sizeof(float);
                lg.attn.kv_slot_elems = static_cast<size_t>(slot_kv_cap) * m.num_key_value_heads * m.head_dim;
                lg.attn.kv_slot_bytes = lg.attn.kv_slot_elems * elem_sz;
                if (m.kv_int8_hadamard) {
                    lg.attn.scale_slot_elems = static_cast<size_t>(slot_kv_cap) * m.num_key_value_heads;
                    lg.attn.scale_slot_bytes = lg.attn.scale_slot_elems * sizeof(__half);
                }

                if (has_prefix_snapshot) {
                    const auto* sk = file.find_tensor("snapshot." + pfx + "attn.k_cache");
                    const auto* sv = file.find_tensor("snapshot." + pfx + "attn.v_cache");
                    if (sk && sv) {
                        lg.attn.snap_kv_bytes = sk->data_bytes;
                        lg.attn.snap_k_cache = upload_bytes(file.tensor_data(*sk), sk->data_bytes, true, err_out);
                        lg.attn.snap_v_cache = upload_bytes(file.tensor_data(*sv), sv->data_bytes, true, err_out);
                        if (!lg.attn.snap_k_cache || !lg.attn.snap_v_cache) return false;
                    }
                    if (m.kv_int8_hadamard) {
                        const auto* sks = file.find_tensor("snapshot." + pfx + "attn.k_scales");
                        const auto* svs = file.find_tensor("snapshot." + pfx + "attn.v_scales");
                        if (sks && svs) {
                            lg.attn.snap_scale_bytes = sks->data_bytes;
                            lg.attn.snap_k_scales = static_cast<__half*>(upload_bytes(file.tensor_data(*sks), sks->data_bytes, true, err_out));
                            lg.attn.snap_v_scales = static_cast<__half*>(upload_bytes(file.tensor_data(*svs), svs->data_bytes, true, err_out));
                            if (!lg.attn.snap_k_scales || !lg.attn.snap_v_scales) return false;
                        }
                    }
                }
            }

            if (!upload_named_tensor(pfx + "mlp.w_gate_up", lg.mlp.w_gate_up, err_out)) return false;
            if (!upload_named_tensor(pfx + "mlp.down_proj", lg.mlp.w_down, err_out)) return false;
        }

        // Alojar CodiGpuWorkspace
        uint32_t max_proj = std::max({conv_dim + val_dim, q_proj_out + 2 * kv_dim, 2 * m.intermediate_size});
        ws.x_norm = static_cast<float*>(gpu_alloc(m.hidden_size * sizeof(float), true, err_out));
        ws.x_norm_h2 = static_cast<__half2*>(gpu_alloc((m.hidden_size / 2) * sizeof(__half2), true, err_out));
        ws.proj_buf = static_cast<float*>(gpu_alloc(max_proj * sizeof(float), true, err_out));
        ws.ab_buf = static_cast<float*>(gpu_alloc(2 * m.linear_num_value_heads * sizeof(float), true, err_out));
        ws.conv_scratch = static_cast<float*>(gpu_alloc(conv_dim * sizeof(float), true, err_out));
        ws.gdn_out = static_cast<float*>(gpu_alloc(val_dim * sizeof(float), true, err_out));
        ws.gdn_out_h2 = static_cast<__half2*>(gpu_alloc((val_dim / 2) * sizeof(__half2), true, err_out));
        ws.q_work = static_cast<float*>(gpu_alloc(q_dim * sizeof(float), true, err_out));
        ws.gate_buf = static_cast<float*>(gpu_alloc(q_dim * sizeof(float), true, err_out));
        ws.attn_part_o = static_cast<float*>(gpu_alloc(static_cast<size_t>(m.num_attention_heads) * cuda_kernels::kQsaNumSplits * m.head_dim * sizeof(float), true, err_out));
        ws.attn_part_ml = static_cast<float*>(gpu_alloc(static_cast<size_t>(m.num_attention_heads) * cuda_kernels::kQsaNumSplits * 2 * sizeof(float), true, err_out));
        ws.attn_out = static_cast<float*>(gpu_alloc(q_dim * sizeof(float), true, err_out));
        ws.attn_out_h2 = static_cast<__half2*>(gpu_alloc((q_dim / 2) * sizeof(__half2), true, err_out));
        ws.mlp_act = static_cast<float*>(gpu_alloc(m.intermediate_size * sizeof(float), true, err_out));
        ws.mlp_act_h2 = static_cast<__half2*>(gpu_alloc((m.intermediate_size / 2) * sizeof(__half2), true, err_out));
        ws.logits = static_cast<float*>(gpu_alloc(m.active_vocab_size * sizeof(float), true, err_out));
        constexpr size_t kB = cuda_kernels::kPrefillTile;
        ws.argmax_vals = static_cast<float*>(gpu_alloc(kB * 64 * sizeof(float), true, err_out));
        ws.argmax_idxs = static_cast<uint32_t*>(gpu_alloc(kB * 64 * sizeof(uint32_t), true, err_out));
        ws.d_ent_max = static_cast<float*>(gpu_alloc(64 * sizeof(float), true, err_out));
        ws.d_ent_z = static_cast<float*>(gpu_alloc(64 * sizeof(float), true, err_out));
        ws.d_ent_s = static_cast<float*>(gpu_alloc(64 * sizeof(float), true, err_out));
        ws.d_ent_nan = static_cast<uint32_t*>(gpu_alloc(64 * sizeof(uint32_t), true, err_out));
        ws.d_ent_out = static_cast<float*>(gpu_alloc(4 * sizeof(float), true, err_out));
        ws.d_in_token = static_cast<uint32_t*>(gpu_alloc(sizeof(uint32_t), true, err_out));
        ws.d_out_token = static_cast<uint32_t*>(gpu_alloc(sizeof(uint32_t), true, err_out));
        ws.d_x_mid = static_cast<float*>(gpu_alloc(m.hidden_size * sizeof(float), true, err_out));

        ws.x_res_b = static_cast<float*>(gpu_alloc(kB * m.hidden_size * sizeof(float), true, err_out));
        ws.x_norm_b = static_cast<float*>(gpu_alloc(kB * m.hidden_size * sizeof(float), true, err_out));
        ws.proj_buf_b = static_cast<float*>(gpu_alloc(kB * max_proj * sizeof(float), true, err_out));
        ws.ab_buf_b = static_cast<float*>(gpu_alloc(kB * 2 * m.linear_num_value_heads * sizeof(float), true, err_out));
        ws.conv_scratch_b = static_cast<float*>(gpu_alloc(kB * conv_dim * sizeof(float), true, err_out));
        ws.gdn_out_b = static_cast<float*>(gpu_alloc(kB * val_dim * sizeof(float), true, err_out));
        ws.q_work_b = static_cast<float*>(gpu_alloc(kB * q_dim * sizeof(float), true, err_out));
        ws.gate_buf_b = static_cast<float*>(gpu_alloc(kB * q_dim * sizeof(float), true, err_out));
        ws.attn_part_o_b = static_cast<float*>(gpu_alloc(kB * static_cast<size_t>(m.num_attention_heads) * cuda_kernels::kQsaNumSplits * m.head_dim * sizeof(float), true, err_out));
        ws.attn_part_ml_b = static_cast<float*>(gpu_alloc(kB * static_cast<size_t>(m.num_attention_heads) * cuda_kernels::kQsaNumSplits * 2 * sizeof(float), true, err_out));
        ws.attn_out_b = static_cast<float*>(gpu_alloc(kB * q_dim * sizeof(float), true, err_out));
        ws.mlp_act_b = static_cast<float*>(gpu_alloc(kB * m.intermediate_size * sizeof(float), true, err_out));
        ws.logits_b = static_cast<float*>(gpu_alloc(kB * m.active_vocab_size * sizeof(float), true, err_out));
        ws.d_in_tokens_b = static_cast<uint32_t*>(gpu_alloc(kB * sizeof(uint32_t), true, err_out));
        ws.d_slot_ids_b = static_cast<uint32_t*>(gpu_alloc(kB * sizeof(uint32_t), true, err_out));
        ws.d_pos_b = static_cast<int32_t*>(gpu_alloc(kB * sizeof(int32_t), true, err_out));
        ws.d_pos_bak = static_cast<int32_t*>(gpu_alloc(sizeof(int32_t), true, err_out));
        ws.d_verify_preds = static_cast<uint32_t*>(gpu_alloc(kB * sizeof(uint32_t), true, err_out));
        if (!ws.d_verify_preds) return false;

        // Buffers Tool Tree / LoRA (.toolpack CODITP01)
        const size_t pack_table_entries = static_cast<size_t>(codi::tp::MAX_LOADED_TOOLPACKS) *
                                          m.num_layers * static_cast<size_t>(codi::tp::LoraTargetId::COUNT);
        ws.d_pack_table = static_cast<cuda_kernels::LoraMatrixPairGpu*>(
            gpu_alloc(pack_table_entries * sizeof(cuda_kernels::LoraMatrixPairGpu), true, err_out));
        ws.d_slot_lora = static_cast<cuda_kernels::SlotLoraDescGpu*>(
            gpu_alloc(static_cast<size_t>(kMaxSupportedSlots) * sizeof(cuda_kernels::SlotLoraDescGpu), true, err_out));
        ws.d_lora_mid_b = static_cast<float*>(
            gpu_alloc(3 * kB * codi::tp::MAX_ACTIVE_PACKS_PER_SLOT * codi::tp::MAX_LORA_RANK * sizeof(float), true, err_out));
        if (!ws.d_pack_table || !ws.d_slot_lora || !ws.d_lora_mid_b || !ws.d_ent_out) return false;

        CUDA_CHECK(cudaMemset(ws.d_pack_table, 0, pack_table_entries * sizeof(cuda_kernels::LoraMatrixPairGpu)));
        CUDA_CHECK(cudaMemset(ws.d_slot_lora, 0, static_cast<size_t>(kMaxSupportedSlots) * sizeof(cuda_kernels::SlotLoraDescGpu)));
        max_rank_per_site.assign(static_cast<size_t>(m.num_layers) * static_cast<size_t>(codi::tp::LoraTargetId::COUNT), 0);
        host_slot_lora.assign(kMaxSupportedSlots, cuda_kernels::SlotLoraDescGpu{});
        slot_last_top_conf.assign(kMaxSupportedSlots, 0.0f);
        slot_last_prose_score.assign(kMaxSupportedSlots, 1.0f);
        slot_x_mid.assign(kMaxSupportedSlots, std::vector<float>(m.hidden_size, 0.0f));
        slot_x_mid_layer = (m.num_layers >= 2) ? (m.num_layers / 2 - 1) : 0;
        slot0_x_mid_on_gpu = false;

        hibernated = false;
        return allocate_slot_states(max_slots, err_out);
    }

    void update_kv_slot_sizes(uint32_t new_kv_cap) {
        const auto& m = file.manifest();
        const size_t elem_sz = m.kv_int8_hadamard ? sizeof(int8_t) : sizeof(float);
        for (auto& lg : layers) {
            if (lg.is_full_attn) {
                lg.attn.kv_slot_elems = static_cast<size_t>(new_kv_cap) * m.num_key_value_heads * m.head_dim;
                lg.attn.kv_slot_bytes = lg.attn.kv_slot_elems * elem_sz;
                if (m.kv_int8_hadamard) {
                    lg.attn.scale_slot_elems = static_cast<size_t>(new_kv_cap) * m.num_key_value_heads;
                    lg.attn.scale_slot_bytes = lg.attn.scale_slot_elems * sizeof(__half);
                }
            }
        }
    }

    bool allocate_slot_states(uint32_t n_slots, std::string* err_out = nullptr) {
        if (n_slots < 1 || n_slots > kMaxSupportedSlots) return false;
        CUDA_CHECK(cudaSetDevice(device_index));
        release_slot_allocs();

        const auto& m = file.manifest();
        const size_t elem_sz = m.kv_int8_hadamard ? sizeof(int8_t) : sizeof(float);
        size_t base_per_slot = static_cast<size_t>(m.hidden_size) * sizeof(float) + 2u * sizeof(int32_t);
        size_t n_attn = 0;
        for (const auto& lg : layers) {
            if (!lg.is_full_attn) {
                base_per_slot += lg.gdn.conv_state_bytes + lg.gdn.recurrent_state_bytes;
            } else {
                ++n_attn;
            }
        }
        const size_t kv_bytes_per_tok_per_slot = n_attn * (
            2u * static_cast<size_t>(m.num_key_value_heads) * m.head_dim * elem_sz +
            (m.kv_int8_hadamard ? 2u * static_cast<size_t>(m.num_key_value_heads) * sizeof(__half) : 0u));

        auto calc_per_slot = [&](uint32_t kv_cap) -> size_t {
            return base_per_slot + static_cast<size_t>(kv_cap) * kv_bytes_per_tok_per_slot;
        };

        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > 0) {
            size_t per_slot = calc_per_slot(slot_kv_cap);
            if (static_cast<size_t>(n_slots) * per_slot + vram_reserve_bytes > free_b) {
                const size_t avail = (free_b > vram_reserve_bytes) ? (free_b - vram_reserve_bytes) : 0u;
                const uint32_t min_kv_cap = std::min<uint32_t>(
                    slot_kv_cap, std::max<uint32_t>(1024u, m.prefix_num_tokens + 256u));
                if (kv_bytes_per_tok_per_slot > 0 && slot_kv_cap > min_kv_cap) {
                    uint32_t fit_cap = min_kv_cap;
                    if (avail > static_cast<size_t>(n_slots) * base_per_slot) {
                        size_t per_slot_kv = (avail / n_slots) - base_per_slot;
                        uint32_t raw_cap = static_cast<uint32_t>(per_slot_kv / kv_bytes_per_tok_per_slot);
                        raw_cap = (raw_cap / 64u) * 64u;
                        fit_cap = std::max<uint32_t>(min_kv_cap, std::min<uint32_t>(slot_kv_cap, raw_cap));
                    }
                    if (fit_cap < slot_kv_cap) {
                        std::cerr << "[codi-vram] Auto-shrinking KV capacity " << slot_kv_cap
                                  << " -> " << fit_cap << " tokens (free=" << (free_b >> 20)
                                  << " MiB, reserve=" << (vram_reserve_bytes >> 20) << " MiB)\n";
                        slot_kv_cap = fit_cap;
                        if (!(has_prefix_snapshot && m.prefix_num_tokens > 0)) {
                            max_ctx = slot_kv_cap;
                        }
                        update_kv_slot_sizes(slot_kv_cap);
                        per_slot = calc_per_slot(slot_kv_cap);
                    }
                }
                if (static_cast<size_t>(n_slots) * per_slot + vram_reserve_bytes > free_b && n_slots > 1) {
                    uint32_t fit_slots = (avail >= per_slot) ? static_cast<uint32_t>(avail / per_slot) : 1u;
                    fit_slots = std::max<uint32_t>(1u, std::min<uint32_t>(n_slots, fit_slots));
                    if (fit_slots < n_slots) {
                        std::cerr << "[codi-vram] Auto-shrinking max_slots " << n_slots
                                  << " -> " << fit_slots << " (free=" << (free_b >> 20)
                                  << " MiB, reserve=" << (vram_reserve_bytes >> 20) << " MiB)\n";
                        n_slots = fit_slots;
                    }
                }
            }
            constexpr size_t kHardMargin = 256ull * 1024ull * 1024ull;
            if (static_cast<size_t>(n_slots) * per_slot + kHardMargin > free_b) {
                if (err_out) {
                    *err_out = "Insufficient GPU VRAM for slot state (need " +
                               std::to_string((static_cast<size_t>(n_slots) * per_slot) >> 20) +
                               " MiB + 256 MiB margin, free " + std::to_string(free_b >> 20) + " MiB)";
                }
                return false;
            }
        }

        ws.x_res = static_cast<float*>(gpu_slot_alloc(static_cast<size_t>(n_slots) * m.hidden_size * sizeof(float), err_out));
        ws.d_cur_pos = static_cast<int32_t*>(gpu_slot_alloc(static_cast<size_t>(n_slots) * sizeof(int32_t), err_out));
        ws.d_slot_prefix_len = static_cast<int32_t*>(gpu_slot_alloc(static_cast<size_t>(n_slots) * sizeof(int32_t), err_out));
        if (!ws.x_res || !ws.d_cur_pos || !ws.d_slot_prefix_len) return false;

        for (auto& lg : layers) {
            if (!lg.is_full_attn) {
                lg.gdn.conv_state = static_cast<float*>(gpu_slot_alloc(static_cast<size_t>(n_slots) * lg.gdn.conv_state_bytes, err_out));
                lg.gdn.recurrent_state = static_cast<float*>(gpu_slot_alloc(static_cast<size_t>(n_slots) * lg.gdn.recurrent_state_bytes, err_out));
                if (!lg.gdn.conv_state || !lg.gdn.recurrent_state) return false;
            } else {
                lg.attn.k_cache = gpu_slot_alloc(static_cast<size_t>(n_slots) * lg.attn.kv_slot_bytes, err_out);
                lg.attn.v_cache = gpu_slot_alloc(static_cast<size_t>(n_slots) * lg.attn.kv_slot_bytes, err_out);
                if (!lg.attn.k_cache || !lg.attn.v_cache) return false;
                if (m.kv_int8_hadamard) {
                    lg.attn.k_scales = static_cast<__half*>(gpu_slot_alloc(static_cast<size_t>(n_slots) * lg.attn.scale_slot_bytes, err_out));
                    lg.attn.v_scales = static_cast<__half*>(gpu_slot_alloc(static_cast<size_t>(n_slots) * lg.attn.scale_slot_bytes, err_out));
                    if (!lg.attn.k_scales || !lg.attn.v_scales) return false;
                }
            }
        }
        max_slots = n_slots;
        for (uint32_t s = 0; s < max_slots; ++s) {
            if (!reset_slot(s, false, err_out)) return false;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return true;
    }

    bool set_max_slots(uint32_t n_slots) {
        if (hibernated || n_slots < 1 || n_slots > kMaxSupportedSlots) return false;
        if (n_slots == max_slots && !slot_allocs.empty()) return true;
        return allocate_slot_states(n_slots);
    }

    bool set_max_context(uint32_t new_ctx) {
        if (hibernated) return false;
        const auto& m = file.manifest();
        uint32_t clamped = std::max<uint32_t>(512u, std::min<uint32_t>(32768u, new_ctx));
        clamped = std::max<uint32_t>(clamped, m.prefix_num_tokens + 256u);
        if (clamped > 32768u) clamped = 32768u;
        cfg.max_context = clamped;
        max_ctx = clamped;
        slot_kv_cap = (has_prefix_snapshot && m.prefix_num_tokens > 0) ? std::min<uint32_t>(2048u, max_ctx) : max_ctx;
        update_kv_slot_sizes(slot_kv_cap);
        if (!slot_allocs.empty()) {
            return allocate_slot_states(max_slots);
        }
        return true;
    }

    uint32_t get_max_context() const {
        return max_ctx;
    }

    bool get_vram_info(uint64_t* out_free_bytes, uint64_t* out_total_bytes) {
        if (cudaSetDevice(device_index) != cudaSuccess) return false;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
        if (out_free_bytes) *out_free_bytes = static_cast<uint64_t>(free_b);
        if (out_total_bytes) *out_total_bytes = static_cast<uint64_t>(total_b);
        return true;
    }

    bool save_slot_state(uint32_t slot_id, uint64_t* out_state_id) {
        if (hibernated || slot_id >= max_slots || !out_state_id) return false;
        if (cudaSetDevice(device_index) != cudaSuccess) return false;
        const auto& m = file.manifest();
        const int D = static_cast<int>(m.hidden_size);

        int32_t cur_pos = 0, pfx_len = 0;
        if (cudaMemcpyAsync(&cur_pos, ws.d_cur_pos + slot_id, sizeof(int32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaMemcpyAsync(&pfx_len, ws.d_slot_prefix_len + slot_id, sizeof(int32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            return false;
        }
        if (cur_pos < pfx_len) return false;
        const int32_t kv_tokens = cur_pos - pfx_len;
        if (static_cast<uint32_t>(kv_tokens) > slot_kv_cap) return false;

        HostSlotSnapshot snap;
        snap.cur_pos = cur_pos;
        snap.prefix_len = pfx_len;
        snap.kv_tokens = kv_tokens;
        snap.x_res.resize(static_cast<size_t>(D));
        size_t bytes = snap.x_res.size() * sizeof(float);

        if (cudaMemcpyAsync(snap.x_res.data(), ws.x_res + static_cast<size_t>(slot_id) * D,
                            static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            return false;
        }

        const size_t elem_sz = m.kv_int8_hadamard ? sizeof(int8_t) : sizeof(float);
        const size_t kv_slice_bytes = static_cast<size_t>(kv_tokens) * m.num_key_value_heads * m.head_dim * elem_sz;
        const size_t sc_slice_elems = m.kv_int8_hadamard ? (static_cast<size_t>(kv_tokens) * m.num_key_value_heads) : 0u;

        for (const auto& lg : layers) {
            if (!lg.is_full_attn) {
                HostSlotSnapshot::GdnSnap gs;
                gs.conv.resize(lg.gdn.conv_state_elems);
                gs.rec.resize(lg.gdn.recurrent_state_elems);
                bytes += lg.gdn.conv_state_bytes + lg.gdn.recurrent_state_bytes;
                if (cudaMemcpyAsync(gs.conv.data(),
                                    lg.gdn.conv_state + static_cast<size_t>(slot_id) * lg.gdn.conv_state_elems,
                                    lg.gdn.conv_state_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                    cudaMemcpyAsync(gs.rec.data(),
                                    lg.gdn.recurrent_state + static_cast<size_t>(slot_id) * lg.gdn.recurrent_state_elems,
                                    lg.gdn.recurrent_state_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                    return false;
                }
                snap.gdn_layers.push_back(std::move(gs));
            } else {
                HostSlotSnapshot::KvSnap ks;
                if (kv_slice_bytes > 0) {
                    ks.k_raw.resize(kv_slice_bytes);
                    ks.v_raw.resize(kv_slice_bytes);
                    bytes += 2u * kv_slice_bytes;
                    const uint8_t* kc_s = static_cast<const uint8_t*>(lg.attn.k_cache) +
                                          static_cast<size_t>(slot_id) * lg.attn.kv_slot_bytes;
                    const uint8_t* vc_s = static_cast<const uint8_t*>(lg.attn.v_cache) +
                                          static_cast<size_t>(slot_id) * lg.attn.kv_slot_bytes;
                    if (cudaMemcpyAsync(ks.k_raw.data(), kc_s, kv_slice_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                        cudaMemcpyAsync(ks.v_raw.data(), vc_s, kv_slice_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                        return false;
                    }
                    if (sc_slice_elems > 0 && lg.attn.k_scales && lg.attn.v_scales) {
                        ks.k_sc.resize(sc_slice_elems);
                        ks.v_sc.resize(sc_slice_elems);
                        bytes += 2u * sc_slice_elems * sizeof(uint16_t);
                        const __half* ksc_s = lg.attn.k_scales + static_cast<size_t>(slot_id) * lg.attn.scale_slot_elems;
                        const __half* vsc_s = lg.attn.v_scales + static_cast<size_t>(slot_id) * lg.attn.scale_slot_elems;
                        if (cudaMemcpyAsync(ks.k_sc.data(), ksc_s, sc_slice_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                            cudaMemcpyAsync(ks.v_sc.data(), vsc_s, sc_slice_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                            return false;
                        }
                    }
                }
                snap.attn_layers.push_back(std::move(ks));
            }
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;

        while (!slot_snapshots.empty() &&
               (slot_snapshots.size() >= kMaxSnapshots || snapshot_total_bytes + bytes > max_snapshot_bytes)) {
            snapshot_total_bytes -= slot_snapshots.front().total_bytes;
            slot_snapshots.pop_front();
        }
        snap.state_id = next_snapshot_id++;
        if (snap.state_id == 0) snap.state_id = next_snapshot_id++;
        snap.total_bytes = bytes;
        snapshot_total_bytes += bytes;
        uint64_t sid_out = snap.state_id;
        slot_snapshots.push_back(std::move(snap));
        *out_state_id = sid_out;
        return true;
    }

    bool restore_slot_state(uint32_t slot_id, uint64_t state_id) {
        if (hibernated || slot_id >= max_slots || state_id == 0) return false;
        auto it = std::find_if(slot_snapshots.begin(), slot_snapshots.end(),
                               [state_id](const HostSlotSnapshot& s) { return s.state_id == state_id; });
        if (it == slot_snapshots.end()) return false;
        if (static_cast<uint32_t>(it->kv_tokens) > slot_kv_cap) return false;
        if (cudaSetDevice(device_index) != cudaSuccess) return false;

        // Touch LRU: move snapshot to back
        HostSlotSnapshot snap = std::move(*it);
        slot_snapshots.erase(it);
        slot_snapshots.push_back(std::move(snap));
        const auto& s = slot_snapshots.back();

        const auto& m = file.manifest();
        const int D = static_cast<int>(m.hidden_size);
        if (cudaMemcpyAsync(ws.d_cur_pos + slot_id, &s.cur_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(ws.d_slot_prefix_len + slot_id, &s.prefix_len, sizeof(int32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(ws.x_res + static_cast<size_t>(slot_id) * D, s.x_res.data(),
                            static_cast<size_t>(D) * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return false;
        }

        size_t g_idx = 0, a_idx = 0;
        for (auto& lg : layers) {
            if (!lg.is_full_attn) {
                if (g_idx >= s.gdn_layers.size()) return false;
                const auto& gs = s.gdn_layers[g_idx++];
                if (cudaMemcpyAsync(lg.gdn.conv_state + static_cast<size_t>(slot_id) * lg.gdn.conv_state_elems,
                                    gs.conv.data(), lg.gdn.conv_state_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                    cudaMemcpyAsync(lg.gdn.recurrent_state + static_cast<size_t>(slot_id) * lg.gdn.recurrent_state_elems,
                                    gs.rec.data(), lg.gdn.recurrent_state_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    return false;
                }
            } else {
                if (a_idx >= s.attn_layers.size()) return false;
                const auto& ks = s.attn_layers[a_idx++];
                if (!ks.k_raw.empty()) {
                    uint8_t* kc_s = static_cast<uint8_t*>(lg.attn.k_cache) +
                                    static_cast<size_t>(slot_id) * lg.attn.kv_slot_bytes;
                    uint8_t* vc_s = static_cast<uint8_t*>(lg.attn.v_cache) +
                                    static_cast<size_t>(slot_id) * lg.attn.kv_slot_bytes;
                    if (cudaMemcpyAsync(kc_s, ks.k_raw.data(), ks.k_raw.size(), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                        cudaMemcpyAsync(vc_s, ks.v_raw.data(), ks.v_raw.size(), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                        return false;
                    }
                    if (!ks.k_sc.empty() && lg.attn.k_scales && lg.attn.v_scales) {
                        __half* ksc_s = lg.attn.k_scales + static_cast<size_t>(slot_id) * lg.attn.scale_slot_elems;
                        __half* vsc_s = lg.attn.v_scales + static_cast<size_t>(slot_id) * lg.attn.scale_slot_elems;
                        if (cudaMemcpyAsync(ksc_s, ks.k_sc.data(), ks.k_sc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                            cudaMemcpyAsync(vsc_s, ks.v_sc.data(), ks.v_sc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                            return false;
                        }
                    }
                }
            }
        }
        if (slot_id < host_slot_lora.size()) {
            host_slot_lora[slot_id] = cuda_kernels::SlotLoraDescGpu{};
            cudaMemcpyAsync(ws.d_slot_lora + slot_id, &host_slot_lora[slot_id],
                            sizeof(cuda_kernels::SlotLoraDescGpu), cudaMemcpyHostToDevice, stream);
        }
        return cudaStreamSynchronize(stream) == cudaSuccess;
    }

    bool drop_slot_state(uint64_t state_id) {
        auto it = std::find_if(slot_snapshots.begin(), slot_snapshots.end(),
                               [state_id](const HostSlotSnapshot& s) { return s.state_id == state_id; });
        if (it == slot_snapshots.end()) return false;
        snapshot_total_bytes -= it->total_bytes;
        slot_snapshots.erase(it);
        return true;
    }

    void clear_slot_states() {
        slot_snapshots.clear();
        snapshot_total_bytes = 0;
    }

    bool reset_slot(uint32_t slot_id, bool restore_prefix, std::string* err_out = nullptr) {
        if (hibernated || slot_id >= max_slots) return false;
        CUDA_CHECK(cudaSetDevice(device_index));
        const auto& m = file.manifest();
        int32_t start_pos = 0;
        int32_t pfx_len = 0;

        if (restore_prefix && has_prefix_snapshot && m.prefix_num_tokens > 0) {
            start_pos = static_cast<int32_t>(m.prefix_num_tokens);
            pfx_len = static_cast<int32_t>(m.prefix_num_tokens);
            // Prefix KV Zero-Copy: solo copia los 24 estados GDN (~48 MB); el KV del prefijo es 100% compartido read-only!
            for (auto& lg : layers) {
                if (!lg.is_full_attn) {
                    if (lg.gdn.snap_conv_state && lg.gdn.snap_recurrent_state) {
                        CUDA_CHECK(cudaMemcpyAsync(
                            lg.gdn.conv_state + static_cast<size_t>(slot_id) * lg.gdn.conv_state_elems,
                            lg.gdn.snap_conv_state, lg.gdn.conv_state_bytes, cudaMemcpyDeviceToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(
                            lg.gdn.recurrent_state + static_cast<size_t>(slot_id) * lg.gdn.recurrent_state_elems,
                            lg.gdn.snap_recurrent_state, lg.gdn.recurrent_state_bytes, cudaMemcpyDeviceToDevice, stream));
                    }
                }
            }
        } else {
            for (auto& lg : layers) {
                if (!lg.is_full_attn) {
                    CUDA_CHECK(cudaMemsetAsync(
                        lg.gdn.conv_state + static_cast<size_t>(slot_id) * lg.gdn.conv_state_elems,
                        0, lg.gdn.conv_state_bytes, stream));
                    CUDA_CHECK(cudaMemsetAsync(
                        lg.gdn.recurrent_state + static_cast<size_t>(slot_id) * lg.gdn.recurrent_state_elems,
                        0, lg.gdn.recurrent_state_bytes, stream));
                }
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(ws.d_cur_pos + slot_id, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ws.d_slot_prefix_len + slot_id, &pfx_len, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        // Limpiar packs activos y telemetría de routing del slot
        if (slot_id < host_slot_lora.size()) {
            host_slot_lora[slot_id] = cuda_kernels::SlotLoraDescGpu{};
            if (ws.d_slot_lora) {
                CUDA_CHECK(cudaMemcpyAsync(ws.d_slot_lora + slot_id, &host_slot_lora[slot_id],
                                           sizeof(cuda_kernels::SlotLoraDescGpu), cudaMemcpyHostToDevice, stream));
            }
            slot_last_top_conf[slot_id] = 0.0f;
            slot_last_prose_score[slot_id] = 1.0f;
        }
        return true;
    }

    bool reset_session(bool restore_prefix, std::string* err_out = nullptr) {
        return reset_slot(0, restore_prefix, err_out);
    }

    bool slot_has_lora(uint32_t slot_id) const noexcept {
        return (slot_id < host_slot_lora.size()) && (host_slot_lora[slot_id].n_packs > 0);
    }

    bool any_slot_has_lora(const uint32_t* slot_ids, size_t B) const noexcept {
        for (size_t i = 0; i < B; ++i) {
            if (slot_has_lora(slot_ids[i])) return true;
        }
        return false;
    }

    int mlp_interleave_block() const noexcept {
        const auto& m = file.manifest();
        if (is_rotated && had_down_block > 0 && (m.intermediate_size % had_down_block) == 0) {
            return static_cast<int>(had_down_block);
        }
        return static_cast<int>(m.intermediate_size);
    }

    int site_max_rank(uint32_t layer_idx, codi::tp::LoraTargetId tid) const noexcept {
        const size_t site = static_cast<size_t>(layer_idx) * static_cast<size_t>(codi::tp::LoraTargetId::COUNT) +
                            static_cast<size_t>(tid);
        if (site >= max_rank_per_site.size()) return 0;
        return static_cast<int>(max_rank_per_site[site]);
    }

    void maybe_launch_lora(bool apply_lora,
                           uint32_t layer_idx,
                           codi::tp::LoraTargetId tid,
                           const float* d_x,
                           int x_stride,
                           float* d_y,
                           int y_stride,
                           const uint32_t* d_slot_ids_or_null,
                           uint32_t fixed_slot_id,
                           int out_f,
                           int in_f,
                           int dst_off,
                           int mlp_blk,
                           int batch_m,
                           const __half2* d_x_h2_or_null = nullptr) {
        if (!apply_lora) return;
        const int mr = site_max_rank(layer_idx, tid);
        if (mr <= 0) return;
        cuda_kernels::launch_lora_apply_batch(
            d_x, x_stride, d_y, y_stride,
            ws.d_pack_table, ws.d_slot_lora, d_slot_ids_or_null, fixed_slot_id,
            ws.d_lora_mid_b, static_cast<int>(file.manifest().num_layers),
            static_cast<int>(layer_idx), static_cast<int>(tid),
            out_f, in_f, dst_off, mlp_blk, mr, batch_m, stream, d_x_h2_or_null);
    }

    void maybe_launch_lora_pair(bool apply_lora,
                                uint32_t layer_idx,
                                codi::tp::LoraTargetId tid0, int out_f0, int dst_off0, int mlp_blk0,
                                codi::tp::LoraTargetId tid1, int out_f1, int dst_off1, int mlp_blk1,
                                const float* d_x,
                                const __half2* d_x_h2_or_null,
                                int x_stride,
                                float* d_y,
                                int y_stride,
                                const uint32_t* d_slot_ids_or_null,
                                uint32_t fixed_slot_id,
                                int in_f,
                                int batch_m) {
        if (!apply_lora) return;
        const int mr0 = site_max_rank(layer_idx, tid0);
        const int mr1 = site_max_rank(layer_idx, tid1);
        if (mr0 <= 0 && mr1 <= 0) return;
        cuda_kernels::LoraMultiSpec spec{};
        spec.n_targets = 2;
        spec.target_id[0] = static_cast<int>(tid0); spec.target_id[1] = static_cast<int>(tid1);
        spec.out_f[0] = out_f0;                     spec.out_f[1] = out_f1;
        spec.dst_off[0] = dst_off0;                 spec.dst_off[1] = dst_off1;
        spec.mlp_blk[0] = mlp_blk0;                 spec.mlp_blk[1] = mlp_blk1;
        spec.max_rank[0] = mr0;                     spec.max_rank[1] = mr1;
        cuda_kernels::launch_lora_apply_multi_batch(
            d_x, d_x_h2_or_null, x_stride, d_y, y_stride,
            ws.d_pack_table, ws.d_slot_lora, d_slot_ids_or_null, fixed_slot_id,
            ws.d_lora_mid_b, static_cast<int>(file.manifest().num_layers),
            static_cast<int>(layer_idx), in_f, spec, batch_m, stream);
    }

    void maybe_launch_lora_triple(bool apply_lora,
                                  uint32_t layer_idx,
                                  codi::tp::LoraTargetId tid0, int out_f0, int dst_off0,
                                  codi::tp::LoraTargetId tid1, int out_f1, int dst_off1,
                                  codi::tp::LoraTargetId tid2, int out_f2, int dst_off2,
                                  const float* d_x,
                                  const __half2* d_x_h2_or_null,
                                  int x_stride,
                                  float* d_y,
                                  int y_stride,
                                  const uint32_t* d_slot_ids_or_null,
                                  uint32_t fixed_slot_id,
                                  int in_f,
                                  int batch_m) {
        if (!apply_lora) return;
        const int mr0 = site_max_rank(layer_idx, tid0);
        const int mr1 = site_max_rank(layer_idx, tid1);
        const int mr2 = site_max_rank(layer_idx, tid2);
        if (mr0 <= 0 && mr1 <= 0 && mr2 <= 0) return;
        cuda_kernels::LoraMultiSpec spec{};
        spec.n_targets = 3;
        spec.target_id[0] = static_cast<int>(tid0); spec.target_id[1] = static_cast<int>(tid1); spec.target_id[2] = static_cast<int>(tid2);
        spec.out_f[0] = out_f0;                     spec.out_f[1] = out_f1;                     spec.out_f[2] = out_f2;
        spec.dst_off[0] = dst_off0;                 spec.dst_off[1] = dst_off1;                 spec.dst_off[2] = dst_off2;
        spec.mlp_blk[0] = 0;                        spec.mlp_blk[1] = 0;                        spec.mlp_blk[2] = 0;
        spec.max_rank[0] = mr0;                     spec.max_rank[1] = mr1;                     spec.max_rank[2] = mr2;
        cuda_kernels::launch_lora_apply_multi_batch(
            d_x, d_x_h2_or_null, x_stride, d_y, y_stride,
            ws.d_pack_table, ws.d_slot_lora, d_slot_ids_or_null, fixed_slot_id,
            ws.d_lora_mid_b, static_cast<int>(file.manifest().num_layers),
            static_cast<int>(layer_idx), in_f, spec, batch_m, stream);
    }

    // Emite las capas [start_layer..stop_layer) sobre ws.x_res[slot_id] en `stream` (100% capturable en CUDA Graph)
    void enqueue_all_layers_slot(uint32_t slot_id, bool apply_lora = false, uint32_t start_layer = 0, uint32_t end_layer = 0) {
        const auto& m = file.manifest();
        const uint32_t stop_layer = (end_layer > 0 && end_layer < m.num_layers) ? end_layer : m.num_layers;
        const int D = static_cast<int>(m.hidden_size);
        const int conv_dim = static_cast<int>(2 * m.linear_num_key_heads * m.linear_key_head_dim +
                                              m.linear_num_value_heads * m.linear_value_head_dim);
        const int val_dim = static_cast<int>(m.linear_num_value_heads * m.linear_value_head_dim);
        const int hv = static_cast<int>(m.linear_num_value_heads);
        const int q_dim = static_cast<int>(m.num_attention_heads * m.head_dim);
        const int q_proj_out = (m.attn_output_gate ? 2 : 1) * q_dim;
        const int kv_dim = static_cast<int>(m.num_key_value_heads * m.head_dim);
        const int inter = static_cast<int>(m.intermediate_size);
        const int mlp_blk = mlp_interleave_block();

        float* x_res_s = ws.x_res + static_cast<size_t>(slot_id) * D;
        int32_t* d_pos_s = ws.d_cur_pos + slot_id;
        for (uint32_t l = start_layer; l < stop_layer; ++l) {
            auto& lg = layers[l];
            cuda_kernels::launch_rmsnorm(x_res_s, lg.in_norm_w, ws.x_norm, ws.x_norm_h2, D, m.rms_norm_eps, stream);

            if (!lg.is_full_attn) {
                float* conv_s = lg.gdn.conv_state + static_cast<size_t>(slot_id) * lg.gdn.conv_state_elems;
                float* rec_s  = lg.gdn.recurrent_state + static_cast<size_t>(slot_id) * lg.gdn.recurrent_state_elems;
                cuda_kernels::launch_gemv(
                    ws.x_norm, ws.x_norm_h2, lg.gdn.w_qkvz.data, lg.gdn.w_qkvz.scales, lg.gdn.w_qkvz.bias,
                    ws.proj_buf, static_cast<int>(lg.gdn.w_qkvz.out_f), D, lg.gdn.w_qkvz.dtype, false, stream);
                maybe_launch_lora_pair(apply_lora, l,
                                       codi::tp::LoraTargetId::GDN_IN_QKV, conv_dim, 0, 0,
                                       codi::tp::LoraTargetId::GDN_IN_Z,   val_dim,  conv_dim, 0,
                                       ws.x_norm, ws.x_norm_h2, D, ws.proj_buf, static_cast<int>(lg.gdn.w_qkvz.out_f),
                                       nullptr, slot_id, D, 1);
                cuda_kernels::launch_gemv(
                    ws.x_norm, ws.x_norm_h2, lg.gdn.w_ab.data, lg.gdn.w_ab.scales, lg.gdn.w_ab.bias,
                    ws.ab_buf, static_cast<int>(lg.gdn.w_ab.out_f), D, lg.gdn.w_ab.dtype, false, stream);
                maybe_launch_lora_pair(apply_lora, l,
                                       codi::tp::LoraTargetId::GDN_IN_B, hv, 0,  0,
                                       codi::tp::LoraTargetId::GDN_IN_A, hv, hv, 0,
                                       ws.x_norm, ws.x_norm_h2, D, ws.ab_buf, 2 * hv,
                                       nullptr, slot_id, D, 1);
                cuda_kernels::launch_gdn_fused(
                    ws.proj_buf, ws.ab_buf, lg.gdn.conv_w, lg.gdn.conv_b,
                    lg.gdn.A_log, lg.gdn.dt_bias, lg.gdn.norm_w,
                    conv_s, ws.conv_scratch, rec_s, ws.gdn_out,
                    static_cast<int>(m.linear_num_key_heads), static_cast<int>(m.linear_num_value_heads),
                    static_cast<int>(m.linear_key_head_dim), static_cast<int>(m.linear_value_head_dim),
                    static_cast<int>(m.linear_conv_kernel_dim),
                    is_rotated ? static_cast<int>(had_out_block) : 0,
                    m.rms_norm_eps, stream, ws.gdn_out_h2);
                cuda_kernels::launch_gemv(
                    ws.gdn_out, ws.gdn_out_h2, lg.gdn.w_out.data, lg.gdn.w_out.scales, lg.gdn.w_out.bias,
                    x_res_s, D, static_cast<int>(lg.gdn.w_out.in_f), lg.gdn.w_out.dtype, true, stream);
                maybe_launch_lora(apply_lora, l, codi::tp::LoraTargetId::GDN_OUT_PROJ,
                                  ws.gdn_out, static_cast<int>(lg.gdn.w_out.in_f), x_res_s, D,
                                  nullptr, slot_id, D, static_cast<int>(lg.gdn.w_out.in_f), 0, 0, 1, ws.gdn_out_h2);
            } else {
                void* kc_s = static_cast<uint8_t*>(lg.attn.k_cache) + static_cast<size_t>(slot_id) * lg.attn.kv_slot_bytes;
                void* vc_s = static_cast<uint8_t*>(lg.attn.v_cache) + static_cast<size_t>(slot_id) * lg.attn.kv_slot_bytes;
                __half* ks_s = lg.attn.k_scales ? (lg.attn.k_scales + static_cast<size_t>(slot_id) * lg.attn.scale_slot_elems) : nullptr;
                __half* vs_s = lg.attn.v_scales ? (lg.attn.v_scales + static_cast<size_t>(slot_id) * lg.attn.scale_slot_elems) : nullptr;
                cuda_kernels::launch_gemv(
                    ws.x_norm, ws.x_norm_h2, lg.attn.w_qkvg.data, lg.attn.w_qkvg.scales, lg.attn.w_qkvg.bias,
                    ws.proj_buf, static_cast<int>(lg.attn.w_qkvg.out_f), D, lg.attn.w_qkvg.dtype, false, stream);
                maybe_launch_lora_triple(apply_lora, l,
                                         codi::tp::LoraTargetId::ATTN_Q_PROJ, q_proj_out, 0,
                                         codi::tp::LoraTargetId::ATTN_K_PROJ, kv_dim,     q_proj_out,
                                         codi::tp::LoraTargetId::ATTN_V_PROJ, kv_dim,     q_proj_out + kv_dim,
                                         ws.x_norm, ws.x_norm_h2, D, ws.proj_buf, static_cast<int>(lg.attn.w_qkvg.out_f),
                                         nullptr, slot_id, D, 1);
                cuda_kernels::launch_qsa_prep_write(
                    ws.proj_buf, lg.attn.q_norm_w, lg.attn.k_norm_w, d_pos_s, ws.d_slot_prefix_len + slot_id,
                    ws.q_work, m.attn_output_gate ? ws.gate_buf : nullptr,
                    kc_s, ks_s, vc_s, vs_s,
                    static_cast<int>(m.num_attention_heads), static_cast<int>(m.num_key_value_heads),
                    static_cast<int>(m.head_dim), m.attn_output_gate, static_cast<int>(rotary_dim),
                    m.rope_theta, m.rms_norm_eps, m.kv_int8_hadamard, stream);
                cuda_kernels::launch_qsa_decode_and_reduce(
                    ws.q_work, m.attn_output_gate ? ws.gate_buf : nullptr,
                    lg.attn.snap_k_cache, lg.attn.snap_k_scales, lg.attn.snap_v_cache, lg.attn.snap_v_scales,
                    kc_s, ks_s, vc_s, vs_s,
                    d_pos_s, ws.d_slot_prefix_len + slot_id, ws.attn_part_o, ws.attn_part_ml, ws.attn_out,
                    static_cast<int>(m.num_attention_heads), static_cast<int>(m.num_key_value_heads),
                    static_cast<int>(m.head_dim),
                    is_rotated ? static_cast<int>(had_o_block) : 0,
                    m.kv_int8_hadamard, stream, ws.attn_out_h2);
                cuda_kernels::launch_gemv(
                    ws.attn_out, ws.attn_out_h2, lg.attn.w_o.data, lg.attn.w_o.scales, lg.attn.w_o.bias,
                    x_res_s, D, static_cast<int>(lg.attn.w_o.in_f), lg.attn.w_o.dtype, true, stream);
                maybe_launch_lora(apply_lora, l, codi::tp::LoraTargetId::ATTN_O_PROJ,
                                  ws.attn_out, static_cast<int>(lg.attn.w_o.in_f), x_res_s, D,
                                  nullptr, slot_id, D, static_cast<int>(lg.attn.w_o.in_f), 0, 0, 1, ws.attn_out_h2);
            }

            cuda_kernels::launch_rmsnorm(x_res_s, lg.post_norm_w, ws.x_norm, ws.x_norm_h2, D, m.rms_norm_eps, stream);
            cuda_kernels::launch_gemv(
                ws.x_norm, ws.x_norm_h2, lg.mlp.w_gate_up.data, lg.mlp.w_gate_up.scales, lg.mlp.w_gate_up.bias,
                ws.proj_buf, static_cast<int>(lg.mlp.w_gate_up.out_f), D, lg.mlp.w_gate_up.dtype, false, stream);
            maybe_launch_lora_pair(apply_lora, l,
                                   codi::tp::LoraTargetId::MLP_GATE, inter, 0, mlp_blk,
                                   codi::tp::LoraTargetId::MLP_UP,   inter, 0, mlp_blk,
                                   ws.x_norm, ws.x_norm_h2, D, ws.proj_buf, 2 * inter,
                                   nullptr, slot_id, D, 1);
            cuda_kernels::launch_mlp_swiglu_had(
                ws.proj_buf, ws.mlp_act, inter,
                is_rotated ? static_cast<int>(had_down_block) : 0, stream, ws.mlp_act_h2);
            cuda_kernels::launch_gemv(
                ws.mlp_act, ws.mlp_act_h2, lg.mlp.w_down.data, lg.mlp.w_down.scales, lg.mlp.w_down.bias,
                x_res_s, D, static_cast<int>(lg.mlp.w_down.in_f), lg.mlp.w_down.dtype, true, stream);
            maybe_launch_lora(apply_lora, l, codi::tp::LoraTargetId::MLP_DOWN,
                              ws.mlp_act, static_cast<int>(lg.mlp.w_down.in_f), x_res_s, D,
                              nullptr, slot_id, D, static_cast<int>(lg.mlp.w_down.in_f), 0, 0, 1, ws.mlp_act_h2);
        }
        if (stop_layer == m.num_layers) {
            cuda_kernels::launch_increment_pos(d_pos_s, stream);
        }
    }

    void enqueue_all_layers(bool apply_lora = false) {
        enqueue_all_layers_slot(0, apply_lora);
    }

    void enqueue_lm_head_and_argmax(bool apply_lora = false) {
        const auto& m = file.manifest();
        const int D = static_cast<int>(m.hidden_size);
        cuda_kernels::launch_rmsnorm(ws.x_res, d_norm_w, ws.x_norm, nullptr, D, m.rms_norm_eps, stream);
        maybe_launch_lora(apply_lora, m.num_layers - 1, codi::tp::LoraTargetId::READOUT_HEAD,
                          ws.x_norm, D, ws.x_norm, D,
                          nullptr, 0, D, D, 0, 0, 1);
        cuda_kernels::launch_gemv(
            ws.x_norm, nullptr, lm_head.data, lm_head.scales, lm_head.bias,
            ws.logits, static_cast<int>(m.active_vocab_size), D,
            lm_head.dtype, false, stream);
        cuda_kernels::launch_argmax_deterministic(
            ws.logits, d_act_to_orig, ws.argmax_vals, ws.argmax_idxs, ws.d_out_token,
            static_cast<int>(m.active_vocab_size), stream);
    }

    bool ensure_codi_graph(uint32_t k, bool apply_lora = false, std::string* err_out = nullptr) {
        cudaGraph_t& g = apply_lora ? codi_graph_lora : codi_graph;
        cudaGraphExec_t& ge = apply_lora ? codi_graph_lora_exec : codi_graph_exec;
        uint32_t& gk = apply_lora ? codi_graph_lora_k : codi_graph_k;
        if (ge && gk == k) return true;
        if (ge) { cudaGraphExecDestroy(ge); ge = nullptr; }
        if (g) { cudaGraphDestroy(g); g = nullptr; }

        const auto& m = file.manifest();
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (uint32_t step = 0; step < k; ++step) {
            cuda_kernels::launch_codi_bridge(
                ws.x_res, d_h_outer, is_rotated ? d_gamma_final : d_norm_w, ws.d_cur_pos,
                static_cast<int>(m.hidden_size), static_cast<int>(h_outer_dim),
                m.rms_norm_eps, is_rotated, stream);
            enqueue_all_layers(apply_lora);
        }
        enqueue_lm_head_and_argmax(apply_lora);
        CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        gk = k;
        return true;
    }

    bool ensure_codi_step_graph(uint32_t k, bool apply_lora = false, std::string* err_out = nullptr) {
        cudaGraph_t& g = apply_lora ? codi_step_graph_lora : codi_step_graph;
        cudaGraphExec_t& ge = apply_lora ? codi_step_graph_lora_exec : codi_step_graph_exec;
        uint32_t& gk = apply_lora ? codi_step_graph_lora_k : codi_step_graph_k;
        if (ge && gk == k) return true;
        if (ge) { cudaGraphExecDestroy(ge); ge = nullptr; }
        if (g) { cudaGraphDestroy(g); g = nullptr; }

        const auto& m = file.manifest();
        const int D = static_cast<int>(m.hidden_size);
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (uint32_t step = 0; step < k; ++step) {
            cuda_kernels::launch_codi_bridge(
                ws.x_res, d_h_outer, is_rotated ? d_gamma_final : d_norm_w, ws.d_cur_pos,
                D, static_cast<int>(h_outer_dim),
                m.rms_norm_eps, is_rotated, stream);
            if (step + 1 == k && slot_x_mid_layer > 0 && slot_x_mid_layer + 1 < m.num_layers && ws.d_x_mid) {
                enqueue_all_layers_slot(0, apply_lora, 0, slot_x_mid_layer + 1);
                cudaMemcpyAsync(ws.d_x_mid, ws.x_res, static_cast<size_t>(D) * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream);
                enqueue_all_layers_slot(0, apply_lora, slot_x_mid_layer + 1, m.num_layers);
            } else {
                enqueue_all_layers(apply_lora);
            }
        }
        CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        gk = k;
        return true;
    }

    bool ensure_prefill_1_graph(std::string* err_out = nullptr) {
        if (prefill_1_graph_exec) return true;
        const auto& m = file.manifest();
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        cuda_kernels::launch_embed_lookup(
            embed_tokens.data, embed_tokens.scales, embed_tokens.dtype,
            ws.d_in_token, d_orig_to_act, m.full_vocab_size, embed_fallback_act_id,
            ws.x_res, static_cast<int>(m.hidden_size), stream);
        enqueue_all_layers(false);
        CUDA_CHECK(cudaStreamEndCapture(stream, &prefill_1_graph));
        CUDA_CHECK(cudaGraphInstantiate(&prefill_1_graph_exec, prefill_1_graph, nullptr, nullptr, 0));
        return true;
    }

    bool ensure_prefill_chunk_graph(int M, std::string* err_out = nullptr) {
        if (M < 2 || M > cuda_kernels::kPrefillTile) return false;
        if (prefill_chunk_graph_execs[M]) return true;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        enqueue_layers_chunk_device_slot(0, M, false, false);
        CUDA_CHECK(cudaStreamEndCapture(stream, &prefill_chunk_graphs[M]));
        CUDA_CHECK(cudaGraphInstantiate(&prefill_chunk_graph_execs[M], prefill_chunk_graphs[M], nullptr, nullptr, 0));
        return true;
    }

    bool ensure_decode_graph(bool apply_lora = false, std::string* err_out = nullptr) {
        cudaGraph_t& g = apply_lora ? decode_graph_lora : decode_graph;
        cudaGraphExec_t& ge = apply_lora ? decode_graph_lora_exec : decode_graph_exec;
        if (ge) return true;
        const auto& m = file.manifest();
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        cuda_kernels::launch_embed_lookup(
            embed_tokens.data, embed_tokens.scales, embed_tokens.dtype,
            ws.d_in_token, d_orig_to_act, m.full_vocab_size, embed_fallback_act_id,
            ws.x_res, static_cast<int>(m.hidden_size), stream);
        enqueue_all_layers(apply_lora);
        enqueue_lm_head_and_argmax(apply_lora);
        CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        return true;
    }

    // Prefill batcheado en chunks de M <= kPrefillTile (16): lee cada peso lineal 1 SOLA VEZ por chunk!
    // Ejecuta 1 chunk de 2 <= M <= kPrefillTile tokens ya copiados en ws.d_in_tokens_b (100% capturable en CUDA Graph!).
    // Si save_gdn_inputs == true, guarda qkvz/ab de cada capa GDN en bak_qkvz/bak_ab para rollback sin GEMMs (<0.4 ms!).
    void enqueue_layers_chunk_device_slot(uint32_t slot_id, int M, bool save_gdn_inputs = false, bool apply_lora = false) {
        const auto& m = file.manifest();
        const int D = static_cast<int>(m.hidden_size);
        const int conv_dim = static_cast<int>(2 * m.linear_num_key_heads * m.linear_key_head_dim +
                                              m.linear_num_value_heads * m.linear_value_head_dim);
        const int val_dim = static_cast<int>(m.linear_num_value_heads * m.linear_value_head_dim);
        const int hv = static_cast<int>(m.linear_num_value_heads);
        const int q_dim = static_cast<int>(m.num_attention_heads * m.head_dim);
        const int q_proj_out = (m.attn_output_gate ? 2 : 1) * q_dim;
        const int kv_dim = static_cast<int>(m.num_key_value_heads * m.head_dim);
        const int ab_dim = 2 * hv;
        const int inter = static_cast<int>(m.intermediate_size);
        const int mlp_blk = mlp_interleave_block();
        float* x_res_s = ws.x_res + static_cast<size_t>(slot_id) * D;
        int32_t* d_pos_s = ws.d_cur_pos + slot_id;

        cuda_kernels::launch_init_pos_range(d_pos_s, ws.d_pos_b, M, stream);
        cuda_kernels::launch_embed_lookup_batch(
            embed_tokens.data, embed_tokens.scales, embed_tokens.dtype,
            ws.d_in_tokens_b, d_orig_to_act, m.full_vocab_size, embed_fallback_act_id,
            ws.x_res_b, D, M, stream);

        for (uint32_t l = 0; l < m.num_layers; ++l) {
            auto& lg = layers[l];
            cuda_kernels::launch_rmsnorm_batch(ws.x_res_b, lg.in_norm_w, ws.x_norm_b, D, M, m.rms_norm_eps, stream);

            if (!lg.is_full_attn) {
                float* conv_s = lg.gdn.conv_state + static_cast<size_t>(slot_id) * lg.gdn.conv_state_elems;
                float* rec_s  = lg.gdn.recurrent_state + static_cast<size_t>(slot_id) * lg.gdn.recurrent_state_elems;
                const int qkvz_out = static_cast<int>(lg.gdn.w_qkvz.out_f);
                float* qkvz_dst = save_gdn_inputs ? lg.gdn.bak_qkvz : ws.proj_buf_b;
                float* ab_dst   = save_gdn_inputs ? lg.gdn.bak_ab   : ws.ab_buf_b;
                cuda_kernels::launch_gemm_batch(
                    ws.x_norm_b, lg.gdn.w_qkvz.data, lg.gdn.w_qkvz.scales, lg.gdn.w_qkvz.bias,
                    qkvz_dst, qkvz_out, D, M, lg.gdn.w_qkvz.dtype, false, stream);
                maybe_launch_lora_pair(apply_lora, l,
                                       codi::tp::LoraTargetId::GDN_IN_QKV, conv_dim, 0, 0,
                                       codi::tp::LoraTargetId::GDN_IN_Z,   val_dim,  conv_dim, 0,
                                       ws.x_norm_b, nullptr, D, qkvz_dst, qkvz_out,
                                       nullptr, slot_id, D, M);
                cuda_kernels::launch_gemm_batch(
                    ws.x_norm_b, lg.gdn.w_ab.data, lg.gdn.w_ab.scales, lg.gdn.w_ab.bias,
                    ab_dst, ab_dim, D, M, lg.gdn.w_ab.dtype, false, stream);
                maybe_launch_lora_pair(apply_lora, l,
                                       codi::tp::LoraTargetId::GDN_IN_B, hv, 0,  0,
                                       codi::tp::LoraTargetId::GDN_IN_A, hv, hv, 0,
                                       ws.x_norm_b, nullptr, D, ab_dst, ab_dim,
                                       nullptr, slot_id, D, M);
                cuda_kernels::launch_gdn_fused_batch(
                    qkvz_dst, ab_dst,
                    lg.gdn.conv_w, lg.gdn.conv_b, lg.gdn.A_log, lg.gdn.dt_bias, lg.gdn.norm_w,
                    conv_s, ws.conv_scratch_b, rec_s, ws.gdn_out_b,
                    static_cast<int>(m.linear_num_key_heads), static_cast<int>(m.linear_num_value_heads),
                    static_cast<int>(m.linear_key_head_dim), static_cast<int>(m.linear_value_head_dim),
                    static_cast<int>(m.linear_conv_kernel_dim),
                    is_rotated ? static_cast<int>(had_out_block) : 0,
                    M, m.rms_norm_eps, stream);
                cuda_kernels::launch_gemm_batch(
                    ws.gdn_out_b, lg.gdn.w_out.data, lg.gdn.w_out.scales, lg.gdn.w_out.bias,
                    ws.x_res_b, D, static_cast<int>(lg.gdn.w_out.in_f), M, lg.gdn.w_out.dtype, true, stream);
                maybe_launch_lora(apply_lora, l, codi::tp::LoraTargetId::GDN_OUT_PROJ,
                                  ws.gdn_out_b, static_cast<int>(lg.gdn.w_out.in_f), ws.x_res_b, D,
                                  nullptr, slot_id, D, static_cast<int>(lg.gdn.w_out.in_f), 0, 0, M);
            } else {
                void* kc_s = static_cast<uint8_t*>(lg.attn.k_cache) + static_cast<size_t>(slot_id) * lg.attn.kv_slot_bytes;
                void* vc_s = static_cast<uint8_t*>(lg.attn.v_cache) + static_cast<size_t>(slot_id) * lg.attn.kv_slot_bytes;
                __half* ks_s = lg.attn.k_scales ? (lg.attn.k_scales + static_cast<size_t>(slot_id) * lg.attn.scale_slot_elems) : nullptr;
                __half* vs_s = lg.attn.v_scales ? (lg.attn.v_scales + static_cast<size_t>(slot_id) * lg.attn.scale_slot_elems) : nullptr;
                const int qkvg_out = static_cast<int>(lg.attn.w_qkvg.out_f);
                cuda_kernels::launch_gemm_batch(
                    ws.x_norm_b, lg.attn.w_qkvg.data, lg.attn.w_qkvg.scales, lg.attn.w_qkvg.bias,
                    ws.proj_buf_b, qkvg_out, D, M, lg.attn.w_qkvg.dtype, false, stream);
                maybe_launch_lora_triple(apply_lora, l,
                                         codi::tp::LoraTargetId::ATTN_Q_PROJ, q_proj_out, 0,
                                         codi::tp::LoraTargetId::ATTN_K_PROJ, kv_dim,     q_proj_out,
                                         codi::tp::LoraTargetId::ATTN_V_PROJ, kv_dim,     q_proj_out + kv_dim,
                                         ws.x_norm_b, nullptr, D, ws.proj_buf_b, qkvg_out,
                                         nullptr, slot_id, D, M);
                cuda_kernels::launch_qsa_prep_write_batch(
                    ws.proj_buf_b, lg.attn.q_norm_w, lg.attn.k_norm_w,
                    ws.d_pos_b, ws.d_slot_prefix_len + slot_id,
                    ws.q_work_b, m.attn_output_gate ? ws.gate_buf_b : nullptr,
                    kc_s, ks_s, vc_s, vs_s,
                    static_cast<int>(m.num_attention_heads), static_cast<int>(m.num_key_value_heads),
                    static_cast<int>(m.head_dim), m.attn_output_gate, static_cast<int>(rotary_dim),
                    m.rope_theta, m.rms_norm_eps, M, m.kv_int8_hadamard, stream);
                cuda_kernels::launch_qsa_prefill_batch(
                    ws.q_work_b, m.attn_output_gate ? ws.gate_buf_b : nullptr,
                    lg.attn.snap_k_cache, lg.attn.snap_k_scales, lg.attn.snap_v_cache, lg.attn.snap_v_scales,
                    kc_s, ks_s, vc_s, vs_s,
                    d_pos_s, ws.d_slot_prefix_len + slot_id, ws.attn_part_o_b, ws.attn_part_ml_b, ws.attn_out_b,
                    static_cast<int>(m.num_attention_heads), static_cast<int>(m.num_key_value_heads),
                    static_cast<int>(m.head_dim),
                    is_rotated ? static_cast<int>(had_o_block) : 0,
                    M, m.kv_int8_hadamard, stream);
                cuda_kernels::launch_gemm_batch(
                    ws.attn_out_b, lg.attn.w_o.data, lg.attn.w_o.scales, lg.attn.w_o.bias,
                    ws.x_res_b, D, static_cast<int>(lg.attn.w_o.in_f), M, lg.attn.w_o.dtype, true, stream);
                maybe_launch_lora(apply_lora, l, codi::tp::LoraTargetId::ATTN_O_PROJ,
                                  ws.attn_out_b, static_cast<int>(lg.attn.w_o.in_f), ws.x_res_b, D,
                                  nullptr, slot_id, D, static_cast<int>(lg.attn.w_o.in_f), 0, 0, M);
            }

            cuda_kernels::launch_rmsnorm_batch(ws.x_res_b, lg.post_norm_w, ws.x_norm_b, D, M, m.rms_norm_eps, stream);
            cuda_kernels::launch_gemm_batch(
                ws.x_norm_b, lg.mlp.w_gate_up.data, lg.mlp.w_gate_up.scales, lg.mlp.w_gate_up.bias,
                ws.proj_buf_b, static_cast<int>(lg.mlp.w_gate_up.out_f), D, M, lg.mlp.w_gate_up.dtype, false, stream);
            maybe_launch_lora_pair(apply_lora, l,
                                   codi::tp::LoraTargetId::MLP_GATE, inter, 0, mlp_blk,
                                   codi::tp::LoraTargetId::MLP_UP,   inter, 0, mlp_blk,
                                   ws.x_norm_b, nullptr, D, ws.proj_buf_b, 2 * inter,
                                   nullptr, slot_id, D, M);
            cuda_kernels::launch_mlp_swiglu_had_batch(
                ws.proj_buf_b, ws.mlp_act_b, inter,
                is_rotated ? static_cast<int>(had_down_block) : 0, M, stream);
            cuda_kernels::launch_gemm_batch(
                ws.mlp_act_b, lg.mlp.w_down.data, lg.mlp.w_down.scales, lg.mlp.w_down.bias,
                ws.x_res_b, D, static_cast<int>(lg.mlp.w_down.in_f), M, lg.mlp.w_down.dtype, true, stream);
            maybe_launch_lora(apply_lora, l, codi::tp::LoraTargetId::MLP_DOWN,
                              ws.mlp_act_b, static_cast<int>(lg.mlp.w_down.in_f), ws.x_res_b, D,
                              nullptr, slot_id, D, static_cast<int>(lg.mlp.w_down.in_f), 0, 0, M);
        }

        cudaMemcpyAsync(
            x_res_s, ws.x_res_b + static_cast<size_t>(M - 1) * D,
            static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        cuda_kernels::launch_add_pos(d_pos_s, M, stream);
    }

    void enqueue_layers_chunk_device(int M, bool save_gdn_inputs = false, bool apply_lora = false) {
        enqueue_layers_chunk_device_slot(0, M, save_gdn_inputs, apply_lora);
    }

    void enqueue_layers_chunk_slot(uint32_t slot_id, const uint32_t* ids, int M, bool save_gdn_inputs = false, bool apply_lora = false) {
        const auto& m = file.manifest();
        const int D = static_cast<int>(m.hidden_size);
        if (slot_id == 0 && !save_gdn_inputs && !apply_lora) {
            if (M == 1) {
                cudaMemcpyAsync(ws.d_in_token, ids, sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
                if (ensure_prefill_1_graph()) {
                    cudaGraphLaunch(prefill_1_graph_exec, stream);
                    return;
                }
            } else if (M >= 2 && M <= cuda_kernels::kPrefillTile) {
                cudaMemcpyAsync(ws.d_in_tokens_b, ids, static_cast<size_t>(M) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
                if (ensure_prefill_chunk_graph(M)) {
                    cudaGraphLaunch(prefill_chunk_graph_execs[M], stream);
                    return;
                }
            }
        }
        if (M == 1) {
            uint32_t tok = ids[0];
            cudaMemcpyAsync(ws.d_in_token, &tok, sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
            cuda_kernels::launch_embed_lookup(
                embed_tokens.data, embed_tokens.scales, embed_tokens.dtype,
                ws.d_in_token, d_orig_to_act, m.full_vocab_size, embed_fallback_act_id,
                ws.x_res + static_cast<size_t>(slot_id) * D, D, stream);
            enqueue_all_layers_slot(slot_id, apply_lora);
            return;
        }
        cudaMemcpyAsync(ws.d_in_tokens_b, ids, static_cast<size_t>(M) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
        enqueue_layers_chunk_device_slot(slot_id, M, save_gdn_inputs, apply_lora);
    }

    // Forward multi-slot sobre B <= kPrefillTile slots independientes (1 sola lectura de pesos por capa!).
    // Requiere ws.d_slot_ids_b[0..B-1] y ws.x_res_b[0..B-1] ya poblados. 100% capturable en CUDA Graph!
    void enqueue_all_layers_multislot(int B, bool apply_lora = false, uint32_t start_layer = 0, uint32_t end_layer = 0) {
        const auto& m = file.manifest();
        const uint32_t stop_layer = (end_layer > 0 && end_layer < m.num_layers) ? end_layer : m.num_layers;
        const int D = static_cast<int>(m.hidden_size);
        const int conv_dim = static_cast<int>(2 * m.linear_num_key_heads * m.linear_key_head_dim +
                                              m.linear_num_value_heads * m.linear_value_head_dim);
        const int val_dim = static_cast<int>(m.linear_num_value_heads * m.linear_value_head_dim);
        const int hv = static_cast<int>(m.linear_num_value_heads);
        const int ab_dim = 2 * hv;
        const int q_dim = static_cast<int>(m.num_attention_heads * m.head_dim);
        const int q_proj_out = (m.attn_output_gate ? 2 : 1) * q_dim;
        const int kv_dim = static_cast<int>(m.num_key_value_heads * m.head_dim);
        const int inter = static_cast<int>(m.intermediate_size);
        const int mlp_blk = mlp_interleave_block();

        for (uint32_t l = start_layer; l < stop_layer; ++l) {
            auto& lg = layers[l];
            cuda_kernels::launch_rmsnorm_batch(ws.x_res_b, lg.in_norm_w, ws.x_norm_b, D, B, m.rms_norm_eps, stream);

            if (!lg.is_full_attn) {
                const int qkvz_out = static_cast<int>(lg.gdn.w_qkvz.out_f);
                cuda_kernels::launch_gemm_batch(
                    ws.x_norm_b, lg.gdn.w_qkvz.data, lg.gdn.w_qkvz.scales, lg.gdn.w_qkvz.bias,
                    ws.proj_buf_b, qkvz_out, D, B, lg.gdn.w_qkvz.dtype, false, stream);
                maybe_launch_lora_pair(apply_lora, l,
                                       codi::tp::LoraTargetId::GDN_IN_QKV, conv_dim, 0, 0,
                                       codi::tp::LoraTargetId::GDN_IN_Z,   val_dim,  conv_dim, 0,
                                       ws.x_norm_b, nullptr, D, ws.proj_buf_b, qkvz_out,
                                       ws.d_slot_ids_b, 0, D, B);
                cuda_kernels::launch_gemm_batch(
                    ws.x_norm_b, lg.gdn.w_ab.data, lg.gdn.w_ab.scales, lg.gdn.w_ab.bias,
                    ws.ab_buf_b, ab_dim, D, B, lg.gdn.w_ab.dtype, false, stream);
                maybe_launch_lora_pair(apply_lora, l,
                                       codi::tp::LoraTargetId::GDN_IN_B, hv, 0,  0,
                                       codi::tp::LoraTargetId::GDN_IN_A, hv, hv, 0,
                                       ws.x_norm_b, nullptr, D, ws.ab_buf_b, ab_dim,
                                       ws.d_slot_ids_b, 0, D, B);
                cuda_kernels::launch_gdn_fused_multislot(
                    ws.proj_buf_b, ws.ab_buf_b,
                    lg.gdn.conv_w, lg.gdn.conv_b, lg.gdn.A_log, lg.gdn.dt_bias, lg.gdn.norm_w,
                    lg.gdn.conv_state, lg.gdn.conv_state_elems, ws.conv_scratch_b,
                    lg.gdn.recurrent_state, lg.gdn.recurrent_state_elems,
                    ws.gdn_out_b, ws.d_slot_ids_b,
                    static_cast<int>(m.linear_num_key_heads), static_cast<int>(m.linear_num_value_heads),
                    static_cast<int>(m.linear_key_head_dim), static_cast<int>(m.linear_value_head_dim),
                    static_cast<int>(m.linear_conv_kernel_dim),
                    is_rotated ? static_cast<int>(had_out_block) : 0,
                    B, m.rms_norm_eps, stream);
                cuda_kernels::launch_gemm_batch(
                    ws.gdn_out_b, lg.gdn.w_out.data, lg.gdn.w_out.scales, lg.gdn.w_out.bias,
                    ws.x_res_b, D, static_cast<int>(lg.gdn.w_out.in_f), B, lg.gdn.w_out.dtype, true, stream);
                maybe_launch_lora(apply_lora, l, codi::tp::LoraTargetId::GDN_OUT_PROJ,
                                  ws.gdn_out_b, static_cast<int>(lg.gdn.w_out.in_f), ws.x_res_b, D,
                                  ws.d_slot_ids_b, 0, D, static_cast<int>(lg.gdn.w_out.in_f), 0, 0, B);
            } else {
                const int qkvg_out = static_cast<int>(lg.attn.w_qkvg.out_f);
                cuda_kernels::launch_gemm_batch(
                    ws.x_norm_b, lg.attn.w_qkvg.data, lg.attn.w_qkvg.scales, lg.attn.w_qkvg.bias,
                    ws.proj_buf_b, qkvg_out, D, B, lg.attn.w_qkvg.dtype, false, stream);
                maybe_launch_lora_triple(apply_lora, l,
                                         codi::tp::LoraTargetId::ATTN_Q_PROJ, q_proj_out, 0,
                                         codi::tp::LoraTargetId::ATTN_K_PROJ, kv_dim,     q_proj_out,
                                         codi::tp::LoraTargetId::ATTN_V_PROJ, kv_dim,     q_proj_out + kv_dim,
                                         ws.x_norm_b, nullptr, D, ws.proj_buf_b, qkvg_out,
                                         ws.d_slot_ids_b, 0, D, B);
                cuda_kernels::launch_qsa_prep_write_multislot(
                    ws.proj_buf_b, lg.attn.q_norm_w, lg.attn.k_norm_w, ws.d_cur_pos, ws.d_slot_prefix_len, ws.d_slot_ids_b,
                    ws.q_work_b, m.attn_output_gate ? ws.gate_buf_b : nullptr,
                    lg.attn.k_cache, lg.attn.k_scales, lg.attn.v_cache, lg.attn.v_scales,
                    lg.attn.kv_slot_elems, lg.attn.scale_slot_elems,
                    static_cast<int>(m.num_attention_heads), static_cast<int>(m.num_key_value_heads),
                    static_cast<int>(m.head_dim), m.attn_output_gate, static_cast<int>(rotary_dim),
                    m.rope_theta, m.rms_norm_eps, B, m.kv_int8_hadamard, stream);
                cuda_kernels::launch_qsa_decode_and_reduce_multislot(
                    ws.q_work_b, m.attn_output_gate ? ws.gate_buf_b : nullptr,
                    lg.attn.snap_k_cache, lg.attn.snap_k_scales, lg.attn.snap_v_cache, lg.attn.snap_v_scales,
                    lg.attn.k_cache, lg.attn.k_scales, lg.attn.v_cache, lg.attn.v_scales,
                    lg.attn.kv_slot_elems, lg.attn.scale_slot_elems,
                    ws.d_cur_pos, ws.d_slot_prefix_len, ws.d_slot_ids_b,
                    ws.attn_part_o_b, ws.attn_part_ml_b, ws.attn_out_b,
                    static_cast<int>(m.num_attention_heads), static_cast<int>(m.num_key_value_heads),
                    static_cast<int>(m.head_dim),
                    is_rotated ? static_cast<int>(had_o_block) : 0,
                    B, m.kv_int8_hadamard, stream);
                cuda_kernels::launch_gemm_batch(
                    ws.attn_out_b, lg.attn.w_o.data, lg.attn.w_o.scales, lg.attn.w_o.bias,
                    ws.x_res_b, D, static_cast<int>(lg.attn.w_o.in_f), B, lg.attn.w_o.dtype, true, stream);
                maybe_launch_lora(apply_lora, l, codi::tp::LoraTargetId::ATTN_O_PROJ,
                                  ws.attn_out_b, static_cast<int>(lg.attn.w_o.in_f), ws.x_res_b, D,
                                  ws.d_slot_ids_b, 0, D, static_cast<int>(lg.attn.w_o.in_f), 0, 0, B);
            }

            cuda_kernels::launch_rmsnorm_batch(ws.x_res_b, lg.post_norm_w, ws.x_norm_b, D, B, m.rms_norm_eps, stream);
            cuda_kernels::launch_gemm_batch(
                ws.x_norm_b, lg.mlp.w_gate_up.data, lg.mlp.w_gate_up.scales, lg.mlp.w_gate_up.bias,
                ws.proj_buf_b, static_cast<int>(lg.mlp.w_gate_up.out_f), D, B, lg.mlp.w_gate_up.dtype, false, stream);
            maybe_launch_lora_pair(apply_lora, l,
                                   codi::tp::LoraTargetId::MLP_GATE, inter, 0, mlp_blk,
                                   codi::tp::LoraTargetId::MLP_UP,   inter, 0, mlp_blk,
                                   ws.x_norm_b, nullptr, D, ws.proj_buf_b, 2 * inter,
                                   ws.d_slot_ids_b, 0, D, B);
            cuda_kernels::launch_mlp_swiglu_had_batch(
                ws.proj_buf_b, ws.mlp_act_b, inter,
                is_rotated ? static_cast<int>(had_down_block) : 0, B, stream);
            cuda_kernels::launch_gemm_batch(
                ws.mlp_act_b, lg.mlp.w_down.data, lg.mlp.w_down.scales, lg.mlp.w_down.bias,
                ws.x_res_b, D, static_cast<int>(lg.mlp.w_down.in_f), B, lg.mlp.w_down.dtype, true, stream);
            maybe_launch_lora(apply_lora, l, codi::tp::LoraTargetId::MLP_DOWN,
                              ws.mlp_act_b, static_cast<int>(lg.mlp.w_down.in_f), ws.x_res_b, D,
                              ws.d_slot_ids_b, 0, D, static_cast<int>(lg.mlp.w_down.in_f), 0, 0, B);
        }
        if (stop_layer == m.num_layers) {
            cuda_kernels::launch_increment_pos_multislot(ws.d_cur_pos, ws.d_slot_ids_b, B, stream);
        }
    }

    bool ensure_decode_batch_graph(int B, bool apply_lora = false) {
        cudaGraph_t& g = apply_lora ? decode_batch_graphs_lora[B] : decode_batch_graphs[B];
        cudaGraphExec_t& ge = apply_lora ? decode_batch_graph_lora_execs[B] : decode_batch_graph_execs[B];
        if (ge) return true;
        const auto& m = file.manifest();
        const int D = static_cast<int>(m.hidden_size);
        const int V = static_cast<int>(m.active_vocab_size);

        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess) return false;
        cuda_kernels::launch_embed_lookup_batch(
            embed_tokens.data, embed_tokens.scales, embed_tokens.dtype,
            ws.d_in_tokens_b, d_orig_to_act, m.full_vocab_size, embed_fallback_act_id,
            ws.x_res_b, D, B, stream);
        enqueue_all_layers_multislot(B, apply_lora);
        cuda_kernels::launch_scatter_x_res_slots(ws.x_res_b, ws.d_slot_ids_b, ws.x_res, D, B, stream);
        cuda_kernels::launch_rmsnorm_batch(ws.x_res_b, d_norm_w, ws.x_norm_b, D, B, m.rms_norm_eps, stream);
        maybe_launch_lora(apply_lora, m.num_layers - 1, codi::tp::LoraTargetId::READOUT_HEAD,
                          ws.x_norm_b, D, ws.x_norm_b, D,
                          ws.d_slot_ids_b, 0, D, D, 0, 0, B);
        cuda_kernels::launch_gemm_batch(
            ws.x_norm_b, lm_head.data, lm_head.scales, lm_head.bias,
            ws.logits_b, V, D, B, lm_head.dtype, false, stream);
        cuda_kernels::launch_argmax_deterministic_batch(
            ws.logits_b, d_act_to_orig, ws.argmax_vals, ws.argmax_idxs, ws.d_verify_preds, V, B, stream);
        if (cudaStreamEndCapture(stream, &g) != cudaSuccess) return false;
        if (cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0) != cudaSuccess) return false;
        return true;
    }

    bool ensure_verify_graph(int M, bool apply_lora = false) {
        cudaGraph_t& g = apply_lora ? verify_graphs_lora[M] : verify_graphs[M];
        cudaGraphExec_t& ge = apply_lora ? verify_graph_lora_execs[M] : verify_graph_execs[M];
        if (ge) return true;
        const auto& m = file.manifest();
        const int D = static_cast<int>(m.hidden_size);
        const int V = static_cast<int>(m.active_vocab_size);

        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess) return false;
        cudaMemcpyAsync(ws.d_pos_bak, ws.d_cur_pos, sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
        for (uint32_t l = 0; l < m.num_layers; ++l) {
            if (!layers[l].is_full_attn) {
                cudaMemcpyAsync(layers[l].gdn.bak_conv_state, layers[l].gdn.conv_state,
                                layers[l].gdn.conv_state_bytes, cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(layers[l].gdn.bak_recurrent_state, layers[l].gdn.recurrent_state,
                                layers[l].gdn.recurrent_state_bytes, cudaMemcpyDeviceToDevice, stream);
            }
        }
        enqueue_layers_chunk_device(M, true, apply_lora);
        cuda_kernels::launch_rmsnorm_batch(ws.x_res_b, d_norm_w, ws.x_norm_b, D, M, m.rms_norm_eps, stream);
        maybe_launch_lora(apply_lora, m.num_layers - 1, codi::tp::LoraTargetId::READOUT_HEAD,
                          ws.x_norm_b, D, ws.x_norm_b, D,
                          nullptr, 0, D, D, 0, 0, M);
        cuda_kernels::launch_gemm_batch(
            ws.x_norm_b, lm_head.data, lm_head.scales, lm_head.bias,
            ws.logits_b, V, D, M, lm_head.dtype, false, stream);
        cuda_kernels::launch_argmax_deterministic_batch(
            ws.logits_b, d_act_to_orig, ws.argmax_vals, ws.argmax_idxs, ws.d_verify_preds, V, M, stream);
        if (cudaStreamEndCapture(stream, &g) != cudaSuccess) return false;
        if (cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0) != cudaSuccess) return false;
        return true;
    }

    bool prefill_slot(uint32_t slot_id, const uint32_t* ids, size_t n) {
        if (hibernated || slot_id >= max_slots) return false;
        if (n == 0) return true;
        cudaSetDevice(device_index);
        const bool use_lora = slot_has_lora(slot_id);

        size_t offset = 0;
        while (offset < n) {
            int M = static_cast<int>(std::min<size_t>(cuda_kernels::kPrefillTile, n - offset));
            enqueue_layers_chunk_slot(slot_id, ids + offset, M, false, use_lora);
            offset += static_cast<size_t>(M);
        }
        return cudaStreamSynchronize(stream) == cudaSuccess;
    }

    bool prefill_tokens(const uint32_t* ids, size_t n) {
        return prefill_slot(0, ids, n);
    }

    bool step_codi_batch(const uint32_t* slot_ids, size_t batch_size, uint32_t num_steps) {
        if (hibernated || !slot_ids || batch_size == 0) return false;
        for (size_t i = 0; i < batch_size; ++i) {
            if (slot_ids[i] >= max_slots) return false;
        }
        if (num_steps == 0) return true;
        cudaSetDevice(device_index);
        const auto& m = file.manifest();
        const int D = static_cast<int>(m.hidden_size);

        // Fast-path B=1 slot 0: CUDA Graph persistente con GEMV x_h2 half2 + zero-smem hw2 + captura d_x_mid en GPU!
        if (batch_size == 1 && slot_ids[0] == 0) {
            const bool use_lora = slot_has_lora(0);
            if (ensure_codi_step_graph(num_steps, use_lora)) {
                cudaGraphExec_t exec = use_lora ? codi_step_graph_lora_exec : codi_step_graph_exec;
                if (cudaGraphLaunch(exec, stream) != cudaSuccess) return false;
                if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                slot0_x_mid_on_gpu = (slot_x_mid_layer > 0 && slot_x_mid_layer + 1 < m.num_layers && ws.d_x_mid != nullptr);
                return true;
            }
        }

        size_t off = 0;
        while (off < batch_size) {
            int B = static_cast<int>(std::min<size_t>(cuda_kernels::kPrefillTile, batch_size - off));
            const bool use_lora = any_slot_has_lora(slot_ids + off, static_cast<size_t>(B));
            if (cudaMemcpyAsync(ws.d_slot_ids_b, slot_ids + off, static_cast<size_t>(B) * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
            cuda_kernels::launch_gather_x_res_slots(ws.x_res, ws.d_slot_ids_b, ws.x_res_b, D, B, stream);
            for (uint32_t step = 0; step < num_steps; ++step) {
                cuda_kernels::launch_codi_bridge_batch(
                    ws.x_res_b, d_h_outer, is_rotated ? d_gamma_final : d_norm_w,
                    D, static_cast<int>(h_outer_dim), m.rms_norm_eps, is_rotated, B, stream);
                if (B == 1 && step + 1 == num_steps && slot_x_mid_layer > 0 && slot_x_mid_layer + 1 < m.num_layers) {
                    enqueue_all_layers_multislot(1, use_lora, 0, slot_x_mid_layer + 1);
                    uint32_t sid0 = slot_ids[off];
                    if (sid0 < slot_x_mid.size()) {
                        cudaMemcpyAsync(slot_x_mid[sid0].data(), ws.x_res_b, static_cast<size_t>(D) * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream);
                        if (sid0 == 0) slot0_x_mid_on_gpu = false;
                    }
                    enqueue_all_layers_multislot(1, use_lora, slot_x_mid_layer + 1, m.num_layers);
                } else {
                    enqueue_all_layers_multislot(B, use_lora);
                }
            }
            cuda_kernels::launch_scatter_x_res_slots(ws.x_res_b, ws.d_slot_ids_b, ws.x_res, D, B, stream);
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
            off += static_cast<size_t>(B);
        }
        return true;
    }

    bool run_codi_batch(const uint32_t* slot_ids, size_t batch_size, uint32_t num_steps, uint32_t* out_first_tokens) {
        if (hibernated || !slot_ids || !out_first_tokens || batch_size == 0) return false;
        if (batch_size == 1 && slot_ids[0] == 0) {
            return run_codi_and_sample_graph(num_steps, &out_first_tokens[0]);
        }
        for (size_t i = 0; i < batch_size; ++i) {
            if (slot_ids[i] >= max_slots) return false;
        }
        cudaSetDevice(device_index);
        const auto& m = file.manifest();
        const int D = static_cast<int>(m.hidden_size);
        const int V = static_cast<int>(m.active_vocab_size);

        size_t off = 0;
        while (off < batch_size) {
            int B = static_cast<int>(std::min<size_t>(cuda_kernels::kPrefillTile, batch_size - off));
            const bool use_lora = any_slot_has_lora(slot_ids + off, static_cast<size_t>(B));
            if (cudaMemcpyAsync(ws.d_slot_ids_b, slot_ids + off, static_cast<size_t>(B) * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
            cuda_kernels::launch_gather_x_res_slots(ws.x_res, ws.d_slot_ids_b, ws.x_res_b, D, B, stream);
            for (uint32_t step = 0; step < num_steps; ++step) {
                cuda_kernels::launch_codi_bridge_batch(
                    ws.x_res_b, d_h_outer, is_rotated ? d_gamma_final : d_norm_w,
                    D, static_cast<int>(h_outer_dim), m.rms_norm_eps, is_rotated, B, stream);
                if (B == 1 && step + 1 == num_steps && slot_x_mid_layer > 0 && slot_x_mid_layer + 1 < m.num_layers) {
                    enqueue_all_layers_multislot(1, use_lora, 0, slot_x_mid_layer + 1);
                    uint32_t sid0 = slot_ids[off];
                    if (sid0 < slot_x_mid.size()) {
                        cudaMemcpyAsync(slot_x_mid[sid0].data(), ws.x_res_b, static_cast<size_t>(D) * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream);
                    }
                    enqueue_all_layers_multislot(1, use_lora, slot_x_mid_layer + 1, m.num_layers);
                } else {
                    enqueue_all_layers_multislot(B, use_lora);
                }
            }
            cuda_kernels::launch_scatter_x_res_slots(ws.x_res_b, ws.d_slot_ids_b, ws.x_res, D, B, stream);
            cuda_kernels::launch_rmsnorm_batch(ws.x_res_b, d_norm_w, ws.x_norm_b, D, B, m.rms_norm_eps, stream);
            maybe_launch_lora(use_lora, m.num_layers - 1, codi::tp::LoraTargetId::READOUT_HEAD,
                              ws.x_norm_b, D, ws.x_norm_b, D,
                              ws.d_slot_ids_b, 0, D, D, 0, 0, B);
            cuda_kernels::launch_gemm_batch(
                ws.x_norm_b, lm_head.data, lm_head.scales, lm_head.bias,
                ws.logits_b, V, D, B, lm_head.dtype, false, stream);
            cuda_kernels::launch_argmax_deterministic_batch(
                ws.logits_b, d_act_to_orig, ws.argmax_vals, ws.argmax_idxs, ws.d_verify_preds, V, B, stream);
            if (cudaMemcpyAsync(out_first_tokens + off, ws.d_verify_preds, static_cast<size_t>(B) * sizeof(uint32_t),
                                cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
            last_logits_ptr = ws.logits_b;
            off += static_cast<size_t>(B);
        }
        return true;
    }

    bool load_mtp(const char* path, std::string* err_out) {
        if (hibernated || !path) {
            if (err_out) *err_out = "Engine hibernated or null mtp_path";
            return false;
        }
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            if (err_out) *err_out = std::string("Cannot open MTP file: ") + path;
            return false;
        }
        const size_t file_sz = static_cast<size_t>(ifs.tellg());
        if (file_sz < sizeof(CodiMtpHeader)) {
            if (err_out) *err_out = "MTP file too small";
            return false;
        }
        std::vector<uint8_t> buf(file_sz);
        ifs.seekg(0, std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(file_sz))) {
            if (err_out) *err_out = "Failed to read MTP file";
            return false;
        }

        CodiMtpHeader hdr{};
        std::memcpy(&hdr, buf.data(), sizeof(hdr));
        const auto& m = file.manifest();
        if (std::memcmp(hdr.magic, "CODIMTP1", 8) != 0 || hdr.version != 1 ||
            hdr.hidden_size != m.hidden_size || hdr.inter_size == 0 || hdr.flags != 0) {
            if (err_out) *err_out = "Invalid CODIMTP1 header or hidden_size mismatch";
            return false;
        }

        auto align64 = [](size_t off) -> size_t { return (off + 63u) & ~size_t(63u); };
        const size_t D = hdr.hidden_size;
        const size_t I = hdr.inter_size;
        const size_t V = m.active_vocab_size;

        size_t off = align64(sizeof(CodiMtpHeader));
        const size_t sz_norm = D * sizeof(float);
        const size_t sz_fuse = D * (2 * D) * sizeof(uint16_t);
        const size_t sz_gu   = I * D * sizeof(uint16_t);
        const size_t sz_dn   = D * I * sizeof(uint16_t);

        size_t off_norm_h   = off; off = align64(off + sz_norm);
        size_t off_norm_e   = off; off = align64(off + sz_norm);
        size_t off_fc_fuse  = off; off = align64(off + sz_fuse);
        size_t off_norm_ffn = off; off = align64(off + sz_norm);
        size_t off_w_gate   = off; off = align64(off + sz_gu);
        size_t off_w_up     = off; off = align64(off + sz_gu);
        size_t off_w_down   = off; off = align64(off + sz_dn);
        size_t off_norm_out = off; size_t end_off = off + sz_norm;
        if (end_off > file_sz) {
            if (err_out) *err_out = "Truncated CODIMTP1 file";
            return false;
        }

        CUDA_CHECK(cudaSetDevice(device_index));
        release_mtp_resources();

        auto mtp_alloc = [&](size_t bytes) -> void* {
            void* p = nullptr;
            if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
            mtp.allocs.push_back(p);
            return p;
        };
        auto mtp_upload = [&](size_t src_off, size_t bytes) -> void* {
            void* p = mtp_alloc(bytes);
            if (!p) return nullptr;
            if (cudaMemcpy(p, buf.data() + src_off, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
            return p;
        };

        mtp.norm_h   = static_cast<float*>(mtp_upload(off_norm_h, sz_norm));
        mtp.norm_e   = static_cast<float*>(mtp_upload(off_norm_e, sz_norm));
        mtp.fc_fuse  = mtp_upload(off_fc_fuse, sz_fuse);
        mtp.norm_ffn = static_cast<float*>(mtp_upload(off_norm_ffn, sz_norm));
        mtp.w_gate   = mtp_upload(off_w_gate, sz_gu);
        mtp.w_up     = mtp_upload(off_w_up, sz_gu);
        mtp.w_down   = mtp_upload(off_w_down, sz_dn);
        mtp.norm_out = static_cast<float*>(mtp_upload(off_norm_out, sz_norm));

        mtp.h_cur        = static_cast<float*>(mtp_alloc(D * sizeof(float)));
        mtp.e            = static_cast<float*>(mtp_alloc(D * sizeof(float)));
        mtp.cat          = static_cast<float*>(mtp_alloc(2 * D * sizeof(float)));
        mtp.u            = static_cast<float*>(mtp_alloc(D * sizeof(float)));
        mtp.gate         = static_cast<float*>(mtp_alloc(I * sizeof(float)));
        mtp.up           = static_cast<float*>(mtp_alloc(I * sizeof(float)));
        mtp.act          = static_cast<float*>(mtp_alloc(I * sizeof(float)));
        mtp.logits       = static_cast<float*>(mtp_alloc(V * sizeof(float)));
        mtp.d_tok        = static_cast<uint32_t*>(mtp_alloc(sizeof(uint32_t)));
        mtp.d_out_tokens = static_cast<uint32_t*>(mtp_alloc(8 * sizeof(uint32_t)));

        if (!mtp.norm_h || !mtp.norm_e || !mtp.fc_fuse || !mtp.norm_ffn ||
            !mtp.w_gate || !mtp.w_up || !mtp.w_down || !mtp.norm_out ||
            !mtp.h_cur || !mtp.e || !mtp.cat || !mtp.u || !mtp.gate ||
            !mtp.up || !mtp.act || !mtp.logits || !mtp.d_tok || !mtp.d_out_tokens) {
            release_mtp_resources();
            if (err_out) *err_out = "CUDA allocation failed for MTP";
            return false;
        }
        mtp.hidden_size = hdr.hidden_size;
        mtp.inter_size  = hdr.inter_size;
        mtp.rms_eps     = (hdr.rms_eps > 0.0f) ? hdr.rms_eps : 1e-6f;
        mtp.loaded      = true;
        mtp_path_loaded = path;
        return true;
    }

    bool mtp_draft(uint32_t cur_token_id, uint32_t n_draft, uint32_t* out_draft_tokens) {
        if (hibernated || !mtp.loaded || !out_draft_tokens || n_draft == 0 || n_draft > 8) return false;
        cudaSetDevice(device_index);
        const auto& m = file.manifest();
        const int D = static_cast<int>(mtp.hidden_size);
        const int I = static_cast<int>(mtp.inter_size);
        const int V = static_cast<int>(m.active_vocab_size);

        if (cudaMemcpyAsync(mtp.h_cur, ws.x_res, static_cast<size_t>(D) * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return false;
        if (cudaMemcpyAsync(mtp.d_tok, &cur_token_id, sizeof(uint32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;

        for (uint32_t d = 0; d < n_draft; ++d) {
            const uint32_t* tok_ptr = (d == 0) ? mtp.d_tok : (mtp.d_out_tokens + (d - 1));
            cuda_kernels::launch_embed_lookup(
                embed_tokens.data, embed_tokens.scales, embed_tokens.dtype,
                tok_ptr, d_orig_to_act, m.full_vocab_size, embed_fallback_act_id,
                mtp.e, D, stream);
            cuda_kernels::launch_rmsnorm(mtp.h_cur, mtp.norm_h, mtp.cat,     nullptr, D, mtp.rms_eps, stream);
            cuda_kernels::launch_rmsnorm(mtp.e,     mtp.norm_e, mtp.cat + D, nullptr, D, mtp.rms_eps, stream);
            cuda_kernels::launch_gemv(
                mtp.cat, nullptr, mtp.fc_fuse, nullptr, nullptr,
                mtp.h_cur, D, 2 * D, fmt::Dtype::W16_FP16, false, stream);
            cuda_kernels::launch_rmsnorm(mtp.h_cur, mtp.norm_ffn, mtp.u, nullptr, D, mtp.rms_eps, stream);
            cuda_kernels::launch_gemv(
                mtp.u, nullptr, mtp.w_gate, nullptr, nullptr,
                mtp.gate, I, D, fmt::Dtype::W16_FP16, false, stream);
            cuda_kernels::launch_gemv(
                mtp.u, nullptr, mtp.w_up, nullptr, nullptr,
                mtp.up, I, D, fmt::Dtype::W16_FP16, false, stream);
            cuda_kernels::launch_silu_mul(mtp.gate, mtp.up, mtp.act, I, stream);
            cuda_kernels::launch_gemv(
                mtp.act, nullptr, mtp.w_down, nullptr, nullptr,
                mtp.h_cur, D, I, fmt::Dtype::W16_FP16, true, stream);
            cuda_kernels::launch_rmsnorm(mtp.h_cur, mtp.norm_out, mtp.u, nullptr, D, mtp.rms_eps, stream);
            cuda_kernels::launch_gemv(
                mtp.u, nullptr, lm_head.data, lm_head.scales, lm_head.bias,
                mtp.logits, V, D, lm_head.dtype, false, stream);
            cuda_kernels::launch_argmax_deterministic(
                mtp.logits, d_act_to_orig, ws.argmax_vals, ws.argmax_idxs, mtp.d_out_tokens + d, V, stream);
        }

        if (cudaMemcpyAsync(out_draft_tokens, mtp.d_out_tokens, static_cast<size_t>(n_draft) * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
        return cudaStreamSynchronize(stream) == cudaSuccess;
    }

    bool decode_batch(const uint32_t* slot_ids, const uint32_t* in_tokens, size_t batch_size, uint32_t* out_next_tokens) {
        if (hibernated || !slot_ids || !in_tokens || !out_next_tokens || batch_size == 0) return false;
        // Fast-path B=1 slot 0: usa decode_step_graph (GEMV x_h2 half2 + CUDA Graph dedicado)
        if (batch_size == 1 && slot_ids[0] == 0) {
            return decode_step_graph(in_tokens[0], &out_next_tokens[0]);
        }
        for (size_t i = 0; i < batch_size; ++i) {
            if (slot_ids[i] >= max_slots) return false;
        }
        cudaSetDevice(device_index);

        size_t off = 0;
        while (off < batch_size) {
            int B = static_cast<int>(std::min<size_t>(cuda_kernels::kPrefillTile, batch_size - off));
            const bool use_lora = any_slot_has_lora(slot_ids + off, static_cast<size_t>(B));
            if (!ensure_decode_batch_graph(B, use_lora)) return false;
            if (cudaMemcpyAsync(ws.d_slot_ids_b, slot_ids + off, static_cast<size_t>(B) * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
            if (cudaMemcpyAsync(ws.d_in_tokens_b, in_tokens + off, static_cast<size_t>(B) * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
            cudaGraphExec_t exec = use_lora ? decode_batch_graph_lora_execs[B] : decode_batch_graph_execs[B];
            if (cudaGraphLaunch(exec, stream) != cudaSuccess) return false;
            if (cudaMemcpyAsync(out_next_tokens + off, ws.d_verify_preds, static_cast<size_t>(B) * sizeof(uint32_t),
                                cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
            last_logits_ptr = ws.logits_b;
            off += static_cast<size_t>(B);
        }
        return true;
    }

    bool verify_tokens_speculative(const uint32_t* draft_tokens, size_t n_draft,
                                   uint32_t* out_tokens, size_t* out_n_accepted) {
        if (hibernated || !draft_tokens || !out_tokens || !out_n_accepted) return false;
        if (n_draft == 0) {
            *out_n_accepted = 0;
            return true;
        }
        if (n_draft == 1) {
            if (!decode_step_graph(draft_tokens[0], &out_tokens[0])) return false;
            *out_n_accepted = 1;
            return true;
        }

        cudaSetDevice(device_index);
        const auto& m = file.manifest();
        const int D = static_cast<int>(m.hidden_size);
        const int M = static_cast<int>(std::min<size_t>(n_draft, cuda_kernels::kPrefillTile));
        const bool use_lora = slot_has_lora(0);

        // 1-3. Ejecutar backup + forward batcheado + lm_head + argmax en CUDA Graph persistente (0 overhead de launch!)
        if (!ensure_verify_graph(M, use_lora)) return false;
        if (cudaMemcpyAsync(ws.d_in_tokens_b, draft_tokens, static_cast<size_t>(M) * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
        cudaGraphExec_t vexec = use_lora ? verify_graph_lora_execs[M] : verify_graph_execs[M];
        if (cudaGraphLaunch(vexec, stream) != cudaSuccess) return false;

        uint32_t preds[cuda_kernels::kPrefillTile];
        if (cudaMemcpyAsync(preds, ws.d_verify_preds, static_cast<size_t>(M) * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        last_logits_ptr = ws.logits_b;

        // 4. Verificación greedy exacta (100% lossless)
        size_t n_acc = 0;
        for (int k = 0; k < M; ++k) {
            out_tokens[k] = preds[k];
            n_acc = static_cast<size_t>(k + 1);
            if (k + 1 < M && preds[k] != draft_tokens[k + 1]) {
                break;
            }
        }
        *out_n_accepted = n_acc;
        last_logits_ptr = ws.logits_b + static_cast<size_t>(n_acc - 1) * m.active_vocab_size;

        // 5. Rollback ultra-rápido sin GEMMs ni QSA (<0.4 ms!) solo si n_acc < M:
        //    - QSA ya tiene las entradas KV exactas en [start_pos .. start_pos + n_acc - 1]: solo fijar cur_pos!
        //    - GDN restaura conv_state + S desde backup y re-ejecuta SOLO la recurrencia sobre bak_qkvz/bak_ab[0..n_acc-1]!
        if (static_cast<int>(n_acc) < M) {
            const int na = static_cast<int>(n_acc);
            cudaMemcpyAsync(ws.d_cur_pos, ws.d_pos_bak, sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
            cuda_kernels::launch_add_pos(ws.d_cur_pos, na, stream);
            for (uint32_t l = 0; l < m.num_layers; ++l) {
                if (!layers[l].is_full_attn) {
                    auto& lg = layers[l];
                    cudaMemcpyAsync(lg.gdn.conv_state, lg.gdn.bak_conv_state,
                                    lg.gdn.conv_state_bytes, cudaMemcpyDeviceToDevice, stream);
                    cudaMemcpyAsync(lg.gdn.recurrent_state, lg.gdn.bak_recurrent_state,
                                    lg.gdn.recurrent_state_bytes, cudaMemcpyDeviceToDevice, stream);
                    cuda_kernels::launch_gdn_fused_batch(
                        lg.gdn.bak_qkvz, lg.gdn.bak_ab,
                        lg.gdn.conv_w, lg.gdn.conv_b, lg.gdn.A_log, lg.gdn.dt_bias, lg.gdn.norm_w,
                        lg.gdn.conv_state, ws.conv_scratch_b, lg.gdn.recurrent_state, ws.gdn_out_b,
                        static_cast<int>(m.linear_num_key_heads), static_cast<int>(m.linear_num_value_heads),
                        static_cast<int>(m.linear_key_head_dim), static_cast<int>(m.linear_value_head_dim),
                        static_cast<int>(m.linear_conv_kernel_dim),
                        is_rotated ? static_cast<int>(had_out_block) : 0,
                        na, m.rms_norm_eps, stream);
                }
            }
            cudaMemcpyAsync(
                ws.x_res, ws.x_res_b + static_cast<size_t>(na - 1) * D,
                static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, stream);
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        }
        return true;
    }

    bool run_codi_steps_eager(uint32_t k) {
        if (hibernated) return false;
        cudaSetDevice(device_index);
        const auto& m = file.manifest();
        const bool use_lora = slot_has_lora(0);
        for (uint32_t step = 0; step < k; ++step) {
            cuda_kernels::launch_codi_bridge(
                ws.x_res, d_h_outer, is_rotated ? d_gamma_final : d_norm_w, ws.d_cur_pos,
                static_cast<int>(m.hidden_size), static_cast<int>(h_outer_dim),
                m.rms_norm_eps, is_rotated, stream);
            enqueue_all_layers(use_lora);
        }
        return cudaStreamSynchronize(stream) == cudaSuccess;
    }

    bool run_codi_and_sample_graph(uint32_t k, uint32_t* out_tok) {
        if (hibernated) return false;
        cudaSetDevice(device_index);
        const bool use_lora = slot_has_lora(0);
        if (!ensure_codi_graph(k, use_lora)) return false;
        cudaGraphExec_t exec = use_lora ? codi_graph_lora_exec : codi_graph_exec;
        if (cudaGraphLaunch(exec, stream) != cudaSuccess) return false;
        uint32_t tok = 0;
        if (cudaMemcpyAsync(&tok, ws.d_out_token, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        last_logits_ptr = ws.logits;
        if (out_tok) *out_tok = tok;
        return true;
    }

    bool decode_step_graph(uint32_t in_tok, uint32_t* out_tok) {
        if (hibernated) return false;
        cudaSetDevice(device_index);
        const bool use_lora = slot_has_lora(0);
        if (!ensure_decode_graph(use_lora)) return false;
        if (cudaMemcpyAsync(ws.d_in_token, &in_tok, sizeof(uint32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
        cudaGraphExec_t exec = use_lora ? decode_graph_lora_exec : decode_graph_exec;
        if (cudaGraphLaunch(exec, stream) != cudaSuccess) return false;
        uint32_t tok = 0;
        if (cudaMemcpyAsync(&tok, ws.d_out_token, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        last_logits_ptr = ws.logits;
        if (out_tok) *out_tok = tok;
        return true;
    }

    // -------------------------------------------------------------------------
    // Tool Tree Jerárquico — Hot-Plug .toolpack (CODITP01) + Router post-CODI
    // -------------------------------------------------------------------------
    void recompute_max_rank_per_site() {
        const size_t n_sites = static_cast<size_t>(file.manifest().num_layers) *
                               static_cast<size_t>(codi::tp::LoraTargetId::COUNT);
        std::vector<uint16_t> new_max(n_sites, 0);
        for (const auto& tp : toolpacks) {
            if (!tp.active) continue;
            for (size_t i = 0; i < n_sites && i < tp.site_rank.size(); ++i) {
                if (tp.site_rank[i] > new_max[i]) new_max[i] = tp.site_rank[i];
            }
        }
        bool grew = false;
        for (size_t i = 0; i < n_sites; ++i) {
            if (new_max[i] > max_rank_per_site[i]) {
                grew = true;
                break;
            }
        }
        max_rank_per_site = std::move(new_max);
        if (grew) {
            destroy_lora_graphs();
        }
    }

    bool load_toolpack_internal(const char* path, uint32_t forced_pack_id, uint32_t* out_pack_id, std::string* err_out) {
        if (hibernated || !path) {
            if (err_out) *err_out = "Engine hibernated or null toolpack path";
            return false;
        }
        codi::tp::ToolpackFile tf;
        if (!tf.open(path, true, err_out)) return false;

        const auto& m = file.manifest();
        const uint32_t sign_seed = file.has_hadamard() ? file.hadamard().meta.sign_seed : 0u;
        if (!tf.validate_against_model(m.hidden_size, m.intermediate_size, m.num_layers,
                                       is_rotated, sign_seed, had_down_block, had_o_block, had_out_block,
                                       nullptr, err_out)) {
            return false;
        }

        // Rechazar colisión de branch_name y buscar pack_slot libre
        int free_slot = -1;
        for (uint32_t i = 0; i < codi::tp::MAX_LOADED_TOOLPACKS; ++i) {
            if (toolpacks[i].active) {
                if (toolpacks[i].file.branch_name() == tf.branch_name()) {
                    if (err_out) *err_out = "Toolpack branch already loaded: " + tf.branch_name();
                    return false;
                }
            } else if (free_slot < 0) {
                free_slot = static_cast<int>(i);
            }
        }
        if (free_slot < 0) {
            if (err_out) *err_out = "Maximum number of loaded toolpacks (64) reached";
            return false;
        }

        CUDA_CHECK(cudaSetDevice(device_index));
        const uint32_t pslot = static_cast<uint32_t>(free_slot);
        const size_t n_sites = static_cast<size_t>(m.num_layers) * static_cast<size_t>(codi::tp::LoraTargetId::COUNT);

        auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
        size_t total_blob_bytes = 0;
        size_t max_b_bytes = 0;
        for (const auto& e : tf.entries()) {
            total_blob_bytes = align256(total_blob_bytes + static_cast<size_t>(e.a_bytes));
            total_blob_bytes = align256(total_blob_bytes + static_cast<size_t>(e.b_bytes));
            if (e.b_bytes > max_b_bytes) max_b_bytes = static_cast<size_t>(e.b_bytes);
        }

        void* d_blob = nullptr;
        void* d_tmp_b = nullptr;
        if (total_blob_bytes > 0) {
            size_t free_b = 0, total_b = 0;
            constexpr size_t kTpHardMargin = 256ull * 1024ull * 1024ull;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > 0 &&
                total_blob_bytes + max_b_bytes + kTpHardMargin > free_b) {
                if (err_out) {
                    *err_out = "Insufficient GPU VRAM to load toolpack (need " +
                               std::to_string((total_blob_bytes + max_b_bytes) >> 20) +
                               " MiB + 256 MiB margin, free " + std::to_string(free_b >> 20) + " MiB)";
                }
                return false;
            }
            if (cudaMalloc(&d_blob, total_blob_bytes) != cudaSuccess) {
                if (err_out) *err_out = "cudaMalloc failed for toolpack weights";
                return false;
            }
            if (max_b_bytes > 0 && cudaMalloc(&d_tmp_b, max_b_bytes) != cudaSuccess) {
                cudaFree(d_blob);
                if (err_out) *err_out = "cudaMalloc failed for toolpack transpose staging";
                return false;
            }
        }

        std::vector<cuda_kernels::LoraMatrixPairGpu> host_pairs(n_sites);
        std::memset(host_pairs.data(), 0, n_sites * sizeof(cuda_kernels::LoraMatrixPairGpu));
        std::vector<uint16_t> site_rank(n_sites, 0);

        size_t cur_off = 0;
        for (const auto& e : tf.entries()) {
            const size_t a_off = cur_off;
            cur_off = align256(cur_off + static_cast<size_t>(e.a_bytes));
            const size_t b_off = cur_off;
            cur_off = align256(cur_off + static_cast<size_t>(e.b_bytes));

            __half* d_a = reinterpret_cast<__half*>(static_cast<uint8_t*>(d_blob) + a_off);
            __half* d_bt = reinterpret_cast<__half*>(static_cast<uint8_t*>(d_blob) + b_off);

            if (cudaMemcpyAsync(d_a, tf.a_ptr(e), static_cast<size_t>(e.a_bytes), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                cudaMemcpyAsync(d_tmp_b, tf.b_ptr(e), static_cast<size_t>(e.b_bytes), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                if (d_tmp_b) cudaFree(d_tmp_b);
                if (d_blob) cudaFree(d_blob);
                if (err_out) *err_out = "cudaMemcpyAsync failed uploading toolpack LoRA tensors";
                return false;
            }
            // Transponer B [out_f, rank] -> B_T [rank, out_f] en GPU (<0.2 ms)
            cuda_kernels::launch_transpose_fp16(
                static_cast<const __half*>(d_tmp_b), d_bt,
                static_cast<int>(e.out_features), static_cast<int>(e.rank), stream);

            const size_t site = static_cast<size_t>(e.layer_idx) * static_cast<size_t>(codi::tp::LoraTargetId::COUNT) +
                                static_cast<size_t>(e.target_id);
            host_pairs[site].A = d_a;
            host_pairs[site].B_T = d_bt;
            host_pairs[site].rank = e.rank;
            host_pairs[site].pad = 0;
            host_pairs[site].in_f = e.in_features;
            host_pairs[site].out_f = e.out_features;
            host_pairs[site].dst_off = 0;
            site_rank[site] = e.rank;
        }

        if (cudaMemcpyAsync(ws.d_pack_table + static_cast<size_t>(pslot) * n_sites,
                            host_pairs.data(), n_sites * sizeof(cuda_kernels::LoraMatrixPairGpu),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            if (d_tmp_b) cudaFree(d_tmp_b);
            if (d_blob) cudaFree(d_blob);
            if (err_out) *err_out = "Failed uploading toolpack table to GPU";
            return false;
        }
        if (d_tmp_b) cudaFree(d_tmp_b);

        uint32_t pid = (forced_pack_id != 0) ? forced_pack_id : next_pack_id++;
        if (pid >= next_pack_id) next_pack_id = pid + 1;

        auto& tp = toolpacks[pslot];
        tp.active = true;
        tp.pack_id = pid;
        tp.pack_slot = pslot;
        tp.file = std::move(tf);
        tp.d_weights_blob = d_blob;
        tp.vram_bytes = static_cast<uint64_t>(total_blob_bytes);
        tp.site_rank = std::move(site_rank);

        recompute_max_rank_per_site();
        if (out_pack_id) *out_pack_id = pid;
        return true;
    }

    bool load_toolpack(const char* path, uint32_t* out_pack_id, std::string* err_out) {
        return load_toolpack_internal(path, 0, out_pack_id, err_out);
    }

    bool unload_toolpack(uint32_t pack_id) {
        if (hibernated || pack_id == 0) return false;
        int found = -1;
        for (uint32_t i = 0; i < codi::tp::MAX_LOADED_TOOLPACKS; ++i) {
            if (toolpacks[i].active && toolpacks[i].pack_id == pack_id) {
                found = static_cast<int>(i);
                break;
            }
        }
        if (found < 0) return false;

        cudaSetDevice(device_index);
        const uint32_t pslot = static_cast<uint32_t>(found);

        // Desvincular de cualquier slot activo
        for (uint32_t s = 0; s < max_slots && s < host_slot_lora.size(); ++s) {
            auto& desc = host_slot_lora[s];
            bool changed = false;
            uint32_t dst = 0;
            for (uint32_t p = 0; p < desc.n_packs; ++p) {
                if (desc.pack_slot[p] == pslot) {
                    changed = true;
                } else {
                    desc.pack_slot[dst] = desc.pack_slot[p];
                    desc.weight[dst] = desc.weight[p];
                    ++dst;
                }
            }
            if (changed) {
                desc.n_packs = dst;
                for (uint32_t p = dst; p < codi::tp::MAX_ACTIVE_PACKS_PER_SLOT; ++p) {
                    desc.pack_slot[p] = 0;
                    desc.weight[p] = 0.0f;
                }
                cudaMemcpyAsync(ws.d_slot_lora + s, &desc, sizeof(cuda_kernels::SlotLoraDescGpu),
                                cudaMemcpyHostToDevice, stream);
            }
        }

        const size_t n_sites = static_cast<size_t>(file.manifest().num_layers) *
                               static_cast<size_t>(codi::tp::LoraTargetId::COUNT);
        cudaMemsetAsync(ws.d_pack_table + static_cast<size_t>(pslot) * n_sites, 0,
                        n_sites * sizeof(cuda_kernels::LoraMatrixPairGpu), stream);
        cudaStreamSynchronize(stream);

        auto& tp = toolpacks[pslot];
        if (tp.d_weights_blob) {
            cudaFree(tp.d_weights_blob);
            tp.d_weights_blob = nullptr;
        }
        tp.file.close();
        tp.active = false;
        tp.pack_id = 0;
        tp.vram_bytes = 0;
        tp.site_rank.clear();

        recompute_max_rank_per_site();
        return true;
    }

    bool list_toolpacks(codi_toolpack_info_t* out_infos, size_t max_infos, size_t* out_count) {
        if (!out_count) return false;
        size_t count = 0;
        for (const auto& tp : toolpacks) {
            if (!tp.active) continue;
            if (out_infos && count < max_infos) {
                codi_toolpack_info_t info{};
                const auto& h = tp.file.header();
                const auto& rm = tp.file.router_meta();
                info.pack_id = tp.pack_id;
                info.flags = h.flags;
                info.lora_rank_max = h.lora_rank_max;
                info.num_lora_entries = h.num_lora_entries;
                info.router_mode = rm.router_mode;
                info.tree_depth = rm.tree_depth;
                info.threshold_tau = rm.threshold_tau;
                info.file_bytes = tp.file.file_size();
                info.vram_bytes = tp.vram_bytes;
                std::strncpy(info.branch_name, tp.file.branch_name().c_str(), sizeof(info.branch_name) - 1);
                std::strncpy(info.parent_branch, tp.file.parent_branch().c_str(), sizeof(info.parent_branch) - 1);
                std::strncpy(info.path, tp.file.path().c_str(), sizeof(info.path) - 1);
                out_infos[count] = info;
            }
            ++count;
        }
        *out_count = count;
        return true;
    }

    bool route_slot(uint32_t slot_id, uint32_t* out_pack_ids, float* out_weights,
                    size_t max_k, size_t* out_n_selected) {
        if (hibernated || slot_id >= max_slots || !out_n_selected) return false;
        cudaSetDevice(device_index);
        const uint32_t D = file.manifest().hidden_size;
        const uint32_t rl = mlp_router.route_layer();
        std::vector<float> h_x(D);
        if (rl > 0 && rl < file.manifest().num_layers - 1 && slot_id < slot_x_mid.size()) {
            if (slot_id == 0 && slot0_x_mid_on_gpu && ws.d_x_mid) {
                if (cudaMemcpyAsync(slot_x_mid[0].data(), ws.d_x_mid,
                                    static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                    cudaStreamSynchronize(stream) != cudaSuccess) {
                    return false;
                }
                slot0_x_mid_on_gpu = false;
            }
            std::memcpy(h_x.data(), slot_x_mid[slot_id].data(), static_cast<size_t>(D) * sizeof(float));
        } else {
            if (cudaMemcpyAsync(h_x.data(), ws.x_res + static_cast<size_t>(slot_id) * D,
                                static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                return false;
            }
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        }

        std::vector<codi::tp::RouterCandidate> cands;
        for (const auto& tp : toolpacks) {
            if (!tp.active) continue;
            codi::tp::RouterCandidate c{};
            const auto& h = tp.file.header();
            const auto& rm = tp.file.router_meta();
            c.pack_id = tp.pack_id;
            c.flags = h.flags;
            c.router_mode = rm.router_mode;
            c.priority = rm.priority;
            c.num_lora_entries = h.num_lora_entries;
            c.threshold_tau = rm.threshold_tau;
            c.router_bias = rm.router_bias;
            c.router_temperature = rm.router_temperature;
            c.neg_weight = rm.neg_weight;
            c.branch_name = tp.file.branch_name();
            c.parent_branch = tp.file.parent_branch();
            c.prototype = tp.file.prototype().empty() ? nullptr : tp.file.prototype().data();
            c.router_w = tp.file.router_w().empty() ? nullptr : tp.file.router_w().data();
            c.neg_prototype = tp.file.neg_prototype().empty() ? nullptr : tp.file.neg_prototype().data();
            cands.push_back(std::move(c));
        }

        auto res = mlp_router.has_root()
            ? mlp_router.evaluate(h_x.data(), D, cands, router_cfg, max_k)
            : codi::tp::evaluate_tool_tree_router(h_x.data(), D, cands, router_cfg, max_k);
        slot_last_top_conf[slot_id] = res.top_confidence;
        slot_last_prose_score[slot_id] = res.prose_score;
        *out_n_selected = res.n_selected;
        for (uint32_t i = 0; i < res.n_selected && i < max_k; ++i) {
            out_pack_ids[i] = res.pack_ids[i];
            out_weights[i] = res.weights[i];
        }
        return true;
    }

    bool get_slot_route_confidence(uint32_t slot_id, float* out_top_conf, float* out_prose_score) const {
        if (slot_id >= max_slots || slot_id >= slot_last_top_conf.size()) return false;
        if (out_top_conf) *out_top_conf = slot_last_top_conf[slot_id];
        if (out_prose_score) *out_prose_score = slot_last_prose_score[slot_id];
        return true;
    }

    bool set_slot_toolpacks(uint32_t slot_id, const uint32_t* pack_ids, const float* weights, size_t n_packs) {
        if (hibernated || slot_id >= max_slots || n_packs > codi::tp::MAX_ACTIVE_PACKS_PER_SLOT) return false;
        cuda_kernels::SlotLoraDescGpu desc{};
        desc.n_packs = static_cast<uint32_t>(n_packs);
        for (size_t i = 0; i < n_packs; ++i) {
            int found = -1;
            for (uint32_t s = 0; s < codi::tp::MAX_LOADED_TOOLPACKS; ++s) {
                if (toolpacks[s].active && toolpacks[s].pack_id == pack_ids[i]) {
                    found = static_cast<int>(s);
                    break;
                }
            }
            if (found < 0) return false;
            desc.pack_slot[i] = static_cast<uint32_t>(found);
            desc.weight[i] = weights[i];
        }
        cudaSetDevice(device_index);
        host_slot_lora[slot_id] = desc;
        if (cudaMemcpyAsync(ws.d_slot_lora + slot_id, &desc, sizeof(cuda_kernels::SlotLoraDescGpu),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return false;
        }
        return cudaStreamSynchronize(stream) == cudaSuccess;
    }

    bool set_router_config(const codi_router_config_t* cfg_in) {
        if (!cfg_in) return false;
        router_cfg.prose_threshold = cfg_in->prose_threshold;
        router_cfg.multi_branch_tau = cfg_in->multi_branch_tau;
        router_cfg.multi_branch_ratio = cfg_in->multi_branch_ratio;
        router_cfg.merge_gain = cfg_in->merge_gain;
        router_cfg.max_active_packs = std::min<uint32_t>(cfg_in->max_active_packs, codi::tp::MAX_ACTIVE_PACKS_PER_SLOT);
        router_cfg.commit_steps = cfg_in->commit_steps;
        router_cfg.disable_prose = (cfg_in->disable_prose != 0);
        return true;
    }

    bool get_router_config(codi_router_config_t* out_cfg) const {
        if (!out_cfg) return false;
        std::memset(out_cfg, 0, sizeof(*out_cfg));
        out_cfg->prose_threshold = router_cfg.prose_threshold;
        out_cfg->multi_branch_tau = router_cfg.multi_branch_tau;
        out_cfg->multi_branch_ratio = router_cfg.multi_branch_ratio;
        out_cfg->merge_gain = router_cfg.merge_gain;
        out_cfg->max_active_packs = router_cfg.max_active_packs;
        out_cfg->commit_steps = router_cfg.commit_steps;
        out_cfg->disable_prose = router_cfg.disable_prose ? 1u : 0u;
        return true;
    }

    size_t copy_slot_x_res(uint32_t slot_id, float* out_buf, size_t max_n) {
        if (hibernated || slot_id >= max_slots || !out_buf || max_n == 0) return 0;
        const size_t n = std::min<size_t>(max_n, file.manifest().hidden_size);
        cudaSetDevice(device_index);
        if (cudaMemcpyAsync(out_buf,
                            ws.x_res + static_cast<size_t>(slot_id) * file.manifest().hidden_size,
                            n * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            return 0;
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) return 0;
        return n;
    }

    size_t copy_slot_x_res_layer(uint32_t slot_id, uint32_t layer_idx, float* out_buf, size_t max_n) {
        if (hibernated || slot_id >= max_slots || !out_buf || max_n == 0) return 0;
        const auto& m = file.manifest();
        if (layer_idx + 1 >= m.num_layers) return copy_slot_x_res(slot_id, out_buf, max_n);
        if (slot_id >= slot_x_mid.size()) return 0;
        if (slot_id == 0 && slot0_x_mid_on_gpu && ws.d_x_mid) {
            cudaSetDevice(device_index);
            if (cudaMemcpyAsync(slot_x_mid[0].data(), ws.d_x_mid,
                                static_cast<size_t>(m.hidden_size) * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                cudaStreamSynchronize(stream) != cudaSuccess) {
                return 0;
            }
            slot0_x_mid_on_gpu = false;
        }
        const size_t n = std::min<size_t>(max_n, slot_x_mid[slot_id].size());
        std::memcpy(out_buf, slot_x_mid[slot_id].data(), n * sizeof(float));
        return n;
    }

    bool ensure_mid_route_pre_graph(uint32_t rl, std::string* err_out = nullptr) {
        if (mid_route_pre_graph_exec && mid_route_pre_rl == rl) return true;
        if (mid_route_pre_graph_exec) { cudaGraphExecDestroy(mid_route_pre_graph_exec); mid_route_pre_graph_exec = nullptr; }
        if (mid_route_pre_graph) { cudaGraphDestroy(mid_route_pre_graph); mid_route_pre_graph = nullptr; }
        const auto& m = file.manifest();
        const int D = static_cast<int>(m.hidden_size);
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        cuda_kernels::launch_codi_bridge(
            ws.x_res, d_h_outer, is_rotated ? d_gamma_final : d_norm_w, ws.d_cur_pos,
            D, static_cast<int>(h_outer_dim), m.rms_norm_eps, is_rotated, stream);
        enqueue_all_layers_slot(0, false, 0, rl + 1);
        if (ws.d_x_mid) {
            cudaMemcpyAsync(ws.d_x_mid, ws.x_res, static_cast<size_t>(D) * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream);
        }
        CUDA_CHECK(cudaStreamEndCapture(stream, &mid_route_pre_graph));
        CUDA_CHECK(cudaGraphInstantiate(&mid_route_pre_graph_exec, mid_route_pre_graph, nullptr, nullptr, 0));
        mid_route_pre_rl = rl;
        return true;
    }

    bool ensure_mid_route_post_graph(uint32_t rl, bool apply_lora, std::string* err_out = nullptr) {
        cudaGraph_t& g = apply_lora ? mid_route_post_graph_lora : mid_route_post_graph;
        cudaGraphExec_t& ge = apply_lora ? mid_route_post_graph_lora_exec : mid_route_post_graph_exec;
        uint32_t& grl = apply_lora ? mid_route_post_lora_rl : mid_route_post_rl;
        if (ge && grl == rl) return true;
        if (ge) { cudaGraphExecDestroy(ge); ge = nullptr; }
        if (g) { cudaGraphDestroy(g); g = nullptr; }
        const auto& m = file.manifest();
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        enqueue_all_layers_slot(0, apply_lora, rl + 1, m.num_layers);
        CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        grl = rl;
        return true;
    }

    bool step_codi_mid_route(uint32_t slot_id, uint32_t num_steps,
                             uint32_t* out_pack_ids, float* out_weights,
                             size_t max_k, size_t* out_n_selected) {
        if (hibernated || slot_id >= max_slots || !out_n_selected) return false;
        const auto& m = file.manifest();
        const uint32_t rl = mlp_router.route_layer();
        if (rl == 0 || rl + 1 >= m.num_layers || num_steps == 0) {
            if (num_steps > 0 && !step_codi_batch(&slot_id, 1, num_steps)) return false;
            if (!route_slot(slot_id, out_pack_ids, out_weights, max_k, out_n_selected)) return false;
            if (*out_n_selected > 0) {
                if (!set_slot_toolpacks(slot_id, out_pack_ids, out_weights, *out_n_selected)) return false;
                if (!step_codi_batch(&slot_id, 1, 1)) return false;
            }
            return true;
        }
        if (num_steps > 1 && !step_codi_batch(&slot_id, 1, num_steps - 1)) return false;
        cudaSetDevice(device_index);
        const int D = static_cast<int>(m.hidden_size);

        // Fast-path slot 0: Split CUDA Graphs (x_h2 + hw2 + 0 launch overhead)
        if (slot_id == 0 && ws.d_x_mid && ensure_mid_route_pre_graph(rl)) {
            if (cudaGraphLaunch(mid_route_pre_graph_exec, stream) != cudaSuccess) return false;
            if (cudaMemcpyAsync(slot_x_mid[0].data(), ws.d_x_mid, static_cast<size_t>(D) * sizeof(float),
                                cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
            slot0_x_mid_on_gpu = false;
            if (!route_slot(0, out_pack_ids, out_weights, max_k, out_n_selected)) return false;
            const bool use_lora = (*out_n_selected > 0);
            if (use_lora) {
                if (!set_slot_toolpacks(0, out_pack_ids, out_weights, *out_n_selected)) return false;
            }
            if (ensure_mid_route_post_graph(rl, use_lora)) {
                cudaGraphExec_t post_exec = use_lora ? mid_route_post_graph_lora_exec : mid_route_post_graph_exec;
                if (cudaGraphLaunch(post_exec, stream) != cudaSuccess) return false;
                return cudaStreamSynchronize(stream) == cudaSuccess;
            }
        }

        if (cudaMemcpyAsync(ws.d_slot_ids_b, &slot_id, sizeof(uint32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
        cuda_kernels::launch_gather_x_res_slots(ws.x_res, ws.d_slot_ids_b, ws.x_res_b, D, 1, stream);
        cuda_kernels::launch_codi_bridge_batch(
            ws.x_res_b, d_h_outer, is_rotated ? d_gamma_final : d_norm_w,
            D, static_cast<int>(h_outer_dim), m.rms_norm_eps, is_rotated, 1, stream);
        enqueue_all_layers_multislot(1, false, 0, rl + 1);
        if (cudaMemcpyAsync(slot_x_mid[slot_id].data(), ws.x_res_b, static_cast<size_t>(D) * sizeof(float),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        if (slot_id == 0) slot0_x_mid_on_gpu = false;
        if (!route_slot(slot_id, out_pack_ids, out_weights, max_k, out_n_selected)) return false;
        if (*out_n_selected > 0) {
            if (!set_slot_toolpacks(slot_id, out_pack_ids, out_weights, *out_n_selected)) return false;
        }
        enqueue_all_layers_multislot(1, (*out_n_selected > 0), rl + 1, m.num_layers);
        cuda_kernels::launch_scatter_x_res_slots(ws.x_res_b, ws.d_slot_ids_b, ws.x_res, D, 1, stream);
        return cudaStreamSynchronize(stream) == cudaSuccess;
    }

    bool load_router(const char* path, std::string* err_out = nullptr) {
        if (!path || path[0] == '\0') {
            mlp_router.clear();
            return true;
        }
        const uint32_t sign_seed = file.has_hadamard() ? file.hadamard().meta.sign_seed : 0u;
        return mlp_router.load_node(path, file.manifest().hidden_size, is_rotated, sign_seed, err_out);
    }

    size_t get_toolpack_trie_json(uint32_t pack_id, char* out_buf, size_t buf_cap) const {
        for (const auto& tp : toolpacks) {
            if (tp.active && tp.pack_id == pack_id) {
                const auto& j = tp.file.trie_json();
                if (!out_buf || buf_cap == 0) return j.size();
                size_t n = std::min(j.size(), buf_cap - 1);
                if (n > 0) std::memcpy(out_buf, j.data(), n);
                out_buf[n] = '\0';
                return j.size();
            }
        }
        return 0;
    }

    bool copy_logits(float* dst, size_t max_n, size_t* out_n) {
        const size_t n = std::min<size_t>(max_n, file.manifest().active_vocab_size);
        const float* src = last_logits_ptr ? last_logits_ptr : ws.logits;
        if (!src) return false;
        if (cudaMemcpyAsync(dst, src, n * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        if (out_n) *out_n = n;
        return true;
    }

    bool get_last_logit_entropy(float* out_entropy, float* out_logit_max, int* out_has_nan_inf) {
        if (hibernated) return false;
        const float* src = last_logits_ptr ? last_logits_ptr : ws.logits;
        if (!src || !ws.d_ent_out) return false;
        cudaSetDevice(device_index);
        const int V = static_cast<int>(file.manifest().active_vocab_size);
        if (V <= 0) return false;
        cuda_kernels::launch_logit_entropy_stats(
            src, ws.d_ent_max, ws.d_ent_z, ws.d_ent_s, ws.d_ent_nan, ws.d_ent_out, V, stream);
        float stats[3] = {0.0f, 0.0f, 0.0f};
        if (cudaMemcpyAsync(stats, ws.d_ent_out, 3 * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            return false;
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        if (out_entropy) *out_entropy = stats[0];
        if (out_logit_max) *out_logit_max = stats[1];
        if (out_has_nan_inf) *out_has_nan_inf = (stats[2] > 0.5f) ? 1 : 0;
        return true;
    }

    bool profile_one_step(codi_profile_breakdown_t* out) {
        if (hibernated) return false;
        cudaSetDevice(device_index);
        std::memset(out, 0, sizeof(*out));
        const auto& m = file.manifest();
        const int D = static_cast<int>(m.hidden_size);

        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);

        auto measure = [&](double& bucket, auto&& fn) {
            cudaEventRecord(e0, stream);
            fn();
            cudaEventRecord(e1, stream);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            bucket += ms;
        };

        auto gemv_bucket = [&](fmt::Dtype dt) -> double& {
            if (dt == fmt::Dtype::W4_SYM_G32 || dt == fmt::Dtype::W4_SYM_G64) return out->gemv_w4_ms;
            if (dt == fmt::Dtype::W8_SYM_PC) return out->gemv_w8_lm_ms;
            return out->gemv_fp16_ms;
        };

        for (uint32_t l = 0; l < m.num_layers; ++l) {
            auto& lg = layers[l];
            measure(out->rmsnorm_ms, [&]() {
                cuda_kernels::launch_rmsnorm(ws.x_res, lg.in_norm_w, ws.x_norm, ws.x_norm_h2, D, m.rms_norm_eps, stream);
            });
            if (!lg.is_full_attn) {
                measure(gemv_bucket(lg.gdn.w_qkvz.dtype), [&]() {
                    cuda_kernels::launch_gemv(ws.x_norm, ws.x_norm_h2, lg.gdn.w_qkvz.data, lg.gdn.w_qkvz.scales, lg.gdn.w_qkvz.bias,
                        ws.proj_buf, static_cast<int>(lg.gdn.w_qkvz.out_f), D, lg.gdn.w_qkvz.dtype, false, stream);
                });
                measure(gemv_bucket(lg.gdn.w_ab.dtype), [&]() {
                    cuda_kernels::launch_gemv(ws.x_norm, ws.x_norm_h2, lg.gdn.w_ab.data, lg.gdn.w_ab.scales, lg.gdn.w_ab.bias,
                        ws.ab_buf, static_cast<int>(lg.gdn.w_ab.out_f), D, lg.gdn.w_ab.dtype, false, stream);
                });
                measure(out->gdn_ms, [&]() {
                    cuda_kernels::launch_gdn_fused(ws.proj_buf, ws.ab_buf, lg.gdn.conv_w, lg.gdn.conv_b,
                        lg.gdn.A_log, lg.gdn.dt_bias, lg.gdn.norm_w, lg.gdn.conv_state, ws.conv_scratch,
                        lg.gdn.recurrent_state, ws.gdn_out, static_cast<int>(m.linear_num_key_heads),
                        static_cast<int>(m.linear_num_value_heads), static_cast<int>(m.linear_key_head_dim),
                        static_cast<int>(m.linear_value_head_dim), static_cast<int>(m.linear_conv_kernel_dim),
                        is_rotated ? static_cast<int>(had_out_block) : 0, m.rms_norm_eps, stream, ws.gdn_out_h2);
                });
                measure(gemv_bucket(lg.gdn.w_out.dtype), [&]() {
                    cuda_kernels::launch_gemv(ws.gdn_out, ws.gdn_out_h2, lg.gdn.w_out.data, lg.gdn.w_out.scales, lg.gdn.w_out.bias,
                        ws.x_res, D, static_cast<int>(lg.gdn.w_out.in_f), lg.gdn.w_out.dtype, true, stream);
                });
            } else {
                measure(gemv_bucket(lg.attn.w_qkvg.dtype), [&]() {
                    cuda_kernels::launch_gemv(ws.x_norm, ws.x_norm_h2, lg.attn.w_qkvg.data, lg.attn.w_qkvg.scales, lg.attn.w_qkvg.bias,
                        ws.proj_buf, static_cast<int>(lg.attn.w_qkvg.out_f), D, lg.attn.w_qkvg.dtype, false, stream);
                });
                measure(out->qsa_ms, [&]() {
                    cuda_kernels::launch_qsa_prep_write(ws.proj_buf, lg.attn.q_norm_w, lg.attn.k_norm_w, ws.d_cur_pos,
                        ws.d_slot_prefix_len, ws.q_work, m.attn_output_gate ? ws.gate_buf : nullptr, lg.attn.k_cache,
                        lg.attn.k_scales, lg.attn.v_cache, lg.attn.v_scales, static_cast<int>(m.num_attention_heads),
                        static_cast<int>(m.num_key_value_heads), static_cast<int>(m.head_dim), m.attn_output_gate,
                        static_cast<int>(rotary_dim), m.rope_theta, m.rms_norm_eps, m.kv_int8_hadamard, stream);
                    cuda_kernels::launch_qsa_decode_and_reduce(ws.q_work, m.attn_output_gate ? ws.gate_buf : nullptr,
                        lg.attn.snap_k_cache, lg.attn.snap_k_scales, lg.attn.snap_v_cache, lg.attn.snap_v_scales,
                        lg.attn.k_cache, lg.attn.k_scales, lg.attn.v_cache, lg.attn.v_scales, ws.d_cur_pos,
                        ws.d_slot_prefix_len, ws.attn_part_o, ws.attn_part_ml, ws.attn_out,
                        static_cast<int>(m.num_attention_heads), static_cast<int>(m.num_key_value_heads),
                        static_cast<int>(m.head_dim), is_rotated ? static_cast<int>(had_o_block) : 0,
                        m.kv_int8_hadamard, stream, ws.attn_out_h2);
                });
                measure(gemv_bucket(lg.attn.w_o.dtype), [&]() {
                    cuda_kernels::launch_gemv(ws.attn_out, ws.attn_out_h2, lg.attn.w_o.data, lg.attn.w_o.scales, lg.attn.w_o.bias,
                        ws.x_res, D, static_cast<int>(lg.attn.w_o.in_f), lg.attn.w_o.dtype, true, stream);
                });
            }
            measure(out->rmsnorm_ms, [&]() {
                cuda_kernels::launch_rmsnorm(ws.x_res, lg.post_norm_w, ws.x_norm, ws.x_norm_h2, D, m.rms_norm_eps, stream);
            });
            measure(gemv_bucket(lg.mlp.w_gate_up.dtype), [&]() {
                cuda_kernels::launch_gemv(ws.x_norm, ws.x_norm_h2, lg.mlp.w_gate_up.data, lg.mlp.w_gate_up.scales, lg.mlp.w_gate_up.bias,
                    ws.proj_buf, static_cast<int>(lg.mlp.w_gate_up.out_f), D, lg.mlp.w_gate_up.dtype, false, stream);
            });
            measure(out->mlp_act_ms, [&]() {
                cuda_kernels::launch_mlp_swiglu_had(ws.proj_buf, ws.mlp_act, static_cast<int>(m.intermediate_size),
                    is_rotated ? static_cast<int>(had_down_block) : 0, stream, ws.mlp_act_h2);
            });
            measure(gemv_bucket(lg.mlp.w_down.dtype), [&]() {
                cuda_kernels::launch_gemv(ws.mlp_act, ws.mlp_act_h2, lg.mlp.w_down.data, lg.mlp.w_down.scales, lg.mlp.w_down.bias,
                    ws.x_res, D, static_cast<int>(lg.mlp.w_down.in_f), lg.mlp.w_down.dtype, true, stream);
            });
        }
        measure(out->codi_bridge_ms, [&]() {
            cuda_kernels::launch_codi_bridge(ws.x_res, d_h_outer, is_rotated ? d_gamma_final : d_norm_w, ws.d_cur_pos,
                D, static_cast<int>(h_outer_dim), m.rms_norm_eps, is_rotated, stream);
        });
        measure(out->rmsnorm_ms, [&]() {
            cuda_kernels::launch_rmsnorm(ws.x_res, d_norm_w, ws.x_norm, nullptr, D, m.rms_norm_eps, stream);
        });
        measure(out->gemv_w8_lm_ms, [&]() {
            cuda_kernels::launch_gemv(ws.x_norm, nullptr, lm_head.data, lm_head.scales, lm_head.bias,
                ws.logits, static_cast<int>(m.active_vocab_size), D, lm_head.dtype, false, stream);
            cuda_kernels::launch_argmax_deterministic(ws.logits, d_act_to_orig, ws.argmax_vals, ws.argmax_idxs,
                ws.d_out_token, static_cast<int>(m.active_vocab_size), stream);
        });

        out->total_ms = out->gemv_w4_ms + out->gemv_w8_lm_ms + out->gemv_fp16_ms +
                        out->gdn_ms + out->qsa_ms + out->mlp_act_ms + out->rmsnorm_ms + out->codi_bridge_ms;
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        return true;
    }
};

// ---------------------------------------------------------------------------
// Implementación de codi::Engine
// ---------------------------------------------------------------------------

Engine::Engine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Engine::~Engine() = default;
Engine::Engine(Engine&&) noexcept = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

std::unique_ptr<Engine> Engine::open(const EngineConfig& cfg, std::string* err_out) {
    auto impl = std::make_unique<Impl>();
    impl->cfg = cfg;
    impl->device_index = cfg.device_index;
    if (!impl->file.open(cfg.model_path, true, err_out)) {
        return nullptr;
    }
    if (!impl->init_gpu(err_out)) {
        return nullptr;
    }
    return std::unique_ptr<Engine>(new Engine(std::move(impl)));
}

BackendKind Engine::active_backend() const noexcept { return BackendKind::CudaPtx; }
bool Engine::has_vision() const noexcept { return (impl_->file.header().flags & fmt::FLAG_HAS_MMPROJ) != 0; }
bool Engine::is_processing() const noexcept { return impl_->processing.load(); }

EngineMetrics Engine::metrics() const noexcept {
    const auto& m = impl_->file.manifest();
    EngineMetrics out{};
    out.mmap_bytes = impl_->file.file_size();
    out.vram_weights_bytes = impl_->vram_weights_bytes;
    out.vram_state_bytes = impl_->vram_state_bytes;
    out.active_vocab_size = m.active_vocab_size;
    out.full_vocab_size = m.full_vocab_size;
    out.num_layers = m.num_layers;
    out.codi_k = m.codi_k;
    return out;
}

void Engine::hibernate() {
    if (!impl_->hibernated) {
        impl_->hibernated_toolpacks.clear();
        for (const auto& tp : impl_->toolpacks) {
            if (tp.active) {
                impl_->hibernated_toolpacks.push_back({tp.pack_id, tp.file.path()});
            }
        }
        impl_->hibernated_mtp_path = impl_->mtp_path_loaded;
        impl_->release_gpu_resources();
        impl_->hibernated = true;
    }
}

bool Engine::wake(std::string* err_out) {
    if (!impl_->hibernated) return true;
    if (!impl_->init_gpu(err_out)) return false;
    auto saved = std::move(impl_->hibernated_toolpacks);
    impl_->hibernated_toolpacks.clear();
    for (const auto& hp : saved) {
        uint32_t pid = 0;
        if (!impl_->load_toolpack_internal(hp.path.c_str(), hp.pack_id, &pid, err_out)) {
            return false;
        }
    }
    auto saved_mtp = std::move(impl_->hibernated_mtp_path);
    impl_->hibernated_mtp_path.clear();
    if (!saved_mtp.empty()) {
        impl_->load_mtp(saved_mtp.c_str(), err_out);
    }
    return true;
}

bool Engine::is_hibernated() const noexcept { return impl_->hibernated; }

bool Engine::reset_session(bool restore_prefix_snapshot) {
    return impl_->reset_session(restore_prefix_snapshot);
}

bool Engine::prefill(std::span<const uint32_t> token_ids) {
    return impl_->prefill_tokens(token_ids.data(), token_ids.size());
}

bool Engine::step_codi(uint32_t num_steps) {
    return impl_->run_codi_steps_eager(num_steps);
}

uint32_t Engine::decode(const SamplingParams& /*params*/) {
    impl_->enqueue_lm_head_and_argmax(impl_->slot_has_lora(0));
    uint32_t tok = 0;
    cudaMemcpyAsync(&tok, impl_->ws.d_out_token, sizeof(uint32_t), cudaMemcpyDeviceToHost, impl_->stream);
    cudaStreamSynchronize(impl_->stream);
    impl_->last_logits_ptr = impl_->ws.logits;
    return tok;
}

TurnStats Engine::generate(std::string_view /*formatted_prompt*/,
                           const SamplingParams& /*params*/,
                           const std::function<bool(std::string_view, uint32_t)>& /*on_token*/) {
    // Tokenizer BPE completo + streaming HTTP llegan en Fase 4
    return TurnStats{};
}

std::vector<float> Engine::eval_logits_for_test(std::span<const uint32_t> prompt_ids, bool run_codi) {
    impl_->processing.store(true);
    impl_->reset_session(false);
    impl_->prefill_tokens(prompt_ids.data(), prompt_ids.size());
    uint32_t k = run_codi ? impl_->file.manifest().codi_k : 0;
    uint32_t tok = 0;
    impl_->run_codi_and_sample_graph(k, &tok);
    std::vector<float> out(impl_->file.manifest().active_vocab_size);
    size_t written = 0;
    impl_->copy_logits(out.data(), out.size(), &written);
    impl_->processing.store(false);
    return out;
}

} // namespace codi

// ---------------------------------------------------------------------------
// ABI C (include/codi/c_api.h)
// ---------------------------------------------------------------------------

// Acceso amigo vía helper interno para evitar exponer Engine::Impl en el header público
namespace codi {
struct CapiBridge {
    static bool run_codi_graph(Engine& e, uint32_t k, uint32_t* out_tok);
    static bool decode_step_graph(Engine& e, uint32_t in_tok, uint32_t* out_tok);
    static size_t copy_last_logits(Engine& e, float* out, size_t max_n);
    static bool get_last_logit_entropy(Engine& e, float* out_entropy, float* out_logit_max, int* out_has_nan_inf);
    static void fill_info(Engine& e, codi_model_info_t* info);
    static size_t eval_logits(Engine& e, const uint32_t* ids, size_t n, int run_codi,
                              int use_prefix_snap, float* out, size_t max_n);
    static bool profile_step(Engine& e, codi_profile_breakdown_t* out_prof);
    static bool verify_tokens(Engine& e, const uint32_t* draft, size_t n_draft,
                              uint32_t* out_tokens, size_t* out_n_accepted);
    static bool set_max_slots(Engine& e, uint32_t max_slots);
    static uint32_t get_max_slots(Engine& e);
    static bool set_max_context(Engine& e, uint32_t max_context);
    static uint32_t get_max_context(Engine& e);
    static bool get_vram_info(Engine& e, uint64_t* out_free_bytes, uint64_t* out_total_bytes);
    static bool save_slot_state(Engine& e, uint32_t slot_id, uint64_t* out_state_id);
    static bool restore_slot_state(Engine& e, uint32_t slot_id, uint64_t state_id);
    static bool drop_slot_state(Engine& e, uint64_t state_id);
    static void clear_slot_states(Engine& e);
    static bool reset_slot(Engine& e, uint32_t slot_id, int restore_prefix_snapshot);
    static bool prefill_slot(Engine& e, uint32_t slot_id, const uint32_t* token_ids, size_t num_tokens);
    static bool run_codi_batch(Engine& e, const uint32_t* slot_ids, size_t batch_size,
                               uint32_t num_steps, uint32_t* out_first_tokens);
    static bool decode_batch(Engine& e, const uint32_t* slot_ids, const uint32_t* in_tokens,
                             size_t batch_size, uint32_t* out_next_tokens);
    static bool load_mtp(Engine& e, const char* mtp_path, std::string* err_out);
    static bool has_mtp(Engine& e);
    static bool mtp_draft(Engine& e, uint32_t cur_token_id, uint32_t n_draft, uint32_t* out_draft_tokens);
    static bool load_toolpack(Engine& e, const char* path, uint32_t* out_pack_id, std::string* err_out);
    static bool unload_toolpack(Engine& e, uint32_t pack_id);
    static bool list_toolpacks(Engine& e, codi_toolpack_info_t* out_infos, size_t max_infos, size_t* out_count);
    static bool step_codi_batch(Engine& e, const uint32_t* slot_ids, size_t batch_size, uint32_t num_steps);
    static bool route_slot(Engine& e, uint32_t slot_id, uint32_t* out_pack_ids, float* out_weights,
                           size_t max_k, size_t* out_n_selected);
    static bool get_slot_route_confidence(Engine& e, uint32_t slot_id, float* out_top_confidence,
                                          float* out_prose_score);
    static bool set_slot_toolpacks(Engine& e, uint32_t slot_id, const uint32_t* pack_ids,
                                   const float* weights, size_t n_packs);
    static bool set_router_config(Engine& e, const codi_router_config_t* cfg);
    static bool get_router_config(Engine& e, codi_router_config_t* out_cfg);
    static size_t get_toolpack_trie_json(Engine& e, uint32_t pack_id, char* out_buf, size_t buf_cap);
    static bool load_router(Engine& e, const char* path, std::string* err_out);
    static size_t copy_slot_x_res(Engine& e, uint32_t slot_id, float* out_buf, size_t max_n);
    static size_t copy_slot_x_res_layer(Engine& e, uint32_t slot_id, uint32_t layer_idx, float* out_buf, size_t max_n);
    static bool step_codi_mid_route(Engine& e, uint32_t slot_id, uint32_t num_steps,
                                    uint32_t* out_pack_ids, float* out_weights, size_t max_k, size_t* out_n_selected);
};

bool CapiBridge::run_codi_graph(Engine& e, uint32_t k, uint32_t* out_tok) {
    return e.impl_->run_codi_and_sample_graph(k, out_tok);
}
bool CapiBridge::decode_step_graph(Engine& e, uint32_t in_tok, uint32_t* out_tok) {
    return e.impl_->decode_step_graph(in_tok, out_tok);
}
size_t CapiBridge::copy_last_logits(Engine& e, float* out, size_t max_n) {
    size_t n = 0;
    if (!e.impl_->copy_logits(out, max_n, &n)) return 0;
    return n;
}
bool CapiBridge::get_last_logit_entropy(Engine& e, float* out_entropy, float* out_logit_max, int* out_has_nan_inf) {
    return e.impl_->get_last_logit_entropy(out_entropy, out_logit_max, out_has_nan_inf);
}
void CapiBridge::fill_info(Engine& e, codi_model_info_t* info) {
    const auto& m = e.impl_->file.manifest();
    info->hidden_size = m.hidden_size;
    info->intermediate_size = m.intermediate_size;
    info->num_layers = m.num_layers;
    info->active_vocab_size = m.active_vocab_size;
    info->full_vocab_size = m.full_vocab_size;
    info->codi_k = m.codi_k;
    info->has_prefix_snapshot = e.impl_->has_prefix_snapshot ? 1u : 0u;
    info->prefix_num_tokens = m.prefix_num_tokens;
    info->mmap_bytes = e.impl_->file.file_size();
    info->vram_weights_bytes = e.impl_->vram_weights_bytes;
    info->vram_state_bytes = e.impl_->vram_state_bytes;
}
size_t CapiBridge::eval_logits(Engine& e, const uint32_t* ids, size_t n, int run_codi,
                               int use_prefix_snap, float* out, size_t max_n) {
    e.impl_->processing.store(true);
    if (!e.impl_->reset_session(use_prefix_snap != 0)) { e.impl_->processing.store(false); return 0; }
    if (n > 0 && !e.impl_->prefill_tokens(ids, n)) { e.impl_->processing.store(false); return 0; }
    uint32_t k = (run_codi != 0) ? e.impl_->file.manifest().codi_k : 0;
    uint32_t tok = 0;
    if (!e.impl_->run_codi_and_sample_graph(k, &tok)) { e.impl_->processing.store(false); return 0; }
    size_t written = 0;
    e.impl_->copy_logits(out, max_n, &written);
    e.impl_->processing.store(false);
    return written;
}
bool CapiBridge::profile_step(Engine& e, codi_profile_breakdown_t* out_prof) {
    return e.impl_->profile_one_step(out_prof);
}
bool CapiBridge::verify_tokens(Engine& e, const uint32_t* draft, size_t n_draft,
                               uint32_t* out_tokens, size_t* out_n_accepted) {
    return e.impl_->verify_tokens_speculative(draft, n_draft, out_tokens, out_n_accepted);
}
bool CapiBridge::set_max_slots(Engine& e, uint32_t max_slots) {
    return e.impl_->set_max_slots(max_slots);
}
uint32_t CapiBridge::get_max_slots(Engine& e) {
    return e.impl_->max_slots;
}
bool CapiBridge::set_max_context(Engine& e, uint32_t max_context) {
    return e.impl_->set_max_context(max_context);
}
uint32_t CapiBridge::get_max_context(Engine& e) {
    return e.impl_->get_max_context();
}
bool CapiBridge::get_vram_info(Engine& e, uint64_t* out_free_bytes, uint64_t* out_total_bytes) {
    return e.impl_->get_vram_info(out_free_bytes, out_total_bytes);
}
bool CapiBridge::save_slot_state(Engine& e, uint32_t slot_id, uint64_t* out_state_id) {
    return e.impl_->save_slot_state(slot_id, out_state_id);
}
bool CapiBridge::restore_slot_state(Engine& e, uint32_t slot_id, uint64_t state_id) {
    return e.impl_->restore_slot_state(slot_id, state_id);
}
bool CapiBridge::drop_slot_state(Engine& e, uint64_t state_id) {
    return e.impl_->drop_slot_state(state_id);
}
void CapiBridge::clear_slot_states(Engine& e) {
    e.impl_->clear_slot_states();
}
bool CapiBridge::reset_slot(Engine& e, uint32_t slot_id, int restore_prefix_snapshot) {
    return e.impl_->reset_slot(slot_id, restore_prefix_snapshot != 0);
}
bool CapiBridge::prefill_slot(Engine& e, uint32_t slot_id, const uint32_t* token_ids, size_t num_tokens) {
    return e.impl_->prefill_slot(slot_id, token_ids, num_tokens);
}
bool CapiBridge::run_codi_batch(Engine& e, const uint32_t* slot_ids, size_t batch_size,
                                uint32_t num_steps, uint32_t* out_first_tokens) {
    return e.impl_->run_codi_batch(slot_ids, batch_size, num_steps, out_first_tokens);
}
bool CapiBridge::decode_batch(Engine& e, const uint32_t* slot_ids, const uint32_t* in_tokens,
                              size_t batch_size, uint32_t* out_next_tokens) {
    return e.impl_->decode_batch(slot_ids, in_tokens, batch_size, out_next_tokens);
}
bool CapiBridge::load_mtp(Engine& e, const char* mtp_path, std::string* err_out) {
    return e.impl_->load_mtp(mtp_path, err_out);
}
bool CapiBridge::has_mtp(Engine& e) {
    return e.impl_->mtp.loaded;
}
bool CapiBridge::mtp_draft(Engine& e, uint32_t cur_token_id, uint32_t n_draft, uint32_t* out_draft_tokens) {
    return e.impl_->mtp_draft(cur_token_id, n_draft, out_draft_tokens);
}
bool CapiBridge::load_toolpack(Engine& e, const char* path, uint32_t* out_pack_id, std::string* err_out) {
    return e.impl_->load_toolpack(path, out_pack_id, err_out);
}
bool CapiBridge::unload_toolpack(Engine& e, uint32_t pack_id) {
    return e.impl_->unload_toolpack(pack_id);
}
bool CapiBridge::list_toolpacks(Engine& e, codi_toolpack_info_t* out_infos, size_t max_infos, size_t* out_count) {
    return e.impl_->list_toolpacks(out_infos, max_infos, out_count);
}
bool CapiBridge::step_codi_batch(Engine& e, const uint32_t* slot_ids, size_t batch_size, uint32_t num_steps) {
    return e.impl_->step_codi_batch(slot_ids, batch_size, num_steps);
}
bool CapiBridge::route_slot(Engine& e, uint32_t slot_id, uint32_t* out_pack_ids, float* out_weights,
                            size_t max_k, size_t* out_n_selected) {
    return e.impl_->route_slot(slot_id, out_pack_ids, out_weights, max_k, out_n_selected);
}
bool CapiBridge::get_slot_route_confidence(Engine& e, uint32_t slot_id, float* out_top_confidence,
                                           float* out_prose_score) {
    return e.impl_->get_slot_route_confidence(slot_id, out_top_confidence, out_prose_score);
}
bool CapiBridge::set_slot_toolpacks(Engine& e, uint32_t slot_id, const uint32_t* pack_ids,
                                    const float* weights, size_t n_packs) {
    return e.impl_->set_slot_toolpacks(slot_id, pack_ids, weights, n_packs);
}
bool CapiBridge::set_router_config(Engine& e, const codi_router_config_t* cfg) {
    return e.impl_->set_router_config(cfg);
}
bool CapiBridge::get_router_config(Engine& e, codi_router_config_t* out_cfg) {
    return e.impl_->get_router_config(out_cfg);
}
size_t CapiBridge::get_toolpack_trie_json(Engine& e, uint32_t pack_id, char* out_buf, size_t buf_cap) {
    return e.impl_->get_toolpack_trie_json(pack_id, out_buf, buf_cap);
}
bool CapiBridge::load_router(Engine& e, const char* path, std::string* err_out) {
    return e.impl_->load_router(path, err_out);
}
size_t CapiBridge::copy_slot_x_res(Engine& e, uint32_t slot_id, float* out_buf, size_t max_n) {
    return e.impl_->copy_slot_x_res(slot_id, out_buf, max_n);
}
size_t CapiBridge::copy_slot_x_res_layer(Engine& e, uint32_t slot_id, uint32_t layer_idx, float* out_buf, size_t max_n) {
    return e.impl_->copy_slot_x_res_layer(slot_id, layer_idx, out_buf, max_n);
}
bool CapiBridge::step_codi_mid_route(Engine& e, uint32_t slot_id, uint32_t num_steps,
                                     uint32_t* out_pack_ids, float* out_weights, size_t max_k, size_t* out_n_selected) {
    return e.impl_->step_codi_mid_route(slot_id, num_steps, out_pack_ids, out_weights, max_k, out_n_selected);
}
} // namespace codi
